"""
Web-Grounded Data Lookup - Lambda Function
============================================
Triggered by S3 PutObject event. Reads entity names from a .txt file,
searches the web for each using Amazon Bedrock Nova Web Grounding,
extracts structured profiles via constrained decoding (toolSpec),
and writes results to an S3 output bucket.

Architecture:
  S3 (.txt upload) -> Lambda -> Bedrock Nova (nova_grounding + toolSpec) -> S3 (JSON output)
"""

import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from urllib.parse import unquote_plus

import boto3
from botocore.config import Config

logger = logging.getLogger()
logger.setLevel(logging.INFO)

# --- Clients ---
s3 = boto3.client("s3")
bedrock = boto3.client(
    "bedrock-runtime",
    region_name=os.environ.get("BEDROCK_REGION", os.environ.get("AWS_REGION", "us-east-1")),
    config=Config(read_timeout=300, retries={"max_attempts": 3, "mode": "adaptive"}),
)

# --- Configuration ---
OUTPUT_BUCKET = os.environ.get("OUTPUT_BUCKET", "")
MODEL_ID = os.environ.get("MODEL_ID", "us.amazon.nova-premier-v1:0")
MAX_WORKERS = int(os.environ.get("MAX_WORKERS", "5"))
MAX_ENTITIES = int(os.environ.get("MAX_ENTITIES", "100"))

# --- Tool Schema ---
# The toolSpec defines the exact JSON structure for constrained decoding.
# Nova's constrained decoding guarantees output matches this schema
# at the token generation level - no regex parsing needed.
TOOL_CONFIG = {
    "tools": [
        {"systemTool": {"name": "nova_grounding"}},
        {
            "toolSpec": {
                "name": "CompanyProfile",
                "description": "Extract a comprehensive company profile from web search results. Include ALL services/practice areas and source URLs.",
                "inputSchema": {
                    "json": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "object": {
                                "type": "string",
                                "description": "MUST be exactly the string: CompanyProfileDraft",
                            },
                            "contact": {
                                "type": "object",
                                "additionalProperties": False,
                                "properties": {
                                    "name": {
                                        "type": "string",
                                        "description": "Official full legal name",
                                    },
                                    "website": {
                                        "type": "object",
                                        "additionalProperties": False,
                                        "properties": {
                                            "primaryDomain": {
                                                "type": "string",
                                                "description": "Primary website domain e.g. example.com",
                                            }
                                        },
                                        "required": ["primaryDomain"],
                                    },
                                    "primaryLocation": {
                                        "type": "object",
                                        "additionalProperties": False,
                                        "properties": {
                                            "address": {
                                                "type": "object",
                                                "additionalProperties": False,
                                                "properties": {
                                                    "city": {
                                                        "type": "string",
                                                        "description": "Headquarters city",
                                                    },
                                                    "stateCode": {
                                                        "type": ["string", "null"],
                                                        "description": "2-letter US state code for US-based entities. null for non-US.",
                                                    },
                                                    "countryName": {
                                                        "type": "string",
                                                        "description": "Full country name e.g. United States",
                                                    },
                                                },
                                                "required": ["city", "stateCode", "countryName"],
                                            }
                                        },
                                        "required": ["address"],
                                    },
                                },
                                "required": ["name", "website", "primaryLocation"],
                            },
                            "employeeCount": {
                                "type": ["number", "null"],
                                "description": "Total number of employees or professionals globally",
                            },
                            "serviceAreaArray": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Comprehensive list of ALL services, practice areas, or product categories from the entity website.",
                            },
                            "foundingDate": {
                                "type": ["string", "null"],
                                "description": "4-digit founding year ONLY. Example: 1949. No month or day.",
                            },
                            "sourceUrls": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "URLs of web sources used to compile this profile",
                            },
                        },
                        "required": [
                            "object",
                            "contact",
                            "employeeCount",
                            "serviceAreaArray",
                            "foundingDate",
                            "sourceUrls",
                        ],
                    }
                },
            }
        },
    ]
}

PROMPT_TEMPLATE = (
    'You MUST search the web first to find current, comprehensive information about "%s". '
    "Find ALL their services or practice areas listed on their website. "
    "After getting web results, use the CompanyProfile tool to return the complete profile. "
    "Set the object field to CompanyProfileDraft. Include source URLs."
)


def query_entity(entity_name):
    """Query one entity via Bedrock Converse API with dual-tool approach."""
    # Basic input sanitization: strip control characters, limit length
    clean_name = "".join(c for c in entity_name if c.isprintable())[:200]

    logger.info(json.dumps({"event": "BEDROCK_CALL_START", "entity": clean_name, "model": MODEL_ID}))

    t0 = time.time()
    try:
        response = bedrock.converse(
            modelId=MODEL_ID,
            messages=[{"role": "user", "content": [{"text": PROMPT_TEMPLATE % clean_name}]}],
            toolConfig=TOOL_CONFIG,
            inferenceConfig={"temperature": 0},
        )
    except Exception as e:
        latency = round(time.time() - t0, 2)
        logger.error(json.dumps({"event": "BEDROCK_CALL_ERROR", "entity": clean_name, "error": str(e), "latency_s": latency}))
        return {
            "entity_name": clean_name, "error": str(e), "profile": None,
            "input_tokens": 0, "output_tokens": 0, "latency_s": latency,
        }

    latency = round(time.time() - t0, 2)
    usage = response.get("usage", {})
    stop_reason = response.get("stopReason", "unknown")

    content_blocks = response.get("output", {}).get("message", {}).get("content", [])
    profile = None
    has_grounding = False
    block_summary = []

    for block in content_blocks:
        if "toolUse" in block:
            tool_name = block["toolUse"].get("name", "?")
            block_summary.append(f"toolUse:{tool_name}")
            if tool_name == "CompanyProfile":
                profile = block["toolUse"].get("input")
            elif tool_name == "nova_grounding":
                has_grounding = True
        elif "toolResult" in block:
            block_summary.append(f"toolResult:{block['toolResult'].get('type', '?')}")
        elif "citationsContent" in block:
            block_summary.append("citations")
        elif "text" in block:
            block_summary.append("text")

    logger.info(json.dumps({
        "event": "BEDROCK_CALL_COMPLETE",
        "entity": clean_name,
        "latency_s": latency,
        "stop_reason": stop_reason,
        "input_tokens": usage.get("inputTokens", 0),
        "output_tokens": usage.get("outputTokens", 0),
        "web_grounding_fired": has_grounding,
        "block_chain": block_summary,
        "profile_extracted": profile is not None,
        "service_areas": len(profile.get("serviceAreaArray", [])) if profile else 0,
        "source_urls": len(profile.get("sourceUrls", [])) if profile else 0,
    }))

    return {
        "entity_name": clean_name,
        "profile": profile,
        "input_tokens": usage.get("inputTokens", 0),
        "output_tokens": usage.get("outputTokens", 0),
        "latency_s": latency,
        "error": None if profile else f"No profile (stop={stop_reason})",
    }


def lambda_handler(event, context):
    handler_start = time.time()
    successes = []
    failures = []
    total_time = 0

    # Process ALL records in the S3 event (not just the first)
    for record in event.get("Records", []):
        input_bucket = record["s3"]["bucket"]["name"]
        # Decode URL-encoded S3 key (spaces become +, special chars encoded)
        input_key = unquote_plus(record["s3"]["object"]["key"])

        logger.info(json.dumps({
            "event": "LAMBDA_START",
            "input_file": f"s3://{input_bucket}/{input_key}",
            "model": MODEL_ID,
            "max_workers": MAX_WORKERS,
            "request_id": context.aws_request_id,
        }))

        # --- S3 READ ---
        t_s3_read = time.time()
        obj = s3.get_object(Bucket=input_bucket, Key=input_key)
        content = obj["Body"].read().decode("utf-8")
        entity_names = [line.strip() for line in content.splitlines() if line.strip()]
        s3_read_time = round(time.time() - t_s3_read, 3)

        logger.info(json.dumps({
            "event": "S3_READ_COMPLETE",
            "entity_count": len(entity_names),
            "s3_read_time_s": s3_read_time,
        }))

        # --- VALIDATE ---
        if len(entity_names) > MAX_ENTITIES:
            logger.error(json.dumps({
                "event": "TOO_MANY_ENTITIES",
                "count": len(entity_names),
                "max": MAX_ENTITIES,
            }))
            return {
                "statusCode": 400,
                "body": f"Too many entities: {len(entity_names)}. Max per file: {MAX_ENTITIES}. Split into multiple files.",
            }

        if not entity_names:
            logger.warning(json.dumps({"event": "EMPTY_FILE", "key": input_key}))
            return {"statusCode": 400, "body": "Input file is empty"}

        # --- BEDROCK PROCESSING ---
        t_bedrock = time.time()
        results = []
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {executor.submit(query_entity, name): name for name in entity_names}
            for future in as_completed(futures):
                entity = futures[future]
                try:
                    results.append(future.result())
                except Exception as e:
                    logger.error(json.dumps({"event": "THREAD_ERROR", "entity": entity, "error": str(e)}))
                    results.append({
                        "entity_name": entity, "error": str(e), "profile": None,
                        "input_tokens": 0, "output_tokens": 0, "latency_s": 0,
                    })

        bedrock_time = round(time.time() - t_bedrock, 1)
        successes = [r for r in results if r["profile"]]
        failures = [r for r in results if not r["profile"]]

        logger.info(json.dumps({
            "event": "BEDROCK_BATCH_COMPLETE",
            "total": len(entity_names),
            "successful": len(successes),
            "failed": len(failures),
            "bedrock_time_s": bedrock_time,
            "total_input_tokens": sum(r["input_tokens"] for r in results),
            "total_output_tokens": sum(r["output_tokens"] for r in results),
            "avg_latency_s": round(sum(r["latency_s"] for r in results) / len(results), 2) if results else 0,
        }))

        # --- S3 WRITE ---
        t_s3_write = time.time()
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")
        input_filename = input_key.rsplit("/", 1)[-1].rsplit(".", 1)[0]

        profiles_key = f"output/{input_filename}_profiles_{timestamp}.jsonl"
        s3.put_object(
            Bucket=OUTPUT_BUCKET, Key=profiles_key,
            Body="\n".join(json.dumps(r["profile"]) for r in successes),
            ContentType="application/jsonl",
        )

        readable_key = f"output/{input_filename}_profiles_{timestamp}_readable.json"
        s3.put_object(
            Bucket=OUTPUT_BUCKET, Key=readable_key,
            Body=json.dumps([r["profile"] for r in successes], indent=2),
            ContentType="application/json",
        )

        metadata_key = f"output/{input_filename}_metadata_{timestamp}.json"
        s3.put_object(
            Bucket=OUTPUT_BUCKET, Key=metadata_key,
            Body=json.dumps({
                "timestamp": timestamp,
                "model": MODEL_ID,
                "input_file": f"s3://{input_bucket}/{input_key}",
                "total_entities": len(entity_names),
                "successful": len(successes),
                "failed": len(failures),
                "total_time_s": round(time.time() - handler_start, 1),
                "s3_read_time_s": s3_read_time,
                "bedrock_time_s": bedrock_time,
                "total_input_tokens": sum(r["input_tokens"] for r in results),
                "total_output_tokens": sum(r["output_tokens"] for r in results),
                "results": results,
            }, indent=2),
            ContentType="application/json",
        )

        if failures:
            s3.put_object(
                Bucket=OUTPUT_BUCKET,
                Key=f"output/{input_filename}_failures_{timestamp}.txt",
                Body="\n".join(f"{r['entity_name']}\t{r['error']}" for r in failures),
                ContentType="text/plain",
            )

        s3_write_time = round(time.time() - t_s3_write, 3)
        total_time = round(time.time() - handler_start, 1)

        logger.info(json.dumps({
            "event": "LAMBDA_COMPLETE",
            "request_id": context.aws_request_id,
            "total_time_s": total_time,
            "s3_read_time_s": s3_read_time,
            "bedrock_time_s": bedrock_time,
            "s3_write_time_s": s3_write_time,
            "successful": len(successes),
            "failed": len(failures),
            "output": f"s3://{OUTPUT_BUCKET}/{profiles_key}",
        }))

    return {
        "statusCode": 200,
        "body": {
            "successful": len(successes),
            "failed": len(failures),
            "total_time_s": total_time,
        },
    }
