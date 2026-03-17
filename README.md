# Web-Grounded Data Lookup with Amazon Nova

Turn a list of names into structured profiles. This pipeline takes entity names, searches the web using Amazon Nova Web Grounding, and returns clean JSON through constrained decoding. Serverless, event-driven, deployed via CloudFormation.

![Architecture Diagram](architecture.png)

## The Problem

You have a name - "Acme Corp". That's all. Just a name.

You need this:

```json
{
  "name": "Acme Corp",
  "website": "acmecorp.com",
  "city": "San Francisco",
  "state": "CA",
  "employees": 500,
  "founded": 2012,
  "services": ["Cloud Infrastructure", "Data Analytics", "..."],
  "sources": ["example.com/acme", "crunchbase.com/acme"]
}
```

That's entity enrichment - turning a name into a structured profile with verified data from the web. Now multiply that by hundreds or thousands of entities, each with information scattered across different websites.

Any AI agent with an MCP client and a web search tool (Fetch, Brave, Tavily) can search the web and get you the information. The model reasons about what to search, retrieves the data, and gives you a response. That part is solved.

The challenge is what comes after. The response is free text. To save it in a database, feed it to a downstream system, or process it programmatically, you need structured data - consistent JSON with specific fields and types. Traditionally, developers solve this in two ways:

1. **Prompt engineering** - instructing the model to "return JSON matching this schema." This works most of the time, but the model can still produce malformed output, wrong field names, missing keys, or incorrect types. It's a request, not a guarantee.

2. **Post-processing** - writing parsing code, regex extraction, JSON validation, retry logic for when the output doesn't match. This is glue code that you write and maintain.

Amazon Nova's [Constrained Decoding](https://docs.aws.amazon.com/nova/latest/userguide/concept-chapter-servicename.html) removes both. You define your JSON schema as a `toolSpec`, and Nova generates a grammar from it that restricts the model's token choices at every generation step. The model can only output tokens that produce valid JSON matching your schema. Invalid keys, wrong types, malformed structure - these become impossible at the token level. No prompt engineering for output format. No post-processing. Give it the schema, it fills it.

This project combines that with [Nova Web Grounding](https://docs.aws.amazon.com/nova/latest/nova2-userguide/web-grounding.html) in a single API call - the model searches the web for current data, then fills your schema via constrained decoding. Web-sourced, structured, guaranteed-valid JSON output.

## Common Use Cases

- **Company profiling** - enrich a CRM with website, HQ, employee count, product lines
- **Competitive intelligence** - track competitor services and positioning periodically
- **Supplier due diligence** - verify vendor certifications, locations, and capabilities
- **Directory enrichment** - keep professional directories current with web-sourced data
- **Market research** - build structured datasets about entities across industries

## How It Works

Two Nova capabilities combined in a single [Bedrock Converse API](https://docs.aws.amazon.com/bedrock/latest/userguide/conversation-inference-call.html) call:

**Nova Web Grounding** (`nova_grounding` system tool) - the model searches the web in real time using AWS's internal search index, retrieves results, and can run multiple searches if needed. [Docs](https://docs.aws.amazon.com/nova/latest/nova2-userguide/web-grounding.html)

**Constrained Decoding** (via `toolSpec`) - you define your JSON schema, Nova restricts token output to only produce valid JSON matching that schema. [Docs](https://docs.aws.amazon.com/nova/latest/userguide/concept-chapter-servicename.html)

```python
tool_config = {
    "tools": [
        {"systemTool": {"name": "nova_grounding"}},
        {"toolSpec": {
            "name": "CompanyProfile",
            "inputSchema": {"json": { ... }}
        }}
    ]
}

response = bedrock.converse(
    modelId="us.amazon.nova-premier-v1:0",
    messages=[{"role": "user", "content": [{"text": prompt}]}],
    toolConfig=tool_config,
)

# Output: response["output"]["message"]["content"][N]["toolUse"]["input"]
# Valid dict matching your schema. No parsing needed.
```

## Things to Consider

**Prompt wording matters.** "Search the web for X" is treated as a suggestion - the model may skip the search. "You MUST search the web first" makes it consistent. This was validated through repeated testing.

**Web grounding is non-deterministic.** Different runs may return different values for the same entity because the model hits different web sources each time. Source URLs are included so you can trace where data came from.

**Lambda needs a boto3 layer.** Lambda's built-in boto3 does not yet support the `systemTool` parameter for `nova_grounding`. A Lambda layer with the latest boto3 is included in the CloudFormation template.

## Deploy

Full serverless stack via CloudFormation: S3 (input) -> Lambda -> Bedrock Nova -> S3 (output).

```bash
# 1. Upload deployment artifacts
aws s3 mb s3://YOUR-DEPLOY-BUCKET
zip -j lambda_function.zip lambda_function.py
aws s3 cp lambda_function.zip s3://YOUR-DEPLOY-BUCKET/lambda/lambda_function.zip

mkdir -p boto3_layer/python && pip install boto3 botocore -t boto3_layer/python
cd boto3_layer && zip -r ../boto3_layer.zip python/ && cd ..
aws s3 cp boto3_layer.zip s3://YOUR-DEPLOY-BUCKET/lambda/boto3_layer.zip

# 2. Deploy
aws cloudformation create-stack \
    --stack-name web-grounded-lookup \
    --template-body file://template.yaml \
    --capabilities CAPABILITY_NAMED_IAM \
    --parameters ParameterKey=DeployBucketName,ParameterValue=YOUR-DEPLOY-BUCKET

# 3. Test
aws s3 cp examples/companies.txt \
    s3://web-grounded-lookup-input-YOUR-ACCOUNT-ID/input/companies.txt
```

Requires Amazon Bedrock model access for Nova Premier in a US region.

## Responsible Use

This pipeline uses [Amazon Nova Web Grounding](https://docs.aws.amazon.com/nova/latest/nova2-userguide/web-grounding.html), which performs real-time web searches through AWS's internal web search index. Per the [AWS documentation](https://docs.aws.amazon.com/nova/latest/nova2-userguide/web-grounding.html): "Your data never leaves AWS infrastructure."

Source URLs are included in every response. Per AWS terms, these citations must be retained and displayed when showing output to end users.

## References

- [Nova Web Grounding](https://docs.aws.amazon.com/nova/latest/nova2-userguide/web-grounding.html)
- [Generating Structured Output with Nova (Constrained Decoding)](https://docs.aws.amazon.com/nova/latest/userguide/concept-chapter-servicename.html)
- [AWS Blog: Build More Accurate AI Applications with Amazon Nova Web Grounding](https://aws.amazon.com/blogs/aws/build-more-accurate-ai-applications-with-amazon-nova-web-grounding/)
- [Amazon Bedrock Pricing](https://aws.amazon.com/bedrock/pricing/)

## Disclaimer

This is a personal project based on my own experimentation with publicly available AWS services. It does not represent AWS or any official AWS guidance. Refer to the [official AWS documentation](https://docs.aws.amazon.com/bedrock/) for authoritative information.

## License

MIT
