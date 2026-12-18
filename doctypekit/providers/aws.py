"""AWS: Bedrock (model and embeddings), Textract (OCR), S3 (input), SQS (queue).

Credentials and region come from the standard boto3 chain; `region` in a section overrides.
"""
from __future__ import annotations

import json
from urllib.parse import unquote_plus

from ..base import LLM, Embedder, Fetcher, Parser, Queue
from ..core import Document, ProviderError, need
from ..registry import register


def _client(service: str, cfg: dict):
    return need("boto3", "aws").client(service, region_name=cfg.get("region"))


@register("llm", "bedrock")
class BedrockLLM(LLM):
    """Bedrock Converse API, so any Converse-capable model id works unchanged."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.client = _client("bedrock-runtime", cfg)

    def complete(self, system, user, schema=None):
        inference = {"maxTokens": self.cfg.get("max_tokens", 2000)}
        temperature = self.cfg.get("temperature")
        if isinstance(temperature, (int, float)) and not isinstance(temperature, bool):
            inference["temperature"] = temperature
        answer = self.client.converse(
            modelId=self.cfg["model"], system=[{"text": system}],
            messages=[{"role": "user", "content": [{"text": user}]}], inferenceConfig=inference)
        return "".join(part.get("text", "") for part in answer["output"]["message"]["content"])


@register("embedder", "bedrock")
class BedrockEmbedder(Embedder):
    """ponytail: sends the Titan request shape ({"inputText": ...}), one call per text.
    Other embedding families on Bedrock take a different body; subclass and override."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.client = _client("bedrock-runtime", cfg)

    def embed(self, texts):
        out = []
        for text in texts:
            answer = self.client.invoke_model(modelId=self.cfg["model"], body=json.dumps({"inputText": text}))
            out.append(json.loads(answer["body"].read())["embedding"])
        return out


@register("parser", "textract")
class TextractParser(Parser):
    """ponytail: the synchronous API, which takes images and single-page PDFs only.
    Multi-page PDFs need StartDocumentTextDetection against an S3 object and a poll loop."""
    suffixes = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".pdf")
    auto = False

    def __init__(self, cfg):
        super().__init__(cfg)
        self.client = _client("textract", cfg)

    def parse(self, doc):
        answer = self.client.detect_document_text(Document={"Bytes": doc.data})
        return "\n".join(b["Text"] for b in answer["Blocks"] if b["BlockType"] == "LINE")


@register("fetcher", "s3")
class S3Fetcher(Fetcher):
    schemes = ("s3",)

    def __init__(self, cfg):
        super().__init__(cfg)
        self.client = _client("s3", cfg)

    def fetch(self, uri):
        bucket, _, key = uri.removeprefix("s3://").partition("/")
        answer = self.client.get_object(Bucket=bucket, Key=key)
        if answer["ContentLength"] > self.cfg["max_bytes"]:
            raise ProviderError(f"{uri} is larger than pipeline.max_bytes")
        return Document(uri=uri, name=key.rsplit("/", 1)[-1], data=answer["Body"].read())


@register("queue", "sqs")
class SqsQueue(Queue):
    """Reads S3 event notifications, {"uri": "..."} bodies, or a bare URI per message.
    A failed message is not deleted: it reappears after the visibility timeout, and the
    queue's redrive policy moves it to the dead-letter queue."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.client = _client("sqs", cfg)

    def poll(self):
        answer = self.client.receive_message(
            QueueUrl=self.cfg["url"], MaxNumberOfMessages=self.cfg.get("batch", 5),
            WaitTimeSeconds=self.cfg.get("wait_seconds", 20))
        items = []
        for message in answer.get("Messages", []):
            for uri in self._uris(message["Body"]):
                items.append((uri, message["ReceiptHandle"]))
        return items

    @staticmethod
    def _uris(body: str) -> list:
        try:
            parsed = json.loads(body)
        except ValueError:
            return [body.strip()]
        if isinstance(parsed, dict) and "uri" in parsed:
            return [parsed["uri"]]
        if isinstance(parsed, dict) and "Records" in parsed:
            return [f"s3://{r['s3']['bucket']['name']}/{unquote_plus(r['s3']['object']['key'])}"
                    for r in parsed["Records"] if "s3" in r]
        return []

    def done(self, handle, ok):
        if ok:
            self.client.delete_message(QueueUrl=self.cfg["url"], ReceiptHandle=handle)
