"""AWS: Bedrock (model and embeddings), Textract (OCR), S3 (input), SQS (queue).

Credentials and region come from the standard boto3 chain; `region` in a section overrides.
"""
from __future__ import annotations

import json
import sys
from urllib.parse import unquote_plus

from ..base import LLM, Embedder, Fetcher, Parser, Queue
from ..core import Document, DocumentError, need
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
            raise DocumentError(f"{uri} is larger than pipeline.max_bytes")
        return Document(uri=uri, name=key.rsplit("/", 1)[-1], data=answer["Body"].read())


@register("queue", "sqs")
class SqsQueue(Queue):
    """Reads S3 event notifications (direct or wrapped by SNS), {"uri": "..."} bodies, or
    a bare URI per message.

    Anyone who can send to the queue chooses what the worker reads, so URIs are limited to
    `allowed_schemes` (default ["s3"]) and, when `buckets` is set, to those buckets.

    A message is deleted only when every document it names succeeded. Otherwise it
    reappears after the visibility timeout and the queue's redrive policy moves it to the
    dead-letter queue. Set the visibility timeout above batch x the slowest document.
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        self.client = _client("sqs", cfg)
        self.open: dict = {}  # receipt handle -> [documents still running, all succeeded]

    def poll(self):
        answer = self.client.receive_message(
            QueueUrl=self.cfg["url"], MaxNumberOfMessages=self.cfg.get("batch", 1),
            WaitTimeSeconds=self.cfg.get("wait_seconds", 20))
        items = []
        for message in answer.get("Messages", []):
            handle, body = message["ReceiptHandle"], message["Body"]
            uris = self._uris(body)
            if not uris and '"s3:TestEvent"' in body:  # sent once when notifications are set up
                self.client.delete_message(QueueUrl=self.cfg["url"], ReceiptHandle=handle)
            elif not uris or not all(self._allowed(u) for u in uris):
                print(f"sqs: message {message.get('MessageId')} names no document this worker "
                      "may read; left for the dead-letter queue", file=sys.stderr)
            else:
                self.open[handle] = [len(uris), True]
                items += [(uri, handle) for uri in uris]
        return items

    def _allowed(self, uri: str) -> bool:
        scheme, _, rest = uri.partition("://")
        buckets = self.cfg.get("buckets")
        return (bool(rest) and scheme in self.cfg.get("allowed_schemes", ["s3"])
                and (not buckets or rest.split("/", 1)[0] in buckets))

    @staticmethod
    def _uris(body: str, wrapped: bool = False) -> list:
        """The document URIs a message names; [] when it names none or is malformed."""
        try:
            parsed = json.loads(body)
        except ValueError:
            return [body.strip()] if body.strip() else []
        try:
            if isinstance(parsed, str):
                return [parsed.strip()]
            if parsed.get("Type") == "Notification" and not wrapped:
                return SqsQueue._uris(parsed["Message"], wrapped=True)
            if "uri" in parsed:
                return [str(parsed["uri"])]
            return [f"s3://{r['s3']['bucket']['name']}/{unquote_plus(r['s3']['object']['key'])}"
                    for r in parsed["Records"] if "s3" in r]
        except (KeyError, TypeError, AttributeError):
            return []

    def done(self, handle, ok):
        state = self.open[handle]
        state[0] -= 1
        state[1] = state[1] and ok
        if state[0] == 0:
            del self.open[handle]
            if state[1]:
                self.client.delete_message(QueueUrl=self.cfg["url"], ReceiptHandle=handle)
