"""Google Cloud: Vertex AI (model and embeddings), Document AI (OCR), Cloud Storage (input).

Credentials come from Application Default Credentials. Each section takes `project`
and `location`.
"""
from __future__ import annotations

import mimetypes

from ..base import LLM, Embedder, Fetcher, Parser
from ..core import Document, ProviderError, need
from ..registry import register


def _genai(cfg: dict):
    genai = need("google.genai", "gcp")
    client = genai.Client(vertexai=True, project=cfg.get("project"),
                          location=cfg.get("location", "us-central1"))
    return genai, client


@register("llm", "vertex")
class VertexLLM(LLM):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.genai, self.client = _genai(cfg)

    def complete(self, system, user, schema=None):
        options = {"system_instruction": system, "response_mime_type": "application/json",
                   "max_output_tokens": self.cfg.get("max_tokens", 2000)}
        temperature = self.cfg.get("temperature")
        if isinstance(temperature, (int, float)) and not isinstance(temperature, bool):
            options["temperature"] = temperature
        answer = self.client.models.generate_content(
            model=self.cfg["model"], contents=user,
            config=self.genai.types.GenerateContentConfig(**options))
        return answer.text or ""


@register("embedder", "vertex")
class VertexEmbedder(Embedder):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.genai, self.client = _genai(cfg)

    def embed(self, texts):
        answer = self.client.models.embed_content(model=self.cfg["model"], contents=texts)
        return [list(e.values) for e in answer.embeddings]


@register("parser", "documentai")
class DocumentAIParser(Parser):
    """Config: project, location, processor_id (an OCR or form processor)."""
    suffixes = (".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")
    auto = False

    def __init__(self, cfg):
        super().__init__(cfg)
        self.api = need("google.cloud.documentai", "gcp")
        location = cfg.get("location", "us")
        self.client = self.api.DocumentProcessorServiceClient(
            client_options={"api_endpoint": f"{location}-documentai.googleapis.com"})
        self.name = self.client.processor_path(cfg["project"], location, cfg["processor_id"])

    def parse(self, doc):
        mime = mimetypes.guess_type(doc.name)[0] or "application/pdf"
        raw = self.api.RawDocument(content=doc.data, mime_type=mime)
        answer = self.client.process_document(request=self.api.ProcessRequest(name=self.name, raw_document=raw))
        return answer.document.text


@register("fetcher", "gcs")
class GcsFetcher(Fetcher):
    schemes = ("gs",)

    def __init__(self, cfg):
        super().__init__(cfg)
        self.client = need("google.cloud.storage", "gcp").Client()

    def fetch(self, uri):
        bucket, _, key = uri.removeprefix("gs://").partition("/")
        blob = self.client.bucket(bucket).get_blob(key)
        if blob is None:
            raise ProviderError(f"no such object: {uri}")
        if blob.size > self.cfg["max_bytes"]:
            raise ProviderError(f"{uri} is larger than pipeline.max_bytes")
        return Document(uri=uri, name=key.rsplit("/", 1)[-1], data=blob.download_as_bytes())
