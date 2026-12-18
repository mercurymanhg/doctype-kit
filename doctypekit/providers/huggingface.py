"""Open models from the Hugging Face Hub, run in this process.

For a hosted or separately served model (Inference Providers, TGI, vLLM, Ollama) use the
`openai_compat` provider instead: it needs no local weights and no torch.
"""
from __future__ import annotations

from ..base import LLM, Embedder
from ..core import need
from ..registry import register


@register("llm", "huggingface")
class HuggingFaceLLM(LLM):
    """Config: model (Hub id or local path of a chat model), device_map, max_tokens."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.pipe = None

    def complete(self, system, user, schema=None):
        if self.pipe is None:  # weights load on first use, not at construction
            self.pipe = need("transformers", "hf").pipeline(
                "text-generation", model=self.cfg["model"], device_map=self.cfg.get("device_map", "auto"))
        answer = self.pipe(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_new_tokens=self.cfg.get("max_tokens", 2000), do_sample=False)
        return answer[0]["generated_text"][-1]["content"]


@register("embedder", "huggingface")
class HuggingFaceEmbedder(Embedder):
    """Config: model (a sentence-transformers id or local path)."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.model = None

    def embed(self, texts):
        if self.model is None:
            self.model = need("sentence_transformers", "hf").SentenceTransformer(self.cfg["model"])
        return self.model.encode(texts, normalize_embeddings=True).tolist()
