"""Any server that speaks the OpenAI HTTP API: Ollama, vLLM, LM Studio, llama.cpp,
Hugging Face Inference Providers, Text Generation Inference, hosted gateways.

Config: base_url, model, api_key_env (name of the environment variable holding the key).
"""
from __future__ import annotations

import os

from ..base import LLM, Embedder
from ..core import ProviderError, post_json
from ..registry import register


def _call(cfg: dict, path: str, payload: dict) -> dict:
    if not cfg.get("model"):
        raise ProviderError("set a model name in the config, e.g. [llm] model = \"...\"")
    key = os.environ.get(cfg.get("api_key_env", ""), "")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    return post_json(cfg["base_url"].rstrip("/") + path, payload, headers, cfg.get("timeout", 120))


@register("llm", "openai_compat")
class OpenAICompatLLM(LLM):
    def complete(self, system, user, schema=None):
        payload = {"model": self.cfg["model"], "max_tokens": self.cfg.get("max_tokens", 2000),
                   "messages": [{"role": "system", "content": system},
                                {"role": "user", "content": user}]}
        temperature = self.cfg.get("temperature")
        if isinstance(temperature, (int, float)) and not isinstance(temperature, bool):
            payload["temperature"] = temperature
        mode = self.cfg.get("json_mode", "object")
        if mode == "schema" and schema:
            payload["response_format"] = {"type": "json_schema",
                                          "json_schema": {"name": "extraction", "schema": schema}}
        elif mode == "object":
            payload["response_format"] = {"type": "json_object"}
        answer = _call(self.cfg, "/chat/completions", payload)
        try:
            return answer["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"unexpected answer from {self.cfg['base_url']}: {str(answer)[:300]}") from exc


@register("embedder", "openai_compat")
class OpenAICompatEmbedder(Embedder):
    def embed(self, texts):
        answer = _call(self.cfg, "/embeddings", {"model": self.cfg["model"], "input": texts})
        try:
            return [row["embedding"] for row in sorted(answer["data"], key=lambda r: r["index"])]
        except (KeyError, TypeError) as exc:
            raise ProviderError(f"unexpected embeddings answer: {str(answer)[:300]}") from exc
