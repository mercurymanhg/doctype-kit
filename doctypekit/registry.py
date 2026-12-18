"""Provider registry. A provider is a class registered under a kind and a name.

    @register("llm", "my_model")
    class MyModel(LLM): ...

Config picks one per kind: `[llm] provider = "my_model"`. Third-party providers are loaded
by listing their module under `plugins` in the config.
"""
from __future__ import annotations

import importlib

from .core import ProviderError

KINDS = ("parser", "llm", "embedder", "store", "sink", "fetcher", "queue")
_REGISTRY: dict = {kind: {} for kind in KINDS}
_loaded = False


def register(kind: str, name: str):
    def wrap(cls):
        _REGISTRY[kind][name] = cls
        return cls
    return wrap


def load(plugins=()) -> None:
    global _loaded
    if not _loaded:
        importlib.import_module("doctypekit.providers")
        _loaded = True
    for module in plugins:
        importlib.import_module(module)


def names(kind: str) -> list:
    load()
    return sorted(_REGISTRY[kind])


def classes(kind: str) -> dict:
    load()
    return dict(_REGISTRY[kind])


def create(kind: str, cfg: dict, name: str | None = None):
    load()
    name = name or cfg.get("provider")
    if name not in _REGISTRY[kind]:
        raise ProviderError(
            f"unknown {kind} provider '{name}'. Available: {', '.join(names(kind)) or 'none'}")
    cls = _REGISTRY[kind][name]
    if getattr(cls, "needs_model", False) and not cfg.get("model"):
        raise ProviderError(f"the '{name}' {kind} provider needs a model: set [{kind}] model = \"...\"")
    return cls(cfg)
