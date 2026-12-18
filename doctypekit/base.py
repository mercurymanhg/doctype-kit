"""Provider contracts. Subclass one, decorate it with @register(kind, name), done.

Every provider receives its config section as `self.cfg`. Constructors must not make
network calls, so `dtk doctor` can build every configured provider offline.
"""
from __future__ import annotations

from .core import Document


class Provider:
    def __init__(self, cfg: dict):
        self.cfg = cfg


class Parser(Provider):
    """Bytes to text."""
    suffixes: tuple = ()
    auto = True  # False: used only when named in [parser] ocr or [parser.by_suffix]

    def parse(self, doc: Document) -> str:
        raise NotImplementedError


class LLM(Provider):
    """One completion. `schema` is the JSON Schema the answer must match; providers that
    support constrained output may pass it to the model, the rest ignore it."""
    needs_model = True

    def complete(self, system: str, user: str, schema: dict | None = None) -> str:
        raise NotImplementedError


class Embedder(Provider):
    needs_model = True
    def embed(self, texts: list) -> list:
        raise NotImplementedError


class Store(Provider):
    """Records are dicts with id, document, doctype, text, vector, meta.
    `add` replaces whatever was stored before for the same `document` values."""

    def add(self, records: list) -> None:
        raise NotImplementedError

    def search(self, vector: list, k: int = 5) -> list:
        raise NotImplementedError


class Sink(Provider):
    """Receives each finished result as a dict."""

    def emit(self, result: dict) -> None:
        raise NotImplementedError


class Fetcher(Provider):
    """URI to Document. Must refuse anything larger than cfg['max_bytes']."""
    schemes: tuple = ()

    def fetch(self, uri: str) -> Document:
        raise NotImplementedError


class Queue(Provider):
    """Source of work for `dtk worker`."""

    def poll(self) -> list:
        """Return [(uri, handle), ...]; may block briefly."""
        raise NotImplementedError

    def done(self, handle, ok: bool) -> None:
        """Acknowledge. On failure the item must stay recoverable, never be dropped."""
        raise NotImplementedError
