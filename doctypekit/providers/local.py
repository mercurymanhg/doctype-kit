"""Providers that need no cloud account. Most need no dependency either."""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import shutil
import sys
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree

from ..base import LLM, Embedder, Fetcher, Parser, Queue, Sink, Store
from ..core import Document, DocumentError, ProviderError, need, post_json
from ..registry import register


def _path(cfg: dict, key: str = "path") -> Path:
    path = Path(cfg[key])
    return path if path.is_absolute() else Path(cfg["root"]) / path


def _write(path: Path, lines: list, mode: str) -> None:
    """Write JSON lines to a file only its owner can read: it holds document content."""
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | (os.O_APPEND if mode == "a" else os.O_TRUNC)
    with os.fdopen(os.open(path, flags, 0o600), "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(line) + "\n" for line in lines)


# parsers ----------------------------------------------------------------------------

@register("parser", "text")
class TextParser(Parser):
    suffixes = ("", ".txt", ".md", ".csv", ".tsv", ".json", ".log", ".eml")

    def parse(self, doc):
        return doc.data.decode("utf-8", errors="replace")


class _Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        self.skip += tag in ("script", "style")
        if tag in ("p", "div", "table", "ul", "ol", "h1", "h2", "h3", "h4"):
            self.parts.append("\n\n")
        elif tag in ("br", "tr", "li"):
            self.parts.append("\n")
        elif tag in ("td", "th"):
            self.parts.append("\t")

    def handle_endtag(self, tag):
        self.skip = max(0, self.skip - (tag in ("script", "style")))

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


@register("parser", "html")
class HtmlParser(Parser):
    suffixes = (".html", ".htm")

    def parse(self, doc):
        reader = _Text()
        reader.feed(doc.data.decode("utf-8", errors="replace"))
        return re.sub(r"\n\s*\n+", "\n\n", "".join(reader.parts)).strip()


@register("parser", "docx")
class DocxParser(Parser):
    suffixes = (".docx",)
    W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    MAX_XML = 10_000_000  # refuse a zip bomb before inflating it

    def parse(self, doc):
        try:
            with zipfile.ZipFile(io.BytesIO(doc.data)) as archive:
                if archive.getinfo("word/document.xml").file_size > self.MAX_XML:
                    raise DocumentError(f"{doc.name}: document body is too large to parse")
                root = ElementTree.fromstring(archive.read("word/document.xml"))
        except (zipfile.BadZipFile, KeyError, ElementTree.ParseError) as exc:
            raise DocumentError(f"{doc.name} is not a readable .docx file: {exc}") from exc
        paragraphs = ("".join(t.text or "" for t in p.iter(self.W + "t")) for p in root.iter(self.W + "p"))
        return "\n\n".join(p for p in paragraphs if p.strip())


@register("parser", "pdf")
class PdfParser(Parser):
    """Reads the text layer. A scanned PDF has none: the pipeline then tries [parser] ocr."""
    suffixes = (".pdf",)

    def parse(self, doc):
        reader = need("pypdf", "pdf").PdfReader(io.BytesIO(doc.data))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)


@register("parser", "tesseract")
class TesseractParser(Parser):
    suffixes = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")
    auto = False

    def __init__(self, cfg):
        super().__init__(cfg)
        self.images, self.ocr = need("PIL.Image", "ocr"), need("pytesseract", "ocr")

    def parse(self, doc):
        return self.ocr.image_to_string(self.images.open(io.BytesIO(doc.data)), lang=self.cfg.get("lang", "eng"))


# models -----------------------------------------------------------------------------

@register("llm", "scripted")
class ScriptedLLM(LLM):
    """Answers from the `responses` list in order. For tests and dry runs."""
    needs_model = False

    def __init__(self, cfg):
        super().__init__(cfg)
        self.calls = []

    def complete(self, system, user, schema=None):
        self.calls.append((system, user))
        responses = self.cfg.get("responses", [])
        if len(self.calls) > len(responses):
            raise ProviderError("scripted llm ran out of responses")
        answer = responses[len(self.calls) - 1]
        return answer if isinstance(answer, str) else json.dumps(answer)


@register("embedder", "hash")
class HashEmbedder(Embedder):
    """Feature hashing: deterministic, offline, no model.

    ponytail: matches shared words, not meaning. Fine for tests and exact-term lookup;
    switch [embedder] provider to a real model for semantic search.
    """
    needs_model = False

    def embed(self, texts):
        size = self.cfg.get("dimensions", 256)
        out = []
        for text in texts:
            vector = [0.0] * size
            for token in re.findall(r"\w+", text.lower()):
                digest = int.from_bytes(hashlib.blake2b(token.encode(), digest_size=8).digest(), "big")
                vector[digest % size] += 1.0 if digest >> 63 else -1.0
            norm = math.sqrt(sum(v * v for v in vector)) or 1.0
            out.append([v / norm for v in vector])
        return out


# storage ----------------------------------------------------------------------------

@register("store", "jsonl")
class JsonlStore(Store):
    """One JSON record per line.

    ponytail: add rewrites the file and search scores every record. Good to a few
    thousand chunks; use the pgvector store beyond that.
    """

    def add(self, records):
        path, replaced, kept = _path(self.cfg), {r["document"] for r in records}, []
        if path.is_file():
            with open(path, encoding="utf-8") as fh:
                kept = [r for r in map(json.loads, fh) if r["document"] not in replaced]
        staging = path.with_name(path.name + ".tmp")
        _write(staging, kept + records, "w")
        os.replace(staging, path)

    def search(self, vector, k=5):
        path = _path(self.cfg)
        if not path.is_file():
            return []
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        scored = []
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                record = json.loads(line)
                other = record.pop("vector")
                if len(other) != len(vector):
                    continue  # written by a different embedder
                other_norm = math.sqrt(sum(v * v for v in other)) or 1.0
                record["score"] = round(sum(a * b for a, b in zip(vector, other)) / (norm * other_norm), 4)
                scored.append(record)
        return sorted(scored, key=lambda r: -r["score"])[:k]


@register("store", "none")
class NoStore(Store):
    def add(self, records):
        pass

    def search(self, vector, k=5):
        return []


# sinks ------------------------------------------------------------------------------

@register("sink", "stdout")
class StdoutSink(Sink):
    def emit(self, result):
        json.dump(result, sys.stdout, indent=2)
        sys.stdout.write("\n")


@register("sink", "file")
class FileSink(Sink):
    def emit(self, result):
        _write(_path(self.cfg), [result], "a")


@register("sink", "webhook")
class WebhookSink(Sink):
    """POSTs each result to `url`. With `secret_env` set, each request carries
    X-DTK-Timestamp and X-DTK-Signature: sha256=HMAC-SHA256(secret, "<timestamp>.<body>")."""

    def emit(self, result):
        name = self.cfg.get("secret_env", "")
        secret = os.environ.get(name, "")
        if name and not secret:
            raise ProviderError(f"webhook signing is configured but ${name} is empty; nothing sent")
        post_json(self.cfg["url"], result, timeout=self.cfg.get("timeout", 30), secret=secret)


# input ------------------------------------------------------------------------------

@register("fetcher", "file")
class FileFetcher(Fetcher):
    schemes = ("file",)

    def fetch(self, uri):
        path = Path(uri.removeprefix("file://"))
        if not path.is_file():
            raise DocumentError(f"no such file: {path}")
        with open(path, "rb") as fh:  # read with a cap: some files misreport their size
            data = fh.read(self.cfg["max_bytes"] + 1)
        if len(data) > self.cfg["max_bytes"]:
            raise DocumentError(f"{path} is larger than pipeline.max_bytes")
        return Document(uri=str(path), name=path.name, data=data)


@register("queue", "dir")
class DirQueue(Queue):
    """Watches a folder. Processed files move to done/, failed ones to failed/ (move one
    back to retry it). Symlinks are ignored: the inbox must not reach outside itself."""

    def poll(self):
        inbox = _path(self.cfg)
        inbox.mkdir(parents=True, exist_ok=True)
        return [(str(p), p) for p in sorted(inbox.iterdir()) if p.is_file() and not p.is_symlink() and not p.name.startswith(".")]

    def done(self, handle, ok):
        target = handle.parent / ("done" if ok else "failed")
        target.mkdir(exist_ok=True)
        shutil.move(str(handle), str(target / handle.name))
