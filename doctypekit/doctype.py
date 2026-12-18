"""A doc type is a folder: doctype.toml, schema.json, prompt.md, optional hooks.py, examples/.

Several folders may share a `name` with different `version` values. "invoice" resolves to
the highest version, "invoice@1.0.0" to that exact one.
"""
from __future__ import annotations

import importlib.util
import json
import re
import shutil
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from . import config as config_mod
from .core import NotFound

NAME = re.compile(r"^[a-z][a-z0-9_]*$")
VERSION = re.compile(r"^\d+(\.\d+)*$")
# A doc type may tune the model, never redirect it: provider, base_url and api_key_env
# stay with the operator's config.
LLM_OVERRIDES = {"model", "temperature", "max_tokens", "json_mode", "timeout"}


@dataclass
class DocType:
    name: str
    version: str
    path: Path
    description: str = ""
    keywords: list = field(default_factory=list)
    schema: dict = field(default_factory=dict)
    prompt: str = ""
    llm: dict = field(default_factory=dict)       # overrides the global [llm] section
    pipeline: dict = field(default_factory=dict)  # overrides the global [pipeline] section
    _hooks: object = None

    @property
    def ref(self) -> str:
        return f"{self.name}@{self.version}"

    def hook(self, name: str):
        """A function from this doc type's hooks.py, or None."""
        if self._hooks is None:
            file = self.path / "hooks.py"
            if not file.is_file():
                self._hooks = False
            else:
                spec = importlib.util.spec_from_file_location(f"dtk_hooks_{self.name}", file)
                self._hooks = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(self._hooks)
        return getattr(self._hooks, name, None) if self._hooks else None

    def examples(self) -> list:
        """[(input file, expected data)] from examples/<stem>.<ext> + <stem>.expected.json."""
        pairs = []
        for expected in sorted((self.path / "examples").glob("*.expected.json")):
            stem = expected.name[: -len(".expected.json")]
            inputs = sorted(p for p in expected.parent.iterdir()
                            if p.stem == stem and not p.name.endswith(".expected.json"))
            if inputs:
                pairs.append((inputs[0], json.loads(expected.read_text())))
        return pairs


def load_one(folder: Path) -> DocType:
    with open(folder / "doctype.toml", "rb") as fh:
        meta = tomllib.load(fh)
    name, version = meta.get("name", ""), str(meta.get("version", ""))
    if not NAME.match(name):
        raise ValueError(f"{folder}: name must be lowercase letters, digits and underscores")
    if not VERSION.match(version):
        raise ValueError(f"{folder}: version must look like 1.0.0")
    refused = set(meta.get("llm", {})) - LLM_OVERRIDES
    if refused:
        raise ValueError(f"{folder}: [llm] may only set {sorted(LLM_OVERRIDES)}, not {sorted(refused)}")
    for required in ("schema.json", "prompt.md"):
        if not (folder / required).is_file():
            raise ValueError(f"{folder}: {required} is missing")
    return DocType(
        name=name, version=version, path=folder,
        description=meta.get("description", ""), keywords=meta.get("keywords", []),
        schema=json.loads((folder / "schema.json").read_text()),
        prompt=(folder / "prompt.md").read_text().strip(),
        llm=meta.get("llm", {}), pipeline=meta.get("pipeline", {}))


def _order(version: str) -> tuple:
    return tuple(int(part) for part in version.split("."))


class DocTypes:
    def __init__(self, items: list):
        self.items = sorted(items, key=lambda d: (d.name, _order(d.version)))
        refs = [d.ref for d in self.items]
        duplicate = next((r for r in refs if refs.count(r) > 1), None)
        if duplicate:
            raise ValueError(f"doc type {duplicate} is defined in more than one folder")

    def latest(self) -> list:
        return list({d.name: d for d in self.items}.values())

    def get(self, ref: str) -> DocType:
        name, _, version = ref.partition("@")
        for doctype in reversed(self.items):
            if doctype.name == name and version in ("", doctype.version):
                return doctype
        known = ", ".join(d.ref for d in self.items) or "none"
        raise NotFound(f"unknown doc type '{ref}'. Known: {known}")


def load_all(cfg: dict) -> DocTypes:
    found = []
    for base in cfg["doctype_paths"]:
        for toml in sorted(config_mod.resolve(cfg, base).glob("*/doctype.toml")):
            found.append(load_one(toml.parent))
    return DocTypes(found)


TEMPLATE = {
    "doctype.toml": '''name = "{name}"
version = "{version}"
description = "One line: what this document is."
# Words that mark this type. Classification counts them before it asks a model.
keywords = []

# Optional per-type overrides of the global config:
# [llm]
# model = "a-bigger-model"
# [pipeline]
# max_chars = 120000
''',
    "schema.json": '''{{
  "type": "object",
  "additionalProperties": false,
  "required": ["title"],
  "properties": {{
    "title": {{"type": "string"}},
    "date": {{"type": ["string", "null"], "format": "date"}}
  }}
}}
''',
    "prompt.md": '''You extract structured data from a {name} document.

Describe here what each field means, where it usually appears, and how to settle
ambiguous cases. Dates are ISO (YYYY-MM-DD). Amounts are numbers without currency symbols.
''',
    "hooks.py": '''"""Optional business rules for this doc type. Delete what you do not need."""


def postprocess(data, document):
    """Normalise extracted data before validation. Return the dict."""
    return data


def validate(data, document):
    """Return [(field, message)] or [(field, message, "warning")] for rules a schema cannot say."""
    return []
''',
}


def new(cfg: dict, name: str, source: DocType | None = None, version: str = "") -> Path:
    """Create a doc type folder: a blank template, or a copy of `source` to tailor."""
    if not NAME.match(name):
        raise ValueError("name must be lowercase letters, digits and underscores")
    existing = load_all(cfg)
    if not version and any(d.name == name for d in existing.items):
        raise ValueError(f"{name} already exists; pass --version for the new one")
    version = version or (source.version if source else "0.1.0")
    if not VERSION.match(version):
        raise ValueError("version must look like 1.0.0")
    if any(d.ref == f"{name}@{version}" for d in existing.items):
        raise ValueError(f"{name}@{version} already exists; pass a different --version")
    base = config_mod.resolve(cfg, cfg["doctype_paths"][0])
    dest = base / name
    if dest.exists():
        dest = base / f"{name}-{version}"
    if source:
        shutil.copytree(source.path, dest, ignore=shutil.ignore_patterns("__pycache__"))
        toml = dest / "doctype.toml"
        text = re.sub(r'(?m)^name\s*=.*$', f'name = "{name}"', toml.read_text(), count=1)
        toml.write_text(re.sub(r'(?m)^version\s*=.*$', f'version = "{version}"', text, count=1))
    else:
        (dest / "examples").mkdir(parents=True)
        for filename, body in TEMPLATE.items():
            (dest / filename).write_text(body.format(name=name, version=version))
    return dest
