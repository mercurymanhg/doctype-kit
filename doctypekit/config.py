"""Configuration: defaults < doctypekit.toml < [profiles.<name>] < DTK_* environment."""
from __future__ import annotations

import copy
import json
import os
import tomllib
from pathlib import Path

from .core import NotFound

DEFAULTS = {
    "doctype_paths": ["doctypes"],
    "plugins": [],
    "parser": {"ocr": "tesseract"},
    "llm": {"provider": "openai_compat", "model": "", "base_url": "http://localhost:11434/v1",
            "temperature": 0, "max_tokens": 2000, "timeout": 120, "json_mode": "object"},
    "embedder": {"provider": "hash", "dimensions": 256},
    "store": {"provider": "jsonl", "path": ".doctypekit/store.jsonl"},
    "sink": {"provider": "stdout"},
    "queue": {"provider": "dir", "path": "inbox"},
    "pipeline": {"max_bytes": 25_000_000, "max_chars": 60000, "repairs": 1,
                 "chunk_chars": 1200, "chunk_overlap": 150, "max_chunks": 2000, "embed": True},
    "profiles": {},
}


def _merge(base: dict, over: dict) -> dict:
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def find_config(start: Path | None = None) -> Path | None:
    if os.environ.get("DTK_CONFIG"):
        return Path(os.environ["DTK_CONFIG"])
    here = (start or Path.cwd()).resolve()
    for folder in [here, *here.parents]:
        if (folder / "doctypekit.toml").is_file():
            return folder / "doctypekit.toml"
    return None


def _env_overrides() -> dict:
    """DTK_LLM__MODEL=x sets llm.model. Numbers and true/false are typed; the rest are strings."""
    out: dict = {}
    for key, raw in os.environ.items():
        if not key.startswith("DTK_") or "__" not in key:
            continue
        *sections, leaf = key[4:].lower().split("__")
        node = out
        for section in sections:
            node = node.setdefault(section, {})
        try:
            node[leaf] = json.loads(raw.lower() if raw.lower() in ("true", "false") else raw)
        except ValueError:
            node[leaf] = raw
    return out


def load(path: Path | None = None, profile: str | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    path = path or find_config()
    if path:
        with open(path, "rb") as fh:
            _merge(cfg, tomllib.load(fh))
    cfg["root"] = str(path.parent if path else Path.cwd())
    cfg["config_path"] = str(path or "")
    profile = profile or os.environ.get("DTK_PROFILE")
    if profile:
        if profile not in cfg["profiles"]:
            raise NotFound(f"profile '{profile}' is not defined in {path or 'the defaults'}; "
                           f"known: {', '.join(cfg['profiles']) or 'none'}")
        _merge(cfg, copy.deepcopy(cfg["profiles"][profile]))
    cfg["profile"] = profile or ""
    return _merge(cfg, _env_overrides())


def resolve(cfg: dict, value: str) -> Path:
    """A config path, taken relative to the config file's folder."""
    path = Path(value)
    return path if path.is_absolute() else Path(cfg["root"]) / path
