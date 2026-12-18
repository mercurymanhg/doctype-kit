"""The three records that move through the pipeline."""
from __future__ import annotations

import hashlib
import hmac
import json
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field


@dataclass
class Document:
    uri: str
    name: str
    data: bytes = b""
    text: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def suffix(self) -> str:
        return ("." + self.name.rsplit(".", 1)[-1].lower()) if "." in self.name else ""


@dataclass
class Issue:
    field: str
    message: str
    severity: str = "error"  # "error" sends the result to review; "warning" does not


@dataclass
class Result:
    document: str
    doctype: str
    doctype_version: str = ""
    data: dict = field(default_factory=dict)
    issues: list = field(default_factory=list)
    needs_review: bool = False
    chunks: int = 0
    trace: list = field(default_factory=list)  # one entry per stage: name, ms, detail

    def to_dict(self) -> dict:
        return asdict(self)


class ProviderError(RuntimeError):
    """A provider could not do its job. The message says what to configure or install."""


def need(module: str, extra: str):
    """Import an optional dependency, or explain which extra provides it."""
    import importlib
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise ProviderError(
            f"this provider needs '{module}'. Install it with: pip install 'doctype-kit[{extra}]'"
        ) from exc


def post_json(url: str, payload, headers: dict | None = None, timeout: float = 60,
              secret: str = "") -> dict:
    """POST JSON with the stdlib. With `secret`, signs the body as X-DTK-Signature."""
    if not url.startswith(("http://", "https://")):
        raise ProviderError(f"refusing to call '{url}': only http and https URLs are allowed")
    body = json.dumps(payload).encode()
    headers = {"Content-Type": "application/json", **(headers or {})}
    if secret:
        digest = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
        headers["X-DTK-Signature"] = f"sha256={digest}"
    request = urllib.request.Request(url, data=body, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            answer = response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read()[:300].decode(errors="replace")
        exc.close()
        raise ProviderError(f"{url} answered {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise ProviderError(f"could not reach {url}: {exc}") from exc
    try:
        return json.loads(answer)
    except ValueError:
        return {}
