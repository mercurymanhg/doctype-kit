"""HTTP API. POST the raw file bytes to /process?name=<filename>[&doctype=<ref>].

Set DTK_API_TOKEN to require `Authorization: Bearer <token>`. Without it the API is
open: bind it to localhost or put it behind your own gateway.
"""
import hmac
import os
from pathlib import PurePosixPath

from .core import Document, ProviderError, need
from .pipeline import Pipeline


def create_app(cfg: dict):
    fastapi = need("fastapi", "api")
    run_in_threadpool = need("fastapi.concurrency", "api").run_in_threadpool
    app = fastapi.FastAPI(title="doctype-kit")
    pipe = Pipeline(cfg)
    limit = cfg["pipeline"]["max_bytes"]

    def authorise(request):
        token = os.environ.get("DTK_API_TOKEN", "")
        given = request.headers.get("authorization", "")
        if token and not hmac.compare_digest(given.encode(), f"Bearer {token}".encode()):
            raise fastapi.HTTPException(401, "missing or wrong bearer token")

    @app.get("/health")
    def health():
        return {"status": "ok", "doctypes": [d.ref for d in pipe.doctypes.items]}

    @app.post("/process")
    async def process(request: fastapi.Request, name: str, doctype: str = ""):
        authorise(request)
        if int(request.headers.get("content-length") or 0) > limit:
            raise fastapi.HTTPException(413, "document is larger than pipeline.max_bytes")
        data = b""
        async for part in request.stream():
            data += part
            if len(data) > limit:
                raise fastapi.HTTPException(413, "document is larger than pipeline.max_bytes")
        if not data:
            raise fastapi.HTTPException(400, "request body is empty")
        filename = PurePosixPath(name.replace("\\", "/")).name or "document"
        try:
            # ponytail: runs the model call inside the request. Fine for single documents;
            # for volume, upload to storage and let `dtk worker` take it from the queue.
            result = await run_in_threadpool(
                pipe.run, Document(uri=f"upload://{filename}", name=filename, data=data), doctype)
        except KeyError as exc:
            raise fastapi.HTTPException(404, str(exc.args[0])) from exc
        except ProviderError as exc:
            raise fastapi.HTTPException(422, str(exc)) from exc
        return result.to_dict()

    return app
