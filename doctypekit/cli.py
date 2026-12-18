"""dtk: the command line for doctype-kit."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__, config, doctype, registry
from .core import NotFound, ProviderError
from .pipeline import Pipeline, evaluate


def _pipeline(args) -> Pipeline:
    return Pipeline(config.load(Path(args.config) if args.config else None, args.profile))


def cmd_run(args) -> int:
    pipe, review = _pipeline(args), False
    for source in args.source:
        result = pipe.run(source, doctype=args.doctype)
        review = review or result.needs_review
        if pipe.cfg["sink"]["provider"] != "stdout":
            state = "needs review" if result.needs_review else "ok"
            print(f"{source}: {result.doctype} {result.doctype_version} {state}, "
                  f"{len(result.issues)} issues, {result.chunks} chunks")
    return 2 if review else 0


def cmd_doctypes(args) -> int:
    for item in _pipeline(args).doctypes.items:
        print(f"{item.ref:28} {len(item.examples())} examples  {item.description}")
    return 0


def cmd_new(args) -> int:
    cfg = config.load(Path(args.config) if args.config else None, args.profile)
    source = doctype.load_all(cfg).get(args.source) if args.source else None
    print(f"created {doctype.new(cfg, args.name, source, args.version)}")
    return 0


def cmd_eval(args) -> int:
    pipe = _pipeline(args)
    targets = [pipe.doctypes.get(args.doctype)] if args.doctype else pipe.doctypes.latest()
    worst = 1.0
    for target in targets:
        report = evaluate(pipe, target)
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            score = "no examples" if report["accuracy"] is None else f"{report['accuracy']:.1%}"
            print(f"{report['doctype']}: {score}")
            for row in report["examples"]:
                print(f"  {row['example']}: {row['fields'] - len(row['wrong'])}/{row['fields']} fields"
                      + (f"  wrong: {', '.join(row['wrong'])}" if row["wrong"] else ""))
        worst = min(worst, report["accuracy"] or 0.0)  # no examples cannot pass a gate
    return 0 if worst >= args.min else 1


def cmd_search(args) -> int:
    for hit in _pipeline(args).search(args.query, args.k):
        print(f"{hit['score']:.3f}  {hit['document']}  {hit['text'][:100]!r}")
    return 0


def cmd_providers(args) -> int:
    for kind in registry.KINDS:
        print(f"{kind:9} {', '.join(registry.names(kind))}")
    return 0


def cmd_doctor(args) -> int:
    """Build every configured provider. Calls no model and no cloud API."""
    pipe = _pipeline(args)
    cfg, failed = pipe.cfg, 0
    print(f"config    {cfg['config_path'] or '(defaults)'}  profile: {cfg['profile'] or '-'}")
    print(f"doctypes  {', '.join(d.ref for d in pipe.doctypes.items) or 'none found'}")
    for kind in ("llm", "embedder", "store", "sink", "queue"):
        try:
            pipe.provider(kind)
            status = "ok"
        except Exception as exc:  # report every broken provider, not only the first
            status, failed = f"FAIL {exc}", failed + 1
        print(f"{kind:9} {cfg[kind]['provider']:14} {status}")
    try:  # OCR is needed only for images and scans, so a missing one is not a failure
        pipe.provider("parser", cfg["parser"], cfg["parser"]["ocr"])
        status = "ok"
    except Exception as exc:
        status = f"unavailable: {exc}"
    print(f"{'ocr':9} {cfg['parser']['ocr']:14} {status}")
    return 1 if failed else 0


def cmd_worker(args) -> int:
    handled, failed = _pipeline(args).work(once=args.once)
    print(f"handled {handled} documents, {failed} failed")
    return 1 if failed else 0


def cmd_serve(args) -> int:
    from .api import create_app
    from .core import need
    cfg = config.load(Path(args.config) if args.config else None, args.profile)
    local = args.host in ("127.0.0.1", "localhost", "::1")
    if not (local or os.environ.get("DTK_API_TOKEN") or args.no_auth):
        raise ProviderError(f"refusing to serve on {args.host} without authentication: "
                            "set DTK_API_TOKEN, or pass --no-auth if a gateway in front enforces it")
    need("uvicorn", "api").run(create_app(cfg), host=args.host, port=args.port)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="dtk", description="Document type kit")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--config", help="path to doctypekit.toml (default: search upward)")
    parser.add_argument("--profile", help="profile from the config, e.g. local, aws, gcp")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="process documents; exit 2 when one needs review")
    p.add_argument("source", nargs="+", help="file path, s3:// or gs:// URI")
    p.add_argument("--doctype", default="", help="skip classification: name or name@version")
    p.set_defaults(fn=cmd_run)

    sub.add_parser("doctypes", help="list doc types").set_defaults(fn=cmd_doctypes)

    p = sub.add_parser("new", help="create a doc type from the template or from another one")
    p.add_argument("name")
    p.add_argument("--from", dest="source", help="doc type to copy, name or name@version")
    p.add_argument("--version", default="")
    p.set_defaults(fn=cmd_new)

    p = sub.add_parser("eval", help="score doc types against their examples")
    p.add_argument("doctype", nargs="?")
    p.add_argument("--min", type=float, default=0.0, help="exit 1 below this accuracy (0-1)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("search", help="search indexed chunks")
    p.add_argument("query")
    p.add_argument("-k", type=int, default=5)
    p.set_defaults(fn=cmd_search)

    sub.add_parser("providers", help="list registered providers").set_defaults(fn=cmd_providers)
    sub.add_parser("doctor", help="check the configuration").set_defaults(fn=cmd_doctor)

    p = sub.add_parser("worker", help="process documents from the queue")
    p.add_argument("--once", action="store_true", help="drain once and exit")
    p.set_defaults(fn=cmd_worker)

    p = sub.add_parser("serve", help="run the HTTP API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-auth", action="store_true", help="allow a public host without DTK_API_TOKEN")
    p.set_defaults(fn=cmd_serve)

    args = parser.parse_args(argv)
    try:
        return args.fn(args)
    except KeyError as exc:
        print(f"dtk: missing setting {exc}", file=sys.stderr)
    except (ProviderError, NotFound, ValueError, FileNotFoundError) as exc:
        print(f"dtk: {exc}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
