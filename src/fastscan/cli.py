"""Command-line interface: ``fastscan scan | serve | mcp | engines``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def _cmd_scan(args: argparse.Namespace) -> int:
    from .imaging.io import images_to_pdf
    from .pipeline import ScanOptions, process_image

    options = ScanOptions(flatten=not args.no_flatten, auto_rotate=not args.no_rotate, ocr=args.ocr, ocr_engine=args.engine)
    results = []
    for src in args.files:
        result = process_image(src, options)
        results.append(result)
        if not args.pdf:
            out = Path(args.out_dir or Path(src).parent) / f"{Path(src).stem}_scan.jpg"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(result.jpeg)
            print(f"{src} -> {out}  quality={result.quality.status}", file=sys.stderr)
        if args.ocr:
            print(result.text)
    if args.pdf:
        Path(args.pdf).write_bytes(images_to_pdf([r.jpeg for r in results]))
        print(f"{len(results)} page(s) -> {args.pdf}", file=sys.stderr)
    if args.json:
        print(json.dumps([r.summary() for r in results], indent=2, ensure_ascii=False))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("fastscan.api:app", host=args.host, port=args.port)
    return 0


def _cmd_mcp(_: argparse.Namespace) -> int:
    from .mcp_server import main

    main()
    return 0


def _cmd_engines(_: argparse.Namespace) -> int:
    from .ocr import available_engines

    for name, ok in available_engines().items():
        print(f"{'[ok]     ' if ok else '[missing]'} {name}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fastscan", description="Fast document digitization from photos.")
    sub = parser.add_subparsers(dest="command", required=True)

    scan = sub.add_parser("scan", help="process image files")
    scan.add_argument("files", nargs="+")
    scan.add_argument("--pdf", help="combine all pages into this PDF")
    scan.add_argument("--out-dir", help="folder for the clean JPEGs (default: next to each input)")
    scan.add_argument("--ocr", action="store_true", help="print the extracted text")
    scan.add_argument("--engine", default="auto", help="auto, tesseract, rapidocr, easyocr or vlm")
    scan.add_argument("--no-flatten", action="store_true", help="skip page crop/perspective")
    scan.add_argument("--no-rotate", action="store_true", help="skip auto-rotation")
    scan.add_argument("--json", action="store_true", help="print a JSON report")
    scan.set_defaults(func=_cmd_scan)

    serve = sub.add_parser("serve", help="start the HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8080)
    serve.set_defaults(func=_cmd_serve)

    sub.add_parser("mcp", help="start the MCP server (stdio)").set_defaults(func=_cmd_mcp)
    sub.add_parser("engines", help="list installed OCR engines").set_defaults(func=_cmd_engines)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
