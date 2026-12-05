"""HTTP API (FastAPI). Run with ``fastscan serve``.

Nothing is written to disk: uploads are processed in memory and returned.
"""

from __future__ import annotations

import base64

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response

from . import __version__
from .config import Settings
from .imaging.io import images_to_pdf
from .ocr import OCRUnavailable, available_engines
from .pipeline import ScanOptions, extract_text, process_image


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    max_bytes = settings.max_upload_mb * 1024 * 1024
    app = FastAPI(title="fast-scan", version=__version__, description="Fast document digitization: photo in, clean page and text out.")

    async def read_upload(file: UploadFile) -> bytes:
        data = await file.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise HTTPException(413, f"file larger than {settings.max_upload_mb} MB")
        if not data:
            raise HTTPException(400, "empty file")
        return data

    def run(data: bytes, options: ScanOptions):
        try:
            return process_image(data, options, settings)
        except OCRUnavailable as exc:
            raise HTTPException(503, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__}

    @app.get("/engines")
    def engines() -> dict:
        return available_engines(settings)

    @app.post("/scan")
    async def scan(
        file: UploadFile = File(...),
        ocr: bool = Form(False),
        ocr_engine: str = Form("auto"),
        flatten: bool = Form(True),
        clean_background: bool = Form(True),
        auto_rotate: bool = Form(True),
        output: str = Form("json"),
    ):
        """Process one photo. ``output`` = ``json`` (image as base64), ``jpeg`` or ``pdf``."""
        result = run(await read_upload(file), ScanOptions(flatten, clean_background, auto_rotate, ocr, ocr_engine))
        if output == "jpeg":
            return Response(result.jpeg, media_type="image/jpeg")
        if output == "pdf":
            return Response(images_to_pdf([result.jpeg]), media_type="application/pdf")
        return {**result.summary(), "image_base64": base64.b64encode(result.jpeg).decode("ascii")}

    @app.post("/scan/batch")
    async def scan_batch(
        files: list[UploadFile] = File(...),
        ocr: bool = Form(False),
        ocr_engine: str = Form("auto"),
        output: str = Form("pdf"),
    ):
        """Process several photos into one PDF (``output=pdf``) or a JSON report (``output=json``)."""
        results = [run(await read_upload(f), ScanOptions(ocr=ocr, ocr_engine=ocr_engine)) for f in files]
        if output == "pdf":
            return Response(images_to_pdf([r.jpeg for r in results]), media_type="application/pdf")
        pdf = images_to_pdf([r.jpeg for r in results])
        return {
            "pages": [{"index": i, **r.summary()} for i, r in enumerate(results)],
            "pdf_base64": base64.b64encode(pdf).decode("ascii"),
        }

    @app.post("/ocr")
    async def ocr_only(file: UploadFile = File(...), engine: str = Form("auto")) -> dict:
        data = await read_upload(file)
        try:
            return extract_text(data, engine, settings).to_dict()
        except OCRUnavailable as exc:
            raise HTTPException(503, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    return app


app = create_app()
