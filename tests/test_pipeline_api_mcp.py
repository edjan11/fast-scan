import asyncio
import base64

import numpy as np
import pytest
from fastapi.testclient import TestClient

from fastscan import ScanOptions, available_engines, process_image
from fastscan.api import create_app
from fastscan.capture import AutoCapture, CaptureState
from fastscan.config import Settings
from fastscan.ocr import OCRUnavailable, get_engine

SETTINGS = Settings()


def test_pipeline_without_ocr(photo):
    result = process_image(photo, ScanOptions(ocr=False), SETTINGS)
    assert result.flattened
    assert result.jpeg[:2] == b"\xff\xd8"
    summary = result.summary()
    assert summary["ocr"] is None
    assert {"load", "quality", "flatten", "encode"} <= set(summary["timings_ms"])


def test_unknown_engine_is_rejected():
    with pytest.raises(ValueError):
        get_engine("nope", SETTINGS)


def test_vlm_unconfigured_is_unavailable():
    assert available_engines(SETTINGS)["vlm"] is False
    with pytest.raises(OCRUnavailable):
        get_engine("vlm", SETTINGS).recognize(np.zeros((10, 10, 3), np.uint8))


def test_ocr_if_any_engine_installed(page):
    engines = available_engines(SETTINGS)
    local = [n for n in ("rapidocr", "tesseract") if engines[n]]
    if not local:
        pytest.skip("no local OCR engine installed")
    result = process_image(page, ScanOptions(flatten=False, ocr=True, ocr_engine=local[0]), SETTINGS)
    assert "fox" in result.text.lower() or "dog" in result.text.lower()


@pytest.fixture
def client():
    return TestClient(create_app(SETTINGS))


def test_api_health(client):
    assert client.get("/health").json()["status"] == "ok"
    assert set(client.get("/engines").json()) == {"tesseract", "rapidocr", "easyocr", "vlm"}


def test_api_scan_json(client, photo_jpeg):
    r = client.post("/scan", files={"file": ("p.jpg", photo_jpeg, "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    assert body["flattened"] is True
    assert base64.b64decode(body["image_base64"])[:2] == b"\xff\xd8"


def test_api_scan_pdf_and_batch(client, photo_jpeg):
    r = client.post("/scan", files={"file": ("p.jpg", photo_jpeg)}, data={"output": "pdf"})
    assert r.headers["content-type"] == "application/pdf"
    files = [("files", ("a.jpg", photo_jpeg)), ("files", ("b.jpg", photo_jpeg))]
    r = client.post("/scan/batch", files=files, data={"output": "json"})
    assert len(r.json()["pages"]) == 2


def test_api_rejects_garbage(client):
    r = client.post("/scan", files={"file": ("x.jpg", b"not an image")})
    assert r.status_code == 400


def test_api_upload_limit(photo_jpeg):
    client = TestClient(create_app(Settings(max_upload_mb=0)))
    r = client.post("/scan", files={"file": ("p.jpg", photo_jpeg)})
    assert r.status_code == 413


def test_mcp_tools_registered():
    from fastscan.mcp_server import mcp

    names = {t.name for t in asyncio.run(mcp.list_tools())}
    assert names == {"scan_document", "extract_text", "enhance_image", "check_quality", "images_to_pdf", "list_engines"}


def test_mcp_scan_document_writes_file(tmp_path, photo_jpeg):
    from fastscan.mcp_server import scan_document

    src = tmp_path / "photo.jpg"
    src.write_bytes(photo_jpeg)
    out = scan_document(str(src), ocr=False)
    assert (tmp_path / "photo_scan.jpg").exists()
    assert out["flattened"] is True


def test_auto_capture_fires_once_per_page(page):
    cap = AutoCapture(stable_seconds=0.5, change_seconds=0.2)
    states = [cap.analyze(page, now=t * 0.1) for t in range(10)]
    assert sum(s.capture for s in states) == 1
    # Same page keeps waiting for a page turn.
    assert cap.analyze(page, now=2.0).state == CaptureState.TURN_PAGE
