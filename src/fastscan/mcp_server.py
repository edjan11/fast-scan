"""MCP server (stdio) so AI assistants can digitize documents. Run with ``fastscan mcp``."""

from __future__ import annotations

from pathlib import Path

try:  # MCP Python SDK 2.x
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # SDK 1.x
    from mcp.server.fastmcp import FastMCP as _Server

from .config import Settings
from .imaging.io import images_to_pdf as _images_to_pdf
from .imaging.io import load_image
from .imaging.quality import assess_quality
from .ocr import available_engines
from .pipeline import ScanOptions, extract_text as _extract_text, process_image

mcp = _Server("fast-scan")


def _settings() -> Settings:
    return Settings.from_env()


def _default_out(path: str, suffix: str) -> Path:
    src = Path(path)
    return src.with_name(f"{src.stem}{suffix}")


@mcp.tool()
def scan_document(path: str, out_path: str = "", ocr: bool = True, ocr_engine: str = "auto") -> dict:
    """Digitize a photo of a document: crop the page, fix perspective and rotation,
    clean the background, save the result as JPEG and (optionally) read its text.

    Args:
        path: image file to process.
        out_path: where to save the clean JPEG (default: <name>_scan.jpg next to the input).
        ocr: also extract the text.
        ocr_engine: auto, tesseract, rapidocr, easyocr or vlm.
    """
    result = process_image(path, ScanOptions(ocr=ocr, ocr_engine=ocr_engine), _settings())
    out = Path(out_path) if out_path else _default_out(path, "_scan.jpg")
    out.write_bytes(result.jpeg)
    return {"saved_to": str(out), "text": result.text, **result.summary()}


@mcp.tool()
def extract_text(path: str, engine: str = "auto") -> dict:
    """Read the text of an image without changing it. Returns text, lines and confidence."""
    return _extract_text(path, engine, _settings()).to_dict()


@mcp.tool()
def enhance_image(path: str, out_path: str = "") -> dict:
    """Crop, flatten, rotate and clean a document photo without OCR. Saves a JPEG."""
    result = process_image(path, ScanOptions(ocr=False), _settings())
    out = Path(out_path) if out_path else _default_out(path, "_scan.jpg")
    out.write_bytes(result.jpeg)
    return {"saved_to": str(out), **result.summary()}


@mcp.tool()
def check_quality(path: str) -> dict:
    """Check if a document photo is good enough (focus, exposure, glare, framing, hands)
    and list the reasons to retake it."""
    return assess_quality(load_image(path)).to_dict()


@mcp.tool()
def images_to_pdf(paths: list[str], out_path: str, clean: bool = True) -> dict:
    """Combine several images into one PDF, one page per image. With ``clean=True`` each
    image goes through the scan pipeline first."""
    s = _settings()
    pages = [process_image(p, ScanOptions(), s).jpeg if clean else load_image(p) for p in paths]
    data = _images_to_pdf(pages, s.jpeg_quality)
    Path(out_path).write_bytes(data)
    return {"saved_to": out_path, "pages": len(paths), "bytes": len(data)}


@mcp.tool()
def list_engines() -> dict:
    """Which OCR engines are installed and ready on this machine."""
    return available_engines(_settings())


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
