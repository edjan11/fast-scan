"""fast-scan: fast document digitization from photos, with OCR, an HTTP API and an MCP server."""

from .config import Settings
from .imaging import assess_quality, flatten_page, images_to_pdf, load_image
from .ocr import available_engines, get_engine
from .pipeline import ScanOptions, ScanResult, extract_text, process_image

__version__ = "0.1.0"

__all__ = [
    "ScanOptions",
    "ScanResult",
    "Settings",
    "__version__",
    "assess_quality",
    "available_engines",
    "extract_text",
    "flatten_page",
    "get_engine",
    "images_to_pdf",
    "load_image",
    "process_image",
]
