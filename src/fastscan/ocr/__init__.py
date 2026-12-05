"""OCR backends and a small registry to pick one by name."""

from __future__ import annotations

from functools import lru_cache

from ..config import Settings
from .base import OCREngine, OCRResult, OCRUnavailable, TextLine
from .easyocr import EasyOCREngine
from .rapidocr import RapidOCREngine
from .tesseract import TesseractEngine
from .vlm import VLMEngine

ENGINE_NAMES = ("tesseract", "rapidocr", "easyocr", "vlm")
AUTO_ORDER = ("rapidocr", "tesseract", "easyocr", "vlm")
"""Preference order for ``engine="auto"``: fastest local engines first."""


@lru_cache(maxsize=None)
def _build(name: str, settings: Settings) -> OCREngine:
    if name == "tesseract":
        return TesseractEngine(lang=settings.ocr_lang, cmd=settings.tesseract_cmd)
    if name == "rapidocr":
        return RapidOCREngine()
    if name == "easyocr":
        langs = [{"eng": "en", "por": "pt", "spa": "es"}.get(code, code) for code in settings.ocr_lang.split("+")]
        return EasyOCREngine(languages=langs)
    if name == "vlm":
        return VLMEngine(url=settings.vlm_url, model=settings.vlm_model, api_key=settings.vlm_api_key)
    raise ValueError(f"unknown OCR engine '{name}' (choose from: auto, {', '.join(ENGINE_NAMES)})")


def available_engines(settings: Settings | None = None) -> dict[str, bool]:
    settings = settings or Settings.from_env()
    return {name: _build(name, settings).is_available() for name in ENGINE_NAMES}


def get_engine(name: str = "auto", settings: Settings | None = None) -> OCREngine:
    settings = settings or Settings.from_env()
    name = (name or "auto").lower()
    if name != "auto":
        return _build(name, settings)
    for candidate in AUTO_ORDER:
        engine = _build(candidate, settings)
        if engine.is_available():
            return engine
    raise OCRUnavailable("no OCR engine installed: pip install 'fast-scan[rapidocr]' or install Tesseract")


__all__ = [
    "ENGINE_NAMES",
    "OCREngine",
    "OCRResult",
    "OCRUnavailable",
    "TextLine",
    "available_engines",
    "get_engine",
]
