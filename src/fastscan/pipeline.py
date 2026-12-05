"""The end-to-end scan pipeline: photo in, clean page (+ text) out."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time

import numpy as np

from .config import Settings
from .imaging.geometry import enhance_for_ocr, flatten_page, rotate
from .imaging.io import encode_jpeg, load_image
from .imaging.orientation import OrientationDetector
from .imaging.quality import QualityReport, assess_quality
from .ocr import OCRResult, get_engine
from .ocr.tesseract import TesseractEngine


@dataclass
class ScanOptions:
    flatten: bool = True
    """Detect the page, crop it and correct perspective."""
    clean_background: bool = True
    """Remove shadows so the paper is evenly white."""
    auto_rotate: bool = True
    """Detect orientation and rotate when confident."""
    ocr: bool = False
    ocr_engine: str = "auto"
    jpeg_quality: int | None = None


@dataclass
class ScanResult:
    image: np.ndarray
    jpeg: bytes
    quality: QualityReport
    rotation: int = 0
    rotation_confidence: float = 0.0
    flattened: bool = False
    ocr: OCRResult | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return self.ocr.text if self.ocr else ""

    def summary(self) -> dict:
        """JSON-friendly summary (without image bytes)."""
        h, w = self.image.shape[:2]
        return {
            "width": w,
            "height": h,
            "jpeg_bytes": len(self.jpeg),
            "flattened": self.flattened,
            "rotation": self.rotation,
            "rotation_confidence": self.rotation_confidence,
            "quality": self.quality.to_dict(),
            "ocr": self.ocr.to_dict() if self.ocr else None,
            "timings_ms": self.timings_ms,
        }


def _orientation_detector(settings: Settings) -> OrientationDetector:
    tess = TesseractEngine(lang=settings.ocr_lang, cmd=settings.tesseract_cmd)
    return OrientationDetector(osd=tess.detect_orientation if tess.is_available() else None)


def process_image(
    source: str | Path | bytes | np.ndarray,
    options: ScanOptions | None = None,
    settings: Settings | None = None,
) -> ScanResult:
    """Run the full pipeline on a single photo or scan."""
    options = options or ScanOptions()
    settings = settings or Settings.from_env()
    timings: dict[str, float] = {}

    def tick(name: str, t0: float) -> float:
        now = time.perf_counter()
        timings[name] = round((now - t0) * 1000, 1)
        return now

    t = time.perf_counter()
    image = load_image(source)
    t = tick("load", t)

    quality = assess_quality(image)
    t = tick("quality", t)

    flattened = False
    if options.flatten:
        flat = flatten_page(image, clean_background=options.clean_background)
        image, flattened = flat.image, flat.applied
        t = tick("flatten", t)

    rotation, rotation_conf = 0, 0.0
    if options.auto_rotate:
        result = _orientation_detector(settings).detect(image)
        rotation_conf = result.confidence
        if not result.needs_review and result.rotation:
            rotation = result.rotation
            image = rotate(image, rotation)
        t = tick("orientation", t)

    ocr_result = None
    if options.ocr:
        ocr_result = get_engine(options.ocr_engine, settings).recognize(enhance_for_ocr(image))
        t = tick("ocr", t)

    jpeg = encode_jpeg(image, options.jpeg_quality or settings.jpeg_quality)
    tick("encode", t)

    return ScanResult(image, jpeg, quality, rotation, rotation_conf, flattened, ocr_result, timings)


def extract_text(source: str | Path | bytes | np.ndarray, engine: str = "auto", settings: Settings | None = None) -> OCRResult:
    """OCR only: no cropping or rotation, just light contrast enhancement."""
    settings = settings or Settings.from_env()
    return get_engine(engine, settings).recognize(enhance_for_ocr(load_image(source)))
