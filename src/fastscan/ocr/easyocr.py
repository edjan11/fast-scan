"""EasyOCR backend (deep-learning OCR, better on handwriting and noisy photos)."""

from __future__ import annotations

import importlib.util
import time

import numpy as np

from .base import OCREngine, OCRResult, OCRUnavailable, TextLine


class EasyOCREngine(OCREngine):
    name = "easyocr"

    def __init__(self, languages: list[str] | None = None, gpu: bool = False, max_width: int = 1600) -> None:
        self.languages = languages or ["en"]
        self.gpu = gpu
        self.max_width = max_width
        self._reader = None

    def is_available(self) -> bool:
        return importlib.util.find_spec("easyocr") is not None

    def _load(self):
        if self._reader is None:
            if not self.is_available():
                raise OCRUnavailable("install with: pip install 'fast-scan[easyocr]'")
            import easyocr

            self._reader = easyocr.Reader(self.languages, gpu=self.gpu, verbose=False)
        return self._reader

    def recognize(self, image: np.ndarray) -> OCRResult:
        import cv2

        t0 = time.perf_counter()
        h, w = image.shape[:2]
        scale = 1.0
        if w > self.max_width:
            scale = self.max_width / w
            image = cv2.resize(image, (self.max_width, int(h * scale)), interpolation=cv2.INTER_AREA)
        raw = self._load().readtext(image)
        lines = [
            TextLine(str(text), round(float(conf), 4), [[float(x) / scale, float(y) / scale] for x, y in box])
            for box, text, conf in raw
        ]
        conf = sum(line.confidence for line in lines) / len(lines) if lines else 0.0
        return OCRResult(self.name, "\n".join(line.text for line in lines), lines, round(conf, 4), round((time.perf_counter() - t0) * 1000, 1))
