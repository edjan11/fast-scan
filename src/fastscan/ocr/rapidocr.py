"""RapidOCR backend (PaddleOCR models on ONNX Runtime, CPU-friendly, no binary needed)."""

from __future__ import annotations

import importlib.util
import os
import time

import cv2
import numpy as np

from .base import OCREngine, OCRResult, OCRUnavailable, TextLine


class RapidOCREngine(OCREngine):
    name = "rapidocr"

    def __init__(self, threads: int | None = None) -> None:
        self.threads = threads or min(os.cpu_count() or 4, 4)
        self._engine = None

    def is_available(self) -> bool:
        return importlib.util.find_spec("rapidocr_onnxruntime") is not None

    def _load(self):
        if self._engine is None:
            if not self.is_available():
                raise OCRUnavailable("install with: pip install 'fast-scan[rapidocr]'")
            from rapidocr_onnxruntime import RapidOCR

            opts = {"intra_op_num_threads": self.threads, "inter_op_num_threads": 2}
            self._engine = RapidOCR(params={"Global": opts, "Det": opts, "Cls": opts, "Rec": opts})
        return self._engine

    def recognize(self, image: np.ndarray) -> OCRResult:
        t0 = time.perf_counter()
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        raw, _ = self._load()(image)
        lines = [TextLine(str(text), round(float(conf), 4), [[float(x), float(y)] for x, y in box]) for box, text, conf in (raw or [])]
        conf = sum(line.confidence for line in lines) / len(lines) if lines else 0.0
        return OCRResult(self.name, "\n".join(line.text for line in lines), lines, round(conf, 4), round((time.perf_counter() - t0) * 1000, 1))
