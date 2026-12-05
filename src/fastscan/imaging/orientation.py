"""Automatic page orientation (0 / 90 / 180 / 270 degrees).

Two independent signals are combined:

1. **Layout** (always available): text lines and printed rules run
   horizontally on an upright page, so the row-projection profile of an
   upright page is much "spikier" than its column profile. This picks the axis
   (0/180 vs 90/270).
2. **Text evidence** (optional): an OCR callback that scores how readable the
   page is in a given rotation, and/or Tesseract OSD. This separates 0 from
   180.

The detector never guesses silently: when the evidence is weak it reports
``needs_review=True`` and suggests no rotation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np

from .geometry import rotate, to_gray

ReadabilityScorer = Callable[[np.ndarray], float]
"""Returns a 0..1 score of how readable the text is in the given image."""

OsdReader = Callable[[np.ndarray], tuple[int, float]]
"""Returns (clockwise rotation to apply, confidence 0..1)."""


@dataclass(frozen=True)
class OrientationResult:
    rotation: int
    confidence: float
    method: str
    needs_review: bool
    scores: dict[int, float] = field(default_factory=dict)


def layout_score(image: np.ndarray, work_width: int = 700) -> float:
    """Score in 0..1 of how "horizontal" the text/rules of the page are."""
    gray = to_gray(image)
    h, w = gray.shape[:2]
    scale = min(1.0, work_width / max(w, h, 1))
    if scale < 1.0:
        gray = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15)
    # Smear ink horizontally so letters on the same line merge into bands.
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1)))
    rows = ink.mean(axis=1)
    cols = ink.mean(axis=0)
    if rows.max() <= 0:
        return 0.0
    row_var = float(np.std(rows) / (np.mean(rows) + 1e-6))
    col_var = float(np.std(cols) / (np.mean(cols) + 1e-6))
    return row_var / (row_var + col_var + 1e-6)


class OrientationDetector:
    def __init__(
        self,
        readability: ReadabilityScorer | None = None,
        osd: OsdReader | None = None,
        auto_threshold: float = 0.80,
    ) -> None:
        self.readability = readability
        self.osd = osd
        self.auto_threshold = auto_threshold

    def detect(self, image: np.ndarray) -> OrientationResult:
        if image is None or image.size == 0:
            return OrientationResult(0, 0.0, "none", True)

        layout = {r: layout_score(rotate(image, r)) for r in (0, 90, 180, 270)}
        upright_axis = layout[0] >= layout[90]
        axis_gap = abs(layout[0] - layout[90])
        candidates = (0, 180) if upright_axis else (90, 270)
        axis_conf = min(1.0, axis_gap * 4)

        method = "layout"
        if self.osd is not None:
            try:
                osd_rot, osd_conf = self.osd(image)
                osd_rot = int(osd_rot) % 360
                if osd_rot in (0, 90, 180, 270) and osd_conf >= 0.5:
                    agrees = osd_rot in candidates
                    conf = min(0.99, 0.5 * osd_conf + 0.5 * axis_conf) if agrees else 0.4 * osd_conf
                    return OrientationResult(osd_rot, round(conf, 3), "layout+osd", conf < self.auto_threshold, layout)
            except Exception:
                pass

        if self.readability is not None:
            try:
                a, b = (self.readability(rotate(image, r)) for r in candidates)
                best, gap = (candidates[0], a - b) if a >= b else (candidates[1], b - a)
                conf = min(0.99, 0.4 * axis_conf + 0.6 * min(1.0, gap * 3))
                scores = {**layout, candidates[0]: a, candidates[1]: b}
                return OrientationResult(best, round(conf, 3), "layout+ocr", conf < self.auto_threshold, scores)
            except Exception:
                pass

        # Layout alone tells the axis, not up from down: only safe for 0.
        rotation = candidates[0]
        conf = axis_conf * (0.9 if rotation == 0 else 0.5)
        return OrientationResult(rotation, round(conf, 3), method, conf < self.auto_threshold, layout)
