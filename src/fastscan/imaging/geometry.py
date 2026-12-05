"""Page detection, perspective correction and shadow removal.

The goal is a "document scanner" look: find the sheet in a photo, flatten it
and make the paper uniformly white. Everything here is conservative: when no
reliable page outline is found, the original photo is returned untouched.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)

MIN_PAGE_AREA = 0.30
"""Minimum fraction of the frame a quadrilateral must cover to count as a page."""


def _resize_to_width(image: np.ndarray, width: int) -> tuple[np.ndarray, float]:
    h, w = image.shape[:2]
    scale = min(1.0, width / max(1, w))
    if scale >= 1.0:
        return image, 1.0
    small = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    return small, scale


def to_gray(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image


def detect_page_quad(image: np.ndarray, work_width: int = 600) -> np.ndarray | None:
    """Return the page corners as normalized (x, y) points in [0, 1], or ``None``.

    Several Canny thresholds are tried; the largest convex quadrilateral that
    covers at least :data:`MIN_PAGE_AREA` of the frame wins.
    """
    if image is None or image.size == 0:
        return None
    small, _ = _resize_to_width(image, work_width)
    gray = cv2.GaussianBlur(to_gray(small), (5, 5), 0)
    frame_area = float(gray.shape[0] * gray.shape[1])
    best: np.ndarray | None = None
    best_area = 0.0
    for low, high in ((50, 150), (70, 200), (30, 100)):
        edges = cv2.dilate(cv2.Canny(gray, low, high), np.ones((3, 3), np.uint8), iterations=1)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:20]:
            area = cv2.contourArea(contour)
            if area < frame_area * MIN_PAGE_AREA:
                break
            poly = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
            if len(poly) != 4 or not cv2.isContourConvex(poly):
                continue
            if area > best_area:
                pts = poly.reshape(4, 2).astype(np.float32)
                pts[:, 0] /= gray.shape[1]
                pts[:, 1] /= gray.shape[0]
                best, best_area = pts, area
        if best is not None:
            break
    return best


def page_touches_border(image: np.ndarray, margin: float = 0.015) -> bool:
    """True when the detected page outline touches the frame edge (likely cropped)."""
    pts = detect_page_quad(image)
    if pts is None:
        return False
    return bool(
        pts[:, 0].min() <= margin
        or pts[:, 1].min() <= margin
        or pts[:, 0].max() >= 1.0 - margin
        or pts[:, 1].max() >= 1.0 - margin
    )


def order_corners(points: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    s = points.sum(axis=1)
    d = np.diff(points, axis=1).reshape(-1)
    return np.array(
        [points[np.argmin(s)], points[np.argmin(d)], points[np.argmax(s)], points[np.argmax(d)]],
        dtype="float32",
    )


def remove_shadows(page: np.ndarray) -> np.ndarray:
    """Divide each channel by an estimated background so paper becomes evenly white."""
    k = max(31, (min(page.shape[:2]) // 15) | 1)
    background = cv2.medianBlur(to_gray(page), k)
    if page.ndim == 2:
        return cv2.divide(page, background, scale=255)
    return cv2.merge([cv2.divide(ch, background, scale=255) for ch in cv2.split(page)])


@dataclass
class FlattenResult:
    image: np.ndarray
    applied: bool
    reason: str = ""
    corners: list[list[float]] = field(default_factory=list)


def flatten_page(image: np.ndarray, *, clean_background: bool = True) -> FlattenResult:
    """Crop the page, correct perspective and (optionally) remove shadows.

    Without a confident page outline the input image is returned unchanged.
    """
    if image is None or image.size == 0:
        return FlattenResult(image, False, "empty image")
    try:
        quad = detect_page_quad(image)
        if quad is None:
            return FlattenResult(image, False, "page not detected")
        h, w = image.shape[:2]
        corners = order_corners(np.column_stack([quad[:, 0] * w, quad[:, 1] * h]).astype("float32"))
        sides = [float(np.linalg.norm(corners[i] - corners[(i + 1) % 4])) for i in range(4)]
        out_w, out_h = int(max(sides[0], sides[2])), int(max(sides[1], sides[3]))
        if out_w < 50 or out_h < 50:
            return FlattenResult(image, False, "page too small")
        target = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype="float32")
        page = cv2.warpPerspective(image, cv2.getPerspectiveTransform(corners, target), (out_w, out_h))
        if clean_background:
            page = remove_shadows(page)
        return FlattenResult(page, True, "ok", quad.round(4).tolist())
    except Exception as exc:  # pragma: no cover - defensive
        logger.exception("Page flattening failed")
        return FlattenResult(image, False, f"error: {exc}")


def rotate(image: np.ndarray, degrees: int) -> np.ndarray:
    """Rotate clockwise by a multiple of 90 degrees."""
    degrees = int(degrees) % 360
    if degrees == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if degrees == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    if degrees == 270:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image.copy()


def enhance_for_ocr(image: np.ndarray) -> np.ndarray:
    """Light CLAHE on the luminance channel. Geometry is never changed."""
    if image is None or image.size == 0:
        return image
    img = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    l, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def thumbnail(image: np.ndarray, width: int = 200) -> np.ndarray:
    small, _ = _resize_to_width(image, width)
    return small
