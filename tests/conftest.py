"""Synthetic test images. No real documents are ever used in this test suite."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

LOREM = [
    "The quick brown fox jumps over",
    "the lazy dog near the river bank",
    "while seven wizards quietly box",
    "and jovial frogs keep the beat.",
    "Pack my box with five dozen jugs",
    "of liquor, said the old sailor.",
]


def make_page(width: int = 850, height: int = 1100) -> np.ndarray:
    """A white 'page' with lines of printed text."""
    page = np.full((height, width, 3), 255, np.uint8)
    y = 120
    for i in range(14):
        cv2.putText(page, LOREM[i % len(LOREM)], (70, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2, cv2.LINE_AA)
        y += 65
    return page


def make_photo(page: np.ndarray | None = None) -> np.ndarray:
    """The page photographed slightly skewed on a dark table, with a soft shadow."""
    page = make_page() if page is None else page
    h, w = page.shape[:2]
    canvas_w, canvas_h = int(w * 1.5), int(h * 1.4)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[180, 120], [180 + w * 0.97, 150], [170 + w, 110 + h], [150, 90 + h * 1.02]])
    photo = cv2.warpPerspective(page, cv2.getPerspectiveTransform(src, dst), (canvas_w, canvas_h), borderValue=(40, 35, 30))
    gradient = np.tile(np.linspace(0.75, 1.0, canvas_w, dtype=np.float32), (canvas_h, 1))[..., None]
    return np.clip(photo.astype(np.float32) * gradient, 0, 255).astype(np.uint8)


@pytest.fixture
def page() -> np.ndarray:
    return make_page()


@pytest.fixture
def photo() -> np.ndarray:
    return make_photo()


@pytest.fixture
def photo_jpeg(photo) -> bytes:
    ok, buf = cv2.imencode(".jpg", photo)
    assert ok
    return buf.tobytes()
