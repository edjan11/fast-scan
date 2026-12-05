import cv2
import numpy as np
import pytest

from fastscan.imaging import (
    OrientationDetector,
    assess_quality,
    detect_page_quad,
    flatten_page,
    images_to_pdf,
    load_image,
    pdf_to_images,
    rotate,
)
from fastscan.imaging.io import encode_jpeg
from fastscan.imaging.orientation import layout_score


def test_detects_page_in_photo(photo):
    quad = detect_page_quad(photo)
    assert quad is not None
    assert quad.shape == (4, 2)
    assert (quad >= 0).all() and (quad <= 1).all()


def test_no_page_on_blank_frame():
    assert detect_page_quad(np.full((600, 800, 3), 128, np.uint8)) is None


def test_flatten_crops_and_whitens(photo):
    result = flatten_page(photo)
    assert result.applied
    h, w = result.image.shape[:2]
    assert h < photo.shape[0] and w < photo.shape[1]
    assert 0.6 < w / h < 1.0  # portrait page, like the original 850x1100
    # Shadow removed: paper (bright pixels) should be close to white everywhere.
    gray = cv2.cvtColor(result.image, cv2.COLOR_BGR2GRAY)
    left, right = gray[:, : w // 4], gray[:, -w // 4 :]
    assert abs(float(np.median(left)) - float(np.median(right))) < 15


def test_flatten_is_noop_without_page():
    img = np.full((400, 400, 3), 200, np.uint8)
    result = flatten_page(img)
    assert not result.applied
    assert result.image is img


@pytest.mark.parametrize("degrees", [90, 270])
def test_layout_finds_the_text_axis(page, degrees):
    assert layout_score(page) > layout_score(rotate(page, degrees))


def test_orientation_keeps_upright_page(page):
    result = OrientationDetector().detect(page)
    assert result.rotation == 0


def test_orientation_uses_readability_to_flip(page):
    upside_down = rotate(page, 180)
    # Fake OCR scorer: "readable" only when the page is upright again.
    scorer = lambda img: 1.0 if np.array_equal(img, page) else 0.1  # noqa: E731
    result = OrientationDetector(readability=scorer).detect(upside_down)
    assert result.rotation == 180
    assert not result.needs_review


def test_quality_good_page_is_ok(page):
    report = assess_quality(page)
    assert not report.blank
    assert report.focus_status in ("ok", "warning")


def test_quality_flags_blur(page):
    blurry = cv2.GaussianBlur(page, (51, 51), 0)
    report = assess_quality(blurry)
    assert report.retake
    assert "image is blurry" in report.reasons


def test_quality_flags_dark(page):
    report = assess_quality((page * 0.12).astype(np.uint8))
    assert report.exposure_status == "review"


def test_quality_flags_blank():
    report = assess_quality(np.full((800, 600, 3), 250, np.uint8))
    assert report.blank and report.status == "fail"


def test_jpeg_roundtrip(page):
    data = encode_jpeg(page)
    assert data[:2] == b"\xff\xd8"
    assert load_image(data).shape == page.shape


def test_pdf_roundtrip(page):
    pdf = images_to_pdf([page, rotate(page, 90)])
    assert pdf.startswith(b"%PDF")
    pages = pdf_to_images(pdf, dpi=72)
    assert len(pages) == 2
