"""Image loading/encoding and PDF conversion."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

DEFAULT_JPEG_QUALITY = 90


def load_image(source: str | Path | bytes | np.ndarray) -> np.ndarray:
    """Load an image from a path, raw bytes or an existing BGR array."""
    if isinstance(source, np.ndarray):
        return source
    if isinstance(source, (bytes, bytearray, memoryview)):
        data = np.frombuffer(bytes(source), dtype=np.uint8)
    else:
        data = np.fromfile(str(source), dtype=np.uint8)  # works with non-ASCII paths on Windows
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("could not decode image")
    return image


def _jpeg_params(quality: int) -> list[int]:
    quality = max(1, min(100, int(quality)))
    sampling = int(getattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR_420", 0x221111))
    params = [int(cv2.IMWRITE_JPEG_QUALITY), quality, int(cv2.IMWRITE_JPEG_OPTIMIZE), 1]
    if hasattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR"):
        params += [int(cv2.IMWRITE_JPEG_SAMPLING_FACTOR), sampling]
    return params


def encode_jpeg(image: np.ndarray, quality: int = DEFAULT_JPEG_QUALITY) -> bytes:
    """Encode as an optimized JPEG (Huffman optimization + 4:2:0 chroma).

    Text lives in the luma channel, so chroma subsampling costs nothing visible
    while saving space.
    """
    ok, buf = cv2.imencode(".jpg", image, _jpeg_params(quality))
    if not ok:
        raise ValueError("JPEG encoding failed")
    return buf.tobytes()


def encode_png(image: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("PNG encoding failed")
    return buf.tobytes()


def images_to_pdf(images: Iterable[np.ndarray | bytes | str | Path], quality: int = DEFAULT_JPEG_QUALITY) -> bytes:
    """Build a PDF with one page per image (page size = image size at 150 DPI)."""
    import pymupdf as fitz

    doc = fitz.open()
    try:
        for item in images:
            img = load_image(item)
            jpeg = encode_jpeg(img, quality)
            h, w = img.shape[:2]
            page = doc.new_page(width=w * 72 / 150, height=h * 72 / 150)
            page.insert_image(page.rect, stream=jpeg)
        if doc.page_count == 0:
            raise ValueError("no images given")
        return doc.tobytes(deflate=True)
    finally:
        doc.close()


def pdf_to_images(pdf: bytes | str | Path, dpi: int = 200) -> list[np.ndarray]:
    """Render every page of a PDF to a BGR array."""
    import pymupdf as fitz

    doc = fitz.open(stream=bytes(pdf), filetype="pdf") if isinstance(pdf, (bytes, bytearray)) else fitz.open(str(pdf))
    try:
        zoom = dpi / 72.0
        pages = []
        for page in doc:
            pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            code = cv2.COLOR_GRAY2BGR if pix.n == 1 else cv2.COLOR_RGB2BGR
            pages.append(cv2.cvtColor(arr, code))
        return pages
    finally:
        doc.close()
