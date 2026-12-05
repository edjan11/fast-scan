"""Tesseract backend (uses the ``tesseract`` binary through subprocess)."""

from __future__ import annotations

import csv
import io
import platform
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from .base import OCREngine, OCRResult, OCRUnavailable, TextLine

_WINDOWS_CANDIDATES = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
)


def find_tesseract(explicit: str = "") -> str:
    if explicit and Path(explicit).exists():
        return explicit
    found = shutil.which("tesseract")
    if found:
        return found
    if platform.system() == "Windows":
        for candidate in _WINDOWS_CANDIDATES:
            if Path(candidate).exists():
                return candidate
    return ""


class TesseractEngine(OCREngine):
    name = "tesseract"

    def __init__(self, lang: str = "eng", cmd: str = "", psm: int = 3, timeout: int = 60) -> None:
        self.lang = lang
        self.cmd = find_tesseract(cmd)
        self.psm = psm
        self.timeout = timeout

    def is_available(self) -> bool:
        return bool(self.cmd)

    def _run(self, image: np.ndarray, *args: str) -> str:
        if not self.is_available():
            raise OCRUnavailable("tesseract binary not found")
        ok, png = cv2.imencode(".png", image)
        if not ok:
            raise ValueError("could not encode image")
        kwargs: dict = {"input": png.tobytes(), "capture_output": True, "timeout": self.timeout}
        if platform.system() == "Windows":
            kwargs["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
        proc = subprocess.run([self.cmd, "stdin", "stdout", *args], **kwargs)
        if proc.returncode != 0:
            raise RuntimeError(f"tesseract failed: {proc.stderr.decode('utf-8', 'replace')[-300:]}")
        return proc.stdout.decode("utf-8", "replace")

    def recognize(self, image: np.ndarray) -> OCRResult:
        t0 = time.perf_counter()
        tsv = self._run(image, "--psm", str(self.psm), "-l", self.lang, "tsv")
        lines: dict[tuple, list[tuple[str, float, tuple[int, int, int, int]]]] = {}
        for row in csv.DictReader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE):
            word = (row.get("text") or "").strip()
            try:
                conf = float(row.get("conf", -1))
            except ValueError:
                conf = -1
            if not word or conf < 0:
                continue
            key = (row["block_num"], row["par_num"], row["line_num"])
            box = (int(row["left"]), int(row["top"]), int(row["width"]), int(row["height"]))
            lines.setdefault(key, []).append((word, conf / 100.0, box))
        out: list[TextLine] = []
        for words in lines.values():
            x0 = min(b[0] for _, _, b in words)
            y0 = min(b[1] for _, _, b in words)
            x1 = max(b[0] + b[2] for _, _, b in words)
            y1 = max(b[1] + b[3] for _, _, b in words)
            out.append(TextLine(
                " ".join(w for w, _, _ in words),
                round(sum(c for _, c, _ in words) / len(words), 4),
                [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
            ))
        conf = sum(line.confidence for line in out) / len(out) if out else 0.0
        return OCRResult(self.name, "\n".join(line.text for line in out), out, round(conf, 4), round((time.perf_counter() - t0) * 1000, 1))

    def detect_orientation(self, image: np.ndarray) -> tuple[int, float]:
        """Tesseract OSD. Returns (clockwise rotation to apply, confidence 0..1)."""
        text = self._run(image, "--psm", "0")
        rotation, confidence = 0, 0.0
        for line in text.splitlines():
            if line.startswith("Rotate:"):
                rotation = int(line.split(":")[1])
            elif line.startswith("Orientation confidence:"):
                # OSD reports an unbounded score; ~15+ is already very reliable.
                confidence = min(1.0, float(line.split(":")[1]) / 15.0)
        return rotation, confidence
