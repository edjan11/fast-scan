"""Vision-language model backend over any OpenAI-compatible API.

Works with local servers (Ollama, vLLM, LM Studio, llama.cpp) or hosted APIs.
Configure with ``FASTSCAN_VLM_URL``, ``FASTSCAN_VLM_MODEL`` and, if needed,
``FASTSCAN_VLM_API_KEY``. Nothing is hard-coded.
"""

from __future__ import annotations

import base64
import importlib.util
import time

import cv2
import numpy as np

from .base import OCREngine, OCRResult, OCRUnavailable, TextLine

DEFAULT_PROMPT = (
    "Transcribe all text in this image exactly as written, preserving line breaks. "
    "Do not add explanations, translations or text that is not visible. "
    "If a word is illegible, write [illegible]."
)


class VLMEngine(OCREngine):
    name = "vlm"

    def __init__(
        self,
        url: str = "",
        model: str = "",
        api_key: str = "",
        prompt: str = DEFAULT_PROMPT,
        max_side: int = 1600,
        timeout: float = 120.0,
    ) -> None:
        self.url = url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.prompt = prompt
        self.max_side = max_side
        self.timeout = timeout

    def is_available(self) -> bool:
        return bool(self.url and self.model) and importlib.util.find_spec("httpx") is not None

    def _encode(self, image: np.ndarray) -> str:
        h, w = image.shape[:2]
        scale = min(1.0, self.max_side / max(h, w))
        if scale < 1.0:
            image = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            raise ValueError("could not encode image")
        return base64.b64encode(buf.tobytes()).decode("ascii")

    def recognize(self, image: np.ndarray) -> OCRResult:
        if not self.is_available():
            raise OCRUnavailable("set FASTSCAN_VLM_URL and FASTSCAN_VLM_MODEL and install 'fast-scan[vlm]'")
        import httpx

        t0 = time.perf_counter()
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": self.prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{self._encode(image)}"}},
                ],
            }],
        }
        resp = httpx.post(f"{self.url}/chat/completions", json=payload, headers=headers, timeout=self.timeout)
        resp.raise_for_status()
        text = (resp.json()["choices"][0]["message"]["content"] or "").strip()
        if text.startswith("```"):
            text = text.strip("`").split("\n", 1)[-1].strip()
        lines = [TextLine(line, 0.0) for line in text.splitlines() if line.strip()]
        # VLMs do not report confidence; 0.0 means "unknown", not "bad".
        return OCRResult(self.name, text, lines, 0.0, round((time.perf_counter() - t0) * 1000, 1))
