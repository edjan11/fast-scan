"""Runtime configuration, read from environment variables (``FASTSCAN_*``)."""

from __future__ import annotations

from dataclasses import dataclass
import os


def _env(name: str, default: str = "") -> str:
    return os.environ.get(f"FASTSCAN_{name}", default).strip()


@dataclass(frozen=True)
class Settings:
    ocr_lang: str = "eng"
    """Tesseract language code(s), e.g. ``eng`` or ``por+eng``."""
    tesseract_cmd: str = ""
    """Path to the tesseract binary; empty = look it up on PATH."""
    vlm_url: str = ""
    """Base URL of an OpenAI-compatible vision endpoint (e.g. Ollama, vLLM, LM Studio)."""
    vlm_model: str = ""
    vlm_api_key: str = ""
    max_upload_mb: int = 25
    jpeg_quality: int = 90

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            ocr_lang=_env("OCR_LANG", "eng"),
            tesseract_cmd=_env("TESSERACT_CMD"),
            vlm_url=_env("VLM_URL"),
            vlm_model=_env("VLM_MODEL"),
            vlm_api_key=_env("VLM_API_KEY"),
            max_upload_mb=int(_env("MAX_UPLOAD_MB", "25") or 25),
            jpeg_quality=int(_env("JPEG_QUALITY", "90") or 90),
        )
