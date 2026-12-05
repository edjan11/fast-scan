from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass
class TextLine:
    text: str
    confidence: float = 0.0
    box: list[list[float]] | None = None
    """Polygon in pixel coordinates, when the engine provides one."""


@dataclass
class OCRResult:
    engine: str
    text: str = ""
    lines: list[TextLine] = field(default_factory=list)
    confidence: float = 0.0
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


class OCREngine(ABC):
    """Common interface for every OCR backend."""

    name: str = "base"

    @abstractmethod
    def is_available(self) -> bool:
        """True when the backend's dependencies/binaries are installed."""

    @abstractmethod
    def recognize(self, image: np.ndarray) -> OCRResult:
        """Read all text from a BGR image."""


class OCRUnavailable(RuntimeError):
    pass
