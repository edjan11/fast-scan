"""Hands-free capture from a live camera feed.

Feed frames to :class:`AutoCapture`. It fires (``capture=True``) once the page
is present, framed, sharp, free of hands and still for ``stable_seconds``.
After a capture a *real* page change is required before it fires again, so
the same sheet is never captured twice.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import time

import cv2
import numpy as np

from ..imaging.geometry import detect_page_quad
from ..imaging.quality import skin_occlusion


class CaptureState(str, Enum):
    NO_PAGE = "Place the page"
    HAND = "Remove your hand"
    NOT_FRAMED = "Move back or center the page"
    FOCUSING = "Waiting for focus"
    STABILIZING = "Hold still"
    READY = "Page ready"
    CAPTURED = "Captured"
    TURN_PAGE = "Turn the page"


@dataclass
class FrameAnalysis:
    state: CaptureState
    motion: float
    focus: float
    hand: bool
    page: bool
    framed: bool
    countdown: float | None = None
    capture: bool = False
    corners: np.ndarray | None = None


def _gray_small(frame: np.ndarray, width: int = 480) -> np.ndarray:
    h, w = frame.shape[:2]
    if w > width:
        frame = cv2.resize(frame, (width, max(1, int(h * width / w))), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame


class AutoCapture:
    def __init__(
        self,
        stable_seconds: float = 1.2,
        max_motion: float = 2.4,
        page_change: float = 10.0,
        min_focus: float = 55.0,
        max_hand: float = 0.20,
        change_seconds: float = 0.6,
    ) -> None:
        self.stable_seconds = stable_seconds
        self.max_motion = max_motion
        self.page_change = page_change
        self.min_focus = min_focus
        self.max_hand = max_hand
        self.change_seconds = change_seconds
        self.reset()

    def reset(self) -> None:
        self._prev: np.ndarray | None = None
        self._captured: np.ndarray | None = None
        self._stable_since: float | None = None
        self._change_since: float | None = None
        self._locked = False

    def analyze(self, frame: np.ndarray, now: float | None = None) -> FrameAnalysis:
        now = time.monotonic() if now is None else now
        gray = _gray_small(frame)
        motion = float(cv2.absdiff(gray, self._prev).mean()) if self._prev is not None and self._prev.shape == gray.shape else 999.0
        self._prev = gray

        focus = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        h, w = gray.shape
        center = gray[int(h * 0.05):int(h * 0.95), int(w * 0.08):int(w * 0.92)]
        page = bool(center.size and center.mean() >= 60 and center.std() >= 18)
        corners = detect_page_quad(frame, work_width=480)
        framed = True
        if corners is not None:
            page = True
            m = 0.018
            framed = bool(corners[:, 0].min() > m and corners[:, 1].min() > m and corners[:, 0].max() < 1 - m and corners[:, 1].max() < 1 - m)
        hand = skin_occlusion(frame) >= self.max_hand

        def result(state: CaptureState, countdown: float | None = None, capture: bool = False) -> FrameAnalysis:
            return FrameAnalysis(state, motion, focus, hand, page, framed, countdown, capture, corners)

        if self._locked:
            if hand:
                self._change_since = None
                return result(CaptureState.HAND)
            if not page:
                self._change_since = None
                return result(CaptureState.TURN_PAGE)
            change = float(cv2.absdiff(gray, self._captured).mean()) if self._captured is not None and self._captured.shape == gray.shape else 999.0
            # Unlock only with a NEW page that stays present and still.
            if change >= self.page_change and motion <= self.max_motion:
                if self._change_since is None:
                    self._change_since = now
                    return result(CaptureState.TURN_PAGE)
                if now - self._change_since < self.change_seconds:
                    return result(CaptureState.TURN_PAGE)
                self._locked = False
                self._change_since = None
                self._captured = None
                self._stable_since = None
            else:
                self._change_since = None
                return result(CaptureState.TURN_PAGE)

        for failed, state in (
            (not page, CaptureState.NO_PAGE),
            (hand, CaptureState.HAND),
            (not framed, CaptureState.NOT_FRAMED),
            (focus < self.min_focus, CaptureState.FOCUSING),
            (motion > self.max_motion, CaptureState.STABILIZING),
        ):
            if failed:
                self._stable_since = None
                return result(state)

        if self._stable_since is None:
            self._stable_since = now
        remaining = max(0.0, self.stable_seconds - (now - self._stable_since))
        if remaining > 0:
            return result(CaptureState.READY, countdown=remaining)

        self._locked = True
        self._captured = gray.copy()
        self._stable_since = None
        return result(CaptureState.CAPTURED, countdown=0.0, capture=True)
