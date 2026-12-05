"""Photo quality checks for document capture.

Each detector is cheap (it works on a downscaled copy) and returns a status:
``ok``, ``warning``, ``review`` or ``fail``. :func:`assess_quality` combines
them and lists human-readable reasons to retake the photo.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from .geometry import detect_page_quad, page_touches_border, to_gray

BLUR_FAIL = 50
BLUR_REVIEW = 100
BLUR_WARNING = 200
DARK_MEDIAN = 40
EMPTY_STD = 15
BORDER_FRACTION = 0.05
GLARE_BLOWOUT = 248
GLARE_LOCAL_STD = 12
GLARE_WARNING = 0.01
GLARE_STRONG = 0.03
# A well-lit white page legitimately sits around 250-255 while ink keeps local
# contrast. What actually destroys content is a *flat* region at 252+ with no
# local variation, so that is what we measure as "washed out".
WASHED_MIN = 252
WASHED_STD = 10
WASHED_REVIEW = 0.15
WASHED_WARNING = 0.05
BRIGHT_WARNING = 250
BRIGHT_REVIEW = 253
HAND_REVIEW = 0.20

_ORDER = {"ok": 0, "warning": 1, "review": 2, "fail": 3}


def _downscale(image: np.ndarray, width: int) -> np.ndarray:
    h, w = image.shape[:2]
    scale = min(1.0, width / max(1, w))
    if scale >= 1.0:
        return image
    return cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)


def _local_std(gray: np.ndarray, k: int = 15) -> np.ndarray:
    g = gray.astype(np.float32)
    mean = cv2.boxFilter(g, -1, (k, k))
    mean2 = cv2.boxFilter(g * g, -1, (k, k))
    return np.sqrt(np.maximum(mean2 - mean * mean, 0))


def check_focus(image: np.ndarray) -> tuple[float, str]:
    """Variance of the Laplacian: low values mean a blurry photo."""
    value = float(cv2.Laplacian(to_gray(image), cv2.CV_64F).var())
    if value < BLUR_FAIL:
        return value, "fail"
    if value < BLUR_REVIEW:
        return value, "review"
    if value < BLUR_WARNING:
        return value, "warning"
    return value, "ok"


def washed_out_map(gray: np.ndarray) -> np.ndarray:
    """Boolean map of pixels that are clipped *and* textureless."""
    small = _downscale(gray, 800)
    mask = (small >= WASHED_MIN) & (_local_std(small) < WASHED_STD)
    if mask.shape != gray.shape:
        mask = cv2.resize(mask.astype(np.uint8), (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    return mask


def page_mask(image: np.ndarray) -> np.ndarray | None:
    """0/255 mask of the detected page, or ``None`` when no page outline is found."""
    quad = detect_page_quad(image)
    if quad is None:
        return None
    h, w = image.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.column_stack([quad[:, 0] * w, quad[:, 1] * h]).astype(np.int32)], 255)
    return mask


def check_exposure(image: np.ndarray, mask: np.ndarray | None = None) -> tuple[float, str]:
    """Exposure of the page itself. With a page mask the table/background around
    the sheet no longer drags the reading down."""
    gray = to_gray(image)
    region = mask > 0 if mask is not None and mask.shape == gray.shape and mask.any() else None
    median = float(np.percentile(gray[region] if region is not None else gray, 50))
    washed_map = washed_out_map(gray)
    washed = float(washed_map[region].mean()) if region is not None else float(washed_map.mean())
    if median < DARK_MEDIAN or washed >= WASHED_REVIEW or median >= BRIGHT_REVIEW:
        return median, "review"
    if median < 80 or washed >= WASHED_WARNING or median >= BRIGHT_WARNING:
        return median, "warning"
    return median, "ok"


def check_framing(image: np.ndarray) -> str:
    """Dark bands on the edges usually mean the page is not filling the frame."""
    gray = to_gray(image)
    h, w = gray.shape
    bh, bw = max(1, int(h * BORDER_FRACTION)), max(1, int(w * BORDER_FRACTION))
    borders = [gray[:bh].mean(), gray[h - bh:].mean(), gray[:, :bw].mean(), gray[:, w - bw:].mean()]
    dark = sum(1 for b in borders if b < 30)
    return "review" if dark >= 2 else ("warning" if dark == 1 else "ok")


def is_blank(image: np.ndarray) -> bool:
    return float(to_gray(image).std()) < EMPTY_STD


def skin_occlusion(image: np.ndarray) -> float:
    """Fraction of the frame covered by the largest skin-coloured blob (a hand)."""
    small = _downscale(image, 480)
    if small.ndim == 2:
        return 0.0
    _, cr, cb = cv2.split(cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb))
    _, sat, val = cv2.split(cv2.cvtColor(small, cv2.COLOR_BGR2HSV))
    _, green, red = cv2.split(small)
    mask = (
        (cr >= 132) & (cr <= 185) & (cb >= 75) & (cb <= 140)
        & (sat >= 35) & (val >= 45) & (red.astype(np.int16) > green.astype(np.int16) + 5)
    ).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return 0.0
    return int(stats[1:, cv2.CC_STAT_AREA].max()) / float(max(1, small.shape[0] * small.shape[1]))


def check_glare(image: np.ndarray) -> tuple[float, str]:
    """Specular reflection: a compact, textureless blob of blown-out pixels."""
    gray = to_gray(_downscale(image, 800))
    high = gray >= GLARE_BLOWOUT
    if float(high.mean()) < GLARE_WARNING * 0.1:
        return 0.0, "ok"
    blob = (high & (_local_std(gray) < GLARE_LOCAL_STD)).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(blob, connectivity=8)
    if n <= 1:
        return 0.0, "ok"
    frac = int(stats[1:, cv2.CC_STAT_AREA].max()) / float(max(1, gray.size))
    if GLARE_STRONG <= frac < 0.95:
        return round(frac, 4), "review"
    if frac >= GLARE_WARNING:
        return round(frac, 4), "warning"
    return round(frac, 4), "ok"


@dataclass
class QualityReport:
    status: str
    focus: float
    focus_status: str
    exposure: float
    exposure_status: str
    framing_status: str
    glare: float
    glare_status: str
    occlusion: float
    blank: bool
    cropped: bool
    retake: bool
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def assess_quality(image: np.ndarray, *, require_margins: bool = False) -> QualityReport:
    """Run every check and return a combined :class:`QualityReport`."""
    if image is None or image.size == 0:
        return QualityReport("fail", 0, "fail", 0, "fail", "fail", 0, "fail", 0, True, False, True, ["empty image"])
    img = _downscale(image, 1200)
    mask = page_mask(img)
    focus, focus_s = check_focus(img)
    expo, expo_s = check_exposure(img, mask)
    # A detected page outline means the sheet is framed, even with a dark table around it.
    framing = "ok" if mask is not None else check_framing(img)
    glare, glare_s = check_glare(img)
    occlusion = skin_occlusion(img)
    blank = is_blank(img)
    cropped = page_touches_border(img) if require_margins else False

    reasons: list[str] = []
    if focus_s in ("fail", "review"):
        reasons.append("image is blurry")
    if expo_s == "review":
        reasons.append("bad exposure (too dark or washed out)")
    if framing == "review":
        reasons.append("page does not fill the frame")
    if glare_s == "review":
        reasons.append("strong glare on the page")
    if occlusion >= HAND_REVIEW:
        reasons.append("hand or object covering the page")
    if cropped:
        reasons.append("page edge is cut off")

    status = max([focus_s, expo_s, framing, glare_s], key=_ORDER.__getitem__)
    if blank:
        status = "fail"
        reasons.append("page looks blank")
    if reasons and status == "ok":
        status = "review"
    return QualityReport(
        status=status,
        focus=round(focus, 2),
        focus_status=focus_s,
        exposure=round(expo, 2),
        exposure_status=expo_s,
        framing_status=framing,
        glare=glare,
        glare_status=glare_s,
        occlusion=round(occlusion, 3),
        blank=blank,
        cropped=cropped,
        retake=bool(reasons),
        reasons=reasons,
    )
