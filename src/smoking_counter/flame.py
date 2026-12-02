"""Flame / lighter blob detection.

A lit lighter shows up as a small, bright blob: an overexposed, almost white
core with a yellow-orange rim. This module looks for such a blob inside a
region of interest (ROI) around the mouth and the hands, so lamps, screens
and orange objects elsewhere in the frame are ignored.

Pipeline for one frame:

1. :func:`flame_roi` builds the ROI from the landmarks, scaled by the face
   width: a square around the mouth plus the boxes of hands near the face.
2. The ROI is converted to HSV. A pixel is a candidate when it is
   flame-colored (inside one of ``hsv_ranges``) or very bright (the white
   core, ``V >= core_value``).
3. Connected components of the candidate mask are filtered by:

   * area (``min_blob_area`` to ``max_blob_area`` pixels, at capture resolution),
   * peak brightness (``V >= min_peak_value`` somewhere in the blob),
   * color (at least ``min_color_fraction`` of the pixels flame-colored, which
     rejects pure white glare from glasses, teeth or a white wall),
   * compactness (blob area / bounding box area ``>= min_fill_ratio``, which
     rejects thin lines and edges).

4. The best remaining blob is returned with a heuristic confidence in [0, 1].

Limitations: electronic (arc or plasma) lighters have no flame and are not
detected. A flame that is fully hidden by the hand is not detected. There is
no temporal (flicker) check yet.

This module uses OpenCV and NumPy only; it does not import MediaPipe.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from smoking_counter.landmarks import FaceLandmarks, HandLandmarks

Box = tuple[int, int, int, int]
"""Pixel box (x0, y0, x1, y1), x1 and y1 exclusive."""

HSVBound = tuple[int, int, int]

NEAR_FACE_WIDTHS = 1.5
"""Hands farther than this from the mouth (in face widths) are not in the ROI."""


def _clip_box(x0: float, y0: float, x1: float, y1: float, width: int, height: int) -> Box | None:
    box = (
        max(0, int(np.floor(x0))),
        max(0, int(np.floor(y0))),
        min(width, int(np.ceil(x1))),
        min(height, int(np.ceil(y1))),
    )
    if box[2] - box[0] < 2 or box[3] - box[1] < 2:
        return None
    return box


def flame_roi(
    face: FaceLandmarks | None,
    hands: Sequence[HandLandmarks],
    frame_size: tuple[int, int],
    mouth_face_widths: float = 1.0,
    hand_margin_face_widths: float = 0.5,
) -> Box | None:
    """Region where a lighter flame is searched for.

    Args:
        face: Face landmarks, or None when the face is not visible.
        hands: Detected hands.
        frame_size: ``(width, height)`` of the frame in pixels.
        mouth_face_widths: Half size of the square around the mouth, in face widths.
        hand_margin_face_widths: Margin added around each hand box, in face widths.

    Returns:
        The union box of the mouth square and the boxes of hands near the
        face, clipped to the frame. Without a face, the hand boxes with a
        margin of half the hand size. None when there is nothing to search.
    """
    width, height = frame_size
    boxes: list[tuple[float, float, float, float]] = []
    if face is not None and face.width > 1:
        m, fw = face.mouth_center, face.width
        half = mouth_face_widths * fw
        boxes.append((m.x - half, m.y - half, m.x + half, m.y + half))
        margin = hand_margin_face_widths * fw
        for hand in hands:
            if min(p.distance(m) for p in hand.points) / fw > NEAR_FACE_WIDTHS:
                continue
            xs, ys = [p.x for p in hand.points], [p.y for p in hand.points]
            boxes.append((min(xs) - margin, min(ys) - margin, max(xs) + margin, max(ys) + margin))
    else:
        for hand in hands:
            xs, ys = [p.x for p in hand.points], [p.y for p in hand.points]
            margin = 0.5 * max(max(xs) - min(xs), max(ys) - min(ys))
            boxes.append((min(xs) - margin, min(ys) - margin, max(xs) + margin, max(ys) + margin))
    if not boxes:
        return None
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes)
    y1 = max(b[3] for b in boxes)
    return _clip_box(x0, y0, x1, y1, width, height)


@dataclass(frozen=True)
class FlameBlob:
    """One flame-like blob, in full-frame pixel coordinates."""

    area: int
    bbox: Box
    peak_value: int
    color_fraction: float
    fill_ratio: float
    confidence: float


@dataclass(frozen=True)
class FlameResult:
    """Flame detection result for one frame."""

    present: bool
    blob: FlameBlob | None
    roi: Box | None
    candidates: int
    """Number of connected components before filtering (for diagnostics)."""
    processing_ms: float

    @property
    def area(self) -> int:
        return self.blob.area if self.blob else 0

    @property
    def peak_value(self) -> int:
        return self.blob.peak_value if self.blob else 0

    @property
    def confidence(self) -> float:
        return self.blob.confidence if self.blob else 0.0


NO_FLAME = FlameResult(present=False, blob=None, roi=None, candidates=0, processing_ms=0.0)


class FlameDetector:
    """Find a lighter flame inside a region of interest.

    Args:
        hsv_ranges: Flame colors as ``(lower, upper)`` HSV bounds (OpenCV scale:
            H 0-179, S and V 0-255).
        min_blob_area: Smallest accepted blob, in pixels.
        max_blob_area: Largest accepted blob, in pixels.
        core_value: Pixels with ``V >= core_value`` are candidates whatever
            their color (the overexposed flame core).
        min_peak_value: The brightest pixel of a blob must reach this V.
        min_color_fraction: Fraction of blob pixels that must be flame-colored.
        min_fill_ratio: Blob area / bounding box area must reach this.
        min_confidence: Blobs below this confidence are rejected.
    """

    def __init__(
        self,
        hsv_ranges: Sequence[tuple[HSVBound, HSVBound]] = (((0, 120, 200), (35, 255, 255)),),
        min_blob_area: int = 4,
        max_blob_area: int = 1500,
        core_value: int = 245,
        min_peak_value: int = 240,
        min_color_fraction: float = 0.2,
        min_fill_ratio: float = 0.3,
        min_confidence: float = 0.0,
    ) -> None:
        if not hsv_ranges:
            raise ValueError("hsv_ranges must not be empty")
        if not 1 <= min_blob_area <= max_blob_area:
            raise ValueError("need 1 <= min_blob_area <= max_blob_area")
        if not (0 <= core_value <= 255 and 0 <= min_peak_value <= 255):
            raise ValueError("core_value and min_peak_value must be 0-255")
        for name, v in (
            ("min_color_fraction", min_color_fraction),
            ("min_fill_ratio", min_fill_ratio),
            ("min_confidence", min_confidence),
        ):
            if not 0 <= v <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        self.hsv_ranges = [
            (np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8)) for lo, hi in hsv_ranges
        ]
        self.min_blob_area = min_blob_area
        self.max_blob_area = max_blob_area
        self.core_value = core_value
        self.min_peak_value = min_peak_value
        self.min_color_fraction = min_color_fraction
        self.min_fill_ratio = min_fill_ratio
        self.min_confidence = min_confidence

    def detect(self, image: np.ndarray, roi: Box | None) -> FlameResult:
        """Look for a flame in ``image`` (BGR) inside ``roi``."""
        if roi is None:
            return NO_FLAME
        t0 = time.perf_counter()
        x0, y0, x1, y1 = roi
        patch = image[y0:y1, x0:x1]
        if patch.size == 0:
            return NO_FLAME
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        color = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lo, hi in self.hsv_ranges:
            color |= cv2.inRange(hsv, lo, hi)
        value = hsv[:, :, 2]
        mask = color | np.where(value >= self.core_value, 255, 0).astype(np.uint8)

        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        best: FlameBlob | None = None
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if not self.min_blob_area <= area <= self.max_blob_area:
                continue
            bx, by = int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP])
            bw, bh = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
            fill = area / (bw * bh)
            if fill < self.min_fill_ratio:
                continue
            sub = labels[by : by + bh, bx : bx + bw] == i
            peak = int(value[by : by + bh, bx : bx + bw][sub].max())
            if peak < self.min_peak_value:
                continue
            color_fraction = float(np.count_nonzero(color[by : by + bh, bx : bx + bw][sub])) / area
            if color_fraction < self.min_color_fraction:
                continue
            confidence = self._confidence(peak, color_fraction, fill)
            if confidence < self.min_confidence:
                continue
            if best is None or confidence > best.confidence:
                best = FlameBlob(
                    area=area,
                    bbox=(x0 + bx, y0 + by, x0 + bx + bw, y0 + by + bh),
                    peak_value=peak,
                    color_fraction=color_fraction,
                    fill_ratio=fill,
                    confidence=confidence,
                )
        ms = (time.perf_counter() - t0) * 1000
        return FlameResult(
            present=best is not None, blob=best, roi=roi, candidates=n - 1, processing_ms=ms
        )

    def _confidence(self, peak: int, color_fraction: float, fill: float) -> float:
        """Mean of three scores in [0, 1]: brightness, color and compactness.

        Each score is 0 at its threshold and 1 well above it, so a blob that
        only just passes every filter gets a low confidence.
        """
        span = max(255 - self.min_peak_value, 1)
        brightness = min(1.0, (peak - self.min_peak_value) / span)
        color = min(1.0, color_fraction / 0.6)
        compact = min(1.0, fill / 0.6)
        return round((brightness + color + compact) / 3, 3)
