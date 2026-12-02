"""Optional debug overlay window for development and calibration.

:func:`draw_overlay` draws on a **copy** of the frame: hand landmarks, the
face box and mouth point, the flame search region (ROI), the flame blob, and a
text panel with FPS, motion gate, hand-to-mouth distance, flame values and the
state of the event state machine.

:class:`OverlayWindow` shows it with ``cv2.imshow``. The window is created
only when the overlay is enabled (``debug.overlay: true`` or
``smoking-counter run --debug``) and closes on ``q``, ``Esc`` or the window's
close button.

This module never writes images to disk: there is no ``imwrite`` here, and the
overlay only ever lives in memory and in the window.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import cv2
import numpy as np

from smoking_counter.event_fsm import State
from smoking_counter.features import ProximityFeature
from smoking_counter.flame import FlameResult
from smoking_counter.landmarks import FrameLandmarks, HandLandmarks, Point

WINDOW_NAME = "smoking-counter debug (q to quit)"

# MediaPipe Hands skeleton: wrist (0), thumb (1-4), index (5-8), middle (9-12),
# ring (13-16), little finger (17-20).
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)  # fmt: skip

# BGR colors
GREEN = (80, 220, 80)
WHITE = (255, 255, 255)
GRAY = (160, 160, 160)
RED = (60, 60, 255)
YELLOW = (0, 220, 255)
ORANGE = (0, 140, 255)
CYAN = (255, 220, 0)
MAGENTA = (255, 80, 255)

STATE_COLORS = {
    State.IDLE: GRAY,
    State.HAND_NEAR: CYAN,
    State.CANDIDATE: YELLOW,
    State.COOLDOWN: MAGENTA,
}


@dataclass(frozen=True)
class OverlayInfo:
    """Everything the overlay shows for one frame."""

    fps: float
    gate_open: bool
    motion_ratio: float
    inferred: bool
    """True when landmark detection ran on this frame."""
    landmarks: FrameLandmarks | None
    feature: ProximityFeature | None
    flame: FlameResult | None
    state: State
    events: int
    hand_threshold: float = 0.6
    """Hand-to-mouth threshold, drawn as a circle around the mouth."""


def _pt(p: Point) -> tuple[int, int]:
    return int(round(p.x)), int(round(p.y))


def _draw_hand(img: np.ndarray, hand: HandLandmarks) -> None:
    for a, b in HAND_CONNECTIONS:
        cv2.line(img, _pt(hand.points[a]), _pt(hand.points[b]), GREEN, 1, cv2.LINE_AA)
    for p in hand.points:
        cv2.circle(img, _pt(p), 2, WHITE, -1, cv2.LINE_AA)
    for p in hand.fingertips:
        cv2.circle(img, _pt(p), 3, GREEN, -1, cv2.LINE_AA)
    cv2.drawMarker(img, _pt(hand.palm_center), GREEN, cv2.MARKER_CROSS, 8, 1)


def _text_panel(img: np.ndarray, lines: list[tuple[str, tuple[int, int, int]]]) -> None:
    font, scale, thickness, line_h = cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1, 17
    width = max(cv2.getTextSize(t, font, scale, thickness)[0][0] for t, _ in lines) + 12
    height = line_h * len(lines) + 8
    region = img[0:height, 0:width]
    # Darken the panel area so the text is readable on any background.
    region[:] = (region * 0.35).astype(np.uint8)
    for i, (text, color) in enumerate(lines):
        y = 4 + line_h * (i + 1) - 4
        cv2.putText(img, text, (6, y), font, scale, color, thickness, cv2.LINE_AA)


def draw_overlay(image: np.ndarray, info: OverlayInfo) -> np.ndarray:
    """Return an annotated copy of ``image`` (BGR). ``image`` is not modified."""
    img = image.copy()
    lm = info.landmarks
    feature = info.feature
    face = feature.face if feature is not None and feature.face is not None else None
    if face is None and lm is not None:
        face = lm.face

    if lm is not None:
        for hand in lm.hands:
            _draw_hand(img, hand)
    if face is not None:
        x0, y0, x1, y1 = (int(round(v)) for v in face.bbox)
        color = GRAY if feature is not None and feature.used_face_memory else WHITE
        cv2.rectangle(img, (x0, y0), (x1, y1), color, 1)
        cv2.line(img, _pt(face.face_left), _pt(face.face_right), color, 1)
        mouth = _pt(face.mouth_center)
        near = feature is not None and feature.near
        radius = int(round(info.hand_threshold * face.width))
        cv2.circle(img, mouth, radius, RED if near else GRAY, 1, cv2.LINE_AA)
        cv2.circle(img, mouth, 4, RED, -1, cv2.LINE_AA)

    flame = info.flame
    if flame is not None and flame.roi is not None:
        x0, y0, x1, y1 = flame.roi
        cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), YELLOW, 1)
    if flame is not None and flame.blob is not None:
        x0, y0, x1, y1 = flame.blob.bbox
        cv2.rectangle(img, (x0 - 2, y0 - 2), (x1 + 1, y1 + 1), ORANGE, 2)
        label = f"flame {flame.confidence:.2f}"
        cv2.putText(img, label, (x0, max(12, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, ORANGE, 1)

    gate = "open" if info.gate_open else "closed"
    lines = [
        (f"fps {info.fps:4.1f}  gate {gate} ({info.motion_ratio:.3f})", WHITE),
        ("landmarks: " + ("yes" if info.inferred else "skipped (static)"), WHITE),
    ]
    if feature is not None and feature.smoothed is not None:
        near = "AT MOUTH" if feature.near else "away"
        lines.append(
            (
                f"hand-mouth {feature.smoothed:.2f} face widths  {near}",
                RED if feature.near else WHITE,
            )
        )
    else:
        lines.append(("hand-mouth -", GRAY))
    if flame is not None and flame.present:
        lines.append(
            (
                f"flame area {flame.area}px  peak {flame.peak_value}  conf {flame.confidence:.2f}",
                ORANGE,
            )
        )
    else:
        lines.append(("flame -", GRAY))
    lines.append(
        (f"state {info.state.value.upper()}  events {info.events}", STATE_COLORS[info.state])
    )
    _text_panel(img, lines)
    return img


class OverlayWindow:
    """An OpenCV window that shows overlay frames.

    The window is created on the first :meth:`show`, so constructing this
    object opens nothing. Images are only displayed, never saved.

    With ``threaded=True`` (the default) the window lives in its own thread:
    :meth:`show` only hands over the newest frame and returns at once, so the
    detection loop does not wait for ``imshow``/``waitKey`` (about 10 ms per
    frame on Windows). Frames arriving faster than the window can show them
    are skipped. With ``threaded=False`` everything runs in the caller's
    thread (used in tests).
    """

    default_threaded = True

    def __init__(self, name: str = WINDOW_NAME, threaded: bool | None = None) -> None:
        self.name = name
        self.threaded = self.default_threaded if threaded is None else threaded
        self._opened = False
        self._closed_by_user = False
        self._frame: np.ndarray | None = None
        self._cond = threading.Condition()
        self._stop = False
        self._thread: threading.Thread | None = None
        self.frames_shown = 0

    @property
    def opened(self) -> bool:
        return self._opened

    def show(self, image: np.ndarray) -> bool:
        """Display ``image``. Returns False once the user asked to close the window."""
        if self._closed_by_user:
            return False
        if not self.threaded:
            return self._display(image)
        with self._cond:
            self._frame = image
            self._cond.notify()
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="overlay", daemon=True)
            self._thread.start()
        return not self._closed_by_user

    def _display(self, image: np.ndarray) -> bool:
        if not self._opened:
            cv2.namedWindow(self.name, cv2.WINDOW_AUTOSIZE)
            self._opened = True
        cv2.imshow(self.name, image)
        self.frames_shown += 1
        key = cv2.waitKey(1) & 0xFF
        # q or Esc, or the close button (X), which makes the window invisible.
        if key in (ord("q"), ord("Q"), 27) or (
            cv2.getWindowProperty(self.name, cv2.WND_PROP_VISIBLE) < 1
        ):
            self._closed_by_user = True
        return not self._closed_by_user

    def _loop(self) -> None:
        """GUI thread: every window call happens here."""
        while True:
            with self._cond:
                while self._frame is None and not self._stop:
                    self._cond.wait(timeout=0.05)
                    if self._frame is None and self._opened and not self._stop:
                        break  # no new frame: still pump window events below
                if self._stop:
                    break
                frame, self._frame = self._frame, None
            if frame is not None:
                if not self._display(frame):
                    break
            elif self._opened:
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    self._closed_by_user = True
                    break
        self._destroy()

    def _destroy(self) -> None:
        if self._opened:
            cv2.destroyWindow(self.name)
            cv2.waitKey(1)  # let the GUI process the close
            self._opened = False

    def close(self, timeout: float = 5.0) -> None:
        """Close the window and wait for the GUI thread to finish."""
        thread = self._thread
        if thread is not None:
            with self._cond:
                self._stop = True
                self._cond.notify_all()
            thread.join(timeout=timeout)
            if thread.is_alive():
                raise RuntimeError(f"overlay window thread did not stop within {timeout} s")
            self._thread = None
        else:
            self._destroy()
