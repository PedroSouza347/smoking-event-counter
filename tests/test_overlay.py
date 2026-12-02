"""Tests for smoking_counter.overlay. No real window is opened: the OpenCV
GUI functions are replaced by fakes."""

from __future__ import annotations

import inspect
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from smoking_counter import overlay as overlay_module
from smoking_counter.cli import EXIT_OK, main
from smoking_counter.event_fsm import State
from smoking_counter.features import ProximityTracker
from smoking_counter.flame import FlameBlob, FlameResult
from smoking_counter.landmarks import FrameLandmarks, Point
from smoking_counter.overlay import OverlayInfo, OverlayWindow, draw_overlay

DEFAULT_YAML = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
MOUTH = Point(320.0, 260.0)


class FakeGui:
    """Records OpenCV GUI calls instead of opening windows."""

    def __init__(self, keys: list[int] | None = None, visible: float = 1.0) -> None:
        self.keys = list(keys or [])
        self.visible = visible
        self.created: list[str] = []
        self.shown = 0
        self.destroyed: list[str] = []

    def install(self, monkeypatch: pytest.MonkeyPatch) -> FakeGui:
        monkeypatch.setattr(cv2, "namedWindow", lambda name, *a: self.created.append(name))
        monkeypatch.setattr(cv2, "imshow", self._imshow)
        monkeypatch.setattr(cv2, "waitKey", lambda *a: self.keys.pop(0) if self.keys else -1)
        monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: self.visible)
        monkeypatch.setattr(cv2, "destroyWindow", lambda name: self.destroyed.append(name))
        monkeypatch.setattr(cv2, "imwrite", _forbidden)
        return self

    def _imshow(self, name: str, image: np.ndarray) -> None:
        assert name in self.created
        assert image.ndim == 3
        self.shown += 1


def _forbidden(*args, **kwargs):
    raise AssertionError("the overlay must never write images")


@pytest.fixture(autouse=True)
def _in_tmp_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    # Deterministic: show frames in the caller's thread unless a test asks otherwise.
    monkeypatch.setattr(OverlayWindow, "default_threaded", False)


@pytest.fixture(autouse=True)
def _no_leaked_gui_thread():
    """Every test must stop the GUI threads it started, before the fake GUI is removed."""
    yield
    leaked = [t for t in threading.enumerate() if t.name == "overlay" and t.is_alive()]
    assert not leaked, f"overlay threads still running: {leaked}"


def _info(**overrides) -> OverlayInfo:
    values = dict(
        fps=15.0,
        gate_open=True,
        motion_ratio=0.05,
        inferred=False,
        landmarks=None,
        feature=None,
        flame=None,
        state=State.IDLE,
        events=0,
    )
    values.update(overrides)
    return OverlayInfo(**values)


# ------------------------------------------------------------------ drawing


def test_draw_returns_an_annotated_copy(scene) -> None:
    img = scene.blank()
    original = img.copy()
    out = draw_overlay(img, _info())
    assert out is not img and out.shape == img.shape and out.dtype == img.dtype
    assert np.array_equal(img, original)  # the input frame is not modified
    assert not np.array_equal(out, img)  # the text panel was drawn


def test_draw_with_landmarks_flame_and_state(scene, make_face, make_hand_box) -> None:
    img = scene.blank()
    face = make_face(MOUTH, 90.0)
    hand = make_hand_box(340, 250, 40)
    landmarks = FrameLandmarks(hands=(hand,), face=face, timestamp=0.0, inference_ms=10.0)
    feature = ProximityTracker(window=1).update(landmarks)
    blob = FlameBlob(
        area=100,
        bbox=(500, 300, 510, 320),
        peak_value=255,
        color_fraction=0.6,
        fill_ratio=0.7,
        confidence=0.9,
    )
    flame = FlameResult(
        present=True, blob=blob, roi=(230, 170, 410, 350), candidates=1, processing_ms=0.5
    )
    for state in State:
        out = draw_overlay(
            img,
            _info(
                inferred=True,
                landmarks=landmarks,
                feature=feature,
                flame=flame,
                state=state,
                events=3,
            ),
        )
        # Flame box (orange) around the blob and ROI (yellow) are drawn.
        assert tuple(out[298, 505]) == overlay_module.ORANGE
        assert tuple(out[349, 300]) == overlay_module.YELLOW
        # The mouth point is red.
        assert tuple(out[int(MOUTH.y), int(MOUTH.x)]) == overlay_module.RED


def test_draw_with_remembered_face(scene, make_face, make_hand_box) -> None:
    tracker = ProximityTracker(window=1, face_memory_s=0.5)
    face = make_face(MOUTH, 90.0)
    hand = make_hand_box(330, 250, 30)
    tracker.update(FrameLandmarks((hand,), face, 0.0, 1.0))
    landmarks = FrameLandmarks((hand,), None, 0.2, 1.0)  # face hidden by the hand
    feature = tracker.update(landmarks)
    assert feature.used_face_memory
    out = draw_overlay(scene.blank(), _info(inferred=True, landmarks=landmarks, feature=feature))
    assert tuple(out[int(MOUTH.y), int(MOUTH.x)]) == overlay_module.RED


def test_overlay_code_never_writes_images() -> None:
    assert "imwrite" not in inspect.getsource(overlay_module).replace("no ``imwrite``", "")


# ------------------------------------------------------------------- window


def test_window_is_created_lazily(monkeypatch: pytest.MonkeyPatch) -> None:
    gui = FakeGui().install(monkeypatch)
    window = OverlayWindow()
    assert gui.created == [] and not window.opened
    assert window.show(np.zeros((48, 64, 3), np.uint8))
    assert gui.created == [window.name] and gui.shown == 1
    window.close()
    assert gui.destroyed == [window.name] and not window.opened
    window.close()  # closing twice is harmless
    assert gui.destroyed == [window.name]


@pytest.mark.parametrize("key", [ord("q"), ord("Q"), 27])
def test_window_closes_on_q_or_escape(monkeypatch: pytest.MonkeyPatch, key: int) -> None:
    FakeGui(keys=[-1, key]).install(monkeypatch)
    window = OverlayWindow()
    frame = np.zeros((48, 64, 3), np.uint8)
    assert window.show(frame)
    assert not window.show(frame)


def test_window_closes_on_close_button(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeGui(visible=0.0).install(monkeypatch)
    assert not OverlayWindow().show(np.zeros((48, 64, 3), np.uint8))


def _wait_for(condition, timeout: float = 3.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


def test_threaded_window_does_not_block(monkeypatch: pytest.MonkeyPatch) -> None:
    gui = FakeGui().install(monkeypatch)
    window = OverlayWindow(threaded=True)
    frame = np.zeros((48, 64, 3), np.uint8)
    assert window.show(frame)  # returns at once, the GUI thread displays it
    assert _wait_for(lambda: gui.shown >= 1)
    assert window.opened
    window.close()
    assert gui.destroyed == [window.name] and not window.opened


def test_threaded_window_reports_q(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeGui(keys=[ord("q")]).install(monkeypatch)
    window = OverlayWindow(threaded=True)
    frame = np.zeros((48, 64, 3), np.uint8)
    window.show(frame)
    assert _wait_for(lambda: not window.show(frame))
    window.close()


def test_threaded_window_keeps_only_the_newest_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    gui = FakeGui().install(monkeypatch)
    shown: list[int] = []
    monkeypatch.setattr(cv2, "imshow", lambda name, img: shown.append(int(img[0, 0, 0])))
    window = OverlayWindow(threaded=True)
    for i in range(50):  # much faster than the window
        window.show(np.full((4, 4, 3), i, np.uint8))
    assert _wait_for(lambda: shown and shown[-1] == 49)
    window.close()
    assert shown == sorted(shown)  # never an older frame after a newer one
    assert gui.created


# ---------------------------------------------------------------------- CLI


def _video(path: Path, frames: int = 15) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 15.0, (64, 48))
    for i in range(frames):
        writer.write(np.full((48, 64, 3), (i * 10) % 256, dtype=np.uint8))
    writer.release()
    return path


def _media_files(root: Path) -> set[Path]:
    suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".mp4", ".avi"}
    return {p for p in root.rglob("*") if p.suffix.lower() in suffixes}


def test_default_run_creates_no_window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gui = FakeGui().install(monkeypatch)
    video = _video(tmp_path / "clip.avi")
    args = ["--config", str(DEFAULT_YAML), "run", "--no-landmarks", "--no-store"]
    assert main([*args, "--source", str(video)]) == EXIT_OK
    assert gui.created == [] and gui.shown == 0


def test_debug_run_shows_frames_and_writes_no_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gui = FakeGui().install(monkeypatch)
    video = _video(tmp_path / "clip.avi")
    before = _media_files(tmp_path)
    args = ["--config", str(DEFAULT_YAML), "run", "--no-landmarks", "--no-store", "--debug"]
    assert main([*args, "--source", str(video)]) == EXIT_OK
    assert gui.shown == 15  # one overlay frame per processed frame
    assert gui.destroyed == gui.created  # window closed at the end
    assert _media_files(tmp_path) == before  # no image written anywhere
    assert "overlay_ms=" in capsys.readouterr().out


def test_debug_overlay_from_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gui = FakeGui().install(monkeypatch)
    video = _video(tmp_path / "clip.avi")
    cfg = tmp_path / "debug.yaml"
    cfg.write_text("debug:\n  overlay: true\n", encoding="utf-8")
    args = ["run", "--config", str(cfg), "--no-landmarks", "--no-store", "--source", str(video)]
    assert main(args) == EXIT_OK
    assert gui.shown == 15


def test_q_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gui = FakeGui(keys=[-1, -1, ord("q")]).install(monkeypatch)
    video = _video(tmp_path / "clip.avi", frames=30)
    args = ["--config", str(DEFAULT_YAML), "run", "--no-landmarks", "--debug"]
    assert main([*args, "--source", str(video)]) == EXIT_OK
    assert gui.shown == 3  # stopped on the third frame
    from smoking_counter.storage import EventStore

    with EventStore(tmp_path / "data" / "events.sqlite3") as store:
        (session,) = store.sessions()
    assert session.end_reason == "stopped"
