"""Tests for the calibration grid search on synthetic recordings (no camera, no models)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from conftest import FakeDetector, write_video
from smoking_counter.calibration import (
    Grid,
    Trial,
    extract_track,
    load_or_extract,
    main,
    replay,
    search,
    select,
)
from smoking_counter.config import Config, ConfigError, load_config, with_overrides
from smoking_counter.evaluation import Label, Metrics, match_session, run_recording

DEFAULT_YAML = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
GRID_YAML = DEFAULT_YAML.parent / "calibration_grid.yaml"
FPS = 15.0


@pytest.fixture
def base() -> Config:
    return with_overrides(load_config(DEFAULT_YAML), {"events": {"cooldown_s": 5.0}})


# ------------------------------------------------------------------ overrides


def test_with_overrides_merges_and_validates(base: Config) -> None:
    cfg = with_overrides(base, {"events": {"min_flame_frames": 4}})
    assert cfg.events.min_flame_frames == 4 and cfg.events.cooldown_s == 5.0
    assert base.events.min_flame_frames == 2  # the original is unchanged
    hsv = [{"lower": [0, 90, 180], "upper": [35, 255, 255]}]
    assert with_overrides(base, {"flame": {"hsv_ranges": hsv}}).flame.hsv_ranges[0].lower == (
        0,
        90,
        180,
    )
    with pytest.raises(ConfigError, match="events.min_flame_frames"):
        with_overrides(base, {"events": {"min_flame_frames": 0}})
    with pytest.raises(ConfigError, match="Unknown"):
        with_overrides(base, {"events": {"nope": 1}})


# ----------------------------------------------------------------------- grid


def test_default_grid_file_is_valid(base: Config) -> None:
    grid = Grid.load(GRID_YAML, base)
    assert len(grid.flame_settings()) == 18
    assert grid.size == 18 * 81
    # The current defaults are part of the grid.
    defaults = {
        "flame": {"min_blob_area": 4, "max_blob_area": 1500},
        "events": {"max_hand_distance": 1.0, "event_window_s": 3.0, "min_flame_frames": 3},
    }
    for section, values in defaults.items():
        for key, value in values.items():
            assert value in getattr(grid, section)[key]


def test_grid_product(base: Config) -> None:
    grid = Grid.from_dict(
        {"flame": {"min_blob_area": [4, 8]}, "events": {"cooldown_s": [5, 10, 20]}}, base
    )
    assert grid.flame_settings() == [{"min_blob_area": 4}, {"min_blob_area": 8}]
    assert grid.size == 6
    assert Grid.from_dict({}, base).size == 1  # no keys: one trial with the base config


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"features": {"smoothing_window": [3]}}, "grid sections"),
        ({"events": {"cooldown_s": 5}}, "non-empty list"),
        ({"events": {"cooldown_s": []}}, "non-empty list"),
        ({"events": ["cooldown_s"]}, "mapping"),
        ({"events": {"bogus": [1]}}, "Unknown"),
        ({"flame": {"min_blob_area": [0]}}, "flame.min_blob_area"),
    ],
)
def test_invalid_grids(base: Config, data: dict, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        Grid.from_dict(data, base)


def test_unreadable_grid_file(base: Config, tmp_path: Path) -> None:
    bad = tmp_path / "grid.yaml"
    bad.write_text("events: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="cannot read grid"):
        Grid.load(bad, base)


# ---------------------------------------------------------------- selection


def _trial(index: int, tp: int, fp: int, fn: int, hours: float = 1.0) -> Trial:
    return Trial(index, {"events": {"i": index}}, Metrics(tp, fp, fn, hours * 3600))


def test_select_best_f1_under_the_fp_cap() -> None:
    trials = [
        _trial(0, tp=10, fp=0, fn=10),  # F1 0.67, 0 FP/h
        _trial(1, tp=19, fp=5, fn=1),  # F1 0.86, but 5 FP/h: over the cap
        _trial(2, tp=15, fp=0, fn=5),  # F1 0.86, 0 FP/h  <- chosen
        _trial(3, tp=15, fp=1, fn=4, hours=4),  # F1 0.86, 0.25 FP/h: same F1, more FP
    ]
    chosen, meets = select(trials, fp_cap=0.5)
    assert chosen.index == 2 and meets


def test_select_ties_go_to_the_earlier_trial() -> None:
    chosen, _ = select([_trial(0, 5, 0, 5), _trial(1, 5, 0, 5)])
    assert chosen.index == 0


def test_select_ties_keep_the_base_values() -> None:
    trials = [
        Trial(0, {}, Metrics(5, 0, 5, 3600), changes=2),
        Trial(1, {}, Metrics(5, 0, 5, 3600), changes=0),
        Trial(2, {}, Metrics(5, 0, 5, 3600), changes=1),
    ]
    assert select(trials)[0].index == 1


def test_search_counts_changes_from_the_base(clip: Path, base: Config) -> None:
    grid = Grid.from_dict(
        {"events": {"min_flame_frames": [2, 3], "max_hand_distance": [1.0, 1.3]}}, base
    )
    track = extract_track(clip, base, grid.flame_settings(), FakeDetector)
    trials = search([track], [], base, grid)
    assert [t.changes for t in trials] == [0, 1, 1, 2]  # (2, 1.0) (2, 1.3) (3, 1.0) (3, 1.3)
    chosen, _ = select(trials)  # no labels, no difference between the trials but FP
    assert chosen.metrics.fp == min(t.metrics.fp for t in trials)


def test_select_when_nothing_meets_the_cap() -> None:
    trials = [_trial(0, tp=10, fp=3, fn=0), _trial(1, tp=2, fp=2, fn=8), _trial(2, 9, 2, 1)]
    chosen, meets = select(trials, fp_cap=0.5)
    assert not meets
    assert chosen.index == 0  # highest F1 (0.87), although trial 2 has fewer FP/h
    # Same F1 over the cap: fewer FP per hour wins.
    tied = [_trial(0, tp=9, fp=2, fn=2, hours=1.0), _trial(1, tp=9, fp=2, fn=2, hours=2.0)]
    chosen, meets = select(tied, fp_cap=0.5)
    assert not meets and chosen.index == 1


def test_select_needs_trials() -> None:
    with pytest.raises(ValueError):
        select([])


# -------------------------------------------------------- tracks and replay


@pytest.fixture
def clip(tmp_path: Path) -> Path:
    # A 3-frame flame at 5 s (only counted with min_flame_frames <= 3) and a
    # 2-frame flame at 15 s (only counted with min_flame_frames <= 2).
    return write_video(
        tmp_path / "clip.avi", 20.0, [(5.0, 5.0 + 2.5 / FPS), (15.0, 15.0 + 1.5 / FPS)]
    )


def test_replay_reproduces_the_live_pipeline(clip: Path, base: Config) -> None:
    """For every setting, replaying a track gives the events of a full pipeline run."""
    grid = Grid.from_dict(
        {
            "flame": {"min_blob_area": [4, 400]},
            "events": {"min_flame_frames": [2, 3, 4], "cooldown_s": [1.0, 30.0]},
        },
        base,
    )
    track = extract_track(clip, base, grid.flame_settings(), FakeDetector)
    assert track.duration_s == pytest.approx(20.0)
    seen = set()
    for flame in grid.flame_settings():
        for events in grid.event_settings():
            cfg = with_overrides(base, {"flame": flame, "events": events})
            replayed = [round(p.time, 3) for p in replay(track, _json(flame), cfg)]
            full = [round(p.time, 3) for p in run_recording(clip, cfg, FakeDetector).predictions]
            assert replayed == full, (flame, events)
            seen.add(len(full))
    assert seen == {0, 1, 2}  # the grid really changes the outcome


def _json(setting: dict) -> str:
    import json

    return json.dumps(setting, sort_keys=True)


def test_search_scores_every_trial(clip: Path, base: Config) -> None:
    grid = Grid.from_dict({"events": {"min_flame_frames": [2, 3, 4]}}, base)
    track = extract_track(clip, base, grid.flame_settings(), FakeDetector)
    labels = [Label("clip", 5.0, 5.5, "lighting"), Label("clip", 15.0, 15.5, "lighting")]
    trials = search([track], labels, base, grid)
    assert [(t.metrics.tp, t.metrics.fn) for t in trials] == [(2, 0), (1, 1), (0, 2)]
    chosen, meets = select(trials)
    assert chosen.overrides["events"] == {"min_flame_frames": 2} and meets
    # Same numbers as matching the replayed predictions by hand.
    preds = replay(track, _json({}), with_overrides(base, chosen.overrides))
    assert len(match_session(preds, labels).matched) == 2


def test_tracks_are_cached(clip: Path, base: Config, tmp_path: Path) -> None:
    settings = [{}]
    FakeDetector.instances.clear()
    first = load_or_extract(clip, base, settings, FakeDetector, tmp_path / "cache")
    second = load_or_extract(clip, base, settings, FakeDetector, tmp_path / "cache")
    assert len(FakeDetector.instances) == 1  # the second call read the cache
    assert second.timestamps == first.timestamps and second.flames == first.flames
    # Other flame settings: a new track.
    load_or_extract(clip, base, [{"min_blob_area": 8}], FakeDetector, tmp_path / "cache")
    assert len(FakeDetector.instances) == 2
    load_or_extract(clip, base, settings, FakeDetector, None)  # no cache
    assert len(FakeDetector.instances) == 3


# ------------------------------------------------------------------- script


@pytest.fixture
def dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    rec = tmp_path / "recordings"
    rec.mkdir()
    write_video(rec / "c1.avi", 20.0, [(5.0, 5.0 + 2.5 / FPS), (15.0, 15.0 + 1.5 / FPS)])
    write_video(rec / "c2.avi", 10.0, [(3.0, 3.0 + 1.5 / FPS)])
    (rec / "t1.avi").write_bytes(b"not a video: the test split must never be read")
    (rec / "labels.csv").write_text(
        "session_id,event_start,event_end,type,notes\n"
        "c1,5,6,lighting,\nc1,15,16,lighting,\nc2,3,4,lighting,\nt1,1,2,lighting,\n",
        encoding="utf-8",
    )
    (rec / "splits.csv").write_text(
        "session_id,split\nc1,calibration\nc2,calibration\nt1,test\n", encoding="utf-8"
    )
    (tmp_path / "grid.yaml").write_text(
        "events:\n  min_flame_frames: [2, 3]\n  cooldown_s: [5.0, 60.0]\n", encoding="utf-8"
    )
    return tmp_path


def test_calibrate_script_end_to_end(dataset: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["--config", str(DEFAULT_YAML), "--grid", "grid.yaml"]
    assert main(args, detector_factory=FakeDetector) == 0
    out = dataset / "reports" / "calibration"
    report = (out / "calibration.md").read_text(encoding="utf-8")
    assert "sessions: 2" in report and "grid: 4 trials" in report and "cap met: yes" in report
    trials = (out / "trials.csv").read_text(encoding="utf-8").splitlines()
    assert trials[0].startswith("trial,events.min_flame_frames,events.cooldown_s,tp,fp,fn")
    assert len(trials) == 5

    selected = out / "selected.yaml"
    assert yaml.safe_load(selected.read_text(encoding="utf-8")) == {
        "flame": {},
        "events": {"min_flame_frames": 2, "cooldown_s": 5.0},
    }
    text = selected.read_text(encoding="utf-8")
    assert "F1 1.000" in text and "evaluate --split test --local" in text
    # The file is a valid override for the final test.
    assert load_config(DEFAULT_YAML, selected).events.min_flame_frames == 2
    assert "Final test (once)" in capsys.readouterr().out
    assert list((out / "cache").glob("*.pkl"))


def test_calibrate_script_input_errors(dataset: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["--config", str(DEFAULT_YAML), "--grid", "grid.yaml"]
    (dataset / "recordings" / "c2.avi").unlink()
    assert main(args, detector_factory=FakeDetector) == 2
    assert "no video for c2" in capsys.readouterr().err

    (dataset / "recordings" / "splits.csv").write_text(
        "session_id,split\nt1,test\n", encoding="utf-8"
    )
    assert main(args, detector_factory=FakeDetector) == 2
    assert "no calibration sessions" in capsys.readouterr().err

    assert main([*args, "--grid", "missing.yaml"], detector_factory=FakeDetector) == 2
    assert "cannot read grid" in capsys.readouterr().err


def test_calibrate_script_needs_models(dataset: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (dataset / "nomodels.yaml").write_text("landmarks:\n  model_dir: nomodels\n", "utf-8")
    args = ["--config", str(DEFAULT_YAML), "--local", "nomodels.yaml", "--grid", "grid.yaml"]
    assert main(args) == 2
    assert "models download" in capsys.readouterr().err
