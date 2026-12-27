"""Command-line entry point: ``smoking-counter``.

Subcommands:

* ``run``: read the phone stream, detect lighting events and save them.
* ``events``: list saved sessions and events.
* ``analyze``: daily/hourly counts, CSV export and charts from stored events.
* ``evaluate``: run the pipeline offline on labeled recordings and report
  precision, recall, F1 and false positives per hour.
* ``models``: download or check the MediaPipe model files.

Global options (accepted before or after the subcommand):

* ``--config PATH``: main YAML file, default ``configs/default.yaml``.
  If a ``local.yaml`` exists next to it, it is merged on top automatically.
* ``--local PATH``: explicit override file instead of the automatic one.
* ``--log-level LEVEL``: DEBUG, INFO, WARNING or ERROR.

Exit codes: 0 success, 1 runtime error, 2 invalid usage, configuration or input files.
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

from smoking_counter import __version__
from smoking_counter.config import Config, ConfigError, find_local_override, load_config
from smoking_counter.storage import config_hash

if TYPE_CHECKING:
    from smoking_counter.capture import FrameSource
    from smoking_counter.event_fsm import LightingEvent
    from smoking_counter.features import ProximityFeature
    from smoking_counter.flame import FlameResult
    from smoking_counter.landmarks import FrameLandmarks
    from smoking_counter.pipeline import Detector
    from smoking_counter.storage import EventStore, FrameRecorder

logger = logging.getLogger("smoking_counter")

DEFAULT_CONFIG = Path("configs/default.yaml")
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2

FLAME_GAP_S = 1.0
"""A flame seen after this many seconds without one is reported as a new sighting."""


def build_parser() -> argparse.ArgumentParser:
    # Options shared by the main parser and every subcommand. SUPPRESS keeps a
    # value given before the subcommand from being reset by the subparser.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config",
        type=Path,
        default=argparse.SUPPRESS,
        help=f"YAML configuration file (default: {DEFAULT_CONFIG})",
    )
    common.add_argument(
        "--local",
        type=Path,
        default=argparse.SUPPRESS,
        help="override file merged on top of --config (default: local.yaml next to it, if any)",
    )
    common.add_argument(
        "--log-level",
        choices=LOG_LEVELS,
        type=str.upper,
        default=argparse.SUPPRESS,
        help="logging verbosity (default: INFO)",
    )

    parser = argparse.ArgumentParser(
        prog="smoking-counter",
        description="Count lighting events from a phone camera stream "
        "(personal behavioral-measurement study).",
        parents=[common],
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)

    run = sub.add_parser(
        "run",
        parents=[common],
        help="read the phone stream, count lighting events and save them",
        description="Read the phone stream, skip static frames with the motion gate, detect "
        "hands, face and lighter flame, and count lighting events. Events and the session "
        "are saved to storage.database_path. No frames are saved unless frame recording is "
        "explicitly enabled (see docs/PRIVACY.md).",
    )
    run.add_argument("--source", help="stream URL or video file; overrides capture.stream_url")
    run.add_argument(
        "--seconds", type=float, default=None, help="stop after this many seconds (default: Ctrl+C)"
    )
    run.add_argument(
        "--stats-interval",
        type=float,
        default=5.0,
        help="seconds between statistics lines (default: 5)",
    )
    run.add_argument(
        "--debug",
        action="store_true",
        help="show a window with landmarks, flame region and state (same as debug.overlay: true); "
        "press q to stop. Nothing is saved.",
    )
    run.add_argument(
        "--no-store",
        action="store_true",
        help="do not save sessions or events to the database (for testing)",
    )
    infer = run.add_mutually_exclusive_group()
    infer.add_argument(
        "--no-landmarks",
        action="store_true",
        help="skip landmark detection (capture and motion gate only; no models needed)",
    )
    infer.add_argument(
        "--always-infer",
        action="store_true",
        help="run landmark detection on every frame, ignoring the motion gate "
        "(for measuring how much CPU the gate saves)",
    )
    run.set_defaults(handler=cmd_run)

    models = sub.add_parser(
        "models",
        parents=[common],
        help="download or check the MediaPipe model files",
        description="Manage the MediaPipe model files in landmarks.model_dir.",
    )
    models.add_argument(
        "action",
        choices=("download", "status"),
        help="download: fetch missing or invalid models; status: check them",
    )
    models.set_defaults(handler=cmd_models)

    events = sub.add_parser(
        "events",
        parents=[common],
        help="list saved sessions and lighting events",
        description="Show observed time, the number of events and the most recent events "
        "from the database in storage.database_path.",
    )
    events.add_argument(
        "--limit", type=int, default=20, help="most recent events to list (default: 20)"
    )
    events.set_defaults(handler=cmd_events)

    analyze = sub.add_parser(
        "analyze",
        parents=[common],
        help="daily/hourly counts, CSV export and charts",
        description="Count saved lighting events per day or per hour of day (local time), "
        "with the observed hours and events per observed hour.",
    )
    analyze.add_argument(
        "--by", choices=("day", "hour"), default="day", help="grouping (default: day)"
    )
    analyze.add_argument(
        "--from", dest="date_from", type=_parse_date, help="first day, YYYY-MM-DD (inclusive)"
    )
    analyze.add_argument(
        "--to", dest="date_to", type=_parse_date, help="last day, YYYY-MM-DD (inclusive)"
    )
    analyze.add_argument("--export", type=Path, metavar="CSV", help="write the table to a CSV file")
    analyze.add_argument(
        "--chart",
        nargs="?",
        const=True,
        default=None,
        metavar="PNG",
        help="render a PNG chart (default path: reports/events_by_<day|hour>.png)",
    )
    analyze.set_defaults(handler=cmd_analyze)

    evaluate = sub.add_parser(
        "evaluate",
        parents=[common],
        help="precision, recall, F1 and false positives per hour on labeled recordings",
        description="Run the detection pipeline offline on labeled recordings and compare "
        "the predicted events with the labels (docs/METHODOLOGY.md sections 6 and 7). "
        "Results are written as JSON and Markdown to --output.",
    )
    evaluate.add_argument(
        "--recordings",
        type=Path,
        help="folder with the session videos (default: storage.recordings_dir)",
    )
    evaluate.add_argument(
        "--labels", type=Path, help="label CSV (default: labels.csv in the recordings folder)"
    )
    evaluate.add_argument(
        "--splits",
        type=Path,
        help="split CSV (default: splits.csv in the recordings folder, if it exists)",
    )
    evaluate.add_argument(
        "--split",
        choices=("calibration", "test", "test_2", "all"),
        help="sessions to evaluate (default: calibration with a split file, otherwise all)",
    )
    evaluate.add_argument(
        "--output",
        type=Path,
        default=Path("reports/evaluation"),
        help="folder for the reports (default: reports/evaluation)",
    )
    evaluate.add_argument(
        "--allow-retest",
        action="store_true",
        help="evaluate a test split again; the report then says it is no longer unbiased",
    )
    evaluate.set_defaults(handler=cmd_evaluate)

    dataset = sub.add_parser(
        "dataset",
        parents=[common],
        help="what the labeled recordings contain per split, and what they still lack",
        description="Count sessions, days, hours, labels per type and lighting conditions per "
        "split, and list what the protocol still needs (docs/METHODOLOGY.md 6.1 and 6.4). "
        "Prints counts only; runs no detection.",
    )
    dataset.add_argument(
        "--recordings",
        type=Path,
        help="folder with the session videos (default: storage.recordings_dir)",
    )
    dataset.add_argument(
        "--labels", type=Path, help="label CSV (default: labels.csv in the recordings folder)"
    )
    dataset.add_argument(
        "--splits", type=Path, help="split CSV (default: splits.csv in the recordings folder)"
    )
    dataset.set_defaults(handler=cmd_dataset)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return the process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    _setup_logging(getattr(args, "log_level", "INFO"))

    config_path: Path = getattr(args, "config", DEFAULT_CONFIG)
    local_path: Path | None = getattr(args, "local", None) or find_local_override(config_path)
    try:
        config = load_config(config_path, local_path)
    except ConfigError as exc:
        print(f"smoking-counter: {exc}", file=sys.stderr)
        return EXIT_USAGE
    logger.info(
        "Loaded config %s%s", config_path, f" + {local_path}" if local_path is not None else ""
    )
    return args.handler(args, config)


# ------------------------------------------------------------------------- events


def cmd_events(args: argparse.Namespace, config: Config) -> int:
    from smoking_counter.storage import EventStore

    path = Path(config.storage.database_path)
    if not path.exists():
        print(f"No database yet at {path}. Run `smoking-counter run` first.")
        return EXIT_OK
    # Read only: a session that `run` is recording right now stays open.
    with EventStore(path, close_stale=False) as store:
        sessions = store.sessions()
        events = store.events()
    hours = sum(s.duration_s for s in sessions) / 3600
    print(f"database: {path}")
    print(f"sessions: {len(sessions)}, observed: {hours:.2f} h, events: {len(events)}")
    if sessions:
        last = sessions[-1]
        print(
            f"last session: #{last.id} {last.started_local[:19]} "
            f"{last.duration_s / 60:.1f} min ({last.end_reason or 'running'})"
        )
    for e in events[-args.limit :] if args.limit > 0 else []:
        print(
            f"  #{e.id} {e.ts_local[:19]} confidence={e.confidence:.2f} "
            f"session={e.session_id} {json.dumps(e.features, sort_keys=True)}"
        )
    return EXIT_OK


# ------------------------------------------------------------------------ analyze

REPORTS_DIR = Path("reports")


def _parse_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected YYYY-MM-DD, got {value!r}") from None


def cmd_analyze(args: argparse.Namespace, config: Config) -> int:
    from smoking_counter import analytics

    if args.date_from and args.date_to and args.date_from > args.date_to:
        print("smoking-counter analyze: --from is after --to", file=sys.stderr)
        return EXIT_USAGE
    path = Path(config.storage.database_path)
    if not path.exists():
        print(f"No database yet at {path}. Run `smoking-counter run` first.")
        return EXIT_OK
    events, sessions = analytics.load(path)
    table, summary = analytics.aggregate(events, sessions, args.by, args.date_from, args.date_to)
    if table.empty:
        print("No sessions or events in the selected range.")
        return EXIT_OK

    print(table.to_string(index=False, na_rep="-", float_format=lambda v: f"{v:.2f}"))
    per_hour = summary.events_per_hour
    per_day = summary.events_per_day
    print(
        f"\ntotal: {summary.events} events in {summary.observed_hours:.2f} observed hours "
        f"over {summary.days} days; "
        f"{'-' if per_hour is None else f'{per_hour:.2f}'} per observed hour, "
        f"{'-' if per_day is None else f'{per_day:.2f}'} per day"
    )
    if args.export:
        print(f"CSV written to {analytics.export_csv(table, args.export)}")
    if args.chart:
        chart = REPORTS_DIR / f"events_by_{args.by}.png" if args.chart is True else args.chart
        print(f"Chart written to {analytics.render_chart(table, args.by, chart)}")
    return EXIT_OK


# ----------------------------------------------------------------------- evaluate

TEST_MARKER = ".test_split_evaluated.json"
"""Written next to the split file once the test split has been evaluated."""


def test_marker(split: str) -> str:
    """Marker file name of a test split (:data:`TEST_MARKER` for ``test``)."""
    return TEST_MARKER if split == "test" else f".{split}_split_evaluated.json"


def cmd_evaluate(args: argparse.Namespace, config: Config) -> int:
    from smoking_counter import evaluation as ev
    from smoking_counter.models import ModelError

    recordings_dir = args.recordings or Path(config.storage.recordings_dir)
    labels_path = args.labels or recordings_dir / "labels.csv"
    splits_path = args.splits or recordings_dir / "splits.csv"
    try:
        recordings = ev.find_recordings(recordings_dir)
        labels = ev.load_labels(labels_path)
        has_splits = bool(args.splits) or splits_path.is_file()
        splits = ev.load_splits(splits_path) if has_splits else None
        lighting = ev.load_session_lighting(splits_path) if has_splits else None
    except (ev.LabelError, OSError) as exc:
        print(f"smoking-counter evaluate: {exc}", file=sys.stderr)
        return EXIT_USAGE

    problems = [
        f"labels name session {s}, but there is no video for it in {recordings_dir}"
        for s in sorted({lb.session_id for lb in labels} - recordings.keys())
    ]
    split = args.split or ("calibration" if splits is not None else "all")
    if split != "all":
        if splits is None:
            problems.append(f"--split {split} needs a split file ({splits_path} not found)")
        else:
            problems += [
                f"session {s} is not in {splits_path}" for s in sorted(recordings.keys() - splits)
            ]
    if problems:
        for p in problems:
            print(f"smoking-counter evaluate: {p}", file=sys.stderr)
        return EXIT_USAGE

    selected = {
        s: p for s, p in recordings.items() if split == "all" or (splits or {}).get(s) == split
    }
    if not selected:
        print(f"smoking-counter evaluate: no recordings in the {split} split", file=sys.stderr)
        return EXIT_USAGE

    notes: list[str] = []
    is_test = split in ev.TEST_SPLITS
    marker = splits_path.parent / test_marker(split)
    if is_test:
        if marker.exists() and not args.allow_retest:
            first = json.loads(marker.read_text(encoding="utf-8")).get("first_utc", "?")
            print(
                f"smoking-counter evaluate: the {split} split was already evaluated ({first}). "
                "It must be used only once (docs/METHODOLOGY.md 6.4). "
                "Use --allow-retest to run it again; the report will say so.",
                file=sys.stderr,
            )
            return EXIT_USAGE
        if marker.exists():
            notes.append(
                f"the {split} split was evaluated before: this result is not an unbiased estimate"
            )
        else:
            notes.append(f"first and only evaluation of the {split} split")

    try:
        factory = _detector_factory(config)
    except ModelError as exc:
        print(f"smoking-counter: {exc}", file=sys.stderr)
        return EXIT_USAGE

    predictions: list[ev.Prediction] = []
    durations: dict[str, float] = {}
    for i, (session, path) in enumerate(sorted(selected.items()), start=1):
        print(f"[{i}/{len(selected)}] {path.name} ...", flush=True)
        try:
            result = ev.run_recording(path, config, factory, session)
        except FileNotFoundError as exc:
            print(f"smoking-counter evaluate: {exc}", file=sys.stderr)
            return EXIT_ERROR
        predictions += result.predictions
        durations[session] = result.duration_s
        print(
            f"      {result.duration_s / 60:.1f} min, {len(result.predictions)} events", flush=True
        )

    cfg_hash = config_hash(config)
    report = ev.evaluate_predictions(
        predictions,
        [lb for lb in labels if lb.session_id in selected],
        durations,
        splits,
        split,
        cfg_hash,
        notes,
        lighting,
    )
    stem = f"evaluation_{split}_{time.strftime('%Y%m%d-%H%M%S')}"
    json_path, md_path = report.write(args.output, stem)
    ev.write_predictions(predictions, args.output / f"{stem}_predictions.csv")
    if is_test:
        _mark_test_split(marker, cfg_hash, report.created_utc)

    print()
    print(report.to_markdown())
    print(f"Reports written to {json_path} and {md_path}")
    return EXIT_OK


def _mark_test_split(marker: Path, cfg_hash: str, created_utc: str) -> None:
    data = {"first_utc": created_utc, "runs": []}
    if marker.exists():
        data = json.loads(marker.read_text(encoding="utf-8"))
    data["runs"].append({"utc": created_utc, "config_hash": cfg_hash})
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def cmd_dataset(args: argparse.Namespace, config: Config) -> int:
    from smoking_counter import evaluation as ev

    recordings_dir = args.recordings or Path(config.storage.recordings_dir)
    splits_path = args.splits or recordings_dir / "splits.csv"
    try:
        labels = ev.load_labels(args.labels or recordings_dir / "labels.csv")
        splits = ev.load_splits(splits_path)
        lighting = ev.load_session_lighting(splits_path)
        recordings = ev.find_recordings(recordings_dir)
    except (ev.LabelError, OSError) as exc:
        print(f"smoking-counter dataset: {exc}", file=sys.stderr)
        return EXIT_USAGE

    durations = {
        s: d for s, path in recordings.items() if (d := ev.video_duration(path)) is not None
    }
    summaries = ev.summarize_dataset(labels, splits, lighting, durations)
    print(ev.dataset_markdown(summaries))
    unsplit = sorted(recordings.keys() - splits.keys())
    no_video = sorted(splits.keys() - recordings.keys())
    closed = [s for s in ev.TEST_SPLITS if (splits_path.parent / test_marker(s)).exists()]
    if closed:
        print(f"Already evaluated, not checked: {', '.join(closed)}")
    gaps = ev.protocol_gaps(summaries, closed)
    gaps += [f"video not in the split file: {s}" for s in unsplit]
    gaps += [f"no video for session {s} in {recordings_dir}" for s in no_video]
    if gaps:
        print("Still needed:")
        for gap in gaps:
            print(f"- {gap}")
    else:
        print("Every split meets the minimums of the protocol.")
    return EXIT_OK


# ------------------------------------------------------------------------- models


def cmd_models(args: argparse.Namespace, config: Config) -> int:
    from smoking_counter.models import MODELS, ModelError, download_missing, is_valid

    model_dir = Path(config.landmarks.model_dir)
    if args.action == "download":
        try:
            installed = download_missing(model_dir)
        except ModelError as exc:
            print(f"smoking-counter: {exc}", file=sys.stderr)
            return EXIT_ERROR
        if not installed:
            print(f"All models already present and verified in {model_dir}.")
    ok = True
    for spec in MODELS.values():
        valid = is_valid(spec, model_dir)
        ok = ok and valid
        state = "ok" if valid else "MISSING or INVALID"
        print(f"{spec.filename:<24} {state:<18} {spec.size / 1e6:.1f} MB  {spec.description}")
    if not ok:
        print("Run `smoking-counter models download` to fetch missing models.")
    return EXIT_OK if ok else EXIT_ERROR


# ---------------------------------------------------------------------------- run


def cmd_run(args: argparse.Namespace, config: Config) -> int:
    # Imported here so `--help` and config errors do not pay the OpenCV import cost.
    from smoking_counter.capture import FrameSource
    from smoking_counter.models import ModelError
    from smoking_counter.pipeline import Pipeline

    cap = config.capture
    source = args.source or cap.stream_url

    detector = None
    if not args.no_landmarks:
        try:
            detector = _make_detector(config)
        except ModelError as exc:
            print(f"smoking-counter: {exc}", file=sys.stderr)
            return EXIT_USAGE
    logger.info("Source: %s (target %.1f FPS, %dx%d)", source, cap.target_fps, *cap.resolution)
    if args.always_infer:
        logger.info("--always-infer: landmark detection runs on every frame")

    pipeline = Pipeline(config, detector, always_infer=args.always_infer)
    fsm = pipeline.fsm
    last_flame_ts: float | None = None
    window = _StatsWindow()
    total = _StatsWindow()
    reconnects_seen = 0

    src = FrameSource(
        source,
        target_fps=cap.target_fps,
        resolution=cap.resolution,
        reconnect_interval_s=cap.reconnect_interval_s,
        stall_timeout_s=cap.stall_timeout_s,
    )
    try:
        src.start()
    except FileNotFoundError as exc:
        print(f"smoking-counter: {exc}", file=sys.stderr)
        if detector is not None:
            detector.close()
        return EXIT_ERROR

    store, session_id, recorder = _open_storage(args, config, source)
    overlay = None
    if args.debug or config.debug.overlay:
        from smoking_counter.overlay import OverlayInfo, OverlayWindow, draw_overlay

        # Display only: the overlay is never written to disk.
        overlay = OverlayWindow()
        logger.info("Debug overlay on: press q in the window to stop")
    cfg_hash = config_hash(config)
    start = time.monotonic()
    next_report = start + args.stats_interval
    next_heartbeat = start + config.storage.heartbeat_s
    end_reason = "finished"
    try:
        while args.seconds is None or time.monotonic() - start < args.seconds:
            frame = src.read(timeout=1.0)
            if frame is None and src.finished:
                break
            if frame is not None:
                if src.stats.reconnects != reconnects_seen:
                    # The scene may have changed while disconnected: relearn it.
                    reconnects_seen = src.stats.reconnects
                    pipeline.reconnected()
                    last_flame_ts = None
                # Frames are processed in memory and never written to disk,
                # unless frame recording was explicitly enabled (see _open_storage).
                if recorder is not None:
                    # A file has no clock time.
                    wall_time = frame.wall_time if src.is_live else None
                    recorder.write(frame.image, frame.timestamp, wall_time)
                t0 = time.perf_counter()
                out = pipeline.process(frame.image, frame.timestamp)
                result, landmarks, feature = out.gate, out.landmarks, out.feature
                flame, event = out.flame, out.event
                if flame is not None and flame.present:
                    # A flame after at least FLAME_GAP_S without one is a new sighting.
                    if last_flame_ts is None or frame.timestamp - last_flame_ts > FLAME_GAP_S:
                        print(
                            f"flame #{total.flame_sightings + 1}: area={flame.area}px "
                            f"peak_v={flame.peak_value} confidence={flame.confidence:.2f}",
                            flush=True,
                        )
                        for w in (window, total):
                            w.flame_sightings += 1
                    last_flame_ts = frame.timestamp
                if feature is not None and feature.approach:
                    total_approaches = total.approaches + 1
                    print(
                        f"approach #{total_approaches}: hand at mouth, "
                        f"distance={feature.smoothed:.2f} face widths",
                        flush=True,
                    )
                if event is not None:
                    # The FSM is not reset on reconnect, so the cooldown survives it.
                    if store is not None:
                        store.insert_event(
                            frame.wall_time,
                            event.confidence,
                            _event_features(event, flame),
                            cfg_hash,
                            session_id,
                        )
                    clock = time.strftime("%H:%M:%S", time.localtime(frame.wall_time))
                    print(
                        f"EVENT #{fsm.events_emitted}: lighting at {clock} "
                        f"confidence={event.confidence:.2f} "
                        f"flame_frames={event.flame_frames} "
                        f"hand_distance={event.min_hand_distance:.2f}",
                        flush=True,
                    )
                proc_ms = (time.perf_counter() - t0) * 1000
                overlay_ms = None
                if overlay is not None:
                    t1 = time.perf_counter()
                    annotated = draw_overlay(
                        frame.image,
                        OverlayInfo(
                            fps=src.stats.measured_fps,
                            gate_open=result.is_open,
                            motion_ratio=result.motion_ratio,
                            inferred=landmarks is not None,
                            landmarks=landmarks,
                            feature=feature,
                            flame=flame,
                            state=fsm.state,
                            events=fsm.events_emitted,
                            hand_threshold=config.features.hand_to_mouth_threshold,
                        ),
                    )
                    keep_open = overlay.show(annotated)
                    overlay_ms = (time.perf_counter() - t1) * 1000
                    if not keep_open:
                        logger.info("Debug window closed: stopping")
                        end_reason = "stopped"
                        break
                for w in (window, total):
                    w.events += int(event is not None)
                    w.add(result.is_open, result.motion_ratio, out.gate_ms, landmarks, out.by_hand)
                    w.add_feature(feature)
                    w.add_flame(flame)
                    w.add_timing(proc_ms, overlay_ms)
            if store is not None and session_id is not None and time.monotonic() >= next_heartbeat:
                next_heartbeat += config.storage.heartbeat_s
                store.heartbeat(session_id, time.time(), src.stats.frames_emitted)
            if time.monotonic() >= next_report:
                next_report += args.stats_interval
                _print_stats(src, window)
                window = _StatsWindow()
    except KeyboardInterrupt:
        logger.info("Stopped by user")
        end_reason = "stopped"
    except BaseException:
        end_reason = "error"
        raise
    finally:
        src.stop()
        if overlay is not None:
            overlay.close()
        if detector is not None:
            detector.close()
        if recorder is not None:
            recorder.close()
            logger.info("Recorded %d frames to %s", recorder.frames, recorder.path)
        if store is not None:
            if session_id is not None:
                store.end_session(session_id, time.time(), src.stats.frames_emitted, end_reason)
            store.close()
    _print_stats(src, total, final=True)
    return EXIT_OK


def _make_detector(config: Config) -> Detector:
    from smoking_counter.pipeline import make_landmark_detector

    return make_landmark_detector(config)


def _detector_factory(config: Config) -> Callable[[], Detector]:
    from smoking_counter.pipeline import landmark_detector_factory

    return landmark_detector_factory(config)


def _open_storage(
    args: argparse.Namespace, config: Config, source: str
) -> tuple[EventStore | None, int | None, FrameRecorder | None]:
    """Open the event database and, only if explicitly enabled, the frame recorder."""
    from smoking_counter.storage import EventStore, FrameRecorder

    store = session_id = recorder = None
    if args.no_store:
        logger.info("--no-store: events are printed only, nothing is saved")
    else:
        store = EventStore(config.storage.database_path).open()
        # Store only the stream scheme and host, never credentials in the URL.
        session_id = store.start_session(_describe_source(source), config_hash(config), time.time())
        logger.info("Saving events to %s (session %d)", store.path, session_id)
    p = config.privacy
    if not p.privacy_mode and p.record_frames:
        recorder = FrameRecorder(
            config.storage.recordings_dir,
            privacy_mode=p.privacy_mode,
            record_frames=p.record_frames,
            fps=config.capture.target_fps,
            session_id=session_id,
        )
        logger.warning("Frame recording is ON: raw video is written to %s", recorder.path)
    return store, session_id, recorder


def _describe_source(source: str) -> str:
    """Source without user info or query string (no passwords in the database)."""
    from urllib.parse import urlsplit

    parts = urlsplit(source)
    if parts.scheme and parts.netloc:
        host = parts.hostname or ""
        port = f":{parts.port}" if parts.port else ""
        return f"{parts.scheme}://{host}{port}{parts.path}"
    return Path(source).name


def _event_features(event: LightingEvent, flame: FlameResult | None) -> dict[str, float | int]:
    return {
        "duration_s": round(event.timestamp - event.started_at, 3),
        "flame_frames": event.flame_frames,
        "max_flame_confidence": round(event.max_flame_confidence, 3),
        "min_hand_distance": round(event.min_hand_distance, 3),
        "flame_area": flame.area if flame is not None else 0,
    }


class _StatsWindow:
    """Counters over a reporting interval (or the whole run)."""

    def __init__(self) -> None:
        self.frames = 0
        self.open_frames = 0
        self.max_ratio = 0.0
        self.gate_ms = 0.0
        self.infer_frames = 0
        self.face_frames = 0
        self.hand_frames = 0
        self.both_frames = 0
        self.infer_ms = 0.0
        self.by_hand_frames = 0
        self.near_face_frames = 0
        self.distances: list[float] = []
        self.face_widths: list[float] = []
        self.near_frames = 0
        self.approaches = 0
        self.flame_frames = 0
        self.flame_sightings = 0
        self.proc_ms: list[float] = []
        self.overlay_ms: list[float] = []
        self.events = 0
        self.flame_ms: list[float] = []
        self.flame_areas: list[int] = []
        self.flame_conf = 0.0
        self.wall_start = time.monotonic()
        self.cpu_start = time.process_time()

    def add(
        self,
        is_open: bool,
        ratio: float,
        gate_ms: float,
        landmarks: FrameLandmarks | None,
        by_hand: bool = False,
    ) -> None:
        self.frames += 1
        self.open_frames += int(is_open)
        self.max_ratio = max(self.max_ratio, ratio)
        self.gate_ms += gate_ms
        if landmarks is not None:
            self.infer_frames += 1
            self.face_frames += int(landmarks.has_face)
            self.hand_frames += int(landmarks.has_hand)
            self.both_frames += int(landmarks.has_face and landmarks.has_hand)
            self.infer_ms += landmarks.inference_ms
            self.by_hand_frames += int(by_hand)
            self.near_face_frames += int(landmarks.hand_near_face())
            if landmarks.face is not None:
                self.face_widths.append(landmarks.face.width)

    def add_feature(self, feature: ProximityFeature | None) -> None:
        if feature is None:
            return
        if feature.smoothed is not None:
            self.distances.append(feature.smoothed)
        self.near_frames += int(feature.near)
        self.approaches += int(feature.approach)

    def add_timing(self, proc_ms: float, overlay_ms: float | None) -> None:
        self.proc_ms.append(proc_ms)
        if overlay_ms is not None:
            self.overlay_ms.append(overlay_ms)

    def add_flame(self, flame: FlameResult | None) -> None:
        if flame is None or flame.roi is None:
            return
        self.flame_ms.append(flame.processing_ms)
        if flame.present:
            self.flame_frames += 1
            self.flame_areas.append(flame.area)
            self.flame_conf = max(self.flame_conf, flame.confidence)

    def summary(self) -> str:
        wall = time.monotonic() - self.wall_start
        cpu = 100 * (time.process_time() - self.cpu_start) / wall if wall > 0 else 0.0
        if self.frames == 0:
            return f"cpu={cpu:.0f}% gate_open=-"
        parts = [
            f"cpu={cpu:.0f}%",
            f"gate_open={100 * self.open_frames / self.frames:.0f}%",
            f"motion_max={self.max_ratio:.3f}",
            f"gate_ms={self.gate_ms / self.frames:.2f}",
        ]
        if self.proc_ms:
            parts.append(f"proc_ms={statistics.mean(self.proc_ms):.1f}")
        if self.overlay_ms:
            parts.append(f"overlay_ms={statistics.mean(self.overlay_ms):.1f}")
        if self.infer_frames:
            n = self.infer_frames
            parts += [
                f"inferred={n}",
                f"face={100 * self.face_frames / n:.0f}%",
                f"hand={100 * self.hand_frames / n:.0f}%",
                f"both={100 * self.both_frames / n:.0f}%",
                f"hand_near_face={100 * self.near_face_frames / n:.0f}%",
                f"kept_by_hand={self.by_hand_frames}",
                f"lm_ms={self.infer_ms / n:.1f}",
                f"at_mouth={100 * self.near_frames / n:.0f}%",
                f"approaches={self.approaches}",
            ]
            if self.face_widths:
                w = sorted(self.face_widths)
                parts.append(f"face_w={w[len(w) // 2]:.0f}px")
            if self.distances:
                d = sorted(self.distances)
                parts.append(f"h2m_min={d[0]:.2f} h2m_med={d[len(d) // 2]:.2f}")
            parts += [
                f"flame={100 * self.flame_frames / n:.0f}%",
                f"flames={self.flame_sightings}",
                f"events={self.events}",
            ]
            if self.flame_ms:
                parts.append(f"flame_ms={statistics.mean(self.flame_ms):.2f}")
            if self.flame_areas:
                parts.append(
                    f"flame_area_max={max(self.flame_areas)} flame_conf_max={self.flame_conf:.2f}"
                )
        return " ".join(parts)


def _print_stats(src: FrameSource, window: _StatsWindow, final: bool = False) -> None:
    s = src.stats
    prefix = "done:" if final else "stats:"
    print(
        f"{prefix} fps={s.measured_fps:.1f} emitted={s.frames_emitted} read={s.frames_read} "
        f"dropped={s.frames_dropped} reconnects={s.reconnects} connected={s.connected} "
        f"{window.summary()}",
        flush=True,
    )


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())
