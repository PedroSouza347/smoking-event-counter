"""Command-line entry point: ``smoking-counter``.

Subcommands:

* ``run``: read the phone stream with the configured settings. Detection is
  not implemented yet, so it currently reports capture statistics only.
* ``analyze``: reports and charts from stored events (issue #12, not yet).
* ``evaluate``: offline evaluation against labeled recordings (issue #14, not yet).

Global options (accepted before or after the subcommand):

* ``--config PATH``: main YAML file, default ``configs/default.yaml``.
  If a ``local.yaml`` exists next to it, it is merged on top automatically.
* ``--local PATH``: explicit override file instead of the automatic one.
* ``--log-level LEVEL``: DEBUG, INFO, WARNING or ERROR.

Exit codes: 0 success, 1 runtime error, 2 invalid usage or configuration,
3 subcommand not implemented yet.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from smoking_counter import __version__
from smoking_counter.config import Config, ConfigError, find_local_override, load_config

if TYPE_CHECKING:
    from smoking_counter.capture import FrameSource

logger = logging.getLogger("smoking_counter")

DEFAULT_CONFIG = Path("configs/default.yaml")
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_NOT_IMPLEMENTED = 3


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
        help="read the phone stream (detection not implemented yet)",
        description="Read the phone stream with the configured settings and report "
        "capture statistics. No frames are saved.",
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
    run.set_defaults(handler=cmd_run)

    analyze = sub.add_parser(
        "analyze", parents=[common], help="daily/hourly counts and charts (not implemented yet)"
    )
    analyze.set_defaults(handler=_not_implemented("analyze", 12))

    evaluate = sub.add_parser(
        "evaluate",
        parents=[common],
        help="evaluate against labeled recordings (not implemented yet)",
    )
    evaluate.set_defaults(handler=_not_implemented("evaluate", 14))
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


def cmd_run(args: argparse.Namespace, config: Config) -> int:
    # Imported here so `--help` and config errors do not pay the OpenCV import cost.
    from smoking_counter.capture import FrameSource
    from smoking_counter.motion_gate import MotionGate

    cap = config.capture
    source = args.source or cap.stream_url
    if config.privacy.record_frames:
        logger.warning("privacy.record_frames is set, but recording is not implemented yet (#11)")
    logger.info("Detection is not implemented yet: reporting capture and motion gate statistics")
    logger.info("Source: %s (target %.1f FPS, %dx%d)", source, cap.target_fps, *cap.resolution)

    mg = config.motion_gate
    gate = MotionGate(method=mg.method, threshold=mg.motion_threshold, hold_s=mg.hold_s)
    window = _GateWindow()
    total = _GateWindow()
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
        return EXIT_ERROR

    start = time.monotonic()
    next_report = start + args.stats_interval
    try:
        while args.seconds is None or time.monotonic() - start < args.seconds:
            frame = src.read(timeout=1.0)
            if frame is None and src.finished:
                break
            if frame is not None:
                if src.stats.reconnects != reconnects_seen:
                    # The scene may have changed while disconnected: relearn it.
                    reconnects_seen = src.stats.reconnects
                    gate.reset()
                # Frames are processed in memory only and never written to disk.
                t0 = time.perf_counter()
                result = gate.update(frame.image, frame.timestamp)
                elapsed_ms = (time.perf_counter() - t0) * 1000
                window.add(result.is_open, result.motion_ratio, elapsed_ms)
                total.add(result.is_open, result.motion_ratio, elapsed_ms)
                # Landmark inference (#6) will run here only when result.is_open.
            if time.monotonic() >= next_report:
                next_report += args.stats_interval
                _print_stats(src, window)
                window = _GateWindow()
    except KeyboardInterrupt:
        logger.info("Stopped by user")
    finally:
        src.stop()
    _print_stats(src, total, final=True)
    return EXIT_OK


class _GateWindow:
    """Motion gate counters over a reporting interval."""

    def __init__(self) -> None:
        self.frames = 0
        self.open_frames = 0
        self.max_ratio = 0.0
        self.total_ms = 0.0

    def add(self, is_open: bool, ratio: float, elapsed_ms: float) -> None:
        self.frames += 1
        self.open_frames += int(is_open)
        self.max_ratio = max(self.max_ratio, ratio)
        self.total_ms += elapsed_ms

    def summary(self) -> str:
        if self.frames == 0:
            return "gate_open=- motion_max=- gate_ms=-"
        return (
            f"gate_open={100 * self.open_frames / self.frames:.0f}% "
            f"motion_max={self.max_ratio:.3f} gate_ms={self.total_ms / self.frames:.2f}"
        )


def _print_stats(src: FrameSource, gate: _GateWindow, final: bool = False) -> None:
    s = src.stats
    prefix = "done:" if final else "stats:"
    print(
        f"{prefix} fps={s.measured_fps:.1f} emitted={s.frames_emitted} read={s.frames_read} "
        f"dropped={s.frames_dropped} reconnects={s.reconnects} connected={s.connected} "
        f"{gate.summary()}",
        flush=True,
    )


def _not_implemented(name: str, issue: int):
    def handler(args: argparse.Namespace, config: Config) -> int:
        print(f"smoking-counter {name}: not implemented yet (see issue #{issue}).", file=sys.stderr)
        return EXIT_NOT_IMPLEMENTED

    return handler


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())
