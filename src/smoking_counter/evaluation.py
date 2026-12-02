"""Evaluation against self-recorded, labeled sessions.

This module defines the ground-truth formats of the evaluation protocol
(``docs/METHODOLOGY.md`` section 6) and loads and validates them:

* **Labels** (``labels.csv``): one row per labeled action in a recording,
  with the columns :data:`LABEL_COLUMNS`. Times are positions in the video,
  ``H:MM:SS``, ``MM:SS`` or seconds, with optional decimals.
* **Splits** (``splits.csv``): which recordings are used for calibration and
  which are held out for the final test, with the columns :data:`SPLIT_COLUMNS`.

It also scores predictions against the labels (section 6.3 and 7):

* :func:`match_session` pairs predicted events with ``lighting`` labels,
  one-to-one, within the tolerance :data:`MATCH_BEFORE_S` /
  :data:`MATCH_AFTER_S`. It is a pure function.
* :class:`Metrics` holds TP, FP, FN and the observed time, and derives
  precision, recall, F1 and false positives per observed hour.
* :func:`evaluate_predictions` scores every session and the total, and
  :class:`EvaluationReport` writes the result as JSON and Markdown.
* :func:`run_recording` runs the full detection pipeline offline on one
  recording and returns its predictions; ``smoking-counter evaluate`` ties it
  all together.
"""

from __future__ import annotations

import csv
import json
import logging
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from smoking_counter.config import Config
    from smoking_counter.pipeline import Detector

logger = logging.getLogger(__name__)

LABEL_COLUMNS = ("session_id", "event_start", "event_end", "type", "notes")
SPLIT_COLUMNS = ("session_id", "split")

POSITIVE_TYPE = "lighting"
NEGATIVE_TYPES = (
    "drink",
    "eat",
    "phone",
    "face_touch",
    "yawn_cough",
    "other_hand_to_mouth",
    "other_flame",
)
LABEL_TYPES = (POSITIVE_TYPE, *NEGATIVE_TYPES)
SPLITS = ("calibration", "test")

MATCH_BEFORE_S = 2.0
"""A predicted event may be up to this many seconds before the labeled start."""
MATCH_AFTER_S = 5.0
"""A predicted event may be up to this many seconds after the labeled end."""

_TIME = re.compile(r"^(?:(?:(\d+):)?([0-5]?\d):)?(\d+(?:\.\d+)?)$")


class LabelError(ValueError):
    """A label or split file does not follow the protocol format."""


def parse_time(value: str) -> float:
    """Video position ``H:MM:SS``, ``MM:SS`` or seconds (decimals allowed) -> seconds."""
    m = _TIME.match(value.strip())
    if not m:
        raise ValueError(f"expected H:MM:SS, MM:SS or seconds, got {value!r}")
    hours, minutes, seconds = m.groups()
    if (hours or minutes) and float(seconds) >= 60:
        raise ValueError(f"seconds must be below 60 in {value!r}")
    return int(hours or 0) * 3600 + int(minutes or 0) * 60 + float(seconds)


@dataclass(frozen=True)
class Label:
    session_id: str
    start: float
    """Seconds from the start of the recording."""
    end: float
    type: str
    notes: str = ""

    @property
    def is_positive(self) -> bool:
        return self.type == POSITIVE_TYPE


def _read_rows(path: Path, columns: tuple[str, ...]) -> Iterable[tuple[int, dict[str, str]]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        header = tuple(h.strip() for h in (reader.fieldnames or ()))
        if header != columns:
            raise LabelError(f"{path}: header must be {','.join(columns)}, got {','.join(header)}")
        for line, row in enumerate(reader, start=2):
            if not any((v or "").strip() for v in row.values()):
                continue  # blank line
            yield line, {k.strip(): (v or "").strip() for k, v in row.items() if k}


def load_labels(path: str | Path) -> list[Label]:
    """Read and validate a label file. Raises :class:`LabelError` naming the line."""
    path = Path(path)
    labels: list[Label] = []
    for line, row in _read_rows(path, LABEL_COLUMNS):
        where = f"{path}:{line}"
        if not row["session_id"]:
            raise LabelError(f"{where}: session_id is empty")
        try:
            start, end = parse_time(row["event_start"]), parse_time(row["event_end"])
        except ValueError as exc:
            raise LabelError(f"{where}: {exc}") from None
        if end < start:
            raise LabelError(f"{where}: event_end is before event_start")
        if row["type"] not in LABEL_TYPES:
            raise LabelError(f"{where}: type must be one of {', '.join(LABEL_TYPES)}")
        labels.append(Label(row["session_id"], start, end, row["type"], row["notes"]))
    return sorted(labels, key=lambda lb: (lb.session_id, lb.start))


def load_splits(path: str | Path) -> dict[str, str]:
    """Read and validate a split file: ``{session_id: "calibration" | "test"}``."""
    path = Path(path)
    splits: dict[str, str] = {}
    for line, row in _read_rows(path, SPLIT_COLUMNS):
        where = f"{path}:{line}"
        session, split = row["session_id"], row["split"]
        if not session:
            raise LabelError(f"{where}: session_id is empty")
        if split not in SPLITS:
            raise LabelError(f"{where}: split must be one of {', '.join(SPLITS)}")
        if session in splits:
            raise LabelError(f"{where}: session {session} is listed twice")
        splits[session] = split
    return splits


# ------------------------------------------------------------------- matching

VIDEO_SUFFIXES = (".mp4", ".avi", ".mkv", ".mov")
UNLABELED = "unlabeled"
"""FP bucket for predictions outside every label."""
DUPLICATE = "lighting_duplicate"
"""FP bucket for an extra prediction inside the window of a ``lighting`` label."""


@dataclass(frozen=True)
class Prediction:
    """A predicted lighting event in a recording."""

    session_id: str
    time: float
    """Video position, in seconds, of the frame that confirmed the event."""
    confidence: float = 0.0


def match_window(label: Label) -> tuple[float, float]:
    """Video times in which a prediction matches ``label`` (section 6.3)."""
    return label.start - MATCH_BEFORE_S, label.end + MATCH_AFTER_S


@dataclass(frozen=True)
class SessionMatch:
    """Outcome of matching one session."""

    matched: tuple[tuple[Label, Prediction], ...]
    """True positives: (lighting label, prediction) pairs."""
    false_positives: tuple[Prediction, ...]
    missed: tuple[Label, ...]
    """False negatives: lighting labels without a prediction."""
    fp_by_type: Mapping[str, int] = field(default_factory=dict)
    """False positives per negative label type, :data:`DUPLICATE` or :data:`UNLABELED`."""


def match_session(predictions: Iterable[Prediction], labels: Iterable[Label]) -> SessionMatch:
    """Pair predictions with ``lighting`` labels of one session, one-to-one.

    Labels are taken in order of the end of their window, and each takes the
    earliest unused prediction inside its window. For points and intervals
    this greedy order gives the largest possible number of pairs. Every
    prediction left over is a false positive, including a second prediction
    inside an already matched window.
    """
    preds = sorted(predictions, key=lambda p: p.time)
    labels = list(labels)
    positives = sorted(
        (lb for lb in labels if lb.is_positive), key=lambda lb: (match_window(lb)[1], lb.start)
    )
    used = [False] * len(preds)
    matched: list[tuple[Label, Prediction]] = []
    missed: list[Label] = []
    for label in positives:
        lo, hi = match_window(label)
        for i, p in enumerate(preds):
            if not used[i] and lo <= p.time <= hi:
                used[i] = True
                matched.append((label, p))
                break
        else:
            missed.append(label)

    # Where each false positive happened: a second prediction for a lighting
    # action, a labeled negative action, or unlabeled time.
    causes = [(lb, DUPLICATE) for lb in positives] + [
        (lb, lb.type) for lb in sorted(labels, key=lambda lb: lb.start) if not lb.is_positive
    ]
    false_positives = tuple(p for i, p in enumerate(preds) if not used[i])
    fp_by_type: Counter[str] = Counter()
    for p in false_positives:
        cause = next(
            (c for lb, c in causes if match_window(lb)[0] <= p.time <= match_window(lb)[1]),
            UNLABELED,
        )
        fp_by_type[cause] += 1
    return SessionMatch(
        matched=tuple(sorted(matched, key=lambda m: m[0].start)),
        false_positives=false_positives,
        missed=tuple(sorted(missed, key=lambda lb: lb.start)),
        fp_by_type=dict(fp_by_type),
    )


# -------------------------------------------------------------------- metrics


def _ratio(num: float, den: float) -> float | None:
    return num / den if den > 0 else None


@dataclass(frozen=True)
class Metrics:
    """Detection counts over some observed time, and the metrics of section 7."""

    tp: int = 0
    fp: int = 0
    fn: int = 0
    observed_s: float = 0.0
    """Total duration of the evaluated recordings."""
    fp_by_type: Mapping[str, int] = field(default_factory=dict)

    @classmethod
    def from_match(cls, match: SessionMatch, observed_s: float) -> Metrics:
        return cls(
            tp=len(match.matched),
            fp=len(match.false_positives),
            fn=len(match.missed),
            observed_s=observed_s,
            fp_by_type=dict(match.fp_by_type),
        )

    def __add__(self, other: Metrics) -> Metrics:
        by_type = Counter(self.fp_by_type)
        by_type.update(other.fp_by_type)
        return Metrics(
            self.tp + other.tp,
            self.fp + other.fp,
            self.fn + other.fn,
            self.observed_s + other.observed_s,
            dict(by_type),
        )

    @property
    def observed_hours(self) -> float:
        return self.observed_s / 3600

    @property
    def precision(self) -> float | None:
        """TP / (TP + FP); None without any prediction."""
        return _ratio(self.tp, self.tp + self.fp)

    @property
    def recall(self) -> float | None:
        """TP / (TP + FN); None without any lighting label."""
        return _ratio(self.tp, self.tp + self.fn)

    @property
    def f1(self) -> float | None:
        """2 TP / (2 TP + FP + FN), the harmonic mean of precision and recall.

        0 when there are errors but no TP; None with no prediction and no label.
        """
        return _ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn)

    @property
    def fp_per_hour(self) -> float | None:
        """False positives per hour of recording (observed time, section 6.3)."""
        return _ratio(self.fp, self.observed_hours)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "observed_hours": round(self.observed_hours, 4),
            "precision": _round(self.precision),
            "recall": _round(self.recall),
            "f1": _round(self.f1),
            "fp_per_hour": _round(self.fp_per_hour),
            "fp_by_type": dict(sorted(self.fp_by_type.items())),
        }


def _round(value: float | None, digits: int = 4) -> float | None:
    return None if value is None else round(value, digits)


# --------------------------------------------------------------------- report


@dataclass(frozen=True)
class SessionResult:
    session_id: str
    split: str | None
    metrics: Metrics


@dataclass(frozen=True)
class EvaluationReport:
    """Per-session and total metrics of one evaluation run."""

    sessions: tuple[SessionResult, ...]
    split: str
    """``calibration``, ``test`` or ``all``."""
    config_hash: str = ""
    created_utc: str = ""
    notes: tuple[str, ...] = ()

    @property
    def total(self) -> Metrics:
        return sum((s.metrics for s in self.sessions), Metrics())

    def split_totals(self) -> dict[str, Metrics]:
        """Totals per split, when the sessions come from more than one split."""
        totals: dict[str, Metrics] = {}
        for s in self.sessions:
            if s.split is not None:
                totals[s.split] = totals.get(s.split, Metrics()) + s.metrics
        return totals if len(totals) > 1 else {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "created_utc": self.created_utc,
            "config_hash": self.config_hash,
            "match_window_s": {"before_start": MATCH_BEFORE_S, "after_end": MATCH_AFTER_S},
            "notes": list(self.notes),
            "total": self.total.to_dict(),
            "split_totals": {k: m.to_dict() for k, m in self.split_totals().items()},
            "sessions": [
                {"session_id": s.session_id, "split": s.split, **s.metrics.to_dict()}
                for s in self.sessions
            ],
        }

    def to_markdown(self) -> str:
        header = (
            "| session | split | hours | TP | FP | FN | precision | recall | F1 | FP/h |\n"
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"
        )
        rows = [_md_row(s.session_id, s.split or "-", s.metrics) for s in self.sessions]
        rows += [_md_row(f"**{name}**", name, m) for name, m in self.split_totals().items()]
        rows.append(_md_row("**total**", self.split, self.total))
        lines = [
            f"# Evaluation: {self.split} split",
            "",
            f"- created (UTC): {self.created_utc}",
            f"- config hash: `{self.config_hash}`",
            f"- match window: label start - {MATCH_BEFORE_S:g} s to label end + "
            f"{MATCH_AFTER_S:g} s, one-to-one",
            *(f"- note: {n}" for n in self.notes),
            "",
            header,
            *rows,
        ]
        fp_by_type = self.total.fp_by_type
        if fp_by_type:
            lines += ["", "False positives by labeled action:", "", "| action | FP |", "|---|---:|"]
            lines += [f"| {t} | {n} |" for t, n in sorted(fp_by_type.items())]
        return "\n".join(lines) + "\n"

    def write(self, directory: str | Path, stem: str) -> tuple[Path, Path]:
        """Write ``<stem>.json`` and ``<stem>.md`` in ``directory``."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        json_path = directory / f"{stem}.json"
        md_path = directory / f"{stem}.md"
        json_path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        md_path.write_text(self.to_markdown(), encoding="utf-8")
        return json_path, md_path


def _fmt(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _md_row(name: str, split: str, m: Metrics) -> str:
    return (
        f"| {name} | {split} | {m.observed_hours:.2f} | {m.tp} | {m.fp} | {m.fn} | "
        f"{_fmt(m.precision)} | {_fmt(m.recall)} | {_fmt(m.f1)} | {_fmt(m.fp_per_hour)} |"
    )


def evaluate_predictions(
    predictions: Iterable[Prediction],
    labels: Iterable[Label],
    durations: Mapping[str, float],
    splits: Mapping[str, str] | None = None,
    split: str = "all",
    config_hash: str = "",
    notes: Sequence[str] = (),
) -> EvaluationReport:
    """Score predictions against labels for the sessions in ``durations``.

    Args:
        durations: Recorded duration in seconds of every evaluated session. A
            session without predictions or labels still counts its time.
        splits: Session to split, shown in the report.

    Raises:
        ValueError: if a prediction or label belongs to a session not in ``durations``.
    """
    by_session_preds: dict[str, list[Prediction]] = {s: [] for s in durations}
    by_session_labels: dict[str, list[Label]] = {s: [] for s in durations}
    for p in predictions:
        if p.session_id not in durations:
            raise ValueError(f"prediction for unknown session {p.session_id}")
        by_session_preds[p.session_id].append(p)
    for lb in labels:
        if lb.session_id not in durations:
            raise ValueError(f"label for session {lb.session_id}, which has no recording")
        by_session_labels[lb.session_id].append(lb)
    results = tuple(
        SessionResult(
            session,
            (splits or {}).get(session),
            Metrics.from_match(
                match_session(by_session_preds[session], by_session_labels[session]),
                durations[session],
            ),
        )
        for session in sorted(durations)
    )
    return EvaluationReport(
        sessions=results,
        split=split,
        config_hash=config_hash,
        created_utc=datetime.now(UTC).isoformat(timespec="seconds"),
        notes=tuple(notes),
    )


def write_predictions(predictions: Iterable[Prediction], path: str | Path) -> Path:
    """CSV of predicted events: ``session_id,time_s,confidence``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("session_id", "time_s", "confidence"))
        for p in predictions:
            writer.writerow((p.session_id, f"{p.time:.3f}", f"{p.confidence:.3f}"))
    return path


# ------------------------------------------------------------ offline running


def find_recordings(directory: str | Path) -> dict[str, Path]:
    """Videos in ``directory`` by session id (the file name without extension)."""
    directory = Path(directory)
    if not directory.is_dir():
        raise LabelError(f"recordings directory not found: {directory}")
    found: dict[str, Path] = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES:
            if path.stem in found:
                raise LabelError(
                    f"two recordings for session {path.stem}: {found[path.stem]}, {path}"
                )
            found[path.stem] = path
    return found


@dataclass(frozen=True)
class RecordingResult:
    session_id: str
    predictions: tuple[Prediction, ...]
    duration_s: float
    """Duration of the video, from its frame count and frame rate."""
    frames: int
    """Frames processed by the pipeline (after subsampling to ``capture.target_fps``)."""


def run_recording(
    path: str | Path,
    config: Config,
    detector_factory: Callable[[], Detector] | None,
    session_id: str | None = None,
) -> RecordingResult:
    """Run the full pipeline on a recording, as fast as possible.

    Frames are read with the file mode of :class:`~smoking_counter.capture.FrameSource`
    (subsampled to ``capture.target_fps``) and timestamped by their position in
    the video, so predictions are video times like the labels. A new detector is
    created for each recording because MediaPipe needs increasing timestamps.
    """
    from smoking_counter.capture import FrameSource
    from smoking_counter.pipeline import Pipeline

    path = Path(path)
    session_id = session_id or path.stem
    cap = config.capture
    detector = detector_factory() if detector_factory is not None else None
    pipeline = Pipeline(config, detector)
    predictions: list[Prediction] = []
    src = FrameSource(str(path), target_fps=cap.target_fps, resolution=cap.resolution)
    try:
        src.start()
        for frame in src:
            out = pipeline.process(frame.image, frame.timestamp)
            if out.event is not None:
                event = out.event
                predictions.append(Prediction(session_id, event.timestamp, event.confidence))
        stats = src.stats
        duration = stats.frames_read / src.file_fps if src.file_fps > 0 else 0.0
    finally:
        src.stop()
        if detector is not None:
            detector.close()
    logger.info(
        "%s: %d frames, %.1f min, %d events",
        session_id,
        stats.frames_emitted,
        duration / 60,
        len(predictions),
    )
    return RecordingResult(session_id, tuple(predictions), duration, stats.frames_emitted)
