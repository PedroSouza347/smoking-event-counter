"""MediaPipe model files: registry, download and integrity check.

MediaPipe Tasks needs model files that are not bundled with the Python
package. They are downloaded from Google's official MediaPipe model storage
into ``landmarks.model_dir`` (``models/`` by default, git-ignored).

Each model is pinned to a fixed version URL and verified with SHA-256, so a
changed or corrupted file is rejected instead of silently used.
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

_BASE = "https://storage.googleapis.com/mediapipe-models"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    filename: str
    url: str
    sha256: str
    size: int
    description: str


MODELS: dict[str, ModelSpec] = {
    "hand": ModelSpec(
        name="hand",
        filename="hand_landmarker.task",
        url=f"{_BASE}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        sha256="fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
        size=7_819_105,
        description="MediaPipe Hand Landmarker (21 landmarks per hand)",
    ),
    "face": ModelSpec(
        name="face",
        filename="face_landmarker.task",
        url=f"{_BASE}/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        sha256="64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
        size=3_758_596,
        description="MediaPipe Face Landmarker (478 landmarks, including lips)",
    ),
}


class ModelError(RuntimeError):
    """Raised when a model file is missing, cannot be downloaded or fails verification."""


def model_path(name: str, model_dir: str | Path) -> Path:
    return Path(model_dir) / MODELS[name].filename


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_valid(spec: ModelSpec, model_dir: str | Path) -> bool:
    """True when the model file exists and matches the pinned SHA-256."""
    path = Path(model_dir) / spec.filename
    return path.is_file() and path.stat().st_size == spec.size and sha256_of(path) == spec.sha256


def missing_models(model_dir: str | Path) -> list[ModelSpec]:
    """Models that are absent or fail verification."""
    return [spec for spec in MODELS.values() if not is_valid(spec, model_dir)]


def require_models(model_dir: str | Path) -> dict[str, Path]:
    """Return paths of all models, or raise ModelError naming what is missing."""
    missing = missing_models(model_dir)
    if missing:
        names = ", ".join(spec.filename for spec in missing)
        raise ModelError(
            f"Missing or invalid model file(s) in {model_dir}: {names}. "
            "Run `smoking-counter models download`."
        )
    return {name: model_path(name, model_dir) for name in MODELS}


def download_model(spec: ModelSpec, model_dir: str | Path, timeout_s: float = 60.0) -> Path:
    """Download one model, verify it and move it into place atomically.

    The file is written to a temporary file first; it only replaces the
    target after the SHA-256 matches, so an interrupted or tampered download
    never leaves a bad model behind.
    """
    target_dir = Path(model_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / spec.filename
    fd, tmp_name = tempfile.mkstemp(prefix=f".{spec.filename}.", dir=target_dir)
    tmp = Path(tmp_name)
    try:
        digest = hashlib.sha256()
        with (
            os.fdopen(fd, "wb") as out,
            urllib.request.urlopen(spec.url, timeout=timeout_s) as resp,
        ):  # noqa: S310 - fixed https URLs
            for chunk in iter(lambda: resp.read(1 << 16), b""):
                digest.update(chunk)
                out.write(chunk)
        actual = digest.hexdigest()
        if actual != spec.sha256:
            raise ModelError(
                f"{spec.filename}: SHA-256 mismatch (expected {spec.sha256}, got {actual}). "
                "The file was not installed."
            )
        os.replace(tmp, target)
    except ModelError:
        raise
    except OSError as exc:
        raise ModelError(f"{spec.filename}: download failed: {exc}") from exc
    finally:
        tmp.unlink(missing_ok=True)
    logger.info("Installed %s (%d bytes)", target, spec.size)
    return target


def download_missing(model_dir: str | Path) -> list[Path]:
    """Download every model that is missing or invalid. Returns installed paths."""
    return [download_model(spec, model_dir) for spec in missing_models(model_dir)]
