"""Tests for smoking_counter.models using local file:// URLs (no network)."""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path

import pytest

from smoking_counter import models
from smoking_counter.models import (
    ModelError,
    ModelSpec,
    download_missing,
    download_model,
    is_valid,
    missing_models,
    require_models,
)


def _spec_for(source: Path, name: str = "hand", sha: str | None = None) -> ModelSpec:
    data = source.read_bytes()
    return ModelSpec(
        name=name,
        filename=f"{name}_model.task",
        url=source.as_uri(),
        sha256=sha or hashlib.sha256(data).hexdigest(),
        size=len(data),
        description="test model",
    )


def test_pinned_specs_are_well_formed() -> None:
    for spec in models.MODELS.values():
        assert spec.url.startswith("https://storage.googleapis.com/mediapipe-models/")
        assert "/latest/" not in spec.url  # pinned version, not a moving target
        assert len(spec.sha256) == 64
        assert spec.url.endswith(spec.filename)


def test_download_verifies_and_installs(tmp_path: Path) -> None:
    source = tmp_path / "src.bin"
    source.write_bytes(b"model-bytes" * 1000)
    spec = _spec_for(source)
    target = download_model(spec, tmp_path / "models")
    assert target.read_bytes() == source.read_bytes()
    assert is_valid(spec, tmp_path / "models")


def test_download_rejects_wrong_hash_and_leaves_nothing(tmp_path: Path) -> None:
    source = tmp_path / "src.bin"
    source.write_bytes(b"tampered")
    spec = _spec_for(source, sha="0" * 64)
    with pytest.raises(ModelError, match="SHA-256 mismatch"):
        download_model(spec, tmp_path / "models")
    assert list((tmp_path / "models").iterdir()) == []  # no partial or temp file


def test_download_failure_is_reported(tmp_path: Path) -> None:
    spec = dataclasses.replace(
        _spec_for(_write(tmp_path / "x.bin", b"x")), url=(tmp_path / "missing.bin").as_uri()
    )
    with pytest.raises(ModelError, match="download failed"):
        download_model(spec, tmp_path / "models")


def test_corrupted_file_is_invalid(tmp_path: Path) -> None:
    source = _write(tmp_path / "src.bin", b"abc" * 100)
    spec = _spec_for(source)
    model_dir = tmp_path / "models"
    download_model(spec, model_dir)
    (model_dir / spec.filename).write_bytes(b"abc" * 99 + b"abd")  # same size, different bytes
    assert not is_valid(spec, model_dir)


def test_missing_and_require_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hand = _spec_for(_write(tmp_path / "h.bin", b"hand"), "hand")
    face = _spec_for(_write(tmp_path / "f.bin", b"face"), "face")
    monkeypatch.setattr(models, "MODELS", {"hand": hand, "face": face})
    model_dir = tmp_path / "models"

    assert {s.name for s in missing_models(model_dir)} == {"hand", "face"}
    with pytest.raises(ModelError, match="smoking-counter models download"):
        require_models(model_dir)

    installed = download_missing(model_dir)
    assert len(installed) == 2
    assert missing_models(model_dir) == []
    assert download_missing(model_dir) == []  # nothing left to do
    paths = require_models(model_dir)
    assert paths["hand"].name == "hand_model.task"


def _write(path: Path, data: bytes) -> Path:
    path.write_bytes(data)
    return path
