"""The documentation describes the implemented behavior: these tests fail when
the code or the defaults change without the docs."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from smoking_counter.config import load_config
from smoking_counter.evaluation import DUPLICATE, UNLABELED

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
METHODOLOGY = (DOCS / "METHODOLOGY.md").read_text(encoding="utf-8")
PRIVACY = (DOCS / "PRIVACY.md").read_text(encoding="utf-8")
README = (ROOT / "README.md").read_text(encoding="utf-8")


def _section(text: str, heading: str) -> str:
    start = text.index(heading)
    nxt = re.search(r"^#{2,3} ", text[start + len(heading) :], re.M)
    return text[start : start + len(heading) + nxt.start()] if nxt else text[start:]


@pytest.mark.parametrize("text", [METHODOLOGY, PRIVACY], ids=["methodology", "privacy"])
def test_no_section_is_left_as_an_outline(text: str) -> None:
    assert "status: outline" not in text.lower()
    assert "to be completed" not in text.lower()
    # Every top-level section, with its subsections, has real content.
    for body in re.split(r"^## .*$", text, flags=re.M)[1:]:
        assert len(body.split()) >= 25, body[:80]
    # Every subsection has text of its own.
    for body in re.split(r"^#{2,3} .*$", text, flags=re.M)[1:]:
        if not body.strip():
            continue  # a ## heading directly followed by its first ###
        assert len(body.split()) >= 10, body[:80]


def test_parameter_table_matches_the_default_config() -> None:
    config = load_config(ROOT / "configs" / "default.yaml")
    table = _section(METHODOLOGY, "### 3.2 Default parameters")
    rows = re.findall(r"^\| `([a-z_]+)\.([a-z_]+)` \| ([^|]+) \|", table, flags=re.M)
    assert len(rows) >= 15
    for section, key, documented in rows:
        actual = getattr(getattr(config, section), key)
        if isinstance(actual, str):
            assert documented.strip() == actual, f"{section}.{key}"
        else:
            assert float(documented) == pytest.approx(actual), f"{section}.{key}"


def test_methodology_names_the_fp_buckets_and_commands() -> None:
    assert f"`{DUPLICATE}`" in METHODOLOGY and f"`{UNLABELED}`" in METHODOLOGY
    for command in ("smoking-counter evaluate", "scripts/calibrate.py", "--allow-retest"):
        assert command in METHODOLOGY
    assert "not a medical device" in METHODOLOGY.lower()


def test_privacy_states_the_default_and_how_to_delete() -> None:
    assert "By default no frame, image or video is ever written to disk" in PRIVACY
    deletion = _section(PRIVACY, "### 6.2 Deleting data")
    for path in ("data/events.sqlite3", "recordings", "reports", "configs/local.yaml"):
        assert path in deletion or path.replace("/", "\\") in deletion, path
    assert "```powershell" in deletion and "```bash" in deletion
    assert "not a medical device" in PRIVACY.lower()


def test_privacy_matches_the_default_config() -> None:
    config = load_config(ROOT / "configs" / "default.yaml")
    assert config.privacy.privacy_mode is True and config.privacy.record_frames is False
    assert f"default `{config.storage.database_path}`" in PRIVACY
    assert f"default `{config.storage.recordings_dir}/`" in PRIVACY


def test_readme_status_is_current() -> None:
    assert "early scaffold" not in README
    assert "Planned command" not in README
    for command in ("smoking-counter run", "smoking-counter analyze", "smoking-counter evaluate"):
        assert command in README
