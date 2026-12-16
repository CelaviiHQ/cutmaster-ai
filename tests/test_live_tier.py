"""The live tier's own bookkeeping runs offline (L0-F-030)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = json.loads((ROOT / "tests" / "live_manifest.json").read_text())
CLASSES = set(MANIFEST["_classes"]) - {"unreviewed"}


def test_every_live_script_is_classified():
    scripts = {p.relative_to(ROOT).as_posix() for p in (ROOT / "tests" / "live").glob("test_*.py")}
    classified = MANIFEST["scripts"]
    assert scripts == set(classified), f"unclassified or stale: {scripts ^ set(classified)}"
    bad = {s: c for s, c in classified.items() if c not in CLASSES}
    assert not bad, f"classification must be one of {sorted(CLASSES)}: {bad}"


def test_ledger_appends_the_documented_row(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import live_ledger

    target = tmp_path / "runs.jsonl"
    live_ledger.append("tests/live/test_x.py", "passed", "21.2.1.7", path=target)
    row = json.loads(target.read_text().splitlines()[-1])
    assert set(row) >= {"commit", "resolve_build", "os", "script", "outcome"}
    assert row["resolve_build"] == "21.2.1.7"


def test_live_marker_is_registered_and_deselected_by_default():
    # collection-level: the marker exists and the default addopts deselects it
    text = (ROOT / "pyproject.toml").read_text()
    assert "not live" in text and '"live:' in text
