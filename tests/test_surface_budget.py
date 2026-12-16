"""The tool surface stays inside its budget (L0-F-031)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import measure_tool_surface as mts  # noqa: E402


def test_surface_is_within_budget(capsys):
    assert mts.main(["--check"]) == 0, capsys.readouterr()


def test_check_fails_when_the_budget_is_lowered(tmp_path, monkeypatch, capsys):
    lowered = tmp_path / "budget.json"
    lowered.write_text(json.dumps({"tools": 1, "bytes": 1}))
    monkeypatch.setattr(mts, "BUDGET", lowered)
    assert mts.main(["--check"]) == 1
    assert "over budget" in capsys.readouterr().err
