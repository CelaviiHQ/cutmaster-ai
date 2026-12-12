"""The generated docs can be checked for drift (L0-F-037, F-047)."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import gen_api_limitations as gal  # noqa: E402
import gen_tool_docs as gtd  # noqa: E402


def test_tool_docs_check_passes_after_generate_and_fails_after_edit(tmp_path, monkeypatch):
    (tmp_path / "docs").mkdir()
    monkeypatch.setattr(gtd, "ROOT", tmp_path)
    assert asyncio.run(gtd.main([])) == 0
    out = tmp_path / "docs" / "MCP_TOOLS.md"
    assert asyncio.run(gtd.main(["--check"])) == 0
    out.write_text(out.read_text().replace("cutmaster_get_cdl", "cutmaster_get_cdl_RENAMED"))
    assert asyncio.run(gtd.main(["--check"])) == 1


def test_tool_docs_have_class_and_floor_columns():
    text = asyncio.run(gtd.render())
    assert "| Tool | Class | Floor | Description |" in text
    row = next(line for line in text.splitlines() if line.startswith("| `cutmaster_get_cdl`"))
    cells = [c.strip() for c in row.strip("|").split("|")]
    assert cells[2] == "21.2", row  # floors.py via tool_map: TimelineItem.GetCDL


def test_limitations_check_fails_after_a_ledger_edit(tmp_path, monkeypatch):
    monkeypatch.setattr(gal, "OUT", tmp_path / "api-limitations.md")
    assert gal.main([]) == 0
    assert gal.main(["--check"]) == 0
    gal.OUT.write_text(gal.OUT.read_text().replace("Absent on every build", "CHANGED"))
    assert gal.main(["--check"]) == 1


def test_committed_limitations_file_is_current():
    assert gal.main(["--check"]) == 0
