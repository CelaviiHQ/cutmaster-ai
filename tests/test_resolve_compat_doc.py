"""docs/RESOLVE_COMPAT.md names builds, ledger symbols and tools: each must be real (L10-S-080)."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

import cutmaster_ai  # noqa: F401 -- registers the tools
from cutmaster_ai.config import mcp
from cutmaster_ai.ledger.floors import FLOORS, UNDATED, availability

DOC = Path(__file__).resolve().parent.parent / "docs" / "RESOLVE_COMPAT.md"

# The builds Blackmagic's 21.2.1 changelog dates (ground truth section 5).
DATED_BUILDS = {
    "20.0", "20.1", "20.2", "20.2.2", "21.0", "21.0.4",
    "21.1", "21.1.1", "21.1.2", "21.2", "21.2.1",
}  # fmt: skip


def _table_rows() -> list[tuple[str, list[str]]]:
    """(build cell, [the four other cells]) for each row of the build table."""
    text = DOC.read_text(encoding="utf-8")
    start = text.index("| Build | What you get |")
    rows = []
    for line in text[start:].splitlines()[2:]:
        if not line.startswith("|"):
            break
        cells = [c.strip() for c in line.strip().strip("|").split(" | ")]
        rows.append((cells[0], cells[1:]))
    return rows


def _backticked(cell: str) -> list[str]:
    return re.findall(r"`([^`]+)`", cell)


def test_build_table_parses():
    rows = _table_rows()
    assert len(rows) >= 13
    assert all(len(cells) == 3 for _, cells in rows)


def test_every_build_is_a_dated_build_or_a_named_row():
    builds = [b for b, _ in _table_rows()]
    for build in builds:
        assert build in DATED_BUILDS or build in {"Every build", "Not covered"}, build
    assert set(builds) - {"Every build", "Not covered"} == DATED_BUILDS


def test_symbols_sit_under_their_ledger_floor():
    for build, (_what, _tools, symbols) in _table_rows():
        for symbol in _backticked(symbols):
            if build == "Every build":
                assert symbol in UNDATED or availability(symbol, None).status == "unavailable", (
                    symbol
                )
            else:
                assert symbol in FLOORS, f"{symbol} is not a ledger symbol"
                assert FLOORS[symbol].floor == build, (
                    f"{symbol}: page says {build}, ledger says {FLOORS[symbol].floor}"
                )


def test_every_tool_named_is_registered():
    registered = {t.name for t in asyncio.run(mcp.list_tools(run_middleware=False))}
    for build, (_what, tools, _symbols) in _table_rows():
        for name in _backticked(tools):
            assert name in registered, f"{build}: {name} is not a registered tool"
