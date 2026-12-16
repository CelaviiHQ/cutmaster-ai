"""No hand-typed tool counts in the user docs (L10-S-051).

A tool count in prose goes stale at the next release; the number lives once, in the generated
``docs/MCP_TOOLS.md`` header. This test fails on any ``NN tools`` or ``NNN tools`` in the docs
that people read, so a count is linked, not typed.

Excluded: the generated catalogue itself, ``docs/tool-surface.md`` (a measurement report that
states the registry size it was measured on), the historical ``docs/v5-port-notes.md`` and
``docs/internal/``.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COUNT = re.compile(r"\b\d{2,3}\+? (?:[a-z-]+ ){0,2}tools\b", re.IGNORECASE)
SKIP = {
    "docs/MCP_TOOLS.md",
    "docs/api-limitations.md",
    "docs/tool-surface.md",
    "docs/v5-port-notes.md",
}


def _files() -> list[Path]:
    files = [ROOT / "README.md", ROOT / "CLAUDE.md", ROOT / "SURFACE.md"]
    files += sorted((ROOT / "docs").glob("*.md"))
    return [f for f in files if f.exists() and f.relative_to(ROOT).as_posix() not in SKIP]


def test_no_hand_typed_tool_counts():
    hits = []
    for path in _files():
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for m in COUNT.finditer(line):
                hits.append(f"{path.relative_to(ROOT)}:{n}: {m.group(0)!r}")
    assert not hits, (
        "tool counts are generated, not typed: link docs/MCP_TOOLS.md instead\n" + "\n".join(hits)
    )


def test_generated_catalogue_header_carries_the_count():
    header = (ROOT / "docs" / "MCP_TOOLS.md").read_text(encoding="utf-8").splitlines()[2]
    assert re.search(r"\b\d+ tools total\b", header)
