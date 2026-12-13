#!/usr/bin/env python3
"""Dump the cutmaster-ai MCP tool surface to a deterministic JSON snapshot.

The snapshot is the machine-readable counterpart to SURFACE.md: it captures
every `@mcp.tool`'s name, description, title, tags, annotations, input
parameter schema, and output schema. CI (`.github/workflows/ci.yml` → `surface` job) regenerates this at
PR time and fails if the snapshot diverges from `tests/surface_snapshot.json`
without a matching CHANGELOG entry under `## [Unreleased]`.

Regenerate after an intentional signature change:

    uv run python scripts/dump_surface.py > tests/surface_snapshot.json

``--surface slim`` or ``--surface search`` dumps the list a client of that surface receives
(``src/cutmaster_ai/surface.py``); the committed snapshot is always the full registry.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import cutmaster_ai  # noqa: F401, E402 — triggers tool registration
from cutmaster_ai.config import mcp  # noqa: E402


def _annotations(value) -> dict | None:
    if value is None:
        return None
    if isinstance(value, dict):
        return value
    return value.model_dump(exclude_none=True)


async def _build_snapshot(surface_name: str = "full") -> dict:
    # The snapshot is the registry as registered, whatever CUTMASTER_SURFACE says; the middleware
    # that slims the wire is bypassed.  ``--surface slim|search`` dumps what a client of that surface sees.
    from cutmaster_ai import surface

    tools = surface.apply_surface(await mcp.list_tools(run_middleware=False), surface_name)
    entries = [
        {
            "name": t.name,
            "description": (t.description or "").strip(),
            "title": t.title,
            "tags": sorted(t.tags or ()),
            "annotations": _annotations(t.annotations),
            "parameters": t.parameters,
            "output_schema": t.output_schema,
        }
        for t in tools
    ]
    entries.sort(key=lambda e: e["name"])
    return {"tools": entries}


def main() -> None:
    name = sys.argv[sys.argv.index("--surface") + 1] if "--surface" in sys.argv else "full"
    snapshot = asyncio.run(_build_snapshot(name))
    json.dump(snapshot, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
