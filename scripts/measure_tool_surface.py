#!/usr/bin/env python3
"""Measure the fixed cost of being connected: tool count and ``tools/list`` size (L0-F-031).

    python scripts/measure_tool_surface.py            # print count, bytes, tokens, bytes per tool
    python scripts/measure_tool_surface.py --check    # exit 1 when over tests/surface_budget.json

The budget is raised deliberately, per phase, by editing ``tests/surface_budget.json``. Claude Code
defers MCP tools by default, so this matters most to clients that load every tool up front.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
BUDGET = ROOT / "tests" / "surface_budget.json"
BYTES_PER_TOKEN = 4.0  # rough, matches research/08's 165,865 bytes ~ 41.5k tokens


def measure() -> dict:
    import cutmaster_ai  # noqa: F401  registers every tool
    from cutmaster_ai.config import mcp

    tools = asyncio.run(mcp.list_tools())
    payload = [t.to_mcp_tool().model_dump(mode="json", exclude_none=True) for t in tools]
    size = len(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    return {
        "tools": len(tools),
        "bytes": size,
        "tokens": round(size / BYTES_PER_TOKEN),
        "bytes_per_tool": round(size / max(len(tools), 1)),
    }


def main(argv: list[str]) -> int:
    m = measure()
    print(
        f"tools={m['tools']} bytes={m['bytes']} tokens~{m['tokens']} "
        f"bytes_per_tool={m['bytes_per_tool']}"
    )
    if "--check" not in argv:
        return 0
    budget = json.loads(BUDGET.read_text())
    over = [f"{k}: {m[k]} > budget {budget[k]}" for k in ("tools", "bytes") if m[k] > budget[k]]
    if over:
        print("::error::tool surface over budget: " + "; ".join(over), file=sys.stderr)
        print(
            "Raise tests/surface_budget.json deliberately if the growth is intended.",
            file=sys.stderr,
        )
        return 1
    print(f"within budget (tools <= {budget['tools']}, bytes <= {budget['bytes']})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
