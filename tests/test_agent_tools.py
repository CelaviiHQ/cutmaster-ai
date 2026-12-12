"""Every tool named in an agent's `tools:` list exists (L10-F-008)."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TOOL_PREFIX = "mcp__cutmaster-ai__"


def _live_tools():
    try:
        import asyncio

        import cutmaster_ai  # noqa: F401  (registers tools)
        from cutmaster_ai.config import mcp

        return {t.name for t in asyncio.run(mcp.list_tools())}
    except Exception:
        src = "".join(p.read_text() for p in (ROOT / "src" / "cutmaster_ai").rglob("*.py"))
        return set(re.findall(r"def (cutmaster_\w+)\(", src))


def _agent_tools(path: Path):
    m = re.match(r"---\n(.*?)\n---", path.read_text(), re.S)
    block = re.search(r"^tools:\n((?:\s+- .*\n?)+)", m.group(1) + "\n", re.M)
    return [ln.strip()[2:].strip() for ln in block.group(1).splitlines()] if block else []


@pytest.mark.parametrize("agent", sorted((ROOT / "agents").glob("*.md")), ids=lambda p: p.stem)
def test_agent_tools_exist(agent):
    live = _live_tools()
    names = _agent_tools(agent)
    assert names, f"{agent.name}: no tools parsed"
    phantom = [n for n in names if n.startswith(TOOL_PREFIX) and n[len(TOOL_PREFIX) :] not in live]
    assert not phantom, f"{agent.name}: unknown tools {phantom}"
