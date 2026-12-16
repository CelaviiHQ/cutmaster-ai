"""L0-F-011 / F-013: the real server carries annotations and the safety middleware."""

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import cutmaster_ai
from cutmaster_ai.config import mcp
from cutmaster_ai.safety.destructive import SafetyMiddleware

ROOT = Path(__file__).resolve().parent.parent


def test_start_up_installed_the_safety_middleware():
    assert any(isinstance(m, SafetyMiddleware) for m in mcp.middleware)


def test_every_tool_is_annotated_titled_and_tagged_by_the_registration_wrapper():
    tools = asyncio.run(mcp.list_tools())
    assert len(tools) >= 284
    for t in tools:
        assert t.annotations is not None and t.annotations.openWorldHint is not None, t.name
        assert t.title, t.name
        assert any(tag.startswith("safety:") for tag in t.tags), t.name


def _listed_in_subprocess(**env) -> list[dict]:
    code = (
        "import asyncio, json, cutmaster_ai\n"
        "from cutmaster_ai.config import mcp\n"
        "print(json.dumps([[t.name, t.annotations.readOnlyHint] for t in asyncio.run(mcp.list_tools())]))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src"), **env},
        stdin=subprocess.DEVNULL,
        timeout=120,
    )
    assert out.returncode == 0, out.stderr[-800:]
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize(
    "env,check",
    [
        ({"CUTMASTER_SAFE_MODE": "readonly"}, lambda rows: all(ro for _, ro in rows)),
        (
            {"CUTMASTER_DISABLE_CODE_EXECUTION": "1"},
            lambda rows: (
                not {"cutmaster_execute_python", "cutmaster_execute_lua"} & {n for n, _ in rows}
            ),
        ),
    ],
)
def test_switches_apply_at_server_start(env, check):
    rows = _listed_in_subprocess(**env)
    assert rows and check(rows)


def test_default_start_shows_everything():
    names = {n for n, _ in _listed_in_subprocess()}
    assert {"cutmaster_execute_python", "cutmaster_get_current_project"} <= names
    assert cutmaster_ai.mcp is mcp
