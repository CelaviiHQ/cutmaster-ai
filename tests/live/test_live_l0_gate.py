"""L0-F-022 V3: the MCP server while a script holds the Resolve gate (no Resolve call is made)."""

from __future__ import annotations

import asyncio
import multiprocessing
import os
import time

import pytest

pytestmark = pytest.mark.live


def _hold(seconds, ready):
    from cutmaster_ai import resolve_gate

    with resolve_gate.hold("probe-script", timeout=120):
        ready.set()
        time.sleep(seconds)


def test_server_tool_reports_busy_naming_the_script_that_holds_the_gate(monkeypatch, evidence):
    from fastmcp import Client

    from cutmaster_ai.config import mcp

    monkeypatch.setenv("CUTMASTER_GATE", "1")
    monkeypatch.setenv("CUTMASTER_MCP_ERRORS", "1")
    monkeypatch.setenv("CUTMASTER_GATE_TIMEOUT", "1")
    ready = multiprocessing.Event()
    child = multiprocessing.Process(target=_hold, args=(6, ready))
    child.start()
    assert ready.wait(120)
    try:

        async def call():
            async with Client(mcp) as client:
                t0 = time.monotonic()
                result = await client.call_tool(
                    "cutmaster_get_current_project", {}, raise_on_error=False
                )
                return result, time.monotonic() - t0

        result, waited = asyncio.run(call())
    finally:
        child.join(20)
    text = result.content[0].text
    assert result.is_error and "RESOLVE_BUSY" in text and "probe-script" in text
    assert 0.8 < waited < 4
    assert os.getpid() != child.pid
    evidence("L0-F-022", busy_error=text[:160], waited_s=round(waited, 2))


def test_a_90_second_job_does_not_block_other_tool_calls(monkeypatch, evidence):
    """L0-F-043 V3: a job longer than a client's tool timeout is polled by id, and a job holds the
    gate only around its own Resolve calls, so a tool called meanwhile is answered."""
    import json

    from fastmcp import Client

    from cutmaster_ai import resolve_gate
    from cutmaster_ai.config import mcp
    from cutmaster_ai.resolve import get_resolve
    from cutmaster_ai.utils import jobs

    monkeypatch.setenv("CUTMASTER_GATE", "1")
    monkeypatch.setenv("CUTMASTER_MCP_ERRORS", "1")
    monkeypatch.setenv("CUTMASTER_GATE_TIMEOUT", "60")

    def body():
        reads = 0
        t0 = time.monotonic()
        while time.monotonic() - t0 < 90:
            with resolve_gate.hold("synthetic-job", timeout=120):
                assert get_resolve().GetVersionString()
                reads += 1
            time.sleep(10)
        return {"reads": reads}

    job_id = jobs.start_job("synthetic-90s", body)

    async def poll():
        answered, running_seen = [], 0
        async with Client(mcp) as client:
            while True:
                st = json.loads(
                    (await client.call_tool("cutmaster_job_status", {"job_id": job_id}))
                    .content[0]
                    .text
                )
                running_seen += st["state"] == "running"
                t0 = time.monotonic()
                res = await client.call_tool(
                    "cutmaster_get_current_project", {}, raise_on_error=False
                )
                answered.append((round(time.monotonic() - t0, 2), res.is_error))
                if st["state"] != "running":
                    return st, answered, running_seen
                await asyncio.sleep(12)

    st, answered, running_seen = asyncio.run(poll())
    assert st["state"] == "done" and st["result"]["reads"] >= 8 and st["elapsed"] >= 90
    assert running_seen >= 6
    assert all(not err for _, err in answered), answered
    assert max(t for t, _ in answered) < 30
    evidence(
        "L0-F-043",
        job_elapsed_s=st["elapsed"],
        status_polls_while_running=running_seen,
        tool_calls_answered=len(answered),
        slowest_tool_call_s=max(t for t, _ in answered),
    )
