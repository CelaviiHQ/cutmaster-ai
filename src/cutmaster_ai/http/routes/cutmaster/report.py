"""GET /plan-report/{run_id} — the readable plan and execution report (L9-E-004).

A thin adapter over ``cutmaster.core.report.render_plan_report(run)`` (L8-E-017), a pure
function the MCP wrapper ``cutmaster_plan_report`` calls too.  The report names what changes,
what was deliberately left alone, what could not be verified (never as "clean") and what needs
a human; this route renders nothing itself.
"""

from __future__ import annotations

import asyncio
import importlib
import logging
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import PlainTextResponse

from ....cutmaster.core import state
from ._models import RunId

log = logging.getLogger("cutmaster-ai.http.cutmaster")

router = APIRouter()


@router.get("/plan-report/{run_id}")
async def plan_report(
    run_id: RunId,
    fmt: Annotated[Literal["md", "json"], Query(alias="format")] = "md",
):
    """The plan report for a run: Markdown (``format=md``, the default) or JSON.

    JSON is ``{run_id, markdown, sections}``: ``sections`` is the structured form
    (what changes, left alone, not verified, needs a human, plus the summary block).
    404 when the run is unknown, 501 ``REPORT_UNAVAILABLE`` when this build has no report
    module.
    """
    run = state.load(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"run {run_id} not found")
    try:
        render = importlib.import_module("cutmaster_ai.cutmaster.core.report").render_plan_report
    except (ImportError, AttributeError) as exc:
        raise HTTPException(
            status_code=501,
            detail={"code": "REPORT_UNAVAILABLE", "message": "no plan report in this build"},
        ) from exc
    try:
        result = await asyncio.to_thread(render, run)
    except Exception as exc:
        log.exception("plan report failed for run %s", run_id)
        raise HTTPException(status_code=500, detail=f"report failed: {exc}") from exc

    if isinstance(result, str):
        result = {"markdown": result, "sections": {}}
    markdown = str(result.get("markdown") or "")
    if fmt == "md":
        return PlainTextResponse(markdown, media_type="text/markdown; charset=utf-8")
    return {"run_id": run_id, "markdown": markdown, "sections": result.get("sections") or {}}
