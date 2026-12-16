"""GET /usage — what the model and speech-to-text calls cost (L9-E-010).

Reads the ``ai_usage`` table (migration 0002).  Read-only: no limit is enforced here (limits
are L7's decision), and ``cost_estimate`` is an estimate, ``null`` when a call was not priced.
"""

from __future__ import annotations

import asyncio
import re
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query

from ....migrations.usage import read_usage, read_usage_by_run
from ._models import RunId

router = APIRouter()

_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")


@router.get("/usage")
async def usage(
    day: Annotated[str | None, Query(description="YYYY-MM-DD, local time; default today")] = None,
    run_id: Annotated[RunId | None, Query(description="restrict to one run")] = None,
) -> dict:
    """Sums by agent and by model for ``day`` and/or ``run_id`` (default: today), plus today.

    ``{day, run_id, today: {calls, input_tokens, output_tokens, frames, cost_estimate, day},
    total, by_agent: [...], by_model: [...]}``.  Zeros when nothing has been recorded yet.
    """
    if day is not None and not _DAY.fullmatch(day):
        raise HTTPException(status_code=422, detail="day must be YYYY-MM-DD")
    return await asyncio.to_thread(read_usage, day=day, run_id=run_id)


@router.get("/usage/runs")
async def usage_by_run() -> dict:
    """``{runs: {run_id: {calls, input_tokens, output_tokens, frames, cost_estimate}}}``.

    One call for the run drawer's per-run line, instead of one request per row.
    """
    return {"runs": await asyncio.to_thread(read_usage_by_run)}
