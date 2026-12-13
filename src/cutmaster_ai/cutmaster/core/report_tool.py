"""MCP wrapper for the plan report (L8-E-017): a thin adapter over ``core/report.py``."""

from __future__ import annotations

from ...config import mcp
from ...errors import AddressNotFound, InvalidAddress, safe_resolve_call
from .report import plan_report_for_run


@mcp.tool
@safe_resolve_call
def cutmaster_plan_report(run_id: str, format: str = "md") -> str:
    """Report what a CutMaster run changes, left alone, could not verify and needs a human for.

    Reads the run record only: no Resolve call. ``format`` is ``md`` (a Markdown page) or
    ``json`` (the sections: summary, what_changes, left_alone, not_verified, needs_human,
    abstentions, verified). Anything a stage could not check is listed under not_verified and
    never reported as clean; ``verified`` is false while any such item exists. The summary
    carries lift_count, estimated_seconds_removed, the five largest_lifts and
    source_unchanged. ``run_id`` is the 12-character id of a run.
    """
    try:
        return plan_report_for_run(run_id, format)
    except LookupError as exc:
        raise AddressNotFound(str(exc), unresolved=[run_id]) from exc
    except ValueError as exc:
        raise InvalidAddress(str(exc)) from exc
