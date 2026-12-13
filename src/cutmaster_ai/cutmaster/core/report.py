"""Plan and execution report (L8-E-017).

The Review screen reads ``run["plan"]``; nothing rendered what changed, what was deliberately
left alone, what could not be checked and what needs a human. :func:`render_plan_report`
renders those four sections from the run record, with the rule that **not analysed is not
clean**: anything a stage could not check is listed under "Not verified", in the same words
every time, never folded into the lists of things that were fine.

Pure: no Resolve, no file access, no clock. Inputs read from the run (all optional, so an old
run renders)::

    run["cut_records"]   E-006 records (kind, span, action, confidence, rationale, evidence)
    run["unverified"]    [{what, why}]
    run["skipped"]       [{what, why}]
    run["execute"]       the execute result: ``accounting`` (E-002/E-004/E-005),
                         ``handles`` (E-016: {checked, findings, unverified})
    run["plan"]["handles"]   the same, when build-plan computed it

``execute_plan`` stores the result under ``run["execute"]["report"]``; the MCP wrapper
``cutmaster_plan_report`` is in ``core/report_tool.py``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from typing import Any

from . import state

NOT_MODIFIED = "the source timeline is not modified; the cut lands on a new timeline"

ABSTENTIONS = (
    "Fluency is not performance: take fluency measures how smoothly words come out, not "
    "how well they are delivered.",
    "Relevance was not re-scored: what the Director chose to keep is its editorial call; "
    "this report does not re-judge what belongs in the cut.",
    "Not analysed is not clean: every item under Not verified was not checked, and says why.",
)

_LIFTS = ("remove", "trim")
_CHANGES = (*_LIFTS, "snap")
_LARGEST = 5


def _fmt_time(seconds: float) -> str:
    minutes, rest = divmod(max(0.0, float(seconds)), 60.0)
    return f"{int(minutes):d}:{rest:04.1f}"


def _merge_seconds(spans: Iterable[tuple[float, float]]) -> float:
    """Total length of the union of spans (overlapping records are counted once)."""
    total, end = 0.0, None
    start = None
    for lo, hi in sorted(spans):
        if end is None or lo > end:
            if end is not None and start is not None:
                total += end - start
            start, end = lo, hi
        else:
            end = max(end, hi)
    if end is not None and start is not None:
        total += end - start
    return total


def _record_row(rec: Mapping[str, Any]) -> dict:
    lo, hi = rec["span"]
    return {
        "kind": rec.get("kind"),
        "action": rec.get("action"),
        "start_s": float(lo),
        "end_s": float(hi),
        "seconds": float(hi) - float(lo),
        "confidence": rec.get("confidence"),
        "rationale": rec.get("rationale") or "",
        "evidence": rec.get("evidence") or {},
    }


def _handles(run: Mapping[str, Any]) -> Mapping[str, Any] | None:
    execute = run.get("execute") or {}
    plan = run.get("plan") or {}
    found = execute.get("handles") or plan.get("handles")
    return found if isinstance(found, Mapping) else None


def build_sections(run: Mapping[str, Any]) -> dict:
    """The JSON form of the report: ``summary``, ``what_changes``, ``left_alone``,
    ``not_verified``, ``needs_human``, ``abstentions`` and ``verified``.

    ``verified`` is ``False`` when the execute accounting says so or anything is listed under
    ``not_verified``; ``True`` when an execution was accounted and agreed with the plan and
    nothing is unverified; ``None`` when there is no execution to account yet and nothing is
    unverified. A reader must show ``False`` at the top of the page, not in a folded section.
    """
    records = [_record_row(r) for r in (run.get("cut_records") or []) if r.get("span")]
    execute = run.get("execute") or {}
    accounting = execute.get("accounting") or None

    lifts = [r for r in records if r["action"] in _LIFTS]
    changes = [r for r in records if r["action"] in _CHANGES]
    marks = [r for r in records if r["action"] == "mark"]
    flagged = [r for r in records if r["action"] == "flag"]
    picks = [r for r in records if r["action"] == "keep"]

    not_verified: list[dict] = [
        {"what": u.get("what", ""), "why": u.get("why", "")} for u in run.get("unverified") or []
    ]
    left_alone: list[dict] = [
        {"what": s.get("what", ""), "why": s.get("why", "")} for s in run.get("skipped") or []
    ]
    left_alone += [
        {
            "what": f"{r['kind']} at {_fmt_time(r['start_s'])} ({r['seconds']:.2f}s)",
            "why": r["rationale"] or "flagged, not acted on",
        }
        for r in flagged
    ]

    if "cut_records" not in run:
        not_verified.append(
            {
                "what": "cut records",
                "why": "this run was analysed before typed cut records existed; "
                "nothing says what the deterministic stages removed",
            }
        )

    needs_human: list[dict] = []
    for r in records:
        if r["confidence"] == "low":
            needs_human.append(
                {
                    "what": f"low-confidence {r['kind']} at {_fmt_time(r['start_s'])} "
                    f"({r['seconds']:.2f}s, {r['action']})",
                    "why": r["rationale"] or "the stage rated this call low",
                }
            )
        if r["evidence"].get("marginal"):
            needs_human.append(
                {
                    "what": f"marginal gate for {r['kind']} at {_fmt_time(r['start_s'])}",
                    "why": str(
                        r["evidence"].get("marginal_reason")
                        or "the signal barely separated from the noise"
                    ),
                }
            )

    handles = _handles(run)
    if handles:
        for f in handles.get("findings") or []:
            needs_human.append(
                {
                    "what": f"handles of segment {f['index']} ({f['source_item_name']})",
                    "why": f"{f['head_frames']} frames of head, {f['tail_frames']} of tail; "
                    f"under the {f['floor']} floor ({f['side']})",
                }
            )
        for u in handles.get("unverified") or []:
            not_verified.append({"what": u["what"], "why": u["why"]})

    if accounting:
        if accounting.get("readback") is False:
            not_verified.append(
                {
                    "what": "placement on the new timeline",
                    "why": "; ".join(
                        accounting.get("notes") or ["the new timeline was not re-read"]
                    ),
                }
            )
        elif accounting.get("verified") is False:
            for note in accounting.get("notes") or ["placement does not match the plan"]:
                needs_human.append({"what": "execution accounting", "why": note})
        if accounting.get("durable") == "not_checked":
            not_verified.append(
                {
                    "what": "that the placements survive a save",
                    "why": accounting.get("durable_note")
                    or "the project was not saved and re-read",
                }
            )
        elif accounting.get("durable") is False:
            needs_human.append(
                {
                    "what": "placements after SaveProject",
                    "why": accounting.get("durable_note") or "item counts changed after save",
                }
            )
        for w in accounting.get("warnings") or []:
            needs_human.append({"what": "execution warning", "why": str(w)})

    merged_seconds = _merge_seconds((r["start_s"], r["end_s"]) for r in lifts)
    largest = sorted(lifts, key=lambda r: r["seconds"], reverse=True)[:_LARGEST]
    summary = {
        "lift_count": len(lifts),
        "estimated_seconds_removed": round(merged_seconds, 3),
        "largest_lifts": [
            {
                "start_s": r["start_s"],
                "end_s": r["end_s"],
                "seconds": round(r["seconds"], 3),
                "kind": r["kind"],
            }
            for r in largest
        ],
        "pick_count": len(picks),
        "source_unchanged": (accounting or {}).get("source_unchanged"),
        "note": NOT_MODIFIED,
    }

    if accounting and accounting.get("verified") is False:
        verified: bool | None = False
    elif not_verified:
        verified = False
    elif accounting and accounting.get("verified") is True:
        verified = True
    else:
        verified = None

    return {
        "summary": summary,
        "what_changes": changes,
        "picks": picks,
        "marks": marks,
        "left_alone": left_alone,
        "not_verified": not_verified,
        "needs_human": needs_human,
        "abstentions": list(ABSTENTIONS),
        "verified": verified,
    }


def _table_row(*cells: Any) -> str:
    return "| " + " | ".join(str(c).replace("|", "\\|").replace("\n", " ") for c in cells) + " |"


def _bullets(rows: list[dict], empty: str) -> list[str]:
    if not rows:
        return [empty]
    return [f"- **{r['what']}**: {r['why']}" for r in rows]


def render_plan_report(run: Mapping[str, Any]) -> dict:
    """``{markdown, sections}`` for a run record (pure; the name L9-E-004 calls).

    ``sections`` is :func:`build_sections`; ``markdown`` is its page form, head first:
    the not-verified banner when ``verified`` is false, then the summary block for the
    tighten skill (``lift_count``, ``estimated_seconds_removed``, the five ``largest_lifts``,
    ``source_unchanged`` and the line that the source timeline is not modified), then "What
    changes", "Deliberately left alone", "Not verified", "Needs a human" and what the report
    does not judge.
    """
    sec = build_sections(run)
    summ = sec["summary"]
    title = run.get("timeline_name") or "timeline"
    out: list[str] = [
        f"# Plan report: {title}" + (f" (run {run['run_id']})" if run.get("run_id") else ""),
        "",
    ]

    if sec["verified"] is False:
        out += [
            "> **NOT VERIFIED.** Some of this plan was not checked or does not match; see Not verified and Needs a human below.",
            "",
        ]
    out += [f"_{NOT_MODIFIED[0].upper() + NOT_MODIFIED[1:]}._", ""]
    unchanged = summ["source_unchanged"]
    out.append(
        f"- Lifts: **{summ['lift_count']}**, about **{summ['estimated_seconds_removed']:.1f} s** removed"
    )
    if summ["largest_lifts"]:
        out.append(
            "- Largest lifts: "
            + ", ".join(
                f"{_fmt_time(x['start_s'])} ({x['seconds']:.1f}s {x['kind']})"
                for x in summ["largest_lifts"]
            )
        )
    if summ["pick_count"]:
        out.append(f"- Director picks: {summ['pick_count']}")
    if sec["marks"]:
        out.append(f"- Marker suggestions: {len(sec['marks'])}")
    out.append(
        "- Source timeline unchanged by the build: "
        + ("yes" if unchanged is True else "NO" if unchanged is False else "not checked")
    )
    out.append("")

    out += ["## What changes", ""]
    if sec["what_changes"]:
        out += [
            _table_row("Time", "Length", "Kind", "Confidence", "Why"),
            _table_row("---", "---", "---", "---", "---"),
        ]
        for r in sorted(sec["what_changes"], key=lambda r: r["start_s"]):
            out.append(
                _table_row(
                    f"{_fmt_time(r['start_s'])} to {_fmt_time(r['end_s'])}",
                    f"{r['seconds']:.2f} s",
                    r["kind"],
                    r["confidence"] or "n/a",
                    r["rationale"],
                )
            )
    else:
        out.append("No cuts were recorded for this run.")
    out.append("")

    out += ["## Deliberately left alone", ""]
    out += _bullets(sec["left_alone"], "Nothing was deliberately skipped.")
    out += ["", "## Not verified", ""]
    out += _bullets(sec["not_verified"], "Every check this report knows about ran.")
    out += ["", "## Needs a human", ""]
    out += _bullets(sec["needs_human"], "Nothing was flagged for a human.")
    out += ["", "## What this report does not judge", ""]
    out += [f"- {line}" for line in sec["abstentions"]]
    return {"markdown": "\n".join(out).rstrip() + "\n", "sections": sec}


def plan_report_for_run(run_id: str, fmt: str = "md") -> str:
    """Load a run and render its report: Markdown for ``md``, the sections as JSON for ``json``.

    Raises ``ValueError`` when ``run_id`` is not 12 lowercase hex characters (R-019),
    ``LookupError`` when no such run exists and ``ValueError`` for an unknown format.
    """
    run_id = state._valid_run_id(run_id)
    if fmt not in ("md", "json"):
        raise ValueError(f"format must be 'md' or 'json', got {fmt!r}")
    run = state.load(run_id)
    if run is None:
        raise LookupError(f"run {run_id} not found")
    report = render_plan_report(run)
    return report["markdown"] if fmt == "md" else json.dumps(report["sections"], indent=2)
