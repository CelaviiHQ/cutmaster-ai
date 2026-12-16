"""The cut report (L8-E-036, in the shape of L8-E-017): what changes, what was left alone, what was not verified, what needs a human.

Pure.  Built from the validated plan and the digest, and from the execution summary once the
timeline exists.  ``core/report.py::render_plan_report`` (executor agent, L8-E-017) is the
panel's version of the same four sections; this one is built from the chat plan so it works
before anything is built, and keeps the E-017 section names and summary keys so the two can be
joined (seam, see the L8-E-033 report).
"""

from __future__ import annotations

from typing import Any

from .digest import confidence_at_least  # noqa: F401  (re-export for callers)
from .schema import ABSTENTIONS, REPORT_SCHEMA_ID, SOURCE_NOTE

MAX_TEXT = 200


def _clip(text: str, cap: int = MAX_TEXT) -> str:
    return text if len(text) <= cap else text[: cap - 1].rstrip() + "…"


def _union(ranges: list[tuple[float, float]], tol: float) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for a, b in sorted(ranges):
        if out and a <= out[-1][1] + tol:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def lifts(plan: dict, digest: dict, words: list[dict]) -> list[dict]:
    """The stretches of the source the plan takes out between kept pieces, in source order.

    Time before the first kept piece and after the last is the head and tail trim, reported
    separately in ``summary``.  Each lift is classified by the candidates it covers: a lift
    that is mostly one candidate kind is that kind, anything else is an ``editorial`` choice.
    """
    frame = 1.0 / float(digest["timeline"]["fps"] or 24.0)
    kept = _union([(s["start_s"], s["end_s"]) for s in plan["segments"]], frame)
    out: list[dict] = []
    for (_, a_end), (b_start, _) in zip(kept, kept[1:], strict=False):
        secs = b_start - a_end
        if secs < frame * 0.5:
            continue
        cover: dict[str, float] = {}
        best: dict[str, dict] = {}
        for c in digest["candidates"]:
            lo, hi = max(a_end, c["span"][0]), min(b_start, c["span"][1])
            if hi > lo:
                cover[c["kind"]] = cover.get(c["kind"], 0.0) + (hi - lo)
                if (
                    c["kind"] not in best
                    or c["span"][1] - c["span"][0]
                    > best[c["kind"]]["span"][1] - best[c["kind"]]["span"][0]
                ):
                    best[c["kind"]] = c
        kind = max(cover, key=cover.get) if cover else None
        if kind is None or cover[kind] < 0.5 * secs:
            kind = "editorial"
        removed_words = [
            w
            for w in words
            if a_end <= (float(w["start_time"]) + float(w["end_time"])) / 2 <= b_start
        ]
        if kind == "editorial":
            why = f"{len(removed_words)} words left out by the editor"
            conf = None
        else:
            why = best[kind]["rationale"]
            conf = best[kind]["confidence"]
        out.append(
            {
                "start_s": round(a_end, 2),
                "end_s": round(b_start, 2),
                "seconds": round(secs, 2),
                "kind": kind,
                "confidence": conf,
                "why": why,
                "text": _clip(" ".join(str(w["word"]) for w in removed_words)),
            }
        )
    return out


def _left_alone(plan: dict, digest: dict) -> list[dict]:
    """High and medium candidates inside kept time that the plan did not take out."""
    out = []
    for c in digest["candidates"]:
        if c["confidence"] == "low":
            continue
        mid = (c["span"][0] + c["span"][1]) / 2
        for s in plan["segments"]:
            if s["start_s"] <= mid <= s["end_s"]:
                out.append(
                    {
                        "id": c["id"],
                        "kind": c["kind"],
                        "start_s": round(c["span"][0], 2),
                        "seconds": round(c["span"][1] - c["span"][0], 2),
                        "confidence": c["confidence"],
                        "why": c["rationale"],
                    }
                )
                break
    return out


def build_cut_report(
    result: dict,
    digest: dict,
    words: list[dict],
    execution: dict | None = None,
    source_unchanged: bool | None = None,
) -> dict:
    """The report for a validated plan (``result`` is :func:`plan.validate_plan`'s return)."""
    plan = result["plan"]
    if plan is None or not plan["segments"]:
        return {
            "schema": REPORT_SCHEMA_ID,
            "plan_id": result.get("plan_id"),
            "summary": {
                "lift_count": 0,
                "estimated_seconds_removed": 0.0,
                "largest_lifts": [],
                "source_unchanged": source_unchanged,
                "note": SOURCE_NOTE,
            },
            "sections": {
                "what_changes": [],
                "kept": [],
                "left_alone": [],
                "not_verified": result.get("unverified", []),
                "needs_a_human": [],
            },
            "issues": result["issues"],
            "execution": execution,
            "abstentions": list(ABSTENTIONS),
        }
    lf = lifts(plan, digest, words)
    kept_s = plan["totals"]["kept_s"]
    source_s = float(digest["duration_s"])
    first = min(s["start_s"] for s in plan["segments"])
    last = max(s["end_s"] for s in plan["segments"])
    left = _left_alone(plan, digest)

    needs: list[dict] = []
    for i in result["issues"]:
        if i["level"] == "warning":
            needs.append({"what": i["code"], "segment": i.get("segment"), "why": i["message"]})
    for item in lf:
        if item["kind"] != "editorial" and item["confidence"] == "low":
            needs.append(
                {
                    "what": "low-confidence removal",
                    "segment": None,
                    "why": f"{item['start_s']}-{item['end_s']}s: {item['why']}",
                }
            )
    if execution:
        for m in execution.get("markers_skipped") or []:
            needs.append(
                {
                    "what": "marker skipped",
                    "segment": None,
                    "why": f"{m.get('name')!r}: {m.get('reason')}",
                }
            )
        for err in execution.get("append_errors") or []:
            needs.append({"what": "append error", "segment": None, "why": str(err)})
        fmt = execution.get("format") or {}
        if fmt.get("resolution_warning"):
            needs.append({"what": "resolution", "segment": None, "why": fmt["resolution_warning"]})
        cap = execution.get("captions") or {}
        track = cap.get("subtitle_track") or {}
        if cap.get("enabled") and track.get("gated"):
            needs.append(
                {
                    "what": "captions",
                    "segment": None,
                    "why": f"the SRT is at {cap.get('path')}; the subtitle track was not filled on this Resolve build",
                }
            )

    not_verified = list(result.get("unverified") or [])
    return {
        "schema": REPORT_SCHEMA_ID,
        "plan_id": plan.get("plan_id"),
        "summary": {
            "segments": plan["totals"]["segments"],
            "kept_s": kept_s,
            "source_s": source_s,
            "lift_count": len(lf),
            "estimated_seconds_removed": round(sum(x["seconds"] for x in lf), 2),
            "head_trim_s": round(first, 2),
            "tail_trim_s": round(max(0.0, source_s - last), 2),
            "largest_lifts": sorted(lf, key=lambda x: -x["seconds"])[:5],
            "source_unchanged": source_unchanged,
            "note": SOURCE_NOTE,
        },
        "sections": {
            "what_changes": lf,
            "kept": [
                {
                    "id": s["id"],
                    "start_s": s["start_s"],
                    "end_s": s["end_s"],
                    "seconds": s["duration_s"],
                    "speaker": s["speaker"],
                    "reason": s["reason"],
                    "role": s["role"],
                    "text": s["text"],
                }
                for s in plan["segments"]
            ],
            "left_alone": left,
            "not_verified": not_verified,
            "needs_a_human": needs,
        },
        "issues": result["issues"],
        "execution": execution,
        "abstentions": list(ABSTENTIONS),
    }


def compact_report(report: dict, max_rows: int = 25) -> dict:
    """A bounded copy for a tool reply: the largest lifts and the flags, with counts of what was cut off."""
    out: dict[str, Any] = {k: report[k] for k in ("schema", "plan_id", "summary", "abstentions")}
    sec = report["sections"]
    out["sections"] = {}
    for name, rows in sec.items():
        if name == "what_changes":
            rows = [
                {**r, "text": _clip(r["text"], 80)}
                for r in sorted(rows, key=lambda x: -x["seconds"])
            ]
        elif name == "kept":
            rows = [
                {k: v for k, v in r.items() if k != "text"} for r in rows
            ]  # the review page has the words
        out["sections"][name] = rows[:max_rows]
        if len(rows) > max_rows:
            out["sections"][name + "_omitted"] = len(rows) - max_rows
    out["issues"] = report["issues"]
    out["execution"] = report.get("execution")
    return out
