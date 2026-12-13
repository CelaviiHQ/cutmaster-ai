"""Plain-dict constructors for the evidence the detectors emit (L8-E-006 shapes).

The typed ``CutRecord`` / ``Unverified`` classes live in ``core/cuts.py`` (the executor's
module). The detectors build plain JSON-ready dicts with exactly their field names so
this package does not import from ``core/`` and a record round-trips through
``state.save`` unchanged: ``CutRecord(**record)`` validates one.

    cut record   {"kind", "span": [start_s, end_s], "action", "confidence", "rationale",
                  "evidence": {...}}
    unverified   {"what", "why"}
    skipped      {"what", "why"}  (deliberately not acted on)

``kind``: filler / restart / false_start / pause / silence / take_choice / director.
``action``: remove (taken out of the cut), flag (reported, not acted on), snap (a boundary
moved inside its gap), mark (a marker suggestion). ``confidence``: high / medium / low.
Every ``evidence`` dict carries a ``reasons`` list of short strings a person can read.
"""

from __future__ import annotations

from typing import Any


def cut_record(
    kind: str,
    start_s: float,
    end_s: float,
    *,
    action: str,
    confidence: str | None,
    rationale: str,
    evidence: dict[str, Any] | None = None,
) -> dict:
    return {
        "kind": kind,
        "span": [round(float(start_s), 3), round(float(end_s), 3)],
        "action": action,
        "confidence": confidence,
        "rationale": rationale,
        "evidence": dict(evidence or {}),
    }


def unverified(what: str, why: str) -> dict:
    return {"what": what, "why": why}


def skipped(what: str, why: str) -> dict:
    return {"what": what, "why": why}
