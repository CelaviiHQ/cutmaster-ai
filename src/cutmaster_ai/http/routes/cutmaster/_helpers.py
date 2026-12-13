"""Shared helpers across cutmaster route modules."""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

from fastapi import HTTPException

from ....cutmaster.core import state

log = logging.getLogger("cutmaster-ai.http.cutmaster")


def _require_scrubbed(run_id: str) -> tuple[dict, list[dict]]:
    """Load a run and return ``(state_dict, scrubbed_words)`` or HTTP 400."""
    run = state.load(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"run {run_id} not found")
    scrubbed = run.get("scrubbed") or []
    if not scrubbed:
        raise HTTPException(
            status_code=400,
            detail=f"run {run_id} has no scrubbed transcript — analyze first",
        )
    return run, scrubbed


def _dump_director_prompt(
    run_id: str,
    prompt_text: str,
    *,
    suffix: str | None = None,
    pass_index: int | None = None,
) -> str:
    """Write the Director prompt to disk + log the path for debugging.

    Filename layout — three forms, all serve the same content:

    - ``<run_id>.director_prompt.txt`` — first pass, no kwargs.
    - ``<run_id>.director_prompt.<N>.txt`` — pass N (0 = first, 1+ rework)
      when ``pass_index`` is set. The numbered form is what the panel's
      stepped lift-ladder reads via ``GET /debug/prompt/<id>?pass=N``.
    - ``<run_id>.director_prompt.<suffix>.txt`` — legacy named form
      (``suffix="rework"`` is the only one in use today). Kept for
      back-compat with already-persisted runs the panel may still link to.

    The numbered form is also written to the legacy ``.rework.txt``
    sidecar when ``pass_index == 1`` so previously-persisted runs keep
    resolving without a panel update. Overwritten on each call.
    """
    base = f"{run_id}.director_prompt"
    suffix_token: str | None
    if pass_index is not None:
        suffix_token = str(pass_index)
    elif suffix:
        suffix_token = suffix
    else:
        suffix_token = None

    name = base + (f".{suffix_token}.txt" if suffix_token else ".txt")
    path = state.RUN_ROOT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(prompt_text, encoding="utf-8")
    log.info(
        "Director prompt%s (%d chars) written to %s",
        f" [{suffix_token}]" if suffix_token else "",
        len(prompt_text),
        path,
    )

    # Numbered form aliases the legacy ``.rework.txt`` for pass 1 so the
    # panel's earlier convention keeps working without a redeploy.
    if pass_index == 1:
        legacy = state.RUN_ROOT / f"{base}.rework.txt"
        legacy.write_text(prompt_text, encoding="utf-8")

    return str(path)


# Keys L8 puts on the run record (cut records, the unverified and skipped lists, per-take
# fluency evidence); /build-plan copies them onto the plan so the Review screen reads one
# document (L9-E-005, L9-E-006).
PLAN_EVIDENCE_KEYS = ("cut_records", "unverified", "skipped", "take_evidence")


def plan_fingerprint(plan: dict[str, Any]) -> str:
    """First 16 hex of the sha256 of the plan's canonical JSON (L9-E-003).

    Key order does not matter; ``plan_fingerprint`` itself is left out so the value can live on
    the plan.  ``user_settings`` is part of the plan, so a settings change changes the hash.
    """
    body = {k: v for k, v in plan.items() if k != "plan_fingerprint"}
    canon = json.dumps(body, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]


def attach_review_data(run_id: str, run: dict | None, plan: dict[str, Any]) -> None:
    """Copy L8's evidence lists and the source-timeline check onto ``plan``, then fingerprint it.

    ``run`` is the route's in-memory record; the stored record is read too, because L8's
    stages write to it directly.  Absent keys stay absent, so old runs render as before.
    """
    stored = state.load(run_id) or {}
    for key in PLAN_EVIDENCE_KEYS:
        for src in (run or {}, stored):
            value = src.get(key)
            if value:
                plan[key] = value
                break
    check = (run or {}).get("_source_check")
    if check:
        if check.get("unchanged") is not None:
            plan["source_unchanged"] = bool(check["unchanged"])
        if check.get("warning"):
            plan["source_warning"] = check["warning"]
    plan["plan_fingerprint"] = plan_fingerprint(plan)


def store_stage_evidence(
    run: dict,
    stage: str,
    cut_records: list[dict],
    unverified: list[dict],
    skipped: list[dict],
) -> None:
    """Put one stage's evidence on the run (in memory; ``/build-plan`` copies it to the plan).

    ``cut_records`` replace what an earlier pass of the same ``stage`` wrote (each is tagged
    ``evidence["stage"]``); ``unverified`` and ``skipped`` are added once per identical
    ``what``/``why``.  Same rules as ``core.cuts``, on the plain dicts the detectors return.
    """
    kept = [
        r for r in run.get("cut_records") or [] if (r.get("evidence") or {}).get("stage") != stage
    ]
    run["cut_records"] = kept + [
        {**r, "evidence": {**(r.get("evidence") or {}), "stage": stage}} for r in cut_records
    ]
    for key, items in (("unverified", unverified), ("skipped", skipped)):
        have = run.setdefault(key, [])
        seen = {(r.get("what"), r.get("why")) for r in have}
        for item in items:
            if (item.get("what"), item.get("why")) not in seen:
                have.append(item)
                seen.add((item.get("what"), item.get("why")))
