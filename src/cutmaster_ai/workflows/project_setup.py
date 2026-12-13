"""Project pre-flight (L1-W-010): read-only lint of the open project.

One tool, ``cutmaster_project_lint``: graded findings, most severe first, from reads only.
It calls other tools' functions (offline media: ``cutmaster_verify_timeline_media``; Magic Masks:
``cutmaster_find_magic_masks`` through ``delivery._scan_magic_masks``); it does not re-implement them.
"""

from __future__ import annotations

import json
import os
from typing import Any

from .. import addressing, compat
from ..config import mcp
from ..errors import ProjectNotOpen, ResolveError, api_has, safe_resolve_call
from ..resolve import _boilerplate
from ..tools import render as _render
from . import delivery as _delivery

_ORDER = {"error": 0, "warning": 1, "info": 2}


def _plain(tool):
    return getattr(tool, "__wrapped__", None) or tool


def _timeline_item_count(tl) -> int:
    total = 0
    for kind in ("video", "audio", "subtitle"):
        for track in range(1, int(tl.GetTrackCount(kind) or 0) + 1):
            total += len(tl.GetItemListInTrack(kind, track) or [])
    return total


def lint_project(project, *, timeline: str = "", allow_node_scan: bool = False) -> list[dict]:
    """Findings ``{rule, severity, message, detail?}`` for the open project, unsorted."""
    findings: list[dict] = []

    def add(rule: str, severity: str, message: str, **detail: Any) -> None:
        row: dict[str, Any] = {"rule": rule, "severity": severity, "message": message}
        if detail:
            row["detail"] = detail
        findings.append(row)

    timelines = addressing.list_timelines(project)
    current = project.GetCurrentTimeline()
    target = addressing.resolve_timeline(project, timeline) if timeline else current
    if target is None:
        add(
            "no_current_timeline",
            "error",
            "No timeline is current, so there is nothing to render.",
        )

    # --- frame rates --------------------------------------------------------
    project_rate = compat.get_setting(project, "timelineFrameRate")
    try:
        project_fps = float(project_rate)
    except (TypeError, ValueError):
        project_fps = None
    rates = {tl.GetName(): addressing.timeline_frame_rate(tl) for tl in timelines}
    known = {n: r for n, r in rates.items() if r is not None}
    if len({round(r, 3) for r in known.values()}) > 1:
        add(
            "mixed_frame_rates",
            "warning",
            "Timelines run at different frame rates: "
            + ", ".join(f"{n} {r:g}" for n, r in known.items()),
            rates=known,
        )
    elif project_fps is not None and known:
        off = {n: r for n, r in known.items() if abs(r - project_fps) > 0.001}
        if off:
            add(
                "mixed_frame_rates",
                "warning",
                f"Project frame rate is {project_fps:g}; timelines at another rate: "
                + ", ".join(f"{n} {r:g}" for n, r in off.items()),
                project_rate=project_fps,
                rates=off,
            )

    # --- empty timelines ----------------------------------------------------
    for tl in timelines:
        if _timeline_item_count(tl) == 0:
            is_target = target is not None and tl.GetUniqueId() == target.GetUniqueId()
            add(
                "empty_timeline",
                "error" if is_target else "info",
                f"Timeline {tl.GetName()!r} has no items"
                + (" and is the one to render." if is_target else "."),
                timeline=tl.GetName(),
            )

    # --- render format ------------------------------------------------------
    pair = project.GetCurrentRenderFormatAndCodec() or {}
    if not pair.get("format") or not pair.get("codec"):
        add(
            "no_render_format",
            "warning",
            "No render format and codec is set; pin one with cutmaster_prepare_render_job.",
        )

    # --- colour science -----------------------------------------------------
    mode = compat.get_setting(project, "colorScienceMode")
    if mode == "davinciYRGB":
        add(
            "unmanaged_color",
            "info",
            "Colour science is DaVinci YRGB (not colour managed); fine if intended.",
            colorScienceMode=mode,
        )

    # --- media ---------------------------------------------------------------
    if target is not None:
        from ..workflows import conform

        try:
            media = json.loads(
                _plain(conform.cutmaster_verify_timeline_media)(timeline=target.GetUniqueId())
            )
        except ResolveError as exc:
            add("offline_media", "warning", f"Media could not be checked: {exc}")
        else:
            if media.get("issues"):
                details = media.get("details") if isinstance(media.get("details"), list) else []
                add(
                    "offline_media",
                    "error",
                    f"{media['issues']} of {media['total_clips']} clip(s) on "
                    f"{media['timeline']!r} are not online.",
                    counts=media.get("counts"),
                    first=details[:5],
                )

    # --- delivery readiness ---------------------------------------------------
    if project.IsRenderingInProgress():
        add(
            "render_in_progress",
            "warning",
            "A render is running; delivery tools refuse to queue until it finishes "
            "(cutmaster_wait_for_render).",
        )
    for job in _render._job_list(project):
        target_dir = job.get("TargetDir")
        if target_dir and not os.path.isdir(str(target_dir)):
            add(
                "job_target_missing",
                "error",
                f"Queued job {job.get('JobId')} writes to {target_dir!r}, which does not exist; "
                "starting it can open a blocking dialog in Resolve.",
                job_id=job.get("JobId"),
            )
    if _render._known_target_dir(project) is None:
        add(
            "no_target_dir",
            "info",
            "No output folder is known for this project (no queued job, none set by this server); "
            "raw AddRenderJob would open a blocking 'Render Path Inaccessible' dialog. The delivery "
            "tools take an output folder and are unaffected.",
        )

    # --- Magic Mask -----------------------------------------------------------
    if target is not None and api_has(target, "GetTrackCount"):
        masks = _delivery._scan_magic_masks(project, target, allow_node_scan)
        note = _delivery._mask_warning(masks)
        if note:
            add("magic_mask", "warning", note, masks=masks["masks"])
        elif not masks.get("checked"):
            add("magic_mask", "info", masks["skipped"])
    return findings


@mcp.tool
@safe_resolve_call
def cutmaster_project_lint(timeline: str = "", allow_node_scan: bool = False) -> str:
    """Pre-flight the open project before delivery: graded findings, most severe first (reads only).

    Checks: no project or current timeline, mixed frame rates, empty timelines, no render format,
    unmanaged colour science, offline media (cutmaster_verify_timeline_media), and delivery
    readiness (a queued job's folder missing, a render already running, no known output folder,
    Magic Mask nodes). Returns ``{ok, counts, findings: [{rule, severity, message}]}``; ``ok`` is
    true when nothing is an error.

    Args:
        timeline: Timeline name or unique id to judge for delivery (default the current one).
        allow_node_scan: Run the Magic Mask scan below Resolve 21 as well.
    """
    try:
        _, project, _ = _boilerplate()
    except ProjectNotOpen as exc:
        findings = [{"rule": "no_project", "severity": "error", "message": str(exc)}]
    else:
        findings = lint_project(project, timeline=timeline, allow_node_scan=allow_node_scan)
    findings.sort(key=lambda f: _ORDER[f["severity"]])
    counts = {s: sum(1 for f in findings if f["severity"] == s) for s in _ORDER}
    return json.dumps(
        {"ok": counts["error"] == 0, "counts": counts, "findings": findings}, indent=2, default=str
    )
