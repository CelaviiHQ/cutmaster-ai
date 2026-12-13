"""Delivery workflow — configure render, queue, start, and monitor.

Compound tools for common render/export scenarios.  Every job is built by
``_prepare_job`` (queue only), which pins the render mode, format, codec and
settings, reads the queued job entry back and puts the user's page, current
timeline and render mode back.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

from ..config import mcp
from ..constants import RENDER_PRESETS
from ..context import restoring_page, restoring_timeline
from ..errors import (
    AddressNotFound,
    ResolveBusy,
    ResolveError,
    TimelineNotFound,
    WriteNotApplied,
    api_has,
    safe_resolve_call,
)
from ..resolve import _boilerplate
from ..tools.render import (
    _apply_format_codec,
    _apply_render_settings,
    _check_target_dir,
    _job_entry,
    _job_state,
    _same_dir,
    _unrenderable_reason,
)

_DEFAULT_EXPORT_DIR = os.path.join(os.path.expanduser("~"), "Documents", "resolve-exports")
_SINGLE_CLIP = 1  # SetCurrentRenderMode: 0 Individual clips, 1 Single clip


def _parse_resolution(resolution: str) -> tuple[int, int] | None:
    if not resolution:
        return None
    match = re.fullmatch(r"\s*(\d+)\s*[xX×]\s*(\d+)\s*", resolution)
    if not match:
        raise ValueError(f"resolution must look like '1920x1080', got {resolution!r}.")
    return int(match.group(1)), int(match.group(2))


def _prepare_job(
    resolve,
    project,
    *,
    preset: str,
    output_dir: str = "",
    filename: str = "",
    resolution: str = "",
    timeline: str | None = None,
    from_preset: str = "",
) -> dict:
    """Queue one render job (not started) and read it back.

    Resolves ``timeline`` (name or unique id; default the current one), pins render
    mode 1 (Single clip), the format and codec (built-in shorthand) or a named
    Resolve preset, and the output settings; queues the job and checks the queued
    entry's ``RenderMode``, ``FormatWidth``/``FormatHeight`` and ``TargetDir``.  The
    user's page, current timeline and render mode are restored.  Raises before
    anything is queued when a step is refused, and deletes the job when its entry
    disagrees.  Returns ``{job_id, entry, output_dir, expected_file, timeline, warnings}``.
    """
    size = _parse_resolution(resolution)
    warnings: list[str] = []
    info = RENDER_PRESETS.get(preset.lower())
    with restoring_timeline(project, timeline) as tl, restoring_page(resolve):
        if not tl:
            raise TimelineNotFound("No current timeline to render.")
        name = filename or tl.GetName()
        target, note = _check_target_dir(output_dir or _DEFAULT_EXPORT_DIR, create_dir=True)
        if note:
            warnings.append(note)

        presets = [str(p) for p in (project.GetRenderPresetList() or [])]
        if from_preset:
            if from_preset not in presets:
                raise AddressNotFound(
                    f"render preset {from_preset!r} not found. Available: "
                    f"{', '.join(presets) or 'none'}.",
                    unresolved=[from_preset],
                )
            if not project.LoadRenderPreset(from_preset):
                raise WriteNotApplied(f"LoadRenderPreset({from_preset!r}) returned False.")
        if info:
            _apply_format_codec(project, info["format"], info["codec"])
        else:
            if preset not in presets:
                raise AddressNotFound(
                    f"Unknown preset '{preset}'. Built-in: {', '.join(sorted(RENDER_PRESETS))}. "
                    f"Resolve presets: {', '.join(presets) or 'none'}.",
                    unresolved=[preset],
                )
            if not project.LoadRenderPreset(preset):
                raise WriteNotApplied(f"LoadRenderPreset({preset!r}) returned False.")

        previous_mode = None
        mode_known = api_has(project, "GetCurrentRenderMode") and api_has(
            project, "SetCurrentRenderMode"
        )
        if mode_known:
            previous_mode = project.GetCurrentRenderMode()
        else:
            warnings.append("This build has no render-mode calls; the render mode was not pinned.")
        job_id = None
        try:
            if mode_known:
                project.SetCurrentRenderMode(_SINGLE_CLIP)
                if project.GetCurrentRenderMode() != _SINGLE_CLIP:
                    raise WriteNotApplied("Resolve did not switch to Single clip render mode.")
            settings: dict[str, Any] = {
                "TargetDir": target,
                "CustomName": name,
                "SelectAllFrames": True,
            }
            if info:  # a named preset decides whether it exports video, audio or both
                settings["ExportVideo"] = True
                settings["ExportAudio"] = True
            if size:
                settings["FormatWidth"], settings["FormatHeight"] = size
            applied = _apply_render_settings(
                resolve, project, settings, pinned=True, same_page_session=True
            )
            warnings.extend(applied["warnings"])
            if not applied["ok"]:
                raise WriteNotApplied(
                    "Resolve refused render setting(s): " + ", ".join(applied["refused"]) + "."
                )

            job_id = project.AddRenderJob()
            if not job_id:
                raise ResolveError(
                    "AddRenderJob returned '' - the project has no output folder or the settings "
                    "were rejected.",
                    code="RENDER_JOB_NOT_QUEUED",
                    category="not_applied",
                )
            entry = _job_entry(project, job_id)
            problems = []
            if entry is None:
                problems.append("the queued job is not in GetRenderJobList()")
            else:
                if entry.get("RenderMode") not in (None, "Single clip"):
                    problems.append(f"RenderMode is {entry.get('RenderMode')!r}")
                if size and (entry.get("FormatWidth"), entry.get("FormatHeight")) not in (
                    size,
                    (None, None),
                ):
                    problems.append(
                        f"size is {entry.get('FormatWidth')}x{entry.get('FormatHeight')}, "
                        f"not {size[0]}x{size[1]}"
                    )
                if entry.get("TargetDir") and not _same_dir(entry["TargetDir"], target):
                    problems.append(f"TargetDir is {entry['TargetDir']!r}, not {target!r}")
            reason = _unrenderable_reason(entry)
            if reason:
                problems.append(reason)
            if problems:
                project.DeleteRenderJob(job_id)
                job_id = None
                raise WriteNotApplied(
                    "queued job does not match the request: " + "; ".join(problems)
                )
        finally:
            if mode_known and previous_mode is not None and previous_mode != _SINGLE_CLIP:
                project.SetCurrentRenderMode(previous_mode)
        out_name = (entry or {}).get("OutputFilename") or (
            f"{name}.{info['format']}" if info else name
        )
        return {
            "job_id": job_id,
            "entry": entry,
            "output_dir": target,
            "expected_file": os.path.join(target, out_name),
            "timeline": tl.GetName(),
            "preset": preset,
            "warnings": warnings,
        }


def _start_and_report(resolve, project, job_ids: list[str]) -> tuple[Any, list[dict]]:
    """``StartRendering(ids)`` then each job's normalised state; nothing is retried."""
    with restoring_page(resolve):
        returned = project.StartRendering(job_ids)
    report = []
    for job_id in job_ids:
        status = project.GetRenderJobStatus(job_id) or {}
        report.append(
            {
                "job_id": job_id,
                "state": _job_state(status),
                "completion": status.get("CompletionPercentage", 0),
            }
        )
    return returned, report


def _refuse_if_rendering(project) -> None:
    if project.IsRenderingInProgress():
        raise ResolveBusy(
            "A render is already in progress.",
            remediation="Wait for it, or stop it with cutmaster_stop_render.",
        )


@mcp.tool
@safe_resolve_call
def cutmaster_quick_deliver(
    preset: str = "h264",
    output_path: str = "",
    filename: str = "",
    resolution: str = "",
    timeline: str = "",
    from_preset: str = "",
) -> str:
    """One-command render: pin format and settings, queue, start, report the job state.

    This workflow:
    1. Resolves the timeline (name or unique id; default the current one)
    2. Sets render mode Single clip and the format/codec from a preset shorthand
       (or loads a named Resolve preset)
    3. Configures the output path and filename, and checks the queued job
    4. Starts rendering that job and reports its ``state``

    The user's page, current timeline and render mode are put back afterwards.

    Args:
        preset: Render shorthand — h264, h265, prores422, prores422hq,
                prores4444, proxylt, dnxhd, dnxhr, tiff, dpx, exr.
                Or a custom Resolve render preset name.
        output_path: Output directory. Defaults to ~/Documents/resolve-exports.
        filename: Output filename (without extension). Defaults to timeline name.
        resolution: Optional resolution override (e.g. '1920x1080', '3840x2160').
        timeline: Timeline name or unique id to render (default: the current one).
        from_preset: Optional Resolve render preset to load first, then pin on top of.

    Returns ``{state, job_id, preset, output_dir, expected_file, timeline, ...}``;
    follow the job with cutmaster_render_status.
    """
    resolve, project, _ = _boilerplate()
    _refuse_if_rendering(project)
    job = _prepare_job(
        resolve,
        project,
        preset=preset,
        output_dir=output_path,
        filename=filename,
        resolution=resolution,
        timeline=timeline or None,
        from_preset=from_preset,
    )
    returned, report = _start_and_report(resolve, project, [job["job_id"]])
    return json.dumps(
        {
            "state": report[0]["state"],
            "completion": report[0]["completion"],
            "job_id": job["job_id"],
            "preset": preset,
            "output_dir": job["output_dir"],
            "expected_file": job["expected_file"],
            "timeline": job["timeline"],
            "start_returned": returned,
            "warnings": job["warnings"],
            "next": "cutmaster_render_status",
        },
        indent=2,
    )


def _folder_name(preset: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", preset.strip().lower()).strip("._") or "preset"


@mcp.tool
@safe_resolve_call
def cutmaster_batch_deliver(
    presets: list[str],
    output_path: str = "",
    timeline: str = "",
    from_preset: str = "",
) -> str:
    """Queue multiple renders with different presets and start them all.

    Useful for delivering multiple formats at once (e.g. h264 for web,
    prores422hq for archive, proxylt for editing).  Each preset is queued as its
    own checked job in its own sub-folder; a preset that is refused is reported
    in ``errors`` and the rest go on.  This tool cannot apply per-clip
    overrides: use cutmaster_deliver_outputs for that.

    Args:
        presets: List of preset shorthands (e.g. ['h264', 'prores422hq']) or
            Resolve render preset names.
        output_path: Base output directory. Each preset gets a subfolder.
        timeline: Timeline name or unique id to render (default: the current one).
        from_preset: Optional Resolve render preset to load before each job.
    """
    resolve, project, _ = _boilerplate()
    _refuse_if_rendering(project)
    base_dir, note = _check_target_dir(output_path or _DEFAULT_EXPORT_DIR, create_dir=True)

    jobs: list[dict] = []
    errors: list[str] = []
    with restoring_timeline(project, timeline or None), restoring_page(resolve):
        for preset in presets:
            try:
                job = _prepare_job(
                    resolve,
                    project,
                    preset=preset,
                    output_dir=os.path.join(base_dir, _folder_name(preset)),
                    from_preset=from_preset,
                )
            except (ResolveError, ValueError) as exc:
                errors.append(f"{preset}: {exc}")
                continue
            jobs.append(job)
        report: list[dict] = []
        returned = None
        if jobs:
            returned, report = _start_and_report(resolve, project, [j["job_id"] for j in jobs])
    states = {r["job_id"]: r for r in report}
    result: dict[str, Any] = {
        "jobs_queued": len(jobs),
        "jobs": [
            {
                "preset": j["preset"],
                "job_id": j["job_id"],
                "state": states[j["job_id"]]["state"],
                "output_dir": j["output_dir"],
                "expected_file": j["expected_file"],
            }
            for j in jobs
        ],
        "start_returned": returned,
        "output_base": base_dir,
    }
    if note:
        result["redirect"] = note
    if errors:
        result["errors"] = errors
    return json.dumps(result, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_render_status() -> str:
    """Check the status of all render jobs in the queue.

    Per job: ``state`` (queued, rendering, completed, failed; from percentage and
    error, never from the localised status text), ``completion``, ``error``,
    ``time_remaining`` (ms), ``output_file`` and ``remote_workstation`` (``''``
    local, ``'*'`` any remote system, ``'?'`` unknown).  A job whose status
    could not be read is reported with ``status_error`` rather than skipped.
    """
    _, project, _ = _boilerplate()

    is_rendering = project.IsRenderingInProgress()
    jobs = project.GetRenderJobList() or []

    job_statuses = []
    for job in jobs:
        if not isinstance(job, dict):
            job_statuses.append({"status_error": f"unexpected job entry {job!r}"})
            continue
        job_id = job.get("JobId", "")
        entry: dict[str, Any] = {
            "job_id": job_id,
            "timeline": job.get("TimelineName", ""),
            "target_dir": job.get("TargetDir", ""),
            "remote_workstation": job.get("RemoteWorkstation", ""),
        }
        if job.get("TargetDir") and job.get("OutputFilename"):
            entry["output_file"] = os.path.join(job["TargetDir"], job["OutputFilename"])
        status = project.GetRenderJobStatus(job_id) if job_id else None
        if isinstance(status, dict) and status:
            entry["state"] = _job_state(status)
            entry["job_status"] = status.get("JobStatus", "")
            entry["completion"] = status.get("CompletionPercentage", 0)
            entry["error"] = status.get("Error", "")
            entry["time_remaining"] = status.get("EstimatedTimeRemainingInMs", 0)
        else:
            entry["status_error"] = f"GetRenderJobStatus returned {status!r}"
        job_statuses.append(entry)

    return json.dumps(
        {
            "is_rendering": is_rendering,
            "job_count": len(job_statuses),
            "jobs": job_statuses,
        },
        indent=2,
    )
