"""Delivery workflow — configure render, queue, start, wait, verify and monitor.

Compound tools for common render/export scenarios.  Every job is built by
``_prepare_job`` (queue only), which pins the render mode, format, codec and
settings, reads the queued job entry back and puts the user's page, current
timeline and render mode back.  ``cutmaster_wait_for_render`` follows jobs by status
(never by file size alone) and ``cutmaster_deliver_outputs`` renders several outputs of
one timeline with a per-clip override saved before and restored after.
"""

from __future__ import annotations

import contextlib
import glob
import json
import os
import re
import time
from collections.abc import Callable
from typing import Any

from .. import addressing, compat, resolve_gate
from ..config import mcp
from ..constants import RENDER_PRESETS
from ..context import restoring_page, restoring_timeline
from ..errors import (
    AddressNotFound,
    InvalidAddress,
    ResolveBusy,
    ResolveError,
    ResolveVersionTooOld,
    TimelineNotFound,
    WriteNotApplied,
    api_has,
    safe_resolve_call,
)
from ..resolve import _boilerplate, build_at_least
from ..tools import render as _render
from ..tools.render import (
    _apply_format_codec,
    _apply_render_settings,
    _check_target_dir,
    _coerce_render_value,
    _job_entry,
    _job_state,
    _render_codec_id,
    _render_format_id,
    _same_dir,
    _unrenderable_reason,
    _validate_enums,
)
from ..utils import paths as _paths

_DEFAULT_EXPORT_DIR = os.path.join(os.path.expanduser("~"), "Documents", "resolve-exports")
_SINGLE_CLIP = 1  # SetCurrentRenderMode: 0 Individual clips, 1 Single clip

#: Clock and sleep the wait loops use (tests replace them with a fake clock).
_CLOCK: Callable[[], float] = time.monotonic
_SLEEP: Callable[[float], None] = time.sleep


def _parse_resolution(resolution: str) -> tuple[int, int] | None:
    if not resolution:
        return None
    match = re.fullmatch(r"\s*(\d+)\s*[xX×]\s*(\d+)\s*", resolution)
    if not match:
        raise ValueError(f"resolution must look like '1920x1080', got {resolution!r}.")
    return int(match.group(1)), int(match.group(2))


# ---------------------------------------------------------------------------
# Magic Mask pre-check (L1-W-011)
# ---------------------------------------------------------------------------

_MASK_WARNING = (
    "an untracked Magic Mask can make a render fail with 'Unable to load project'; track the "
    "listed masks on the Color page or switch those nodes off in a new grade version"
)


def _scan_magic_masks(project, tl, allow_node_scan: bool = False) -> dict:
    """``{checked, masks, skipped?}``: L2's ``cutmaster_find_magic_masks`` over ``tl``.

    Below Resolve 21 the node scan (``GetToolsInNode``) crashed 19.1.3, so it is skipped unless
    ``allow_node_scan``; a scan that cannot run never blocks the queue, it is reported.
    """
    if build_at_least("21.0") is False and not allow_node_scan:
        return {
            "checked": False,
            "masks": [],
            "skipped": "Magic Mask scan skipped below Resolve 21 (GetToolsInNode crashed 19.1.3); "
            "pass allow_node_scan=True to run it",
        }
    from ..tools import clip_ai

    scan = getattr(clip_ai.cutmaster_find_magic_masks, "__wrapped__", None) or (
        clip_ai.cutmaster_find_magic_masks
    )
    try:
        found = json.loads(scan(timeline=tl.GetUniqueId(), allow_node_scan=allow_node_scan))
    except (ResolveError, AttributeError, TypeError) as exc:
        return {"checked": False, "masks": [], "skipped": f"Magic Mask scan failed: {exc}"}
    return {
        "checked": True,
        "masks": found.get("masks", []),
        "unreadable": found.get("unreadable", 0),
    }


def _mask_warning(report: dict) -> str | None:
    masks = report.get("masks") or []
    if not masks:
        return None
    where = ", ".join(
        sorted(
            {f"{m.get('name')} (node {m.get('node_index')})" for m in masks if isinstance(m, dict)}
        )
    )
    return f"{len(masks)} Magic Mask node(s) found: {where}; {_MASK_WARNING}"


# ---------------------------------------------------------------------------
# One job: plan and queue
# ---------------------------------------------------------------------------

#: Keys ``_prepare_job`` sets itself; a caller's ``settings`` may not set them.
_OWNED_SETTINGS = ("SelectAllFrames",)


def _check_extra_settings(settings: Any) -> dict:
    """Caller settings as a dict, validated and coerced before anything is written."""
    if settings is None or settings == "":
        return {}
    if isinstance(settings, str):
        try:
            settings = json.loads(settings)
        except json.JSONDecodeError as exc:
            raise ValueError(f"settings is not valid JSON ({exc}).") from None
    if not isinstance(settings, dict):
        raise ValueError(f"settings must be an object, got {type(settings).__name__}.")
    unknown = [k for k in settings if k not in _render.RENDER_SETTING_KEYS]
    if unknown:
        raise ValueError(
            f"unknown render setting(s) {', '.join(map(str, unknown))}; the keys are "
            f"{', '.join(_render.RENDER_SETTING_KEYS)}."
        )
    coerced = {k: _coerce_render_value(k, v) for k, v in settings.items()}
    _validate_enums(coerced)
    return coerced


def _plan_job(
    resolve,
    project,
    *,
    preset: str = "",
    output_dir: str = "",
    filename: str = "",
    resolution: str = "",
    timeline: str | None = None,
    from_preset: str = "",
    format_name: str = "",
    codec: str = "",
    settings: Any = None,
    allow_node_scan: bool = False,
) -> dict:
    """What ``_prepare_job`` would do, from reads only (nothing is written to Resolve)."""
    problems: list[str] = []
    warnings: list[str] = []
    try:
        extra = _check_extra_settings(settings)
    except ValueError as exc:
        extra = {}
        problems.append(str(exc))
    size = _parse_resolution(resolution)
    tl = (
        addressing.resolve_timeline(project, timeline) if timeline else project.GetCurrentTimeline()
    )
    if not tl:
        raise TimelineNotFound("No current timeline to render.")
    presets = [str(p) for p in (project.GetRenderPresetList() or [])]
    info = RENDER_PRESETS.get(preset.lower()) if preset else None
    if info and format_name:
        problems.append("give a preset shorthand or format and codec, not both")
    if not (preset or format_name or from_preset):
        problems.append("give a preset, a format and codec, or from_preset")
    if format_name and not codec:
        problems.append("codec is required with format")
    if from_preset and from_preset not in presets:
        problems.append(f"render preset {from_preset!r} not found; available: {', '.join(presets)}")
    if preset and not info and preset not in presets:
        problems.append(f"unknown preset {preset!r}")
    fmt_id = codec_id = None
    if info or (format_name and codec):
        fmt_id = _render_format_id(project, info["format"] if info else format_name)
        codec_id = _render_codec_id(project, fmt_id, info["codec"] if info else codec)
        valid = sorted({str(v) for v in (project.GetRenderCodecs(fmt_id) or {}).values()})
        if codec_id not in valid:
            problems.append(
                f"Resolve would reject {fmt_id}/{codec_id}; valid codec ids for {fmt_id!r}: "
                f"{', '.join(valid) or 'none listed'}"
            )
    target = output_dir or str(extra.get("TargetDir") or "") or _DEFAULT_EXPORT_DIR
    resolved, note = _paths_safe_dir(target)
    if note:
        warnings.append(note)
    name = filename or str(extra.get("CustomName") or "") or tl.GetName()
    masks = _scan_magic_masks(project, tl, allow_node_scan)
    mask_note = _mask_warning(masks)
    if mask_note:
        warnings.append(mask_note)
    elif not masks["checked"]:
        warnings.append(masks["skipped"])
    return {
        "dry_run": True,
        "ok": not problems,
        "problems": problems,
        "timeline": tl.GetName(),
        "format": fmt_id,
        "codec": codec_id,
        "preset": preset or None,
        "from_preset": from_preset or None,
        "output_dir": resolved,
        "output_dir_exists": os.path.isdir(resolved),
        "expected_file": os.path.join(resolved, f"{name}.{fmt_id}" if fmt_id else name),
        "settings": {k: v for k, v in extra.items() if k not in ("TargetDir", "CustomName")},
        "size": list(size) if size else None,
        "magic_masks": masks,
        "warnings": warnings,
    }


def _paths_safe_dir(raw: str) -> tuple[str, str | None]:
    """The Resolve-safe output folder for ``raw`` without creating it."""
    from ..resolve import resolve_safe_dir_ex

    return resolve_safe_dir_ex(os.path.expanduser(raw))


def _prepare_job(
    resolve,
    project,
    *,
    preset: str = "",
    output_dir: str = "",
    filename: str = "",
    resolution: str = "",
    timeline: str | None = None,
    from_preset: str = "",
    format_name: str = "",
    codec: str = "",
    settings: Any = None,
    masks: dict | None = None,
    allow_node_scan: bool = False,
) -> dict:
    """Queue one render job (not started) and read it back.

    Resolves ``timeline`` (name or unique id; default the current one), pins render
    mode 1 (Single clip), the format and codec (built-in shorthand ``preset``, or an explicit
    ``format_name``/``codec``) or a named Resolve preset (``preset`` not a shorthand, or
    ``from_preset``), and the output settings (``settings`` adds to them); checks for a Magic
    Mask (a warning, never a block; pass ``masks`` to reuse one scan); queues the job and
    checks the queued entry's ``RenderMode``, ``FormatWidth``/``FormatHeight`` and ``TargetDir``.
    The user's page, current timeline and render mode are restored.  Raises before anything
    is queued when a step is refused, and deletes the job when its entry disagrees.  Returns
    ``{job_id, entry, output_dir, expected_file, timeline, format, codec, magic_masks, warnings}``.
    """
    extra = _check_extra_settings(settings)
    for owned in _OWNED_SETTINGS:
        if owned in extra:
            raise ValueError(f"{owned} is set by the tool; use MarkIn/MarkOut for a range.")
    if format_name and preset:
        raise ValueError("give a preset shorthand or format and codec, not both.")
    if format_name and not codec:
        raise ValueError("codec is required with format.")
    if not (preset or format_name or from_preset):
        raise ValueError("give a preset, a format and codec, or from_preset.")
    size = _parse_resolution(resolution)
    if (
        size is None
        and isinstance(extra.get("FormatWidth"), int)
        and isinstance(extra.get("FormatHeight"), int)
    ):
        size = (extra["FormatWidth"], extra["FormatHeight"])
    warnings: list[str] = []
    info = RENDER_PRESETS.get(preset.lower()) if preset else None
    with restoring_timeline(project, timeline) as tl, restoring_page(resolve):
        if not tl:
            raise TimelineNotFound("No current timeline to render.")
        name = filename or str(extra.get("CustomName") or "") or tl.GetName()
        target, note = _check_target_dir(
            output_dir or str(extra.get("TargetDir") or "") or _DEFAULT_EXPORT_DIR, create_dir=True
        )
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
            _render.load_render_preset_checked(project, from_preset)
        pinned_fc = None
        if info:
            pinned_fc = _apply_format_codec(project, info["format"], info["codec"])
        elif format_name:
            pinned_fc = _apply_format_codec(project, format_name, codec)
        elif preset:
            if preset not in presets:
                raise AddressNotFound(
                    f"Unknown preset '{preset}'. Built-in: {', '.join(sorted(RENDER_PRESETS))}. "
                    f"Resolve presets: {', '.join(presets) or 'none'}.",
                    unresolved=[preset],
                )
            _render.load_render_preset_checked(project, preset)

        masks = masks if masks is not None else _scan_magic_masks(project, tl, allow_node_scan)
        mask_note = _mask_warning(masks)
        if mask_note:
            warnings.append(mask_note)
        elif not masks.get("checked") and masks.get("skipped"):
            warnings.append(masks["skipped"])

        previous_mode = None
        mode_known = api_has(project, "GetCurrentRenderMode") and api_has(
            project, "SetCurrentRenderMode"
        )
        if mode_known:
            previous_mode = project.GetCurrentRenderMode()
        else:
            warnings.append("This build has no render-mode calls; the render mode was not pinned.")
        job_id = None
        entry = None
        try:
            if mode_known:
                project.SetCurrentRenderMode(_SINGLE_CLIP)
                if project.GetCurrentRenderMode() != _SINGLE_CLIP:
                    raise WriteNotApplied("Resolve did not switch to Single clip render mode.")
            job_settings: dict[str, Any] = {
                "TargetDir": target,
                "CustomName": name,
                "SelectAllFrames": True,
            }
            if pinned_fc:  # a named preset decides whether it exports video, audio or both
                job_settings["ExportVideo"] = True
                job_settings["ExportAudio"] = True
            if size:
                job_settings["FormatWidth"], job_settings["FormatHeight"] = size
            job_settings.update(
                {k: v for k, v in extra.items() if k not in ("TargetDir", "CustomName")}
            )
            if "MarkIn" in extra or "MarkOut" in extra:
                job_settings.pop("SelectAllFrames")
            applied = _apply_render_settings(
                resolve,
                project,
                job_settings,
                pinned=True,
                same_page_session=True,
                create_dir=True,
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
            reason = _unrenderable_reason(entry, project)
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
        fmt_ext = (pinned_fc or {}).get("format") or ""
        out_name = (entry or {}).get("OutputFilename") or (f"{name}.{fmt_ext}" if fmt_ext else name)
        return {
            "job_id": job_id,
            "entry": entry,
            "output_dir": target,
            "expected_file": os.path.join(target, out_name),
            "timeline": tl.GetName(),
            "preset": preset or None,
            "format": (pinned_fc or {}).get("format"),
            "codec": (pinned_fc or {}).get("codec"),
            "magic_masks": masks,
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
    follow the job with cutmaster_wait_for_render (job_ids=[job_id]).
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
            "next": "cutmaster_wait_for_render",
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
    with restoring_timeline(project, timeline or None) as current, restoring_page(resolve):
        masks = _scan_magic_masks(project, current) if current else None  # one scan for all jobs
        for preset in presets:
            try:
                job = _prepare_job(
                    resolve,
                    project,
                    preset=preset,
                    output_dir=os.path.join(base_dir, _folder_name(preset)),
                    from_preset=from_preset,
                    masks=masks,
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
    mask_note = _mask_warning(masks) if masks else None
    if mask_note:
        result["warnings"] = [mask_note]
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


# ---------------------------------------------------------------------------
# L1-W-001: prepare a job without starting it
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_prepare_render_job(
    format: str = "",
    codec: str = "",
    settings: dict | str | None = None,
    from_preset: str = "",
    timeline: str = "",
    dry_run: bool = False,
    preset: str = "",
    allow_node_scan: bool = False,
) -> str:
    """Queue one render job with every pin set and read back, without starting it.

    Pins render mode Single clip, the format and codec (``format`` + ``codec`` by id or
    display name, or ``preset`` for a shorthand such as h264 or a named Resolve preset), then
    ``settings`` (TargetDir, CustomName, FormatWidth, FormatHeight, VideoQuality, AudioCodec,
    MarkIn/MarkOut ...; each key validated first). ``from_preset`` loads a Resolve preset first.
    ``dry_run`` returns the plan (resolved ids, validated settings, problems, warnings) and
    writes nothing to Resolve. A rejected format/codec queues nothing and lists the valid ids.
    Warns about Magic Mask nodes (never blocks). Start it with cutmaster_start_render, then
    cutmaster_wait_for_render.

    Args:
        format: Render format id or display name (mov, mp4 ...).
        codec: Codec id or description for that format.
        settings: Object or JSON of render settings; TargetDir and CustomName are taken from it.
        from_preset: Resolve render preset to load first.
        timeline: Timeline name or unique id (default the current one).
        dry_run: Return the plan only.
        preset: Built-in shorthand or Resolve preset name, instead of format and codec.
        allow_node_scan: Run the Magic Mask scan below Resolve 21 as well.
    """
    resolve, project, _ = _boilerplate()
    try:
        extra = _check_extra_settings(settings)
    except ValueError as exc:
        if not dry_run:
            raise
        return json.dumps({"dry_run": True, "ok": False, "problems": [str(exc)]}, indent=2)
    common = {
        "preset": preset,
        "output_dir": str(extra.get("TargetDir") or ""),
        "filename": str(extra.get("CustomName") or ""),
        "timeline": timeline or None,
        "from_preset": from_preset,
        "format_name": format,
        "codec": codec,
        "settings": {k: v for k, v in extra.items() if k not in ("TargetDir", "CustomName")},
        "allow_node_scan": allow_node_scan,
    }
    if dry_run:
        return json.dumps(_plan_job(resolve, project, **common), indent=2)
    _refuse_if_rendering(project)
    job = _prepare_job(resolve, project, **common)
    job["dry_run"] = False
    job["next"] = ["cutmaster_start_render", "cutmaster_wait_for_render"]
    return json.dumps(job, indent=2, default=str)


# ---------------------------------------------------------------------------
# L1-W-002: wait for jobs
# ---------------------------------------------------------------------------

POLL_SECONDS = 3.0
WAIT_SECONDS_MAX = 600.0
START_GRACE_SECONDS = 15.0
_PENDING = ("queued", "rendering")


def _state_of(project, job_id: str) -> str:
    return _job_state(project.GetRenderJobStatus(job_id))


def _plain(tool):
    """The undecorated function behind an ``@mcp.tool`` (same call, no second gate or wrapper)."""
    return getattr(tool, "__wrapped__", None) or tool


def _verify_job(job_id: str, expected_frames, expected_duration_seconds) -> dict:
    try:
        return json.loads(
            _plain(_render.cutmaster_verify_render_output)(
                job_id,
                expected_frames=expected_frames,
                expected_duration_seconds=expected_duration_seconds,
            )
        )
    except ResolveError as exc:
        return {"ok": False, "problems": [str(exc)], "warnings": []}


def _measure_loudness(
    path: str, standard: str, target_lufs: float | None
) -> tuple[dict, list, list]:
    """``(measurement, problems, warnings)`` through L6's ``measure_loudness``; never parsed here."""
    from ..tools import audio_qc

    fn = getattr(audio_qc, "measure_loudness", None)
    if fn is None:
        return (
            {},
            [],
            ["loudness was requested but tools/audio_qc.measure_loudness is not in this build"],
        )
    kwargs: dict[str, Any] = {}
    if standard:
        kwargs["standard"] = standard
    if target_lufs is not None:
        kwargs["target_lufs"] = target_lufs
    try:
        result = fn(path, **kwargs)
    except (ResolveError, ValueError, OSError) as exc:
        return {}, [], [f"loudness could not be measured: {exc}"]
    problems = []
    if result.get("silent"):
        problems.append("the file is digital silence")
    if result.get("within_tolerance") is False:
        problems.append(
            f"integrated loudness {result.get('integrated_lufs')} LUFS is outside the target "
            f"(deviation {result.get('deviation_lu')} LU)"
        )
    if result.get("true_peak_ok") is False:
        problems.append(f"true peak {result.get('true_peak_dbtp')} dBTP is over the limit")
    return result, problems, []


def _wait_for_jobs(
    project,
    job_ids: list[str],
    *,
    wait_seconds: float,
    stall_seconds: float,
    verify: bool = True,
    expected_frames: int | None = None,
    expected_duration_seconds: float | None = None,
    loudness_standard: str = "",
    target_lufs: float | None = None,
    poll_seconds: float = POLL_SECONDS,
) -> dict:
    """Poll ``job_ids`` until they finish, stall, or ``wait_seconds`` runs out.

    State comes from each job's percentage and error (never ``JobStatus`` text) and the
    shared ``RenderWatch``; a completed job's file is then checked (and optionally measured).
    Per job: ``{job_id, state, completion, error, output_file, size, duration, verified,
    problems, warnings}``; ``state`` is queued, rendering, completed, failed, stalled,
    not_started or job_not_found.
    """
    t0 = _CLOCK()
    deadline = t0 + wait_seconds
    key = (project.GetUniqueId(), tuple(sorted(job_ids)))
    reports: dict[str, dict] = {
        j: {
            "job_id": j,
            "state": "queued",
            "completion": 0,
            "error": None,
            "output_file": None,
            "size": None,
            "duration": None,
            "verified": None,
            "problems": [],
            "warnings": [],
        }
        for j in job_ids
    }
    checked: set[str] = set()
    watch: dict = {}
    stalled = False
    while True:
        watch = _render._WATCH.check(
            project, key, job_id=None, wait_seconds=0.0, stall_seconds=stall_seconds
        )
        for job_id in job_ids:
            rep = reports[job_id]
            if rep["state"] in ("completed", "failed", "job_not_found"):
                continue
            entry = _job_entry(project, job_id)
            if entry is None:
                rep["state"] = "job_not_found"
                rep["problems"].append(
                    "the job is not in the render queue (deleted or never queued)"
                )
                continue
            status = project.GetRenderJobStatus(job_id) or {}
            rep["state"] = _job_state(status)
            rep["completion"] = status.get("CompletionPercentage", 0)
            rep["error"] = status.get("Error") or None
            rep["job_status"] = status.get("JobStatus")
            if entry.get("TargetDir") and entry.get("OutputFilename"):
                rep["output_file"] = os.path.join(entry["TargetDir"], entry["OutputFilename"])
            if rep["state"] == "completed" and job_id not in checked:
                checked.add(job_id)
                if verify:
                    _check_completed(
                        rep,
                        _verify_job(job_id, expected_frames, expected_duration_seconds),
                        loudness_standard,
                        target_lufs,
                    )
        pending = [r for r in reports.values() if r["state"] in _PENDING]
        if not pending:
            break
        now = _CLOCK()
        if watch["state"] == "stalled":
            stalled = True
            for rep in pending:
                rep["state"] = "stalled"
                rep["problems"].append(
                    f"no percentage or output change for {stall_seconds:g}s. {_render.STALL_GUIDANCE}"
                )
            break
        if watch["state"] == "not_rendering" and now - t0 >= min(START_GRACE_SECONDS, wait_seconds):
            for rep in pending:
                rep["state"] = "not_started"
                rep["problems"].append(
                    "queued but Resolve is not rendering; start it with cutmaster_start_render "
                    "(if it was started a moment ago, call again)"
                )
            break
        if now >= deadline:
            break
        with resolve_gate.released():
            _SLEEP(min(poll_seconds, max(0.05, deadline - now)))
    states = [r["state"] for r in reports.values()]
    done = not any(s in _PENDING or s in ("stalled", "not_started") for s in states)
    if "stalled" in states:
        nxt = "stalled: check Resolve for a dialog, then cutmaster_stop_render"
    elif "not_started" in states:
        nxt = "cutmaster_start_render"
    elif done:
        nxt = None
    else:
        nxt = "call again"
    return {
        "done": done,
        "stalled": stalled,
        "waited_seconds": round(_CLOCK() - t0, 1),
        "queue_state": watch.get("state"),
        "jobs": list(reports.values()),
        "next": nxt,
    }


def _check_completed(rep: dict, verdict: dict, standard: str, target_lufs: float | None) -> None:
    rep["verified"] = bool(verdict.get("ok"))
    rep["problems"].extend(verdict.get("problems", []))
    rep["warnings"].extend(verdict.get("warnings", []))
    rep["output_file"] = verdict.get("file") or rep["output_file"]
    rep["size"] = verdict.get("size")
    rep["duration"] = verdict.get("duration")
    if (standard or target_lufs is not None) and rep["verified"]:
        path = rep["output_file"]
        if path and os.path.isfile(path):
            measured, problems, warnings = _measure_loudness(path, standard, target_lufs)
            rep["loudness"] = measured
            rep["problems"].extend(problems)
            rep["warnings"].extend(warnings)
            if problems:
                rep["verified"] = False
        else:
            rep["warnings"].append("loudness is measured on a single file; this output is not one")


@mcp.tool
@safe_resolve_call
def cutmaster_wait_for_render(
    job_ids: list[str] | None = None,
    wait_seconds: float = 30.0,
    stall_seconds: float = 120.0,
    verify: bool = True,
    expected_frames: int | None = None,
    expected_duration_seconds: float | None = None,
    loudness_standard: str = "",
    target_lufs: float | None = None,
) -> str:
    """Wait for render jobs by status, with stall detection and an output check.

    Polls every few seconds for up to ``wait_seconds`` (max 600), reading each job's
    percentage and error and the output folder (never the localised status text, never
    ``IsRenderingInProgress`` alone). Per job returns ``{state, completion, error,
    output_file, size, duration, verified, problems}``. A finished job's file is checked
    with ffprobe (verify=True). ``loudness_standard`` (a key of the loudness table) or
    ``target_lufs`` also measures the finished file. When jobs are still rendering the
    result says ``next: "call again"``: a long render is a series of short calls.

    Args:
        job_ids: JobId strings (empty = every job not yet complete).
        wait_seconds: How long this call may wait (0 to 600).
        stall_seconds: No change for this long means stalled (default 120, min 10).
        verify: Check the finished file (exists, streams, duration).
        expected_frames: Override the frame count the job's marks imply.
        expected_duration_seconds: Override the duration the marks imply.
        loudness_standard: Key of the loudness standards table, measured on finished files.
        target_lufs: Explicit integrated-loudness target instead of a standard.
    """
    _, project, _ = _boilerplate()
    if job_ids:
        ids = [_render._check_job_id(j) for j in job_ids]
    else:
        queued = [j["JobId"] for j in _render._job_list(project) if j.get("JobId")]
        ids = [j for j in queued if _state_of(project, j) != "completed"]
        if not ids:
            return json.dumps(
                {
                    "done": True,
                    "jobs": [],
                    "next": None,
                    "note": "no pending render jobs; pass job_ids to check finished ones",
                }
            )
    result = _wait_for_jobs(
        project,
        ids,
        wait_seconds=min(max(float(wait_seconds), 0.0), WAIT_SECONDS_MAX),
        stall_seconds=max(float(stall_seconds), _render.STALL_SECONDS_MIN),
        verify=verify,
        expected_frames=expected_frames,
        expected_duration_seconds=expected_duration_seconds,
        loudness_standard=loudness_standard,
        target_lufs=target_lufs,
    )
    return json.dumps(result, indent=2, default=str)


# ---------------------------------------------------------------------------
# L1-W-003 / W-004: several outputs with a per-clip Super Scale override
# ---------------------------------------------------------------------------

_LEDGER_PREFIX = ".cutmaster-overrides-"
_SS = "Super Scale"
_SS_SHARP = "SuperScale Sharpness"
_SS_NR = "SuperScale Noise Reduction"
_OUTPUT_KEYS = frozenset(
    {
        "name",
        "format",
        "codec",
        "width",
        "height",
        "quality",
        "superscale",
        "audio_codec",
        "from_preset",
    }
)


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or value in ("", None):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _scale_int(value: Any) -> int | None:
    n = _num(value)
    return int(n) if n is not None and n == int(n) else None


def _strength_same(a: Any, b: Any) -> bool:
    if a in ("", None) and b in ("", None):
        return True
    na, nb = _num(a), _num(b)
    if na is not None and nb is not None:
        return abs(na - nb) < 0.01
    return str(a) == str(b)


def _read_super_scale(mpi) -> dict:
    props = compat.get_clip_property(mpi) or {}
    return {
        "super_scale": props.get(_SS),
        "sharpness": props.get(_SS_SHARP),
        "noise_reduction": props.get(_SS_NR),
        "resolution": props.get("Resolution"),
        "file_path": props.get("File Path"),
    }


def _source_width(resolution: Any) -> int | None:
    match = re.match(r"\s*(\d+)\s*[xX]\s*\d+", str(resolution or ""))
    return int(match.group(1)) if match else None


def _timeline_clips(tl) -> dict[str, Any]:
    """Unique media pool items on the timeline's video tracks, keyed by ``GetUniqueId()``."""
    clips: dict[str, Any] = {}
    for track in range(1, int(tl.GetTrackCount("video") or 0) + 1):
        for item in tl.GetItemListInTrack("video", track) or []:
            mpi = item.GetMediaPoolItem() if api_has(item, "GetMediaPoolItem") else None
            if mpi is not None:
                clips.setdefault(mpi.GetUniqueId(), mpi)
    return clips


def _other_timelines_using(project, clips: dict, skip_id: str) -> list[str]:
    names = []
    for other in addressing.list_timelines(project):
        if other.GetUniqueId() == skip_id:
            continue
        for track in range(1, int(other.GetTrackCount("video") or 0) + 1):
            if any(
                (m := it.GetMediaPoolItem() if api_has(it, "GetMediaPoolItem") else None)
                is not None
                and m.GetUniqueId() in clips
                for it in other.GetItemListInTrack("video", track) or []
            ):
                names.append(other.GetName())
                break
    return names


def _set_scale_checked(mpi, want: int, rec: dict) -> dict:
    """Write ``Super Scale`` (an int 1-4) and read it back; ``{ok, read}``."""
    if _scale_int(_read_super_scale(mpi)["super_scale"]) != want:
        mpi.SetClipProperty(_SS, want)
    read = _read_super_scale(mpi)
    return {"ok": _scale_int(read["super_scale"]) == want, "read": read}


def _restore_clip(mpi, rec: dict) -> dict:
    """Put one clip's Super Scale back from its ledger record, reading back.

    Plain form first; when that leaves the strengths different from the record, the four-argument
    ``SetClipProperty('Super Scale', 2, sharpness, noise_reduction)`` form.  Measured on 21.2.1.7:
    a plain write keeps the strengths of the last 2x write, and the strengths are only written
    while the scale is 2, so another scale is set to 2 with the strengths first and then put back.
    """
    want = _scale_int(rec.get("super_scale"))
    note = None
    if want is None:
        want, note = 1, f"recorded value {rec.get('super_scale')!r} is not 1-4; restored to 1"
    mpi.SetClipProperty(_SS, want)
    read = _read_super_scale(mpi)
    strengths_ok = _strength_same(rec.get("sharpness"), read["sharpness"]) and _strength_same(
        rec.get("noise_reduction"), read["noise_reduction"]
    )
    s, n = _num(rec.get("sharpness")), _num(rec.get("noise_reduction"))
    if not strengths_ok and s is not None and n is not None and 0.0 <= s <= 1.0 and 0.0 <= n <= 1.0:
        mpi.SetClipProperty(_SS, 2, s, n)
        if want != 2:
            mpi.SetClipProperty(_SS, want)
        read = _read_super_scale(mpi)
        strengths_ok = _strength_same(rec.get("sharpness"), read["sharpness"]) and _strength_same(
            rec.get("noise_reduction"), read["noise_reduction"]
        )
    scale_ok = _scale_int(read["super_scale"]) == want
    out = {
        "ok": scale_ok,
        "strengths_match": strengths_ok,
        "recorded": {k: rec.get(k) for k in ("super_scale", "sharpness", "noise_reduction")},
        "read": {k: read[k] for k in ("super_scale", "sharpness", "noise_reduction")},
    }
    if note:
        out["note"] = note
    return out


def _restore_records(records: dict, find: Callable[[str, dict], Any]) -> dict:
    """Restore every ledger record; ``find(uid, rec)`` returns the media pool item or ``None``."""
    restored: dict[str, dict] = {}
    not_found: list[str] = []
    failed: list[str] = []
    for uid, rec in records.items():
        mpi = find(uid, rec)
        if mpi is None:
            not_found.append(rec.get("name") or uid)
            continue
        res = _restore_clip(mpi, rec)
        restored[uid] = res
        if not res["ok"]:
            failed.append(rec.get("name") or uid)
    return {
        "restored": len(restored) - len(failed),
        "failed": failed,
        "not_found": not_found,
        "details": restored,
    }


def _ledger_path(output_dir: str, timeline_id: str) -> str:
    return os.path.join(
        output_dir, f"{_LEDGER_PREFIX}{re.sub(r'[^A-Za-z0-9_-]', '_', timeline_id)}.json"
    )


def _check_outputs(outputs: Any) -> list[dict]:
    if isinstance(outputs, str):
        try:
            outputs = json.loads(outputs)
        except json.JSONDecodeError as exc:
            raise InvalidAddress(f"outputs is not valid JSON ({exc}).") from None
    if not isinstance(outputs, list) or not outputs:
        raise InvalidAddress("outputs must be a non-empty list of {name, format, codec, ...}.")
    specs: list[dict] = []
    names: set[str] = set()
    for i, raw in enumerate(outputs, 1):
        if not isinstance(raw, dict):
            raise InvalidAddress(f"outputs[{i}] must be an object, got {type(raw).__name__}.")
        unknown = sorted(set(raw) - _OUTPUT_KEYS)
        if unknown:
            raise InvalidAddress(f"outputs[{i}]: unknown key(s) {', '.join(unknown)}.")
        for req in ("name", "format", "codec", "width", "height"):
            if raw.get(req) in (None, ""):
                raise InvalidAddress(f"outputs[{i}]: '{req}' is required.")
        spec = dict(raw)
        try:
            _paths.safe_id_filename(str(spec["name"]))
            spec["width"], spec["height"] = int(spec["width"]), int(spec["height"])
            spec["superscale"] = int(spec.get("superscale", 1))
        except (TypeError, ValueError) as exc:
            raise InvalidAddress(f"outputs[{i}]: {exc}") from None
        if not 1 <= spec["superscale"] <= 4:
            raise InvalidAddress(
                f"outputs[{i}]: superscale must be 1 (none) to 4, got {spec['superscale']}."
            )
        if spec["name"] in names:
            raise InvalidAddress(f"outputs[{i}]: name {spec['name']!r} is used twice.")
        names.add(spec["name"])
        spec["settings"] = _output_settings(spec)
        _check_extra_settings(spec["settings"])  # validated before anything is written
        specs.append(spec)
    return specs


def _output_settings(spec: dict) -> dict:
    out: dict[str, Any] = {}
    if spec.get("quality") not in (None, ""):
        out["VideoQuality"] = spec["quality"]
    audio = spec.get("audio_codec") or ("aac" if str(spec["format"]).lower() == "mp4" else None)
    if audio:
        out["AudioCodec"] = audio
    return out


def _deliver_sequence(
    resolve,
    project,
    tl,
    specs: list[dict],
    target_dir: str,
    clips: dict,
    records: dict,
    masks: dict,
    deadline: float | None,
    stall_seconds: float,
    queued: list[str],
) -> tuple[list[dict], str | None]:
    """Render each output in turn; returns ``(per-output results, why the sequence stopped)``."""
    results: list[dict] = []
    stopped: str | None = None
    for spec in specs:
        res: dict[str, Any] = {"name": spec["name"], "superscale_requested": spec["superscale"]}
        results.append(res)
        try:
            res["superscale_applied"] = _apply_super_scale(clips, records, spec)
            job = _prepare_job(
                resolve,
                project,
                output_dir=target_dir,
                filename=spec["name"],
                resolution=f"{spec['width']}x{spec['height']}",
                timeline=tl.GetUniqueId(),
                from_preset=spec.get("from_preset") or "",
                format_name=spec["format"],
                codec=spec["codec"],
                settings=spec["settings"],
                masks=masks,
            )
            queued.append(job["job_id"])
            res["job_id"] = job["job_id"]
            res["warnings"] = job["warnings"]
            _start_and_report(resolve, project, [job["job_id"]])
            wait_for = 24 * 3600.0 if deadline is None else max(0.0, deadline - _CLOCK())
            waited = _wait_for_jobs(
                project, [job["job_id"]], wait_seconds=wait_for, stall_seconds=stall_seconds
            )
        except (ResolveError, ValueError) as exc:
            res.update(state="error", error=str(exc), verified=False)
            stopped = f"{spec['name']}: {exc}"
            break
        rep = waited["jobs"][0]
        res.update(
            state=rep["state"],
            file=rep["output_file"],
            verified=rep["verified"],
            problems=rep["problems"],
        )
        if rep["state"] == "completed":
            queued.remove(job["job_id"])  # finished jobs stay in the queue for re-checking
            if rep["verified"] is False:
                stopped = f"{spec['name']} failed verification: {'; '.join(rep['problems'])}"
                break
            continue
        stopped = f"{spec['name']} {rep['state']}" + ("" if waited["done"] else " (deadline)")
        if not _render._stop_render_and_wait(project):
            res["warnings"] = [
                *res.get("warnings", []),
                "the render did not stop; Resolve may need to be restarted",
            ]
        break
    return results, stopped


def _apply_super_scale(clips: dict, records: dict, spec: dict) -> dict:
    """Set ``Super Scale`` per clip for one output and read each back (raises when one fails)."""
    scaled = unscaled = 0
    for uid, mpi in clips.items():
        width = _source_width(records[uid].get("resolution"))
        want = spec["superscale"] if width and width < spec["width"] else 1
        res = _set_scale_checked(mpi, want, records[uid])
        if not res["ok"]:
            raise WriteNotApplied(
                f"Super Scale on {records[uid].get('name')!r} reads {res['read']['super_scale']!r} "
                f"after writing {want}."
            )
        scaled += want > 1
        unscaled += want == 1
    return {"scaled_clips": scaled, "unscaled_clips": unscaled}


@mcp.tool
@safe_resolve_call
def cutmaster_deliver_outputs(
    outputs: list[dict] | str,
    output_dir: str,
    timeline: str = "",
    wait: bool = True,
    deadline_seconds: float = 3600.0,
    stall_seconds: float = 120.0,
    overwrite: bool = False,
    allow_node_scan: bool = False,
) -> str:
    """Render several outputs of one timeline in sequence with a per-clip Super Scale, then restore it.

    Each output is ``{name, format, codec, width, height, quality?, superscale?, audio_codec?,
    from_preset?}`` (superscale 1-4, 1 = none). Per output: Super Scale is set on clips narrower
    than the output width and to 1 on the rest (read back), one job is queued, rendered, waited for
    and verified, then the next. Every clip's values are written to a ledger file in output_dir
    before the first change; they are always put back (even on failure), the project saved, jobs
    never started deleted, and the page, render mode and current timeline restored. A stall,
    timeout, failure or failed verification stops the sequence and returns what finished. Super
    Scale is a clip property: other timelines using the same clips are listed. If the call is
    killed, run cutmaster_restore_clip_overrides.

    Args:
        outputs: List of output objects (or JSON).
        output_dir: Folder for the files and the ledger (created if missing).
        timeline: Timeline name or unique id (default the current one).
        wait: Must be True: the overrides stay in place until each render finishes.
        deadline_seconds: Whole-sequence limit; 0 = none.
        stall_seconds: No progress for this long stops the sequence (default 120).
        overwrite: Allow an output name that already has a file in output_dir.
        allow_node_scan: Run the Magic Mask scan below Resolve 21 as well.
    """
    if not wait:
        raise InvalidAddress(
            "wait=False cannot be honoured: Super Scale is read while a render runs, so the "
            "overrides must stay until it finishes. Use cutmaster_prepare_render_job and "
            "cutmaster_start_render for a render you do not want to wait for."
        )
    resolve, project, _ = _boilerplate()
    pm = resolve.GetProjectManager()
    specs = _check_outputs(outputs)
    target_dir, redirect = _check_target_dir(output_dir, create_dir=True)
    _refuse_if_rendering(project)
    if any(_state_of(project, j.get("JobId")) == "rendering" for j in _render._job_list(project)):
        raise ResolveBusy("Jobs from another source are mid-render.", remediation="Wait for them.")
    if not overwrite:
        for spec in specs:
            existing = glob.glob(
                os.path.join(glob.escape(target_dir), glob.escape(spec["name"]) + ".*")
            )
            if existing:
                raise ResolveError(
                    f"output {spec['name']!r} already has a file in {target_dir}: "
                    f"{os.path.basename(existing[0])}. Rename the output or pass overwrite=True.",
                    code="OUTPUT_EXISTS",
                    category="refused",
                )
    deadline = _CLOCK() + deadline_seconds if deadline_seconds and deadline_seconds > 0 else None
    queued: list[str] = []
    result: dict[str, Any] = {"output_dir": target_dir}
    if redirect:
        result["redirect"] = redirect
    with restoring_timeline(project, timeline or None) as tl, restoring_page(resolve):
        if not tl:
            raise TimelineNotFound("No current timeline to render.")
        tl_id = tl.GetUniqueId()
        ledger = _ledger_path(target_dir, tl_id)
        if os.path.exists(ledger):
            raise ResolveError(
                f"A ledger from an earlier delivery exists ({ledger}): the clips may still carry "
                "its Super Scale overrides. Run cutmaster_restore_clip_overrides first.",
                code="LEDGER_EXISTS",
                category="refused",
                remediation="Run cutmaster_restore_clip_overrides first.",
            )
        clips = _timeline_clips(tl)
        records = {
            uid: dict(name=mpi.GetName(), **_read_super_scale(mpi)) for uid, mpi in clips.items()
        }
        masks = _scan_magic_masks(project, tl, allow_node_scan)
        result.update(
            timeline=tl.GetName(),
            clips=len(clips),
            ledger=ledger,
            also_affects_timelines=_other_timelines_using(project, clips, tl_id),
        )
        _paths.write_atomically(
            ledger,
            json.dumps(
                {
                    "version": 1,
                    "project": project.GetName(),
                    "project_id": project.GetUniqueId(),
                    "timeline": tl.GetName(),
                    "timeline_id": tl_id,
                    "clips": records,
                },
                indent=2,
            ),
        )
        stopped = None
        results: list[dict] = []
        try:
            results, stopped = _deliver_sequence(
                resolve,
                project,
                tl,
                specs,
                target_dir,
                clips,
                records,
                masks,
                deadline,
                max(float(stall_seconds), _render.STALL_SECONDS_MIN),
                queued,
            )
        finally:
            restore = _restore_records(records, lambda uid, rec: clips.get(uid))
            for job_id in queued:  # queued by this call, never finished: do not leave them behind
                with contextlib.suppress(Exception):
                    project.DeleteRenderJob(job_id)
            from ..tools.project import _save_project_if_safe

            saved = _save_project_if_safe(pm)
            result["overrides_restored"] = not restore["failed"] and not restore["not_found"]
            result["restore"] = {k: restore[k] for k in ("restored", "failed", "not_found")}
            result["project_saved"] = saved
            if result["overrides_restored"]:
                with contextlib.suppress(OSError):
                    os.remove(ledger)
    result["outputs"] = results
    result["pending_outputs"] = [s["name"] for s in specs[len(results) :]]
    if stopped:
        result["stopped"] = stopped
    result["warnings"] = [w for r in results for w in r.get("warnings", [])]
    if not result["overrides_restored"]:
        result["next"] = "cutmaster_restore_clip_overrides"
    return json.dumps(result, indent=2, default=str)


@mcp.tool
@safe_resolve_call
def cutmaster_restore_clip_overrides(ledger_path: str = "", output_dir: str = "") -> str:
    """Put clips' Super Scale back from a delivery ledger left by a killed cutmaster_deliver_outputs.

    Give the ledger file (``.cutmaster-overrides-<timeline id>.json``) or the folder it is in.
    Each recorded clip is found by media pool unique id (then by file path), its Super Scale,
    sharpness and noise reduction written back (2x Enhanced through the four-argument form) and
    read back; the project is saved and the ledger removed once every found clip is restored.
    Reports clips no longer in the project.

    Args:
        ledger_path: The ledger file.
        output_dir: Folder holding one or more ledgers (every one is restored).
    """
    resolve, project, media_pool = _boilerplate()
    if bool(ledger_path) == bool(output_dir):
        raise InvalidAddress("give exactly one of ledger_path or output_dir.")
    files = (
        [ledger_path]
        if ledger_path
        else sorted(glob.glob(os.path.join(glob.escape(output_dir), _LEDGER_PREFIX + "*.json")))
    )
    files = [f for f in files if os.path.isfile(f)]
    if not files:
        raise AddressNotFound(
            f"no delivery ledger found at {ledger_path or output_dir!r}.",
            unresolved=[ledger_path or output_dir],
        )
    entries = list(addressing.walk_clips(media_pool.GetRootFolder()))
    by_id = {c.GetUniqueId(): c for _, c in entries}
    by_path: dict[str, list] = {}
    for _, c in entries:
        path = compat.get_clip_property(c, "File Path")
        if path:
            by_path.setdefault(path, []).append(c)

    def find(uid: str, rec: dict):
        if uid in by_id:
            return by_id[uid]
        same = by_path.get(rec.get("file_path") or "", [])
        return same[0] if len(same) == 1 else None

    from ..tools.project import _save_project_if_safe

    report = []
    pm = resolve.GetProjectManager()
    for path in files:
        with open(path, encoding="utf-8") as fh:
            ledger = json.load(fh)
        if ledger.get("project_id") and ledger["project_id"] != project.GetUniqueId():
            raise ResolveError(
                f"{os.path.basename(path)} belongs to project {ledger.get('project')!r}; open it "
                f"first (the open project is {project.GetName()!r}).",
                code="LEDGER_PROJECT_MISMATCH",
                category="refused",
            )
        outcome = _restore_records(ledger.get("clips", {}), find)
        ok = not outcome["failed"]
        entry = {
            "ledger": path,
            "timeline": ledger.get("timeline"),
            "restored": outcome["restored"],
            "failed": outcome["failed"],
            "not_found": outcome["not_found"],
            "ledger_removed": False,
        }
        if ok:
            entry["project_saved"] = _save_project_if_safe(pm)
            with contextlib.suppress(OSError):
                os.remove(path)
                entry["ledger_removed"] = True
        report.append(entry)
    return json.dumps({"ledgers": report}, indent=2, default=str)


# ---------------------------------------------------------------------------
# L1-W-005 / W-012: Quick Export, judged by the file
# ---------------------------------------------------------------------------

#: Documented ``JobStatus`` strings of ``GetRenderWithQuickExportStatus`` (21.2.1 stub).
_QE_ACTIVE = ("Rendering", "Upload Pending", "Uploading")
_QE_COMPLETE = ("Render Complete", "Upload Completed")
_QE_FAILED = (
    "Render Failed",
    "Upload Failed",
    "Unexpected",
    "Render Cancelled",
    "Upload Cancelled",
)

#: The last Quick Export this process started (the status getter takes no job id).
_QE: dict[str, Any] = {}
STALL_DEFAULT = 120.0
#: A file that cannot be read and has not changed for this long is truncated, not still growing.
_STABLE_SECONDS = 5.0


def _list_files(folder: str) -> dict[str, tuple[int, int]]:
    """``{name: (size, mtime_ns)}`` of the files directly in ``folder`` ({} if unreadable)."""
    out: dict[str, tuple[int, int]] = {}
    try:
        with os.scandir(folder) as entries:
            for e in entries:
                if e.is_file():
                    st = e.stat()
                    out[e.name] = (st.st_size, st.st_mtime_ns)
    except OSError:
        pass
    return out


def _qe_new_files(rec: dict) -> dict[str, int]:
    """``{path: size}`` of files that appeared or changed in the export folder since the start."""
    now = _list_files(rec["target_dir"])
    name = rec.get("custom_name") or ""
    return {
        os.path.join(rec["target_dir"], n): size
        for n, (size, mtime) in now.items()
        if rec["before"].get(n) != (size, mtime) and (not name or n.startswith(name))
    }


def _probe_file(path: str):
    return _render._ffprobe(path)


def _qe_file_verdict(
    files: dict[str, int], rec: dict, moved: bool, probe, quiet_for: float = 0.0
) -> dict:
    """``{state, file, duration, problems}`` from the new files alone (the status is no verdict)."""
    non_empty = {p: s for p, s in files.items() if s > 0}
    if not non_empty:
        return {"state": None, "problems": ["no new non-empty file in the export folder"]}
    path = max(non_empty, key=non_empty.get)
    info, why = probe(path)
    if info is None:
        if moved or rec["polls"] <= 1 or quiet_for < _STABLE_SECONDS:
            return {"state": "progressing", "file": path, "problems": []}
        return {
            "state": "failed",
            "file": path,
            "problems": [f"the file is not readable and has stopped growing: {why}"],
        }
    try:
        duration = float((info.get("format") or {}).get("duration"))
    except (TypeError, ValueError):
        duration = None
    kinds = {s.get("codec_type") for s in info.get("streams") or []}
    problems = []
    if "video" not in kinds:
        problems.append("the file holds no video stream")
    expected = rec.get("expected_duration")
    if duration is not None and expected and abs(duration - expected) > max(0.25, 0.02 * expected):
        if moved:
            return {"state": "progressing", "file": path, "duration": duration, "problems": []}
        problems.append(f"duration {duration:.2f}s differs from the timeline's {expected:.2f}s")
    if duration is None:
        problems.append("ffprobe could not read a duration")
    return {
        "state": "failed" if problems else "completed",
        "file": path,
        "duration": duration,
        "problems": problems,
    }


def _qe_judge(
    status: dict | None,
    rec: dict,
    *,
    now: float,
    stall_seconds: float,
    probe: Callable[[str], tuple[dict | None, str | None]] | None = None,
) -> dict:
    """One poll of the last Quick Export: ``state`` is progressing, stalled, completed, failed or idle.

    The status is a signal and the file is the verdict: ``Render Complete`` with no new non-empty
    file is ``failed``. A status of ``Inactive`` while a file is being written is normal (measured
    on 21.2.1.7: the export runs untracked), so a new file decides then too.
    """
    probe = probe or _probe_file
    status = status if isinstance(status, dict) else {}
    job_status = status.get("JobStatus")
    files = _qe_new_files(rec) if rec.get("target_dir") else {}
    rec["polls"] = rec.get("polls", 0) + 1
    sig = (status.get("CompletionPercentage"), tuple(sorted(files.items())))
    moved = sig != rec.get("sig")
    if moved:
        rec["changed_at"] = now
    rec["sig"] = sig
    out: dict[str, Any] = {
        "job_status": job_status,
        "completion": status.get("CompletionPercentage"),
        "time_taken_ms": status.get("TimeTakenToRenderInMs"),
        "new_files": [{"path": p, "size": s} for p, s in sorted(files.items())],
        "problems": [],
    }
    verdict = (
        _qe_file_verdict(files, rec, moved, probe, now - rec.get("changed_at", now))
        if rec.get("target_dir")
        else {}
    )
    if status.get("Error") or job_status in _QE_FAILED:
        out["state"] = "failed"
        out["problems"].append(str(status.get("Error") or f"status {job_status}"))
    elif job_status in _QE_ACTIVE:
        out["state"] = (
            "progressing" if now - rec.get("changed_at", now) < stall_seconds else "stalled"
        )
    elif job_status in _QE_COMPLETE and not rec.get("target_dir"):
        out["state"] = "completed"
        out["note"] = "no export folder is recorded, so no file was checked"
    elif job_status in _QE_COMPLETE or files:
        state = verdict.get("state")
        if state is None:  # complete (or Inactive) but nothing new on disk
            out["state"] = "failed" if job_status in _QE_COMPLETE else "progressing"
            if job_status in _QE_COMPLETE:
                out["problems"].append(
                    f"status {job_status!r} but no new non-empty file in {rec['target_dir']!r}"
                )
        else:
            out["state"] = state
            out["problems"].extend(verdict.get("problems", []))
            out["file"] = verdict.get("file")
            out["duration"] = verdict.get("duration")
    elif rec.get("target_dir") and rec.get("started_at") is not None:
        out["state"] = (
            "progressing" if now - rec.get("changed_at", now) < stall_seconds else "stalled"
        )
        out["note"] = (
            "the status is Inactive and no file has appeared yet; Quick Export is untracked"
        )
    else:
        out["state"] = "idle"
    return out


def _qe_status(project) -> dict | None:
    if not api_has(project, "GetRenderWithQuickExportStatus"):
        return None
    return project.GetRenderWithQuickExportStatus()


@mcp.tool
@safe_resolve_call
def cutmaster_quick_export(
    preset: str,
    target_dir: str,
    custom_name: str = "",
    video_quality: int = 0,
    allow_upload: bool = False,
    wait_seconds: float = 30.0,
    timeline: str = "",
) -> str:
    """Quick Export (YouTube, Vimeo style presets) of a timeline, with the file checked.

    Starts Resolve's Quick Export (non-blocking since 21.1.1) and waits up to ``wait_seconds``;
    the answer is the new file in ``target_dir`` (ffprobe: video stream, duration against the
    timeline), not the status, which Resolve leaves at Inactive while it writes. Upload is
    forced off unless ``allow_upload``. Only one Quick Export can run. When time runs out first
    the result says ``next: cutmaster_quick_export_status``. Presets: cutmaster_get_quick_export_presets.

    Args:
        preset: A name from cutmaster_get_quick_export_presets.
        target_dir: Output folder (created if missing).
        custom_name: Output file name without extension (default Resolve's own).
        video_quality: 0 = automatic, or a bit rate.
        allow_upload: Let the preset upload (default off).
        wait_seconds: How long to wait in this call (0 to 600).
        timeline: Timeline name or unique id (default the current one).
    """
    from ..utils import jobwait

    resolve, project, _ = _boilerplate()
    if not api_has(project, "RenderWithQuickExport"):
        raise ResolveVersionTooOld(
            "RenderWithQuickExport() is missing on this Resolve build.", floor=None
        )
    presets = [str(p) for p in (project.GetQuickExportRenderPresets() or [])]
    if preset not in presets:
        raise AddressNotFound(
            f"Quick Export preset {preset!r} not found. Available: {', '.join(presets) or 'none'}.",
            unresolved=[preset],
        )
    wait = min(max(float(wait_seconds), 0.0), WAIT_SECONDS_MAX)
    folder, note = _check_target_dir(target_dir, create_dir=True)
    status = _qe_status(project)
    if isinstance(status, dict) and status.get("JobStatus") in _QE_ACTIVE:
        raise ResolveBusy(
            f"A Quick Export is already running (status {status.get('JobStatus')!r}).",
            remediation="Follow it with cutmaster_quick_export_status.",
        )
    _refuse_if_rendering(project)
    t0 = _CLOCK()
    settings: dict[str, Any] = {
        "TargetDir": folder,
        "VideoQuality": int(video_quality),
        "EnableUpload": bool(allow_upload),
    }
    if custom_name:
        settings["CustomName"] = custom_name
    with restoring_timeline(project, timeline or None) as tl, restoring_page(resolve):
        if not tl:
            raise TimelineNotFound("No current timeline to export.")
        fps = addressing.timeline_frame_rate(tl)
        frames = (tl.GetEndFrame() or 0) - (tl.GetStartFrame() or 0)
        _QE.clear()
        _QE.update(
            target_dir=folder,
            custom_name=custom_name,
            before=_list_files(folder),
            started_at=t0,
            changed_at=t0,
            expected_duration=(frames / fps) if fps and frames > 0 else None,
            timeline=tl.GetName(),
            polls=0,
            sig=None,
        )
        started = jobwait.run_and_wait(
            lambda: project.RenderWithQuickExport(preset, settings),
            "quick_export",
            timeout=wait,
            poll=1.0,
            project=project,
            upload=allow_upload,
        )
    if started["state"] in ("not-started", "abandoned"):
        _QE.clear()
        raise ResolveError(
            f"Quick Export did not start: {started.get('error') or started.get('note')}",
            code="QUICK_EXPORT_NOT_STARTED",
            category="not_applied",
        )
    if started["state"] == "busy":
        _QE.clear()
        raise ResolveBusy(started.get("note") or "another Quick Export is active")
    verdict = _poll_quick_export(project, wait, t0, STALL_DEFAULT)
    verdict.update(
        {
            "preset": preset,
            "target_dir": folder,
            "timeline": _QE.get("timeline"),
            "start_returned": started.get("raw"),
            "status_tracking": started["state"],
            "uploads_allowed": bool(allow_upload),
        }
    )
    if note:
        verdict["redirect"] = note
    if verdict["state"] in ("progressing", "stalled"):
        verdict["next"] = "cutmaster_quick_export_status"
    if verdict["state"] == "completed":
        verdict["status_agrees_with_file"] = verdict.get("job_status") in (None, "Inactive") or (
            verdict.get("job_status") in _QE_COMPLETE
        )
    return json.dumps(verdict, indent=2, default=str)


def _poll_quick_export(project, wait_seconds: float, t0: float, stall_seconds: float) -> dict:
    """Judge the recorded Quick Export, polling until it ends or ``wait_seconds`` since ``t0``."""
    while True:
        verdict = _qe_judge(_qe_status(project), _QE, now=_CLOCK(), stall_seconds=stall_seconds)
        if verdict["state"] in ("completed", "failed", "stalled", "idle"):
            return verdict
        if _CLOCK() - t0 >= wait_seconds:
            return verdict
        with resolve_gate.released():
            _SLEEP(min(POLL_SECONDS, max(0.05, wait_seconds - (_CLOCK() - t0))))


@mcp.tool
@safe_resolve_call
def cutmaster_quick_export_status(wait_seconds: float = 0.0, stall_seconds: float = 120.0) -> str:
    """Follow a Quick Export started by cutmaster_quick_export (or in Resolve's own UI).

    Reads ``GetRenderWithQuickExportStatus`` (Resolve 21.1.1+) and the export folder recorded when
    the export started. ``state`` is progressing, stalled, completed, failed or idle; a
    ``Render Complete`` status without a new non-empty file is failed. With no export recorded
    (a fresh process, an export started in the UI) only the status is returned and no folder is
    checked.

    Args:
        wait_seconds: Poll inside the call for up to this long (max 30).
        stall_seconds: No change for this long is stalled (default 120).
    """
    from ..errors import _requires_method

    _, project, _ = _boilerplate()
    _requires_method(project, "GetRenderWithQuickExportStatus", "21.1.1")
    wait = min(max(float(wait_seconds), 0.0), 30.0)
    recorded = bool(_QE.get("target_dir"))
    rec = _QE if recorded else {}
    t0 = _CLOCK()
    verdict = _poll_quick_export_rec(project, rec, wait, t0, max(float(stall_seconds), 10.0))
    if recorded:
        verdict.update(target_dir=rec["target_dir"], timeline=rec.get("timeline"))
    else:
        verdict["note"] = (
            verdict.get("note") or "no export folder is recorded, so no file was checked"
        )
    if verdict["state"] in ("progressing", "stalled"):
        verdict["next"] = "call again"
    return json.dumps(verdict, indent=2, default=str)


def _poll_quick_export_rec(project, rec: dict, wait: float, t0: float, stall: float) -> dict:
    while True:
        verdict = _qe_judge(_qe_status(project), rec, now=_CLOCK(), stall_seconds=stall)
        if verdict["state"] in ("completed", "failed", "stalled", "idle") or (
            _CLOCK() - t0 >= wait
        ):
            return verdict
        with resolve_gate.released():
            _SLEEP(min(POLL_SECONDS, max(0.05, wait - (_CLOCK() - t0))))
