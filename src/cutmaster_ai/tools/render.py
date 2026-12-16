"""Render tools — queue, presets, formats, codecs, and render control.

Notes shared by every tool here:

* Several render calls (``GetCurrentRenderMode``, ``SetCurrentRenderMode``,
  ``SetCurrentRenderFormatAndCodec``, ``SetRenderSettings``, ``AddRenderJob``,
  ``StartRendering``) switch Resolve to the Deliver page.  Tools that make them
  run under ``context.restoring_page`` so the user's page comes back (L1-R-029).
* Job ids are the ``JobId`` strings from ``GetRenderJobList()``.  The index forms
  were removed in 21.1.1, so a digit-only id is refused with that explanation.
* ``JobStatus`` is a localised display string.  Nothing here compares it; the
  normalised ``state`` comes from ``CompletionPercentage`` and ``Error`` only.

Portions (``_match_by_label_or_id`` and the format/codec id normalisation) are
ported from upstream ``src/utils/render_ids.py``, and ``RenderWatch`` from
``src/utils/render_progress.py``, MIT licence, Copyright (c) samuelgursky and
contributors.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from typing import Any

from ..config import mcp
from ..context import restoring_page
from ..errors import (
    AddressNotFound,
    InvalidAddress,
    OutputPathRefused,
    RenderError,
    ResolveBusy,
    ResolveError,
    TimelineNotFound,
    WriteNotApplied,
    _requires_method,
    api_has,
    safe_resolve_call,
)
from ..resolve import _boilerplate, _ser, build_at_least, resolve_safe_dir_ex
from ..safety.destructive import register_destructive
from ..utils import paths as _paths
from ..utils import proc as _proc

register_destructive("cutmaster_delete_render_preset", rating="medium")
register_destructive("cutmaster_update_render_preset", rating="medium")

# ---------------------------------------------------------------------------
# Job helpers
# ---------------------------------------------------------------------------


def _job_state(status: Any) -> str:
    """``failed`` / ``completed`` / ``rendering`` / ``queued`` from a job status dict.

    Derived only from ``Error`` and ``CompletionPercentage``: ``JobStatus`` is a
    display string in the user's language and is never compared.  A cancelled or
    remotely queued job is expected to show no error and no progress, so it
    reads ``queued``; the raw ``JobStatus`` stays in the dict for the caller.
    """
    if not isinstance(status, dict):
        return "queued"
    if status.get("Error"):
        return "failed"
    try:
        pct = float(status.get("CompletionPercentage") or 0)
    except (TypeError, ValueError):
        pct = 0.0
    if pct >= 100:
        return "completed"
    if pct >= 1:
        return "rendering"
    return "queued"


def _check_job_id(job_id: Any) -> str:
    if not isinstance(job_id, str) or not job_id.strip():
        raise ValueError("job_id must be the JobId string from cutmaster_get_render_jobs.")
    if job_id.strip().isdigit():
        raise ValueError(
            f"job id {job_id!r} looks like a queue index. Index forms were removed in "
            "Resolve 21.1.1; pass the JobId string from cutmaster_get_render_jobs."
        )
    return job_id


def _job_list(project) -> list[dict]:
    return [j for j in (project.GetRenderJobList() or []) if isinstance(j, dict)]


def _job_entry(project, job_id: str) -> dict | None:
    for job in _job_list(project):
        if job.get("JobId") == job_id:
            return job
    return None


def _timeline_has_audio(project, name: str) -> bool | None:
    """True when the named timeline has an item on an audio track; None when unreadable."""
    try:
        for i in range(1, int(project.GetTimelineCount() or 0) + 1):
            tl = project.GetTimelineByIndex(i)
            if tl and tl.GetName() == name:
                n = int(tl.GetTrackCount("audio") or 0)
                return any(tl.GetItemListInTrack("audio", t) for t in range(1, n + 1))
    except Exception:
        return None
    return None


def _unrenderable_reason(entry: dict | None, project=None) -> str | None:
    """Why a queued job entry can never render, or ``None``.

    Measured on 21.2.1.7: a job that asks for video in the audio-only ``Wave`` format
    (``IsExportVideo`` True, what an ``Audio Only`` preset followed by ``ExportVideo=True``
    queues) and a job that exports no video in a video format (``IsExportVideo`` False with an
    empty ``OutputFilename``) both start, never reach 0%, leave ``IsRenderingInProgress`` True and
    block every later job until Resolve is restarted.  A job like that must not be started.
    With ``project``, an audio-only job of a timeline with no audio items is refused too
    (measured 2026-12-15 on ``T1`` and ``L5-C``: it sits at "Ready for background render" and
    every later job stalls until a relaunch).
    """
    if not isinstance(entry, dict):
        return None
    export_video = entry.get("IsExportVideo")
    if export_video is True and str(entry.get("VideoFormat") or "").lower() == "wave":
        return (
            "the job exports video in the audio-only Wave format (an 'Audio Only' preset followed "
            "by ExportVideo=True); Resolve starts it, never renders it and blocks the render "
            "queue until it is restarted. Set ExportVideo=False, or load a video preset or "
            "format first"
        )
    if export_video is False and not entry.get("OutputFilename"):
        return (
            "the job exports no video in a video format and has no output file name; Resolve "
            "starts it, never renders it and blocks the render queue until it is restarted. "
            "Load the 'Audio Only' preset (Wave) for an audio-only render"
        )
    if (
        export_video is False
        and project is not None
        and entry.get("TimelineName")
        and _timeline_has_audio(project, entry["TimelineName"]) is False
    ):
        return (
            "the job exports audio only but its timeline has no audio items; Resolve never "
            "renders it and blocks the render queue until it is restarted"
        )
    return None


def _same_dir(a: Any, b: Any) -> bool:
    if not a or not b:
        return False
    return os.path.normpath(str(a)) == os.path.normpath(str(b))


def _stop_render_and_wait(
    project,
    timeout: float = 8.0,
    interval: float = 0.25,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> bool:
    """``StopRendering()`` then poll ``IsRenderingInProgress()`` until it clears.

    ``StopRendering`` returns nothing and a hung render ignores it, so the flag
    is the only evidence.  Returns True when the flag cleared inside ``timeout``.
    The flag can also stay True behind a modal dialog; a render that is slow
    and one that is hung differ by whether percentage or output file change
    (``cutmaster_check_render_progress``).
    """
    if not project.IsRenderingInProgress():
        return True
    project.StopRendering()
    deadline = clock() + timeout
    while True:
        if not project.IsRenderingInProgress():
            return True
        if clock() >= deadline:
            return False
        sleep(interval)


# ---------------------------------------------------------------------------
# Render formats & codecs
# ---------------------------------------------------------------------------


def _match_by_label_or_id(mapping: dict, value: str) -> str | None:
    """Case-insensitive match of ``value`` against either side of a ``{label: id}`` map."""
    needle = value.lower()
    for label, identifier in mapping.items():
        label_text, id_text = str(label), str(identifier)
        if label_text.lower() == needle:
            return id_text or value
        if id_text.lower() == needle:
            return id_text
    return None


def _render_format_id(project, name: str) -> str:
    """Format display name or id to the id Resolve's setters want.

    ``GetRenderFormats()`` is ``{display: id}``.  Normalises; an unknown value
    passes through unchanged for Resolve to reject.
    """
    formats = project.GetRenderFormats() or {}
    if not isinstance(name, str) or not name or not isinstance(formats, dict):
        return name
    if name in formats:
        return formats.get(name) or name
    if name in formats.values():
        return name
    return _match_by_label_or_id(formats, name) or name


def _render_codec_id(project, format_id: str, name: str) -> str:
    """Codec description or id to the id Resolve's setters want (``GetRenderCodecs(format_id)``)."""
    codecs = project.GetRenderCodecs(format_id) or {}
    if not isinstance(name, str) or not name or not isinstance(codecs, dict):
        return name
    if name in codecs:
        return codecs.get(name) or name
    if name in codecs.values():
        return name
    return _match_by_label_or_id(codecs, name) or name


def _format_pair(project) -> tuple[str, str] | None:
    """``(format, codec)`` from ``GetCurrentRenderFormatAndCodec()``, or ``None`` without a readback."""
    if not api_has(project, "GetCurrentRenderFormatAndCodec"):
        return None
    now = project.GetCurrentRenderFormatAndCodec() or {}
    return str(now.get("format", "")), str(now.get("codec", ""))


def load_render_preset_checked(project, name: str) -> dict:
    """``LoadRenderPreset(name)`` with the format and codec read back.

    Measured on 21.2.1.7 (2026-12-15): loading the preset that was loaded last returns True and
    changes nothing, even after a script has pinned another format since (``Audio Only`` right
    after ``SetCurrentRenderFormatAndCodec('mp4', 'H264')`` left mp4/H264, and a job queued from
    it was an MP4 job named 'Audio Only'); any other preset in between makes the load take.  When
    the pair reads the same after the load as before it, a different preset is loaded and the
    target loaded again.  Returns ``{format, codec, reloaded_through}``.
    """
    before = _format_pair(project)
    if not project.LoadRenderPreset(name):
        raise WriteNotApplied(f"LoadRenderPreset({name!r}) returned False.")
    after = _format_pair(project)
    through = None
    if before is not None and after == before:
        through = next((str(p) for p in (project.GetRenderPresetList() or []) if p != name), None)
        if through and project.LoadRenderPreset(through):
            if not project.LoadRenderPreset(name):
                raise WriteNotApplied(f"LoadRenderPreset({name!r}) returned False.")
            after = _format_pair(project)
        else:
            through = None
    fmt, codec = after if after is not None else (None, None)
    return {"format": fmt, "codec": codec, "reloaded_through": through}


def _apply_format_codec(project, format_name: str, codec: str) -> dict:
    """Resolve both ids, call ``SetCurrentRenderFormatAndCodec`` and read the pair back.

    Raises ``InvalidAddress`` listing the valid codec ids when Resolve rejects the
    pair, and ``WriteNotApplied`` when it accepts and the readback differs (the
    format/codec matrix is not a capability contract).
    """
    fmt_id = _render_format_id(project, format_name)
    codec_id = _render_codec_id(project, fmt_id, codec)
    if not project.SetCurrentRenderFormatAndCodec(fmt_id, codec_id):
        valid = sorted({str(v) for v in (project.GetRenderCodecs(fmt_id) or {}).values()})
        formats = sorted({str(v) for v in (project.GetRenderFormats() or {}).values()})
        if valid:
            hint = f"valid codec ids for format {fmt_id!r}: {', '.join(valid)}"
        elif fmt_id in formats:
            hint = f"format {fmt_id!r} exposes no codec list; try another codec id"
        else:
            hint = f"unknown format {fmt_id!r}; valid format ids: {', '.join(formats)}"
        raise InvalidAddress(
            f"Resolve rejected render format/codec {fmt_id}/{codec_id} "
            f"(requested {format_name!r}/{codec!r}); {hint}.",
            remediation="Call cutmaster_get_render_formats and cutmaster_get_render_codecs.",
        )
    now = project.GetCurrentRenderFormatAndCodec() or {}
    got_fmt, got_codec = str(now.get("format", "")), str(now.get("codec", ""))
    verified: bool | None = None
    if got_fmt or got_codec:
        verified = got_fmt.lower() == fmt_id.lower() and got_codec.lower() == codec_id.lower()
        if not verified:
            raise WriteNotApplied(
                f"SetCurrentRenderFormatAndCodec({fmt_id!r}, {codec_id!r}) returned True but "
                f"Resolve now reports {got_fmt!r}/{got_codec!r}."
            )
    return {"format": got_fmt or fmt_id, "codec": got_codec or codec_id, "verified": verified}


@mcp.tool
@safe_resolve_call
def cutmaster_get_render_formats() -> str:
    """List all available render formats (``{display name: format id}``)."""
    _, project, _ = _boilerplate()
    formats = project.GetRenderFormats() or {}
    return json.dumps(_ser(formats), indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_get_render_codecs(format_name: str) -> str:
    """List available codecs for a render format (``{description: codec id}``).

    Args:
        format_name: Format display name or id (e.g. 'MP4', 'mp4', 'QuickTime', 'mov').
            Some formats expose no codec list.
    """
    _, project, _ = _boilerplate()
    codecs = project.GetRenderCodecs(_render_format_id(project, format_name)) or {}
    return json.dumps(_ser(codecs), indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_get_render_resolutions(format_name: str, codec: str) -> str:
    """List available resolutions for a format/codec combination.

    Args:
        format_name: Format display name or id.
        codec: Codec description or id.
    """
    _, project, _ = _boilerplate()
    fmt_id = _render_format_id(project, format_name)
    resolutions = project.GetRenderResolutions(fmt_id, _render_codec_id(project, fmt_id, codec))
    return json.dumps(_ser(resolutions or []), indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_set_render_format_and_codec(format_name: str, codec: str) -> str:
    """Set the current render format and codec, then read the pair back.

    Both arguments accept a display name or an id, in any case: Resolve's
    setter needs the ids (``("mov", "ProRes422HQ")`` works, ``("mov", "Apple ProRes
    422 HQ")`` does not), so they are resolved from ``GetRenderFormats`` and
    ``GetRenderCodecs`` first.  On a rejected pair the error lists the valid
    codec ids.  The user's Deliver/Edit page is restored.

    Args:
        format_name: Format display name or id (e.g. 'mp4', 'mov', 'mxf').
        codec: Codec description or id (e.g. 'H264', 'H265', 'ProRes422HQ').
    """
    resolve, project, _ = _boilerplate()
    with restoring_page(resolve):
        result = _apply_format_codec(project, format_name, codec)
    return json.dumps(result, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_get_render_format_and_codec() -> str:
    """Get the current render format and codec."""
    _, project, _ = _boilerplate()
    info = project.GetCurrentRenderFormatAndCodec() or {}
    return json.dumps(_ser(info), indent=2)


# ---------------------------------------------------------------------------
# Render settings
# ---------------------------------------------------------------------------

#: The 36 ``RenderSettings`` keys of the 21.2.1 stub, ordered so that a key a
#: later one depends on is written first (SelectAllFrames before the marks,
#: ExportAlpha before AlphaMode, UseFullExtents before AddFrameHandles).
RENDER_SETTING_KEYS = (
    "SelectAllFrames",
    "MarkIn",
    "MarkOut",
    "TargetDir",
    "CustomName",
    "UseUniqueFilenames",
    "UniqueFilenameStyle",
    "ExportVideo",
    "ExportAudio",
    "FormatWidth",
    "FormatHeight",
    "FrameRate",
    "PixelAspectRatio",
    "VideoQuality",
    "AudioFormat",
    "AudioCodec",
    "AudioBitDepth",
    "AudioSampleRate",
    "ColorSpaceTag",
    "GammaTag",
    "ExportAlpha",
    "AlphaMode",
    "EncodingProfile",
    "MultiPassEncode",
    "NetworkOptimization",
    "ClipStartFrame",
    "TimelineStartTimecode",
    "ReplaceExistingFilesInPlace",
    "ExportSubtitle",
    "SubtitleFormat",
    "UseFullExtents",
    "AddFrameHandles",
    "DataBurnIn",
    "RenderAtSourceResolution",
    "DisableSizingAndBlankingOutput",
    "FlatPass",
)

_BOOL_KEYS = frozenset(
    {
        "SelectAllFrames",
        "UseUniqueFilenames",
        "ExportVideo",
        "ExportAudio",
        "ExportAlpha",
        "MultiPassEncode",
        "NetworkOptimization",
        "ReplaceExistingFilesInPlace",
        "ExportSubtitle",
        "UseFullExtents",
        "DataBurnIn",
        "RenderAtSourceResolution",
        "DisableSizingAndBlankingOutput",
    }
)
_INT_KEYS = frozenset(
    {
        "MarkIn",
        "MarkOut",
        "UniqueFilenameStyle",
        "FormatWidth",
        "FormatHeight",
        "AudioBitDepth",
        "AudioSampleRate",
        "AlphaMode",
        "ClipStartFrame",
        "AddFrameHandles",
    }
)
_STR_KEYS = frozenset(
    {
        "TargetDir",
        "CustomName",
        "PixelAspectRatio",
        "AudioFormat",
        "AudioCodec",
        "ColorSpaceTag",
        "GammaTag",
        "EncodingProfile",
        "TimelineStartTimecode",
        "SubtitleFormat",
    }
)

#: Keys the stub's ``RenderJobInfo`` does not list: they cannot be read back from a queued job.
NOT_READABLE_KEYS = (
    "SelectAllFrames",
    "VideoQuality",
    "UseUniqueFilenames",
    "UniqueFilenameStyle",
    "ColorSpaceTag",
    "GammaTag",
    "ExportSubtitle",
    "SubtitleFormat",
    "UseFullExtents",
    "AddFrameHandles",
    "DataBurnIn",
    "AudioFormat",
)

#: Job-entry names that differ from the setting that produced them.
_ENTRY_NAME = {"ExportVideo": "IsExportVideo", "ExportAudio": "IsExportAudio"}

#: Setting -> (lowest Resolve build, source of the floor).
_KEY_FLOORS = {
    "ExportSubtitle": ("20.2", "changelog 20.2; reports of it being inert come from 19.1.3.7"),
    "SubtitleFormat": ("20.2", "changelog 20.2; reports of it being inert come from 19.1.3.7"),
    "UseFullExtents": ("21.0.4", "changelog 21.0.4"),
    "AddFrameHandles": ("21.0.4", "changelog 21.0.4"),
    "DataBurnIn": ("21.0.4", "changelog 21.0.4"),
    "RenderAtSourceResolution": ("21.2.1", "changelog 21.2.1"),
    "DisableSizingAndBlankingOutput": ("21.2.1", "changelog 21.2.1"),
    "FlatPass": ("21.2.1", "changelog 21.2.1"),
    "UseUniqueFilenames": (
        "21.1",
        "reported to need 21.1; Blackmagic's changelog does not date it",
    ),
    "AudioFormat": ("21.1", "reported to need 21.1; Blackmagic's changelog does not date it"),
}

_FLAT_PASS_NAMES = {
    "off": "FLAT_PASS_OFF",
    "with_clip_settings": "FLAT_PASS_WITH_CLIP_SETTINGS",
    "always_on": "FLAT_PASS_ALWAYS_ON",
}
_SUBTITLE_FORMATS = ("BurnIn", "EmbeddedCaptions", "SeparateFile")
_VIDEO_QUALITY_NAMES = ("Least", "Low", "Medium", "High", "Best")
_PIXEL_ASPECTS = ("square", "cinemascope", "16_9", "4_3")

#: Settings Resolve resets to the timeline's values when the page leaves Deliver (21.2.1.7).
_PAGE_VOLATILE_KEYS = ("FormatWidth", "FormatHeight", "FrameRate", "AudioBitDepth")


def _to_bool(key: str, value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off"):
            return False
    raise ValueError(f"{key} must be true or false, got {value!r}.")


def _to_int(key: str, value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a whole number, got {value!r}.")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value == int(value):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            try:
                as_float = float(value.strip())
            except ValueError:
                as_float = None
            if as_float is not None and as_float == int(as_float):
                return int(as_float)
    raise ValueError(f"{key} must be a whole number, got {value!r}.")


def _coerce_render_value(key: str, value: Any) -> Any:
    if key in _BOOL_KEYS:
        return _to_bool(key, value)
    if key in _INT_KEYS:
        return _to_int(key, value)
    if key == "FrameRate":
        if isinstance(value, bool):
            raise ValueError(f"FrameRate must be a number, got {value!r}.")
        try:
            return float(value)
        except (TypeError, ValueError):
            raise ValueError(f"FrameRate must be a number, got {value!r}.") from None
    if key == "VideoQuality":
        if isinstance(value, str) and value.strip().lower() in {
            q.lower() for q in _VIDEO_QUALITY_NAMES
        }:
            return next(q for q in _VIDEO_QUALITY_NAMES if q.lower() == value.strip().lower())
        number = _to_int(key, value)
        if number < 0:
            raise ValueError(
                "VideoQuality must be 0 (automatic), a positive bit rate, or one of "
                f"{', '.join(_VIDEO_QUALITY_NAMES)}."
            )
        return number
    if key == "FlatPass":
        return value  # resolved against the live constants by the caller
    if key in _STR_KEYS:
        if not isinstance(value, str):
            raise ValueError(f"{key} must be text, got {value!r}.")
        return value
    return value


def _validate_enums(coerced: dict) -> None:
    style = coerced.get("UniqueFilenameStyle")
    if style is not None and style not in (0, 1):
        raise ValueError("UniqueFilenameStyle must be 0 or 1.")
    alpha = coerced.get("AlphaMode")
    if alpha is not None and alpha not in (0, 1):
        raise ValueError("AlphaMode must be 0 or 1.")
    sub = coerced.get("SubtitleFormat")
    if sub is not None and sub not in _SUBTITLE_FORMATS:
        raise ValueError(f"SubtitleFormat must be one of {', '.join(_SUBTITLE_FORMATS)}.")
    pa = coerced.get("PixelAspectRatio")
    if pa is not None and pa not in _PIXEL_ASPECTS:
        raise ValueError(f"PixelAspectRatio must be one of {', '.join(_PIXEL_ASPECTS)}.")


def _resolve_flat_pass(resolve, value: Any) -> Any:
    """Map ``off`` / ``with_clip_settings`` / ``always_on`` (or the constant's name) to the live constant."""
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    name = _FLAT_PASS_NAMES.get(str(value).strip().lower(), str(value).strip())
    constant = getattr(resolve, name, None)
    if constant is None:
        raise ValueError(
            f"FlatPass {value!r} is not a constant on this Resolve build "
            f"({', '.join(_FLAT_PASS_NAMES)} or FLAT_PASS_*)."
        )
    return constant


def _check_target_dir(raw: str, create_dir: bool) -> tuple[str, str | None]:
    """Existing (or created) output folder, after the Resolve-safe redirect."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("TargetDir must not be empty.")
    path, note = resolve_safe_dir_ex(os.path.expanduser(raw))
    if not os.path.isdir(path):
        if not create_dir:
            raise ValueError(
                f"TargetDir {path!r} does not exist. Create it, or pass create_dir=True."
            )
        os.makedirs(path, exist_ok=True)
    return path, note


#: The last output folder this process set through ``SetRenderSettings`` (``TargetDir`` cannot be
#: read back without queuing a job, so this is how a later call knows the project has one).
_last_target_dir: str | None = None


def _remember_target_dir(path: str) -> None:
    global _last_target_dir
    _last_target_dir = path


def _known_target_dir(project) -> str | None:
    """An existing output folder the project is known to hold: the newest queued job's
    ``TargetDir``, else the last one this process set (when it still exists)."""
    for job in reversed(_job_list(project)):
        target = job.get("TargetDir")
        if target and os.path.isdir(str(target)):
            return str(target)
    if _last_target_dir and os.path.isdir(_last_target_dir):
        return _last_target_dir
    return None


def _guard_target_dir(
    project, target_dir: str = "", create_dir: bool = False
) -> tuple[str | None, list[str]]:
    """The output folder to queue into, or ``None`` when no valid one is known.

    ``AddRenderJob`` with no valid output folder does not return ``''`` on 21.2.1.7: Resolve
    opens a modal "Render Path Inaccessible" dialog and the scripting call (and every call
    after it) blocks until a person clicks OK.  So a job is queued only after a folder the
    caller named (set here, and created when ``create_dir``) or one a queued job already
    holds is confirmed to exist.
    """
    warnings: list[str] = []
    if target_dir:
        path, note = _check_target_dir(target_dir, create_dir)
        if note:
            warnings.append(note)
        if not project.SetRenderSettings({"TargetDir": path}):
            raise WriteNotApplied(f"SetRenderSettings({{'TargetDir': {path!r}}}) was refused.")
        _remember_target_dir(path)
        return path, warnings
    return _known_target_dir(project), warnings


_NO_TARGET_DIR = (
    "no output folder is known for this project, and AddRenderJob without one opens a modal "
    "'Render Path Inaccessible' dialog that blocks Resolve until it is dismissed. Pass target_dir "
    "(an existing folder, or create_dir=True)."
)


def _queue_readback(project, target_dir: str | None = None) -> tuple[dict | None, list[str]]:
    """Queue a job, read its entry from ``GetRenderJobList()``, delete it again.

    ``Project.GetRenderSettings`` does not exist on any build; the queued job
    entry is the only readback of render settings.  Returns ``(entry_or_None,
    warnings)``; ``None`` when no valid output folder is known (``target_dir`` or a queued
    job's folder, see ``_guard_target_dir``: nothing is queued then, because Resolve would
    block on a modal dialog) or the job was not listed.  The job is deleted in a ``finally``
    and checked.
    """
    warnings: list[str] = []
    if not (target_dir and os.path.isdir(target_dir)) and _known_target_dir(project) is None:
        warnings.append("readback skipped: " + _NO_TARGET_DIR)
        return None, warnings
    job_id = project.AddRenderJob()
    if not job_id:
        return None, warnings
    entry: dict | None = None
    try:
        entry = _job_entry(project, job_id)
    finally:
        removed = project.DeleteRenderJob(job_id)
        if not removed and _job_entry(project, job_id) is not None:
            warnings.append(
                f"readback job {job_id} could not be deleted; remove it with "
                "cutmaster_delete_render_job."
            )
    return entry, warnings


def _render_mode(project) -> Any:
    return project.GetCurrentRenderMode() if api_has(project, "GetCurrentRenderMode") else None


@mcp.tool
@safe_resolve_call
def cutmaster_get_render_settings(target_dir: str = "", create_dir: bool = False) -> str:
    """Get the current render settings by reading them back from a queued job.

    ``Project.GetRenderSettings`` does not exist, so this adds a render job,
    reads its entry from ``GetRenderJobList()`` and deletes it again (the queue
    is left as it was).  Returns ``{source: "queue_readback", job: {...},
    format, codec, render_mode, not_readable, notes}``.

    ``AddRenderJob`` with no valid output folder blocks Resolve behind a modal
    "Render Path Inaccessible" dialog (measured on 21.2.1.7), so the job is queued
    only when an output folder is known: ``target_dir`` (set first, created with
    ``create_dir``) or the folder of a job already in the queue.  Otherwise only
    format, codec and mode are returned, with a ``reason``.

    Limits: ``CustomName`` cannot be read back or cleared, ``TargetDir`` cannot
    be cleared once set, and the keys in ``not_readable`` are not part of the
    job entry at all.  The user's page is restored.

    Args:
        target_dir: Output folder to set before reading back (optional).
        create_dir: Create ``target_dir`` when it does not exist.
    """
    resolve, project, _ = _boilerplate()
    with restoring_page(resolve):
        folder, guard_warnings = _guard_target_dir(project, target_dir, create_dir)
        entry, warnings = _queue_readback(project, folder)
        fc = project.GetCurrentRenderFormatAndCodec() or {}
        mode = _render_mode(project)
    result: dict[str, Any] = {
        "source": "queue_readback",
        "format": fc.get("format"),
        "codec": fc.get("codec"),
        "render_mode": mode,
        "notes": [
            "CustomName cannot be read back or cleared; TargetDir cannot be cleared once set.",
            *guard_warnings,
            *warnings,
        ],
    }
    if entry is None:
        result["job"] = None
        result["reason"] = (
            "No job entry was read back: " + _NO_TARGET_DIR
            if folder is None
            else "the queued job was not listed by GetRenderJobList()."
        )
    else:
        result["job"] = _ser(entry)
        result["not_readable"] = [k for k in NOT_READABLE_KEYS if k not in entry]
    return json.dumps(result, indent=2)


def _apply_render_settings(
    resolve,
    project,
    settings: Any,
    *,
    create_dir: bool = False,
    from_preset: str | None = None,
    marks_relative_to_timeline_start: bool = False,
    pinned: bool = False,
    verify: bool = False,
    same_page_session: bool = False,
) -> dict:
    """Validate, convert and apply render settings one key per call (L1-R-023).

    Returns ``{ok, applied, ignored_settings, refused, warnings[, readback]}``.
    Raises ``ValueError`` for an invalid argument before anything is written.
    ``pinned`` says the caller already loaded a preset or set format and codec
    (suppresses the unpinned-``ExportVideo`` warning); ``same_page_session`` says the caller
    queues the job before the page is restored (suppresses the page-volatile-keys warning).
    """
    if isinstance(settings, str):
        try:
            settings = json.loads(settings)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"settings is not valid JSON ({exc}). Pass an object such as "
                '{"TargetDir": "/path", "CustomName": "name"}.'
            ) from None
    if not isinstance(settings, dict):
        raise ValueError(
            f"settings must be an object of render settings, got {type(settings).__name__}."
        )

    warnings: list[str] = []
    ignored: list[str] = []
    wanted: dict[str, Any] = {}
    for key, value in settings.items():
        if key in ("IsExportVideo", "IsExportAudio"):
            ignored.append(key)
            warnings.append(
                f"{key} is a job-entry key, not a setting; use "
                f"{key.replace('IsExport', 'Export')} to turn it on or off."
            )
        elif key in RENDER_SETTING_KEYS:
            wanted[key] = value
        else:
            ignored.append(key)

    coerced: dict[str, Any] = {k: _coerce_render_value(k, v) for k, v in wanted.items()}
    _validate_enums(coerced)

    if "CustomName" in coerced and not coerced["CustomName"].strip():
        raise ValueError(
            "CustomName must not be empty (an empty name makes Resolve reject the call)."
        )
    if "FlatPass" in coerced:
        coerced["FlatPass"] = _resolve_flat_pass(resolve, coerced["FlatPass"])
    if "TargetDir" in coerced:
        coerced["TargetDir"], note = _check_target_dir(coerced["TargetDir"], create_dir)
        if note:
            warnings.append(note)

    if from_preset is not None:
        presets = project.GetRenderPresetList() or []
        if from_preset not in presets:
            raise ValueError(
                f"render preset {from_preset!r} not found. Available: "
                f"{', '.join(map(str, presets)) or 'none'}."
            )
        pinned = True

    # Marks: absolute record frames; Timeline.GetStartFrame() is the first frame.
    has_marks = "MarkIn" in coerced or "MarkOut" in coerced
    if has_marks:
        tl = project.GetCurrentTimeline()
        if not tl:
            raise TimelineNotFound("No current timeline to convert MarkIn/MarkOut against.")
        start = tl.GetStartFrame() or 0
        if marks_relative_to_timeline_start:
            for k in ("MarkIn", "MarkOut"):
                if k in coerced:
                    coerced[k] += start
        for k in ("MarkIn", "MarkOut"):
            if k in coerced and coerced[k] < start:
                warnings.append(
                    f"{k}={coerced[k]} is below the timeline start frame {start}; "
                    "Resolve clamps it silently."
                )
        if "MarkIn" in coerced and "MarkOut" in coerced and coerced["MarkIn"] > coerced["MarkOut"]:
            raise ValueError("MarkIn must not be after MarkOut.")
        if coerced.get("SelectAllFrames") is True:
            warnings.append("MarkIn/MarkOut are ignored while SelectAllFrames is True.")
        else:
            # Measured on 21.2.1.7: SetRenderSettings({"SelectAllFrames": False}) alone is refused,
            # while writing MarkIn/MarkOut switches the job to that range by itself (and a later
            # SelectAllFrames=True returns it to the full timeline).  So the marks are the switch.
            coerced.pop("SelectAllFrames", None)
    else:
        coerced.setdefault("SelectAllFrames", True)

    # Warnings that need no Resolve call.
    volatile = [k for k in _PAGE_VOLATILE_KEYS if k in coerced]
    if volatile and not same_page_session:
        warnings.append(
            f"{', '.join(volatile)} revert to the timeline's own values when Resolve leaves the "
            "Deliver page (measured on 21.2.1.7; every other render setting survives), and this "
            "tool puts the page back. Queue the job in the same step (cutmaster_quick_deliver "
            "takes resolution) or re-read with cutmaster_get_render_settings before relying on them."
        )
    if coerced.get("ExportVideo") is True and not pinned:
        warnings.append(
            "ExportVideo=True without a pinned format: settings layer on top of whatever preset "
            "is loaded. Pass from_preset, or set format and codec first."
        )
    if "AlphaMode" in coerced and coerced.get("ExportAlpha") is not True:
        warnings.append("AlphaMode only has an effect together with ExportAlpha=True.")
    if "AddFrameHandles" in coerced and coerced.get("UseFullExtents") is True:
        warnings.append("AddFrameHandles is ignored when UseFullExtents is True.")
    if coerced.get("ExportSubtitle") is True:
        warnings.append(
            "ExportSubtitle writes a sidecar file next to the output (inert on 19.x): check the "
            "artifact after the render."
        )
    if "AudioFormat" in coerced:
        warnings.append(
            "AudioFormat takes effect only when ExportVideo is False and takes the extension id "
            "(for example 'wav'), not a display label."
        )
    if "RenderAtSourceResolution" in coerced:
        warnings.append(
            "RenderAtSourceResolution applies to Individual clips render mode with video export only."
        )
    for key in coerced:
        floor = _KEY_FLOORS.get(key)
        if floor and build_at_least(floor[0]) is False:
            warnings.append(f"{key} needs Resolve {floor[0]} or later ({floor[1]}).")

    # Writes.  The preset is loaded first, then one SetRenderSettings call per key.
    if from_preset is not None:
        load_render_preset_checked(project, from_preset)
    applied: dict[str, Any] = {}
    refused: dict[str, Any] = {}
    for key in RENDER_SETTING_KEYS:
        if key not in coerced:
            continue
        if project.SetRenderSettings({key: coerced[key]}):
            applied[key] = coerced[key]
            if key == "TargetDir":
                _remember_target_dir(coerced[key])
        else:
            refused[key] = coerced[key]

    result: dict[str, Any] = {
        "ok": not refused,
        "applied": applied,
        "ignored_settings": ignored,
        "refused": refused,
        "warnings": warnings,
    }
    if refused:
        result["warnings"].append(
            "Resolve refused: " + ", ".join(refused) + ". A payload with one bad key is rejected "
            "whole, so each key was sent alone."
        )
    if verify:
        entry, rb_warnings = _queue_readback(project, applied.get("TargetDir"))
        result["warnings"].extend(rb_warnings)
        if entry is None:
            result["readback"] = None
        else:
            mismatch = {}
            for key, value in applied.items():
                name = _ENTRY_NAME.get(key, key)
                if name in entry and not _loose_same(value, entry[name]):
                    mismatch[key] = {"requested": value, "readback": entry[name]}
            result["readback"] = {
                "mismatch": mismatch,
                "not_readable": [k for k in applied if k in NOT_READABLE_KEYS],
            }
    return result


def _loose_same(requested: Any, readback: Any) -> bool:
    if requested == readback:
        return True
    if isinstance(requested, bool) or isinstance(readback, bool):
        return str(requested).lower() == str(readback).lower()
    if isinstance(requested, str) and isinstance(readback, str):
        return os.path.normpath(requested) == os.path.normpath(readback)
    try:
        return float(requested) == float(readback)
    except (TypeError, ValueError):
        return False


@mcp.tool
@safe_resolve_call
def cutmaster_set_render_settings(
    settings: dict | str,
    create_dir: bool = False,
    from_preset: str = "",
    marks_relative_to_timeline_start: bool = False,
    verify: bool = False,
) -> str:
    """Set render settings, one key per Resolve call, and say which keys were refused.

    Settings layer on top of whatever preset is loaded; pass ``from_preset`` to
    load a named preset first (validated against the preset list).  Unknown keys
    are dropped and listed in ``ignored_settings``.  FormatWidth, FormatHeight,
    FrameRate and AudioBitDepth revert to the timeline's values when the page leaves
    Deliver (measured on 21.2.1.7), so they do not carry into a job queued by a later call.

    Args:
        settings: Object (or JSON string) of settings.  Keys: SelectAllFrames,
            MarkIn, MarkOut, TargetDir, CustomName, UseUniqueFilenames,
            UniqueFilenameStyle (0/1), ExportVideo, ExportAudio, FormatWidth,
            FormatHeight, FrameRate, PixelAspectRatio (square, cinemascope, 16_9,
            4_3), VideoQuality (0, a bit rate, or Least..Best), AudioFormat,
            AudioCodec, AudioBitDepth, AudioSampleRate, ColorSpaceTag, GammaTag,
            ExportAlpha, AlphaMode (0/1), EncodingProfile, MultiPassEncode,
            NetworkOptimization, ClipStartFrame, TimelineStartTimecode,
            ReplaceExistingFilesInPlace, ExportSubtitle, SubtitleFormat
            (BurnIn, EmbeddedCaptions, SeparateFile), UseFullExtents,
            AddFrameHandles, DataBurnIn, RenderAtSourceResolution (21.2.1),
            DisableSizingAndBlankingOutput (21.2.1), FlatPass (off,
            with_clip_settings, always_on; 21.2.1).  ``IsExportVideo`` and
            ``IsExportAudio`` are job-entry names, not settings.
        create_dir: Create TargetDir when it does not exist (otherwise refused).
        from_preset: Render preset to load before the settings.
        marks_relative_to_timeline_start: MarkIn/MarkOut are absolute record frames
            (Resolve clamps below ``Timeline.GetStartFrame()``).  True adds the
            start frame, so a range read from ``GetMarkInOut`` can be passed as is.
            Giving marks selects that range (writing the marks is the switch: a lone
            ``SelectAllFrames=False`` is refused on 21.2.1.7); giving none sets SelectAllFrames True.
        verify: Read the values back from a queued-and-deleted job (see
            cutmaster_get_render_settings).

    Returns ``{ok, applied, ignored_settings, refused, warnings}``.
    """
    resolve, project, _ = _boilerplate()
    with restoring_page(resolve):
        result = _apply_render_settings(
            resolve,
            project,
            settings,
            create_dir=create_dir,
            from_preset=from_preset or None,
            marks_relative_to_timeline_start=marks_relative_to_timeline_start,
            verify=verify,
        )
    if not result["ok"] and not result["applied"]:
        raise WriteNotApplied(
            "Resolve refused every render setting: " + json.dumps(result["refused"]),
            remediation="Check the key names and values; see the warnings: "
            + "; ".join(result["warnings"]),
        )
    return json.dumps(_ser(result), indent=2)


# ---------------------------------------------------------------------------
# Render presets
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_list_render_presets() -> str:
    """List all available render presets."""
    _, project, _ = _boilerplate()
    presets = project.GetRenderPresetList() or []
    if not presets:
        return "No render presets available."
    return "Render presets:\n" + "\n".join(f"  - {p}" for p in presets)


@mcp.tool
@safe_resolve_call
def cutmaster_load_render_preset(name: str) -> str:
    """Load a render preset by name (validated against the preset list) and report the format it set.

    Returns ``{loaded, format, codec, reloaded_through}``. Resolve ignores a load of the preset it
    loaded last (even after a format was pinned since); the tool then loads another preset and
    this one again, and ``reloaded_through`` names it. An audio-only preset reads ``unknown``.

    Args:
        name: Preset name.
    """
    resolve, project, _ = _boilerplate()
    presets = project.GetRenderPresetList() or []
    if name not in presets:
        raise AddressNotFound(
            f"render preset {name!r} not found. Available: "
            f"{', '.join(map(str, presets)) or 'none'}.",
            unresolved=[name],
        )
    with restoring_page(resolve):
        result = load_render_preset_checked(project, name)
    return json.dumps({"loaded": name, **result}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_save_render_preset(name: str) -> str:
    """Save current render settings as a new preset.

    Args:
        name: Name for the new preset.
    """
    resolve, project, _ = _boilerplate()
    if name in (project.GetRenderPresetList() or []):
        raise ResolveError(
            f"a render preset named {name!r} already exists; choose another name.",
            code="PRESET_EXISTS",
            category="refused",
        )
    with restoring_page(resolve):  # SaveAsNewRenderPreset switches to Deliver (21.2.1.7)
        saved = project.SaveAsNewRenderPreset(name)
    if name not in (project.GetRenderPresetList() or []):
        raise WriteNotApplied(
            f"SaveAsNewRenderPreset({name!r}) returned {saved!r} but the name is not in the "
            "preset list (a preset with that name may already exist)."
        )
    return f"Render preset '{name}' saved."


def _confined(path: str) -> str:
    """``confine_output_path`` with this package's typed error."""
    try:
        return _paths.confine_output_path(path)
    except _paths.OutputPathRefused as exc:
        raise OutputPathRefused(str(exc)) from None


@mcp.tool
@safe_resolve_call
def cutmaster_import_render_preset(path: str) -> str:
    """Import a render preset from an ``.xml`` file.

    ``ImportRenderPreset`` also selects the imported preset, so the loaded
    preset changes.  Reads the preset list before and after and reports the new
    names.

    Args:
        path: Path to an existing preset file.
    """
    resolve, project, _ = _boilerplate()
    full = _confined(path)
    if not os.path.isfile(full):
        raise AddressNotFound(f"preset file {full!r} does not exist.", unresolved=[path])
    before = list(project.GetRenderPresetList() or [])
    with restoring_page(resolve):
        result = resolve.ImportRenderPreset(full)
    after = list(project.GetRenderPresetList() or [])
    new = [p for p in after if p not in before]
    if not result and not new:
        raise WriteNotApplied(f"ImportRenderPreset({full!r}) returned False and added no preset.")
    return json.dumps(
        {
            "imported": bool(new),
            "new_presets": new,
            "path": full,
            "note": "Resolve selects the imported preset, so the loaded render preset changed.",
        },
        indent=2,
    )


def _export_to_folder(export: Callable[[str, str], Any], name: str, path: str) -> dict:
    """Run a preset export whose second argument Resolve treats as a folder.

    ``ExportRenderPreset`` and ``ExportBurnInPreset`` write ``<name>.xml`` inside
    the given folder (Blackmagic's stub describes a file path; the folder
    behaviour is upstream's measurement, so the file is checked either way).  A
    path ending in ``.xml`` is reduced to its folder.  Returns ``{exported,
    export_file, message[, requested_path, redirect]}`` or raises.
    """
    treated_as_folder = path.lower().endswith(".xml")
    folder_arg = (os.path.dirname(path) or ".") if treated_as_folder else path
    folder, redirect = resolve_safe_dir_ex(os.path.expanduser(folder_arg))
    folder = _confined(folder)
    os.makedirs(folder, exist_ok=True)
    result = export(name, folder)
    expected = os.path.join(folder, f"{name}.xml")
    if not (os.path.isfile(expected) and os.path.getsize(expected) > 0):
        raise WriteNotApplied(f"the export returned {result!r} but {expected!r} does not exist.")
    out = {
        "exported": True,
        "export_file": expected,
        "message": "The path argument was treated as a folder; Resolve writes <name>.xml inside it.",
    }
    if treated_as_folder:
        out["requested_path"] = path
    if redirect:
        out["redirect"] = redirect
    return out


@mcp.tool
@safe_resolve_call
def cutmaster_export_render_preset(name: str, path: str) -> str:
    """Export a render preset to ``<folder>/<name>.xml``.

    Resolve treats the path argument as a folder and writes ``<name>.xml``
    inside it (Blackmagic's stub describes a file path; the folder behaviour is
    upstream's measurement and the file is checked either way).  A path ending
    in ``.xml`` is therefore reduced to its folder and the real file name is
    reported.

    Args:
        name: Preset name to export.
        path: Output folder, or a path ending in .xml (its folder is used).
    """
    resolve, project, _ = _boilerplate()
    presets = project.GetRenderPresetList() or []
    if name not in presets:
        raise AddressNotFound(
            f"render preset {name!r} not found. Available: "
            f"{', '.join(map(str, presets)) or 'none'}.",
            unresolved=[name],
        )
    return json.dumps(_export_to_folder(resolve.ExportRenderPreset, name, path), indent=2)


# ---------------------------------------------------------------------------
# Render queue
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_add_render_job(target_dir: str = "", create_dir: bool = False) -> str:
    """Add the current timeline to the render queue with the current settings.

    Resolve blocks behind a modal "Render Path Inaccessible" dialog when a job is
    queued with no valid output folder (measured on 21.2.1.7; the documented ``''``
    return does not happen), so this refuses unless an output folder is known:
    ``target_dir`` (set first; created with ``create_dir``) or the folder of a job
    already in the queue.  Returns the queued job's entry (``TargetDir``,
    ``OutputFilename``, marks, format) so the caller sees what was queued.

    Args:
        target_dir: Output folder to set before queuing (optional).
        create_dir: Create ``target_dir`` when it does not exist.
    """
    resolve, project, _ = _boilerplate()
    with restoring_page(resolve):
        folder, _warn = _guard_target_dir(project, target_dir, create_dir)
        if folder is None:
            raise RenderError(
                _NO_TARGET_DIR[0].upper() + _NO_TARGET_DIR[1:],
                remediation="Pass target_dir, or set TargetDir with cutmaster_set_render_settings "
                "and queue one job through it.",
            )
        job_id = project.AddRenderJob()
        entry = _job_entry(project, job_id) if job_id else None
        reason = _unrenderable_reason(entry, project)
        if reason:
            project.DeleteRenderJob(job_id)
            raise RenderError(
                f"The job was not queued: {reason}.",
                remediation="Change the format or the ExportVideo/ExportAudio settings, then add the job again.",
            )
    if not job_id:
        raise RenderError(
            "AddRenderJob returned no job id; check the render settings and output folder.",
            remediation="Set TargetDir with cutmaster_set_render_settings, then add the job.",
        )
    return json.dumps({"job_id": job_id, "job": _ser(entry)}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_get_render_jobs() -> str:
    """List all render jobs in the queue."""
    _, project, _ = _boilerplate()
    jobs = project.GetRenderJobList() or []
    if not jobs:
        return "Render queue is empty."
    return json.dumps(_ser(jobs), indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_delete_render_job(job_id: str) -> str:
    """Delete a render job from the queue.

    Args:
        job_id: The ``JobId`` string from cutmaster_get_render_jobs (not an index).
    """
    _, project, _ = _boilerplate()
    _check_job_id(job_id)
    if _job_entry(project, job_id) is None:
        raise AddressNotFound(f"render job {job_id!r} is not in the queue.", unresolved=[job_id])
    project.DeleteRenderJob(job_id)
    if _job_entry(project, job_id) is not None:
        raise WriteNotApplied(f"render job {job_id} is still in the queue after DeleteRenderJob.")
    return f"Render job {job_id} deleted."


@mcp.tool
@safe_resolve_call
def cutmaster_delete_all_render_jobs() -> str:
    """Clear all render jobs from the queue."""
    _, project, _ = _boilerplate()
    project.DeleteAllRenderJobs()
    left = _job_list(project)
    if left:
        raise WriteNotApplied(f"{len(left)} render job(s) remain after DeleteAllRenderJobs.")
    return "All render jobs deleted."


# ---------------------------------------------------------------------------
# Render execution
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_start_render(job_ids: list[str] | None = None, interactive: bool = False) -> str:
    """Start rendering jobs in the queue and report each job's state.

    ``StartRendering`` needs job ids (the no-argument "render all" form was
    removed in the 21.1 stub): without ``job_ids`` every queued job that is not
    complete is started.  Refuses while a render is already running.  The native
    return is state-dependent (an identical later job succeeds), so it is
    reported as a hint and the job states are read back; nothing is retried.

    Args:
        job_ids: ``JobId`` strings to render (all pending jobs if omitted).
        interactive: If True, show the render dialog.

    Returns ``{started, start_returned, jobs: [{id, state, completion}]}``.
    """
    resolve, project, _ = _boilerplate()
    if project.IsRenderingInProgress():
        raise ResolveBusy(
            "A render is already in progress.",
            remediation="Wait for it, or stop it with cutmaster_stop_render.",
        )
    if job_ids:
        ids = [_check_job_id(j) for j in job_ids]
        missing = [j for j in ids if _job_entry(project, j) is None]
        if missing:
            raise AddressNotFound(
                f"render job(s) not in the queue: {', '.join(missing)}.", unresolved=missing
            )
    else:
        queued = [j["JobId"] for j in _job_list(project) if j.get("JobId")]
        states = {j: _job_state(project.GetRenderJobStatus(j)) for j in queued}
        ids = [j for j in queued if states[j] != "completed"]
        if not ids:
            raise AddressNotFound("The render queue has no pending jobs.", unresolved=[])
    for job_id in ids:
        reason = _unrenderable_reason(_job_entry(project, job_id), project)
        if reason:
            raise RenderError(
                f"Job {job_id} was not started: {reason}.",
                remediation="Delete the job with cutmaster_delete_render_job and queue it again.",
            )
    with restoring_page(resolve):
        returned = project.StartRendering(ids, interactive)
    jobs = []
    for job_id in ids:
        status = project.GetRenderJobStatus(job_id) or {}
        jobs.append(
            {
                "id": job_id,
                "state": _job_state(status),
                "completion": status.get("CompletionPercentage", 0),
            }
        )
    started = bool(project.IsRenderingInProgress()) or any(
        j["state"] in ("rendering", "completed") for j in jobs
    )
    return json.dumps({"started": started, "start_returned": returned, "jobs": jobs}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_stop_render() -> str:
    """Stop the current render and confirm it stopped.

    ``StopRendering`` returns nothing and a hung render ignores it, so the
    ``IsRenderingInProgress`` flag is polled for up to 8 s.  Returns
    ``{stopped: true}`` or raises when the render is still running (Resolve may
    need to be restarted; a hung render shows no change in percentage or output
    file, see cutmaster_check_render_progress).
    """
    _, project, _ = _boilerplate()
    was_rendering = bool(project.IsRenderingInProgress())
    if not _stop_render_and_wait(project):
        raise RenderError(
            "render still running after StopRendering; Resolve may need to be restarted.",
            remediation="Check for a modal dialog in Resolve; if none, restart Resolve.",
        )
    return json.dumps({"stopped": True, "was_rendering": was_rendering})


@mcp.tool
@safe_resolve_call
def cutmaster_is_rendering() -> str:
    """Check if rendering is currently in progress.

    The flag can stay True when a render hangs behind a dialog; to tell a slow
    render from a hung one use cutmaster_check_render_progress (percentage and
    output file change) rather than polling this.
    """
    _, project, _ = _boilerplate()
    result = project.IsRenderingInProgress()
    return "Rendering is in progress." if result else "No rendering in progress."


@mcp.tool
@safe_resolve_call
def cutmaster_get_render_job_status(job_id: str) -> str:
    """Get the status of a specific render job, with a normalised ``state``.

    ``JobStatus`` is a display string in the user's language, so ``state``
    (``queued``, ``rendering``, ``completed`` or ``failed``) is derived only from
    ``CompletionPercentage`` and ``Error``.  A cancelled or remotely queued job
    reads ``queued``; read the raw ``JobStatus`` beside it.  A job reported
    complete can still have written a stub file: check the output.

    Args:
        job_id: The ``JobId`` string from cutmaster_get_render_jobs (not an index).
    """
    _, project, _ = _boilerplate()
    _check_job_id(job_id)
    status = project.GetRenderJobStatus(job_id)
    if not status or not isinstance(status, dict):
        raise AddressNotFound(f"No status for render job {job_id!r}.", unresolved=[job_id])
    return json.dumps({**_ser(status), "state": _job_state(status)}, indent=2)


# ---------------------------------------------------------------------------
# Phase 3 (parity): render mode, presets, quick export, audio formats
# ---------------------------------------------------------------------------

_RENDER_MODES = {0: "Individual clips", 1: "Single clip"}
_RENDER_MODE_ALIASES = {"individual": 0, "individual clips": 0, "single": 1, "single clip": 1}


def _render_mode_number(mode: Any) -> int:
    if isinstance(mode, bool):
        raise InvalidAddress("mode must be 'individual', 'single', 0 or 1.")
    if isinstance(mode, int) and mode in _RENDER_MODES:
        return mode
    if isinstance(mode, str):
        text = mode.strip().lower()
        if text in _RENDER_MODE_ALIASES:
            return _RENDER_MODE_ALIASES[text]
        if text in ("0", "1"):
            return int(text)
    raise InvalidAddress(
        f"unknown render mode {mode!r}: use 'individual' (0, one file per clip) or 'single' "
        "(1, one file for the timeline)."
    )


@mcp.tool
@safe_resolve_call
def cutmaster_get_render_mode() -> str:
    """Get the render mode: ``{mode, name}`` (0 Individual clips, 1 Single clip).

    The getter switches Resolve to the Deliver page; the page is put back.
    """
    resolve, project, _ = _boilerplate()
    with restoring_page(resolve):
        mode = project.GetCurrentRenderMode()
    return json.dumps({"mode": mode, "name": _RENDER_MODES.get(mode)})


@mcp.tool
@safe_resolve_call
def cutmaster_set_render_mode(mode: str | int) -> str:
    """Set the render mode and read it back; the page is restored.

    Args:
        mode: ``individual`` / 0 (one file per clip) or ``single`` / 1 (one file).
    """
    resolve, project, _ = _boilerplate()
    wanted = _render_mode_number(mode)
    with restoring_page(resolve):
        returned = project.SetCurrentRenderMode(wanted)
        got = project.GetCurrentRenderMode()
    if got != wanted:
        raise WriteNotApplied(
            f"SetCurrentRenderMode({wanted}) returned {returned!r} but the mode reads {got!r}."
        )
    return json.dumps({"mode": got, "name": _RENDER_MODES.get(got)})


def _require_preset(project, name: str) -> list[str]:
    presets = [str(p) for p in (project.GetRenderPresetList() or [])]
    if name not in presets:
        raise AddressNotFound(
            f"render preset {name!r} not found. Available: {', '.join(presets) or 'none'}.",
            unresolved=[name],
        )
    return presets


@mcp.tool
@safe_resolve_call
def cutmaster_delete_render_preset(name: str) -> str:
    """Delete a render preset by name and confirm it is gone.

    Args:
        name: A preset from ``cutmaster_list_render_presets``.
    """
    resolve, project, _ = _boilerplate()
    _require_preset(project, name)
    with restoring_page(resolve):
        returned = project.DeleteRenderPreset(name)
    if name in (project.GetRenderPresetList() or []):
        raise WriteNotApplied(
            f"DeleteRenderPreset({name!r}) returned {returned!r} but the preset is still listed."
        )
    return json.dumps({"deleted": True, "name": name})


@mcp.tool
@safe_resolve_call
def cutmaster_update_render_preset(name: str) -> str:
    """Overwrite a render preset with the current render settings (needs Resolve 21.1).

    Args:
        name: A preset from ``cutmaster_list_render_presets``.
    """
    resolve, project, _ = _boilerplate()
    _requires_method(project, "UpdateRenderPreset", "21.1")
    _require_preset(project, name)
    with restoring_page(resolve):
        returned = project.UpdateRenderPreset(name)
    if not returned:
        raise WriteNotApplied(f"UpdateRenderPreset({name!r}) returned {returned!r}.")
    return json.dumps({"updated": True, "name": name})


def _quick_export_names(project) -> list[str]:
    return [str(n) for n in (project.GetQuickExportRenderPresets() or [])]


@mcp.tool
@safe_resolve_call
def cutmaster_set_quick_export_enabled(name: str, enabled: bool = True) -> str:
    """Offer a user render preset in Quick Export, or stop offering it (needs Resolve 21.1).

    Measured on 21.2.1.7: only presets you saved can be toggled (built-in presets return
    False), and ``GetQuickExportRenderPresets`` lists only Resolve's own destinations, so a
    user preset never shows there: the result is ``verified: false`` and the change is
    visible only in Resolve's Quick Export dialog.

    Args:
        name: A preset from ``cutmaster_list_render_presets``.
        enabled: True to offer it in Quick Export, False to remove it.
    """
    resolve, project, _ = _boilerplate()
    _requires_method(project, "SetQuickExportEnabledForRenderPreset", "21.1")
    _require_preset(project, name)
    with restoring_page(resolve):
        returned = project.SetQuickExportEnabledForRenderPreset(name, bool(enabled))
    if returned is not True:
        raise WriteNotApplied(
            f"SetQuickExportEnabledForRenderPreset({name!r}, {bool(enabled)}) returned "
            f"{returned!r}: built-in presets cannot be toggled; only presets you saved can."
        )
    listed = name in _quick_export_names(project)
    return json.dumps(
        {
            "name": name,
            "requested": bool(enabled),
            "returned": True,
            "verified": listed == bool(enabled),
            "listed_in_quick_export": listed,
        }
    )


@mcp.tool
@safe_resolve_call
def cutmaster_get_quick_export_presets() -> str:
    """List the render presets offered by Quick Export."""
    _, project, _ = _boilerplate()
    return json.dumps(_quick_export_names(project), indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_get_audio_render_formats() -> str:
    """List audio render formats (``{display name: id}``; needs Resolve 21.1).

    The route to an audio-only deliverable: pair an id with ``AudioFormat`` in
    ``cutmaster_set_render_settings`` (only while ``ExportVideo`` is False).
    """
    _, project, _ = _boilerplate()
    _requires_method(project, "GetAudioRenderFormats", "21.1")
    return json.dumps(_ser(project.GetAudioRenderFormats() or {}), indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_get_audio_render_codecs(format_name: str) -> str:
    """List audio codecs of an audio render format (``{description: id}``; needs Resolve 21.1).

    Args:
        format_name: Format display name or id from ``cutmaster_get_audio_render_formats``
            (the file extension such as ``wav``, not the display label, is what Resolve takes).
    """
    _, project, _ = _boilerplate()
    _requires_method(project, "GetAudioRenderCodecs", "21.1")
    formats = project.GetAudioRenderFormats() or {}
    fmt_id = _match_by_label_or_id(formats, format_name) if isinstance(format_name, str) else None
    if fmt_id is None:
        raise AddressNotFound(
            f"audio render format {format_name!r} not found. Available: "
            f"{', '.join(f'{k} ({v})' for k, v in formats.items()) or 'none'}.",
            unresolved=[format_name],
        )
    return json.dumps(
        {"format": fmt_id, "codecs": _ser(project.GetAudioRenderCodecs(fmt_id) or {})}, indent=2
    )


# ---------------------------------------------------------------------------
# Phase 3 (parity): render progress and output verification
# ---------------------------------------------------------------------------

STALL_SECONDS_DEFAULT = 120.0
STALL_SECONDS_MIN = 10.0
WAIT_SECONDS_MAX = 30.0
_MAX_SCAN = 20000

STALL_GUIDANCE = (
    "Look at Resolve's window for a dialog such as 'Timeout when waiting for frame N for "
    "recording, frame dropped'. A very slow frame can look the same, so check before acting. "
    "cutmaster_stop_render reports whether the render really stopped; if it did not, "
    "restarting Resolve was the only reported way out (save first if Resolve still responds)."
)


def _output_signature(job: dict) -> tuple[int, int, int] | None:
    """(folder mtime, bytes, newest file mtime) of a job's output folder, or None.

    The folder, not ``OutputFilename``: for an image sequence that names the first frame
    only, which never grows. Past ``_MAX_SCAN`` files the folder's own mtime still changes
    with every new frame.  ``None`` when the folder is not readable from this machine (a
    remote workstation's ``TargetDir``).
    """
    folder = job.get("TargetDir")
    if not folder:
        return None
    try:
        size = newest = 0
        with os.scandir(str(folder)) as entries:
            for index, entry in enumerate(entries):
                if index >= _MAX_SCAN:
                    break
                if entry.is_file():
                    st = entry.stat()
                    size, newest = size + st.st_size, max(newest, st.st_mtime_ns)
        return (os.stat(str(folder)).st_mtime_ns, size, newest)
    except OSError:
        return None


class RenderWatch:
    """Remembers when the render last moved, so a caller polls instead of blocking.

    ``IsRenderingInProgress`` stays True when a render hangs behind a dialog, so neither
    it nor one status read shows the hang; time does: no job's percentage moves and no
    output file changes.  In a healthy render the percentage moved about every 11 s while
    files changed at least once a second (Studio 19.1.3.7: ProRes, H.264, DPX).  A queued
    job sits at 0% while another renders, so the whole queue is watched.
    """

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._clock, self._sleep = clock, sleep
        self._key: Any = None
        self._signature: Any = None
        self._changed_at = 0.0

    def _read(self, project) -> dict:
        rendering = bool(project.IsRenderingInProgress())
        jobs, signature = [], []
        for job in _job_list(project):
            job_id = job.get("JobId")
            status = dict(project.GetRenderJobStatus(job_id) or {})
            state = _job_state(status)
            output = None if state in ("completed", "failed") else _output_signature(job)
            signature.append(
                (job_id, status.get("CompletionPercentage"), str(status.get("Error") or ""), output)
            )
            jobs.append({"job_id": job_id, "status": status, "state": state, "output": output})
        return {"rendering": rendering, "jobs": jobs, "signature": tuple(signature)}

    def check(
        self,
        project,
        key: Any,
        *,
        job_id: str | None = None,
        wait_seconds: float = 0.0,
        stall_seconds: float = STALL_SECONDS_DEFAULT,
    ) -> dict:
        """``state`` is progressing, quiet, stalled, completed, failed, not_rendering or job_not_found."""
        deadline = self._clock() + wait_seconds
        first = True
        while True:
            now = self._read(project)
            at = self._clock()
            fresh = first and (not now["rendering"] or self._key != key or self._signature is None)
            moved = not fresh and now["signature"] != self._signature
            if fresh or moved:
                self._changed_at = at
            self._key = key
            self._signature = now["signature"] if now["rendering"] else None
            first = False
            job = next((j for j in now["jobs"] if j["job_id"] == job_id), None) if job_id else None
            if job_id and job is None:
                state = "job_not_found"
            elif job and job["state"] == "completed":
                state = "completed"
            elif job and job["state"] == "failed":
                state = "failed"
            elif not now["rendering"]:
                state = "not_rendering"
            elif moved:
                state = "progressing"
            else:
                state = "stalled" if at - self._changed_at >= stall_seconds else "quiet"
            if state != "quiet" or at >= deadline:
                break
            self._sleep(min(1.0, max(0.05, deadline - at)))
        watched = [job] if job else [j for j in now["jobs"] if j["state"] != "completed"]
        return {
            "state": state,
            "rendering": now["rendering"],
            "seconds_without_progress": round(at - self._changed_at, 1)
            if now["rendering"]
            else None,
            "stall_seconds": stall_seconds,
            "jobs": [
                {
                    "job_id": j["job_id"],
                    "state": j["state"],
                    "completion": j["status"].get("CompletionPercentage"),
                    "error": j["status"].get("Error") or None,
                    "job_status": j["status"].get("JobStatus"),
                    "output_folder_bytes": j["output"][1] if j["output"] else None,
                }
                for j in watched
            ],
        }


#: One watch per server process: the last change it saw is what separates "quiet" from "stalled".
_WATCH = RenderWatch()


@mcp.tool
@safe_resolve_call(gate=False)
def cutmaster_check_render_progress(
    job_id: str = "", wait_seconds: float = 0.0, stall_seconds: float = STALL_SECONDS_DEFAULT
) -> str:
    """Tell a working render from a hung one, by job percentage and output-folder change.

    ``IsRenderingInProgress`` stays True when a render hangs behind a dialog. Each call
    records every job's percentage and the output folder's size and mtimes, and answers
    ``progressing``, ``quiet`` (nothing changed yet), ``stalled`` (nothing changed for
    ``stall_seconds``), ``completed``, ``failed``, ``not_rendering`` or ``job_not_found``.
    Poll it; the state is remembered between calls. Completion is 100% with no error,
    never the localised ``JobStatus`` text. A job on a remote workstation is judged by
    percentage and error, and by the folder only when this machine can read it.

    Args:
        job_id: Watch one job (``JobId`` string); empty watches the queue.
        wait_seconds: Poll inside the call for up to this long (max 30) while quiet.
        stall_seconds: No change for this long means stalled (default 120, min 10).
    """
    _, project, _ = _boilerplate()
    if job_id:
        _check_job_id(job_id)
    wait = min(max(float(wait_seconds), 0.0), WAIT_SECONDS_MAX)
    stall = max(float(stall_seconds), STALL_SECONDS_MIN)
    result = _WATCH.check(
        project,
        (project.GetUniqueId(), job_id or ""),
        job_id=job_id or None,
        wait_seconds=wait,
        stall_seconds=stall,
    )
    if result["state"] == "stalled":
        result["guidance"] = STALL_GUIDANCE
    return json.dumps(result, indent=2)


_IMAGE_EXTS = frozenset(
    {".dpx", ".exr", ".tif", ".tiff", ".jpg", ".jpeg", ".png", ".bmp", ".cin", ".jp2", ".j2c"}
)
_STUB_BYTES_PER_SECOND = 2000


def _frame_rate_of(entry: dict) -> float | None:
    try:
        fps = float(entry.get("FrameRate"))
    except (TypeError, ValueError):
        return None
    return fps if fps > 0 else None


def _locate_output(entry: dict) -> str | None:
    """The rendered file or folder of a job entry, or ``None`` when it cannot be found."""
    target = entry.get("TargetDir")
    if not target:
        return None
    name = entry.get("OutputFilename")
    if name:
        path = os.path.join(str(target), str(name))
        if os.path.exists(path):
            return path
    custom = entry.get("CustomName")
    if custom and os.path.isdir(str(target)):
        found = [
            os.path.join(str(target), f)
            for f in os.listdir(str(target))
            if f.startswith(str(custom))
        ]
        if found:
            return max(found, key=os.path.getmtime)
    return os.path.join(str(target), str(name)) if name else None


def _timeline_extent(project, timeline_name: Any) -> dict | None:
    """Start frame and the video/audio item extent of the named timeline, or ``None``."""
    for index in range(1, int(project.GetTimelineCount() or 0) + 1):
        tl = project.GetTimelineByIndex(index)
        if tl is None or tl.GetName() != timeline_name:
            continue
        starts, ends, audio = [], [], 0
        for track in range(1, int(tl.GetTrackCount("video") or 0) + 1):
            for item in tl.GetItemListInTrack("video", track) or []:
                starts.append(item.GetStart())
                ends.append(item.GetEnd())
        for track in range(1, int(tl.GetTrackCount("audio") or 0) + 1):
            audio += len(tl.GetItemListInTrack("audio", track) or [])
        return {
            "start": tl.GetStartFrame(),
            "item_start": min(starts) if starts else None,
            "item_end": max(ends) if ends else None,
            "audio_items": audio,
        }
    return None


_FFPROBE_MISSING = "ffprobe was not found"


def _ffprobe(path: str) -> tuple[dict | None, str | None]:
    """``(parsed ffprobe JSON, None)`` or ``(None, reason)``."""
    exe = _proc.which_tool("ffprobe")
    if not exe:
        return None, _FFPROBE_MISSING
    res = _proc.safe_run(
        [
            exe,
            "-v",
            "error",
            "-show_entries",
            "format=duration,size:stream=index,codec_type,codec_name,width,height,nb_frames",
            "-of",
            "json",
            path,
        ],
        timeout=60,
    )
    if not res.ok:
        return None, (res.stderr or res.error or "ffprobe failed").strip()[-300:]
    try:
        return json.loads(res.stdout or "{}"), None
    except ValueError:
        return None, "ffprobe printed no JSON"


def _check_sequence(path: str, expected: int | None, problems: list[str]) -> dict:
    """Image-sequence output: count the frames and check the first and last file."""
    folder, name = os.path.split(path)
    stem, ext = os.path.splitext(name)
    prefix = stem.rstrip("0123456789")
    frames = sorted(
        f
        for f in os.listdir(folder)
        if f.lower().endswith(ext.lower())
        and f.startswith(prefix)
        and f[len(prefix) :][: -len(ext)].isdigit()
    )
    info: dict[str, Any] = {"kind": "image_sequence", "frames": len(frames)}
    if not frames:
        problems.append(f"no image-sequence files matching {prefix!r}*{ext} in {folder!r}")
        return info
    for label, f in (("first", frames[0]), ("last", frames[-1])):
        full = os.path.join(folder, f)
        info[label] = f
        if os.path.getsize(full) == 0:
            problems.append(f"{label} frame {f!r} is empty")
    if expected is not None and len(frames) != expected:
        problems.append(f"expected {expected} frames, found {len(frames)}")
    return info


@mcp.tool
@safe_resolve_call
def cutmaster_verify_render_output(
    job_id: str,
    expected_frames: int | None = None,
    expected_duration_seconds: float | None = None,
    expect_subtitle_sidecar: bool = False,
) -> str:
    """Check that a completed render job wrote a real file: a job at 100% can hold a stub.

    Checks the file exists and is not empty, ffprobe finds the video and audio streams that
    were exported, the duration matches the job's marks, and the marks fit the timeline's
    items (content before the timeline start makes Resolve rewrite the marks to one frame
    that still shows Complete). Image sequences and IMF/DCP folders: files are counted.
    Refuses a job that is not completed. Loudness is not measured.

    Args:
        job_id: The ``JobId`` string from ``cutmaster_get_render_jobs``.
        expected_frames: Override the frame count the marks imply.
        expected_duration_seconds: Override the duration the marks imply.
        expect_subtitle_sidecar: Require a ``.srt`` / ``.vtt`` / ``.ass`` beside the output.

    Returns ``{ok, problems, warnings, file, size, duration, streams}``.
    """
    _, project, _ = _boilerplate()
    _check_job_id(job_id)
    entry = _job_entry(project, job_id)
    if entry is None:
        raise AddressNotFound(f"render job {job_id!r} is not in the queue.", unresolved=[job_id])
    status = project.GetRenderJobStatus(job_id) or {}
    state = _job_state(status)
    if state != "completed":
        raise ResolveError(
            f"render job {job_id} is {state!r}, not completed; verify it after it finishes "
            "(cutmaster_check_render_progress).",
            code="JOB_NOT_COMPLETED",
            category="refused",
        )
    problems: list[str] = []
    warnings: list[str] = []
    out: dict[str, Any] = {
        "file": None,
        "size": None,
        "duration": None,
        "streams": [],
    }

    fps = _frame_rate_of(entry)
    frames = expected_frames
    mark_in, mark_out = entry.get("MarkIn"), entry.get("MarkOut")
    if frames is None and isinstance(mark_in, int | float) and isinstance(mark_out, int | float):
        frames = int(mark_out - mark_in + 1)
    expected_duration = expected_duration_seconds
    if expected_duration is None and frames is not None and fps:
        expected_duration = frames / fps

    extent = _timeline_extent(project, entry.get("TimelineName"))
    if extent and extent["item_start"] is not None and extent["start"] is not None:
        if extent["item_start"] < extent["start"]:
            problems.append(
                "content is placed before the timeline start: Resolve rewrites such a "
                "job's marks to a one-frame range that still shows Complete"
            )
        elif (
            frames is not None
            and frames <= 1
            and extent["item_end"] is not None
            and extent["item_end"] - extent["item_start"] > 2
        ):
            problems.append(
                f"the job's marks span {frames} frame but the timeline holds "
                f"{extent['item_end'] - extent['item_start']} frames of video"
            )

    path = _locate_output(entry)
    out["file"] = path
    if not path or not os.path.exists(path):
        problems.append(f"the output file was not found at {path!r}")
        return json.dumps(
            {"ok": False, "problems": problems, "warnings": warnings, **out}, indent=2
        )

    ext = os.path.splitext(path)[1].lower()
    if os.path.isdir(path):
        files = [f for _, _, names in os.walk(path) for f in names]
        out["kind"] = "folder"
        out["size"] = sum(
            os.path.getsize(os.path.join(root, f))
            for root, _, names in os.walk(path)
            for f in names
        )
        if not files:
            problems.append(f"the output folder {path!r} is empty")
        out["files"] = len(files)
    elif ext in _IMAGE_EXTS:
        out["size"] = os.path.getsize(path)
        out.update(_check_sequence(path, frames, problems))
    else:
        out["size"] = os.path.getsize(path)
        if out["size"] == 0:
            problems.append("the output file is empty")
        else:
            probe, why = _ffprobe(path)
            if probe is None and why == _FFPROBE_MISSING:
                warnings.append(f"stream and duration checks skipped: {why}")
            elif probe is None:
                # Measured 21.2.1.7: a truncated mp4 (no moov atom) is a non-empty file ffprobe
                # cannot open; it is a broken render, not a skipped check.
                problems.append(
                    f"ffprobe cannot read the output file (truncated or corrupt): {why}"
                )
            else:
                streams = probe.get("streams") or []
                out["streams"] = [
                    {k: s.get(k) for k in ("codec_type", "codec_name", "width", "height")}
                    for s in streams
                ]
                try:
                    out["duration"] = float((probe.get("format") or {}).get("duration"))
                except (TypeError, ValueError):
                    out["duration"] = None
                kinds = {s.get("codec_type") for s in streams}
                if entry.get("IsExportVideo", True) and "video" not in kinds:
                    problems.append(
                        "no video stream although video was exported; check the loaded "
                        "preset and the job's VideoFormat"
                    )
                if entry.get("IsExportAudio", True) and "audio" not in kinds:
                    if extent is not None and extent["audio_items"] == 0:
                        warnings.append("no audio stream; the timeline has no audio items")
                    else:
                        problems.append("no audio stream although audio was exported")
                duration = out["duration"]
                if duration is None:
                    problems.append("ffprobe could not read a duration")
                else:
                    if expected_duration is not None:
                        tolerance = max(0.1, 2 / (fps or 24), 0.015 * expected_duration)
                        if abs(duration - expected_duration) > tolerance:
                            problems.append(
                                f"duration {duration:.2f}s differs from the expected "
                                f"{expected_duration:.2f}s"
                            )
                    if duration > 0 and out["size"] / duration < _STUB_BYTES_PER_SECOND:
                        warnings.append(
                            f"{out['size'] / duration:.0f} bytes per second looks like a stub file"
                        )
    if expect_subtitle_sidecar:
        stem = os.path.splitext(path)[0]
        if not any(os.path.isfile(stem + e) for e in (".srt", ".vtt", ".ass")):
            problems.append("no subtitle sidecar (.srt/.vtt/.ass) was written beside the output")
    return json.dumps(
        {"ok": not problems, "problems": problems, "warnings": warnings, **out}, indent=2
    )


# ---------------------------------------------------------------------------
# Phase 3 (parity): remote rendering workstations (21.2.1)
# ---------------------------------------------------------------------------


def _workstations(project) -> list[str]:
    return [str(w) for w in (project.GetRemoteRenderingWorkstations() or [])]


@mcp.tool
@safe_resolve_call
def cutmaster_list_render_workstations(job_id: str = "") -> str:
    """List the systems that can render remotely, and where a job is assigned (needs 21.2.1).

    Returns ``{workstations: [hostname]}`` (an empty list is normal on a single machine)
    and, with ``job_id``, ``{job_id, workstation}`` where ``workstation`` is ``''`` (render
    locally), ``'*'`` (any available remote system) or ``'?'`` (unknown system).

    Args:
        job_id: A queued job's ``JobId`` string (optional).
    """
    resolve, project, _ = _boilerplate()
    _requires_method(project, "GetRemoteRenderingWorkstations", "21.2.1")
    out: dict[str, Any] = {}
    with restoring_page(resolve):
        out["workstations"] = _workstations(project)
        if job_id:
            _check_job_id(job_id)
            if _job_entry(project, job_id) is None:
                raise AddressNotFound(
                    f"render job {job_id!r} is not in the queue.", unresolved=[job_id]
                )
            out["job_id"] = job_id
            out["workstation"] = project.GetRenderJobRemoteWorkstation(job_id)
    return json.dumps(out, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_set_render_job_workstation(job_id: str, workstation: str) -> str:
    """Assign a queued render job to a workstation and read the assignment back (needs 21.2.1).

    Args:
        job_id: A queued job's ``JobId`` string; it must not be rendering.
        workstation: ``''`` (render locally), ``'*'`` (any available remote system) or a
            hostname from ``cutmaster_list_render_workstations``.

    Returns ``{job_id, requested, workstation}``.
    """
    resolve, project, _ = _boilerplate()
    _requires_method(project, "SetRenderJobRemoteWorkstation", "21.2.1")
    _check_job_id(job_id)
    if not isinstance(workstation, str):
        raise InvalidAddress("workstation must be a string ('', '*' or a hostname).")
    if _job_entry(project, job_id) is None:
        raise AddressNotFound(f"render job {job_id!r} is not in the queue.", unresolved=[job_id])
    job_state = _job_state(project.GetRenderJobStatus(job_id))
    if job_state == "rendering":
        raise ResolveBusy(f"render job {job_id} is rendering; it cannot be reassigned now.")
    with restoring_page(resolve):
        if workstation not in ("", "*") and workstation not in _workstations(project):
            raise AddressNotFound(
                f"workstation {workstation!r} is not available. Available: "
                f"{', '.join(_workstations(project)) or 'none'}.",
                unresolved=[workstation],
            )
        returned = project.SetRenderJobRemoteWorkstation(job_id, workstation)
        actual = project.GetRenderJobRemoteWorkstation(job_id)
    if actual != workstation:
        raise WriteNotApplied(
            f"SetRenderJobRemoteWorkstation({job_id!r}, {workstation!r}) returned {returned!r} "
            f"but the assignment reads {actual!r}."
        )
    return json.dumps({"job_id": job_id, "requested": workstation, "workstation": actual})
