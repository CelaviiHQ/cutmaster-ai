"""Fairlight audio tools — audio insertion, voice isolation, track info, preset apply."""

import json
import os

from ..addressing import classify_items
from ..config import mcp
from ..context import restoring_page
from ..errors import (
    ResolveError,
    TimelineNotFound,
    WriteNotApplied,
    _requires_method,
    api_has,
    safe_resolve_call,
)
from ..readback import verify_by_readback
from ..resolve import _boilerplate, _require_studio, is_studio


def _current_timeline(project):
    tl = project.GetCurrentTimeline()
    if not tl:
        raise TimelineNotFound("No current timeline.")
    return tl


def _is_int(value) -> bool:
    """An ``int`` that is not a ``bool`` (``True`` is an int in Python)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _count_audio_items(tl) -> int:
    total = 0
    for i in range(1, (tl.GetTrackCount("audio") or 0) + 1):
        total += len(tl.GetItemListInTrack("audio", i) or [])
    return total


@mcp.tool
@safe_resolve_call
def cutmaster_insert_audio_at_playhead(
    file_path: str,
    start_offset: int = 0,
    duration: int = 0,
) -> str:
    """Insert an audio file at the playhead on the currently selected audio track.

    The API cannot choose or read the destination track: the call lands on the
    track selected in Resolve (the whole ``Insert*IntoTimeline`` family has no
    track argument). It works on the Fairlight page, so this tool switches to
    that page for the call and switches back. Resolve has returned False for
    generated media; use a real recorded file.

    The result is checked by counting audio items across all tracks before and
    after: ``verified`` is true only when the count rose by exactly one.

    Args:
        file_path: Absolute path to an existing audio file.
        start_offset: Start offset into the file in SAMPLES (``startOffsetInSamples``), not frames.
        duration: Length to insert in SAMPLES (``durationInSamples``), not frames.
            0 leaves Resolve's default (not measured whether that is the whole file).
    """
    if not isinstance(file_path, str) or not os.path.isabs(file_path):
        raise ValueError("file_path must be an absolute path to an audio file.")
    if not os.path.isfile(file_path):
        raise ValueError(f"file_path does not exist: {file_path}")
    for label, value in (("start_offset", start_offset), ("duration", duration)):
        if not _is_int(value) or value < 0:
            raise ValueError(f"{label} must be a whole number of samples >= 0, got {value!r}.")

    resolve, project, _ = _boilerplate()
    tl = _current_timeline(project)
    before = _count_audio_items(tl)
    with restoring_page(resolve, "fairlight", timeline=tl):
        result = project.InsertAudioToCurrentTrackAtPlayhead(file_path, start_offset, duration)
        if not result:
            raise WriteNotApplied(
                "Resolve returned False for InsertAudioToCurrentTrackAtPlayhead. It needs a "
                "selected audio track and a real recorded file (generated media has failed)."
            )
        check = verify_by_readback(
            write=None,
            read=lambda: _count_audio_items(tl),
            expected=before + 1,
            retries=2,
        )
    after = check["readback"]
    if after is not None and after <= before:
        raise WriteNotApplied(
            f"Resolve accepted the insert but the audio item count did not rise ({before} -> {after})."
        )
    return json.dumps(
        {
            "inserted": True,
            "audio_items_before": before,
            "audio_items_after": after,
            "verified": check["verified"],
            "unit": "samples",
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_voice_isolation(
    track_type: str = "audio",
    track_index: int = 1,
    enabled: bool = True,
    amount: int | None = None,
) -> str:
    """Set voice isolation on an audio track (Studio only; Resolve 20.1+, reliable from 20.2.2).

    Calls ``Timeline.SetVoiceIsolationState(track_index, {...})`` and reads the
    state back with ``GetVoiceIsolationState``; a refusal or a readback that
    differs raises. Does not change the page.

    Args:
        track_type: Must be 'audio'.
        track_index: 1-based audio track index.
        enabled: True turns voice isolation on, False turns it off.
        amount: Strength 0 to 100 (whole number). Omit to leave Resolve's current strength.
    """
    _require_studio("Voice Isolation")
    _, project, _ = _boilerplate()
    tl = _current_timeline(project)
    _requires_method(tl, "SetVoiceIsolationState", "20.1")
    if track_type != "audio":
        raise ValueError(f"track_type must be 'audio', got {track_type!r}.")
    count = tl.GetTrackCount("audio") or 0
    if not _is_int(track_index) or not 1 <= track_index <= count:
        raise ValueError(f"track_index must be a whole number 1..{count}, got {track_index!r}.")
    if not isinstance(enabled, bool):
        raise ValueError(f"enabled must be true or false, got {enabled!r}.")
    if amount is not None and (not _is_int(amount) or not 0 <= amount <= 100):
        raise ValueError(f"amount must be a whole number 0..100, got {amount!r}.")

    # Resolve silently drops any key other than these two.
    state: dict = {"isEnabled": enabled}
    if amount is not None:
        state["amount"] = amount

    result = tl.SetVoiceIsolationState(track_index, state)
    if result is False or isinstance(result, str):
        reason = f": {result}" if isinstance(result, str) else ""
        raise WriteNotApplied(f"Resolve refused SetVoiceIsolationState{reason}")

    if not api_has(tl, "GetVoiceIsolationState"):
        return json.dumps(
            {"track_index": track_index, "requested": state, "readback": None, "verified": None},
            indent=2,
        )
    # Measured on 21.2.1.7: a disabled track always reads back amount 0, and an
    # amount sent with isEnabled False is not stored (re-enabling restores the
    # last amount sent with isEnabled True). So only isEnabled is checked then.
    expected = {"isEnabled": False} if not enabled else state
    check = verify_by_readback(
        write=None,
        read=lambda: tl.GetVoiceIsolationState(track_index),
        expected=expected,
        retries=2,
    )
    if check["verified"] is not True:
        raise WriteNotApplied(
            f"voice isolation on audio track {track_index} did not take: "
            f"requested {state}, Resolve now reports {check['readback']}."
        )
    out = {
        "track_index": track_index,
        "requested": state,
        "readback": check["readback"],
        "verified": True,
    }
    if not enabled and amount is not None:
        out["note"] = "Resolve does not store an amount for a disabled track; it was not applied."
    return json.dumps(out, indent=2)


def _track_rows(tl, index: int) -> list[dict]:
    """``{unique_id, name, start, end, duration, kind}`` per item of one audio track.

    ``kind`` comes from L3's ``describe_track_items`` (ruling 3) once it exists;
    until then from ``addressing.classify_items`` (``GetType()`` first, geometry
    otherwise).  Frames are timeline frames.
    """
    try:
        from .timeline_edit import describe_track_items  # type: ignore[attr-defined]
    except ImportError:
        describe_track_items = None
    if describe_track_items is not None:
        return list(describe_track_items(tl, "audio", index))
    items = tl.GetItemListInTrack("audio", index) or []
    kinds = classify_items(items, "audio")
    return [
        {
            "unique_id": it.GetUniqueId(),
            "name": it.GetName(),
            "start": it.GetStart(),
            "end": it.GetEnd(),
            "duration": it.GetDuration() if api_has(it, "GetDuration") else None,
            "kind": kind,
        }
        for it, kind in zip(items, kinds, strict=True)
    ]


@mcp.tool
@safe_resolve_call
def cutmaster_get_audio_track_info(include_items: bool = False) -> str:
    """Get information about all audio tracks in the current timeline.

    Per track: index, name, enabled, locked, ``sub_type`` (mono, stereo, 5.1 ...),
    ``clip_count`` (cross-fades excluded: on Resolve 21.1+ they are items),
    ``transition_count`` and, in Studio, ``voice_isolation``. A value the build
    cannot report is null.

    All frames are TIMELINE frames. Source frames of an audio item count in the
    media's rate (a WAV freezes the project rate at import), so they are not
    reported. Offline-authored files were measured with A1 playing at source
    level and added mono strips A2-A16 playing 3 dB down per channel, and a
    track cloned offline without a Fairlight strip rendering silent; that is
    unverified for tracks created through the API.

    Args:
        include_items: Also list each item as ``{unique_id, name, start, end, duration, kind}``.
    """
    _, project, _ = _boilerplate()
    tl = _current_timeline(project)
    count = tl.GetTrackCount("audio") or 0
    studio = is_studio() if api_has(tl, "GetVoiceIsolationState") else False
    tracks = []
    for i in range(1, count + 1):
        rows = _track_rows(tl, i)
        transitions = [r for r in rows if r["kind"] == "transition"]
        info = {
            "index": i,
            "name": tl.GetTrackName("audio", i),
            "enabled": tl.GetIsTrackEnabled("audio", i)
            if api_has(tl, "GetIsTrackEnabled")
            else None,
            "locked": tl.GetIsTrackLocked("audio", i) if api_has(tl, "GetIsTrackLocked") else None,
            "sub_type": tl.GetTrackSubType("audio", i) if api_has(tl, "GetTrackSubType") else None,
            "clip_count": len(rows) - len(transitions),
            "transition_count": len(transitions),
            "voice_isolation": tl.GetVoiceIsolationState(i) if studio else None,
        }
        if include_items:
            info["items"] = rows
        tracks.append(info)
    return json.dumps({"audio_tracks": tracks, "count": count}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_set_audio_track_volume(
    track_index: int,
    volume: float,
) -> str:
    """DEPRECATED, always raises: Resolve's API has no track-level volume.

    Kept for one release (decision D7); removed or converted under L6-O-001.
    Makes no Resolve call. Use ``cutmaster_set_audio_clip_level`` (per clip,
    Resolve 21.1+), ``cutmaster_normalize_audio_level`` (21.1+) or
    ``cutmaster_apply_fairlight_preset`` (the whole mix).

    Args:
        track_index: Ignored.
        volume: Ignored.
    """
    raise ResolveError(
        "cutmaster_set_audio_track_volume is not supported by the Resolve API: there is no "
        "track-level volume. The old audioTrack{N}Volume timeline setting does not exist "
        "(GetSetting returns ''), and Timeline has no track volume, EQ or automation method "
        "on 21.2.1. TimelineItem.SetProperty with Volume, Level, Gain and AudioVolume all "
        "returned False on 21.0.0 (AudioVolume arrived in 21.1); Pan is the video key. "
        "Use cutmaster_set_audio_clip_level (per clip, 21.1+), cutmaster_normalize_audio_level "
        "(21.1+) or cutmaster_apply_fairlight_preset (whole mix).",
        code="NOT_SUPPORTED",
        category="unsupported",
        remediation="Set the level per clip with cutmaster_set_audio_clip_level.",
    )


# ---------------------------------------------------------------------------
# v5 · Fairlight mix presets (Resolve 20.2.2+)
# ---------------------------------------------------------------------------
#
# The two methods live on different objects:
#   - resolve.GetFairlightPresets()                          (Resolve app)
#   - project.ApplyFairlightPresetToCurrentTimeline(name)    (Project)
# Both gated via ``_requires_method`` so older Resolves get a clean error
# instead of Resolve's misleading ``'NoneType' object is not callable``.


@mcp.tool
@safe_resolve_call
def cutmaster_get_fairlight_presets() -> str:
    """List installed Fairlight audio mix presets (Resolve 20.2.2+).

    Returns the preset names. The documented return is a list of names; Resolve
    21.2.1.7 returns an empty dict, as 20.3.2 did. When the list is empty,
    presets can only be saved in the Fairlight UI. Use the names with
    ``cutmaster_apply_fairlight_preset``.
    """
    resolve, _, _ = _boilerplate()
    _requires_method(resolve, "GetFairlightPresets", "20.2.2")
    raw = resolve.GetFairlightPresets()
    if isinstance(raw, dict):
        names = [str(k) for k in raw]
    elif isinstance(raw, list | tuple):
        names = [str(n) for n in raw]
    else:
        names = []
    out: dict = {"presets": names, "count": len(names), "returned_type": type(raw).__name__}
    if not names:
        out["note"] = "No presets reported. Presets can only be saved in the Fairlight UI."
    return json.dumps(out, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_apply_fairlight_preset(preset_name: str) -> str:
    """Apply a Fairlight mix preset to the current timeline (Resolve 20.2.2+).

    DESTRUCTIVE: a preset replaces the mixer state of the timeline and the API
    has no undo for it. The API cannot read back which preset is applied, so the
    result says ``verified: null`` and never claims verification.

    Args:
        preset_name: Name of an installed preset (case-sensitive). List
            available names with ``cutmaster_get_fairlight_presets``.
    """
    if not isinstance(preset_name, str) or not preset_name.strip():
        raise ValueError("preset_name is required.")
    _, project, _ = _boilerplate()
    _requires_method(project, "ApplyFairlightPresetToCurrentTimeline", "20.2.2")
    result = project.ApplyFairlightPresetToCurrentTimeline(preset_name)
    if isinstance(result, str):
        raise WriteNotApplied(f"Resolve refused Fairlight preset '{preset_name}': {result}")
    if not result:
        raise WriteNotApplied(
            f"Resolve returned False applying Fairlight preset '{preset_name}'. Check the name "
            "(case-sensitive) — list available names with cutmaster_get_fairlight_presets."
        )
    return json.dumps(
        {
            "applied": True,
            "preset": preset_name,
            "verified": None,
            "note": "Resolve gives no way to read back the applied preset; check the Fairlight mixer.",
        },
        indent=2,
    )
