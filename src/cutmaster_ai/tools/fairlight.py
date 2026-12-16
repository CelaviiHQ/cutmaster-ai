"""Fairlight audio tools — audio insertion, voice isolation, track info, preset apply."""

import json
import math
import os

from .. import compat
from ..addressing import classify_item, classify_items, resolve_items
from ..config import mcp
from ..context import restoring_page
from ..errors import (
    InvalidAddress,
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


# ---------------------------------------------------------------------------
# Phase 3 (L6-P-001 .. P-012): items on audio tracks, normalisation, analysis
# ---------------------------------------------------------------------------
#
# Every tool below acts on the CURRENT timeline: the voice isolation, dialogue
# leveler and normalise calls need the item's timeline to be the active one, and
# Resolve cannot address an item on another timeline for them.


def _number(value, label: str, lo: float | None = None, hi: float | None = None) -> float:
    """A finite ``int`` or ``float`` (never a bool), inside ``[lo, hi]`` when given."""
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number, got {value!r}.")
    if lo is not None and hi is not None and not lo <= value <= hi:
        raise ValueError(f"{label} must be between {lo} and {hi}, got {value!r}.")
    return float(value)


def _audio_items(tl, refs) -> list:
    """Audio clips by unique id, all or nothing; a transition or a video item is refused."""
    if isinstance(refs, str):
        refs = [refs]
    if isinstance(refs, list | tuple) and len(set(refs)) != len(refs):
        raise InvalidAddress("item_ids holds the same id twice.")
    items = resolve_items(tl, list(refs), track_type="audio")
    for ref, item in zip(refs, items, strict=True):
        if classify_item(item, track_type="audio") == "transition":
            raise InvalidAddress(f"{ref} is a transition, not an audio clip.")
        placed = item.GetTrackTypeAndIndex() if api_has(item, "GetTrackTypeAndIndex") else None
        if not (isinstance(placed, list | tuple) and placed and placed[0] == "audio"):
            raise InvalidAddress(f"{ref} is not on an audio track (it is on {placed!r}).")
    return items


def _voice_state(raw) -> dict:
    """``{isEnabled, amount}`` from a ``VoiceIsolationState`` dict."""
    if not isinstance(raw, dict) or "isEnabled" not in raw:
        raise WriteNotApplied(f"Resolve returned no voice isolation state ({raw!r}).")
    return {"isEnabled": bool(raw["isEnabled"]), "amount": raw.get("amount")}


@mcp.tool
@safe_resolve_call
def cutmaster_get_voice_isolation_state(track_index: int = 1) -> str:
    """Read voice isolation of one audio track: ``{isEnabled, amount}`` (Studio; Resolve 20.1+).

    Args:
        track_index: 1-based audio track index.
    """
    _require_studio("Voice Isolation")
    _, project, _ = _boilerplate()
    tl = _current_timeline(project)
    _requires_method(tl, "GetVoiceIsolationState", "20.1")
    count = tl.GetTrackCount("audio") or 0
    if not _is_int(track_index) or not 1 <= track_index <= count:
        raise ValueError(f"track_index must be a whole number 1..{count}, got {track_index!r}.")
    state = _voice_state(tl.GetVoiceIsolationState(track_index))
    return json.dumps({"track_index": track_index, **state}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_get_item_voice_isolation_state(item_id: str) -> str:
    """Read voice isolation of one audio clip on the current timeline (Studio; Resolve 20.1+).

    Reports the item getter and the 21.1 properties ``AudioVoiceIsolationEnabled`` and
    ``AudioVoiceIsolationAmount`` (active timeline only) and whether the two agree.

    Args:
        item_id: Unique id of an audio clip on the current timeline.
    """
    _require_studio("Voice Isolation")
    _, project, _ = _boilerplate()
    tl = _current_timeline(project)
    item = _audio_items(tl, [item_id])[0]
    _requires_method(item, "GetVoiceIsolationState", "20.1")
    state = _voice_state(item.GetVoiceIsolationState())
    props = compat.get_properties(item)
    prop = {
        "isEnabled": props.get("AudioVoiceIsolationEnabled"),
        "amount": props.get("AudioVoiceIsolationAmount"),
    }
    out = {"item_id": item_id, "state": state, "properties": prop}
    if None in prop.values():
        out["agree"] = None
        out["reason"] = "Resolve did not list the voice isolation properties for this item."
    else:
        out["agree"] = prop["isEnabled"] == state["isEnabled"] and prop["amount"] == state["amount"]
    return json.dumps(out, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_set_item_voice_isolation_state(
    item_id: str, enabled: bool = True, amount: int | None = None
) -> str:
    """Set voice isolation on one audio clip of the current timeline (Studio; Resolve 20.1+).

    Calls ``TimelineItem.SetVoiceIsolationState`` and reads it back. If that fails or reads
    back differently, the properties ``AudioVoiceIsolationEnabled``/``Amount`` are tried and
    the result says which route verified. Resolve stores no amount for a disabled clip (it
    reads 0) and clips an out-of-range amount silently, so an amount outside 0..100 is refused.

    Args:
        item_id: Unique id of an audio clip on the current timeline.
        enabled: True turns voice isolation on, False off.
        amount: Strength 0 to 100 (whole number). Omit to keep Resolve's current strength.
    """
    _require_studio("Voice Isolation")
    if not isinstance(enabled, bool):
        raise ValueError(f"enabled must be true or false, got {enabled!r}.")
    if amount is not None and (not _is_int(amount) or not 0 <= amount <= 100):
        raise ValueError(f"amount must be a whole number 0..100, got {amount!r}.")
    _, project, _ = _boilerplate()
    tl = _current_timeline(project)
    item = _audio_items(tl, [item_id])[0]
    _requires_method(item, "GetVoiceIsolationState", "20.1")
    previous = _voice_state(item.GetVoiceIsolationState())

    state: dict = {"isEnabled": enabled}
    if amount is not None:
        state["amount"] = amount
    # A disabled clip reads amount 0 whatever was sent, so only isEnabled is checked then.
    expected = {"isEnabled": False} if not enabled else state

    def attempt(write):
        return verify_by_readback(
            write=write,
            read=lambda: item.GetVoiceIsolationState(),
            expected=expected,
            retries=2,
        )

    routes = []
    if api_has(item, "SetVoiceIsolationState"):
        routes.append(("SetVoiceIsolationState", lambda: item.SetVoiceIsolationState(state)))
    props = {"AudioVoiceIsolationEnabled": enabled}
    if amount is not None:
        props["AudioVoiceIsolationAmount"] = amount
    routes.append(("SetProperties", lambda: compat.set_properties(item, props)))
    tried = []
    for name, write in routes:
        check = attempt(write)
        if check["write_result"] is not False and check["verified"] is True:
            out = {
                "item_id": item_id,
                "route": name,
                "requested": state,
                "readback": check["readback"],
                "previous": previous,
                "verified": True,
            }
            if not enabled and amount is not None:
                out["note"] = "Resolve stores no amount for a disabled clip; it was not applied."
            return json.dumps(out, indent=2)
        tried.append(f"{name}: returned {check['write_result']!r}, read back {check['readback']}")
    raise WriteNotApplied(
        f"voice isolation on {item_id} did not take (requested {state}); " + "; ".join(tried)
    )


# -- normalisation (21.1) ----------------------------------------------------

_PEAK_ONLY_MODES = ("Sample Peak Program", "True Peak")
# Measured on 21.2.1.7: the other loudness standards use their own fixed target and ignore
# ``targetLoudness`` without a word (EBU R128 -23, ATSC A/85, OP-59, TR-B32, AGCOM and
# Disney 2.0 -24, Netflix and Disney 5.1+ -27, YouTube -14).
_CUSTOM_TARGET_MODES = ("ITU-R BS.1770-1", "ITU-R BS.1770-4", "TencentVideo")
_LEVEL_MODES = {
    "relative": "NORMALIZE_AUDIO_SET_LEVEL_RELATIVE",
    "independent": "NORMALIZE_AUDIO_SET_LEVEL_INDEPENDENT",
}


def _normalize_modes(tl) -> list[str]:
    _requires_method(tl, "GetNormalizeAudioModes", "21.1")
    modes = tl.GetNormalizeAudioModes()
    if not isinstance(modes, list | tuple) or not modes:
        raise WriteNotApplied(f"Resolve returned no normalisation modes ({modes!r}).")
    return [str(m) for m in modes]


@mcp.tool
@safe_resolve_call
def cutmaster_get_normalize_audio_modes() -> str:
    """List Resolve's native normalisation modes on the current timeline (Resolve 21.1+).

    Each mode is tagged ``peak_only`` (``Sample Peak Program``, ``True Peak``: these take a
    target level in dBFS and cannot be used with ``cutmaster_analyze_audio_levels``) or
    ``loudness`` (a standard such as ``EBU R128``: these take a target loudness in LKFS).
    """
    _, project, _ = _boilerplate()
    tl = _current_timeline(project)
    modes = [
        {"name": m, "kind": "peak_only" if m in _PEAK_ONLY_MODES else "loudness"}
        for m in _normalize_modes(tl)
    ]
    return json.dumps({"modes": modes, "count": len(modes)}, indent=2)


def _analysis(item, standard: str) -> dict:
    """Resolve's own loudness analysis of one item, ``-100`` mapped to ``None``."""
    raw = item.AnalyzeAudioLevels(standard)
    if not isinstance(raw, dict):
        raise ResolveError(
            f"AnalyzeAudioLevels({standard!r}) returned {raw!r}, not a result.",
            code="ANALYSIS_FAILED",
            category="not_applied",
        )

    def level(key):
        value = raw.get(key)
        if not isinstance(value, int | float) or isinstance(value, bool) or value <= -100.0:
            return None
        return round(float(value), 2)

    integrated, peak = level("Integrated"), level("TruePeak")
    return {
        "standard": standard,
        "integrated_lufs": integrated,
        "true_peak_dbfs": peak,
        "measured": integrated is not None or peak is not None,
    }


@mcp.tool
@safe_resolve_call
def cutmaster_normalize_audio_level(
    item_ids: list[str],
    mode: str | None = None,
    target_level: float | None = None,
    target_loudness: float | None = None,
    set_level_mode: str = "relative",
) -> str:
    """Normalise audio clips with Resolve's native normaliser (Resolve 21.1+).

    Writes each clip's ``AudioVolume`` (source media is untouched); ``previous`` holds the old
    values so ``cutmaster_set_audio_clip_level`` can restore them. A peak mode
    (``Sample Peak Program``, the default, or ``True Peak``) takes ``target_level`` in dBFS
    (Resolve's default is -9); a loudness mode from ``cutmaster_get_normalize_audio_modes``
    takes ``target_loudness`` in LKFS, but only ``ITU-R BS.1770-1``, ``ITU-R BS.1770-4`` and ``TencentVideo`` honour it; the others normalise to their own fixed target. ``relative`` gives every clip the same gain
    (differences between clips kept), ``independent`` brings each clip to the target. For a
    loudness mode the result carries Resolve's own analysis of each clip afterwards.

    Args:
        item_ids: Unique ids of audio clips on the current timeline.
        mode: A name from ``cutmaster_get_normalize_audio_modes``. Omit for ``Sample Peak Program``.
        target_level: Target in dBFS, peak modes only.
        target_loudness: Target in LKFS, only for the three modes above. Omit for the standard's own target.
        set_level_mode: ``relative`` or ``independent``.
    """
    if isinstance(item_ids, str) or not isinstance(item_ids, list) or not item_ids:
        raise ValueError("item_ids must be a non-empty list of unique ids.")
    if set_level_mode not in _LEVEL_MODES:
        raise ValueError(
            f"set_level_mode must be 'relative' or 'independent', got {set_level_mode!r}."
        )
    resolve, project, _ = _boilerplate()
    tl = _current_timeline(project)
    _requires_method(tl, "NormalizeAudioLevel", "21.1")
    modes = _normalize_modes(tl)
    mode = mode or _PEAK_ONLY_MODES[0]
    if mode not in modes:
        raise ValueError(f"mode must be one of {modes}, got {mode!r}.")
    peak = mode in _PEAK_ONLY_MODES
    options: dict = {"normalizationMode": mode}
    if target_level is not None:
        if not peak:
            raise ValueError(
                "target_level is for the peak modes; use target_loudness for this mode."
            )
        options["targetLevel"] = _number(target_level, "target_level", -100.0, 0.0)
    if target_loudness is not None:
        if peak:
            raise ValueError("target_loudness is for the loudness modes; use target_level here.")
        if mode not in _CUSTOM_TARGET_MODES:
            raise ValueError(
                f"mode {mode!r} has its own fixed target and Resolve ignores target_loudness for "
                f"it; only {list(_CUSTOM_TARGET_MODES)} take a custom target. Omit target_loudness."
            )
        options["targetLoudness"] = _number(target_loudness, "target_loudness", -70.0, 0.0)
    level_constant = getattr(resolve, _LEVEL_MODES[set_level_mode], None)
    if level_constant is None:
        raise ResolveError(
            f"resolve.{_LEVEL_MODES[set_level_mode]} is not available on this build.",
            code="NOT_SUPPORTED",
            category="unsupported",
        )
    options["setLevelMode"] = level_constant

    items = _audio_items(tl, item_ids)
    previous = [compat.get_property(it, "AudioVolume") for it in items]
    result = tl.NormalizeAudioLevel(items, options)
    if not result:
        raise WriteNotApplied(
            f"Resolve returned {result!r} for NormalizeAudioLevel with mode {mode!r}."
        )
    rows = []
    for ref, item, before in zip(item_ids, items, previous, strict=True):
        row = {
            "item_id": ref,
            "previous_db": before,
            "volume_db": compat.get_property(item, "AudioVolume"),
        }
        if not peak:
            row["analysis"] = _analysis(item, mode)
        rows.append(row)
    out: dict = {"mode": mode, "set_level_mode": set_level_mode, "items": rows}
    out["note"] = (
        "volume_db is read back from Resolve; the level it gives is a measurement "
        "(cutmaster_analyze_audio_levels, or an ffmpeg measurement of a render)."
    )
    return json.dumps(out, indent=2)


# -- clip level and properties (21.1) ----------------------------------------

_AUDIO_PROPERTY_KEYS = (
    "AudioVolumeEnabled",
    "AudioVolume",
    "AudioPanEnabled",
    "AudioPan",
    "AudioPitchEnabled",
    "AudioPitchSemiTones",
    "AudioPitchCents",
    "AudioVoiceIsolationEnabled",
    "AudioVoiceIsolationAmount",
    "AudioDialogueLevelerEnabled",
    "AudioDialogueLevelerReduceLoudDialogue",
    "AudioDialogueLevelerLiftSoftDialogue",
    "AudioDialogueLevelerBackgroundReduction",
    "AudioDialogueLevelerMode",
    "AudioDialogueLevelerOutputGain",
)


@mcp.tool
@safe_resolve_call
def cutmaster_set_audio_clip_level(
    item_id: str, volume_db: float | None = None, pan: float | None = None
) -> str:
    """Set the gain and pan of one audio clip on the current timeline (Resolve 21.1+).

    The per-clip replacement for the track volume Resolve's API does not have. Writes
    ``AudioVolume`` and ``AudioPan`` in one call and reads them back. Resolve clips an
    out-of-range value silently, so a value outside the range is refused here. A stored value
    is bypassed while its ``...Enabled`` flag is off (measured: the clip then plays at source
    level), so the flag is switched on in the same call. The clip's own level is not the track
    fader: this changes what ``cutmaster_analyze_audio_levels`` reports.

    Args:
        item_id: Unique id of an audio clip on the current timeline.
        volume_db: Gain in dB, -100.0 to 30.0.
        pan: Pan, -100.0 (left) to 100.0 (right).
    """
    values: dict = {}
    if volume_db is not None:
        values["AudioVolume"] = _number(volume_db, "volume_db", -100.0, 30.0)
    if pan is not None:
        values["AudioPan"] = _number(pan, "pan", -100.0, 100.0)
    if not values:
        raise ValueError("give volume_db, pan or both.")
    _, project, _ = _boilerplate()
    tl = _current_timeline(project)
    item = _audio_items(tl, [item_id])[0]
    if not isinstance(compat.get_property(item, "AudioVolume"), int | float):
        raise ResolveError(
            "This item lists no AudioVolume property: native clip audio properties need Resolve 21.1+.",
            code="VERSION_TOO_OLD",
            category="unsupported",
        )
    flags = {f"{key}Enabled": True for key in values}
    keys = [*values, *flags]
    previous = {key: compat.get_property(item, key) for key in keys}
    request = {**values, **flags}
    written = compat.set_properties(item, request)
    if not written:
        raise WriteNotApplied(
            f"Resolve refused SetProperties({request}); key {written.failed_key!r}."
        )
    readback = {key: compat.get_property(item, key) for key in keys}
    bad = {
        key: readback[key]
        for key, want in values.items()
        if not isinstance(readback[key], int | float) or abs(readback[key] - want) > 0.01
    } | {key: readback[key] for key in flags if readback[key] is not True}
    if bad:
        raise WriteNotApplied(f"audio properties read back {readback}, not {values} with {flags}.")
    return json.dumps(
        {
            "item_id": item_id,
            "requested": values,
            "readback": readback,
            "previous": previous,
            "verified": True,
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_get_audio_clip_properties(item_id: str) -> str:
    """Read every native audio property of one clip on the current timeline (Resolve 21.1+).

    Volume (-100 to 30 dB), pan (-100 to 100), pitch (semitones -24 to 24, cents -100 to 100),
    voice isolation (amount 0 to 100) and the dialogue leveler (mode is a number, output gain
    0 to 6 dB), with their enabled flags. A key Resolve does not list is null. The voice
    isolation and dialogue leveler keys are active-timeline-only, which this tool always is.

    Args:
        item_id: Unique id of an audio clip on the current timeline.
    """
    _, project, _ = _boilerplate()
    tl = _current_timeline(project)
    item = _audio_items(tl, [item_id])[0]
    props = compat.get_properties(item)
    values = {key: props.get(key) for key in _AUDIO_PROPERTY_KEYS}
    if values["AudioVolume"] is None:
        raise ResolveError(
            "This item lists no AudioVolume property: native clip audio properties need Resolve 21.1+.",
            code="VERSION_TOO_OLD",
            category="unsupported",
        )
    return json.dumps({"item_id": item_id, "properties": values}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_analyze_audio_levels(item_ids: list[str], standard: str) -> str:
    """Resolve's own loudness analysis of audio clips on the current timeline (Resolve 21.1.2+).

    Per clip: ``integrated_lufs`` and ``true_peak_dbfs`` (null with ``measured: false`` when
    Resolve measured nothing). Read-only. The analysis is of the clip AS PLACED: clip gain
    counts, and a mono file on a stereo track reads 3 dB louder than the file itself. It is a
    pre-render check, not a deliverable verdict: the loudness of an exported file is measured
    from the file.

    Args:
        item_ids: Unique ids of audio clips on the current timeline.
        standard: A loudness mode from ``cutmaster_get_normalize_audio_modes`` (not
            ``Sample Peak Program`` or ``True Peak``), for example ``EBU R128``.
    """
    if isinstance(item_ids, str) or not isinstance(item_ids, list) or not item_ids:
        raise ValueError("item_ids must be a non-empty list of unique ids.")
    _, project, _ = _boilerplate()
    tl = _current_timeline(project)
    loudness_modes = [m for m in _normalize_modes(tl) if m not in _PEAK_ONLY_MODES]
    if standard not in loudness_modes:
        raise ValueError(f"standard must be one of {loudness_modes}, got {standard!r}.")
    items = _audio_items(tl, item_ids)
    for item in items:
        _requires_method(item, "AnalyzeAudioLevels", "21.1.2")
    rows = [
        {"item_id": ref, **_analysis(it, standard)} for ref, it in zip(item_ids, items, strict=True)
    ]
    return json.dumps({"source": "Resolve AnalyzeAudioLevels", "items": rows}, indent=2)


# -- source channel mapping (21.1) -------------------------------------------

_MAPPING_CHANNELS = {
    "mono": 1,
    "stereo": 2,
    "lrc": 3,
    "lcr": 3,
    "lrcs": 4,
    "lcrs": 4,
    "quad": 4,
    "5.0": 5,
    "5.0_film": 5,
    "5.1": 6,
    "5.1_film": 6,
    "7.0": 7,
    "7.0_film": 7,
    "7.1": 8,
    "7.1_film": 8,
    **{f"adaptive_{n}": n for n in range(1, 37)},
}


def _mapping_item(item_id: str):
    _, project, _ = _boilerplate()
    tl = _current_timeline(project)
    item = _audio_items(tl, [item_id])[0]
    if not api_has(item, "GetSourceAudioChannelMapping"):
        raise ResolveError(
            "TimelineItem.GetSourceAudioChannelMapping is not available on this Resolve build.",
            code="VERSION_TOO_OLD",
            category="unsupported",
        )
    return item


def _read_mapping(item) -> tuple[str, dict]:
    raw = item.GetSourceAudioChannelMapping()
    if not isinstance(raw, str) or not raw:
        raise WriteNotApplied(f"Resolve returned no audio channel mapping ({raw!r}).")
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        raise WriteNotApplied(
            f"Resolve returned a mapping that is not JSON: {raw[:200]!r}"
        ) from exc
    return raw, parsed


@mcp.tool
@safe_resolve_call
def cutmaster_get_source_audio_channel_mapping(item_id: str) -> str:
    """Read how an audio clip's source channels map to its track (Resolve 21.1+).

    Returns the parsed mapping and the raw string (a valid argument for
    ``cutmaster_set_source_audio_channel_mapping``). ``track_mapping`` has one entry:
    ``channel_idx`` (one entry per channel of ``type``: 0 is unconnected, otherwise a 1-based
    index into the source channels, embedded ones first, then each linked clip), ``mute`` and
    ``type`` (mono, stereo, lrc, lcr, lrcs, lcrs, quad, 5.0, 5.1, 7.0, 7.1 with ``_film``
    variants, adaptive_1 to adaptive_36). A negative ``linked_audio`` offset plays that many
    samples of silence first; a positive one starts that many samples into the file.

    Args:
        item_id: Unique id of an audio clip on the current timeline.
    """
    raw, parsed = _read_mapping(_mapping_item(item_id))
    return json.dumps({"item_id": item_id, "mapping": parsed, "raw": raw}, indent=2)


def _validate_mapping(mapping, current: dict) -> dict:
    """The one-track ``track_mapping`` request, checked against the current source channels."""
    if isinstance(mapping, str):
        try:
            mapping = json.loads(mapping)
        except ValueError as exc:
            raise ValueError(f"mapping is not valid JSON: {exc}") from exc
    if not isinstance(mapping, dict) or not isinstance(mapping.get("track_mapping"), dict):
        raise ValueError("mapping must be an object with a 'track_mapping' object.")
    tracks = mapping["track_mapping"]
    if len(tracks) != 1:
        raise ValueError(
            f"track_mapping must hold exactly one track for a timeline item, got {len(tracks)}."
        )
    (name, track), *_ = tracks.items()
    if not isinstance(track, dict):
        raise ValueError(f"track_mapping[{name!r}] must be an object.")
    kind = track.get("type")
    if kind not in _MAPPING_CHANNELS:
        raise ValueError(f"track_mapping[{name!r}].type {kind!r} is not a valid channel type.")
    idx = track.get("channel_idx")
    if not isinstance(idx, list) or not all(_is_int(i) for i in idx):
        raise ValueError(f"track_mapping[{name!r}].channel_idx must be a list of whole numbers.")
    if len(idx) != _MAPPING_CHANNELS[kind]:
        raise ValueError(
            f"track_mapping[{name!r}].channel_idx has {len(idx)} entries, type {kind!r} needs "
            f"{_MAPPING_CHANNELS[kind]}."
        )
    physical = int(current.get("embedded_audio_channels") or 0) + sum(
        int(v.get("channels") or 0)
        for v in (current.get("linked_audio") or {}).values()
        if isinstance(v, dict)
    )
    # Resolve accepts an index past the last source channel and stores 0 (measured 21.2.1.7).
    if any(i < 0 or i > physical for i in idx):
        raise ValueError(
            f"track_mapping[{name!r}].channel_idx entries must be 0 (unconnected) or 1..{physical} "
            f"(the source has {physical} channel(s)); got {idx}."
        )
    if not isinstance(track.get("mute"), bool):
        raise ValueError(f"track_mapping[{name!r}].mute must be true or false.")
    return {"track_mapping": {name: {"channel_idx": idx, "mute": track["mute"], "type": kind}}}


@mcp.tool
@safe_resolve_call
def cutmaster_set_source_audio_channel_mapping(item_id: str, mapping: dict | str) -> str:
    """Set the source channel mapping of one audio clip (Resolve 21.1+).

    Only the ``track_mapping`` section counts (``embedded_audio_channels`` and ``linked_audio``
    are ignored), so the ``raw`` string from ``cutmaster_get_source_audio_channel_mapping``
    is a valid argument. It must hold exactly one track. Resolve stores an out-of-range
    ``channel_idx`` entry as 0 without complaint, so entries are checked against the source's
    channel count here. Read back and compared; ``previous`` is the old raw mapping.

    Args:
        item_id: Unique id of an audio clip on the current timeline.
        mapping: ``{"track_mapping": {"1": {"channel_idx": [2, 1], "mute": false, "type": "stereo"}}}``
            as an object or a JSON string.
    """
    item = _mapping_item(item_id)
    previous, current = _read_mapping(item)
    wanted = _validate_mapping(mapping, current)
    result = item.SetSourceAudioChannelMapping(json.dumps(wanted, separators=(",", ":")))
    if not result:
        raise WriteNotApplied(
            f"Resolve returned {result!r} for SetSourceAudioChannelMapping({wanted})."
        )
    _, after = _read_mapping(item)
    if after.get("track_mapping") != wanted["track_mapping"]:
        raise WriteNotApplied(
            f"mapping read back {after.get('track_mapping')}, not {wanted['track_mapping']}."
        )
    return json.dumps(
        {
            "item_id": item_id,
            "requested": wanted["track_mapping"],
            "readback": after["track_mapping"],
            "previous": previous,
            "verified": True,
        },
        indent=2,
    )


# -- speech generation (21.0) ------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_generate_speech(
    text: str,
    voice_model: str = "Female 1",
    custom_voice_file: str | None = None,
    speed: float | None = None,
    variation: float | None = None,
    pitch: float | None = None,
    generation_id: int | None = None,
    filename: str | None = None,
    add_to_timeline: bool = False,
    audio_track: int = 0,
    timecode: str | None = None,
) -> str:
    """Generate speech from text with Resolve's AI Speech Generator (Studio, Resolve 21.0+).

    Needs the "AI Speech Generator" Extra installed (this tool never installs it). The audio
    lands in the media pool's current bin as a WAV. Resolve adds it to the timeline unless told
    not to, so this tool always sends ``AddToTimeline`` explicitly. Out-of-range speed, variation
    and pitch are clipped silently by Resolve, so they are refused here. Resolve returns None
    (no reason) for a refused request: text over 350 characters, an unknown voice model or empty
    text.

    Args:
        text: 1 to 350 characters.
        voice_model: ``Female 1``, ``Male 1`` or ``Custom Voice`` (examples; there is no list call).
        custom_voice_file: Absolute path of the voice sample, required for ``Custom Voice``.
        speed: -10.0 to 10.0.
        variation: 0.0 to 1.0.
        pitch: -2.0 to 2.0.
        generation_id: Whole number above 0; the same id reproduces a take.
        filename: Base name of the generated file.
        add_to_timeline: Also place the clip on the current timeline.
        audio_track: With ``add_to_timeline``: 1-based audio track, 0 for a new track.
        timecode: With ``add_to_timeline``: where to place it (default: the playhead).
    """
    _require_studio("Speech generation")
    if not isinstance(text, str) or not 1 <= len(text) <= 350:
        raise ValueError("text must be 1 to 350 characters.")
    if not isinstance(voice_model, str) or not voice_model.strip():
        raise ValueError("voice_model is required.")
    if not isinstance(add_to_timeline, bool):
        raise ValueError(f"add_to_timeline must be true or false, got {add_to_timeline!r}.")
    if timecode is not None and not add_to_timeline:
        raise ValueError("timecode only applies with add_to_timeline=True.")
    if not _is_int(audio_track) or audio_track < 0:
        raise ValueError(f"audio_track must be a whole number >= 0, got {audio_track!r}.")
    if filename is not None and (
        not isinstance(filename, str) or not filename.strip() or "/" in filename or "\\" in filename
    ):
        raise ValueError("filename must be a plain name without path separators.")
    if generation_id is not None and (not _is_int(generation_id) or generation_id < 1):
        raise ValueError(f"generation_id must be a whole number above 0, got {generation_id!r}.")
    settings: dict = {
        "TextInput": text,
        "VoiceModel": voice_model,
        "AddToTimeline": add_to_timeline,
    }
    if voice_model == "Custom Voice":
        if not custom_voice_file or not os.path.isabs(custom_voice_file):
            raise ValueError("Custom Voice needs custom_voice_file, an absolute path.")
        if not os.path.isfile(custom_voice_file):
            raise ValueError(f"custom_voice_file does not exist: {custom_voice_file}")
        settings["CustomVoiceFile"] = custom_voice_file
    elif custom_voice_file is not None:
        raise ValueError("custom_voice_file only applies with voice_model='Custom Voice'.")
    for key, value, label, lo, hi in (
        ("Speed", speed, "speed", -10.0, 10.0),
        ("Variation", variation, "variation", 0.0, 1.0),
        ("Pitch", pitch, "pitch", -2.0, 2.0),
    ):
        if value is not None:
            settings[key] = _number(value, label, lo, hi)
    if generation_id is not None:
        settings["GenerationID"] = generation_id
    if filename is not None:
        settings["Filename"] = filename
    if add_to_timeline:
        settings["AudioTrack"] = audio_track

    resolve, project, _ = _boilerplate()
    tl = _current_timeline(project)
    _requires_method(project, "GenerateSpeech", "21.0")
    if api_has(resolve, "GetExtrasPackages"):
        for pack in resolve.GetExtrasPackages() or []:
            is_speech = isinstance(pack, dict) and "speech" in str(pack.get("name", "")).lower()
            if is_speech and pack.get("status") != "installed":
                raise ResolveError(
                    f"The '{pack.get('name')}' Extra is {pack.get('status')}; install it in "
                    "Resolve before generating speech.",
                    code="EXTRA_NOT_INSTALLED",
                    category="unsupported",
                )
    project_name, timeline_id = project.GetName(), tl.GetUniqueId()
    before = _count_audio_items(tl)
    clip = (
        project.GenerateSpeech(settings, timecode) if timecode else project.GenerateSpeech(settings)
    )
    if isinstance(clip, str):
        raise WriteNotApplied(f"Resolve refused GenerateSpeech: {clip}")
    if not clip:
        raise WriteNotApplied(
            "Resolve returned None for GenerateSpeech (no reason given). Check the text length "
            "(max 350), the voice model name and that the AI Speech Generator Extra is installed."
        )
    now = project.GetCurrentTimeline()
    if project.GetName() != project_name or now is None or now.GetUniqueId() != timeline_id:
        raise WriteNotApplied("GenerateSpeech changed the current project or timeline.")
    placed = _count_audio_items(now) - before
    if placed != (1 if add_to_timeline else 0):
        raise WriteNotApplied(
            f"{placed} audio item(s) were added to the timeline, expected {int(add_to_timeline)}."
        )
    return json.dumps(
        {
            "clip": clip.GetName(),
            "clip_id": clip.GetUniqueId(),
            "file": compat.get_clip_property(clip, "File Path"),
            "added_to_timeline": add_to_timeline,
            "verified": True,
        },
        indent=2,
    )


# -- boundary report ---------------------------------------------------------

_BOUNDARY_METHODS = (
    ("Resolve", "GetFairlightPresets"),
    ("Resolve", "GetExtrasPackages"),
    ("Project", "ApplyFairlightPresetToCurrentTimeline"),
    ("Project", "GenerateSpeech"),
    ("Project", "InsertAudioToCurrentTrackAtPlayhead"),
    ("Project", "GetAudioRenderFormats"),
    ("Project", "GetAudioRenderCodecs"),
    ("Timeline", "GetVoiceIsolationState"),
    ("Timeline", "SetVoiceIsolationState"),
    ("Timeline", "GetNormalizeAudioModes"),
    ("Timeline", "NormalizeAudioLevel"),
    ("Timeline", "GetTrackSubType"),
    ("TimelineItem", "GetVoiceIsolationState"),
    ("TimelineItem", "SetVoiceIsolationState"),
    ("TimelineItem", "AnalyzeAudioLevels"),
    ("TimelineItem", "RippleDeleteSilence"),
    ("TimelineItem", "GetSourceAudioChannelMapping"),
    ("TimelineItem", "SetSourceAudioChannelMapping"),
    ("MediaPoolItem", "GetAudioMapping"),
    ("MediaPoolItem", "SetAudioMapping"),
)

_BOUNDARY_LIMITS = (
    "No track volume, track fader, EQ, automation or FairlightFX method (the only track calls are count, name, sub type, enable and lock).",
    "No AI Audio Assistant method.",
    "No per-clip mono/stereo conversion; the only audio-attribute copy is the audioVolume/audioPlugins/audioEqualizer flags of TimelineItem.CopyAttributes.",
    "GetFairlightPresets returns a dict (empty on 21.2.1.7); presets can only be saved in the Fairlight UI, and the applied preset cannot be read back.",
    "InsertAudioToCurrentTrackAtPlayhead lands on the track selected in the Fairlight UI, which the API cannot choose or read.",
    "Audio item lists include cross-fades (GetType() is 'transition').",
)


def _first_audio_clip(tl):
    for i in range(1, (tl.GetTrackCount("audio") or 0) + 1):
        items = tl.GetItemListInTrack("audio", i) or []
        for item, kind in zip(items, classify_items(items, "audio"), strict=True):
            if kind == "clip":
                return item
    return None


@mcp.tool
@safe_resolve_call
def cutmaster_audio_boundary_report() -> str:
    """Report which audio operations this Resolve build and the current timeline support.

    Read-only. Lists the build, whether each audio method exists (``callable`` and listed in
    ``dir``), the AI Speech Generator Extra's status, per audio track the sub type, enabled and
    locked state, item counts and (Studio) voice isolation, and the limits the API has.
    """
    resolve, project, _ = _boilerplate()
    tl = _current_timeline(project)
    sample = _first_audio_clip(tl)
    objects = {
        "Resolve": resolve,
        "Project": project,
        "Timeline": tl,
        "TimelineItem": sample,
        "MediaPoolItem": sample.GetMediaPoolItem() if sample else None,
    }
    methods = {}
    for owner, name in _BOUNDARY_METHODS:
        obj = objects[owner]
        methods[f"{owner}.{name}"] = api_has(obj, name) if obj is not None else None
    studio = is_studio()
    tracks = []
    for i in range(1, (tl.GetTrackCount("audio") or 0) + 1):
        rows = _track_rows(tl, i)
        kinds: dict = {}
        for row in rows:
            kinds[row["kind"]] = kinds.get(row["kind"], 0) + 1
        tracks.append(
            {
                "index": i,
                "name": tl.GetTrackName("audio", i),
                "sub_type": tl.GetTrackSubType("audio", i)
                if api_has(tl, "GetTrackSubType")
                else None,
                "enabled": tl.GetIsTrackEnabled("audio", i)
                if api_has(tl, "GetIsTrackEnabled")
                else None,
                "locked": tl.GetIsTrackLocked("audio", i)
                if api_has(tl, "GetIsTrackLocked")
                else None,
                "items_by_kind": kinds,
                "voice_isolation": tl.GetVoiceIsolationState(i)
                if studio and api_has(tl, "GetVoiceIsolationState")
                else None,
            }
        )
    speech = None
    if api_has(resolve, "GetExtrasPackages"):
        speech = next(
            (
                {"name": p.get("name"), "status": p.get("status")}
                for p in resolve.GetExtrasPackages() or []
                if isinstance(p, dict) and "speech" in str(p.get("name", "")).lower()
            ),
            None,
        )
    return json.dumps(
        {
            "build": resolve.GetVersionString(),
            "studio": studio,
            "methods": methods,
            "methods_note": "null: no audio clip on the timeline to probe the item-level methods",
            "speech_generator_extra": speech,
            "audio_tracks": tracks,
            "limits": list(_BOUNDARY_LIMITS),
        },
        indent=2,
    )
