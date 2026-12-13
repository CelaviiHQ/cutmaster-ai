"""Multicam helpers — ``AutoSyncAudio`` (native multicam creation is a later step).

Native multicam creation exists from Resolve 21.1:
``MediaPool.CreateMulticamClip(clips, multicamOptions) -> list[MediaPoolItem]``
("Creates Multicam clips from the specified MediaPoolItems and options";
Blackmagic's 21.1 changelog and 21.2.1 stub).  It is absent on the 21.0.0b.20
beta.  An earlier version of this module said no multicam creation exists; the
rejected name ``CreateMultiCamClipWithMediaItems`` is not a Resolve method, but
``CreateMulticamClip`` is.  Its wrapper, ``cutmaster_create_multicam_clip``
(L2-P-013), lives in ``tools/media_pool.py`` and says "needs Resolve >= 21.1"
below 21.1.  This module ships ``cutmaster_auto_sync_audio`` and, on top of both calls,
``cutmaster_build_multicam`` (L2-W-002).

Verified live on Resolve 21.2.1.7 and 21.0.0b.20 — see ``api_verification.md``.
"""

from __future__ import annotations

import json

from .. import compat
from ..config import mcp
from ..errors import InvalidAddress, WriteNotApplied, _requires_method, safe_resolve_call
from ..resolve import _boilerplate, _require_studio
from ..safety.destructive import register_destructive
from ..tools.media_pool import _resolve_clips, bin_path_of, create_multicam_clips

# ``cutmaster_build_multicam`` can run AutoSyncAudio, which moves audio links (as
# ``cutmaster_auto_sync_audio`` does): snapshot the project first.
register_destructive("build_multicam", rating="medium", snapshot="project")

# Friendly-name → Resolve constant suffix
_SYNC_MODES: dict[str, str] = {
    "waveform": "AUDIO_SYNC_WAVEFORM",
    "timecode": "AUDIO_SYNC_TIMECODE",
    # Measured on 21.2.1.7 (L2-P-022): each links the pair; they sync on the clips' mark in,
    # mark out and first marker.
    "in": "AUDIO_SYNC_IN",
    "out": "AUDIO_SYNC_OUT",
    "marker": "AUDIO_SYNC_MARKER",
}

_CHANNEL_KEYWORDS: dict[str, str] = {
    "auto": "AUDIO_SYNC_CHANNEL_AUTOMATIC",
    "automatic": "AUDIO_SYNC_CHANNEL_AUTOMATIC",
    "mix": "AUDIO_SYNC_CHANNEL_MIX",
}


def _resolve_constant(resolve, suffix: str, label: str) -> int | float:
    """Look up a Resolve constant at runtime; raise on miss.

    The constants are not in ``dir(resolve)`` but ``getattr`` returns them.  On
    21.2.1.7 they are non-None before a media pool is fetched (no lazy
    registration seen: ``AUDIO_SYNC_*``, ``MULTICAM_*``, ``MARKER_*`` all numbers);
    earlier builds were reported to read ``None`` until then, so keep calling
    ``_boilerplate()`` first.
    """
    value = getattr(resolve, suffix, None)
    if value is None:
        raise ValueError(
            f"Resolve constant '{suffix}' (for {label}) is not exposed on this Resolve build."
        )
    return value


def _clip_type(clip) -> str:
    return str(compat.get_clip_property(clip, "Type") or "").lower()


def _sync_state(clip) -> str:
    return str(compat.get_clip_property(clip, "Synced Audio") or "")


def _check_clip_mix(clips) -> None:
    """The list "must contain at least one video and one audio clip" (21.2.1 stub)."""
    types = [_clip_type(c) for c in clips]
    if not all(types):
        return  # a type that cannot be read is not evidence against the list
    if not any("video" in t for t in types) or not any(t == "audio" for t in types):
        names = [f"{c.GetName()} ({t})" for c, t in zip(clips, types, strict=True)]
        raise InvalidAddress(
            "AutoSyncAudio needs at least one video clip and one audio clip; got "
            + ", ".join(names)
        )


def _channel_value(resolve, channel, clips) -> int | float:
    if isinstance(channel, str):
        ch_key = channel.strip().lower()
        if ch_key in _CHANNEL_KEYWORDS:
            return _resolve_constant(
                resolve, _CHANNEL_KEYWORDS[ch_key], f"channel keyword '{ch_key}'"
            )
        try:
            value = int(ch_key)
        except ValueError as exc:
            raise ValueError(
                f"Invalid channel '{channel}'. Allowed: 'auto', 'mix', or a 1-based int."
            ) from exc
    else:
        value = int(channel)
    if value < 1:
        sentinels = {
            int(v)
            for v in (
                getattr(resolve, "AUDIO_SYNC_CHANNEL_AUTOMATIC", None),
                getattr(resolve, "AUDIO_SYNC_CHANNEL_MIX", None),
            )
            if v is not None
        }
        if value in sentinels:
            return value
        raise ValueError("Numeric channel must be >= 1 (or 'auto'/'mix').")
    counts = []
    for clip in clips:
        try:
            counts.append(int(float(compat.get_clip_property(clip, "Audio Ch"))))
        except (TypeError, ValueError):
            continue
    counts = [n for n in counts if n > 0]
    if counts and value > min(counts):
        raise ValueError(
            f"channel {value} is above the smallest audio channel count among the clips ({min(counts)})."
        )
    return value


@mcp.tool
@safe_resolve_call
def cutmaster_auto_sync_audio(
    clip_names: list[str] | None = None,
    sync_mode: str = "timecode",
    channel: int | str = "auto",
    retain_embedded_audio: bool = False,
    retain_video_metadata: bool = False,
    clip_ids: list[str] | None = None,
    dry_run: bool = False,
) -> str:
    """Sync audio across a list of media-pool clips.

    Wraps ``MediaPool.AutoSyncAudio([items], {audioSyncSettings})``. The list
    must contain at least one video clip and one audio clip (judged from each
    clip's ``Type`` property), and a minimum of two items total. Every clip is
    resolved first and one miss or ambiguous name fails the whole call.

    Resolve's return value is not trusted: the ``Synced Audio`` property of
    every clip is read before and after, and ``synced`` is true only when a
    property changed. A synced pair links audio to video: the call moves audio
    links, so a project snapshot first is prudent. Measured on 21.2.1.7: Resolve
    writes the link on the video clip only (its ``Synced Audio`` becomes the
    audio file's name, ``Audio Offset`` the shift in frames) and leaves the audio
    clip's property empty, so ``linked`` and ``newly_linked`` name video clips.
    Clip ``Type`` values are ``Video``, ``Audio`` and ``Video + Audio``.

    Args:
        clip_names: Names of media-pool clips (e.g. ``["cam_a.mp4", "lavalier.wav"]``);
            a name shared by two clips is an error listing both.
        sync_mode: ``timecode`` (default, as in Resolve — matches by source TC),
            ``waveform`` (matches audio waveforms), or ``in`` / ``out`` / ``marker`` (align the
            clips' mark in, mark out or first marker; set them first, see
            ``cutmaster_set_clip_marks``).
        channel: Waveform mode only: which audio channel to compare on, from 1 to
            the smallest channel count among the clips. ``auto`` (default of this
            tool; Resolve's own documented default is channel 1), ``mix``, or a
            positive int. Ignored in timecode mode.
        retain_embedded_audio: Keep the embedded audio on the video
            clip after sync (default False — embedded audio is removed
            after replacement).
        retain_video_metadata: Carry the source video's metadata onto
            the sync result (default False).
        clip_ids: Clip unique ids (preferred over names).
        dry_run: Resolve the clips, build the settings and report the plan with
            each clip's current ``Synced Audio`` value; call nothing.

    Returns JSON ``{synced, linked, newly_linked, already_linked, ...}``.
    """
    refs = list(clip_ids or []) + list(clip_names or [])
    if len(refs) < 2:
        raise ValueError("clip_names must contain at least 2 entries (≥1 video + ≥1 audio).")

    mode_key = sync_mode.strip().lower()
    if mode_key not in _SYNC_MODES:
        raise ValueError(f"Invalid sync_mode '{sync_mode}'. Allowed: {' / '.join(_SYNC_MODES)}.")

    _require_studio("AutoSyncAudio")
    resolve, _, media_pool = _boilerplate()  # before any resolve.AUDIO_SYNC_* read
    clips = _resolve_clips(media_pool, clip_ids, clip_names)
    if len(clips) < 2:
        raise InvalidAddress("the references resolve to fewer than 2 distinct clips")
    _check_clip_mix(clips)

    return json.dumps(
        auto_sync_clips(
            resolve,
            media_pool,
            clips,
            mode_key,
            channel,
            retain_embedded_audio,
            retain_video_metadata,
            dry_run,
        ),
        indent=2,
    )


def auto_sync_clips(
    resolve,
    media_pool,
    clips,
    mode_key: str,
    channel,
    retain_embedded_audio: bool,
    retain_video_metadata: bool,
    dry_run: bool,
) -> dict:
    """``AutoSyncAudio`` on resolved clips, judged by the ``Synced Audio`` property before and after.

    ``resolve`` must come from ``_boilerplate()`` (constants read ``None`` before it).  Returns
    the dict ``cutmaster_auto_sync_audio`` prints (``dry_run`` builds the plan and calls nothing).
    """
    # Build settings dict using runtime constant lookup.
    settings: dict = {
        _resolve_constant(resolve, "AUDIO_SYNC_MODE", "sync mode key"): _resolve_constant(
            resolve, _SYNC_MODES[mode_key], "sync mode value"
        ),
        _resolve_constant(
            resolve, "AUDIO_SYNC_RETAIN_EMBEDDED_AUDIO", "retain audio key"
        ): retain_embedded_audio,
        _resolve_constant(
            resolve, "AUDIO_SYNC_RETAIN_VIDEO_METADATA", "retain metadata key"
        ): retain_video_metadata,
    }
    # Only meaningful in waveform mode, but the README does not say the key is
    # rejected in timecode mode, so it is always sent.
    channel_value = _channel_value(resolve, channel, clips)
    settings[_resolve_constant(resolve, "AUDIO_SYNC_CHANNEL_NUMBER", "channel key")] = channel_value

    before = {c.GetUniqueId(): _sync_state(c) for c in clips}
    listing = [
        {
            "name": c.GetName(),
            "unique_id": c.GetUniqueId(),
            "type": compat.get_clip_property(c, "Type"),
            "synced_audio": before[c.GetUniqueId()],
        }
        for c in clips
    ]
    if dry_run:
        return {
            "dry_run": True,
            "sync_mode": mode_key,
            "settings": {str(k): v for k, v in settings.items()},
            "clips": listing,
            "already_linked": [r["name"] for r in listing if r["synced_audio"]],
        }

    result = media_pool.AutoSyncAudio(clips, settings)
    after = {c.GetUniqueId(): _sync_state(c) for c in clips}
    newly = [c.GetName() for c in clips if after[c.GetUniqueId()] != before[c.GetUniqueId()]]
    return {
        "synced": bool(newly),
        "resolve_returned": bool(result),
        "linked": [c.GetName() for c in clips if after[c.GetUniqueId()]],
        "newly_linked": newly,
        "already_linked": [
            c.GetName()
            for c in clips
            if before[c.GetUniqueId()] and after[c.GetUniqueId()] == before[c.GetUniqueId()]
        ],
        "clip_count": len(clips),
        "clips": [dict(row, synced_audio_after=after[row["unique_id"]]) for row in listing],
        "sync_mode": mode_key,
    }


def _clip_row(clip) -> dict:
    return {
        "name": clip.GetName(),
        "unique_id": clip.GetUniqueId(),
        "type": compat.get_clip_property(clip, "Type"),
    }


@mcp.tool
@safe_resolve_call
def cutmaster_build_multicam(
    clip_ids: list[str] | None = None,
    clip_names: list[str] | None = None,
    name: str = "",
    auto_sync_audio: bool = False,
    sync_mode: str = "timecode",
    channel: int | str = "auto",
    angle_sync_mode: str = "",
    audio_mode: str = "",
    angle_name_mode: str = "",
    start_timecode: str = "",
    frame_rate: float | None = None,
    dry_run: bool = False,
) -> str:
    """Stack camera angles (and an optional separate audio file) into a multicam clip in one call.

    Resolves every clip first, optionally syncs the audio with ``AutoSyncAudio`` (the same
    check-before-and-after as ``cutmaster_auto_sync_audio``), then ``CreateMulticamClip`` (Resolve
    21.1+) and checks each result is a ``Multicam`` item.  With ``auto_sync_audio`` the audio-only
    clips in the list are used for the sync and are not angles; every other clip is an angle, at
    least two.  The multicam clip lands in the current bin and the source clips stay where they
    are.  Syncing moves audio links, so the project is snapshotted first.  Flattening it on a
    timeline is ``cutmaster_flatten_multicam``.  ``dry_run`` returns the plan and changes nothing.

    Args:
        clip_ids: Clip unique ids (preferred): angles, plus the audio file when syncing.
        clip_names: Clip names (ambiguous names are an error).
        name: Multicam clip name.
        auto_sync_audio: Sync audio first (needs one audio-only clip and one video clip).
        sync_mode: AutoSyncAudio mode: ``timecode``, ``waveform``, ``in``, ``out`` or ``marker``.
        channel: Waveform sync only: audio channel, ``auto``, ``mix`` or a number from 1.
        angle_sync_mode: How the angles line up: ``timecode``, ``in``, ``out``, ``audio`` or ``marker``.
        audio_mode: ``source``, ``adaptive``, ``reference`` or ``all``.
        angle_name_mode: ``sequential``, ``angle``, ``camera``, ``clip`` or ``file``.
        start_timecode: e.g. ``01:00:00:00``.
        frame_rate: Frame rate of the multicam clip.
        dry_run: Report what would happen; call nothing that writes.
    """
    mode_key = sync_mode.strip().lower()
    if auto_sync_audio and mode_key not in _SYNC_MODES:
        raise ValueError(f"Invalid sync_mode '{sync_mode}'. Allowed: {' / '.join(_SYNC_MODES)}.")
    if auto_sync_audio:
        _require_studio("AutoSyncAudio")
    resolve, _, mp = _boilerplate()  # before any resolve constant is read
    _requires_method(mp, "CreateMulticamClip", "21.1")
    clips = _resolve_clips(mp, clip_ids, clip_names)
    if len(clips) < 2:
        raise InvalidAddress("the references resolve to fewer than 2 distinct clips")

    if auto_sync_audio:
        _check_clip_mix(clips)
        sync_only = [c for c in clips if _clip_type(c) == "audio"]
        angles = [c for c in clips if _clip_type(c) != "audio"]
    else:
        sync_only, angles = [], list(clips)
    if len(angles) < 2:
        raise InvalidAddress(
            f"a multicam clip needs at least two angles; {len(angles)} left after setting "
            f"{len(sync_only)} audio-only clip(s) aside for the sync"
        )
    options = dict(
        name=name,
        angle_sync_mode=angle_sync_mode,
        start_timecode=start_timecode,
        frame_rate=frame_rate,
        audio_mode=audio_mode,
        angle_name_mode=angle_name_mode,
    )

    plan = {
        "angles": [_clip_row(c) for c in angles],
        "sync_only": [_clip_row(c) for c in sync_only],
        "auto_sync_audio": auto_sync_audio,
        "placement": bin_path_of(mp, mp.GetCurrentFolder() or mp.GetRootFolder()),
    }
    if dry_run:
        if auto_sync_audio:
            plan["sync"] = auto_sync_clips(
                resolve, mp, clips, mode_key, channel, False, False, dry_run=True
            )
        return json.dumps({"dry_run": True, **plan}, indent=2)

    sync = None
    if auto_sync_audio:
        sync = auto_sync_clips(resolve, mp, clips, mode_key, channel, False, False, dry_run=False)
        if not sync["linked"]:
            raise WriteNotApplied(
                f"AutoSyncAudio linked no clip (Resolve returned {sync['resolve_returned']!r}); "
                "no multicam clip was made. Try another sync_mode or check the clips overlap.",
            )
    made = create_multicam_clips(resolve, mp, angles, **options)
    out = {**plan, "sync": sync, **made}
    if sync is not None:
        out["unlinked_angles"] = [c.GetName() for c in angles if c.GetName() not in sync["linked"]]
    return json.dumps(out, indent=2)
