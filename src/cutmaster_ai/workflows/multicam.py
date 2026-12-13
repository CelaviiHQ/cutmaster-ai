"""Multicam helpers — ``AutoSyncAudio`` (native multicam creation is a later step).

Native multicam creation exists from Resolve 21.1:
``MediaPool.CreateMulticamClip(clips, multicamOptions) -> list[MediaPoolItem]``
("Creates Multicam clips from the specified MediaPoolItems and options";
Blackmagic's 21.1 changelog and 21.2.1 stub).  It is absent on the 21.0.0b.20
beta.  An earlier version of this module said no multicam creation exists; the
rejected name ``CreateMultiCamClipWithMediaItems`` is not a Resolve method, but
``CreateMulticamClip`` is.  Its wrapper, ``cutmaster_create_multicam_clip``
(L2-P-013), lives in ``tools/media_pool.py`` and says "needs Resolve >= 21.1"
below 21.1.  This module ships ``cutmaster_auto_sync_audio``.

Verified live on Resolve 21.2.1.7 and 21.0.0b.20 — see ``api_verification.md``.
"""

from __future__ import annotations

import json

from .. import compat
from ..config import mcp
from ..errors import InvalidAddress, safe_resolve_call
from ..resolve import _boilerplate, _require_studio
from ..tools.media_pool import _resolve_clips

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
        return json.dumps(
            {
                "dry_run": True,
                "sync_mode": mode_key,
                "settings": {str(k): v for k, v in settings.items()},
                "clips": listing,
                "already_linked": [r["name"] for r in listing if r["synced_audio"]],
            },
            indent=2,
        )

    result = media_pool.AutoSyncAudio(clips, settings)
    after = {c.GetUniqueId(): _sync_state(c) for c in clips}
    newly = [c.GetName() for c in clips if after[c.GetUniqueId()] != before[c.GetUniqueId()]]
    return json.dumps(
        {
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
        },
        indent=2,
    )
