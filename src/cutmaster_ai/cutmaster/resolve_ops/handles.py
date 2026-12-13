"""Handle accounting for picked ranges (L8-E-016). Report-only: nothing is trimmed.

A pick that runs to the first or last frame of its source leaves no room for the editor to
extend it or for a J/L crossfade. For every resolved segment the head is ``source_in_frame``
and the tail is ``total - source_out_frame``, where ``total`` is the media pool clip's
``Frames`` property. Floors (upstream's): 8 frames of picture and 48 of audio per kept range.
A clip whose length cannot be read is ``unverified``, not clean.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from ... import compat

PICTURE_FLOOR_FRAMES = 8
AUDIO_FLOOR_FRAMES = 48


def _total_frames(clip: Any) -> int | None:
    """``GetClipProperty()["Frames"]`` as an int, ``None`` when absent or not a positive number.

    Read as the whole-dict form then indexed (the single-key form is deprecated, R-032) and
    without ``skipEmpty``, so a missing key reads as absent rather than as a different shape.
    """
    try:
        props = compat.get_clip_property(clip)
        raw = props.get("Frames") if isinstance(props, Mapping) else None
        total = int(float(str(raw).strip()))
    except Exception:
        return None
    return total if total > 0 else None


def check_handles(resolved: Iterable[Mapping[str, Any]], clips_by_id: Mapping[str, Any]) -> dict:
    """Head and tail frames of every resolved segment against the floors.

    ``{checked, findings: [...], unverified: [{what, why}]}``. A finding is ``{index,
    source_item_id, source_item_name, head_frames, tail_frames, floor, side}`` and exists
    when the head or tail is under the audio floor (48 frames); ``floor`` is ``picture`` when
    it is also under the picture floor (8), else ``audio``. ``side`` is ``head``, ``tail``
    or ``both``. A segment whose clip or length cannot be read is listed in ``unverified``.
    """
    findings: list[dict] = []
    unverified: list[dict] = []
    checked = 0
    totals: dict[str, int | None] = {}
    for index, seg in enumerate(resolved):
        sid = str(seg["source_item_id"])
        name = seg.get("source_item_name") or sid
        if sid not in totals:
            clip = clips_by_id.get(sid)
            totals[sid] = _total_frames(clip) if clip is not None else None
        total = totals[sid]
        if total is None:
            unverified.append(
                {
                    "what": f"handles of segment {index} ({name})",
                    "why": "the source clip's length (Frames) could not be read",
                }
            )
            continue
        checked += 1
        head = int(seg["source_in_frame"])
        tail = total - int(seg["source_out_frame"])
        short_head, short_tail = head < AUDIO_FLOOR_FRAMES, tail < AUDIO_FLOOR_FRAMES
        if not (short_head or short_tail):
            continue
        findings.append(
            {
                "index": index,
                "source_item_id": sid,
                "source_item_name": name,
                "head_frames": head,
                "tail_frames": tail,
                "floor": "picture"
                if head < PICTURE_FLOOR_FRAMES or tail < PICTURE_FLOOR_FRAMES
                else "audio",
                "side": "both" if short_head and short_tail else ("head" if short_head else "tail"),
            }
        )
    return {"checked": checked, "findings": findings, "unverified": unverified}
