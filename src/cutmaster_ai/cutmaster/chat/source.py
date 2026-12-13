"""Reads of the source timeline for the chat cut: item rows, markers, the fingerprint.

The only module of the chat cut (besides :mod:`tools`) that touches a Resolve handle.  Every
function takes a timeline and reads; none writes.  Run them inside one gate hold.

The fingerprint is ``resolve_ops/timeline_fingerprint.py`` (L8-E-005), the same value
``execute_plan`` recomputes, so the chat digest and the executor agree on what "the timeline
changed" means.
"""

from __future__ import annotations

import logging
from typing import Any

from ... import addressing, compat
from ..media.frame_math import _source_fps, _timeline_fps, _timeline_start_frame
from ..resolve_ops.source_mapper import _item_clip_speed, item_source_in_frame
from ..resolve_ops.timeline_fingerprint import source_fingerprint

log = logging.getLogger("cutmaster-ai.cutmaster.chat.source")


def _call(obj: Any, name: str):
    method = getattr(obj, name, None)
    if not callable(method):
        return None
    try:
        return method()
    except Exception:
        return None


def _int_or_none(value) -> int | None:
    try:
        if isinstance(value, bool) or value in (None, ""):
            return None
        return int(float(str(value).replace(",", "")))
    except (TypeError, ValueError):
        return None


def timeline_facts(tl) -> dict:
    """Name, id, frame rate and start frame."""
    return {
        "name": _call(tl, "GetName"),
        "id": _call(tl, "GetUniqueId"),
        "fps": _timeline_fps(tl),
        "start_frame": _timeline_start_frame(tl),
    }


def read_video_items(tl, video_track: int, fps: float, start_frame: int) -> list[dict]:
    """One row per clip, generator or other non-transition item on the picked video track.

    ``cuttable`` is False, with a ``reason``, for an item ``resolve_segments`` would skip: no
    media pool item, an unreadable source in-point, or a speed at or below zero (a freeze, a
    reverse and a nested timeline all read that way).  Row ``index`` is 1-based, the item's
    position among the track's non-transition items.
    """
    items = tl.GetItemListInTrack("video", video_track) or []
    kinds = addressing.classify_items(items, "video")
    rows: list[dict] = []
    for item, kind in zip(items, kinds, strict=True):
        if kind == "transition":
            continue
        start, end = _int_or_none(_call(item, "GetStart")), _int_or_none(_call(item, "GetEnd"))
        if start is None or end is None:
            continue
        row: dict[str, Any] = {
            "index": len(rows) + 1,
            "id": _call(item, "GetUniqueId"),
            "name": _call(item, "GetName") or "",
            "kind": kind,
            "start_frame": start,
            "end_frame": end,
            "start_s": (start - start_frame) / fps,
            "end_s": (end - start_frame) / fps,
            "cuttable": True,
            "reason": None,
        }
        mp = _call(item, "GetMediaPoolItem")
        if mp is None:
            row.update(cuttable=False, reason=f"no media pool item ({kind})")
            rows.append(row)
            continue
        src_in = item_source_in_frame(item)
        speed = _item_clip_speed(item, mp)
        row.update(
            media_id=_call(mp, "GetUniqueId"),
            path=compat.get_clip_property(mp, "File Path") or None,
            source_in_frame=src_in,
            source_fps=_source_fps(mp, fallback=fps),
            speed=speed,
            source_total_frames=_int_or_none(compat.get_clip_property(mp, "Frames")),
        )
        if src_in is None:
            row.update(cuttable=False, reason="source in-point unreadable")
        elif speed <= 0:
            row.update(
                cuttable=False, reason="freeze, reverse or nested timeline (speed reads 0 or less)"
            )
        rows.append(row)
    return rows


def read_markers(tl, fps: float) -> list[list]:
    """``[at_s, color, name]`` for each timeline marker (Resolve keys them by frame from the start)."""
    try:
        marks = tl.GetMarkers() or {}
    except Exception:
        return []
    out = []
    for frame, info in sorted(marks.items(), key=lambda kv: float(kv[0])):
        info = info or {}
        out.append([round(float(frame) / fps, 2), info.get("color"), info.get("name") or ""])
    return out


def timeline_fingerprint(tl) -> str:
    """The L8-E-005 fingerprint of the live timeline (the one ``execute_plan`` compares)."""
    return source_fingerprint(tl)
