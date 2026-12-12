"""Append subclips with explicit source-frame ranges.

Wraps ``mediaPool.AppendToTimeline(clip_infos)`` in a typed helper that
accepts ``(media_pool_item_id, start_frame, end_frame, track_index,
media_type)`` segments. Phase 0 (v0_append_ranges.py) validated the underlying
API is frame-accurate.

Frame conventions (L8-R-007, measured live on 21.0.0b.20 in the v6 spike):

* ``start_frame`` / ``end_frame`` are **source** frames of the media pool item;
  ``end_frame`` is **exclusive** (duration = ``end_frame - start_frame``).
* ``record_frame`` is **timeline-absolute**: on a timeline whose start frame is
  107892, ``record_frame = 107892`` lands at the first frame. A value below
  ``Timeline.GetStartFrame()`` is refused.
"""

from __future__ import annotations

import json
import logging
from typing import Any, TypedDict

from ... import compat
from ...clipinfo import check_result, current_timeline_unchanged, validate_clip_infos
from ...config import mcp
from ...context import restoring_timeline
from ...errors import InvalidClipInfo, safe_resolve_call
from ...resolve import _boilerplate, _find_clip

log = logging.getLogger("cutmaster-ai.cutmaster.subclips")

MEDIA_TYPE = {"video": 1, "audio": 2}
_MEDIA_TYPES = ("video", "audio", "both")


class SubclipSegment(TypedDict, total=False):
    source_item_id: str  # required — uniquely identifies the media pool item
    start_frame: int  # required — inclusive, SOURCE-clip frame
    end_frame: int  # required — EXCLUSIVE, source-clip frame (duration = end - start)
    track_index: int  # 1-based; default 1; must exist and be unlocked
    media_type: str  # 'video' | 'audio' | 'both' (default 'both')
    record_frame: int  # optional — TIMELINE-ABSOLUTE frame (not relative to the
    # timeline start) for positioned placement. When set, Resolve places the
    # clip exactly there instead of appending sequentially. v6 layer
    # preservation uses this to place secondary-track items (V2+/A2+) inside
    # the cut; ``secondary_tracks.py`` adds ``new_tl.GetStartFrame()`` to the
    # frames it collects. Verified live: api_verification.md §"Phase 1.0 spike".


def append_subclips_with_ranges(
    project,
    media_pool,
    segments: list[SubclipSegment],
    *,
    timeline: Any = None,
    build: str | None = None,
) -> dict:
    """Append a batch of ranged subclips to a timeline.

    Each segment describes a range of a source clip to be appended. Linked
    audio follows the video by default (``media_type='both'``); pass
    ``'video'`` or ``'audio'`` to restrict.

    ``timeline`` names the target; ``None`` means the current timeline. When the
    target is not current it is switched to (the switch is proved by reading the
    current timeline's id back) and the starting timeline is restored afterwards.
    Immediately before ``AppendToTimeline`` the current timeline's id is checked
    again, because the call writes to whichever timeline is current.

    ``build`` is the connected Resolve version string, used by the clip-info
    guards for builds that abort on some appends (``None`` = unknown).

    Placement problems refuse the whole batch before anything is sent
    (``InvalidClipInfo`` with ``.code`` ``INVALID_TRACK_INDEX``,
    ``TRACK_INDEX_OUT_OF_RANGE``, ``TRACK_LOCKED``, ``INVALID_MEDIA_TYPE``,
    ``RECORD_FRAME_BEFORE_START``, ``OVERLAP``, ...). A segment that is
    structurally unusable (missing keys, inverted range, unknown source id) is
    skipped and reported in ``errors``; callers that need all-or-nothing treat a
    non-empty ``errors`` as failure (the executor does).

    A falsy return from Resolve raises ``WriteNotApplied``. A shorter return than
    requested is reported with ``short: true``.

    Returns:
        ``{"appended": <int>, "requested": <int>, "short": <bool>,
           "segments": [<per-segment debug>], "errors": [...], "warnings": [...],
           "items": [<placed TimelineItem objects>]}``
        Read ``GetStart()``, ``GetEnd()`` and ``GetTrackTypeAndIndex()`` from the
        items; their ids can be empty.
    """
    tl = timeline if timeline is not None else project.GetCurrentTimeline()
    if not tl:
        raise ValueError("No current timeline.")

    root = media_pool.GetRootFolder()
    clip_infos: list[dict] = []
    per_segment: list[dict] = []
    errors: list[str] = []
    warnings: list[str] = []

    for idx, seg in enumerate(segments):
        sid = seg.get("source_item_id")
        start = seg.get("start_frame")
        end = seg.get("end_frame")
        media_type = str(seg.get("media_type", "both")).lower()

        if sid is None or start is None or end is None:
            errors.append(f"segment[{idx}]: missing source_item_id/start/end")
            continue
        if end <= start:
            errors.append(f"segment[{idx}]: end_frame {end} <= start_frame {start}")
            continue
        if media_type not in _MEDIA_TYPES:
            raise InvalidClipInfo(
                f"segment[{idx}]: media_type must be one of {list(_MEDIA_TYPES)}, got "
                f"{seg.get('media_type')!r}",
                code="INVALID_MEDIA_TYPE",
                row=idx + 1,
            )

        mp_item = _find_clip(root, sid)
        if mp_item is None:
            errors.append(f"segment[{idx}]: source_item_id {sid} not found")
            continue

        info: dict = {
            "mediaPoolItem": mp_item,
            "startFrame": int(start),
            "endFrame": int(end),
            "trackIndex": seg.get("track_index", 1),
        }
        if media_type in ("video", "audio"):
            info["mediaType"] = MEDIA_TYPE[media_type]
        # 'both' omits mediaType entirely → Resolve appends V+linked A
        record_frame = seg.get("record_frame")
        if record_frame is not None:
            info["recordFrame"] = int(record_frame)

        clip_infos.append(info)
        per_segment.append(
            {
                "index": idx,
                "source_item_name": mp_item.GetName(),
                "start_frame": int(start),
                "end_frame": int(end),
                "frames": int(end) - int(start),
                "media_type": media_type,
                **({"record_frame": int(record_frame)} if record_frame is not None else {}),
            }
        )

    if not clip_infos:
        return {
            "appended": 0,
            "requested": 0,
            "short": False,
            "segments": per_segment,
            "errors": errors or ["no valid segments"],
            "warnings": warnings,
            "items": [],
        }

    rows = validate_clip_infos(tl, clip_infos, kind="append", build=build, warnings=warnings)
    for debug, row in zip(per_segment, rows, strict=True):
        debug["track_index"] = row["trackIndex"]

    with restoring_timeline(project, tl):
        current_timeline_unchanged(project, tl.GetUniqueId())
        items = compat.append_to_timeline(media_pool, rows)
    checked = check_result(len(rows), items)
    items = list(items)

    result = {
        "appended": len(items),
        "requested": checked["requested"],
        "short": checked["short"],
        "segments": per_segment,
        "errors": errors,
        "warnings": warnings,
        "items": items,
    }
    if checked["short"]:
        result["note"] = (
            f"Resolve returned {len(items)} item(s) for {checked['requested']} requested; "
            "check the timeline for the rest"
        )
    return result


# ---------------------------------------------------------------------------
# MCP wrapper
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_append_subclips_with_ranges(segments: list[dict]) -> str:
    """Append a batch of ranged subclips to the current timeline.

    Each segment must contain ``source_item_id``, ``start_frame``, and
    ``end_frame``. Optional ``track_index`` (default 1) and ``media_type``
    (``'video'``, ``'audio'``, or ``'both'``; default ``'both'``).

    Linked audio follows the video by default — pass ``media_type='video'``
    to restrict to V-only, or ``'audio'`` for A-only. ``start_frame`` and
    ``end_frame`` are source frames; ``end_frame`` is exclusive. Optional
    ``record_frame`` is a timeline-absolute frame (it must not be below the
    timeline's start frame, and ranges on one track must not overlap).

    The whole batch is refused when a track index is out of range or locked, a
    media type is unknown, or two placements overlap. A segment with missing
    keys, an inverted range or an unknown ``source_item_id`` is skipped and
    listed under ``errors``. Resolve returning nothing raises.

    Returns a JSON payload with ``appended`` (items Resolve returned),
    ``requested``, ``short`` (true when fewer came back than were asked for),
    per-segment debug, ``errors`` and ``warnings``.
    """
    resolve, project, mp = _boilerplate()
    try:
        build = resolve.GetVersionString()
    except Exception:
        build = None
    result = append_subclips_with_ranges(
        project,
        mp,
        segments,  # type: ignore[arg-type]
        build=build if isinstance(build, str) else None,
    )
    result.pop("items", None)
    return json.dumps(result)
