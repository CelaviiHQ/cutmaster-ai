"""Source-timeline identity and fingerprint (L8-E-005).

Between analyze and execute an editor can trim the timeline (the Director's picks then map
to different content), rename it, or a second timeline can share its name. A run therefore
records the source timeline's unique id and a fingerprint of its cut structure; execute
recomputes both.

The fingerprint is blind to grades, markers, names and transitions by construction: it
hashes only ``(track_type, track_index, start, end, media_pool_id, source_in)`` for the
video and audio items, positions relative to the timeline start, sorted, together with the
item count and the total frames.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from typing import Any

from ... import addressing
from ...errors import AmbiguousAddress, api_has
from .source_mapper import item_source_in_frame

Row = tuple[str, int, int | None, int | None, str, int | None]


def fingerprint(rows: Iterable[Sequence[Any]]) -> str:
    """16 hex characters (sha1) over sorted ``(track_type, track_index, start, end,
    media_pool_id, source_in)`` rows, the row count and the total frames.

    ``source_in`` is ``None`` for an item that is not media-backed and ``media_pool_id`` is
    ``""`` for one with no media pool item. Pure: the same rows give the same value in any
    order.
    """
    normal = sorted((str(r[0]), int(r[1]), r[2], r[3], str(r[4] or ""), r[5]) for r in rows)
    total = sum((r[3] - r[2]) for r in normal if r[2] is not None and r[3] is not None)
    payload = json.dumps([normal, len(normal), total], separators=(",", ":"), default=str)
    return hashlib.sha1(payload.encode(), usedforsecurity=False).hexdigest()[:16]


def timeline_rows(tl: Any) -> list[Row]:
    """The fingerprint rows of ``tl``: video and audio items, transitions left out.

    Transitions are excluded through ``addressing.classify_items`` (the one classifier,
    ruling 3), so a transition edit alone does not read as a re-cut. Positions are relative
    to the timeline start so a start-timecode change is not a re-cut either.
    """
    tl_start = addressing.timeline_start_frame(tl)
    rows: list[Row] = []
    for track_type in ("video", "audio"):
        for index in range(1, int(tl.GetTrackCount(track_type) or 0) + 1):
            listed = tl.GetItemListInTrack(track_type, index) or []
            kinds = addressing.classify_items(listed, track_type)
            for item, kind in zip(listed, kinds, strict=True):
                if kind == "transition":
                    continue
                start, end = item.GetStart(), item.GetEnd()
                pool = item.GetMediaPoolItem()
                rows.append(
                    (
                        track_type,
                        index,
                        None if start is None else int(start) - tl_start,
                        None if end is None else int(end) - tl_start,
                        str(pool.GetUniqueId()) if pool else "",
                        item_source_in_frame(item),
                    )
                )
    return rows


def source_fingerprint(tl: Any) -> str:
    """:func:`fingerprint` of a live timeline."""
    return fingerprint(timeline_rows(tl))


def find_timeline(project: Any, timeline_id: str | None, name: str | None) -> Any | None:
    """The source timeline: by id when the run has one, else by name.

    Where ``Project.GetTimelineFromUniqueId`` is callable (21.2.1, stub only) the id lookup
    is that one call; otherwise it is a walk over ``GetTimelineByIndex``. An id that no
    longer resolves falls back to the name. A name that matches more than one timeline
    raises ``AmbiguousAddress`` listing the ids instead of picking the first. ``None`` when
    nothing matches.
    """
    if timeline_id:
        if api_has(project, "GetTimelineFromUniqueId"):
            try:
                tl = project.GetTimelineFromUniqueId(timeline_id)
            except Exception:
                tl = None
            if tl:
                return tl
        else:
            for tl in addressing.list_timelines(project):
                if _uid(tl) == timeline_id:
                    return tl
    if not name:
        return None
    named = [tl for tl in addressing.list_timelines(project) if _name(tl) == name]
    if len(named) > 1:
        ids = [_uid(tl) for tl in named]
        raise AmbiguousAddress(
            f"timeline name {name!r} matches {len(named)} timelines (ids: {ids}); "
            "re-run analyze so the run records the id",
            candidates=ids,
        )
    return named[0] if named else None


def _uid(tl: Any) -> str | None:
    try:
        return tl.GetUniqueId()
    except Exception:
        return None


def _name(tl: Any) -> str | None:
    try:
        return tl.GetName()
    except Exception:
        return None
