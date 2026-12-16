"""Shared clip-info module for ``AppendToTimeline`` / ``CreateTimelineFromClips`` (L0-F-049).

Ruling 2: L0 owns this module; L3 (``L3-R-056``) and L8 (``L8-R-006``) import
it and neither imports the other's package for it.

Three steps, each usable alone:

1. :func:`normalize_append` / :func:`normalize_create` turn a MediaPoolItem, a
   dict, or a list of either into ``list[dict]`` in the canonical
   ``AppendClipInfo`` / ``CreateTimelineClipInfo`` shape (the 21.2.1 stub types
   only ``list[ClipInfo]``; the bare-list and variadic forms are deprecated and
   converted only by ``compat.append_to_timeline``).
2. :func:`validate_clip_infos` checks every row *before* Resolve is called.  One
   bad row refuses the whole batch and names the row and the rule.
3. :func:`check_result` compares what Resolve returned with what was requested.

No Resolve import: handles are arguments.  Frame conventions: ``recordFrame``
is timeline-absolute (see ``addressing.to_record_frame``); ``endFrame`` is
exclusive.

Error codes (on ``InvalidClipInfo.code``): ``EMPTY_BATCH``, ``INVALID_ROW``,
``MISSING_MEDIA_POOL_ITEM``, ``UNKNOWN_KEY``, ``INVALID_TRACK_INDEX``,
``TRACK_INDEX_OUT_OF_RANGE``, ``TRACK_LOCKED``, ``INVALID_MEDIA_TYPE``,
``INVALID_FRAME``, ``INVALID_RANGE``, ``RECORD_FRAME_BEFORE_START``,
``OVERLAP``, ``SUBTITLE_REFUSED``, ``RANGE_UNSUPPORTED_ON_BUILD``.  ``CLIP_NOT_IN_CURRENT_FOLDER`` is a warning, not an error:
CreateTimelineFromClips accepted clips from any bin on 21.2.1.7.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from typing import Any

from .errors import InvalidClipInfo, TimelineSwitchFailed, WriteNotApplied

log = logging.getLogger("cutmaster-ai")

APPEND_KEYS = ("mediaPoolItem", "startFrame", "endFrame", "mediaType", "trackIndex", "recordFrame")
CREATE_KEYS = ("mediaPoolItem", "startFrame", "endFrame", "recordFrame")

MAX_TRACKS = 32
MEDIA_VIDEO, MEDIA_AUDIO = 1, 2
_TYPE_NAMES = {MEDIA_VIDEO: "video", MEDIA_AUDIO: "audio"}

# Subtitle pool items abort Resolve on 21.0+ (L8-G-001); a frame-range append
# of an OGraf/Lottie item crashed below 21.1.2 (CHANGELOG 21.1.2).
SUBTITLE_FLOOR = "21.0"
RANGE_CRASH_FIXED_IN = "21.1.2"
_RANGE_CRASH_EXTS = (".ograf", ".lottie", ".json")


# ---------------------------------------------------------------------------
# 1. Normalise
# ---------------------------------------------------------------------------


def _normalize(clips: Any, allowed: tuple[str, ...], what: str) -> list[dict]:
    if clips is None:
        raise InvalidClipInfo(f"{what}: no clips given", code="EMPTY_BATCH")
    if isinstance(clips, dict) or not isinstance(clips, list | tuple):
        clips = [clips]
    if not clips:
        raise InvalidClipInfo(f"{what}: empty clip list", code="EMPTY_BATCH")
    rows: list[dict] = []
    for n, clip in enumerate(clips, 1):
        if isinstance(clip, dict):
            row = dict(clip)
        elif clip is None:
            raise InvalidClipInfo(
                f"row {n}: clip is None (unresolved media pool item)",
                code="MISSING_MEDIA_POOL_ITEM",
                row=n,
            )
        else:
            row = {"mediaPoolItem": clip}
        unknown = [k for k in row if k not in allowed]
        if unknown:
            raise InvalidClipInfo(
                f"row {n}: key(s) {sorted(unknown)} not accepted by {what}; "
                f"documented keys are {list(allowed)}",
                code="UNKNOWN_KEY",
                row=n,
            )
        if row.get("mediaPoolItem") is None:
            raise InvalidClipInfo(
                f"row {n}: mediaPoolItem is missing", code="MISSING_MEDIA_POOL_ITEM", row=n
            )
        rows.append(row)
    return rows


def normalize_append(clips: Any) -> list[dict]:
    """MediaPoolItem | dict | list of either -> ``list[AppendClipInfo]`` dicts."""
    return _normalize(clips, APPEND_KEYS, "AppendToTimeline")


def normalize_create(clips: Any) -> list[dict]:
    """Same for ``CreateTimelineFromClips`` (no ``trackIndex`` / ``mediaType``)."""
    return _normalize(clips, CREATE_KEYS, "CreateTimelineFromClips")


# ---------------------------------------------------------------------------
# 2. Validate
# ---------------------------------------------------------------------------


def _fail(n: int, code: str, message: str):
    return InvalidClipInfo(f"row {n}: {message}", code=code, row=n)


def _as_int(value: Any) -> int | None:
    """Int for an int or a digit string; None otherwise.  Bools are not ints here."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _frame(n: int, row: dict, key: str) -> int | None:
    if key not in row or row[key] is None:
        return None
    v = row[key]
    if isinstance(v, bool) or not isinstance(v, int | float) or v != int(v) or v < 0:
        raise _fail(
            n, "INVALID_FRAME", f"{key} must be a non-negative whole frame number, got {v!r}"
        )
    return int(v)


def _build_at_least(build: str | None, floor: str) -> bool | None:
    if not build:
        return None
    from .errors import compare_builds

    return compare_builds(build, floor) >= 0


def _clip_prop(mpi, name: str):
    from . import compat

    try:
        return compat.get_clip_property(mpi, name)
    except Exception:
        return None


def validate_clip_infos(
    tl,
    rows: Any,
    *,
    kind: str = "append",
    build: str | None = None,
    media_pool=None,
    warnings: list[str] | None = None,
) -> list[dict]:
    """Validate a batch against timeline ``tl``; return the coerced rows.

    ``kind`` is ``"append"`` or ``"create"``.  ``build`` is the connected
    Resolve build string (``None`` = unreadable, which is treated as 21.0+ for
    the subtitle guard and as old for the range guard).  For ``create`` pass
    ``media_pool`` so the current-folder rule can be checked; ``tl`` may be
    ``None`` for ``create`` (no timeline exists yet) in which case only the
    row-local rules run.  Non-fatal findings are appended to ``warnings``.

    One bad row raises ``InvalidClipInfo`` and nothing should be sent to Resolve.
    """
    if kind not in ("append", "create"):
        raise ValueError("kind must be 'append' or 'create'")
    normalize = normalize_append if kind == "append" else normalize_create
    rows = normalize(rows)
    warn = warnings if warnings is not None else []

    start_frame = 0
    if tl is not None:
        start_frame = int(tl.GetStartFrame() or 0)
    tl_fps = None
    if tl is not None:
        from . import compat

        try:
            tl_fps = float(compat.get_setting(tl, "timelineFrameRate"))
        except (TypeError, ValueError):
            tl_fps = None

    track_counts: dict[str, int] = {}

    def count(kind_name: str) -> int:
        if kind_name not in track_counts:
            track_counts[kind_name] = int(tl.GetTrackCount(kind_name) or 0)
        return track_counts[kind_name]

    occupied: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    out: list[dict] = []
    folder_ids: set[str] | None = None
    if kind == "create" and media_pool is not None:
        folder = media_pool.GetCurrentFolder()
        folder_ids = {c.GetUniqueId() for c in (folder.GetClipList() or [])} if folder else set()
    elif kind == "create":
        warn.append("current media-pool folder not checked (no media_pool given)")

    for n, src in enumerate(rows, 1):
        row = dict(src)
        mpi = row["mediaPoolItem"]

        # media type
        media_type = None
        if row.get("mediaType") is not None:
            media_type = _as_int(row["mediaType"])
            if media_type not in _TYPE_NAMES:
                raise _fail(
                    n,
                    "INVALID_MEDIA_TYPE",
                    f"mediaType must be 1 (video only) or 2 (audio only), got {row['mediaType']!r}",
                )
            row["mediaType"] = media_type

        # frames
        start = _frame(n, row, "startFrame")
        end = _frame(n, row, "endFrame")
        if start is not None and end is not None and end <= start:
            raise _fail(
                n,
                "INVALID_RANGE",
                f"endFrame ({end}) must be greater than startFrame ({start}); endFrame is exclusive",
            )
        rec = _frame(n, row, "recordFrame")
        if rec is not None and tl is not None and rec < start_frame:
            raise _fail(
                n,
                "RECORD_FRAME_BEFORE_START",
                f"recordFrame {rec} is before the timeline start frame {start_frame}; "
                "recordFrame is timeline-absolute (use addressing.to_record_frame)",
            )

        # track
        track = 1
        if kind == "append" and row.get("trackIndex") is not None:
            track = _as_int(row["trackIndex"])
            if track is None or track < 1:
                raise _fail(
                    n,
                    "INVALID_TRACK_INDEX",
                    f"trackIndex must be a 1-based whole number, got {row['trackIndex']!r}",
                )
            if track > MAX_TRACKS:
                raise _fail(
                    n,
                    "TRACK_INDEX_OUT_OF_RANGE",
                    f"trackIndex {track} exceeds the {MAX_TRACKS}-track limit",
                )
            row["trackIndex"] = track
            if tl is not None:
                types = [media_type] if media_type else [MEDIA_VIDEO, MEDIA_AUDIO]
                for t in types:
                    name = _TYPE_NAMES[t]
                    if track > count(name):
                        raise _fail(
                            n,
                            "TRACK_INDEX_OUT_OF_RANGE",
                            f"trackIndex {track} but the timeline has {count(name)} {name} "
                            f"track(s); out-of-range indexes land on track 1 and read back as verified",
                        )
                    if tl.GetIsTrackLocked(name, track):
                        raise _fail(n, "TRACK_LOCKED", f"{name} track {track} is locked")

        # overlap on one (media type, track)
        if rec is not None and start is not None and end is not None:
            width = end - start
            if tl_fps:
                try:
                    clip_fps = float(_clip_prop(mpi, "FPS"))
                except (TypeError, ValueError):
                    clip_fps = 0.0
                if clip_fps > 0 and abs(clip_fps - tl_fps) > 0.01:
                    from .addressing import source_frames_to_timeline

                    # Resolve floors a ranged append's placed length (measured 21.2.1.7)
                    width = source_frames_to_timeline(clip_fps, tl_fps, width)
            span = (rec, rec + width, n)
            for t in [media_type] if media_type else [MEDIA_VIDEO, MEDIA_AUDIO]:
                for lo, hi, other in occupied.setdefault((t, track), []):
                    if span[0] < hi and lo < span[1]:
                        raise _fail(
                            n,
                            "OVERLAP",
                            f"overlaps row {other} on {_TYPE_NAMES[t]} track {track} "
                            f"([{lo}, {hi}) vs [{span[0]}, {span[1]})); Resolve trims the later clip to the part that does not overlap",
                        )
                occupied[(t, track)].append(span)

        # pool-item rules
        ptype = _clip_prop(mpi, "Type")
        if isinstance(ptype, str) and "subtitle" in ptype.lower():
            ok = _build_at_least(build, SUBTITLE_FLOOR)
            if ok is None or ok:
                raise _fail(
                    n,
                    "SUBTITLE_REFUSED",
                    "a Subtitle media pool item aborts Resolve 21.0+ when appended "
                    "(or the build is unreadable); append an SRT through the subtitle tools",
                )
        if start is not None or end is not None:
            path = _clip_prop(mpi, "File Path")
            if (
                isinstance(path, str)
                and os.path.splitext(path)[1].lower() in _RANGE_CRASH_EXTS
                and _build_at_least(build, RANGE_CRASH_FIXED_IN) is not True
            ):
                raise _fail(
                    n,
                    "RANGE_UNSUPPORTED_ON_BUILD",
                    f"a startFrame/endFrame range on an OGraf/Lottie item crashed Resolve "
                    f"before {RANGE_CRASH_FIXED_IN}",
                )
        if tl_fps:
            clip_fps = _clip_prop(mpi, "FPS")
            try:
                if clip_fps and abs(float(clip_fps) - tl_fps) > 0.01:
                    warn.append(
                        f"row {n}: clip is {clip_fps} fps on a {tl_fps:g} fps timeline; "
                        "Resolve floors the duration"
                    )
            except (TypeError, ValueError):
                pass
        if folder_ids is not None:
            try:
                mid = mpi.GetUniqueId()
            except Exception:
                mid = None
            if mid is not None and mid not in folder_ids:
                # Research said CreateTimelineFromClips reads the *current* bin and returns None
                # for clips elsewhere.  Measured on 21.2.1.7 (L0-G-005 follow-up): it builds the
                # timeline from clips in any bin, whatever the current folder is, so this is a
                # warning for builds that were not re-measured, not an error.
                warn.append(
                    f"row {n}: the clip is not in the current media-pool folder; "
                    "CreateTimelineFromClips accepted that on 21.2.1.7"
                )
        out.append(row)
    return out


# ---------------------------------------------------------------------------
# 3. Check the result
# ---------------------------------------------------------------------------


def check_result(requested: int | Sequence, items) -> dict:
    """Compare a call's return with what was requested.

    Returns ``{requested, placed, short, empty_ids}``.  A falsy return or an
    empty list is an error (``WriteNotApplied``); a shorter one is
    ``short: True`` and the caller decides whether that is fatal.  Returned
    items can have empty ids: ``empty_ids`` lists their positions, and callers
    must re-enumerate with ``GetItemListInTrack`` rather than trust the return.
    """
    want = requested if isinstance(requested, int) else len(requested)
    if not items:
        raise WriteNotApplied(
            f"Resolve returned {items!r} for {want} requested clip(s); nothing was placed. "
            "Builds before 20.2.2 (audio-only trackIndex), 20.3.2 (no pool selection) and "
            "21.1.2 (OGraf/Lottie ranges) fail this way."
        )
    items = list(items)
    empty = []
    for i, it in enumerate(items):
        try:
            uid = it.GetUniqueId()
        except Exception:
            uid = None
        if not uid:
            empty.append(i)
    return {
        "requested": want,
        "placed": len(items),
        "short": len(items) < want,
        "empty_ids": empty,
    }


def current_timeline_unchanged(project, expected_id: str) -> bool:
    """Re-check, immediately before the call, that the current timeline is still ``expected_id``.

    ``AppendToTimeline`` writes to whichever timeline is current when it runs.
    Raises ``TimelineSwitchFailed`` when it is not; returns True otherwise.
    """
    current = project.GetCurrentTimeline()
    actual = current.GetUniqueId() if current else None
    if actual != expected_id:
        raise TimelineSwitchFailed(
            f"the current timeline changed to {actual!r} (expected {expected_id!r}); "
            "AppendToTimeline would write to the wrong timeline"
        )
    return True
