"""Address Resolve objects by id, path, name or index (L0-F-016, F-017, F-041).

Principles: ids first, all-or-nothing plurals, ambiguity is an error that lists
the candidates, and addressing a timeline never switches Resolve's current one
unless the call you are about to make needs it (AP-5).

Public API
----------
Timelines
    ``list_timelines(project)``, ``resolve_timeline(project, ref)``,
    ``use_timeline(project, ref, calls=())`` (context manager)
Media pool
    ``walk_clips(folder)``, ``resolve_clip(media_pool, ref)``,
    ``resolve_clips(media_pool, refs)``, ``enumerate_bins(media_pool)``,
    ``resolve_bin(media_pool, ref, allow_root=False)``
Timeline items
    ``resolve_item(timeline, ref)``, ``resolve_items(timeline, refs, track_type=None)``,
    ``classify_item(item, ...)``, ``classify_items(items, track_type)``
Frame spaces (F-017)
    ``timeline_start_frame``, ``to_record_frame``, ``to_marker_frame``,
    ``end_exclusive``, ``duration_frames``, ``source_frames_to_timeline``
Timecode (F-041)
    ``frames_to_timecode``, ``timecode_to_frames``, ``timeline_frame_rate``,
    ``timeline_drop_frame``

Item indexes in ``(track_type, track_index, item_index)`` tuples are the
position in ``GetItemListInTrack`` and are **1-based** like every tool-facing
index (``item_index=1`` is the first item on the track); ``0`` is refused with
``item_index_below_one``'s message.  Track indexes are 1-based too.
"""

from __future__ import annotations

import contextlib
import logging
import math
import re
from collections.abc import Iterable, Iterator, Sequence
from fractions import Fraction
from typing import Any

from .errors import (
    AddressNotFound,
    AmbiguousAddress,
    InvalidAddress,
    api_has,
)

log = logging.getLogger("cutmaster-ai")

TRACK_TYPES = ("video", "audio", "subtitle")


# ---------------------------------------------------------------------------
# Timelines
# ---------------------------------------------------------------------------


def list_timelines(project) -> list:
    """Every timeline, by walking ``GetTimelineByIndex(1..GetTimelineCount())``."""
    count = int(project.GetTimelineCount() or 0)
    out = []
    for i in range(1, count + 1):
        tl = project.GetTimelineByIndex(i)
        if tl:
            out.append(tl)
    return out


def resolve_timeline(project, ref):
    """Timeline by unique id, name or 1-based index.  Does not switch the current one.

    ``Project.GetTimelineByName`` is not in the 21.2.1 stub, so a name is a walk.
    Ids are tried first; a name that matches twice raises ``AmbiguousAddress``
    listing the ids.
    """
    if isinstance(ref, bool) or ref is None or ref == "":
        raise InvalidAddress(f"timeline reference {ref!r} is empty or not a string/int")
    if isinstance(ref, int):
        count = int(project.GetTimelineCount() or 0)
        if ref < 1 or ref > count:
            raise AddressNotFound(f"timeline index {ref} is outside 1..{count}", unresolved=[ref])
        tl = project.GetTimelineByIndex(ref)
        if not tl:
            raise AddressNotFound(f"timeline index {ref} returned nothing", unresolved=[ref])
        return tl
    if not isinstance(ref, str):
        raise InvalidAddress(
            f"timeline reference must be an id, name or index, got {type(ref).__name__}"
        )

    if api_has(project, "GetTimelineFromUniqueId"):
        try:
            tl = project.GetTimelineFromUniqueId(ref)
        except Exception:
            tl = None
        if tl:
            return tl
        timelines = list_timelines(project)
    else:
        timelines = list_timelines(project)
        for tl in timelines:
            if _safe(tl, "GetUniqueId") == ref:
                return tl

    named = [tl for tl in timelines if _safe(tl, "GetName") == ref]
    if len(named) == 1:
        return named[0]
    if len(named) > 1:
        ids = [_safe(tl, "GetUniqueId") for tl in named]
        raise AmbiguousAddress(
            f"timeline name {ref!r} matches {len(named)} timelines (ids: {ids}); address by id",
            candidates=ids,
        )
    raise AddressNotFound(f"no timeline with id or name {ref!r}", unresolved=[ref])


def _safe(obj, method: str):
    try:
        return getattr(obj, method)()
    except Exception:
        return None


def _follows_current(calls: Iterable[str] | None) -> bool:
    """Do any of ``calls`` act on the project's *current* timeline?

    Uses ``ledger.current_timeline.FOLLOWS_CURRENT`` (G-005).  Without the
    ledger data, or without a list of calls, assume yes: switching is the safe
    answer.
    """
    names = list(calls or [])
    if not names:
        return True
    try:
        from .ledger import current_timeline  # type: ignore[attr-defined]

        follows = set(current_timeline.FOLLOWS_CURRENT)
    except Exception:
        return True
    return any(name in follows for name in names)


@contextlib.contextmanager
def use_timeline(project, ref, calls: Iterable[str] | None = None):
    """Yield the addressed timeline handle.

    If any of ``calls`` (the Resolve method names the body will invoke) is in
    ``ledger.current_timeline.FOLLOWS_CURRENT``, the timeline is made current
    (proved by read-back) and the starting timeline is restored on exit, also
    when the body raises.  Otherwise nothing is switched.
    """
    from . import readback

    tl = resolve_timeline(project, ref)
    if not _follows_current(calls):
        yield tl
        return
    start = project.GetCurrentTimeline()
    target_id = _safe(tl, "GetUniqueId")
    start_id = _safe(start, "GetUniqueId") if start else None
    if start_id is not None and start_id == target_id:
        yield tl
        return
    readback.set_current_timeline_checked(project, tl)
    try:
        yield tl
    finally:
        if start is not None:
            try:
                readback.set_current_timeline_checked(project, start)
            except Exception as exc:  # restoring must not mask the body's error
                log.warning("could not restore the starting timeline: %s", exc)


# ---------------------------------------------------------------------------
# Media pool: clips
# ---------------------------------------------------------------------------


def walk_clips(folder, _path: str = "") -> Iterator[tuple[str, Any]]:
    """Depth-first ``(bin_path, clip)`` over a folder tree."""
    name = _safe(folder, "GetName") or ""
    here = f"{_path}/{name}" if _path else name
    for clip in folder.GetClipList() or []:
        yield here, clip
    for sub in folder.GetSubFolderList() or []:
        yield from walk_clips(sub, here)


def _clip_path(clip) -> str | None:
    from . import compat

    try:
        p = compat.get_clip_property(clip, "File Path")
    except Exception:
        return None
    return p if isinstance(p, str) and p else None


def _describe_clip(bin_path: str, clip) -> str:
    return f"{_safe(clip, 'GetName')} (id {_safe(clip, 'GetUniqueId')}, bin {bin_path})"


def _index_clips(media_pool) -> list[tuple[str, Any]]:
    return list(walk_clips(media_pool.GetRootFolder()))


def _match_clip(entries: list[tuple[str, Any]], ref: str):
    """The one clip for ``ref`` (id, then path, then name), or ``None``; ambiguity raises."""
    by_id = [c for _, c in entries if _safe(c, "GetUniqueId") == ref]
    if len(by_id) == 1:
        return by_id[0]
    if len(by_id) > 1:
        raise AmbiguousAddress(f"clip id {ref!r} matches {len(by_id)} clips", candidates=[ref])

    by_path = [(b, c) for b, c in entries if _clip_path(c) == ref]
    if len(by_path) == 1:
        return by_path[0][1]
    if len(by_path) > 1:
        raise AmbiguousAddress(
            f"file path {ref!r} matches {len(by_path)} clips: "
            + "; ".join(_describe_clip(b, c) for b, c in by_path),
            candidates=[_safe(c, "GetUniqueId") for _, c in by_path],
        )

    # Name: the exact filename wins over a stem; the two never share a key.
    exact = [(b, c) for b, c in entries if _safe(c, "GetName") == ref]
    pool = exact
    if not pool:
        pool = [(b, c) for b, c in entries if _stem(_safe(c, "GetName")) == ref]
    if len(pool) == 1:
        return pool[0][1]
    if len(pool) > 1:
        raise AmbiguousAddress(
            f"clip name {ref!r} matches {len(pool)} clips: "
            + "; ".join(_describe_clip(b, c) for b, c in pool)
            + "; address by id",
            candidates=[_safe(c, "GetUniqueId") for _, c in pool],
        )
    return None


def _stem(name: str | None) -> str | None:
    if not name:
        return None
    return name.rsplit(".", 1)[0] if "." in name else name


def resolve_clip(media_pool, ref):
    """One media pool clip by id, file path or name.  Raises if absent or ambiguous."""
    if not isinstance(ref, str) or not ref:
        raise InvalidAddress(f"clip reference must be a non-empty string, got {ref!r}")
    clip = _match_clip(_index_clips(media_pool), ref)
    if clip is None:
        raise AddressNotFound(f"no clip with id, path or name {ref!r}", unresolved=[ref])
    return clip


def resolve_clips(media_pool, refs: Sequence[str]) -> list:
    """All-or-nothing plural of :func:`resolve_clip`.

    An empty list or a bare string raises ``InvalidAddress`` (never an empty
    call to ``MoveClips``/``RelinkClips``/``ExportMetadata``); any unresolved
    ref raises ``AddressNotFound(unresolved=[...])``.
    """
    if isinstance(refs, str) or not isinstance(refs, list | tuple):
        raise InvalidAddress("clip references must be a list of strings, not a bare value")
    if not refs:
        raise InvalidAddress("clip reference list is empty")
    entries = _index_clips(media_pool)
    found, missing = [], []
    for ref in refs:
        if not isinstance(ref, str) or not ref:
            raise InvalidAddress(f"clip reference must be a non-empty string, got {ref!r}")
        clip = _match_clip(entries, ref)
        if clip is None:
            missing.append(ref)
        else:
            found.append(clip)
    if missing:
        raise AddressNotFound(
            f"{len(missing)} clip reference(s) not found: {missing}", unresolved=missing
        )
    return found


# ---------------------------------------------------------------------------
# Media pool: bins
# ---------------------------------------------------------------------------


def enumerate_bins(media_pool) -> list[tuple[str, Any]]:
    """Every bin as ``(path, folder)``; the root is ``"Master"`` (its own name)."""
    out: list[tuple[str, Any]] = []

    def visit(folder, prefix: str) -> None:
        name = _safe(folder, "GetName") or ""
        path = f"{prefix}/{name}" if prefix else name
        out.append((path, folder))
        for sub in folder.GetSubFolderList() or []:
            visit(sub, path)

    visit(media_pool.GetRootFolder(), "")
    return out


def resolve_bin(media_pool, ref: str, allow_root: bool = False):
    """A bin by unique id, ``/`` path or name.

    The root is refused unless ``allow_root``.  The leading root name is
    tolerated (``Master/Footage/Day1`` and ``Footage/Day1`` are the same bin).
    An ambiguous name lists every candidate path.
    """
    if not isinstance(ref, str) or not ref.strip():
        raise InvalidAddress(f"bin reference must be a non-empty string, got {ref!r}")
    root = media_pool.GetRootFolder()
    bins = enumerate_bins(media_pool)
    root_name = _safe(root, "GetName") or "Master"
    root_id = _safe(root, "GetUniqueId")

    def accept(folder):
        is_root = folder is root or (
            root_id is not None and _safe(folder, "GetUniqueId") == root_id
        )
        if is_root and not allow_root:
            raise InvalidAddress("the root bin is not allowed here; name a sub-bin")
        return folder

    by_id = [f for _, f in bins if _safe(f, "GetUniqueId") == ref]
    if len(by_id) == 1:
        return accept(by_id[0])

    cleaned = ref.strip().strip("/")
    if cleaned in ("", root_name):
        return accept(root)
    if "/" in cleaned:
        parts = cleaned.split("/")
        if parts[0] == root_name:
            parts = parts[1:]
        target = "/".join([root_name, *parts])
        hits = [f for p, f in bins if p == target]
        if len(hits) == 1:
            return accept(hits[0])
        if len(hits) > 1:
            raise AmbiguousAddress(
                f"bin path {ref!r} matches {len(hits)} bins", candidates=[target]
            )
        raise AddressNotFound(f"no bin at path {ref!r}", unresolved=[ref])
    hits = [(p, f) for p, f in bins if _safe(f, "GetName") == cleaned]
    if len(hits) == 1:
        return accept(hits[0][1])
    if len(hits) > 1:
        paths = [p for p, _ in hits]
        raise AmbiguousAddress(
            f"bin name {ref!r} matches {len(hits)} bins: {paths}; give the full path",
            candidates=paths,
        )
    raise AddressNotFound(f"no bin named {ref!r}", unresolved=[ref])


# ---------------------------------------------------------------------------
# Timeline items
# ---------------------------------------------------------------------------


def _track_counts(timeline, track_type: str | None) -> Iterator[tuple[str, int]]:
    types = [track_type] if track_type else list(TRACK_TYPES)
    for t in types:
        if t not in TRACK_TYPES:
            raise InvalidAddress(f"track_type must be one of {TRACK_TYPES}, got {t!r}")
        for i in range(1, int(timeline.GetTrackCount(t) or 0) + 1):
            yield t, i


def _walk_items(timeline, track_type: str | None) -> Iterator[Any]:
    for t, i in _track_counts(timeline, track_type):
        yield from timeline.GetItemListInTrack(t, i) or []


def resolve_items(timeline, refs: Sequence[str], track_type: str | None = None) -> list:
    """All-or-nothing items by unique id, in the order given.

    One ``Timeline.GetItemsByUniqueIds`` call when it exists (21.2.1; ``None``
    marks a miss), otherwise a walk of every track of ``track_type`` (or of all
    types).  A miss raises ``AddressNotFound`` before any write is attempted;
    an empty list is refused.
    """
    if isinstance(refs, str) or not isinstance(refs, list | tuple):
        raise InvalidAddress("item references must be a list of unique ids")
    if not refs:
        raise InvalidAddress("item reference list is empty")
    for ref in refs:
        if not isinstance(ref, str) or not ref:
            raise InvalidAddress(f"item reference must be a unique id string, got {ref!r}")

    result: list | None = None
    if api_has(timeline, "GetItemsByUniqueIds"):
        try:
            got = timeline.GetItemsByUniqueIds(list(refs))
        except Exception:
            got = None
        if isinstance(got, list | tuple) and len(got) == len(refs):
            result = list(got)
    if result is None:
        index = {}
        for it in _walk_items(timeline, track_type):
            uid = _safe(it, "GetUniqueId")
            if uid:
                index[uid] = it
        result = [index.get(ref) for ref in refs]
    missing = [ref for ref, it in zip(refs, result, strict=True) if it is None]
    if missing:
        raise AddressNotFound(f"{len(missing)} item id(s) not found: {missing}", unresolved=missing)
    return result


def item_index_below_one(item_index) -> str:
    """The refusal text for a tool-facing item index under 1 (the one message every tool uses)."""
    return (
        f"Item index {item_index} is below 1. item_index is 1-based "
        "(1 = the first item on the track); pass timeline_item_id to address by id."
    )


def resolve_item(timeline, ref):
    """One timeline item by unique id or ``(track_type, track_index, item_index)``.

    The tuple uses a 1-based track index and a 1-based item position, with
    bounds checks.  An item index below 1 is refused with
    ``item_index_below_one``'s message.
    """
    if isinstance(ref, str):
        return resolve_items(timeline, [ref])[0]
    if isinstance(ref, tuple | list) and len(ref) == 3:
        track_type, track_index, item_index = ref
        if track_type not in TRACK_TYPES:
            raise InvalidAddress(f"track_type must be one of {TRACK_TYPES}, got {track_type!r}")
        if (
            isinstance(track_index, bool)
            or not isinstance(track_index, int)
            or isinstance(item_index, bool)
            or not isinstance(item_index, int)
        ):
            raise InvalidAddress("track_index and item_index must be integers")
        count = int(timeline.GetTrackCount(track_type) or 0)
        if track_index < 1 or track_index > count:
            raise AddressNotFound(
                f"{track_type} track {track_index} does not exist (1..{count})",
                unresolved=[ref],
            )
        items = timeline.GetItemListInTrack(track_type, track_index) or []
        if item_index < 1:
            raise AddressNotFound(item_index_below_one(item_index), unresolved=[ref])
        if item_index > len(items):
            raise AddressNotFound(
                f"item index {item_index} out of range (1..{len(items)}) on "
                f"{track_type} track {track_index}"
                if items
                else f"no items on {track_type} track {track_index}",
                unresolved=[ref],
            )
        return items[item_index - 1]
    raise InvalidAddress(
        "item reference must be a unique id or a (track_type, track_index, item_index) tuple"
    )


def classify_item(item, *, track_type: str | None = None, neighbours: tuple | None = None) -> str:
    """``'clip'``, ``'transition'``, ``'generator'`` or ``'subtitle'``.

    1. A lowercase ``GetType()`` (21.1+) decides when it names one of the kinds.
    2. A subtitle track holds subtitles.
    3. Geometry: an item with no media pool item that straddles the cut between
       its two neighbours (``neighbours=(previous, next)``, adjacent to each
       other) is a transition; an audio cross-fade has an empty name.  Any
       other item with no media pool item is a generator.
    4. Everything with a media pool item is a clip.

    Measured in G-015 on 21.2.1.7: ``GetItemListInTrack`` includes transitions, and
    ``GetType()`` says ``'transition'`` for them, ``'generator'`` for Solid Color, Text and
    Adjustment Clip items, ``'video'`` for media clips and a Fusion Composition clip, and
    ``'audio'`` for audio.  ``GetItemsByUniqueIds`` resolves a transition's id.  The geometry
    rule remains for builds whose items have no ``GetType``.
    """
    declared = None
    if api_has(item, "GetType"):
        with contextlib.suppress(Exception):
            declared = item.GetType()
    if isinstance(declared, str):
        low = declared.lower()
        if "transition" in low:
            return "transition"
        if "subtitle" in low:
            return "subtitle"
        if "generator" in low or "title" in low:
            return "generator"
    if track_type == "subtitle":
        return "subtitle"

    pool_item = _safe(item, "GetMediaPoolItem")
    if pool_item:
        return "clip"
    if neighbours and neighbours[0] is not None and neighbours[1] is not None:
        prev_end = _safe(neighbours[0], "GetEnd")
        next_start = _safe(neighbours[1], "GetStart")
        start, end = _safe(item, "GetStart"), _safe(item, "GetEnd")
        if (
            None not in (prev_end, next_start, start, end)
            and prev_end == next_start
            and start < prev_end < end
        ):
            return "transition"
    if track_type == "audio" and not (_safe(item, "GetName") or ""):
        return "transition"
    return "generator"


def classify_items(items: Sequence, track_type: str | None = None) -> list[str]:
    """:func:`classify_item` over a track's item list, with neighbours supplied."""
    kinds = []
    for i, it in enumerate(items):
        prev_ = items[i - 1] if i > 0 else None
        next_ = items[i + 1] if i + 1 < len(items) else None
        kinds.append(classify_item(it, track_type=track_type, neighbours=(prev_, next_)))
    return kinds


# ---------------------------------------------------------------------------
# Frame spaces (F-017)
# ---------------------------------------------------------------------------
#
#   absolute   a timeline frame number as Resolve reports it (GetStart, GetEnd,
#              recordFrame): starts at the timeline start frame (86400 for a
#              01:00:00:00 start at 24 fps).
#   relative   frames from the first frame of the timeline (marker frameId).
#   source     frames of the media file, in the media's own frame rate.
#
# GetEndFrame / endFrame are exclusive; duration is end - start.


def timeline_start_frame(tl) -> int:
    return int(tl.GetStartFrame() or 0)


def to_record_frame(tl, relative: int) -> int:
    """Relative frame -> timeline-absolute ``recordFrame``.

    Raises when the value is at or above the timeline start on a timeline that
    does not start at 0: it looks absolute already.
    """
    start = timeline_start_frame(tl)
    if start > 0 and relative >= start:
        raise InvalidAddress(
            f"{relative} is at or above the timeline start frame {start}: it looks like an "
            "absolute frame already; pass a frame relative to the timeline start"
        )
    return start + int(relative)


def to_marker_frame(tl, absolute: int, warnings: list[str] | None = None) -> int:
    """Timeline-absolute frame -> timeline-relative marker ``frameId``.

    Raises when the value is below the start (it looks relative already);
    warns (log, and ``warnings`` when given) when the result is outside
    ``[0, end - start)``.
    """
    start = timeline_start_frame(tl)
    if start > 0 and absolute < start:
        raise InvalidAddress(
            f"{absolute} is below the timeline start frame {start}: it looks like a relative "
            "frame already; pass a timeline-absolute frame"
        )
    rel = int(absolute) - start
    end = tl.GetEndFrame()
    if end is not None and not 0 <= rel < int(end) - start:
        msg = f"marker frame {rel} is outside the timeline [0, {int(end) - start})"
        log.warning(msg)
        if warnings is not None:
            warnings.append(msg)
    return rel


def end_exclusive(start: int, duration: int) -> int:
    """Exclusive end frame for a clip of ``duration`` frames starting at ``start``."""
    return int(start) + int(duration)


def duration_frames(start: int, end_exclusive_: int) -> int:
    return int(end_exclusive_) - int(start)


_NTSC = {
    23.976: Fraction(24000, 1001),
    29.97: Fraction(30000, 1001),
    47.952: Fraction(48000, 1001),
    59.94: Fraction(60000, 1001),
    119.88: Fraction(120000, 1001),
}


def _exact_fps(fps) -> Fraction:
    value = float(fps)
    for nominal, exact in _NTSC.items():
        if abs(value - nominal) < 0.005:
            return exact
    return Fraction(value).limit_denominator(1001)


def source_frames_to_timeline(source_fps, timeline_fps, n: int) -> int:
    """Source frames -> timeline frames, floored as Resolve does for mixed rates."""
    return math.floor(Fraction(int(n)) * _exact_fps(timeline_fps) / _exact_fps(source_fps))


# ---------------------------------------------------------------------------
# Timecode (F-041)
# ---------------------------------------------------------------------------

_TC_RE = re.compile(r"^\s*(\d{1,3})[:;](\d{1,2})[:;](\d{1,2})([:;])(\d{1,3})\s*$")


def _tc_base(fps, drop: bool) -> tuple[int, int]:
    """``(nominal frames per second, frames dropped per minute)``."""
    base = int(round(float(fps)))
    if base < 1:
        raise InvalidAddress(f"invalid frame rate {fps!r}")
    if not drop:
        return base, 0
    if base == 30:
        return base, 2
    if base == 60:
        return base, 4
    raise InvalidAddress(f"drop-frame timecode exists only at 29.97 and 59.94 fps, not {fps!r}")


def frames_to_timecode(frames: int, fps, drop: bool = False, start_frame: int = 0) -> str:
    """Timecode label of frame ``start_frame + frames``.

    With the default ``start_frame=0`` the number is a timeline-absolute frame
    count from 00:00:00:00 (86400 at 24 fps is ``01:00:00:00``).  Pass the
    timeline start frame to give a frame *relative* to the timeline start.
    Drop-frame (29.97, 59.94) drops frame numbers 0..1 (0..3 at 59.94) each
    minute except every tenth and writes ``;`` before the frames field.
    """
    base, df = _tc_base(fps, drop)
    n = int(frames) + int(start_frame)
    if n < 0:
        raise InvalidAddress(f"frame {n} is before 00:00:00:00")
    if df:
        per_min = base * 60 - df
        per_10min = base * 600 - 9 * df
        d, m = divmod(n, per_10min)
        n += 9 * df * d + (df * ((m - df) // per_min) if m >= df else 0)
    ff = n % base
    ss = (n // base) % 60
    mm = (n // (base * 60)) % 60
    hh = n // (base * 3600)
    sep = ";" if df else ":"
    return f"{hh:02d}:{mm:02d}:{ss:02d}{sep}{ff:02d}"


def timecode_to_frames(tc: str, fps, start_frame: int = 0, drop: bool | None = None) -> int:
    """Inverse of :func:`frames_to_timecode`.

    Separators ``:`` and ``;`` are interchangeable on input; ``drop=None``
    takes the drop-frame decision from a ``;`` before the frames field.
    Returns ``frame - start_frame``.
    """
    m = _TC_RE.match(str(tc))
    if not m:
        raise InvalidAddress(f"not a timecode: {tc!r}")
    hh, mm, ss, sep, ff = int(m[1]), int(m[2]), int(m[3]), m[4], int(m[5])
    if drop is None:
        drop = sep == ";"
    base, df = _tc_base(fps, drop)
    if ff >= base or ss > 59 or mm > 59:
        raise InvalidAddress(f"timecode {tc!r} has a field out of range at {fps} fps")
    total_min = hh * 60 + mm
    if df and ss == 0 and ff < df and total_min % 10 != 0:
        raise InvalidAddress(f"{tc!r} is a dropped label in drop-frame timecode")
    n = (hh * 3600 + mm * 60 + ss) * base + ff
    if df:
        n -= df * (total_min - total_min // 10)
    return n - int(start_frame)


def timeline_frame_rate(tl) -> float | None:
    """The timeline frame rate from its settings, or ``None`` when unreadable."""
    from . import compat

    try:
        return float(compat.get_setting(tl, "timelineFrameRate"))
    except (TypeError, ValueError):
        return None


def timeline_drop_frame(tl) -> bool | None:
    """The timeline's drop-frame flag (``timelineDropFrameTimecode``), ``None`` when unreadable.

    The key name is confirmed live by G-003; pass ``drop`` explicitly where
    this returns ``None``.
    """
    from . import compat

    value = compat.get_setting(tl, "timelineDropFrameTimecode")
    if value is None:
        return None
    return str(value).strip().lower() in ("1", "true")
