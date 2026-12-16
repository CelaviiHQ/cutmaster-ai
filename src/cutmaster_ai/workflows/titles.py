"""Title placement workflow (L5-W-001): a Fusion title or generator on a chosen track and frame.

``Insert*IntoTimeline`` takes no track, frame or duration.  Measured on 21.2.1.7: the call lands
on the *current* timeline at the playhead, on the source-patch track (V1), splits the item under
the playhead and ripples everything after it.  So inserting on the user's timeline is not a way to
put a title on V2: it cuts V1.

The route used here (nested) never inserts on the target timeline:

1. ``MediaPool.CreateEmptyTimeline`` makes an empty inner timeline (the new timeline is current);
2. the title goes in at its start, where there is nothing to split or ripple, and its text is set
   in the title's Fusion comp (a Fusion title has one; a built-in generator has none);
3. the inner timeline's media pool item is appended to the target timeline with
   ``MediaPool.AppendToTimeline`` and an explicit ``trackIndex`` and ``recordFrame``.

The placed item has no Fusion comp of its own; its text lives in the inner timeline and is shared
by every placement of that pool item (``cutmaster_set_title_text`` reaches it there).  A nested
timeline, never a compound clip: a compound clip hides the title's text from scripting.

Route A (insert on the target, then ``SetPosition``/``SetEnd``) is documented for 21.1.2 and
21.2.1 but its effect on V1 has not been measured, and the insert itself is destructive to V1
content at the playhead, so ``route="auto"`` resolves to the nested route.
"""

from __future__ import annotations

import contextlib
import json
import time

from .. import addressing, clipinfo, context, readback
from ..config import mcp
from ..errors import (
    InvalidAddress,
    InvalidClipInfo,
    ResolveVersionTooOld,
    TimelineNotFound,
    WriteNotApplied,
    api_has,
    safe_resolve_call,
)
from ..resolve import _boilerplate, _ser
from ..tools.fusion import find_title_tool, undo_group, write_input
from ..tools.timeline_edit import _trim
from ..tools.timeline_mgmt import _append_and_verify, _build_of
from ..utils import media

#: ``kind`` -> (the Insert call, a label for messages).
KINDS = {
    "title": ("InsertFusionTitleIntoTimeline", "Fusion title"),
    "generator": ("InsertFusionGeneratorIntoTimeline", "Fusion generator"),
}
ROUTES = ("auto", "nested")
MEDIA_VIDEO = 1  # AppendClipInfo mediaType: video only (no audio from the inner timeline)

VERIFICATION = (
    "structurally verified (track and extent read back from the target timeline); pass "
    "verify_render=True to compare a frame inside the extent before and after"
)


def _span_of(item) -> tuple[int, int]:
    return int(item.GetStart()), int(item.GetEnd())  # end is exclusive


def _video_snapshot(tl) -> dict[int, list[tuple[str, int, int]]]:
    """``{track: [(unique_id, start, end)]}`` for every video track."""
    out: dict[int, list[tuple[str, int, int]]] = {}
    for track in range(1, int(tl.GetTrackCount("video") or 0) + 1):
        rows = []
        for item in tl.GetItemListInTrack("video", track) or []:
            start, end = _span_of(item)
            rows.append((item.GetUniqueId(), start, end))
        out[track] = rows
    return out


def _check_target(tl, track_index: int, start: int, end: int, pool_id: str | None) -> None:
    """Refuse a missing or locked track and an overlap before anything is created."""
    count = int(tl.GetTrackCount("video") or 0)
    if track_index > count:
        raise InvalidClipInfo(
            f"video track {track_index} does not exist (the timeline has {count}); add the track "
            "first: an out-of-range trackIndex lands on track 1 and reads back as verified",
            code="TRACK_INDEX_OUT_OF_RANGE",
        )
    if tl.GetIsTrackLocked("video", track_index):
        raise InvalidClipInfo(f"video track {track_index} is locked", code="TRACK_LOCKED")
    for item in tl.GetItemListInTrack("video", track_index) or []:
        s, e = _span_of(item)
        if start < e and s < end:
            raise InvalidClipInfo(
                f"[{start}, {end}) overlaps '{item.GetName()}' on V{track_index} ([{s}, {e})): "
                "Resolve trims or drops the part that overlaps, silently",
                code="OVERLAP",
            )
    if pool_id is None:
        return
    for track in range(1, count + 1):  # one pool item's placements must not overlap on any track
        for item in tl.GetItemListInTrack("video", track) or []:
            mp = item.GetMediaPoolItem()
            if mp is not None and mp.GetUniqueId() == pool_id:
                s, e = _span_of(item)
                if start < e and s < end:
                    raise InvalidClipInfo(
                        f"[{start}, {end}) overlaps another placement of the same title on "
                        f"V{track} ([{s}, {e})): Resolve rejects overlapping placements of one "
                        "pool item silently",
                        code="OVERLAP",
                    )


def _park_at_start(tl) -> None:
    """The inner timeline's playhead on its first frame, which is where the insert lands."""
    readback.seek_verified(tl, addressing.timeline_start_frame(tl))


def _set_text(item, text: str, label: str) -> dict:
    if int(item.GetFusionCompCount() or 0) < 1:
        raise WriteNotApplied(
            f"the {label} has no Fusion comp, so its text cannot be set; use a Fusion title "
            "with a Text+ tool, or place it without text"
        )
    comp = item.GetFusionCompByIndex(1)
    if comp is None:
        raise WriteNotApplied(f"the {label}'s Fusion comp could not be loaded")
    tool = find_title_tool(comp)
    with undo_group(comp, "CutMaster place title text"):
        result = write_input(tool, "StyledText", text)
    if result.get("verified") is not True:
        raise WriteNotApplied(
            f"the title text did not read back as written (read {result.get('readback')!r})"
        )
    return result


def _fit_duration(inner, item, duration: int, title_name: str) -> int:
    """Make the inner title ``duration`` frames long when the template is shorter; returns its length."""
    start, end = _span_of(item)
    length = end - start
    if duration <= length:
        return length
    try:
        _trim(inner, item, "end", start + duration, False, False)
    except Exception as exc:
        raise InvalidClipInfo(
            f"'{title_name}' is {length} frames long and could not be extended to {duration} "
            f"({exc})",
            code="DURATION_TOO_LONG",
        ) from exc
    start, end = _span_of(item)
    return end - start


def _build_inner(project, mp, *, title_name: str, text: str, kind: str, duration: int) -> dict:
    """Create the inner timeline, put the title in it and size it; returns ``{inner, pool_item, ...}``.

    On any failure the empty inner timeline is deleted again (``discarded`` in the error text).
    """
    method, label = KINDS[kind]
    name = f"CM-Title-{time.time_ns()}"  # unique: a reused name is refused (None), or opened a dialog before 21.2.1
    inner = mp.CreateEmptyTimeline(name)
    if not inner:
        raise WriteNotApplied(
            f"CreateEmptyTimeline({name!r}) returned {inner!r}: the inner timeline was not created"
        )
    try:
        readback.set_current_timeline_checked(project, inner)
        _park_at_start(inner)
        if not api_has(inner, method):
            raise ResolveVersionTooOld(f"{method} is not available on this Resolve build")
        if inner.GetIsTrackLocked("video", 1):
            raise WriteNotApplied(
                "video track 1 of the inner timeline is locked", code="TRACK_LOCKED"
            )
        item = getattr(inner, method)(title_name)
        if not item:
            raise WriteNotApplied(
                f"{label} '{title_name}' was not inserted into the inner timeline "
                f"(Resolve returned {item!r}); check the template name"
            )
        text_result = _set_text(item, text, label) if text else None
        length = _fit_duration(inner, item, duration, title_name)
        pool_item = inner.GetMediaPoolItem()
        if pool_item is None:
            raise WriteNotApplied("the inner timeline has no media pool item to append")
    except BaseException as exc:
        discarded = _discard(mp, inner)
        note = f"the inner timeline {name!r} was {'deleted' if discarded else 'left in the media pool'}"
        exc.args = (f"{exc.args[0]} ({note})", *exc.args[1:]) if exc.args else (note,)
        raise
    return {
        "inner": inner,
        "pool_item": pool_item,
        "name": name,
        "length": length,
        "text": text_result,
    }


def _discard(mp, inner) -> bool:
    """Delete our own empty inner timeline after a failure; never raises."""
    try:
        return bool(mp.DeleteTimelines([inner]))
    except Exception:  # noqa: BLE001 - cleanup must not hide the real error
        return False


def _shared_pool_item(tl, share_with: str):
    """``(pool_item, inner timeline)`` of an earlier placement, to place the same title again."""
    source = addressing.resolve_item(tl, share_with)
    pool_item = source.GetMediaPoolItem()
    inner = (
        pool_item.GetTimeline()
        if pool_item is not None and api_has(pool_item, "GetTimeline")
        else None
    )
    if inner is None:
        raise InvalidAddress(
            f"item '{source.GetName()}' is not a nested-timeline placement (its media pool item "
            "holds no timeline), so there is no title to share"
        )
    return pool_item, inner


def _render_proof(before_frame: dict | None, frame: int) -> dict:
    """Compare the frame inside the placed extent with the one captured before the append."""
    if before_frame is None:
        return {
            "visible_change": "inconclusive",
            "reason": "no frame was captured before the append",
        }
    try:
        with media.captured_frame(format="jpg", frame=frame) as after:
            diff = media.frame_diff(before_frame["path"], after["path"])
            luma = media.frame_luma(after["path"])
    except Exception as exc:  # noqa: BLE001 - the placement stands; say the look failed
        return {"visible_change": "inconclusive", "error": f"{type(exc).__name__}: {exc}"}
    return {
        "frame": frame,
        "visible_change": not diff["identical"],
        "psnr": diff["psnr"],
        "after_luma": luma,
    }


def place_title(
    *,
    title_name: str = "",
    text: str = "",
    track_index: int = 2,
    record_frame: int = 0,
    duration_frames: int = 120,
    kind: str = "title",
    route: str = "auto",
    record_frame_mode: str = "relative",
    timeline: str = "",
    share_with: str = "",
    verify_render: bool = False,
) -> dict:
    """The plain function behind ``cutmaster_place_title_on_track``; returns a result dict."""
    if kind not in KINDS:
        raise InvalidAddress(f"kind must be 'title' or 'generator', got {kind!r}")
    if route not in ROUTES:
        raise InvalidAddress(f"route must be one of {ROUTES}, got {route!r}")
    if record_frame_mode not in ("relative", "absolute"):
        raise InvalidAddress("record_frame_mode must be 'relative' or 'absolute'")
    for label, value in (("track_index", track_index), ("duration_frames", duration_frames)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise InvalidAddress(f"{label} must be a whole number of at least 1, got {value!r}")
    if isinstance(record_frame, bool) or not isinstance(record_frame, int) or record_frame < 0:
        raise InvalidAddress(f"record_frame must be a whole number from 0, got {record_frame!r}")
    if not title_name and not share_with:
        raise InvalidAddress("give title_name (a Fusion title or generator) or share_with")
    if text and kind != "title":
        raise InvalidAddress("text applies to a title; a generator has no Text+ tool to set")
    if text and share_with:
        raise InvalidAddress(
            "text cannot be set while sharing: it would change every placement; use "
            "cutmaster_set_title_text"
        )

    resolve, project, mp = _boilerplate()
    warnings: list[str] = []
    with context.restoring_timeline(project):
        target = (
            addressing.resolve_timeline(project, timeline)
            if timeline
            else project.GetCurrentTimeline()
        )
        if not target:
            raise TimelineNotFound("No current timeline.")
        start = (
            addressing.to_record_frame(target, record_frame)
            if record_frame_mode == "relative"
            else record_frame
        )
        end = addressing.end_exclusive(start, duration_frames)

        pool_item = inner = built = None
        if share_with:
            pool_item, inner = _shared_pool_item(target, share_with)
            length = int(inner.GetEndFrame() - inner.GetStartFrame())
            if duration_frames > length:
                raise InvalidClipInfo(
                    f"the shared title runs {length} frames; {duration_frames} is longer "
                    "(place a new title to get a longer one)",
                    code="DURATION_TOO_LONG",
                )
        _check_target(
            target, track_index, start, end, pool_item.GetUniqueId() if pool_item else None
        )
        before = _video_snapshot(target)

        placed = False
        try:
            if not share_with:
                built = _build_inner(
                    project,
                    mp,
                    title_name=title_name,
                    text=text,
                    kind=kind,
                    duration=duration_frames,
                )
                pool_item, inner = built["pool_item"], built["inner"]

            readback.set_current_timeline_checked(project, target)
            rows = clipinfo.validate_clip_infos(
                target,
                [
                    {
                        "mediaPoolItem": pool_item,
                        "startFrame": 0,
                        "endFrame": duration_frames,
                        "mediaType": MEDIA_VIDEO,
                        "trackIndex": track_index,
                        "recordFrame": start,
                    }
                ],
                kind="append",
                build=_build_of(resolve),
                warnings=warnings,
            )
            middle = start + duration_frames // 2
            with contextlib.ExitStack() as stack:
                # measured 21.2.1.7: AppendToTimeline leaves the target's playhead at the end of
                # what it appended
                stack.enter_context(context.restoring_playhead(target))
                before_frame = None
                if verify_render:
                    try:
                        before_frame = stack.enter_context(
                            media.captured_frame(format="jpg", frame=middle)
                        )
                    except Exception as exc:  # noqa: BLE001 - optional proof; the placement goes on
                        warnings.append(f"no frame before the append ({type(exc).__name__}: {exc})")
                _append_and_verify(resolve, project, mp, target, rows, warnings)
                placed = True
                proof = _render_proof(before_frame, middle) if verify_render else None
        except BaseException as exc:
            if built is not None and not placed:
                discarded = _discard(mp, built["inner"])
                note = f"the inner timeline {built['name']!r} was " + (
                    "deleted" if discarded else "left in the media pool"
                )
                if exc.args:
                    exc.args = (f"{exc.args[0]} ({note})", *exc.args[1:])
            raise

        after = _video_snapshot(target)
        known = {row[0] for rows_ in before.values() for row in rows_}
        fresh = [row for row in after.get(track_index, []) if row[0] not in known]
        if len(fresh) != 1:
            raise WriteNotApplied(
                f"expected one new item on V{track_index} after the append, found {len(fresh)}: "
                f"{fresh}"
            )
        new_id, got_start, got_end = fresh[0]
        item = addressing.resolve_item(target, new_id)
        landed = item.GetTrackTypeAndIndex()
        landed = list(landed) if landed else None
        if landed != ["video", track_index] or (got_start, got_end) != (start, end):
            raise WriteNotApplied(
                f"the title landed on {landed} at [{got_start}, {got_end}), not on "
                f"['video', {track_index}] at [{start}, {end}); it was left in place"
            )
        disturbed = []
        for track, old_rows in before.items():
            now = {row[0]: row for row in after.get(track, [])}
            for row in old_rows:
                if now.get(row[0]) != row:
                    still = now.get(row[0])
                    disturbed.append(
                        {
                            "track": track,
                            "id": row[0],
                            "was": list(row[1:]),
                            "now": list(still[1:]) if still else None,
                        }
                    )
        if disturbed:
            warnings.append(
                "the append moved or removed existing items (listed under disturbed); undo "
                "in Resolve if that was not intended"
            )

        result = {
            "placed": {
                "unique_id": new_id,
                "track": landed,
                "start": got_start,
                "end": got_end,
                "start_relative": got_start - addressing.timeline_start_frame(target),
                "duration": got_end - got_start,
            },
            "title": title_name or None,
            "kind": kind,
            "text": text or None,
            "route": "nested",
            "route_note": (
                "auto resolves to the nested route: inserting on the target would split and "
                "ripple V1 at the playhead"
                if route == "auto"
                else "nested route"
            ),
            "inner_timeline": {
                "name": built["name"] if built else inner.GetName(),
                "unique_id": inner.GetUniqueId(),
                "shared_with": share_with or None,
            },
            "shared_text": True,
            "text_note": (
                "the placed item has no Fusion comp of its own; its text lives in the inner "
                "timeline and is shared by every placement of this pool item "
                "(cutmaster_set_title_text reaches it there)"
            ),
            "disturbed": disturbed,
            "warnings": warnings,
            "verification": VERIFICATION,
        }
        if proof is not None:
            result["render_proof"] = proof
            if proof.get("visible_change") is False:
                warnings.append(
                    "the frame inside the extent did not change: the title may render nothing"
                )
    return result


@mcp.tool
@safe_resolve_call
def cutmaster_place_title_on_track(
    title_name: str = "",
    text: str = "",
    track_index: int = 2,
    record_frame: int = 0,
    duration_frames: int = 120,
    kind: str = "title",
    route: str = "auto",
    record_frame_mode: str = "relative",
    timeline: str = "",
    share_with: str = "",
    verify_render: bool = False,
) -> str:
    """Place a Fusion title or generator on a chosen video track at a chosen frame, with text.

    ``Insert*IntoTimeline`` has no track or frame and cuts V1 at the playhead, so this builds
    the title in a new inner timeline and appends that on the track you name, leaving V1
    alone. The result gives the track and extent read back, and lists anything the append
    moved. The placed item has no Fusion comp of its own: its text is shared by every placement
    of the same inner timeline (``share_with`` an earlier placement's id to place it again) and
    is read and written with ``cutmaster_get_title_text`` / ``cutmaster_set_title_text``.
    Structural check by default; ``verify_render`` compares a frame inside the extent before
    and after. Needs the target track to exist, be unlocked and be free; Resolve 21.0.4+.

    Args:
        title_name: Fusion title or generator template name (for example 'Title', 'Lower Third').
        text: Text for a title (the Text+ ``StyledText``); empty keeps the template's own.
        track_index: 1-based video track to place on.
        record_frame: Where the placement starts (see record_frame_mode).
        duration_frames: How long it runs, in timeline frames (the template is extended if shorter).
        kind: 'title' or 'generator'.
        route: 'auto' or 'nested' (both use the nested route today).
        record_frame_mode: 'relative' (frames from the timeline start) or 'absolute'.
        timeline: Timeline id, name or index to place on; empty = the current timeline.
        share_with: Unique id of an earlier placement: place the same title again (shared text).
        verify_render: Export a frame inside the extent before and after and compare them.
    """
    return json.dumps(
        _ser(
            place_title(
                title_name=title_name,
                text=text,
                track_index=track_index,
                record_frame=record_frame,
                duration_frames=duration_frames,
                kind=kind,
                route=route,
                record_frame_mode=record_frame_mode,
                timeline=timeline,
                share_with=share_with,
                verify_render=verify_render,
            )
        ),
        indent=2,
    )
