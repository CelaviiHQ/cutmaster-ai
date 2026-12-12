"""Context managers that stop tools moving the user's page, timeline, bin or playhead (L0-F-018, F-041).

Each manager records the starting state BEFORE the body runs (several render
getters switch to the Deliver page, so reading afterwards always says
'deliver'), and restores it with read-back on exit, also when the body raises.
A failed restore is logged and never masks the body's own exception.

The page lock itself is the call gate (``resolve_gate``); this module only
restores.

Public API
----------
``playback_guard(tl, allow_during_playback=False, interval=0.2)``
``restoring_page(resolve, page=None, timeline=None, allow_during_playback=False)``
``restoring_timeline(project, target=None)``
``restoring_folder(media_pool)``
``restoring_playhead(tl)``
``capture_ui_state(resolve, project, media_pool)`` and
``restoring_ui_state(resolve, project, media_pool, state=None)``
"""

from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import Callable, Iterator
from typing import Any

from .errors import PlaybackActive, WriteNotApplied

log = logging.getLogger("cutmaster-ai")


def playback_guard(
    tl,
    allow_during_playback: bool = False,
    interval: float = 0.2,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Two ``GetCurrentTimecode()`` reads ``interval`` apart; a moving playhead raises.

    A page switch during playback has been measured to hang every later
    scripting call, including a new connection.  Returns True when the playhead
    is stopped (or unreadable); returns False without raising when
    ``allow_during_playback`` is set and it is moving.
    """
    try:
        first = tl.GetCurrentTimecode()
        sleep(interval)
        second = tl.GetCurrentTimecode()
    except Exception as exc:
        log.debug("playback_guard: playhead unreadable (%s)", exc)
        return True
    if first == second:
        return True
    if allow_during_playback:
        return False
    raise PlaybackActive(f"the playhead is moving ({first} -> {second})")


@contextlib.contextmanager
def restoring_page(
    resolve,
    page: str | None = None,
    timeline=None,
    allow_during_playback: bool = False,
) -> Iterator[None]:
    """Restore the starting page on exit; optionally switch to ``page`` first.

    Pass ``timeline`` (the current timeline handle) to refuse a switch while it
    is playing.  Without ``page`` the body may switch pages itself and is still
    restored.
    """
    from . import readback

    start = resolve.GetCurrentPage()
    if page is not None and str(page).lower() != str(start).lower():
        if timeline is not None:
            playback_guard(timeline, allow_during_playback)
        readback.open_page_checked(resolve, page)
    try:
        yield
    finally:
        try:
            now = resolve.GetCurrentPage()
            if start and str(now).lower() != str(start).lower():
                readback.open_page_checked(resolve, start)
        except Exception as exc:
            log.warning("could not restore page %r: %s", start, exc)


@contextlib.contextmanager
def restoring_timeline(project, target=None) -> Iterator[Any]:
    """Restore the starting current timeline on exit; optionally switch to ``target`` first.

    ``target`` is a name or unique id (resolved by ``addressing.resolve_timeline``)
    or a timeline handle.  The switch is proved by
    ``GetCurrentTimeline().GetUniqueId()``.  Yields the now-current timeline.
    """
    from . import addressing, readback

    start = project.GetCurrentTimeline()
    start_id = start.GetUniqueId() if start else None
    if target is not None:
        tl = (
            addressing.resolve_timeline(project, target)
            if isinstance(target, str | int)
            else target
        )
        if tl.GetUniqueId() != start_id:
            readback.set_current_timeline_checked(project, tl)
    try:
        yield project.GetCurrentTimeline()
    finally:
        if start is not None:
            try:
                cur = project.GetCurrentTimeline()
                if not cur or cur.GetUniqueId() != start_id:
                    readback.set_current_timeline_checked(project, start)
            except Exception as exc:
                log.warning("could not restore timeline %r: %s", start_id, exc)


@contextlib.contextmanager
def restoring_folder(media_pool) -> Iterator[None]:
    """Restore the current media-pool bin on exit.

    ``ImportMedia`` and ``CreateTimelineFromClips`` depend on the current bin,
    and ``SetCurrentFolder`` is never undone otherwise.
    """
    start = media_pool.GetCurrentFolder()
    start_id = start.GetUniqueId() if start else None
    try:
        yield
    finally:
        if start is not None:
            try:
                cur = media_pool.GetCurrentFolder()
                if not cur or cur.GetUniqueId() != start_id:
                    media_pool.SetCurrentFolder(start)
                    now = media_pool.GetCurrentFolder()
                    if not now or now.GetUniqueId() != start_id:
                        raise WriteNotApplied("SetCurrentFolder did not restore the bin")
            except Exception as exc:
                log.warning("could not restore bin %r: %s", start_id, exc)


@contextlib.contextmanager
def restoring_playhead(tl) -> Iterator[None]:
    """Record the playhead timecode, restore it with ``seek_verified`` on exit.

    Skipped, not an error, when ``playback_guard`` says the playhead is moving.
    """
    from . import readback

    if not playback_guard(tl, allow_during_playback=True):
        log.debug("restoring_playhead: playhead is moving; not restoring")
        yield
        return
    start = tl.GetCurrentTimecode()
    try:
        yield
    finally:
        if start:
            try:
                if tl.GetCurrentTimecode() != start:
                    readback.seek_verified(tl, start)
            except Exception as exc:
                log.warning("could not restore playhead %r: %s", start, exc)


def capture_ui_state(resolve, project, media_pool) -> dict:
    """Page, current timeline id, current bin and playhead timecode.

    The playhead is read only after ``playback_guard`` passes; while playing it
    is ``None``.
    """
    tl = project.GetCurrentTimeline() if project else None
    folder = media_pool.GetCurrentFolder() if media_pool else None
    playhead = None
    if tl is not None and playback_guard(tl, allow_during_playback=True):
        playhead = tl.GetCurrentTimecode()
    return {
        "page": resolve.GetCurrentPage() if resolve else None,
        "timeline_id": tl.GetUniqueId() if tl else None,
        "folder": folder,
        "folder_id": folder.GetUniqueId() if folder else None,
        "playhead": playhead,
    }


def _restore_ui_state(resolve, project, media_pool, state: dict) -> None:
    from . import addressing, readback

    errors = []
    try:
        if state.get("timeline_id"):
            cur = project.GetCurrentTimeline()
            if not cur or cur.GetUniqueId() != state["timeline_id"]:
                readback.set_current_timeline_checked(
                    project, addressing.resolve_timeline(project, state["timeline_id"])
                )
    except Exception as exc:
        errors.append(f"timeline: {exc}")
    try:
        folder = state.get("folder")
        if folder is not None:
            cur = media_pool.GetCurrentFolder()
            if not cur or cur.GetUniqueId() != state.get("folder_id"):
                media_pool.SetCurrentFolder(folder)
    except Exception as exc:
        errors.append(f"bin: {exc}")
    try:
        tl = project.GetCurrentTimeline()
        if (
            tl is not None
            and state.get("playhead")
            and tl.GetUniqueId() == state.get("timeline_id")
            and tl.GetCurrentTimecode() != state["playhead"]
        ):
            readback.seek_verified(tl, state["playhead"])
    except Exception as exc:
        errors.append(f"playhead: {exc}")
    try:
        page = state.get("page")
        if page and str(resolve.GetCurrentPage()).lower() != str(page).lower():
            readback.open_page_checked(resolve, page)
    except Exception as exc:
        errors.append(f"page: {exc}")
    if errors:
        log.warning("could not fully restore UI state: %s", "; ".join(errors))


@contextlib.contextmanager
def restoring_ui_state(resolve, project, media_pool, state: dict | None = None) -> Iterator[dict]:
    """Capture (or take) the UI state, yield it, and restore all four parts on exit."""
    state = state if state is not None else capture_ui_state(resolve, project, media_pool)
    try:
        yield state
    finally:
        _restore_ui_state(resolve, project, media_pool, state)
