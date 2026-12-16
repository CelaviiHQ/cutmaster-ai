"""Write-then-read helpers (L0-F-019, L0-F-041).

A tool reports what Resolve now holds, not what Resolve returned.  Every helper
here writes, reads back, and says whether the two agree.

``verified`` is tri-state: ``True`` (read back and matched), ``False`` (read
back and differed) and ``None`` (no evidence: nothing to compare, or the value
could not be read).  ``all([])`` never passes.

Public API
----------
``verify_by_readback(write, read, expected, compare=None, retries=0, interval=0.1)``
``set_current_timeline_checked(project, tl)``
``open_page_checked(resolve, page)``
``set_clip_color_checked(item, color)``
``ai_result(value) -> AIResult``
``save_project_if_safe(pm, project)``
``seek_verified(tl, frame_or_timecode, tries=8, interval=0.1, ...)``

The ``get_setting``/``set_setting``/``get_property``/``set_property`` shims
live in ``compat.py`` (F-048).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

from .errors import TimelineSwitchFailed, WriteNotApplied

log = logging.getLogger("cutmaster-ai")

UNTITLED_PROJECT = "Untitled Project"


# ---------------------------------------------------------------------------
# Generic write/read/compare
# ---------------------------------------------------------------------------


def _default_compare(expected: Any, actual: Any) -> bool | None:
    """Equality; for a dict, every expected key matches; an empty expectation is no evidence."""
    if isinstance(expected, dict):
        if not expected:
            return None
        if not isinstance(actual, dict):
            return False
        return all(k in actual and _loose_equal(v, actual[k]) for k, v in expected.items())
    if isinstance(expected, list | tuple | set | frozenset) and not expected:
        return None
    return _loose_equal(expected, actual)


def _loose_equal(a: Any, b: Any) -> bool:
    """Resolve returns numbers as strings and the reverse; compare those as numbers."""
    if a == b:
        return True
    if isinstance(a, bool) or isinstance(b, bool):
        return False
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return False


def verify_by_readback(
    write: Callable[[], Any] | None,
    read: Callable[[], Any],
    expected: Any,
    compare: Callable[[Any, Any], bool | None] | None = None,
    retries: int = 0,
    interval: float = 0.1,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    """Run ``write()``, read the value back with ``read()`` and compare with ``expected``.

    Returns ``{requested, readback, verified, write_result}``.  ``retries``
    extra reads (``interval`` apart) are made while the readback disagrees.
    ``verified`` is ``None`` when ``read`` raises or returns ``None``, or when
    ``expected`` is an empty collection.
    """
    write_result = write() if write is not None else None
    cmp = compare or _default_compare
    readback: Any = None
    verified: bool | None = None
    for attempt in range(retries + 1):
        try:
            readback = read()
        except Exception as exc:
            log.debug("readback raised %s", exc)
            readback = None
        verified = None if readback is None else cmp(expected, readback)
        if verified is not False or attempt == retries:
            break
        sleep(interval)
    return {
        "requested": expected,
        "readback": readback,
        "verified": verified,
        "write_result": write_result,
    }


# ---------------------------------------------------------------------------
# Timeline and page switches
# ---------------------------------------------------------------------------


def set_current_timeline_checked(project, tl, retries: int = 2, interval: float = 0.1):
    """``SetCurrentTimeline`` proved by ``GetCurrentTimeline().GetUniqueId()``.

    Raises ``TimelineSwitchFailed`` when the current timeline is not ``tl``
    afterwards.  Returns ``tl``.
    """
    want = tl.GetUniqueId()

    def current_id():
        cur = project.GetCurrentTimeline()
        return cur.GetUniqueId() if cur else None

    res = verify_by_readback(
        lambda: project.SetCurrentTimeline(tl), current_id, want, retries=retries, interval=interval
    )
    if res["verified"] is not True:
        raise TimelineSwitchFailed(
            f"SetCurrentTimeline returned {res['write_result']!r} but the current timeline is "
            f"{res['readback']!r}, not {want!r}"
        )
    return tl


def open_page_checked(resolve, page: str, retries: int = 2, interval: float = 0.1) -> bool:
    """``OpenPage(page)`` proved by ``GetCurrentPage()``.  Raises ``WriteNotApplied`` otherwise."""
    res = verify_by_readback(
        lambda: resolve.OpenPage(page),
        resolve.GetCurrentPage,
        page,
        compare=lambda e, a: str(a).lower() == str(e).lower(),
        retries=retries,
        interval=interval,
    )
    if res["verified"] is not True:
        raise WriteNotApplied(
            f"OpenPage({page!r}) returned {res['write_result']!r} but the current page is "
            f"{res['readback']!r}"
        )
    return True


def set_clip_color_checked(item, color: str) -> dict:
    """``SetClipColor`` with read-back.

    A valid colour name returns True without persisting on generators and
    titles, so the return value alone proves nothing.
    """
    return verify_by_readback(lambda: item.SetClipColor(color), item.GetClipColor, color)


# ---------------------------------------------------------------------------
# AI method results
# ---------------------------------------------------------------------------


class AIResult:
    """Outcome of an AI-style Resolve call.

    For these methods a returned *string* is Resolve's failure reason, so the
    value must never be passed through ``bool()``.  ``ok`` is True for ``True``
    or any non-string truthy value (a list, a dict, an object).
    """

    __slots__ = ("ok", "reason", "value")

    def __init__(self, ok: bool, reason: str | None = None, value: Any = None):
        self.ok = ok
        self.reason = reason
        self.value = value

    def __bool__(self) -> bool:
        return self.ok

    def __repr__(self) -> str:
        return f"AIResult(ok={self.ok}, reason={self.reason!r})"


def ai_result(value: Any) -> AIResult:
    """The single implementation of 'did this AI call work'."""
    if isinstance(value, str):
        return AIResult(False, value or "Resolve returned an empty string", value)
    if value is None or value is False:
        return AIResult(False, None, value)
    return AIResult(True, None, value)


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------


def save_project_if_safe(pm, project) -> dict:
    """``ProjectManager.SaveProject()`` unless the project is 'Untitled Project'.

    On an untitled project ``SaveProject`` returns False in the GUI and never
    returns headless, so it is skipped.  Returns ``{saved, skipped}``.
    """
    try:
        name = project.GetName()
    except Exception:
        name = None
    if name == UNTITLED_PROJECT:
        return {"saved": False, "skipped": "untitled project"}
    return {"saved": bool(pm.SaveProject()), "skipped": None}


# ---------------------------------------------------------------------------
# Playhead
# ---------------------------------------------------------------------------


def seek_verified(
    tl,
    frame_or_timecode,
    tries: int = 8,
    interval: float = 0.1,
    *,
    fps: float | None = None,
    drop: bool | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """``SetCurrentTimecode`` proved by reading ``GetCurrentTimecode()`` back **by frame**.

    A True return without the playhead moving has been measured, so up to
    ``tries`` reads ``interval`` apart are made; both labels are converted to
    frames (``:`` and ``;`` are ignored) before comparing.  ``frame_or_timecode``
    is a timeline-absolute frame number (int) or a timecode label.  ``fps`` and
    ``drop`` default to the timeline's settings.  Returns the timecode the
    playhead landed on; raises ``WriteNotApplied`` when it never lands.
    """
    from . import addressing

    if fps is None:
        fps = addressing.timeline_frame_rate(tl)
    if fps is None:
        raise WriteNotApplied("cannot seek: the timeline frame rate is unreadable")
    if drop is None:
        drop = addressing.timeline_drop_frame(tl)

    def to_frames(label: str) -> int:
        use_drop = drop if drop is not None else (";" in str(label))
        return addressing.timecode_to_frames(label, fps, drop=use_drop)

    if isinstance(frame_or_timecode, int) and not isinstance(frame_or_timecode, bool):
        label = addressing.frames_to_timecode(frame_or_timecode, fps, bool(drop))
        want = frame_or_timecode
    else:
        label = str(frame_or_timecode)
        want = to_frames(label)

    tl.SetCurrentTimecode(label)
    last = None
    for attempt in range(max(1, tries)):
        last = tl.GetCurrentTimecode()
        try:
            if last and to_frames(last) == want:
                return last
        except Exception:
            pass
        if attempt + 1 < tries:
            sleep(interval)
    raise WriteNotApplied(
        f"SetCurrentTimecode({label!r}) did not move the playhead: it reads {last!r} after "
        f"{tries} reads"
    )
