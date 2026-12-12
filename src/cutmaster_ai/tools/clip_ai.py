"""Resolve-native clip-level AI ops — Magic Mask, Smart Reframe, Stabilize.

Studio-only. Every wrapper is a thin pass-through to a single Resolve
``TimelineItem`` method documented at:

- ``CreateMagicMask(mode)``     — README line 479 (mode ∈ "F" / "B" / "BI")
- ``RegenerateMagicMask()``     — README line 480
- ``SmartReframe()``            — README line 482
- ``Stabilize()``               — README line 481

All four take zero or one args. The proposal's two-step
``SetProperty + trigger`` patterns for SmartReframe / Stabilize are not
needed — Resolve does not expose stabilization tuning via scripting (the
property keys ``StabilizationMethod`` / ``Smooth`` etc. are not in the
documented `SetProperty` allowlist). Users tune in the inspector first;
these wrappers just trigger.

Items are addressed by ``timeline_item_id`` (``GetUniqueId()``) or, as a
convenience, by ``(track_type, track_index, item_index)``; on 21.1+ a track's
item list includes transitions, so an index can land on a non-clip.  Both forms
refuse anything that is not a clip, with the reason.

``SmartReframe`` is non-blocking since Resolve 21.1.1: the call queues the job
and ``Project.GetSmartReframeStatus()`` says how it is going.  ``Stabilize`` is
still blocking.

Verified live on Resolve 21.0.0b.20 Studio. See ``api_verification.md``.
"""

import contextlib
import json

from .. import addressing, compat, context
from ..config import mcp
from ..errors import (
    InvalidAddress,
    TimelineNotFound,
    WriteNotApplied,
    api_has,
    safe_resolve_call,
)
from ..readback import ai_result
from ..resolve import _boilerplate, _require_studio
from .media_pool import run_status_job

_MAGIC_MASK_MODES: dict[str, str] = {
    "f": "F",
    "forward": "F",
    "b": "B",
    "backward": "B",
    "bi": "BI",
    "bidirectional": "BI",
    "bidir": "BI",
}


def _normalise_mask_mode(mode: str) -> str:
    """Accept friendly names + Resolve's single-letter codes; raise on miss."""
    key = (mode or "").strip().lower()
    if key in _MAGIC_MASK_MODES:
        return _MAGIC_MASK_MODES[key]
    raise ValueError(
        f"Invalid magic-mask mode '{mode}'. "
        f"Allowed: 'F'/'forward', 'B'/'backward', 'BI'/'bidirectional'."
    )


_NOT_A_CLIP = {
    "transition": "a transition between two clips",
    "generator": "a generator or title (it has no media-pool item)",
    "subtitle": "a subtitle",
}


def _target_item(project, track_type: str, track_index: int, item_index: int, item_id: str):
    """``(timeline, item)`` for an id or an index; refuses anything that is not a clip."""
    tl = project.GetCurrentTimeline()
    if not tl:
        raise TimelineNotFound("No current timeline.")
    if item_id:
        item = addressing.resolve_item(tl, item_id)
        kind = None
        located = item.GetTrackTypeAndIndex() if api_has(item, "GetTrackTypeAndIndex") else None
        if isinstance(located, list | tuple) and len(located) == 2:
            items = tl.GetItemListInTrack(located[0], located[1]) or []
            ids = [it.GetUniqueId() for it in items]
            if item_id in ids:
                kind = addressing.classify_items(items, located[0])[ids.index(item_id)]
        if kind is None:
            kind = addressing.classify_item(item)
    else:
        item = addressing.resolve_item(tl, (track_type, track_index, item_index))
        items = tl.GetItemListInTrack(track_type, track_index) or []
        kind = addressing.classify_items(items, track_type)[item_index]
    if kind != "clip":
        raise InvalidAddress(
            f"{item.GetName() or 'this item'!r} ({item.GetUniqueId()}) is {_NOT_A_CLIP.get(kind, kind)}, "
            "not a clip; pass timeline_item_id of a clip (cutmaster_list_timeline_items shows "
            "the ids and the track layout)."
        )
    return tl, item


@contextlib.contextmanager
def _ui_restored(resolve, project):
    """Put the page and the current timeline back after the Resolve call."""
    with context.restoring_page(resolve), context.restoring_timeline(project):
        yield


_MAGIC_MASK_STEPS = [
    "Open the Color page and select the clip.",
    "Open the Magic Mask palette.",
    "Click (or draw a stroke on) the subject in the viewer so a mask exists.",
    "Run this tool again to track it.",
]


def _needs_operator(what: str, item, mode: str | None, reason: str | None) -> str:
    return json.dumps(
        {
            "created": False,
            "needs_operator": True,
            "message": (
                f"Magic Mask was not {what} on {item.GetName()!r}: Resolve only tracks a mask "
                "that has been seeded by hand, it does not find the subject itself. A render "
                "that contains an untracked mask can fail with 'Unable to load project'."
            ),
            "steps": _MAGIC_MASK_STEPS,
            "mode": mode,
            "resolve_said": reason,
            "timeline_item_id": item.GetUniqueId(),
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_create_magic_mask(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 0,
    mode: str = "F",
    timeline_item_id: str = "",
) -> str:
    """Track a Magic Mask on a timeline item (Resolve Studio).

    ``CreateMagicMask`` does not find a subject. It tracks a mask the operator
    has already seeded by clicking the subject in the Color page's Magic Mask
    palette; on an item with no seeded mask it returns False and this tool
    answers with the steps to take (``needs_operator: true``) instead of
    failing. A render that contains an untracked mask can fail with "Unable to
    load project", so track or delete masks before delivering.

    Args:
        track_type: ``video`` (typical) / ``audio`` / ``subtitle``.
        track_index: 1-based track index.
        item_index: 0-based item index within the track (shifts when the track
            holds transitions; prefer ``timeline_item_id``).
        mode: Tracking direction. ``F`` (forward — default), ``B`` (backward),
            or ``BI`` (bidirectional). Friendly names ``forward`` /
            ``backward`` / ``bidirectional`` accepted.
        timeline_item_id: The item's unique id (preferred; refuses non-clips).
    """
    _require_studio("CreateMagicMask")
    resolve_mode = _normalise_mask_mode(mode)
    resolve, project, _ = _boilerplate()
    _, item = _target_item(project, track_type, track_index, item_index, timeline_item_id)
    with _ui_restored(resolve, project):
        result = ai_result(item.CreateMagicMask(resolve_mode))
    if not result:
        return _needs_operator("created", item, resolve_mode, result.reason)
    return json.dumps(
        {
            "created": True,
            "mode": resolve_mode,
            "item": item.GetName(),
            "timeline_item_id": item.GetUniqueId(),
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_regenerate_magic_mask(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 0,
    timeline_item_id: str = "",
) -> str:
    """Regenerate an existing Magic Mask on a timeline item (Resolve Studio).

    Re-runs the AI tracker on the existing mask. Useful after the user has
    nudged a tracking point in the inspector. Does nothing (and returns
    ``needs_operator: true`` with the steps) when the clip has no mask.

    Args:
        track_type: ``video`` (typical) / ``audio`` / ``subtitle``.
        track_index: 1-based track index.
        item_index: 0-based item index within the track (prefer ``timeline_item_id``).
        timeline_item_id: The item's unique id (preferred; refuses non-clips).
    """
    _require_studio("RegenerateMagicMask")
    resolve, project, _ = _boilerplate()
    _, item = _target_item(project, track_type, track_index, item_index, timeline_item_id)
    with _ui_restored(resolve, project):
        result = ai_result(item.RegenerateMagicMask())
    if not result:
        return _needs_operator("regenerated", item, None, result.reason)
    return json.dumps(
        {"regenerated": True, "item": item.GetName(), "timeline_item_id": item.GetUniqueId()},
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_smart_reframe(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 0,
    timeline_item_id: str = "",
    wait_seconds: float = 30.0,
) -> str:
    """Trigger Smart Reframe on a timeline item (Resolve Studio).

    Smart Reframe uses Resolve's AI to track the subject and reframe the
    clip to the project's **timeline aspect ratio**. To control the target
    aspect (e.g. 9:16), set the project's timeline format first via
    ``cutmaster_set_timeline_format(width=1080, height=1920, fps=...)``,
    then call this tool. Resolve does not expose a per-call target-aspect
    parameter — reframing always uses the active timeline aspect.

    From Resolve 21.1.1 the call is non-blocking: it queues the job, and this
    tool polls ``Project.GetSmartReframeStatus()`` for up to ``wait_seconds``.
    When the wait runs out the result is ``{done: false, status}`` and the job
    keeps running. A second Smart Reframe while one is in progress is refused.
    Below 21.1.1 the call blocks for the whole clip and its result is final.
    No readback of the reframed result is documented; the item properties that
    changed are reported as read, nothing more is claimed.

    Args:
        track_type: ``video`` (typical) / ``audio`` / ``subtitle``.
        track_index: 1-based track index.
        item_index: 0-based item index within the track (prefer ``timeline_item_id``).
        timeline_item_id: The item's unique id (preferred; refuses non-clips).
        wait_seconds: Seconds to wait for completion (default 30; 0 returns right after the start).
    """
    _require_studio("SmartReframe")
    resolve, project, _ = _boilerplate()
    _, item = _target_item(project, track_type, track_index, item_index, timeline_item_id)
    before = compat.get_properties(item)
    with _ui_restored(resolve, project):
        record = run_status_job(
            lambda: item.SmartReframe(), "smart_reframe", project=project, wait_seconds=wait_seconds
        )
        state = record["state"]
        if state == "not-started" and record["error"]:
            raise WriteNotApplied(f"Resolve did not start Smart Reframe: {record['error']}")
        if state == "blocking-build" and not ai_result(record["start_return"]):
            raise WriteNotApplied(
                f"Resolve refused Smart Reframe on {item.GetName()!r}: "
                f"{ai_result(record['start_return']).reason or 'returned False'}"
            )
        if state in ("failed", "cancelled"):
            raise WriteNotApplied(
                f"Smart Reframe on {item.GetName()!r} {state}: {record['error'] or record['status']}"
            )
    after = compat.get_properties(item)
    changed = {
        k: {"before": before.get(k), "after": after.get(k)}
        for k in after
        if after.get(k) != before.get(k)
    }
    return json.dumps(
        {
            "done": state in ("complete", "blocking-build"),
            "state": state,
            "status": record["raw"],
            "item": item.GetName(),
            "timeline_item_id": item.GetUniqueId(),
            "changed_properties": changed,
            "note": record["note"],
        },
        indent=2,
        default=str,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_stabilize(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 0,
    timeline_item_id: str = "",
) -> str:
    """Stabilize a timeline item (Resolve Studio).

    Runs Resolve's stabilization analysis on the clip using whatever
    stabilization settings are currently set on the item's inspector
    (StabilizationMode, CameraLock, Zoom, Smooth, Strength, etc.).
    Resolve does **not** expose those tuning parameters via scripting on
    this version — users adjust them in the inspector before triggering.

    Blocks the calling thread for the full clip duration (the call is not
    asynchronous, unlike Smart Reframe). No scripting-side cancellation.

    Args:
        track_type: ``video`` (typical) / ``audio`` / ``subtitle``.
        track_index: 1-based track index.
        item_index: 0-based item index within the track (prefer ``timeline_item_id``).
        timeline_item_id: The item's unique id (preferred; refuses non-clips).
    """
    _require_studio("Stabilize")
    resolve, project, _ = _boilerplate()
    _, item = _target_item(project, track_type, track_index, item_index, timeline_item_id)
    with _ui_restored(resolve, project):
        result = ai_result(item.Stabilize())
    if not result:
        raise WriteNotApplied(
            f"Resolve did not stabilize {item.GetName()!r}: {result.reason or 'returned False'}"
        )
    return json.dumps(
        {"stabilized": True, "item": item.GetName(), "timeline_item_id": item.GetUniqueId()},
        indent=2,
    )
