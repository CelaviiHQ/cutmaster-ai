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

from .. import addressing, compat, context, resolve_gate
from ..config import mcp
from ..constants import MARKER_COLORS
from ..errors import (
    ConfirmationRequired,
    InvalidAddress,
    TimelineNotFound,
    TrapRefused,
    WriteNotApplied,
    api_has,
    safe_resolve_call,
)
from ..readback import ai_result
from ..resolve import _boilerplate, _require_studio, api_constant, build_at_least
from ..utils import media
from ..utils.lazy_numpy import np
from .media_pool import (
    _read_marks,
    _resolve_bin,
    _resolve_clip,
    read_status_job,
    run_as_job,
    run_status_job,
)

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
        kind = addressing.classify_items(items, track_type)[item_index - 1]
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
    item_index: int = 1,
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
        item_index: 1-based item position on the track (shifts when the track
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
    item_index: int = 1,
    timeline_item_id: str = "",
) -> str:
    """Regenerate an existing Magic Mask on a timeline item (Resolve Studio).

    Re-runs the AI tracker on the existing mask. Useful after the user has
    nudged a tracking point in the inspector. Does nothing (and returns
    ``needs_operator: true`` with the steps) when the clip has no mask.

    Args:
        track_type: ``video`` (typical) / ``audio`` / ``subtitle``.
        track_index: 1-based track index.
        item_index: 1-based item position on the track (prefer ``timeline_item_id``).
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


def _status_only(kind: str, project, what: str) -> dict:
    """One read of a non-blocking job's project-wide status; failed or cancelled is an error."""
    record = read_status_job(kind, project=project)
    if record["state"] in ("failed", "cancelled"):
        raise WriteNotApplied(f"{what} {record['state']}: {record['error'] or record['status']}")
    return {
        "status_only": True,
        "done": record["state"] in ("complete", "blocking-build"),
        "state": record["state"],
        "status": record["raw"],
        "note": record["note"],
    }


#: ``Scaling`` values measured on 21.2.1.7: 0 project default, 1 crop, 2 fit, 3 fill, 4 stretch.
_SCALING_FIT, _SCALING_FILL = 2, 3
#: Mean absolute difference (0-255, RGB) between the exported frames before and after Smart Reframe
#: below which the picture is called unchanged (an identical frame measures 0.0; a reframed one, 38).
_PICTURE_CHANGED = 0.5


def _scaled_to_fit(item, tl) -> bool:
    """True when the item is shown at its fitted size: ``Scaling`` fit, or the project default with
    the project at scale-to-fit. Smart Reframe analyses such an item, reports ``Complete`` and
    changes nothing, because the picture is already whole inside the frame (measured on 21.2.1.7:
    frame difference 0.0 at Scaling 0 and 38.8 at Scaling 3)."""
    try:
        scaling = int(compat.get_property(item, "Scaling"))
    except (TypeError, ValueError):
        return False  # unreadable: leave it alone
    if scaling == _SCALING_FIT:
        return True
    return (
        scaling == 0 and compat.get_setting(tl, "timelineInputResMismatchBehavior") == "scaleToFit"
    )


def _middle_frame(item, tl):
    """``(pixels, why_not)`` of the item's middle frame, exported without moving the playhead."""
    if not api_has(tl, "ExportFrame"):
        return None, "this build has no Timeline.ExportFrame (21.1.2+) to look at the result"
    mid = int(item.GetStart()) + int(item.GetDuration()) // 2
    try:
        from PIL import Image

        with media.captured_frames([mid], timeline=tl, format="png") as rows:
            row = rows[0]
            if not row.get("path"):
                return None, f"the frame could not be exported ({row.get('error')})"
            return np.asarray(Image.open(row["path"]).convert("RGB")).astype(int), None
    except Exception as exc:  # noqa: BLE001 - a check that cannot run says so, it does not fail the call
        return None, f"the frame could not be compared ({type(exc).__name__}: {exc})"


@mcp.tool
@safe_resolve_call
def cutmaster_smart_reframe(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    wait_seconds: float = 30.0,
    status_only: bool = False,
    fill_first: bool = True,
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
    Smart Reframe stores its result as keyframes that ``GetProperty`` does not read, so the
    result is checked on the picture: the middle frame of the item is exported before and after
    and compared (``applied``: true or false, ``picture_change``; ``null`` when the wait ran out or
    the frame could not be exported). ``done`` only says the job finished.

    **An item shown at its fitted size is not changed by Smart Reframe**: it analyses, reports
    Complete and leaves the picture letterboxed (measured on 21.2.1.7: frame difference 0.0 at
    Scaling fit, 38.8 at Fill). With ``fill_first`` (default) an item that is fitted gets
    ``Scaling`` Fill before the job; it is read back and reported in ``scaling``, and put back when
    the job then changed nothing. With ``fill_first`` off the item is left as it is and the result
    says so.

    Args:
        track_type: ``video`` (typical) / ``audio`` / ``subtitle``.
        track_index: 1-based track index.
        item_index: 1-based item position on the track (prefer ``timeline_item_id``).
        timeline_item_id: The item's unique id (preferred; refuses non-clips).
        wait_seconds: Seconds to wait for completion (default 30; 0 returns right after the start).
        status_only: Start nothing: read the project's Smart Reframe status again (after
            ``{done: false}``).  ``Complete`` means idle, not "this item is done", and the
            picture is not compared on this path.
        fill_first: Set a fitted item's ``Scaling`` to Fill before the job (see above).
    """
    if status_only:
        _, project, _ = _boilerplate()
        return json.dumps(
            _status_only("smart_reframe", project, "Smart Reframe"), indent=2, default=str
        )
    _require_studio("SmartReframe")
    resolve, project, _ = _boilerplate()
    tl, item = _target_item(project, track_type, track_index, item_index, timeline_item_id)
    scaling: dict | None = None
    warnings: list[str] = []
    if _scaled_to_fit(item, tl):
        was = compat.get_property(item, "Scaling")
        if fill_first:
            written = compat.set_properties(item, {"Scaling": _SCALING_FILL})
            now = compat.get_property(item, "Scaling")
            if not written or now != _SCALING_FILL:
                raise WriteNotApplied(
                    f"Resolve would not set Scaling to Fill on {item.GetName()!r} (reads {now}); "
                    "Smart Reframe changes nothing on an item shown at its fitted size"
                )
            scaling = {"was": was, "set_to": now, "restored": False}
        else:
            warnings.append(
                "the item is shown at its fitted size, where Smart Reframe changes nothing: set its "
                "Scaling to Fill (or call with fill_first=true)"
            )
    before = compat.get_properties(item)
    picture_before, why_not = _middle_frame(item, tl)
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
    done = state in ("complete", "blocking-build")
    applied, picture_change = None, None
    if not done:
        warnings.append(
            "the job is still running: read it with status_only=true, then look at the item "
            "(the picture was not compared)"
        )
    elif picture_before is None:
        warnings.append(f"the result was not checked on the picture: {why_not}")
    else:
        picture_after, why_not = _middle_frame(item, tl)
        if picture_after is None or picture_after.shape != picture_before.shape:
            warnings.append(
                f"the result was not checked on the picture: {why_not or 'size changed'}"
            )
        else:
            picture_change = round(float(abs(picture_after - picture_before).mean()), 2)
            applied = picture_change > _PICTURE_CHANGED
            if not applied:
                warnings.append(
                    f"Smart Reframe finished but the picture at the middle of the item did not change "
                    f"(difference {picture_change}). Resolve reports Complete when it found nothing to "
                    "crop: the timeline must be narrower than the clip (set the vertical format first) "
                    "and the item must not be shown at its fitted size"
                )
                if scaling and compat.set_properties(item, {"Scaling": scaling["was"]}):
                    scaling["restored"] = compat.get_property(item, "Scaling") == scaling["was"]
    return json.dumps(
        {
            "done": done,
            "applied": applied,
            "picture_change": picture_change,
            "state": state,
            "status": record["raw"],
            "item": item.GetName(),
            "timeline_item_id": item.GetUniqueId(),
            "scaling": scaling,
            "changed_properties": changed,
            "warnings": warnings,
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
    item_index: int = 1,
    timeline_item_id: str = "",
    background: bool = False,
) -> str:
    """Stabilize a timeline item (Resolve Studio).

    Runs Resolve's stabilization analysis on the clip using whatever
    stabilization settings are currently set on the item's inspector
    (StabilizationMode, CameraLock, Zoom, Smooth, Strength, etc.).
    Resolve does **not** expose those tuning parameters via scripting on
    this version — users adjust them in the inspector before triggering.

    Blocks the calling thread for the full clip duration (the call is not
    asynchronous, unlike Smart Reframe). No scripting-side cancellation.
    ``background=true`` runs it on a job thread instead: it returns a ``job_id`` at once and
    ``cutmaster_job_status`` gives the result (the Resolve bridge is still busy meanwhile).

    Args:
        track_type: ``video`` (typical) / ``audio`` / ``subtitle``.
        track_index: 1-based track index.
        item_index: 1-based item position on the track (prefer ``timeline_item_id``).
        timeline_item_id: The item's unique id (preferred; refuses non-clips).
        background: Run as a background job and return its id.
    """
    if background:
        return run_as_job(
            "stabilize",
            lambda: cutmaster_stabilize(track_type, track_index, item_index, timeline_item_id),
        )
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


# ---------------------------------------------------------------------------
# Phase 3 (L2-P-016 to P-020, P-024): Resolve 21 AI operations on a clip or a bin
# ---------------------------------------------------------------------------

#: feature -> substrings of the Extras package names it needs (README 21.2.1; matched in
#: lower case, the names Resolve prints differ in case from the ones it lists).
_FEATURE_PACKAGES: dict[str, tuple[str, ...]] = {
    "intellisearch_faster": ("intellisearch - faster",),
    "intellisearch_better": ("intellisearch - better",),
    "slate": ("slate id", "intellisearch - faster"),
    "transcription": ("extended ai transcription",),
    "speech": ("speech generator",),
}


def extras_packages(resolve) -> list[dict] | None:
    """``Resolve.GetExtrasPackages()`` rows (21.2+), or None when this build cannot list them.

    Each row is ``{name, description, status, progress, downloadSize, installedSize}``; ``status`` is
    ``installed``, ``downloading``, ``installing`` or ``notInstalled``, ``progress`` 0.0 to 1.0.
    """
    if not api_has(resolve, "GetExtrasPackages"):
        return None
    return [dict(p) for p in resolve.GetExtrasPackages() or []]


def explain_missing_extra(resolve, feature: str, reason: str | None = None) -> str:
    """A failure message that names the Extras pack(s) ``feature`` needs and their status.

    ``feature`` is one of ``intellisearch_faster``, ``intellisearch_better``, ``slate``,
    ``transcription``, ``speech``.  Below Resolve 21.2 the packs cannot be listed.
    """
    lead = (reason or "Resolve returned a failure").rstrip(".")
    wanted = _FEATURE_PACKAGES.get(feature, ())
    packs = extras_packages(resolve)
    if packs is None:
        return f"{lead}. Resolve < 21.2 cannot list installed Extras packages; install the one this feature needs in Resolve."
    hits = [p for p in packs if any(w in str(p.get("name", "")).lower() for w in wanted)]
    if not hits:
        return f"{lead}. No Extras package matching {list(wanted)} is listed."
    listing = ", ".join(f"{p['name']} ({p['status']})" for p in hits)
    return f"{lead}. Extras: {listing}."


def _ai_scope(media_pool, scope: str, target: str):
    """``(clip_or_bin, clips_in_scope)`` for ``scope`` ``clip`` or ``bin`` and an id, name or path."""
    kind = (scope or "").strip().lower()
    if not target or not str(target).strip():
        raise InvalidAddress("target is required (a clip id or name, or a bin id or path)")
    if kind == "clip":
        clip = _resolve_clip(media_pool, "", target)
        return clip, [clip]
    if kind == "bin":
        folder = _resolve_bin(media_pool, target, "", allow_root=True)
        return folder, [c for _, c in addressing.walk_clips(folder)]
    raise InvalidAddress(f"scope must be 'clip' or 'bin', got {scope!r}")


def _category(clip) -> str:
    return compat.get_clip_property(clip).get("Category") or ""


def _classification(obj, clips, call: str, what: str) -> str:
    before = {c.GetUniqueId(): _category(c) for c in clips}
    result = ai_result(getattr(obj, call)())
    if not result:
        raise WriteNotApplied(
            f"Resolve did not {what}: "
            + (result.reason or "it returned False (a clip with no audio is refused)")
        )
    rows = [
        {
            "unique_id": c.GetUniqueId(),
            "name": c.GetName(),
            "before": before[c.GetUniqueId()],
            "after": _category(c),
        }
        for c in clips
    ]
    return json.dumps({"clips": rows, "changed": sum(r["before"] != r["after"] for r in rows)})


@mcp.tool
@safe_resolve_call
def cutmaster_classify_audio(target: str, scope: str = "clip", background: bool = False) -> str:
    """Classify audio of a clip or bin as Dialogue, Music, Effect ... (Resolve 21.0+, Studio).

    ``PerformAudioClassification`` needs no Extras pack.  The clip ``Category`` property is read
    before and after (``''`` to ``Dialogue``); a clip with no audio is refused by Resolve and is
    left unchanged in a bin call.  Not documented as non-blocking: ``background=true`` runs it on
    a job thread and returns a ``job_id`` (``cutmaster_job_status`` gives the result).

    Args:
        target: Clip id or name, or bin id or path.
        scope: ``clip`` or ``bin``.
        background: Run as a background job and return its id.
    """
    if background:
        return run_as_job("classify_audio", lambda: cutmaster_classify_audio(target, scope))
    _require_studio("PerformAudioClassification")
    _, _, mp = _boilerplate()
    obj, clips = _ai_scope(mp, scope, target)
    return _classification(obj, clips, "PerformAudioClassification", "classify the audio")


@mcp.tool
@safe_resolve_call
def cutmaster_clear_audio_classification(target: str, scope: str = "clip") -> str:
    """Clear audio classification of a clip or bin (the ``Category`` becomes ``Uncategorized``).

    Args:
        target: Clip id or name, or bin id or path.
        scope: ``clip`` or ``bin``.
    """
    _require_studio("ClearAudioClassification")
    _, _, mp = _boilerplate()
    obj, clips = _ai_scope(mp, scope, target)
    return _classification(obj, clips, "ClearAudioClassification", "clear the classification")


@mcp.tool
@safe_resolve_call
def cutmaster_analyze_intellisearch(
    target: str,
    scope: str = "clip",
    identify_faces: bool = False,
    better_mode: bool = False,
    background: bool = False,
) -> str:
    """Run IntelliSearch analysis on a clip or bin (Resolve 21.0+, Studio, needs an Extras pack).

    ``AnalyzeForIntellisearch(identifyFaces, isBetterMode)`` needs the pack "AI IntelliSearch -
    Faster" (or "- Better" with ``better_mode``); a missing pack is an error naming the pack and
    its status.  Not on the 21.1.1 non-blocking list: treated as blocking (``background=true``
    runs it on a job thread and returns a ``job_id``; ``cutmaster_job_status`` gives the result).
    Nothing readable changes on the clip, so the result is Resolve's answer only.

    Args:
        target: Clip id or name, or bin id or path.
        scope: ``clip`` or ``bin``.
        identify_faces: Identify faces.
        better_mode: Use the "Better" model.
        background: Run as a background job and return its id.
    """
    if background:
        return run_as_job(
            "analyze_intellisearch",
            lambda: cutmaster_analyze_intellisearch(target, scope, identify_faces, better_mode),
        )
    _require_studio("AnalyzeForIntellisearch")
    resolve, _, mp = _boilerplate()
    obj, clips = _ai_scope(mp, scope, target)
    result = ai_result(obj.AnalyzeForIntellisearch(bool(identify_faces), bool(better_mode)))
    if not result:
        feature = "intellisearch_better" if better_mode else "intellisearch_faster"
        raise WriteNotApplied(
            explain_missing_extra(
                resolve, feature, result.reason or "AnalyzeForIntellisearch returned False"
            )
        )
    return json.dumps({"analyzed": len(clips), "better_mode": bool(better_mode)})


def _slate_markers(clips, color: str) -> list[dict]:
    rows = []
    for clip in clips:
        for frame, marker in sorted((clip.GetMarkers() or {}).items()):
            if str(marker.get("color", "")).lower() == color.lower():
                rows.append(
                    {
                        "unique_id": clip.GetUniqueId(),
                        "name": clip.GetName(),
                        "frame": frame,
                        "duration": marker.get("duration"),
                        "marker_name": marker.get("name"),
                    }
                )
    return rows


@mcp.tool
@safe_resolve_call
def cutmaster_analyze_slate(
    target: str,
    scope: str = "clip",
    marker_color: str = "Blue",
    wait_seconds: float = 30.0,
    status_only: bool = False,
) -> str:
    """Find slates in a clip or bin and mark them (``AnalyzeForSlate``, 21.0+, Studio, Extras pack).

    Needs "AI IntelliSearch - Faster" (a missing pack is an error naming it).  Resolve adds a
    duration marker of ``marker_color`` over each slate; the text written on a slate is not read.
    The job runs in the background on 21.1.1+: this polls ``GetAnalyzeForSlateStatus`` for up to
    ``wait_seconds`` (``{done: false, status}`` when it runs out).  Sends the live ``MARKER_*``
    constant (a plain colour name returns False on 21.2.1.7).  Returns the marker frames and
    durations found.

    Args:
        target: Clip id or name, or bin id or path.
        scope: ``clip`` or ``bin``.
        marker_color: One of the 16 marker colours except none.
        wait_seconds: Seconds to wait for completion (default 30; 0 returns right after the start).
        status_only: Start nothing: read the project's slate status again (after
            ``{done: false}``) and, when it is ``Complete``, the markers found.
    """
    color = (marker_color or "").strip().capitalize()
    if color not in MARKER_COLORS:
        raise InvalidAddress(f"marker_color must be one of {', '.join(sorted(MARKER_COLORS))}")
    if not status_only:
        _require_studio("AnalyzeForSlate")
    resolve, project, mp = _boilerplate()
    obj, clips = _ai_scope(mp, scope, target)
    if status_only:
        out = _status_only("slate", project, "slate analysis")
        out["markers"] = _slate_markers(clips, color) if out["done"] else None
        return json.dumps(out, indent=2, default=str)
    constant = api_constant(resolve, f"MARKER_{color.upper()}")
    record = run_status_job(
        lambda: obj.AnalyzeForSlate(constant), "slate", project=project, wait_seconds=wait_seconds
    )
    state = record["state"]
    if state == "not-started" and record["error"]:
        raise WriteNotApplied(explain_missing_extra(resolve, "slate", str(record["error"])))
    if state == "blocking-build" and not ai_result(record["start_return"]):
        raise WriteNotApplied(
            explain_missing_extra(
                resolve,
                "slate",
                ai_result(record["start_return"]).reason or "AnalyzeForSlate returned False",
            )
        )
    if state in ("failed", "cancelled"):
        raise WriteNotApplied(f"slate analysis {state}: {record['error'] or record['status']}")
    done = state in ("complete", "blocking-build")
    return json.dumps(
        {
            "done": done,
            "state": state,
            "status": record["raw"],
            "markers": _slate_markers(clips, color) if done else None,
            "note": "markers only; the text on a slate is not read",
        },
        indent=2,
        default=str,
    )


_DEBLUR_KEYS = frozenset(
    {
        "FileName",
        "Format",
        "Codec",
        "EncodingProfile",
        "Encoder",
        "UseExtremeMode",
        "UseMarkInMarkOut",
        "RenderAtSourceRes",
        "UseMoreGpuMemory",
    }
)


#: Measured on 21.2.1.7 (2026-12-15, ``api_verification.md``).  ``RemoveMotionBlur`` is not a hang:
#: it blocks the whole scripting bridge (no other call is answered, nor a probe) until the deblurred
#: copy is written to ``~/DaVinci Resolve Media/<project>/Renders``.  320x180 clips: 12 frames 43.0 s,
#: 36 frames 127.4 s and 119.1 s (default output 1920x1080: about 3.3 s per frame plus 4 s); with
#: ``RenderAtSourceRes`` 12 frames 6.0 s, 36 frames 14.3 s, and a 640x360 clip of 144 frames 47.2 s
#: (about 0.35 s per frame).  ``UseExtremeMode`` did not change the time (12 frames: 36.0 s).  The
#: 12 Dec "no return in 300 s" was 144 frames at 1920x1080 output: about 480 s.
_BLUR_FIXED_S = 4.0
_BLUR_S_PER_FRAME = 3.3
_BLUR_S_PER_FRAME_SOURCE_RES = 0.35
_BLUR_OUTPUT_PIXELS = 1920 * 1080  # default output size when RenderAtSourceRes is off
_BLUR_MEASURED_SOURCE_PIXELS = 640 * 360  # largest source measured at source resolution
_BLUR_MAX_BLOCKING_S = 120.0


def _clip_frames_and_pixels(clip, use_marks: bool) -> tuple[int, int]:
    """``(frames to process, pixels per frame)``; 0 for what Resolve does not report."""
    props = compat.get_clip_property(clip)
    try:
        frames = int(float(props.get("Frames") or 0))
    except (TypeError, ValueError):
        frames = 0
    if use_marks and callable(getattr(clip, "GetMarkInOut", None)):
        video = _read_marks(clip).get("video") or {}
        if "in" in video and "out" in video:
            frames = max(0, int(video["out"]) - int(video["in"]) + 1)
    try:
        width, height = (int(v) for v in str(props.get("Resolution") or "").lower().split("x"))
    except ValueError:
        width = height = 0
    return frames, width * height


def blur_blocking_estimate(clips, options: dict | None) -> float:
    """Seconds ``RemoveMotionBlur`` is expected to block Resolve for ``clips`` (see the constants)."""
    options = options or {}
    source_res = bool(options.get("RenderAtSourceRes", False))
    use_marks = options.get("UseMarkInMarkOut", True) is not False
    total = 0.0
    for clip in clips:
        frames, pixels = _clip_frames_and_pixels(clip, use_marks)
        if frames <= 0:
            continue
        if source_res:
            per_frame = _BLUR_S_PER_FRAME_SOURCE_RES * max(
                1.0, pixels / _BLUR_MEASURED_SOURCE_PIXELS
            )
        else:
            per_frame = _BLUR_S_PER_FRAME * max(1.0, pixels / _BLUR_OUTPUT_PIXELS)
        total += _BLUR_FIXED_S + frames * per_frame
    return total


@mcp.tool
@safe_resolve_call
def cutmaster_remove_motion_blur(
    target: str,
    scope: str = "clip",
    options: dict | None = None,
    confirm: bool = False,
    background: bool = False,
    max_blocking_seconds: float = _BLUR_MAX_BLOCKING_S,
) -> str:
    """Render deblurred copies of a clip or bin (``RemoveMotionBlur``, 21.0+, Studio).

    RENDERS NEW MEDIA and BLOCKS the scripting bridge until done, so ``confirm=true`` is required.
    It is slow, not hung (measured on 21.2.1.7): the default output is 1920x1080 at about 3.3 s
    per frame (36 frames of a 320x180 clip took 2 minutes, 144 frames about 8 minutes) and while it
    runs Resolve answers no other call.  With ``RenderAtSourceRes`` true it is about 0.35 s per
    frame (144 frames of 640x360: 47 s).  The call is refused before it starts when the estimate
    for the frames in scope exceeds ``max_blocking_seconds`` (default 120): narrow the range
    (``cutmaster_set_clip_marks``; only the mark in/out range is processed by default), set
    ``RenderAtSourceRes`` true, or raise ``max_blocking_seconds`` deliberately.  The copy is written
    to ``~/DaVinci Resolve Media/<project>/Renders``.  The source stays.  Returns
    ``[{source_id, new_id, new_name}]``.  ``options`` (``DeblurOptions``, sent as given):
    ``FileName`` (default ``'%{Source Name} Deblur'``), ``Format``, ``Codec``, ``EncodingProfile``
    (H.264/H.265), ``Encoder`` (``Native``/``MainConcept``, H.265), ``UseExtremeMode`` (True),
    ``UseMarkInMarkOut`` (True), ``RenderAtSourceRes`` (False), ``UseMoreGpuMemory`` (False).

    Args:
        target: Clip id or name, or bin id or path.
        scope: ``clip`` or ``bin``.
        options: Deblur options object.
        confirm: Required: this renders media and blocks Resolve.
        background: Run as a background job and return a ``job_id`` at once
            (``cutmaster_job_status`` gives the result); Resolve is still busy meanwhile.
        max_blocking_seconds: Longest estimated block accepted; the estimate is frames x measured
            seconds per frame (a clip whose frame count Resolve does not report is not estimated).
    """
    if options is not None and (not isinstance(options, dict) or set(options) - _DEBLUR_KEYS):
        raise InvalidAddress(f"options must be an object with keys from {sorted(_DEBLUR_KEYS)}")
    if not confirm:
        raise ConfirmationRequired(
            "RemoveMotionBlur renders new media and blocks Resolve until it finishes",
            remediation="Pass confirm=true.",
        )
    if background:
        return run_as_job(
            "remove_motion_blur",
            lambda: cutmaster_remove_motion_blur(
                target,
                scope,
                options,
                confirm=True,
                max_blocking_seconds=max_blocking_seconds,
            ),
        )
    _require_studio("RemoveMotionBlur")
    _, _, mp = _boilerplate()
    obj, clips = _ai_scope(mp, scope, target)
    estimate = blur_blocking_estimate(clips, options)
    if estimate > max_blocking_seconds:
        raise TrapRefused(
            f"RemoveMotionBlur would block Resolve for about {estimate:.0f} s "
            f"(limit {max_blocking_seconds:g} s); measured on 21.2.1.7: about 3.3 s per frame at "
            "the default 1920x1080 output and about 0.35 s per frame with RenderAtSourceRes, and "
            "no other call is answered meanwhile.",
            symbol="MediaPoolItem.RemoveMotionBlur",
            remediation=(
                "Process fewer frames (cutmaster_set_clip_marks), pass options "
                "{'RenderAtSourceRes': true}, or raise max_blocking_seconds."
            ),
        )
    with resolve_gate.long_resolve_op("remove_motion_blur"):
        raw = (
            obj.RemoveMotionBlur(options or {})
            if scope.lower() == "clip"
            else (obj.RemoveMotionBlur(options) if options else obj.RemoveMotionBlur())
        )
    result = ai_result(raw)
    if not result:
        raise WriteNotApplied(
            f"Resolve did not remove motion blur: {result.reason or 'returned False; nothing was rendered'}"
        )
    pairs = [(clips[0], raw)] if scope.lower() == "clip" else [tuple(p) for p in raw]
    return json.dumps(
        [
            {"source_id": src.GetUniqueId(), "new_id": new.GetUniqueId(), "new_name": new.GetName()}
            for src, new in pairs
        ]
    )


# ---------------------------------------------------------------------------
# Phase 3 (L2-P-020): find Magic Mask nodes before a render
# ---------------------------------------------------------------------------


def _mask_nodes(graph, where: str) -> list[dict]:
    """Nodes of ``graph`` whose label or tool list mentions a Magic Mask."""
    found = []
    for index in range(1, int(graph.GetNumNodes() or 0) + 1):
        label = graph.GetNodeLabel(index) or ""
        tools = graph.GetToolsInNode(index) or []
        text = " ".join([label, *map(str, tools)]).lower()
        if "magic mask" in text or "magicmask" in text:
            found.append({"graph": where, "node_index": index, "node_label": label, "tools": tools})
    return found


@mcp.tool
@safe_resolve_call
def cutmaster_find_magic_masks(timeline: str = "", allow_node_scan: bool = False) -> str:
    """List timeline items whose color nodes hold a Magic Mask (read-only; run before a render).

    An untracked Magic Mask can make a render fail with "Unable to load project".  Walks every
    video clip's node graph and its color group's pre- and post-clip graphs (``GetNumNodes``,
    ``GetNodeLabel``, ``GetToolsInNode``) and reports nodes whose label or tools mention Magic
    Mask.  ``GetToolsInNode`` crashed Resolve 19.1.3 on some graphs, so below 21 it needs
    ``allow_node_scan``.  Returns ``{items_scanned, masks: [{timeline_item_id, name, track, graph,
    node_index, node_label, tools}], unreadable}``.

    Args:
        timeline: Timeline id or name ('' = the current timeline).
        allow_node_scan: Allow the node scan on Resolve below 21.0.
    """
    _, project, _ = _boilerplate()
    if build_at_least("21.0") is False and not allow_node_scan:
        raise InvalidAddress(
            "GetToolsInNode crashed Resolve 19.1.3 on some graphs; pass allow_node_scan=true to scan anyway"
        )
    tl = (
        addressing.resolve_timeline(project, timeline) if timeline else project.GetCurrentTimeline()
    )
    if not tl:
        raise TimelineNotFound("No current timeline.")
    masks, scanned, unreadable, seen_groups = [], 0, 0, set()
    for track in range(1, int(tl.GetTrackCount("video") or 0) + 1):
        items = tl.GetItemListInTrack("video", track) or []
        for item, kind in zip(items, addressing.classify_items(items, "video"), strict=True):
            if kind != "clip":
                continue
            scanned += 1
            where = {"timeline_item_id": item.GetUniqueId(), "name": item.GetName(), "track": track}
            graphs = [("clip", item.GetNodeGraph() if api_has(item, "GetNodeGraph") else None)]
            group = item.GetColorGroup() if api_has(item, "GetColorGroup") else None
            if group and group.GetName() not in seen_groups:
                seen_groups.add(group.GetName())
                graphs += [
                    ("group_pre", group.GetPreClipNodeGraph()),
                    ("group_post", group.GetPostClipNodeGraph()),
                ]
            for label, graph in graphs:
                if graph is None:
                    unreadable += 1
                    continue
                masks += [dict(where, **m) for m in _mask_nodes(graph, label)]
    return json.dumps(
        {
            "timeline": tl.GetName(),
            "items_scanned": scanned,
            "masks": masks,
            "unreadable": unreadable,
        }
    )
