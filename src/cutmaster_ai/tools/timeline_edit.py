"""Timeline editing tools — clip properties, transform, composite, speed, generators.

Item addressing (L3)
--------------------
Every item tool takes ``timeline_item_id`` (a unique id; wins when given) and,
as a fallback, the ``track_type`` / ``track_index`` / ``item_index`` triple.
Tool-facing, **both indexes are 1-based**: ``item_index=1`` is the first item on
the track.  Unique ids are the stable address: on Resolve 21.1+ item lists can
include transitions, so a position shifts when one is added.

The colour, Fusion, DCTL, clip-AI, grade and intelligence tools are 1-based too: they
address by position through ``addressing.resolve_item`` and refuse 0 with the same
message (``addressing.item_index_below_one``).  The legacy ``_get_timeline_item`` is not
tool-facing and keeps its **0-based** ``item_index`` unless called with ``one_based=True``.
"""

import contextlib
import json

from .. import addressing, compat, context, readback
from ..config import mcp
from ..constants import COMPOSITE_MODES, TRACK_TYPES
from ..errors import (
    AddressNotFound,
    InvalidAddress,
    ItemNotFound,
    ResolveVersionTooOld,
    TimelineNotFound,
    WriteNotApplied,
    api_has,
    safe_resolve_call,
)
from ..resolve import _boilerplate, _ser

# ---------------------------------------------------------------------------
# Locating a timeline item
# ---------------------------------------------------------------------------


class _TimelineGone(TimelineNotFound, ValueError):
    """No current timeline (also a ``ValueError``: callers used to catch that)."""


class _ItemIndexError(ItemNotFound, ValueError):
    """A positional item address that does not resolve (also a ``ValueError``)."""


def _check_track_type(track_type: str) -> None:
    if track_type not in TRACK_TYPES:
        raise InvalidAddress(
            f"Invalid track type {track_type!r}. Valid: {', '.join(sorted(TRACK_TYPES))}"
        )


def _pick_item(
    tl,
    track_type: str,
    track_index: int,
    item_index: int,
    *,
    timeline_item_id=None,
    one_based: bool = False,
):
    """The item on timeline ``tl``: by unique id when given, else by position."""
    if timeline_item_id:
        try:
            return addressing.resolve_item(tl, str(timeline_item_id))
        except AddressNotFound as exc:
            raise _ItemIndexError(str(exc)) from exc
    _check_track_type(track_type)
    if isinstance(item_index, bool) or not isinstance(item_index, int):
        raise InvalidAddress(f"item_index must be a whole number, got {item_index!r}")
    first = 1 if one_based else 0
    if item_index < first:
        if one_based:
            raise _ItemIndexError(addressing.item_index_below_one(item_index))
        raise _ItemIndexError(f"Item index {item_index} is below {first}.")
    items = tl.GetItemListInTrack(track_type, track_index) or []
    if not items:
        raise _ItemIndexError(f"No items on {track_type} track {track_index}.")
    pos = item_index - first
    if pos >= len(items):
        raise _ItemIndexError(
            f"Item index {item_index} out of range ({first}-{len(items) - 1 + first}) "
            f"on {track_type} track {track_index}."
        )
    return items[pos]


def _get_timeline_item(
    project,
    track_type: str,
    track_index: int,
    item_index: int,
    *,
    timeline_item_id=None,
    timeline=None,
    one_based: bool = False,
):
    """Retrieve a timeline item.  Returns ``(timeline, item)``.

    The four positional arguments and the return shape are unchanged (L3-R-019).
    ``item_index`` is **0-based** unless ``one_based=True``.  With
    ``timeline_item_id`` the item is found by unique id
    (``Timeline.GetItemsByUniqueIds`` on 21.2.1, a track scan below it).
    ``timeline`` (a name or unique id) addresses a timeline other than the
    current one without switching to it.
    """
    tl = (
        addressing.resolve_timeline(project, timeline) if timeline else project.GetCurrentTimeline()
    )
    if not tl:
        raise _TimelineGone("No current timeline.")
    return tl, _pick_item(
        tl,
        track_type,
        track_index,
        item_index,
        timeline_item_id=timeline_item_id,
        one_based=one_based,
    )


@contextlib.contextmanager
def _timeline_scope(project, timeline: str = "", calls=()):
    """Yield the target timeline (AP-5).

    ``timeline`` empty: the current timeline.  A name or unique id: that timeline
    handle, made current for the body (and restored after, also on failure) when
    any of ``calls`` acts on the current timeline.  An empty ``calls`` means
    "unknown": switch.  Pass the Resolve method names a read-only body uses so a
    plain read never moves the user's timeline.
    """
    if timeline:
        with addressing.use_timeline(project, timeline, calls) as tl:
            yield tl
        return
    tl = project.GetCurrentTimeline()
    if not tl:
        raise _TimelineGone("No current timeline.")
    yield tl


@contextlib.contextmanager
def _item_scope(
    project,
    *,
    timeline: str = "",
    timeline_item_id: str = "",
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    calls=(),
):
    """Yield ``(timeline, item)`` for a tool-facing (1-based) address."""
    with _timeline_scope(project, timeline, calls) as tl:
        item = _pick_item(
            tl,
            track_type,
            track_index,
            item_index,
            timeline_item_id=timeline_item_id,
            one_based=True,
        )
        yield tl, item


_READ_ITEM_CALLS = ("GetItemListInTrack", "GetItemsByUniqueIds", "GetProperties")


# ---------------------------------------------------------------------------
# Writing item properties (shared by every property tool)
# ---------------------------------------------------------------------------

_BOOL_KEYS = frozenset(
    {
        "ZoomGang",
        "FlipX",
        "FlipY",
        "CropRetain",
        "TransformEnabled",
        "CroppingEnabled",
        "DynamicZoomEnabled",
        "CompositeEnabled",
        "LensCorrectionEnabled",
        "RetimeAndScalingEnabled",
        "AudioVolumeEnabled",
        "AudioPanEnabled",
        "AudioPitchEnabled",
    }
)
_CONSTANT_PREFIXES = ("SCALE_", "MOTION_EST_", "RETIME_", "COMPOSITE_")
_ACTIVE_TIMELINE_ONLY = ("AudioVoiceIsolation", "AudioDialogueLeveler")
_READ_ONLY_KEYS = frozenset({"TransitionType", "TransitionCategory"})
#: ``TimelineItemProperties`` in the 21.2.1 stub.
_DOCUMENTED_KEYS = frozenset(
    {
        "TransformEnabled", "Pan", "Tilt", "ZoomX", "ZoomY", "ZoomGang", "RotationAngle",
        "AnchorPointX", "AnchorPointY", "Pitch", "Yaw", "FlipX", "FlipY", "CroppingEnabled",
        "CropLeft", "CropRight", "CropTop", "CropBottom", "CropSoftness", "CropRetain",
        "DynamicZoomEnabled", "DynamicZoomEase", "CompositeEnabled", "CompositeMode", "Opacity",
        "LensCorrectionEnabled", "Distortion", "RetimeAndScalingEnabled", "RetimeProcess",
        "MotionEstimation", "Scaling", "ResizeFilter", "AudioVolumeEnabled", "AudioVolume",
        "AudioPanEnabled", "AudioPan", "AudioPitchEnabled", "AudioPitchSemiTones",
        "AudioPitchCents", "AudioVoiceIsolationEnabled", "AudioVoiceIsolationAmount",
        "AudioDialogueLevelerEnabled", "AudioDialogueLevelerMode",
        "AudioDialogueLevelerReduceLoudDialogue", "AudioDialogueLevelerLiftSoftDialogue",
        "AudioDialogueLevelerBackgroundReduction", "AudioDialogueLevelerOutputGain",
        "TransitionType", "TransitionCategory", "TransitionDuration", "TransitionAlignment",
    }
)  # fmt: skip


def _coerce_value(resolve, key: str, value):
    """Turn a tool string into what ``SetProperties`` takes for ``key``."""
    if not isinstance(value, str):
        return value
    text = value.strip()
    if key in _BOOL_KEYS:
        low = text.lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
        raise InvalidAddress(f"{key} takes true or false, got {value!r}")
    if text.upper().startswith(_CONSTANT_PREFIXES):
        const = getattr(resolve, text.upper(), None)
        if const is None:
            raise ResolveVersionTooOld(
                f"Resolve constant {text.upper()} is not exposed on this build "
                "(constants register after a timeline has been fetched)"
            )
        return const
    try:
        number = float(text)
    except ValueError:
        return value
    return int(number) if number == int(number) else number


def _status_of(entries: dict) -> bool | None:
    flags = [e["verified"] for e in entries.values()]
    if not flags:
        return None
    if any(f is False for f in flags):
        return False
    if all(f is True for f in flags):
        return True
    return None


def _write_properties(item, props: dict, *, tl=None, project=None, kind_hint: str = "") -> dict:
    """``SetProperties({...})`` through ``compat`` with a read-back per key.

    ``SetProperties`` validates every key and value before applying any, so a
    refusal wrote nothing (the deprecated per-key fallback can be partial; the
    error says so).  A value beyond the documented range is clipped by Resolve,
    which shows as ``clipped`` rather than as a failed write.
    """
    if not props:
        raise InvalidAddress("no property values provided")
    readonly = sorted(k for k in props if k in _READ_ONLY_KEYS)
    if readonly:
        raise InvalidAddress(f"{readonly} are read-only item properties")

    def apply():
        needs_active = any(k.startswith(_ACTIVE_TIMELINE_ONLY) for k in props)
        if needs_active and tl is not None and project is not None:
            with context.restoring_timeline(project, tl):
                return compat.set_properties(item, props)
        return compat.set_properties(item, props)

    result = apply()
    if not result:
        if result.form == "deprecated":
            culprit = (
                f"key {result.failed_key!r} was not accepted. Earlier keys may have been "
                "applied (this build only has the per-key form)."
            )
        else:
            unknown = sorted(k for k in props if k not in _DOCUMENTED_KEYS)
            culprit = (
                f"undocumented key(s) {unknown} are the likely cause."
                if unknown
                else f"Resolve does not say which of {sorted(props)} it rejected (a value of the "
                "wrong type, or a section this item does not have)."
            )
            culprit += " Nothing was written (SetProperties is all or none)."
        pointer = ""
        if kind_hint == "generator":
            pointer = (
                " On a title, Text+ rejects item properties: use cutmaster_set_title_text "
                "to change the text."
            )
        raise WriteNotApplied(f"Resolve refused the property write: {culprit}{pointer}")
    entries = {}
    for key, wanted in props.items():
        res = readback.verify_by_readback(None, lambda k=key: compat.get_property(item, k), wanted)
        entry = {"requested": wanted, "readback": res["readback"], "verified": res["verified"]}
        if res["verified"] is False and all(
            isinstance(x, int | float) and not isinstance(x, bool)
            for x in (wanted, res["readback"])
        ):
            entry["clipped"] = True  # Resolve clips out-of-range values
        entries[key] = entry
    return {"properties": entries, "verified": _status_of(entries), "form": result.form}


def _kind_of(item, track_type: str = "") -> str:
    try:
        return addressing.classify_item(item, track_type=track_type or None)
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# Listing items
# ---------------------------------------------------------------------------


def _read(obj, method: str):
    """``obj.method()`` or None when the build or fake has no such method."""
    return getattr(obj, method)() if api_has(obj, method) else None


def describe_track_items(tl, track_type: str, track_index: int) -> list[dict]:
    """One row per item on a track: ``{index, unique_id, name, start, end, duration, kind, ...}``.

    ``index`` is 1-based.  ``start`` / ``end`` are timeline-absolute and ``end``
    is exclusive; ``start_relative`` / ``end_relative`` are counted from the
    timeline start.  ``kind`` is ``clip``, ``transition``, ``generator`` or
    ``subtitle`` (``GetType()`` where the build has it, geometry otherwise); a
    transition row also carries ``transition`` with its type, category,
    duration and alignment (21.1.2+).  This is the one classifier: L7 and L8
    import it.
    """
    _check_track_type(track_type)
    count = int(tl.GetTrackCount(track_type) or 0)
    if track_index < 1 or track_index > count:
        raise AddressNotFound(
            f"{track_type} track {track_index} does not exist (1..{count})",
            unresolved=[(track_type, track_index)],
        )
    items = tl.GetItemListInTrack(track_type, track_index) or []
    kinds = addressing.classify_items(items, track_type)
    tl_start = addressing.timeline_start_frame(tl) if api_has(tl, "GetStartFrame") else None
    rows = []
    for pos, (item, kind) in enumerate(zip(items, kinds, strict=True), 1):
        start, end = _read(item, "GetStart"), _read(item, "GetEnd")
        duration = _read(item, "GetDuration")
        if duration is None and start is not None and end is not None:
            duration = end - start  # end is exclusive
        row = {
            "index": pos,
            "unique_id": _read(item, "GetUniqueId"),
            "name": _read(item, "GetName"),
            "start": start,
            "end": end,
            "duration": duration,
            "start_relative": None if None in (start, tl_start) else start - tl_start,
            "end_relative": None if None in (end, tl_start) else end - tl_start,
            "kind": kind,
        }
        if api_has(item, "GetType"):
            with contextlib.suppress(Exception):
                row["item_type"] = item.GetType()
        if kind == "transition":
            row["transition"] = {
                "type": compat.get_property(item, "TransitionType"),
                "category": compat.get_property(item, "TransitionCategory"),
                "duration": compat.get_property(item, "TransitionDuration"),
                "alignment": compat.get_property(item, "TransitionAlignment"),
            }
        rows.append(row)
    return rows


@mcp.tool
@safe_resolve_call
def cutmaster_list_timeline_items(
    track_type: str = "video",
    track_index: int = 1,
    timeline: str = "",
) -> str:
    """List all items on a timeline track.

    Each row has a 1-based ``index``, the item's ``unique_id`` (use it as
    ``timeline_item_id`` in item tools), ``start`` and ``end`` (timeline-absolute
    frames, ``end`` exclusive), ``duration``, ``start_relative`` / ``end_relative``
    (frames from the timeline start) and a ``kind`` (clip, transition, generator,
    subtitle).  On Resolve 21.1+ transitions can appear in the list, so positions
    shift when one is added: prefer ids.

    Args:
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _check_track_type(track_type)
    _, project, _ = _boilerplate()
    with _timeline_scope(
        project, timeline, ("GetItemListInTrack", "GetTrackCount", "GetStartFrame")
    ) as tl:
        rows = describe_track_items(tl, track_type, track_index)
    return json.dumps(
        {"track": f"{track_type} {track_index}", "count": len(rows), "items": rows},
        indent=2,
    )


# ---------------------------------------------------------------------------
# Item properties
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_get_item_property(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    key: str = "",
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Get a property from a timeline item.

    Args:
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        item_index: 1-based item position on the track (1 = first). Ignored when
            ``timeline_item_id`` is given.
        key: Property key, or empty for all properties.
        timeline_item_id: Unique id of the item (see cutmaster_list_timeline_items).
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    with _item_scope(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
        calls=_READ_ITEM_CALLS,
    ) as (_, item):
        if key:
            return json.dumps({key: _ser(compat.get_property(item, key))}, indent=2)
        return json.dumps(_ser(compat.get_properties(item)), indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_set_item_property(
    key: str,
    value: str,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Set a property on a timeline item and report what Resolve now holds.

    Documented keys (Resolve 21.2.1): Pan, Tilt, ZoomX, ZoomY, ZoomGang,
    RotationAngle, AnchorPointX, AnchorPointY, Pitch, Yaw, FlipX, FlipY,
    CropLeft, CropRight, CropTop, CropBottom, CropSoftness, CropRetain,
    CompositeMode (a COMPOSITE_* constant), Opacity (0-100), RetimeProcess (a
    RETIME_* constant), MotionEstimation (a MOTION_EST_* constant), Scaling (a
    SCALE_* constant), ResizeFilter, Distortion, DynamicZoomEase, and the
    section toggles TransformEnabled, CroppingEnabled, DynamicZoomEnabled,
    CompositeEnabled, LensCorrectionEnabled, RetimeAndScalingEnabled (21.1).
    Transition items (21.1.2): TransitionDuration, TransitionAlignment
    ('left', 'center', 'right'); TransitionType and TransitionCategory are
    read-only.  Constants may be passed by name (``SCALE_FIT``).  Booleans are
    'true' or 'false'.

    The result is ``{properties: {key: {requested, readback, verified}}}``.  A
    value beyond a key's range is clipped by Resolve, which shows as
    ``clipped``, not as a failure.  A write on a clip that carries Inspector
    keyframes reads back but the render ignores it.  Audio keys
    (AudioVolume, AudioPan, AudioPitch*, voice isolation) belong to the audio
    tools.  SpeedFactor and ScalingPreset are not Resolve keys (use
    cutmaster_set_speed and ``Scaling``).

    Args:
        key: Property key.
        value: Property value.
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        item_index: 1-based item position on the track (1 = first). Ignored when
            ``timeline_item_id`` is given.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    resolve, project, _ = _boilerplate()
    with _item_scope(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    ) as (tl, item):
        coerced = _coerce_value(resolve, key, value)
        out = _write_properties(
            item, {key: coerced}, tl=tl, project=project, kind_hint=_kind_of(item, track_type)
        )
    return json.dumps(_ser(out), indent=2)


_COMPOSITE_IRREGULAR = {
    "Difference": "DIFF",
    "Saturation": "SATURATE",
    "Color": "COLORIZE",
    "Luminosity": "LUM",
}
_COMPOSITE_EXTRA = frozenset(
    {
        "Divide",
        "Darker Color",
        "Lighter Color",
        "Luma Mask",
        "Foreground",
        "Alpha",
        "Inverted Alpha",
        "Inverted Lum",
    }
)


def _composite_constant_name(mode: str) -> str:
    if mode.upper().startswith("COMPOSITE_"):
        return mode.upper()
    return "COMPOSITE_" + _COMPOSITE_IRREGULAR.get(mode, mode.upper().replace(" ", "_"))


@mcp.tool
@safe_resolve_call
def cutmaster_set_composite_mode(
    mode: str,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Set the composite/blend mode on a timeline item.

    The mode name maps to Resolve's ``COMPOSITE_*`` constant (read from the live
    Resolve object); the property reads back as that number.

    Args:
        mode: Blend mode (Normal, Add, Multiply, Screen, Overlay, ...) or a
            COMPOSITE_* constant name.
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    allowed = COMPOSITE_MODES | _COMPOSITE_EXTRA
    if mode not in allowed and not mode.upper().startswith("COMPOSITE_"):
        raise InvalidAddress(f"Invalid mode '{mode}'. Valid: {', '.join(sorted(allowed))}")
    resolve, project, _ = _boilerplate()
    with _item_scope(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    ) as (tl, item):
        const_name = _composite_constant_name(mode)
        const = getattr(resolve, const_name, None)
        if const is None:
            raise ResolveVersionTooOld(
                f"Resolve constant {const_name} is not exposed on this build"
            )
        out = _write_properties(item, {"CompositeMode": const}, tl=tl, project=project)
    out["mode"] = mode
    out["constant"] = const_name
    return json.dumps(_ser(out), indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_set_opacity(
    opacity: float,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Set the opacity of a timeline item (0.0 to 100.0) and read it back.

    On a clip with Inspector keyframes the value reads back but the render
    ignores it.

    Args:
        opacity: Opacity percentage, 0-100.
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    if not 0.0 <= float(opacity) <= 100.0:
        raise InvalidAddress(f"opacity must be between 0 and 100, got {opacity}")
    _, project, _ = _boilerplate()
    with _item_scope(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    ) as (tl, item):
        out = _write_properties(item, {"Opacity": opacity}, tl=tl, project=project)
    return json.dumps(_ser(out), indent=2)


def _fitted_size(tl, item) -> tuple[float, float, float, float]:
    """``(fitted_w, fitted_h, timeline_w, timeline_h)`` for scale-to-fit, in pixels."""
    pool = item.GetMediaPoolItem()
    res = compat.get_clip_property(pool, "Resolution") if pool else None
    try:
        sw, sh = (float(x) for x in str(res).lower().replace(" ", "").split("x"))
        tw = float(compat.get_setting(tl, "timelineResolutionWidth"))
        th = float(compat.get_setting(tl, "timelineResolutionHeight"))
    except (TypeError, ValueError) as exc:
        raise InvalidAddress(
            "pan_px / tilt_px need the item's media Resolution and the timeline resolution; "
            "set Pan / Tilt directly for this item"
        ) from exc
    fit = min(tw / sw, th / sh)
    return sw * fit, sh * fit, tw, th


@mcp.tool
@safe_resolve_call
def cutmaster_set_transform(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    zoom_x: float | None = None,
    zoom_y: float | None = None,
    pan: float | None = None,
    tilt: float | None = None,
    rotation: float | None = None,
    anchor_x: float | None = None,
    anchor_y: float | None = None,
    pan_px: float | None = None,
    tilt_px: float | None = None,
    zoom_gang: bool | None = None,
    flip_x: bool | None = None,
    flip_y: bool | None = None,
    pitch: float | None = None,
    yaw: float | None = None,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Set transform properties on a timeline item in one call.

    All parameters are optional: only provided values are applied, in a single
    ``SetProperties`` call, which validates every key before applying any (all or
    none; the error names the failing key).  The result lists each key's
    readback.

    Units: ``pan`` moves ``pan * fittedWidth / timelineWidth`` pixels and ``tilt``
    moves ``tilt * fittedHeight / timelineHeight`` pixels (up is positive); zoom
    is relative to the fitted image (measured for scale-to-fit).  ``pan_px`` and
    ``tilt_px`` are the same moves in timeline pixels (computed from the item's
    media size).  On a clip with Inspector keyframes the write reads back but the
    render ignores it.

    Args:
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        zoom_x: Horizontal zoom factor.
        zoom_y: Vertical zoom factor.
        pan: Horizontal position (see Units).
        tilt: Vertical position (see Units).
        rotation: Rotation angle in degrees.
        anchor_x: Anchor point X.
        anchor_y: Anchor point Y.
        pan_px: Horizontal move in timeline pixels (instead of ``pan``).
        tilt_px: Vertical move in timeline pixels (instead of ``tilt``).
        zoom_gang: Gang ZoomX and ZoomY.
        flip_x: Flip horizontally.
        flip_y: Flip vertically.
        pitch: Pitch, -1.5 to 1.5.
        yaw: Yaw, -1.5 to 1.5.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    if pan is not None and pan_px is not None:
        raise InvalidAddress("give pan or pan_px, not both")
    if tilt is not None and tilt_px is not None:
        raise InvalidAddress("give tilt or tilt_px, not both")
    values = {
        "ZoomX": zoom_x,
        "ZoomY": zoom_y,
        "Pan": pan,
        "Tilt": tilt,
        "RotationAngle": rotation,
        "AnchorPointX": anchor_x,
        "AnchorPointY": anchor_y,
        "ZoomGang": zoom_gang,
        "FlipX": flip_x,
        "FlipY": flip_y,
        "Pitch": pitch,
        "Yaw": yaw,
    }
    props = {k: v for k, v in values.items() if v is not None}
    if not props and pan_px is None and tilt_px is None:
        raise InvalidAddress("No transform values provided.")
    _, project, _ = _boilerplate()
    with _item_scope(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    ) as (tl, item):
        if pan_px is not None or tilt_px is not None:
            fw, fh, tw, th = _fitted_size(tl, item)
            if pan_px is not None:
                props["Pan"] = pan_px * tw / fw
            if tilt_px is not None:
                props["Tilt"] = tilt_px * th / fh
        out = _write_properties(item, props, tl=tl, project=project)
    return json.dumps(_ser(out), indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_set_crop(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    left: float | None = None,
    right: float | None = None,
    top: float | None = None,
    bottom: float | None = None,
    softness: float | None = None,
    retain: bool | None = None,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Set crop values on a timeline item (all keys in one all-or-none write).

    Crop values are in pixels (0 to width / height).  On a clip with Inspector
    keyframes the write reads back but the render ignores it.

    Args:
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        left: Left crop.
        right: Right crop.
        top: Top crop.
        bottom: Bottom crop.
        softness: Crop softness, -100 to 100.
        retain: Retain image position.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    values = {
        "CropLeft": left,
        "CropRight": right,
        "CropTop": top,
        "CropBottom": bottom,
        "CropSoftness": softness,
        "CropRetain": retain,
    }
    props = {k: v for k, v in values.items() if v is not None}
    if not props:
        raise InvalidAddress("No crop values provided.")
    _, project, _ = _boilerplate()
    with _item_scope(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    ) as (tl, item):
        out = _write_properties(item, props, tl=tl, project=project)
    return json.dumps(_ser(out), indent=2)


_RETIME_NAMES = {
    "useproject": "RETIME_USE_PROJECT",
    "nearestframe": "RETIME_NEAREST",
    "nearest": "RETIME_NEAREST",
    "frameblend": "RETIME_FRAME_BLEND",
    "opticalflow": "RETIME_OPTICAL_FLOW",
}


def _retime_constant_name(name: str) -> str:
    key = name.strip().replace("_", "").replace(" ", "").lower()
    if key.startswith("retime"):
        return name.strip().upper()
    if key in _RETIME_NAMES:
        return _RETIME_NAMES[key]
    raise InvalidAddress(
        f"Invalid retime process {name!r}. Valid: NearestFrame, FrameBlend, OpticalFlow, UseProject"
    )


def _motion_constant_name(name: str) -> str:
    text = name.strip().upper().replace(" ", "_")
    return text if text.startswith("MOTION_EST_") else f"MOTION_EST_{text}"


@mcp.tool
@safe_resolve_call
def cutmaster_set_speed(
    speed: float,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    retime_process: str = "",
    motion_estimation: str = "",
    pitch_correction: bool | None = None,
    stretch_keyframes: bool = False,
    ripple: bool = False,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Set the playback speed of a video timeline item (Resolve 21.1 and later).

    ``SetSpeed`` is the only speed write; on an earlier build the tool says so and
    changes nothing.  ``speed`` 0 is a freeze frame.  Retime quality
    (``retime_process``, ``motion_estimation``) is written first as constants.
    The result reports ``GetSpeed()``.  Audio speed is not promised: an audio
    timemap can read back retimed and still render at 100%.  Without ``ripple`` the
    item keeps its start: slowing to 50% keeps its length and uses half the source
    (a 143-frame item reads source 0 to 71), speeding up to 200% shortens it and leaves
    a gap (measured on 21.2.1.7); with ``ripple`` the length follows the speed.

    Args:
        speed: Speed factor (1.0 = normal, 0.5 = half speed, 2.0 = double, 0 = freeze).
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        retime_process: Empty (leave as is), 'UseProject', 'NearestFrame', 'FrameBlend'
            or 'OpticalFlow'.
        motion_estimation: Empty (leave as is) or a MOTION_EST_* name such as
            'STANDARD_BETTER', 'ENHANCED_FASTER', 'SPEED_WARP_BETTER', 'USE_PROJECT'.
        pitch_correction: Pitch correction of linked audio; None keeps the clip's state.
        stretch_keyframes: Stretch keyframes to fit.
        ripple: Ripple the timeline.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    if speed < 0:
        raise InvalidAddress("speed must be 0 (freeze) or positive; reverse is not supported here")
    resolve, project, _ = _boilerplate()
    with _item_scope(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    ) as (tl, item):
        if not api_has(item, "SetSpeed"):
            raise ResolveVersionTooOld(
                "needs Resolve >= 21.1: there is no speed write on earlier builds "
                "(SetSpeed is missing on this build)",
                floor="21.1",
            )
        quality: dict = {}
        if retime_process:
            name = _retime_constant_name(retime_process)
            const = getattr(resolve, name, None)
            if const is None:
                raise ResolveVersionTooOld(f"Resolve constant {name} is not exposed on this build")
            quality["RetimeProcess"] = const
        if motion_estimation:
            name = _motion_constant_name(motion_estimation)
            const = getattr(resolve, name, None)
            if const is None:
                raise InvalidAddress(f"Unknown motion estimation {motion_estimation!r} ({name})")
            quality["MotionEstimation"] = const
        out: dict = {}
        if quality:
            out["quality"] = _write_properties(item, quality, tl=tl, project=project)
        options: dict = {
            "Percentage": float(speed) * 100.0,
            "StretchKeyframesToFit": bool(stretch_keyframes),
            "RippleTimeline": bool(ripple),
        }
        if pitch_correction is not None:
            options["PitchCorrection"] = bool(pitch_correction)
        if not item.SetSpeed(options):
            raise WriteNotApplied(
                "SetSpeed returned False: Resolve refused the speed change "
                "(a locked track or an item type that cannot be retimed)"
            )
        got = item.GetSpeed() or {}
        want = float(speed) * 100.0
        read = got.get("Percentage") if isinstance(got, dict) else None
        res = readback.verify_by_readback(None, lambda: read, want)
        out["speed"] = {
            "requested_percent": want,
            "readback_percent": read,
            "verified": res["verified"],
            "options": _ser(got),
        }
        warnings = []
        if track_type == "audio":
            warnings.append("audio retime can read back and still render at 100%")
        start, end = None, None
        with contextlib.suppress(Exception):
            start, end = item.GetSourceStartFrame(), item.GetSourceEndFrame()
        if start is not None and end is not None and start > end:
            out["reverse"] = True
        if warnings:
            out["warnings"] = warnings
    return json.dumps(_ser(out), indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_set_clip_enabled(
    enabled: bool,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Enable or disable a timeline item and read the state back.

    Args:
        enabled: True to enable, False to disable.
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    with _item_scope(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    ) as (_, item):
        res = readback.verify_by_readback(
            lambda: item.SetClipEnabled(enabled),
            item.GetClipEnabled,
            bool(enabled),
            compare=lambda e, a: bool(a) == e,
        )
    if res["verified"] is False:
        raise WriteNotApplied(
            f"SetClipEnabled returned {res['write_result']!r} but the clip reads "
            f"{'enabled' if res['readback'] else 'disabled'}"
        )
    return json.dumps(
        {
            "requested": bool(enabled),
            "readback": res["readback"],
            "verified": res["verified"],
        },
        indent=2,
    )


# ---------------------------------------------------------------------------
# Generators & titles
# ---------------------------------------------------------------------------

_INSERT_NOTE = (
    "structurally verified (track and frame read back), not render-checked: an offline-placed "
    "title passes every structural check and can render nothing"
)


def _insert(timeline: str, method: str, label: str, name: str, call) -> str:
    _, project, _ = _boilerplate()
    with _timeline_scope(project, timeline, (method,)) as tl:
        if tl.GetIsTrackLocked("video", 1):
            raise WriteNotApplied(
                f"video track 1 is locked: the {label} insert lands on V1 and a locked V1 makes "
                "it fail; unlock V1 first",
                code="TRACK_LOCKED",
            )
        if not api_has(tl, method):
            raise ResolveVersionTooOld(f"{method} is not available on this Resolve build")
        item = call(tl)
        if not item:
            raise WriteNotApplied(
                f"{label} '{name}' was not inserted (Resolve returned {item!r}); check the name "
                "and that video track 1 is unlocked"
            )
        info: dict = {"inserted": label, "name": name}
        with contextlib.suppress(Exception):
            info["unique_id"] = item.GetUniqueId()
            kind_idx = item.GetTrackTypeAndIndex()
            info["track"] = list(kind_idx) if kind_idx else None
            info["start"], info["end"] = item.GetStart(), item.GetEnd()
        info["verification"] = _INSERT_NOTE
    return json.dumps(_ser(info), indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_insert_generator(name: str, timeline: str = "") -> str:
    """Insert a generator into the timeline on the source-patch track (V1).

    The ``Insert*IntoTimeline`` calls take no track, frame or duration: the item
    lands where the playhead and the V1 source patch put it, and a locked V1 makes
    the call fail.  The result gives the track and frame it landed on.  For a title
    on V2 or above use the title-placement tool.

    Args:
        name: Generator name (e.g. 'Solid Color', '10 Point Grid').
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    return _insert(
        timeline,
        "InsertGeneratorIntoTimeline",
        "generator",
        name,
        lambda tl: tl.InsertGeneratorIntoTimeline(name),
    )


@mcp.tool
@safe_resolve_call
def cutmaster_insert_title(name: str, timeline: str = "") -> str:
    """Insert a title into the timeline on the source-patch track (V1).

    Lands where the playhead and the V1 source patch put it (no track or frame
    argument exists); a locked V1 makes the call fail.  The result is structural
    only: it does not prove the title renders.  For a title on V2+ use the
    title-placement tool.

    Args:
        name: Title template name (e.g. 'Text+', 'Scroll', 'Lower Third').
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    return _insert(
        timeline,
        "InsertTitleIntoTimeline",
        "title",
        name,
        lambda tl: tl.InsertTitleIntoTimeline(name),
    )


@mcp.tool
@safe_resolve_call
def cutmaster_insert_fusion_title(name: str, timeline: str = "") -> str:
    """Insert a Fusion title into the timeline on the source-patch track (V1).

    The item has no media pool item.  Lands on V1 (no track or frame argument); a
    locked V1 makes the call fail.  The result is structural only.

    Args:
        name: Fusion title template name.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    return _insert(
        timeline,
        "InsertFusionTitleIntoTimeline",
        "Fusion title",
        name,
        lambda tl: tl.InsertFusionTitleIntoTimeline(name),
    )


@mcp.tool
@safe_resolve_call
def cutmaster_insert_fusion_generator(name: str, timeline: str = "") -> str:
    """Insert a Fusion generator into the timeline on the source-patch track (V1).

    Lands on V1 (no track or frame argument); a locked V1 makes the call fail.

    Args:
        name: Fusion generator name.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    return _insert(
        timeline,
        "InsertFusionGeneratorIntoTimeline",
        "Fusion generator",
        name,
        lambda tl: tl.InsertFusionGeneratorIntoTimeline(name),
    )


def _items_for_clip(tl, track_type, track_index, item_indices, item_ids):
    if item_ids:
        return addressing.resolve_items(tl, list(item_ids))
    _check_track_type(track_type)
    idxs = list(item_indices or [])
    if not idxs:
        raise InvalidAddress("No items selected: give item_ids or 1-based item_indices")
    return [_pick_item(tl, track_type, track_index, i, one_based=True) for i in idxs]


@mcp.tool
@safe_resolve_call
def cutmaster_create_compound_clip(
    track_type: str = "video",
    track_index: int = 1,
    item_indices: list[int] | None = None,
    item_ids: list[str] | None = None,
    name: str = "",
    start_timecode: str = "",
    timeline: str = "",
) -> str:
    """Create a compound clip from timeline items (replaces the source items).

    Select by ``item_ids`` (unique ids) or by 1-based ``item_indices`` on one
    track.  Warning: a compound clip drops a title's Fusion comp (its Fusion comp
    count goes from 1 to 0); nest a title instead of compounding it.
    ``TimelineItem.DecomposeInPlace`` is the documented inverse, but whether it
    brings a title's Fusion comp back is unmeasured.

    Args:
        track_type: Track type of the items.
        track_index: 1-based track index.
        item_indices: 1-based positions of the items to compound.
        item_ids: Unique ids of the items to compound (wins over item_indices).
        name: Compound clip name; empty = Resolve's default.
        start_timecode: Start timecode of the compound, e.g. '01:00:00:00'.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    with _timeline_scope(project, timeline) as tl:
        selected = _items_for_clip(tl, track_type, track_index, item_indices, item_ids)
        opts = {}
        if name:
            opts["name"] = name
        if start_timecode:
            opts["startTimecode"] = start_timecode
        new = tl.CreateCompoundClip(selected, opts) if opts else tl.CreateCompoundClip(selected)
        if not new:
            raise WriteNotApplied("Resolve did not create the compound clip (it returned nothing)")
        info = {
            "created": "compound clip",
            "unique_id": new.GetUniqueId(),
            "name": new.GetName(),
            "source_items": len(selected),
            "warnings": [
                "a compound clip severs a title's Fusion comp (Text+ editability is lost)",
            ],
        }
    return json.dumps(_ser(info), indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_create_fusion_clip(
    track_type: str = "video",
    track_index: int = 1,
    item_indices: list[int] | None = None,
    item_ids: list[str] | None = None,
    timeline: str = "",
) -> str:
    """Create a Fusion clip from timeline items (replaces the source items).

    Select by ``item_ids`` (unique ids) or by 1-based ``item_indices`` on one track.

    Args:
        track_type: Track type of the items.
        track_index: 1-based track index.
        item_indices: 1-based positions of the items to fuse.
        item_ids: Unique ids of the items to fuse (wins over item_indices).
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    with _timeline_scope(project, timeline) as tl:
        selected = _items_for_clip(tl, track_type, track_index, item_indices, item_ids)
        new = tl.CreateFusionClip(selected)
        if not new:
            raise WriteNotApplied("Resolve did not create the Fusion clip (it returned nothing)")
        info = {
            "created": "Fusion clip",
            "unique_id": new.GetUniqueId(),
            "source_items": len(selected),
        }
    return json.dumps(_ser(info), indent=2)
