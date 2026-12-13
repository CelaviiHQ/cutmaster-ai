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
    _requires_method,
    api_has,
    compare_builds,
    safe_resolve_call,
)
from ..resolve import _boilerplate, _ser, api_constant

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
    archive: bool = False,
) -> str:
    """Create a compound clip from timeline items (replaces the source items).

    Select by ``item_ids`` (unique ids) or by 1-based ``item_indices`` on one
    track.  Warning: a compound clip drops a title's Fusion comp (its Fusion comp
    count goes from 1 to 0); nest a title instead of compounding it.
    ``TimelineItem.DecomposeInPlace`` is the documented inverse, but whether it
    brings a title's Fusion comp back is unmeasured.  With ``archive`` the timeline is
    first duplicated into the ``Archive`` bin as ``<name>_archived_vNN`` (a failed copy
    stops the call before anything changes).

    Args:
        track_type: Track type of the items.
        track_index: 1-based track index.
        item_indices: 1-based positions of the items to compound.
        item_ids: Unique ids of the items to compound (wins over item_indices).
        name: Compound clip name; empty = Resolve's default.
        start_timecode: Start timecode of the compound, e.g. '01:00:00:00'.
        timeline: Timeline name or unique id; empty = the current timeline.
        archive: Duplicate the timeline into the Archive bin before changing it.
    """
    _, project, mp = _boilerplate()
    with _timeline_scope(project, timeline) as tl:
        selected = _items_for_clip(tl, track_type, track_index, item_indices, item_ids)
        archived = archive_first(project, mp, tl, "create_compound_clip") if archive else None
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
        if archived:
            info["archive"] = archived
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


# ===========================================================================
# Phase 3 (parity): edit verbs that Resolve 21.1.2 and 21.2.1 added, and the
# item readers and writers the ad-production workflow needs (L3-P-*).
# Frame spaces: ``start`` / ``end`` / ``start_frame`` are timeline-absolute and ``end`` is
# exclusive (``GetEnd()``); a ``*_relative`` field counts from the timeline start.
# ===========================================================================

_ALL_TRACK_TYPES = ("video", "audio", "subtitle")


def _version_of(resolve) -> str | None:
    try:
        value = resolve.GetVersionString()
    except Exception:
        return None
    return value if isinstance(value, str) and value else None


def _build_at_least(resolve, floor: str) -> bool | None:
    """True/False for 'connected build >= floor'; None when the build string is unreadable."""
    version = _version_of(resolve)
    return None if version is None else compare_builds(version, floor) >= 0


def _option_dict(value, allowed, label: str) -> dict:
    """An options object, or a JSON string of one; an unknown key is named."""
    if value is None or value == "":
        return {}
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError as exc:
            raise InvalidAddress(f"{label} is not valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise InvalidAddress(f"{label} must be an object, got {type(value).__name__}")
    unknown = sorted(str(k) for k in value if k not in allowed)
    if unknown:
        raise InvalidAddress(f"unknown {label} key(s) {unknown}; valid: {sorted(allowed)}")
    return dict(value)


def _whole(value, label: str, *, minimum: int = 0) -> int:
    """``value`` as a whole number >= ``minimum`` (a float with a fraction is refused)."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise InvalidAddress(f"{label} must be a whole number of frames, got {value!r}")
    if float(value) != int(value):
        raise InvalidAddress(f"{label} must be a whole number of frames, got {value!r}")
    if int(value) < minimum:
        raise InvalidAddress(f"{label} must be at least {minimum}, got {value!r}")
    return int(value)


def _track_of(item) -> tuple[str, int] | None:
    try:
        info = item.GetTrackTypeAndIndex()
    except Exception:
        return None
    if not info or len(info) < 2:
        return None
    return str(info[0]), int(info[1])


def _span(item) -> tuple[int, int]:
    return int(item.GetStart()), int(item.GetEnd())


def _brief(item) -> dict:
    track = _track_of(item)
    start, end = _span(item)
    return {
        "unique_id": item.GetUniqueId(),
        "name": item.GetName(),
        "track": f"{track[0]} {track[1]}" if track else None,
        "start": start,
        "end": end,
    }


def _all_items(tl, types=_ALL_TRACK_TYPES) -> list[tuple[str, int, object]]:
    out = []
    for kind in types:
        for i in range(1, int(tl.GetTrackCount(kind) or 0) + 1):
            for it in tl.GetItemListInTrack(kind, i) or []:
                out.append((kind, i, it))
    return out


def _present_ids(tl) -> set[str]:
    return {it.GetUniqueId() for _, _, it in _all_items(tl)}


def _refuse_locked(tl, items, what: str) -> None:
    """``TRACK_LOCKED`` when any of ``items`` sits on a locked track."""
    locked = sorted(
        {
            f"{t[0]} {t[1]}"
            for it in items
            if (t := _track_of(it)) and tl.GetIsTrackLocked(t[0], t[1])
        }
    )
    if locked:
        raise WriteNotApplied(
            f"{what}: track(s) {locked} are locked; unlock them first (cutmaster_set_track_lock)",
            code="TRACK_LOCKED",
        )


def archive_first(project, mp, tl, tool: str) -> dict:
    """Duplicate ``tl`` into the ``Archive`` bin before a tool changes it (L3-W-007).

    One call per run, through ``safety.versioning.archive_timeline`` (``<name>_archived_vNN``, a
    number past every existing one; the caller's timeline and bin are put back).  A failed
    archive raises ``WriteNotApplied`` (code ``ARCHIVE_FAILED``) *before anything is written*:
    a caller who asked for the safety copy never gets a silent change without it.  Returns the
    archive's ``{archived, name, id, reason}``; a non-empty ``reason`` with ``archived`` true
    means the copy exists but was left outside the Archive bin.
    """
    from ..safety.versioning import archive_timeline

    res = archive_timeline(project, mp, tl, note=f"before {tool}")
    if not res.get("archived"):
        raise WriteNotApplied(
            f"the archive copy before {tool} failed ({res.get('reason') or 'no reason given'}); "
            "nothing was changed. Pass archive=False to go on without it",
            code="ARCHIVE_FAILED",
        )
    return res


def _covered(tl, kind: str, index: int, start: int, end: int, ignore: set[str]) -> list[dict]:
    """Items on a track (not in ``ignore``) whose span overlaps ``[start, end)``."""
    out = []
    for it in tl.GetItemListInTrack(kind, index) or []:
        uid = it.GetUniqueId()
        if uid in ignore:
            continue
        s, e = _span(it)
        if s < end and e > start:
            out.append({"unique_id": uid, "name": it.GetName(), "start": s, "end": e})
    return out


def _refuse_overwrite(covered: list[dict], what: str, allow_overwrite: bool) -> list[dict]:
    if covered and not allow_overwrite:
        raise WriteNotApplied(
            f"{what} would overwrite {len(covered)} item(s): "
            f"{[(c['name'], c['start'], c['end']) for c in covered]}; "
            "pass allow_overwrite=True to replace them (Resolve overwrites without asking)",
            code="WOULD_OVERWRITE",
        )
    return covered


def _union_gaps(tl) -> list[dict]:
    """Time spans where no unlocked track holds an item, from the timeline start on."""
    locked: dict[tuple[str, int], bool] = {}
    spans = []
    for kind, i, it in _all_items(tl):
        if (kind, i) not in locked:
            locked[(kind, i)] = bool(tl.GetIsTrackLocked(kind, i))
        if not locked[(kind, i)]:
            spans.append(_span(it))
    spans.sort()
    cursor = addressing.timeline_start_frame(tl)
    gaps = []
    for s, e in spans:
        if s > cursor:
            gaps.append({"start": cursor, "end": s, "frames": s - cursor})
        cursor = max(cursor, e)
    return gaps


def _starts(tl) -> dict[str, tuple[str, int, int]]:
    """``{unique_id: (track_type, track_index, start)}`` of the items on unlocked tracks."""
    out = {}
    for kind in _ALL_TRACK_TYPES:
        for i in range(1, int(tl.GetTrackCount(kind) or 0) + 1):
            if tl.GetIsTrackLocked(kind, i):
                continue
            for it in tl.GetItemListInTrack(kind, i) or []:
                out[it.GetUniqueId()] = (kind, i, int(it.GetStart()))
    return out


@mcp.tool
@safe_resolve_call
def cutmaster_delete_timeline_clips(
    item_ids: list[str],
    ripple: bool = False,
    include_linked: bool = True,
    allow_transitions: bool = False,
    timeline: str = "",
    archive: bool = False,
) -> str:
    """Delete timeline items by unique id (Resolve 'Timeline.DeleteClips').

    Not the media pool delete (``cutmaster_delete_clips``).  All ids must resolve or
    nothing is deleted; a locked track is refused.  ``DeleteClips`` removes exactly
    the items given, so linked audio or video is left behind unless ``include_linked``
    adds it.  Without ``ripple`` the cut leaves a gap (``cutmaster_delete_gaps``
    closes it); with ``ripple`` later items move left (measured on 21.2.1.7).
    A transition item is refused unless ``allow_transitions``.  The result reads back
    which ids are gone.  Works on any page (measured), retrying once on the Edit page.
    With ``archive`` the timeline is first duplicated into the ``Archive`` bin as
    ``<name>_archived_vNN`` (a failed copy stops the call before anything is deleted).

    Args:
        item_ids: Unique ids of the items to delete (see cutmaster_list_timeline_items).
        ripple: Ripple delete: close the gap the deletion leaves.
        include_linked: Also delete each item's linked items.
        allow_transitions: Allow a transition item among the ids.
        timeline: Timeline name or unique id; empty = the current timeline.
        archive: Duplicate the timeline into the Archive bin before deleting.
    """
    resolve, project, mp = _boilerplate()
    with _timeline_scope(project, timeline) as tl:
        items = addressing.resolve_items(tl, list(item_ids))
        chosen = {it.GetUniqueId(): it for it in items}
        transitions = [uid for uid, it in chosen.items() if _kind_of(it) == "transition"]
        if transitions and not allow_transitions:
            raise InvalidAddress(
                f"{transitions} are transitions; pass allow_transitions=True to delete them "
                "(deleting one leaves its neighbours)"
            )
        linked_added = []
        if include_linked:
            for it in list(chosen.values()):
                for other in (it.GetLinkedItems() if api_has(it, "GetLinkedItems") else None) or []:
                    uid = other.GetUniqueId()
                    if uid not in chosen:
                        chosen[uid] = other
                        linked_added.append(uid)
        targets = list(chosen.values())
        _refuse_locked(tl, targets, "delete")
        archived = archive_first(project, mp, tl, "delete_timeline_clips") if archive else None
        before = _starts(tl)
        ok = tl.DeleteClips(targets, bool(ripple))
        gone = not (_present_ids(tl) & set(chosen))
        if not gone:
            with context.restoring_page(resolve, "edit", timeline=tl):
                ok = tl.DeleteClips(targets, bool(ripple))
            gone = not (_present_ids(tl) & set(chosen))
        left = sorted(_present_ids(tl) & set(chosen))
        after = _starts(tl)
    if not gone:
        raise WriteNotApplied(
            f"DeleteClips returned {ok!r} but {len(left)} of {len(chosen)} item(s) are still on "
            f"the timeline: {left}"
        )
    shifted = sum(1 for uid, v in after.items() if uid in before and before[uid][2] != v[2])
    out = {
        "deleted": sorted(chosen),
        "requested": len(item_ids),
        "linked_added": linked_added,
        "ripple": bool(ripple),
        "items_shifted": shifted,
        "verified": True,
    }
    if archived:
        out["archive"] = archived
    return json.dumps(out, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_delete_gaps(timeline: str = "", archive: bool = False) -> str:
    """Close every gap on the timeline by rippling content left (Resolve 21.1.2+).

    Measured on 21.2.1.7: a gap is a span where no *unlocked* track holds an item,
    including the span before the first item; locked tracks do not take part and do
    not move.  Items on different tracks keep their sync only if the gap was empty on
    all unlocked tracks, so a clip on V2 can slide against V1 when V1 is locked.  The
    result lists the gaps closed and how many items moved.  Applies to the current
    timeline (a non-current handle returns False).  With ``archive`` the timeline is first
    duplicated into the ``Archive`` bin as ``<name>_archived_vNN`` (only when there is a gap
    to close; a failed copy stops the call before anything moves).

    Args:
        timeline: Timeline name or unique id; empty = the current timeline.
        archive: Duplicate the timeline into the Archive bin before closing gaps.
    """
    _, project, mp = _boilerplate()
    with _timeline_scope(project, timeline) as tl:
        _requires_method(tl, "DeleteGaps", "21.1.2")
        before_gaps = _union_gaps(tl)
        locked = sorted(
            f"{k} {i}"
            for k in _ALL_TRACK_TYPES
            for i in range(1, int(tl.GetTrackCount(k) or 0) + 1)
            if tl.GetIsTrackLocked(k, i)
        )
        if not before_gaps:
            return json.dumps(
                {
                    "gaps_closed": [],
                    "frames_removed": 0,
                    "items_shifted": 0,
                    "locked_tracks_left_alone": locked,
                }
            )
        archived = archive_first(project, mp, tl, "delete_gaps") if archive else None
        before = _starts(tl)
        ok = tl.DeleteGaps()
        after_gaps = _union_gaps(tl)
        after = _starts(tl)
    if not ok or after_gaps:
        raise WriteNotApplied(
            f"DeleteGaps returned {ok!r}; gaps still open: {after_gaps or 'none (call refused)'}"
        )
    shifted = sum(1 for uid, v in after.items() if uid in before and before[uid][2] != v[2])
    out = {
        "gaps_closed": before_gaps,
        "frames_removed": sum(g["frames"] for g in before_gaps),
        "items_shifted": shifted,
        "locked_tracks_left_alone": locked,
        "verified": True,
    }
    if archived:
        out["archive"] = archived
    return json.dumps(out, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_set_clips_linked(item_ids: list[str], linked: bool = True, timeline: str = "") -> str:
    """Link or unlink timeline items (a video item and its audio, or any set) and read back.

    Linked items move and trim together.  Two video items can be linked too (measured).

    Args:
        item_ids: Unique ids of the items.
        linked: True to link them, False to unlink them.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    with _timeline_scope(project, timeline, ("SetClipsLinked", "GetLinkedItems")) as tl:
        items = addressing.resolve_items(tl, list(item_ids))
        if len(items) < 2 and linked:
            raise InvalidAddress("link at least two items")
        ids = [it.GetUniqueId() for it in items]
        ok = tl.SetClipsLinked(items, bool(linked))
        state = {}
        for it in items:
            partners = {o.GetUniqueId() for o in (it.GetLinkedItems() or [])}
            state[it.GetUniqueId()] = sorted(partners)
    if linked:
        bad = [u for u in ids if not (set(ids) - {u}) <= set(state[u])]
    else:
        bad = [u for u in ids if set(state[u]) & set(ids)]
    if bad:
        raise WriteNotApplied(
            f"SetClipsLinked returned {ok!r} but item(s) {bad} read back linked to {state}"
        )
    return json.dumps({"linked": bool(linked), "items": state, "verified": True}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_get_linked_items(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """List the items linked to a timeline item (a clip's audio and video halves).

    Args:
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
        calls=_READ_ITEM_CALLS,
    ) as (_, item):
        rows = [_brief(o) for o in (item.GetLinkedItems() or [])]
        me = item.GetUniqueId()
    return json.dumps({"unique_id": me, "linked": rows, "count": len(rows)}, indent=2)


_SYNC_CONSTANTS = {
    "waveform": "AUTO_ALIGN_CLIPS_USING_WAVEFORM",
    "timecode": "AUTO_ALIGN_CLIPS_USING_TIMECODE",
}
_USE_TRACK_CONSTANTS = {
    "mix": "AUTO_ALIGN_CLIPS_WAVEFORM_TRACK_MIX",
    "automatic": "AUTO_ALIGN_CLIPS_WAVEFORM_TRACK_AUTOMATIC",
}


@mcp.tool
@safe_resolve_call
def cutmaster_auto_align_clips(
    item_ids: list[str],
    sync_using: str = "timecode",
    use_track: str = "1",
    timeline: str = "",
) -> str:
    """Align items by timecode or audio waveform (Resolve 21.1+), the Edit page's auto-align.

    The selection needs at least one video item and one audio item (the clip's own
    audio and the audio to align it to); otherwise Resolve returns False.  Measured
    on 21.2.1.7: a video item with its linked audio plus a separate audio item on A2,
    offset by 30 frames, comes back aligned.  The result lists each item's start before
    and after.

    Args:
        item_ids: Unique ids of the items to align.
        sync_using: 'timecode' (default) or 'waveform'.
        use_track: For 'waveform': an audio track number ('1', '2', ...), 'mix' or 'automatic'.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    key = str(sync_using).strip().lower()
    if key not in _SYNC_CONSTANTS:
        raise InvalidAddress(f"sync_using must be 'timecode' or 'waveform', got {sync_using!r}")
    track_key = str(use_track).strip().lower()
    resolve, project, _ = _boilerplate()
    with _timeline_scope(project, timeline) as tl:
        _requires_method(tl, "AutoAlignClips", "21.1")
        items = addressing.resolve_items(tl, list(item_ids))
        kinds = {_track_of(it)[0] for it in items if _track_of(it)}
        for need in ("video", "audio"):
            if need not in kinds:
                raise InvalidAddress(
                    f"the selection has no {need} item: auto-align needs a video item and "
                    "audio item(s)"
                )
        _refuse_locked(tl, items, "auto-align")
        opts: dict = {"SyncUsing": api_constant(resolve, _SYNC_CONSTANTS[key])}
        if key == "waveform":
            if track_key in _USE_TRACK_CONSTANTS:
                opts["UseTrack"] = api_constant(resolve, _USE_TRACK_CONSTANTS[track_key])
            elif track_key.isdigit() and int(track_key) >= 1:
                opts["UseTrack"] = int(track_key)
            else:
                raise InvalidAddress(
                    f"use_track must be a track number, 'mix' or 'automatic', got {use_track!r}"
                )
        before = {it.GetUniqueId(): int(it.GetStart()) for it in items}
        ok = tl.AutoAlignClips(items, opts)
        after = {it.GetUniqueId(): int(it.GetStart()) for it in items}
    if not ok:
        raise WriteNotApplied(
            "AutoAlignClips returned False: Resolve needs the video item, its audio and the "
            "audio to align to in one selection (and unlocked tracks)"
        )
    rows = [{"unique_id": u, "start_before": before[u], "start_after": after[u]} for u in before]
    return json.dumps(
        {
            "sync_using": key,
            "items": rows,
            "moved": sum(1 for r in rows if r["start_before"] != r["start_after"]),
        },
        indent=2,
    )


# --- output blanking (pixel coordinates, not margins) ----------------------

_BLANK_KEYS = ("Top", "Bottom", "Left", "Right")


def _blanking_read(obj) -> dict:
    got = obj.GetOutputBlanking() or {}
    return {k: got[k] for k in _BLANK_KEYS if k in got}


@mcp.tool
@safe_resolve_call
def cutmaster_get_output_blanking(
    target: str = "timeline",
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Get output blanking for the timeline, or for one item with ``target='item'`` (21.1+).

    Values are pixel coordinates of the visible window, not margins (a timeline with no
    blanking reads Top 0, Bottom = height, Left 0, Right = width).  An item that uses
    the timeline's blanking reads empty: ``inherits_timeline`` is true then.

    Args:
        target: 'timeline' or 'item'.
        track_type: Item locator: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index (item).
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    if target not in ("timeline", "item"):
        raise InvalidAddress("target must be 'timeline' or 'item'")
    _, project, _ = _boilerplate()
    if target == "timeline":
        with _timeline_scope(project, timeline, ("GetOutputBlanking",)) as tl:
            _requires_method(tl, "GetOutputBlanking", "21.1")
            return json.dumps({"target": "timeline", "blanking": _blanking_read(tl)})
    with _item_scope(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
        calls=_READ_ITEM_CALLS,
    ) as (_, item):
        _requires_method(item, "GetOutputBlanking", "21.1")
        blank = _blanking_read(item)
        uses_timeline = item.GetUseTimelineForOutputBlanking()
    return json.dumps(
        {
            "target": "item",
            "unique_id": item.GetUniqueId(),
            "blanking": blank,
            "inherits_timeline": bool(uses_timeline) or not blank,
        }
    )


@mcp.tool
@safe_resolve_call
def cutmaster_set_output_blanking(
    top: int | None = None,
    bottom: int | None = None,
    left: int | None = None,
    right: int | None = None,
    target: str = "timeline",
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Set output blanking (pixel coordinates) for the timeline or one item (21.1+).

    Only the edges given are written.  An item that inherits the timeline's blanking
    refuses the write: switch it off first with ``cutmaster_set_use_timeline_for_output_blanking``
    (this tool never flips that flag).  Read back; Resolve rounds to float pixels.

    Args:
        top: Top edge in pixels.
        bottom: Bottom edge in pixels.
        left: Left edge in pixels.
        right: Right edge in pixels.
        target: 'timeline' or 'item'.
        track_type: Item locator: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index (item).
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    if target not in ("timeline", "item"):
        raise InvalidAddress("target must be 'timeline' or 'item'")
    want = {
        k: _whole(v, k.lower(), minimum=0)
        for k, v in zip(_BLANK_KEYS, (top, bottom, left, right), strict=True)
        if v is not None
    }
    if not want:
        raise InvalidAddress("give at least one of top, bottom, left, right")
    _, project, _ = _boilerplate()

    def apply(obj, inherits: bool) -> dict:
        _requires_method(obj, "SetOutputBlanking", "21.1")
        if inherits:
            raise WriteNotApplied(
                "the item uses the timeline's output blanking, so Resolve refuses an item write: "
                "call cutmaster_set_use_timeline_for_output_blanking(use_timeline=False) first"
            )
        ok = obj.SetOutputBlanking(want)
        got = _blanking_read(obj)
        entries = {
            k: {"requested": v, "readback": got.get(k), "verified": _near(got.get(k), v)}
            for k, v in want.items()
        }
        if not ok or any(e["verified"] is False for e in entries.values()):
            raise WriteNotApplied(f"SetOutputBlanking returned {ok!r}; readback {got}")
        return entries

    if target == "timeline":
        with _timeline_scope(project, timeline) as tl:
            entries = apply(tl, False)
        return json.dumps({"target": "timeline", "blanking": entries}, indent=2)
    with _item_scope(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    ) as (_, item):
        entries = apply(item, bool(item.GetUseTimelineForOutputBlanking()))
    return json.dumps(
        {"target": "item", "unique_id": item.GetUniqueId(), "blanking": entries}, indent=2
    )


def _near(a, b, tol: float = 0.5) -> bool | None:
    if a is None:
        return None
    try:
        return abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return False


@mcp.tool
@safe_resolve_call
def cutmaster_get_use_timeline_for_output_blanking(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Whether an item uses the timeline's output blanking (21.1+).

    Args:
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
        calls=_READ_ITEM_CALLS,
    ) as (_, item):
        _requires_method(item, "GetUseTimelineForOutputBlanking", "21.1")
        flag = item.GetUseTimelineForOutputBlanking()
    return json.dumps({"unique_id": item.GetUniqueId(), "use_timeline": bool(flag)})


@mcp.tool
@safe_resolve_call
def cutmaster_set_use_timeline_for_output_blanking(
    use_timeline: bool,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Make an item use (True) or stop using (False) the timeline's output blanking, read back.

    Args:
        use_timeline: True to inherit the timeline's blanking.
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
        _requires_method(item, "SetUseTimelineForOutputBlanking", "21.1")
        res = readback.verify_by_readback(
            lambda: item.SetUseTimelineForOutputBlanking(bool(use_timeline)),
            item.GetUseTimelineForOutputBlanking,
            bool(use_timeline),
            compare=lambda e, a: bool(a) == e,
        )
    if res["verified"] is not True:
        raise WriteNotApplied(
            f"SetUseTimelineForOutputBlanking returned {res['write_result']!r} but the flag "
            f"reads {res['readback']!r}"
        )
    return json.dumps(
        {"unique_id": item.GetUniqueId(), "use_timeline": bool(use_timeline), "verified": True}
    )


# --- moving and trimming ----------------------------------------------------


def _plan_move(tl, items, start_frame, track_index, move_linked) -> tuple[list[dict], int, int]:
    """The moving set with each item's expected destination, plus the frame and track deltas.

    ``MoveItems`` moves the leftmost given item (lowest track on ties) to the position and the
    others relative to it; linked items follow by the same delta when ``move_linked``.
    """
    given = {it.GetUniqueId() for it in items}
    moving = {it.GetUniqueId(): it for it in items}
    if move_linked:
        for it in items:
            for other in (it.GetLinkedItems() if api_has(it, "GetLinkedItems") else None) or []:
                moving.setdefault(other.GetUniqueId(), other)
    rows = []
    for uid, it in moving.items():
        track = _track_of(it)
        if track is None:
            raise WriteNotApplied(f"cannot read the track of item {uid}")
        start, end = _span(it)
        rows.append({"item": it, "id": uid, "track": track, "start": start, "end": end})
    lead = min((r for r in rows if r["id"] in given), key=lambda r: (r["start"], r["track"][1]))
    dstart = (int(start_frame) - lead["start"]) if start_frame is not None else 0
    dtrack = (int(track_index) - lead["track"][1]) if track_index is not None else 0
    tl_start = addressing.timeline_start_frame(tl)
    if dtrack and len({r["track"][0] for r in rows}) > 1:
        raise InvalidAddress(
            "the items sit on different track types (video and audio): a track_index move is "
            "not expressible for them (trackType is ignored by Resolve); move them one type at a time"
        )
    for r in rows:
        r["dest_track"] = (r["track"][0], r["track"][1] + dtrack)
        r["dest_start"], r["dest_end"] = r["start"] + dstart, r["end"] + dstart
        count = int(tl.GetTrackCount(r["track"][0]) or 0)
        if not 1 <= r["dest_track"][1] <= count:
            raise AddressNotFound(
                f"destination {r['dest_track'][0]} track {r['dest_track'][1]} does not exist "
                f"(1..{count}); add the track first (cutmaster_add_track)",
                unresolved=[r["dest_track"]],
            )
        if r["dest_start"] < tl_start:
            raise InvalidAddress(
                f"destination frame {r['dest_start']} is before the timeline start {tl_start}"
            )
    return rows, dstart, dtrack


def _do_move(tl, items, start_frame, track_index, move_linked, allow_overwrite, apply) -> dict:
    if start_frame is None and track_index is None:
        raise InvalidAddress("give start_frame and/or track_index")
    if start_frame is not None:
        start_frame = _whole(start_frame, "start_frame")
    if track_index is not None:
        track_index = _whole(track_index, "track_index", minimum=1)
    rows, dstart, dtrack = _plan_move(tl, items, start_frame, track_index, move_linked)
    _refuse_locked(tl, [r["item"] for r in rows], "move")
    for r in rows:
        kind, idx = r["dest_track"]
        if tl.GetIsTrackLocked(kind, idx):
            raise WriteNotApplied(
                f"move: destination {kind} track {idx} is locked", code="TRACK_LOCKED"
            )
    ignore = {r["id"] for r in rows}
    covered = []
    for r in rows:
        kind, idx = r["dest_track"]
        covered += _covered(tl, kind, idx, r["dest_start"], r["dest_end"], ignore)
    _refuse_overwrite(covered, "the move", allow_overwrite)
    pos: dict = {}
    if start_frame is not None:
        pos["startFrame"] = start_frame
    if track_index is not None:
        pos["trackIndex"] = track_index
    ok = apply(pos)
    moved = []
    for r in rows:
        track_now, start_now = _track_of(r["item"]), int(r["item"].GetStart())
        good = track_now == r["dest_track"] and start_now == r["dest_start"]
        moved.append(
            {
                "unique_id": r["id"],
                "track_before": f"{r['track'][0]} {r['track'][1]}",
                "start_before": r["start"],
                "track_after": f"{track_now[0]} {track_now[1]}" if track_now else None,
                "start_after": start_now,
                "verified": good,
            }
        )
    if not ok or not all(m["verified"] for m in moved):
        raise WriteNotApplied(
            f"the move returned {ok!r} and read back {moved}; Resolve fails the whole call when "
            "an item cannot reach its destination (a start before the item's own source start, "
            "for one)"
        )
    return {
        "moved": moved,
        "delta_frames": dstart,
        "delta_tracks": dtrack,
        "overwrote": covered,
        "verified": True,
    }


@mcp.tool
@safe_resolve_call
def cutmaster_move_timeline_items(
    item_ids: list[str],
    start_frame: int | None = None,
    destination_track: int | None = None,
    move_linked: bool = True,
    allow_overwrite: bool = False,
    timeline: str = "",
) -> str:
    """Move timeline items together (Resolve 21.1.2 ``Timeline.MoveItems``).

    The leftmost given item (lowest track on ties) goes to ``start_frame`` /
    ``destination_track`` and the others keep their offsets from it; linked items follow
    unless ``move_linked`` is False.  ``start_frame`` is timeline-absolute; omit either
    argument to keep it.  Tracks stay within their type (Resolve ignores a track type, so
    a video-to-audio move cannot be expressed); a destination beyond the track count is
    refused.  Measured on 21.2.1.7: landing on other items overwrites and splits them
    without any error, so the move is refused with ``WOULD_OVERWRITE`` unless
    ``allow_overwrite``.  Each item's track and start are read back.

    Args:
        item_ids: Unique ids of the items to move.
        start_frame: Destination start frame (timeline-absolute) for the leftmost item.
        destination_track: Destination 1-based track for the lowest-track item.
        move_linked: Move linked items by the same amount.
        allow_overwrite: Allow the destination to overwrite items already there.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    _, project, _ = _boilerplate()
    with _timeline_scope(project, timeline) as tl:
        _requires_method(tl, "MoveItems", "21.1.2")
        items = addressing.resolve_items(tl, list(item_ids))
        transitions = [it.GetUniqueId() for it in items if _kind_of(it) == "transition"]
        if transitions:
            raise InvalidAddress(f"{transitions} are transitions; move the clips they join")
        out = _do_move(
            tl,
            items,
            start_frame,
            destination_track,
            move_linked,
            allow_overwrite,
            lambda pos: tl.MoveItems(items, pos, bool(move_linked)),
        )
    return json.dumps(out, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_get_item_position(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Get an item's absolute position: track, start frame and end (Resolve 21.1.2).

    ``start`` is timeline-absolute, ``end`` exclusive.

    Args:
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
        calls=_READ_ITEM_CALLS,
    ) as (_, item):
        _requires_method(item, "GetPosition", "21.1.2")
        pos = item.GetPosition() or {}
        info = {
            "unique_id": item.GetUniqueId(),
            "track_type": pos.get("trackType"),
            "track_index": pos.get("trackIndex"),
            "start": pos.get("startFrame"),
            "end": item.GetEnd(),
        }
    return json.dumps(info, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_set_item_position(
    start_frame: int | None = None,
    destination_track: int | None = None,
    move_linked: bool = True,
    allow_overwrite: bool = False,
    track_type: str = "video",
    item_index: int = 1,
    track_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Move one timeline item to a start frame and/or track (Resolve 21.1.2 ``SetPosition``).

    Same rules as ``cutmaster_move_timeline_items``: ``start_frame`` is timeline-absolute,
    a destination beyond the track count is refused, overwriting needs ``allow_overwrite``
    (Resolve overwrites silently), and the result reads back track and start.  A float start
    is rounded by Resolve; only whole frames are accepted here.

    Args:
        start_frame: Destination start frame (timeline-absolute); omit to keep it.
        destination_track: Destination 1-based track (same track type); omit to keep it.
        move_linked: Move linked items by the same amount.
        allow_overwrite: Allow the destination to overwrite items already there.
        track_type: Item locator: 'video', 'audio', or 'subtitle'.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        track_index: Item locator: the item's current 1-based track.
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
    ) as (tl, item):
        _requires_method(item, "SetPosition", "21.1.2")
        if _kind_of(item) == "transition":
            raise InvalidAddress("a transition has no position of its own; move the clips it joins")
        out = _do_move(
            tl,
            [item],
            start_frame,
            destination_track,
            move_linked,
            allow_overwrite,
            lambda pos: item.SetPosition(pos, bool(move_linked)),
        )
    return json.dumps(out, indent=2)


def _geometry(item) -> dict:
    """Start, end, duration and (media-backed) source start and offsets, for a before/after."""
    out = {"start": int(item.GetStart()), "end": int(item.GetEnd())}
    out["duration"] = out["end"] - out["start"]
    for key, method in (
        ("source_start_frame", "GetSourceStartFrame"),
        ("left_offset", "GetLeftOffset"),
        ("right_offset", "GetRightOffset"),
    ):
        try:
            out[key] = getattr(item, method)() if api_has(item, method) else None
        except Exception:
            out[key] = None
    return out


def _check_trimmable(tl, item, update_linked: bool) -> list:
    if _kind_of(item) == "transition":
        raise InvalidAddress("a transition cannot be trimmed here; use cutmaster_set_transition")
    group = [item]
    if update_linked and api_has(item, "GetLinkedItems"):
        group += list(item.GetLinkedItems() or [])
    _refuse_locked(tl, group, "trim")
    return group


def _trim(tl, item, edge: str, frame: int, update_linked: bool, allow_overwrite: bool) -> dict:
    """``SetStart`` or ``SetEnd``: refuse a start at/after the end (and the reverse), refuse
    extending over neighbours, call, and read the geometry back."""
    group = _check_trimmable(tl, item, update_linked)
    cur_start, cur_end = _span(item)
    if edge == "start":
        if frame >= cur_end:
            raise InvalidAddress(f"start_frame {frame} is at or after the item's end {cur_end}")
        region = (frame, cur_start) if frame < cur_start else None
    else:
        if frame <= cur_start:
            raise InvalidAddress(f"end_frame {frame} is at or before the item's start {cur_start}")
        region = (cur_end, frame) if frame > cur_end else None
    if frame < addressing.timeline_start_frame(tl):
        raise InvalidAddress(f"frame {frame} is before the timeline start")
    covered: list[dict] = []
    if region:
        ids = {g.GetUniqueId() for g in group}
        for g in group:
            track = _track_of(g)
            if track:
                covered += _covered(tl, track[0], track[1], region[0], region[1], ids)
        _refuse_overwrite(covered, f"extending the item's {edge}", allow_overwrite)
    before = _geometry(item)
    method = "SetStart" if edge == "start" else "SetEnd"
    ok = getattr(item, method)(frame, False, bool(update_linked))
    after = _geometry(item)
    key = "start" if edge == "start" else "end"
    if not ok or after[key] != frame:
        raise WriteNotApplied(
            f"{method}({frame}) returned {ok!r}; the item now spans {after['start']}-{after['end']}. "
            "Resolve refuses an edge beyond the source media's handles (a clip cannot be "
            "extended past its file) and an edge it cannot reach"
        )
    return {
        "unique_id": item.GetUniqueId(),
        "requested": frame,
        "before": before,
        "after": after,
        "overwrote": covered,
        "linked_updated": [g.GetUniqueId() for g in group[1:]],
        "verified": True,
    }


@mcp.tool
@safe_resolve_call
def cutmaster_set_item_start(
    start_frame: int,
    update_linked: bool = True,
    allow_overwrite: bool = False,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Trim or extend an item's start to a timeline frame (Resolve 21.2.1 ``SetStart``).

    Works on any item, including generators, titles, Fusion comps and adjustment clips.
    ``start_frame`` is timeline-absolute.  Extending over neighbours overwrites them
    (Resolve does it silently), so that is refused unless ``allow_overwrite``; a media
    clip cannot extend past its file's handles (Resolve returns False).  Linked items
    follow when ``update_linked``.  Reads back start, end, duration and source offsets.

    Args:
        start_frame: New start frame (timeline-absolute), before the item's end.
        update_linked: Also trim linked items.
        allow_overwrite: Allow extending over neighbouring items.
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    frame = _whole(start_frame, "start_frame")
    _, project, _ = _boilerplate()
    with _item_scope(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    ) as (tl, item):
        _requires_method(item, "SetStart", "21.2.1")
        out = _trim(tl, item, "start", frame, update_linked, allow_overwrite)
    return json.dumps(out, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_set_item_end(
    end_frame: int,
    update_linked: bool = True,
    allow_overwrite: bool = False,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Trim or extend an item's end to a timeline frame (Resolve 21.2.1 ``SetEnd``).

    ``end_frame`` is timeline-absolute and exclusive, like ``GetEnd()``; a 120-frame
    generator at 86400 ends at 86520.  Otherwise as ``cutmaster_set_item_start``:
    any item type, overwrite refused unless ``allow_overwrite``, linked items follow
    with ``update_linked``, geometry read back.

    Args:
        end_frame: New end frame (timeline-absolute, exclusive), after the item's start.
        update_linked: Also trim linked items.
        allow_overwrite: Allow extending over neighbouring items.
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    frame = _whole(end_frame, "end_frame")
    _, project, _ = _boilerplate()
    with _item_scope(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    ) as (tl, item):
        _requires_method(item, "SetEnd", "21.2.1")
        out = _trim(tl, item, "end", frame, update_linked, allow_overwrite)
    return json.dumps(out, indent=2)


def _set_offset(tl, item, side: str, handle: int, update_linked: bool, allow_overwrite: bool):
    method = "SetLeftOffset" if side == "left" else "SetRightOffset"
    getter = "GetLeftOffset" if side == "left" else "GetRightOffset"
    _requires_method(item, method, "21.1.2")
    if item.GetMediaPoolItem() is None or _kind_of(item) in ("generator", "transition"):
        raise InvalidAddress(
            f"{method} works on media-backed items only; this item is a "
            f"{_kind_of(item) or 'non-media item'}: use cutmaster_set_item_start / "
            "cutmaster_set_item_end"
        )
    group = _check_trimmable(tl, item, update_linked)
    current = getattr(item, getter)()
    if current is None:
        raise InvalidAddress(f"{getter} returned nothing: this item has no source offsets")
    start, end = _span(item)
    # the offset is the handle left on that side: 0 means the edge sits on the media's own edge
    if side == "left":
        new_start, new_end = start + (handle - int(current)), end
        region = (new_start, start) if new_start < start else None
    else:
        new_start, new_end = start, end - (handle - int(current))
        region = (end, new_end) if new_end > end else None
    if new_end <= new_start:
        raise InvalidAddress(f"a {side} offset of {handle} would leave an empty item")
    covered: list[dict] = []
    if region:
        ids = {g.GetUniqueId() for g in group}
        for g in group:
            track = _track_of(g)
            if track:
                covered += _covered(tl, track[0], track[1], region[0], region[1], ids)
        _refuse_overwrite(covered, f"a {side} offset of {handle}", allow_overwrite)
    before = _geometry(item)
    ok = getattr(item, method)(handle, False, bool(update_linked))
    after = _geometry(item)
    got = after["left_offset" if side == "left" else "right_offset"]
    if not ok or got is None or int(got) != handle:
        raise WriteNotApplied(
            f"{method}({handle}) returned {ok!r}; {getter} reads {got!r} and the item spans "
            f"{after['start']}-{after['end']} (an offset beyond the media's handles is refused)"
        )
    return {
        "unique_id": item.GetUniqueId(),
        "side": side,
        "requested_offset": handle,
        "before": before,
        "after": after,
        "overwrote": covered,
        "verified": True,
    }


@mcp.tool
@safe_resolve_call
def cutmaster_set_item_left_offset(
    handle_frames: int,
    update_linked: bool = True,
    allow_overwrite: bool = False,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Set the media frames available before an item's in point (``SetLeftOffset``, 21.1.2).

    ``handle_frames`` is the absolute offset, not a delta: 0 puts the start on the file's
    first frame, 5 moves the start 5 frames in (measured: start 86400 to 86405, source start
    0 to 5).  Media-backed items only (use ``cutmaster_set_item_start`` for generators,
    titles, Fusion and adjustment clips).  Refuses extending over neighbours unless
    ``allow_overwrite``.  Reads back start, end, source start and both offsets.

    Args:
        handle_frames: Offset in whole frames, 0 or more.
        update_linked: Also adjust linked items.
        allow_overwrite: Allow extending over neighbouring items.
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    handle = _whole(handle_frames, "handle_frames")
    _, project, _ = _boilerplate()
    with _item_scope(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    ) as (tl, item):
        out = _set_offset(tl, item, "left", handle, update_linked, allow_overwrite)
    return json.dumps(out, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_set_item_right_offset(
    handle_frames: int,
    update_linked: bool = True,
    allow_overwrite: bool = False,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Set the media frames available after an item's out point (``SetRightOffset``, 21.1.2).

    Absolute, not a delta: 0 puts the end on the file's last frame, 5 stops the item 5
    frames short of it (measured: end 86639 to 86634).  Otherwise as
    ``cutmaster_set_item_left_offset``.

    Args:
        handle_frames: Offset in whole frames, 0 or more.
        update_linked: Also adjust linked items.
        allow_overwrite: Allow extending over neighbouring items.
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    handle = _whole(handle_frames, "handle_frames")
    _, project, _ = _boilerplate()
    with _item_scope(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    ) as (tl, item):
        out = _set_offset(tl, item, "right", handle, update_linked, allow_overwrite)
    return json.dumps(out, indent=2)


# --- reading an item ---------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_get_item_info(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Read one timeline item's geometry: span, source range, offsets, enabled, speed.

    ``start`` / ``end`` are timeline-absolute (``end`` exclusive); ``*_relative`` count
    from the timeline start.  Source frames are in the media's own rate (an audio item
    counts in audio frames).  ``source_start_time`` / ``source_end_time`` are seconds in
    media timecode space.  ``left_offset`` / ``right_offset`` are the handles left on each
    side, ``null`` for Fusion comps, generators and adjustment clips.  A reversed clip has
    ``source_start_frame`` above ``source_end_frame``.

    Args:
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
        calls=_READ_ITEM_CALLS,
    ) as (tl, item):

        def get(method, *args):
            if not api_has(item, method):
                return None
            try:
                return getattr(item, method)(*args)
            except Exception:
                return None

        track = _track_of(item)
        start, end = get("GetStart"), get("GetEnd")
        tl_start = addressing.timeline_start_frame(tl) if api_has(tl, "GetStartFrame") else None
        pool = item.GetMediaPoolItem()
        speed = get("GetSpeed")
        info = {
            "unique_id": item.GetUniqueId(),
            "name": item.GetName(),
            "type": get("GetType"),
            "kind": _kind_of(item, track[0] if track else ""),
            "track": list(track) if track else None,
            "start": start,
            "end": end,
            "duration": get("GetDuration"),
            "start_relative": None if None in (start, tl_start) else start - tl_start,
            "end_relative": None if None in (end, tl_start) else end - tl_start,
            "left_offset": get("GetLeftOffset"),
            "right_offset": get("GetRightOffset"),
            "source_start_frame": get("GetSourceStartFrame"),
            "source_end_frame": get("GetSourceEndFrame"),
            "source_start_time": get("GetSourceStartTime"),
            "source_end_time": get("GetSourceEndTime"),
            "enabled": get("GetClipEnabled"),
            "media_pool_item": pool.GetUniqueId() if pool else None,
            "speed": _ser(speed) if speed else None,
        }
        fps = None
        if pool is not None:
            with contextlib.suppress(TypeError, ValueError):
                fps = float(compat.get_clip_property(pool, "FPS"))
        info["source_fps"] = fps
        s0, t0, t1 = info["source_start_frame"], info["source_start_time"], info["source_end_time"]
        if fps and None not in (s0, t0, t1) and info["type"] == "video":
            info["source_end_derived"] = int(s0) + round((float(t1) - float(t0)) * fps)
        info["note"] = (
            "source_end_frame is exclusive per Blackmagic; source_end_derived is "
            "source_start + round((end_time - start_time) * source_fps) for comparison"
        )
    return json.dumps(_ser(info), indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_set_item_name(
    name: str,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Rename a timeline item and read the name back (Resolve 20.2+).

    A subtitle item's name is its text.

    Args:
        name: New item name.
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    if not isinstance(name, str) or not name:
        raise InvalidAddress("name must be a non-empty string")
    _, project, _ = _boilerplate()
    with _item_scope(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    ) as (_, item):
        _requires_method(item, "SetName", "20.2")
        before = item.GetName()
        res = readback.verify_by_readback(
            lambda: item.SetName(name), item.GetName, name, compare=lambda e, a: str(a) == e
        )
    if res["verified"] is not True:
        raise WriteNotApplied(
            f"SetName returned {res['write_result']!r} but the item is called {res['readback']!r}"
        )
    return json.dumps(
        {
            "unique_id": item.GetUniqueId(),
            "before": before,
            "name": res["readback"],
            "verified": True,
        }
    )


# --- transitions and fades -----------------------------------------------------

_TRANSITION_KEYS = (
    "TransitionType",
    "TransitionCategory",
    "TransitionDuration",
    "TransitionAlignment",
)
_ALIGNMENTS = ("left", "center", "right")


def _transition_info(tl, item) -> dict:
    props = {k: compat.get_property(item, k) for k in _TRANSITION_KEYS}
    start, end = _span(item)
    track = _track_of(item)
    neighbours = []
    if track:
        for it in tl.GetItemListInTrack(track[0], track[1]) or []:
            if it.GetUniqueId() == item.GetUniqueId() or _kind_of(it) == "transition":
                continue
            s, e = _span(it)
            if s < end and e > start:
                neighbours.append(
                    {"unique_id": it.GetUniqueId(), "name": it.GetName(), "start": s, "end": e}
                )
    return {
        "unique_id": item.GetUniqueId(),
        "type": props["TransitionType"],
        "category": props["TransitionCategory"],
        "duration": props["TransitionDuration"],
        "alignment": props["TransitionAlignment"],
        "start": start,
        "end": end,
        "track": f"{track[0]} {track[1]}" if track else None,
        "neighbours": neighbours,
    }


def _transition_item(item) -> None:
    kind = item.GetType() if api_has(item, "GetType") else _kind_of(item)
    if kind != "transition":
        raise InvalidAddress(
            f"item {item.GetUniqueId()} is a {kind!r}, not a transition; "
            "ids of transitions come from cutmaster_list_timeline_items (kind 'transition')"
        )


@mcp.tool
@safe_resolve_call
def cutmaster_add_transition(
    transition_type: str = "Cross Dissolve",
    category: str = "simple",
    position: str = "end",
    alignment: str = "center",
    duration: int | None = None,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Add a transition to the start or end of a timeline item (Resolve 21.1+).

    ``position`` is the item's edge ('start' or 'end'), ``alignment`` places the
    transition 'left', 'center' or 'right' of that cut.  The clips need source handles on
    that side (Resolve returns nothing with none): the tool refuses an edge whose handle is 0.
    ``duration`` is in frames (empty: Resolve calculates it).  The transition is a new
    *item* in the track, so positions shift: the result gives its unique id and its
    readback.  Only 'simple' with 'Cross Dissolve' is live-checked (centred, 12 frames);
    'fusion', 'ofx' and 'audio' categories are not.

    Args:
        transition_type: Transition name, e.g. 'Cross Dissolve'.
        category: 'simple', 'fusion', 'ofx' or 'audio'.
        position: 'start' or 'end' of the item.
        alignment: 'left', 'center' or 'right'.
        duration: Duration in frames, or empty for Resolve's default.
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    if category not in ("simple", "fusion", "ofx", "audio"):
        raise InvalidAddress(f"category must be simple, fusion, ofx or audio, got {category!r}")
    if position not in ("start", "end"):
        raise InvalidAddress(f"position must be 'start' or 'end', got {position!r}")
    if alignment not in _ALIGNMENTS:
        raise InvalidAddress(f"alignment must be left, center or right, got {alignment!r}")
    if duration is not None:
        duration = _whole(duration, "duration", minimum=1)
    _, project, _ = _boilerplate()
    with _item_scope(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    ) as (tl, item):
        _requires_method(item, "AddTransition", "21.1")
        if _kind_of(item) == "transition":
            raise InvalidAddress("this item is already a transition")
        _refuse_locked(tl, [item], "add transition")
        handle = item.GetRightOffset() if position == "end" else item.GetLeftOffset()
        if handle is not None and int(handle) == 0:
            raise InvalidAddress(
                f"the item has no source handle at its {position}: Resolve cannot add a "
                "transition there (it returns nothing). Trim the clip in from the media's edge "
                "first (cutmaster_set_item_start / cutmaster_set_item_end)"
            )
        before = len(tl.GetItemListInTrack(*_track_of(item)) or [])
        created = item.AddTransition(
            {
                "type": transition_type,
                "category": category,
                "position": position,
                "alignment": alignment,
                "duration": duration,
            }
        )
        if not created:
            raise WriteNotApplied(
                f"AddTransition returned nothing: unknown type {transition_type!r} for category "
                f"{category!r}, or the clips lack handles for a {alignment} transition of "
                f"{duration or 'the default'} frames"
            )
        info = _transition_info(tl, created)
        after = len(tl.GetItemListInTrack(*_track_of(item)) or [])
    info["track_items_before"], info["track_items_after"] = before, after
    return json.dumps(_ser(info), indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_get_transition(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Read a transition item: type, category, duration, alignment, span and neighbours.

    The item must be a transition (``kind: transition`` in ``cutmaster_list_timeline_items``).

    Args:
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the transition item.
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
    ) as (tl, item):
        _transition_item(item)
        info = _transition_info(tl, item)
    return json.dumps(_ser(info), indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_set_transition(
    duration: int | None = None,
    alignment: str | None = None,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Change a transition's duration (frames) and/or alignment, in one all-or-none write.

    Type and category are read-only.  A change that needs more handle than the clips
    have is not refused by Resolve: the readback shows what it did.  Measured: duration 16
    with alignment 'left' on a 12-frame centred dissolve moved the item to end at the cut.

    Args:
        duration: New duration in frames.
        alignment: 'left', 'center' or 'right'.
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the transition item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    props: dict = {}
    if duration is not None:
        props["TransitionDuration"] = _whole(duration, "duration", minimum=1)
    if alignment is not None:
        if alignment not in _ALIGNMENTS:
            raise InvalidAddress(f"alignment must be left, center or right, got {alignment!r}")
        props["TransitionAlignment"] = alignment
    if not props:
        raise InvalidAddress("give duration and/or alignment")
    _, project, _ = _boilerplate()
    with _item_scope(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    ) as (tl, item):
        _transition_item(item)
        out = _write_properties(item, props, tl=tl, project=project)
        out["transition"] = _transition_info(tl, item)
    return json.dumps(_ser(out), indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_set_item_fades(
    fade_in: int | None = None,
    fade_out: int | None = None,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Set an item's fade-in and/or fade-out length in whole frames (Resolve 21.1+).

    Works on video items (the video fader) and audio items.  Fractions are refused
    (Resolve would round them).  Fades are saved with the project from 21.2.1; on an
    earlier build the tool saves and reads again because a fade could vanish on reload.

    Args:
        fade_in: Fade-in length in frames (0 clears it).
        fade_out: Fade-out length in frames (0 clears it).
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    want: dict = {}
    if fade_in is not None:
        want["FadeIn"] = _whole(fade_in, "fade_in")
    if fade_out is not None:
        want["FadeOut"] = _whole(fade_out, "fade_out")
    if not want:
        raise InvalidAddress("give fade_in and/or fade_out")
    resolve, project, _ = _boilerplate()
    with _item_scope(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    ) as (_, item):
        _requires_method(item, "SetFades", "21.1")
        ok = item.SetFades(want)
        warnings = []
        if _build_at_least(resolve, "21.2.1") is not True:
            pm = resolve.GetProjectManager()
            if pm:
                readback.save_project_if_safe(pm, project)
            warnings.append("below 21.2.1 a fade can vanish on reload; saved and re-read")
        got = item.GetFades() or {}
    entries = {
        k: {"requested": v, "readback": got.get(k), "verified": _near(got.get(k), v, 0.01)}
        for k, v in want.items()
    }
    if not ok or any(e["verified"] is not True for e in entries.values()):
        raise WriteNotApplied(f"SetFades returned {ok!r}; the item reads {got}")
    return json.dumps(
        {"unique_id": item.GetUniqueId(), "fades": entries, "warnings": warnings}, indent=2
    )


@mcp.tool
@safe_resolve_call
def cutmaster_get_item_fades(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Get an item's fade-in and fade-out lengths in frames (Resolve 21.1+).

    Args:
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
        calls=_READ_ITEM_CALLS,
    ) as (_, item):
        _requires_method(item, "GetFades", "21.1")
        got = item.GetFades() or {}
    return json.dumps(
        {"unique_id": item.GetUniqueId(), **{k: got.get(k) for k in ("FadeIn", "FadeOut")}}
    )


# --- multicam, attributes, silence, compound -----------------------------------

_FLATTEN_GRADES = {
    "copy": "FLATTEN_MULTICAM_COPY_GRADE",
    "retain_angle": "FLATTEN_MULTICAM_RETAIN_GRADE_FROM_ANGLE",
}


def _pool_type(item) -> str:
    pool = item.GetMediaPoolItem()
    if pool is None:
        return ""
    value = compat.get_clip_property(pool, "Type")
    return str(value or "")


@mcp.tool
@safe_resolve_call
def cutmaster_flatten_multicam(
    grade: str = "copy",
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Flatten a multicam item into its active angle's clip (Resolve 21.1+).

    The item is replaced: the result lists the new item ids on the track.  Only a
    multicam item (media pool Type 'Multicam') is accepted; Resolve returns False for
    anything else.  Creating a multicam clip is a media pool operation.

    Args:
        grade: 'copy' (copy the multicam item's grade) or 'retain_angle' (keep the angle's own).
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the multicam item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    if grade not in _FLATTEN_GRADES:
        raise InvalidAddress(f"grade must be 'copy' or 'retain_angle', got {grade!r}")
    resolve, project, _ = _boilerplate()
    with _item_scope(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
    ) as (tl, item):
        _requires_method(item, "FlattenMulticam", "21.1")
        if "multicam" not in _pool_type(item).lower():
            raise InvalidAddress(
                f"item {item.GetUniqueId()} is not a multicam clip (media pool Type "
                f"{_pool_type(item)!r})"
            )
        track = _track_of(item)
        old_id = item.GetUniqueId()
        before = {it.GetUniqueId() for it in tl.GetItemListInTrack(*track) or []}
        const = api_constant(resolve, _FLATTEN_GRADES[grade])
        ok = item.FlattenMulticam(const)
        after_items = tl.GetItemListInTrack(*track) or []
        new = [_brief(it) for it in after_items if it.GetUniqueId() not in before]
    if not ok or not new:
        raise WriteNotApplied(f"FlattenMulticam returned {ok!r}; no new item appeared on the track")
    return json.dumps({"flattened": old_id, "new_items": new, "grade": grade}, indent=2)


_COPY_FLAGS = frozenset(
    {
        "allClipAttributes", "clipColor", "flags", "markers", "allVideoAttributes",
        "compositionMode", "opacity", "position", "rotationAngle", "anchorPoint", "pitch", "yaw",
        "allZoomAttributes", "scaleX", "scaleY", "allCropAttributes", "cropLeft", "cropRight",
        "cropTop", "cropBottom", "cropSoftness", "retainImagePosition", "allFlipAttributes",
        "flipV", "flipH", "retimeProcess", "motionEstimation", "videoPlugins", "colorCorrection",
        "fusionEffects", "allAudioAttributes", "audioVolume", "audioPlugins", "audioEqualizer",
        "retimeEffect", "rippleSequence",
    }
)  # fmt: skip
_COPY_GROUPS = {
    "allClipAttributes": ("clipColor", "flags", "markers"),
    "allZoomAttributes": ("scaleX", "scaleY"),
    "allCropAttributes": (
        "cropLeft", "cropRight", "cropTop", "cropBottom", "cropSoftness", "retainImagePosition",
    ),
    "allFlipAttributes": ("flipV", "flipH"),
    "allVideoAttributes": (
        "compositionMode", "opacity", "position", "rotationAngle", "anchorPoint", "pitch", "yaw",
        "allZoomAttributes", "allCropAttributes", "allFlipAttributes", "retimeProcess",
        "motionEstimation", "videoPlugins", "colorCorrection", "fusionEffects",
    ),
    "allAudioAttributes": ("audioVolume", "audioPlugins", "audioEqualizer"),
}  # fmt: skip
#: flag -> the item property keys that show the copy
_COPY_PROPS = {
    "compositionMode": ("CompositeMode",),
    "opacity": ("Opacity",),
    "position": ("Pan", "Tilt"),
    "rotationAngle": ("RotationAngle",),
    "anchorPoint": ("AnchorPointX", "AnchorPointY"),
    "pitch": ("Pitch",),
    "yaw": ("Yaw",),
    "scaleX": ("ZoomX",),
    "scaleY": ("ZoomY",),
    "cropLeft": ("CropLeft",),
    "cropRight": ("CropRight",),
    "cropTop": ("CropTop",),
    "cropBottom": ("CropBottom",),
    "cropSoftness": ("CropSoftness",),
    "retainImagePosition": ("CropRetain",),
    "flipV": ("FlipY",),
    "flipH": ("FlipX",),
    "retimeProcess": ("RetimeProcess",),
    "motionEstimation": ("MotionEstimation",),
    "audioVolume": ("AudioVolume",),
}
_COPY_UNVERIFIED = (
    "videoPlugins",
    "fusionEffects",
    "colorCorrection",
    "audioPlugins",
    "audioEqualizer",
    "retimeEffect",
)
_KEYFRAME_TIMING = {
    "maintain": "KEYFRAME_TIMING_MAINTAIN",
    "stretch_to_fit": "KEYFRAME_TIMING_STRETCH_TO_FIT",
}


def _expand_flags(options: dict) -> set[str]:
    chosen = {k for k, v in options.items() if k != "keyframeTiming" and v is True}
    queue = list(chosen)
    while queue:
        flag = queue.pop()
        for sub in _COPY_GROUPS.get(flag, ()):
            if sub not in chosen:
                chosen.add(sub)
                queue.append(sub)
    return chosen


@contextlib.contextmanager
def _edit_or_cut_page(resolve, tl):
    """``CopyAttributes`` runs on the Edit and Cut pages: stay on either, else open Edit."""
    if str(resolve.GetCurrentPage()).lower() in ("edit", "cut"):
        yield
    else:
        with context.restoring_page(resolve, "edit", timeline=tl):
            yield


@mcp.tool
@safe_resolve_call
def cutmaster_copy_item_attributes(
    source_item_id: str,
    target_item_ids: list[str],
    options: dict | str,
    timeline: str = "",
) -> str:
    """Paste attributes from one timeline item onto others (Resolve 21.1.2 ``CopyAttributes``).

    ``options`` is an object or JSON string of flags from Blackmagic's
    ``CopyAttributesOptions``: group flags ``allClipAttributes``, ``allVideoAttributes``,
    ``allAudioAttributes``, ``allZoomAttributes``, ``allCropAttributes``,
    ``allFlipAttributes``; single flags ``clipColor``, ``flags``, ``markers``,
    ``compositionMode``, ``opacity``, ``position``, ``rotationAngle``, ``anchorPoint``,
    ``pitch``, ``yaw``, ``scaleX``, ``scaleY``, ``cropLeft/Right/Top/Bottom``,
    ``cropSoftness``, ``retainImagePosition``, ``flipV``, ``flipH``, ``retimeProcess``,
    ``motionEstimation``, ``videoPlugins``, ``colorCorrection``, ``fusionEffects``,
    ``audioVolume``, ``audioPlugins``, ``audioEqualizer``, ``retimeEffect``,
    ``rippleSequence`` (needs ``retimeEffect``); and ``keyframeTiming`` ('maintain' or
    'stretch_to_fit').  Resolve accepts unknown flags and an empty set without error, so
    this tool refuses both.  Overwrites the targets' attributes.  The readback compares
    properties, clip colour, flags and markers; plugins, Fusion effects, colour correction,
    audio plugins and retime are reported ``unverified``.

    Args:
        source_item_id: Unique id of the item to copy from.
        target_item_ids: Unique ids of the items to paste onto (not the source).
        options: Flags to copy, e.g. {"opacity": true, "clipColor": true}.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    opts = _option_dict(options, _COPY_FLAGS | {"keyframeTiming"}, "options")
    bad = [k for k, v in opts.items() if k != "keyframeTiming" and not isinstance(v, bool)]
    if bad:
        raise InvalidAddress(f"option flags {bad} must be true or false")
    chosen = _expand_flags(opts)
    if not chosen:
        raise InvalidAddress("no flag is true: there is nothing to copy")
    if "rippleSequence" in chosen and "retimeEffect" not in chosen:
        raise InvalidAddress("rippleSequence requires retimeEffect")
    if source_item_id in target_item_ids:
        raise InvalidAddress("the source item must not be among the targets")
    resolve, project, _ = _boilerplate()
    send = {k: v for k, v in opts.items() if k != "keyframeTiming"}
    with _timeline_scope(project, timeline) as tl:
        source, *targets = addressing.resolve_items(tl, [source_item_id, *target_item_ids])
        _requires_method(source, "CopyAttributes", "21.1.2")
        _refuse_locked(tl, targets, "paste attributes")
        if "keyframeTiming" in opts:
            key = str(opts["keyframeTiming"]).lower()
            if key not in _KEYFRAME_TIMING:
                raise InvalidAddress("keyframeTiming must be 'maintain' or 'stretch_to_fit'")
            send["keyframeTiming"] = api_constant(resolve, _KEYFRAME_TIMING[key])
        with _edit_or_cut_page(resolve, tl):
            ok = source.CopyAttributes(targets, send)
        src_props = compat.get_properties(source)
        checks = sorted(k for f in chosen for k in _COPY_PROPS.get(f, ()))
        report = []
        for t in targets:
            props = compat.get_properties(t)
            row = {"unique_id": t.GetUniqueId(), "properties": {}, "mismatch": []}
            for k in checks:
                same = (
                    _near(props.get(k), src_props.get(k), 1e-6)
                    if isinstance(src_props.get(k), int | float)
                    else props.get(k) == src_props.get(k)
                )
                row["properties"][k] = {
                    "source": src_props.get(k),
                    "target": props.get(k),
                    "match": bool(same),
                }
                if not same:
                    row["mismatch"].append(k)
            if "clipColor" in chosen:
                row["clip_color"] = t.GetClipColor()
                if row["clip_color"] != source.GetClipColor():
                    row["mismatch"].append("clipColor")
            if "flags" in chosen:
                row["flags"] = t.GetFlagList()
                if set(row["flags"]) != set(source.GetFlagList() or []):
                    row["mismatch"].append("flags")
            if "markers" in chosen:
                row["markers"] = len(t.GetMarkers() or {})
                if set(t.GetMarkers() or {}) != set(source.GetMarkers() or {}):
                    row["mismatch"].append("markers")
            report.append(row)
    mismatched = [r for r in report if r["mismatch"]]
    if not ok or mismatched:
        raise WriteNotApplied(
            f"CopyAttributes returned {ok!r}; mismatches: "
            f"{[(r['unique_id'], r['mismatch']) for r in mismatched]}"
        )
    return json.dumps(
        {
            "copied_flags": sorted(chosen),
            "targets": report,
            "unverified": sorted(f for f in chosen if f in _COPY_UNVERIFIED),
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_ripple_delete_silence(
    threshold_db: float | None = None,
    pre_head_frames: int | None = None,
    post_tail_frames: int | None = None,
    minimum_to_strip_frames: int | None = None,
    cross_fade_audio: bool | None = None,
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Ripple-delete the silent stretches of an audio item (Resolve 21.1.2), Resolve's native dead-air cutter.

    Defaults are Resolve's: threshold -25 dB (range -100 to 10), no padding, minimum
    silence equal to the timeline frame rate in frames, no cross-fades.  The audio item
    is replaced by several, and the linked video is cut and rippled with it (measured on
    21.2.1.7: 239 frames with five 1 s tone bursts became five 24-frame pieces on both
    tracks).  The result lists the track before and after and the linked video's span;
    it reports only what is read back.  Refuses a locked track.

    Args:
        threshold_db: Silence threshold in dB, -100 to 10.
        pre_head_frames: Frames of padding kept before each piece.
        post_tail_frames: Frames of padding kept after each piece.
        minimum_to_strip_frames: Shortest silence to remove, in frames.
        cross_fade_audio: Add cross-fades at the new edit points.
        track_index: 1-based audio track of the item.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the audio item.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    opts: dict = {}
    if threshold_db is not None:
        if isinstance(threshold_db, bool) or not -100.0 <= float(threshold_db) <= 10.0:
            raise InvalidAddress("threshold_db must be between -100 and 10")
        opts["threshold"] = float(threshold_db)
    for key, value, label in (
        ("preHead", pre_head_frames, "pre_head_frames"),
        ("postTail", post_tail_frames, "post_tail_frames"),
        ("minimumToStrip", minimum_to_strip_frames, "minimum_to_strip_frames"),
    ):
        if value is not None:
            opts[key] = _whole(value, label)
    if cross_fade_audio is not None:
        opts["crossFadeAudio"] = bool(cross_fade_audio)
    _, project, _ = _boilerplate()
    with _item_scope(
        project,
        timeline=timeline,
        timeline_item_id=timeline_item_id,
        track_type="audio",
        track_index=track_index,
        item_index=item_index,
    ) as (tl, item):
        _requires_method(item, "RippleDeleteSilence", "21.1.2")
        kind = item.GetType() if api_has(item, "GetType") else None
        track = _track_of(item)
        if kind != "audio" and not (kind is None and track and track[0] == "audio"):
            raise InvalidAddress(f"item {item.GetUniqueId()} is {kind!r}, not an audio item")
        linked = [o for o in (item.GetLinkedItems() or []) if _track_of(o)]
        group = [item, *linked]
        _refuse_locked(tl, group, "ripple delete silence")

        def snap(t):
            rows = [(int(i.GetStart()), int(i.GetEnd())) for i in tl.GetItemListInTrack(*t) or []]
            return {
                "items": len(rows),
                "start": rows[0][0] if rows else None,
                "end": rows[-1][1] if rows else None,
                "frames": sum(e - s for s, e in rows),
            }

        tracks = sorted({_track_of(i) for i in group})
        before = {f"{t[0]} {t[1]}": snap(t) for t in tracks}
        ok = item.RippleDeleteSilence(opts) if opts else item.RippleDeleteSilence()
        after = {f"{t[0]} {t[1]}": snap(t) for t in tracks}
    if not ok:
        raise WriteNotApplied("RippleDeleteSilence returned False (no silence found, or refused)")
    return json.dumps(
        {
            "options": opts,
            "tracks_before": before,
            "tracks_after": after,
            "changed": before != after,
            "linked_ids_before": [o.GetUniqueId() for o in linked],
            "note": "the audio item and its linked picture are replaced by several items; re-list ids",
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_decompose_compound_clip(
    decompose_linked: bool = False,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Decompose a compound clip in place into its underlying clips (Resolve 21.2.1).

    The inverse of ``cutmaster_create_compound_clip``.  A compound item is recognised by
    its media pool item's Type 'Compound' (measured: ``GetType()`` says 'video' for it).
    The item is replaced by the clips inside it (new ids): the result lists them.  Whether
    decomposing brings back a title's Fusion comp is not measured.  A non-compound item
    makes Resolve return False, so it is refused first.

    Args:
        decompose_linked: Also decompose the item's linked items.
        track_type: 'video', 'audio', or 'subtitle'.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        timeline_item_id: Unique id of the compound item.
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
    ) as (tl, item):
        _requires_method(item, "DecomposeInPlace", "21.2.1")
        if "compound" not in _pool_type(item).lower():
            raise InvalidAddress(
                f"item {item.GetUniqueId()} is not a compound clip (media pool Type "
                f"{_pool_type(item)!r})"
            )
        track = _track_of(item)
        _refuse_locked(tl, [item], "decompose")
        old_id = item.GetUniqueId()
        before = {it.GetUniqueId() for it in tl.GetItemListInTrack(*track) or []}
        ok = item.DecomposeInPlace(bool(decompose_linked))
        rows = [
            _brief(it)
            for it in tl.GetItemListInTrack(*track) or []
            if it.GetUniqueId() not in before
        ]
        gone = old_id not in _present_ids(tl)
    if not ok or not gone or not rows:
        raise WriteNotApplied(
            f"DecomposeInPlace returned {ok!r}; compound still present: {not gone}; "
            f"new items: {len(rows)}"
        )
    return json.dumps({"decomposed": old_id, "new_items": rows, "verified": True}, indent=2)
