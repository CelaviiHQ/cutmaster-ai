"""Fusion keyframes, modifiers, expressions and graph edits (L5 Phase 3, P-002 to P-013).

Same rules as ``tools/fusion.py``: structural edits and value writes sit inside one
undo group, never under ``comp.Lock()``; every write is read back (a mismatch is read
again, 21.2.1 defers Fusion calls during a save); Fusion raises nothing for a bad id,
so the readback is the only error channel.

Measured on 21.2.1.7 (see ``api_verification.md``):

* ``AddModifier`` returns True for a good id and False for a bad one, but a failed
  call can leave an orphan tool in the comp (``BezierSpline1`` after a refused
  attach to a NestControl input, ``BSpline1`` after ``'BSpline'``): a failed attach
  removes what it created.
* A newly attached spline holds one key at the comp's current time with the input's
  value; ``spline.GetKeyFrames()`` returns ``{frame: {1: value, 'LH': .., 'RH': ..}}``
  for a BezierSpline and ``{index: frame}`` for a PolyPath; ``input.GetKeyFrames()``
  returns ``{index: frame}``.
* ``tool.SetInput(id, None, frame)`` deletes the key at that frame;
  ``spline.DeleteKeyFrames(frame)`` ignores a frame with no key and the spline's only
  key, and a ``PolyPath`` has no ``DeleteKeyFrames`` at all.
* The Anim Curves modifier of the Fusion Templates README is ``LUTLookup``.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import tempfile

from ..config import mcp
from ..errors import (
    AddressNotFound,
    InvalidAddress,
    ResolveError,
    WriteNotApplied,
    safe_resolve_call,
)
from ..resolve import _boilerplate, _ser, resolve_safe_dir_ex
from .fusion import (
    _close,
    add_tool_to_comp,
    attrs_of,
    check_script_input,
    comp_target,
    confirm_write,
    connect_tools,
    connected_tool,
    find_tool,
    input_value,
    inputs_of,
    outputs_of,
    parse_value,
    require_input,
    tool_id,
    tool_name,
    tools_iter,
    undo_group,
    write_input,
)
from .fusion_inspect import _decode_cursor, _encode_cursor, is_modifier_id
from .scripting import require_code_execution

# ---------------------------------------------------------------------------
# Modifier ids
# ---------------------------------------------------------------------------

#: Display name (lower case) to registry id, from the Modifiers section of FusionTools.md.
MODIFIER_ALIASES: dict[str, str] = {
    "follower": "StyledTextFollower",
    "textfollower": "StyledTextFollower",
    "text follower": "StyledTextFollower",
    "spline": "BezierSpline",
    "bezier": "BezierSpline",
    "bezier spline": "BezierSpline",
    "b-spline": "NURBSpline",
    "bspline curve": "NURBSpline",
    "nurbs": "NURBSpline",
    "path": "PolyPath",
    "bspline path": "BSplinePath",
    "b-spline path": "BSplinePath",
    "xy path": "XYPath",
    "cubic spline": "CubicSpline",
    "natural cubic spline": "NaturalCubicSpline",
    "character level styling": "StyledTextCLS",
    "cls": "StyledTextCLS",
    "anim curves": "LUTLookup",
    "animcurves": "LUTLookup",
    "keyframe stretcher": "KeyStretcherMod",
    "key stretcher": "KeyStretcherMod",
    "random": "KD_NumberRandom",
    "beat": "KD_NumberBeat",
    "track": "TrackerModifier",
    "from file": "KD_TextFromFile",
    "write": "KD_TextWrite",
    "juggle": "KD_TextJuggle",
    "formula": "KD_TextFormula",
    "midi extractor": "MIDI",
    "color switcher": "KD_NumberColorSwitchboard",
}
_FAMILIES = ("perturb", "publish", "switch")
#: Modifiers that hold keys written through ``tool.SetInput(id, value, frame)``.
KEYED_IDS: frozenset[str] = frozenset(
    {
        "BezierSpline",
        "NURBSpline",
        "CubicSpline",
        "NaturalCubicSpline",
        "PolyPath",
        "BSplinePath",
        "XYPath",
    }
)
_UNSET_KEY = 1e8  # a modifier with no keys answers {1: +-1e9}: a sentinel, not a time
_MAX_OPS = 200


def modifier_id(name: str) -> str:
    """The registry id for a modifier given by id or display name."""
    raw = (name or "").strip()
    if not raw:
        raise InvalidAddress("modifier is required (e.g. 'BezierSpline', 'PolyPath', 'Follower').")
    if raw.lower() in _FAMILIES:
        raise InvalidAddress(
            f"'{raw}' is a family: attach a member by id (PerturbNumber, PerturbPoint, "
            "PublishNumber, SwitchNumber, ...)."
        )
    return MODIFIER_ALIASES.get(raw.lower(), raw)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _input_obj(tool, input_name: str):
    """The input object; raises when the tool has no such input."""
    ids = require_input(tool, input_name)
    inp = ids.get(input_name)
    if inp is None:
        try:
            inp = tool[input_name]
        except Exception:
            inp = None
    if inp is None:
        raise AddressNotFound(
            f"Tool '{tool_name(tool)}' has no input '{input_name}'.", unresolved=[input_name]
        )
    return inp


def _has_expression(inp) -> bool:
    fn = getattr(inp, "GetExpression", None)
    try:
        return bool(fn()) if callable(fn) else False
    except Exception:
        return False


def nest_members(tool, input_name: str) -> list[str] | None:
    """Member ids of a NestControl input, else None (the next ``INPI_LabelControl_NumInputs`` inputs)."""
    raw = tool.GetInputList() or {}
    values = list(raw.values()) if isinstance(raw, dict) else list(raw)
    for i, inp in enumerate(values):
        attrs = attrs_of(inp)
        if attrs.get("INPS_ID") == input_name:
            if attrs.get("INPID_InputControl") != "NestControl":
                return None
            n = int(attrs.get("INPI_LabelControl_NumInputs") or 0)
            return [str(attrs_of(v).get("INPS_ID")) for v in values[i + 1 : i + 1 + n]]
    return None


def _tool_names(comp) -> set[str]:
    return {tool_name(t) for t in tools_iter(comp)}


def _remove_orphans(comp, before: set[str], requested: str = "") -> list[str]:
    """Delete modifier tools that appeared since ``before`` (a refused ``AddModifier`` leaves one)."""
    removed: list[str] = []
    for t in list(tools_iter(comp)):
        name = tool_name(t)
        if name not in before and (tool_id(t) == requested or is_modifier_id(tool_id(t))):
            with contextlib.suppress(Exception):
                t.Delete()
                removed.append(name)
    return removed


def read_keys(tool, input_name: str) -> tuple[str | None, list[dict]]:
    """``(modifier id, [{frame, value, left_handle, right_handle}])`` for an input; ``(None, [])`` if unkeyed.

    Parses both shapes the bridge returns: a spline's ``{frame: {1: value, 'LH': .., 'RH': ..}}``
    and the index form ``{n: frame}`` (PolyPath and the input itself).
    """
    inp = _input_obj(tool, input_name)
    owner = connected_tool(inp)
    if owner is None:
        return None, []
    rid = tool_id(owner)
    raw = None
    fn = getattr(owner, "GetKeyFrames", None)
    if callable(fn):
        try:
            raw = fn()
        except Exception:
            raw = None
    if not raw:
        fn = getattr(inp, "GetKeyFrames", None)
        try:
            raw = fn() if callable(fn) else None
        except Exception:
            raw = None
    keys: list[dict] = []
    if isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(v, dict) and (1 in v or "1" in v):
                frame = float(k)
                value = v.get(1, v.get("1"))
                keys.append(
                    {
                        "frame": frame,
                        "value": value,
                        "left_handle": v.get("LH"),
                        "right_handle": v.get("RH"),
                    }
                )
            elif isinstance(v, int | float) and not isinstance(v, bool) and abs(v) < _UNSET_KEY:
                keys.append(
                    {
                        "frame": float(v),
                        "value": input_value_at(tool, input_name, float(v)),
                        "left_handle": None,
                        "right_handle": None,
                    }
                )
    keys.sort(key=lambda r: r["frame"])
    return rid, keys


def input_value_at(tool, input_name: str, frame: float):
    fn = getattr(tool, "GetInput", None)
    return fn(input_name, frame) if callable(fn) else None


def delete_key(tool, input_name: str, owner, frame: float) -> None:
    """Delete the key at ``frame``: ``DeleteKeyFrames`` on a spline, ``SetInput(id, None, frame)`` on a path.

    Measured on 21.2.1.7: ``PolyPath`` has no ``DeleteKeyFrames`` (the bridge answers None)
    while a keyed write of None removes the key on paths and splines alike.
    """
    fn = getattr(owner, "DeleteKeyFrames", None)
    if callable(fn):
        fn(frame)
    else:
        tool.SetInput(input_name, None, frame)


def _frame(value) -> float:
    try:
        f = float(value)
    except (TypeError, ValueError):
        raise InvalidAddress(f"frame '{value}' is not a number.") from None
    if not math.isfinite(f):
        raise InvalidAddress(f"frame '{value}' is not finite.")
    return f


def _attach(comp, tool, input_name: str, modifier: str) -> dict:
    """Attach ``modifier`` to an input and verify the connection; a refusal removes any orphan."""
    inp = _input_obj(tool, input_name)
    attrs = attrs_of(inp)
    members = nest_members(tool, input_name)
    if members is not None:
        raise InvalidAddress(
            f"'{input_name}' is a NestControl (a group header): animate one of its members "
            f"instead: {members}."
        )
    if connected_tool(inp) is not None:
        raise ResolveError(
            f"Input '{input_name}' on '{tool_name(tool)}' already has a connected output "
            f"({tool_id(connected_tool(inp))}); disconnect it first (cutmaster_fusion_disconnect).",
            code="INPUT_ALREADY_CONNECTED",
            category="refused",
        )
    if _has_expression(inp):
        raise ResolveError(
            f"Input '{input_name}' has an expression; clear it first "
            "(cutmaster_fusion_bulk_set_expressions with expression null).",
            code="INPUT_HAS_EXPRESSION",
            category="refused",
        )
    before = _tool_names(comp)
    returned = tool.AddModifier(input_name, modifier)
    owner = connected_tool(_input_obj(tool, input_name))
    if owner is None:
        removed = _remove_orphans(comp, before, modifier)
        raise WriteNotApplied(
            f"AddModifier('{input_name}', '{modifier}') did not connect (returned {returned!r}); "
            f"'{modifier}' may not be a modifier id for a {attrs.get('INPS_DataType')} input."
            + (f" Removed the orphan tool(s) it left: {removed}." if removed else "")
        )
    return {"modifier": tool_id(owner), "modifier_tool": tool_name(owner)}


# ---------------------------------------------------------------------------
# P-002 add_modifier
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_fusion_add_modifier(
    tool_name: str,
    input_name: str,
    modifier: str = "BezierSpline",
    comp_index: int = 1,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
    comp_name: str = "",
    scope: str = "item",
    effect_index: int = 0,
) -> str:
    """Attach a modifier (spline, path, Follower, ...) to a Fusion input.

    ``modifier`` is a registry id or a display name: Follower and TextFollower
    (StyledTextFollower), Spline (BezierSpline), B-Spline (NURBSpline), Path
    (PolyPath), XY Path, Cubic Spline, Anim Curves (LUTLookup, which adapts to
    the edit duration), Character Level Styling. Families are
    attached by member id (PerturbPoint, PublishNumber, SwitchNumber). Refused
    for an input that already has a connection or expression and for a NestControl
    header (the members are named). A refused attach removes the orphan tool Fusion
    leaves behind. Verified by the input's connected output.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        tool_name: Tool that owns the input.
        input_name: Input id (e.g. ``Size``, ``Center``, ``StyledText``).
        modifier: Modifier id or display name.
        scope: item (default), page (Fusion page comp) or effect (with effect_index).
        comp_name: pick a comp by name, not comp_index.
    """
    _, project, _ = _boilerplate()
    _, comp = comp_target(
        project,
        track_type,
        track_index,
        item_index,
        comp_index,
        timeline_item_id,
        timeline,
        comp_name=comp_name,
        scope=scope,
        effect_index=effect_index,
    )
    tool = find_tool(comp, tool_name)
    mid = modifier_id(modifier)
    with undo_group(comp, "CutMaster add modifier"):
        result = _attach(comp, tool, input_name, mid)
    result.update({"tool": tool_name, "input": input_name, "verified": True})
    return json.dumps(result, indent=2)


# ---------------------------------------------------------------------------
# P-003 add_keyframe
# ---------------------------------------------------------------------------


def key_input(comp, tool, input_name: str, frame: float, raw_value, *, attach: bool = True) -> dict:
    """Key ``input_name`` at ``frame``: spline first, then the keyed write, read back. In the caller's undo group."""
    inp = _input_obj(tool, input_name)
    data_type = attrs_of(inp).get("INPS_DataType")
    if data_type not in ("Number", "Point"):
        raise ResolveError(
            f"Input '{input_name}' is {data_type or 'of unknown type'}: only Number and Point "
            "inputs are keyed here.",
            code="UNSUPPORTED_INPUT_TYPE",
            category="unsupported",
        )
    value = parse_value(raw_value, data_type, input_value(tool, input_name))
    owner = connected_tool(inp)
    attached = None
    stray: list[float] = []
    if owner is None:
        if not attach:
            raise ResolveError(
                f"Input '{input_name}' is not animated.", code="NOT_ANIMATED", category="refused"
            )
        attached = _attach(
            comp, tool, input_name, "BezierSpline" if data_type == "Number" else "PolyPath"
        )
        _, fresh = read_keys(tool, input_name)
        stray = [k["frame"] for k in fresh]
    elif tool_id(owner) not in KEYED_IDS:
        raise ResolveError(
            f"Input '{input_name}' on '{tool_name(tool)}' is driven by '{tool_id(owner)}', which "
            "holds no keys; disconnect it first (cutmaster_fusion_disconnect).",
            code="INPUT_NOT_KEYABLE",
            category="refused",
        )
    elif _has_expression(inp):
        raise ResolveError(
            f"Input '{input_name}' has an expression; clear it first.",
            code="INPUT_HAS_EXPRESSION",
            category="refused",
        )
    res = confirm_write(
        lambda: tool.SetInput(input_name, value, frame),
        lambda: input_value_at(tool, input_name, frame),
        value,
    )
    rid, keys = read_keys(tool, input_name)
    frames = [k["frame"] for k in keys]
    removed: list[float] = []
    owner = connected_tool(inp) or owner
    for f in stray:
        if abs(f - frame) < 1e-6 or len(frames) < 2 or not any(_close(f, x) for x in frames):
            continue
        with contextlib.suppress(Exception):
            delete_key(tool, input_name, owner, f)
        removed.append(f)
    if removed:
        rid, keys = read_keys(tool, input_name)
        frames = [k["frame"] for k in keys]
    return {
        "tool": tool_name(tool),
        "input": input_name,
        "frame": frame,
        "requested": res["requested"],
        "readback": res["readback"],
        "verified": res["verified"],
        "deferred": res["deferred"],
        "modifier": rid,
        "attached": attached is not None,
        "keys": frames,
        "removed_stray_keys": [f for f in removed if not any(_close(f, x) for x in frames)],
        "stray_keys_remaining": [
            f for f in stray if any(_close(f, x) for x in frames) and abs(f - frame) > 1e-6
        ],
    }


@mcp.tool
@safe_resolve_call
def cutmaster_fusion_add_keyframe(
    tool_name: str,
    input_name: str,
    frame: float,
    value: str,
    comp_index: int = 1,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
    comp_name: str = "",
    scope: str = "item",
    effect_index: int = 0,
) -> str:
    """Key a Fusion Number or Point input at a comp frame, attaching a spline if needed.

    A Number input gets a BezierSpline, a Point input a PolyPath. A fresh spline
    holds one key at the comp's current frame with the old value; that stray key
    is deleted unless it is the one written (``removed_stray_keys``). Keys are
    linear and fixed comp frames: they do not stretch when the item is trimmed. A
    script cannot set key type or ease. Never written under a lock; one undo step;
    the value is read back at that frame. Frames are comp frames (0 is the first
    frame of the item's comp). Refused when the input has an expression or a
    non-key modifier.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        tool_name: Tool that owns the input.
        input_name: Input id (Number or Point).
        frame: Comp frame to key.
        value: Number, or ``[x, y]`` for a Point.
        scope: item (default), page (Fusion page comp) or effect (with effect_index).
        comp_name: pick a comp by name, not comp_index.
    """
    _, project, _ = _boilerplate()
    _, comp = comp_target(
        project,
        track_type,
        track_index,
        item_index,
        comp_index,
        timeline_item_id,
        timeline,
        comp_name=comp_name,
        scope=scope,
        effect_index=effect_index,
    )
    tool = find_tool(comp, tool_name)
    with undo_group(comp, "CutMaster add keyframe"):
        result = key_input(comp, tool, input_name, _frame(frame), value)
    return json.dumps(_ser(result), indent=2)


# ---------------------------------------------------------------------------
# P-004 get_keyframes, P-005 delete_keyframe
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_fusion_get_keyframes(
    tool_name: str,
    input_name: str,
    comp_index: int = 1,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
    comp_name: str = "",
    scope: str = "item",
    effect_index: int = 0,
) -> str:
    """List the keys of an animated Fusion input.

    Returns ``{modifier, keys: [{frame, value, left_handle, right_handle}]}``; an
    unanimated input gives an empty list. Handles are offsets from the key (a
    BezierSpline reports them; a path reports none). Polyline shapes are not read.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        tool_name: Tool that owns the input.
        input_name: Input id.
        scope: item (default), page (Fusion page comp) or effect (with effect_index).
        comp_name: pick a comp by name, not comp_index.
    """
    _, project, _ = _boilerplate()
    _, comp = comp_target(
        project,
        track_type,
        track_index,
        item_index,
        comp_index,
        timeline_item_id,
        timeline,
        comp_name=comp_name,
        scope=scope,
        effect_index=effect_index,
    )
    tool = find_tool(comp, tool_name)
    rid, keys = read_keys(tool, input_name)
    return json.dumps(
        _ser({"tool": tool_name, "input": input_name, "modifier": rid, "keys": keys}), indent=2
    )


@mcp.tool
@safe_resolve_call
def cutmaster_fusion_delete_keyframe(
    tool_name: str,
    input_name: str,
    frame: float,
    comp_index: int = 1,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
    comp_name: str = "",
    scope: str = "item",
    effect_index: int = 0,
) -> str:
    """Delete one key of an animated Fusion input (one undo step), and read the keys back.

    Errors name the cause: input not animated, no key at that frame, or the
    spline's only key (a spline always keeps one). To remove the animation, use
    ``cutmaster_fusion_disconnect``.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        tool_name: Tool that owns the input.
        input_name: Input id.
        frame: Comp frame of the key.
        scope: item (default), page (Fusion page comp) or effect (with effect_index).
        comp_name: pick a comp by name, not comp_index.
    """
    _, project, _ = _boilerplate()
    _, comp = comp_target(
        project,
        track_type,
        track_index,
        item_index,
        comp_index,
        timeline_item_id,
        timeline,
        comp_name=comp_name,
        scope=scope,
        effect_index=effect_index,
    )
    tool = find_tool(comp, tool_name)
    frame = _frame(frame)
    rid, keys = read_keys(tool, input_name)
    if rid is None:
        raise ResolveError(
            f"Input '{input_name}' on '{tool_name}' is not animated.",
            code="NOT_ANIMATED",
            category="refused",
        )
    frames = [k["frame"] for k in keys]
    if not any(_close(frame, f) for f in frames):
        raise AddressNotFound(
            f"'{input_name}' has no key at frame {frame:g} (keys: {frames}).",
            unresolved=[str(frame)],
        )
    if len(frames) == 1:
        raise ResolveError(
            f"The key at frame {frame:g} is the spline's only key, and a spline always keeps one: "
            "use cutmaster_fusion_disconnect to remove the animation.",
            code="ONLY_KEY",
            category="refused",
        )
    owner = connected_tool(_input_obj(tool, input_name))
    with undo_group(comp, "CutMaster delete keyframe"):
        delete_key(tool, input_name, owner, frame)
    _, after = read_keys(tool, input_name)
    left = [k["frame"] for k in after]
    if any(_close(frame, f) for f in left):
        raise WriteNotApplied(f"The key at frame {frame:g} is still there after the delete.")
    return json.dumps(
        _ser(
            {
                "tool": tool_name,
                "input": input_name,
                "deleted": frame,
                "keys": left,
                "verified": True,
            }
        ),
        indent=2,
    )


# ---------------------------------------------------------------------------
# P-006 bulk_set_inputs, P-007 bulk_set_expressions
# ---------------------------------------------------------------------------


def _ops(ops) -> list[dict]:
    if not isinstance(ops, list) or not ops:
        raise InvalidAddress("ops must be a non-empty list of objects.")
    if len(ops) > _MAX_OPS:
        raise InvalidAddress(f"ops holds {len(ops)} entries; the limit is {_MAX_OPS}.")
    if not all(isinstance(o, dict) for o in ops):
        raise InvalidAddress("every op must be an object.")
    return ops


def _raw(value):
    if isinstance(value, bool):
        return str(int(value))
    return value if isinstance(value, str) else json.dumps(value)


def _validate_op(comp, op: dict, keys: tuple[str, ...]) -> tuple[object, str]:
    missing = [k for k in keys if k not in op]
    if missing:
        raise InvalidAddress(f"op is missing {missing}.")
    tool = find_tool(comp, str(op["tool"]))
    name = str(op["input"])
    require_input(tool, name)
    return tool, name


@mcp.tool
@safe_resolve_call
def cutmaster_fusion_bulk_set_inputs(
    ops: list[dict],
    stop_on_error: bool = False,
    comp_index: int = 1,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
    comp_name: str = "",
    scope: str = "item",
    effect_index: int = 0,
) -> str:
    """Set many Fusion inputs in one call, each one undo step and read back.

    ``ops`` is ``[{tool, input, value, time?}]`` (up to 200). With ``time`` the
    value is keyed at that comp frame (Number and Point inputs, spline attached as
    in ``cutmaster_fusion_add_keyframe``); without it a static write (an animated
    input is refused). Every op is validated first; a bad op is reported and the
    rest still run, unless ``stop_on_error`` is set (then nothing runs after a
    validation failure and the run stops at the first failed write). Render-script
    inputs follow the code-execution switch. Returns ``{applied, failed, results}``.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        ops: List of ``{tool, input, value, time}``.
        stop_on_error: Stop at the first failure.
        scope: item (default), page (Fusion page comp) or effect (with effect_index).
        comp_name: pick a comp by name, not comp_index.
    """
    ops = _ops(ops)
    _, project, _ = _boilerplate()
    _, comp = comp_target(
        project,
        track_type,
        track_index,
        item_index,
        comp_index,
        timeline_item_id,
        timeline,
        comp_name=comp_name,
        scope=scope,
        effect_index=effect_index,
    )
    results: list[dict] = [{} for _ in ops]
    plan: list[tuple[int, object, str]] = []
    for i, op in enumerate(ops):
        try:
            tool, name = _validate_op(comp, op, ("tool", "input", "value"))
            check_script_input(name)
            if "time" in op and op["time"] is not None:
                _frame(op["time"])
            plan.append((i, tool, name))
        except ResolveError as exc:
            results[i] = {"index": i, "ok": False, "error": str(exc), "code": exc.code}
    if stop_on_error and any(r for r in results):
        plan = []
    for i, tool, name in plan:
        op = ops[i]
        try:
            with undo_group(comp, "CutMaster bulk set input"):
                if op.get("time") is not None:
                    res = key_input(comp, tool, name, _frame(op["time"]), _raw(op["value"]))
                else:
                    res = write_input(tool, name, _raw(op["value"]))
            ok = res.get("verified") is True
            results[i] = {"index": i, "ok": ok, "readback": res.get("readback"), "result": res}
            if not ok and "warning" not in res:
                results[i]["error"] = "did not read back as written"
        except ResolveError as exc:
            results[i] = {"index": i, "ok": False, "error": str(exc), "code": exc.code}
        if stop_on_error and not results[i].get("ok"):
            break
    for i, r in enumerate(results):
        if not r:
            results[i] = {"index": i, "ok": False, "error": "not run", "skipped": True}
    applied = sum(1 for r in results if r.get("ok"))
    return json.dumps(
        _ser({"applied": applied, "failed": len(results) - applied, "results": results}),
        indent=2,
        default=repr,
    )


def _set_expression(tool, input_name: str, expression: str | None) -> dict:
    inp = _input_obj(tool, input_name)
    fn = getattr(inp, "SetExpression", None)
    if not callable(fn):
        raise ResolveError(
            f"Input '{input_name}' has no SetExpression on this build.",
            code="UNSUPPORTED",
            category="unsupported",
        )
    getter = getattr(inp, "GetExpression", None)

    def read():
        # "" stands for no expression: a None readback would count as no evidence
        return (getter() if callable(getter) else None) or ""

    res = confirm_write(lambda: fn(expression), read, expression or "", compare=lambda e, a: e == a)
    return {
        "tool": tool_name(tool),
        "input": input_name,
        "expression": res["readback"] or None,
        "verified": res["verified"],
        "deferred": res["deferred"],
        "cleared": expression is None,
    }


@mcp.tool
@safe_resolve_call
def cutmaster_fusion_bulk_set_expressions(
    ops: list[dict],
    comp_index: int = 1,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
    comp_name: str = "",
    scope: str = "item",
    effect_index: int = 0,
) -> str:
    """Set or clear Fusion expressions on inputs (Fusion Lua syntax), each read back.

    ``ops`` is ``[{tool, input, expression}]``: ``time`` is the current frame and
    other tools are named directly (``time * 0.01``, ``Transform1.Size * 2``). An
    ``expression`` of null clears it (``SetExpression(None)``); an empty string is
    refused, because it leaves an expression that gives 0. An expression is Lua
    that Fusion evaluates, so this is refused when ``CUTMASTER_DISABLE_CODE_EXECUTION``
    is set. Returns ``{applied, failed, results}``.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        ops: List of ``{tool, input, expression}``.
        scope: item (default), page (Fusion page comp) or effect (with effect_index).
        comp_name: pick a comp by name, not comp_index.
    """
    require_code_execution("cutmaster_fusion_bulk_set_expressions")
    ops = _ops(ops)
    _, project, _ = _boilerplate()
    _, comp = comp_target(
        project,
        track_type,
        track_index,
        item_index,
        comp_index,
        timeline_item_id,
        timeline,
        comp_name=comp_name,
        scope=scope,
        effect_index=effect_index,
    )
    results: list[dict] = []
    for i, op in enumerate(ops):
        try:
            tool, name = _validate_op(comp, op, ("tool", "input", "expression"))
            expr = op["expression"]
            if expr is not None and (not isinstance(expr, str) or not expr.strip()):
                raise InvalidAddress(
                    "expression must be a non-empty string, or null to clear (an empty string "
                    "leaves an expression that gives 0)."
                )
            with undo_group(comp, "CutMaster set expression"):
                res = _set_expression(tool, name, expr)
            results.append({"index": i, "ok": res["verified"] is True, **res})
        except ResolveError as exc:
            results.append({"index": i, "ok": False, "error": str(exc), "code": exc.code})
    applied = sum(1 for r in results if r["ok"])
    return json.dumps(
        _ser({"applied": applied, "failed": len(results) - applied, "results": results}),
        indent=2,
        default=repr,
    )


# ---------------------------------------------------------------------------
# P-008 disconnect
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_fusion_disconnect(
    tool_name: str,
    input_name: str,
    comp_index: int = 1,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
    comp_name: str = "",
    scope: str = "item",
    effect_index: int = 0,
) -> str:
    """Clear one Fusion input's connection, or remove its animation modifier.

    A tool link is cleared with ``ConnectInput(id, None)``; a spline, path or other
    modifier is removed with ``input.ConnectTo(None)`` (a plain write to an
    animated input changes nothing, so this is the way to make it static again).
    Reports ``removed: "connection" | "modifier" | null`` and reads back that the
    input has no connected output. One undo step.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        tool_name: Tool that owns the input.
        input_name: Input id.
        scope: item (default), page (Fusion page comp) or effect (with effect_index).
        comp_name: pick a comp by name, not comp_index.
    """
    _, project, _ = _boilerplate()
    _, comp = comp_target(
        project,
        track_type,
        track_index,
        item_index,
        comp_index,
        timeline_item_id,
        timeline,
        comp_name=comp_name,
        scope=scope,
        effect_index=effect_index,
    )
    tool = find_tool(comp, tool_name)
    inp = _input_obj(tool, input_name)
    owner = connected_tool(inp)
    if owner is None:
        return json.dumps(
            {"tool": tool_name, "input": input_name, "removed": None, "verified": True,
             "note": "The input had no connection."},
            indent=2,
        )  # fmt: skip
    kind = "modifier" if is_modifier_id(tool_id(owner)) else "connection"
    was = _name(owner)

    def write():
        if kind == "modifier":
            inp.ConnectTo(None)
        else:
            tool.ConnectInput(input_name, None)

    def read():
        return connected_tool(_input_obj(tool, input_name))

    with undo_group(comp, "CutMaster disconnect"):
        res = confirm_write(write, lambda: read() is None, True, compare=lambda e, a: a is True)
    if not res["verified"]:
        raise WriteNotApplied(f"'{tool_name}.{input_name}' is still connected to '{was}'.")
    return json.dumps(
        {"tool": tool_name, "input": input_name, "removed": kind, "was": was, "verified": True},
        indent=2,
    )


def _name(tool) -> str:
    return str(attrs_of(tool).get("TOOLS_Name") or tool_id(tool))


# ---------------------------------------------------------------------------
# P-009 get_inputs, P-010 get_outputs
# ---------------------------------------------------------------------------


def _connected_label(inp) -> str | None:
    fn = getattr(inp, "GetConnectedOutput", None)
    conn = fn() if callable(fn) else None
    if not conn:
        return None
    owner = connected_tool(inp)
    out_id = attrs_of(conn).get("OUTS_ID")
    base = _name(owner) if owner is not None else "?"
    return f"{base}.{out_id}" if out_id else base


@mcp.tool
@safe_resolve_call
def cutmaster_fusion_get_inputs(
    tool_name: str,
    cursor: str = "",
    limit: int = 100,
    comp_index: int = 1,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
    comp_name: str = "",
    scope: str = "item",
    effect_index: int = 0,
) -> str:
    """List a Fusion tool's inputs: ``{id, name, data_type, connected_to, animated, passive}``.

    ``passive`` marks NestControl group headers (their members follow them in the
    list). Paged: pass back ``next_cursor``.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        tool_name: Tool to list.
        cursor: ``next_cursor`` from a previous call.
        limit: Inputs per page (1..500).
        scope: item (default), page (Fusion page comp) or effect (with effect_index).
        comp_name: pick a comp by name, not comp_index.
    """
    if not 1 <= limit <= 500:
        raise InvalidAddress("limit must be 1..500.")
    start = _decode_cursor(cursor or None)
    _, project, _ = _boilerplate()
    _, comp = comp_target(
        project,
        track_type,
        track_index,
        item_index,
        comp_index,
        timeline_item_id,
        timeline,
        comp_name=comp_name,
        scope=scope,
        effect_index=effect_index,
    )
    tool = find_tool(comp, tool_name)
    ordered = list(inputs_of(tool).items())
    page = ordered[start : start + limit]
    rows = []
    for iid, inp in page:
        attrs = attrs_of(inp)
        owner = connected_tool(inp)
        passive = attrs.get("INPID_InputControl") == "NestControl" or bool(
            attrs.get("INPB_Passive")
        )
        rows.append(
            {
                "id": iid,
                "name": attrs.get("INPS_Name"),
                "data_type": attrs.get("INPS_DataType"),
                "connected_to": _connected_label(inp),
                "animated": (owner is not None and is_modifier_id(tool_id(owner)))
                or _has_expression(inp),
                "passive": passive,
            }
        )
    nxt = start + len(page)
    return json.dumps(
        {
            "tool": tool_name,
            "inputs": rows,
            "total": len(ordered),
            "next_cursor": _encode_cursor(nxt) if nxt < len(ordered) else None,
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_fusion_get_outputs(
    tool_name: str,
    comp_index: int = 1,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
    comp_name: str = "",
    scope: str = "item",
    effect_index: int = 0,
) -> str:
    """List a Fusion tool's outputs: ``{id, name, data_type, connected_inputs}``.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        tool_name: Tool to list.
        scope: item (default), page (Fusion page comp) or effect (with effect_index).
        comp_name: pick a comp by name, not comp_index.
    """
    _, project, _ = _boilerplate()
    _, comp = comp_target(
        project,
        track_type,
        track_index,
        item_index,
        comp_index,
        timeline_item_id,
        timeline,
        comp_name=comp_name,
        scope=scope,
        effect_index=effect_index,
    )
    tool = find_tool(comp, tool_name)
    rows = []
    for oid, out in outputs_of(tool).items():
        attrs = attrs_of(out)
        targets: list[str] = []
        fn = getattr(out, "GetConnectedInputs", None)
        raw = fn() if callable(fn) else None
        values = list(raw.values()) if isinstance(raw, dict) else list(raw or [])
        for inp in values:
            owner_fn = getattr(inp, "GetTool", None)
            owner = owner_fn() if callable(owner_fn) else None
            targets.append(
                f"{_name(owner) if owner is not None else '?'}.{attrs_of(inp).get('INPS_ID')}"
            )
        rows.append(
            {
                "id": oid,
                "name": attrs.get("OUTS_Name"),
                "data_type": attrs.get("OUTS_DataType"),
                "connected_inputs": targets,
            }
        )
    return json.dumps({"tool": tool_name, "outputs": rows}, indent=2)


# ---------------------------------------------------------------------------
# P-011 set_attrs
# ---------------------------------------------------------------------------

_ATTR_PREFIXES = ("COMPN_", "TOOLS_", "TOOLB_")


@mcp.tool
@safe_resolve_call
def cutmaster_fusion_set_attrs(
    attrs: dict,
    tool_name: str = "",
    comp_index: int = 1,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
    comp_name: str = "",
    scope: str = "item",
    effect_index: int = 0,
) -> str:
    """Set Fusion tool or composition attributes and read each back.

    With ``tool_name`` the attributes go to that tool, else to the comp. Only
    ``COMPN_``, ``TOOLS_`` and ``TOOLB_`` keys are accepted. The frame range is
    ``COMPN_RenderStart`` / ``COMPN_RenderEnd``. Fusion ignores an unknown key
    silently, so a key that does not read back is reported ``verified: false``. One undo step.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        attrs: ``{key: value}`` (e.g. ``{"COMPN_RenderEnd": 99}``).
        tool_name: Tool to change; empty means the composition.
        scope: item (default), page (Fusion page comp) or effect (with effect_index).
        comp_name: pick a comp by name, not comp_index.
    """
    if not isinstance(attrs, dict) or not attrs:
        raise InvalidAddress("attrs must be a non-empty object.")
    bad = [k for k in attrs if not str(k).startswith(_ATTR_PREFIXES)]
    if bad:
        raise InvalidAddress(
            f"Only COMPN_, TOOLS_ and TOOLB_ attributes are accepted; refused: {bad}."
        )
    _, project, _ = _boilerplate()
    _, comp = comp_target(
        project,
        track_type,
        track_index,
        item_index,
        comp_index,
        timeline_item_id,
        timeline,
        comp_name=comp_name,
        scope=scope,
        effect_index=effect_index,
    )
    target = find_tool(comp, tool_name) if tool_name else comp
    before = attrs_of(target)
    with undo_group(comp, "CutMaster set attrs"):
        target.SetAttrs(dict(attrs))
    results = {}
    for key, want in attrs.items():
        got = confirm_write(None, lambda k=key: attrs_of(target).get(k), want)
        results[key] = {
            "requested": want,
            "before": before.get(key),
            "readback": got["readback"],
            "verified": got["verified"],
        }
    return json.dumps(
        _ser(
            {
                "target": tool_name or "composition",
                "results": results,
                "verified": all(r["verified"] for r in results.values()),
            }
        ),
        indent=2,
    )


# ---------------------------------------------------------------------------
# P-012 copy_tool
# ---------------------------------------------------------------------------

_COPY_TYPES = ("Number", "Text", "FuID", "Point")


@mcp.tool
@safe_resolve_call
def cutmaster_fusion_copy_tool(
    tool_name: str,
    new_name: str = "",
    comp_index: int = 1,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
    comp_name: str = "",
    scope: str = "item",
    effect_index: int = 0,
) -> str:
    """Duplicate a Fusion tool with its settings, unconnected (one undo step).

    Adds a tool of the same id and loads the source's settings through a
    ``.setting`` file (``SaveSettings`` / ``LoadSettings``); links to other tools
    are not copied. Reads back every plain input (Number, Text, FuID, Point) of
    the copy against the source and lists any that differ in ``mismatches``.
    Fusion renames on a collision; the reply gives the final name.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        tool_name: Tool to copy.
        new_name: Name for the copy; empty lets Fusion pick.
        scope: item (default), page (Fusion page comp) or effect (with effect_index).
        comp_name: pick a comp by name, not comp_index.
    """
    _, project, _ = _boilerplate()
    _, comp = comp_target(
        project,
        track_type,
        track_index,
        item_index,
        comp_index,
        timeline_item_id,
        timeline,
        comp_name=comp_name,
        scope=scope,
        effect_index=effect_index,
    )
    src = find_tool(comp, tool_name)
    reg = tool_id(src)
    safe_dir, _ = resolve_safe_dir_ex(tempfile.gettempdir())
    fd, path = tempfile.mkstemp(prefix="cm_copy_", suffix=".setting", dir=safe_dir)
    os.close(fd)
    try:
        with undo_group(comp, "CutMaster copy tool"):
            if not src.SaveSettings(path) or os.path.getsize(path) == 0:
                raise WriteNotApplied(f"SaveSettings wrote nothing for '{tool_name}'.")
            added = add_tool_to_comp(comp, reg, new_name)
            new = find_tool(comp, added["tool"])
            loaded = new.LoadSettings(path)
            # keep the name Fusion gave the copy, whatever the loaded file says
            if _name(new) != added["tool"]:
                new.SetAttrs({"TOOLB_NameSet": True, "TOOLS_Name": added["tool"]})
    finally:
        with contextlib.suppress(OSError):
            os.unlink(path)
    if not loaded:
        raise WriteNotApplied(f"LoadSettings did not load into '{added['tool']}'.")
    mismatches = []
    for iid, inp in inputs_of(src).items():
        attrs = attrs_of(inp)
        if (
            attrs.get("INPS_DataType") not in _COPY_TYPES
            or attrs.get("INPID_InputControl") == "NestControl"
        ):
            continue
        want = input_value(src, iid)
        got = confirm_write(None, lambda i=iid: input_value(new, i), want)
        if got["verified"] is not True and not (want is None and got["readback"] is None):
            mismatches.append({"input": iid, "source": want, "copy": got["readback"]})
    return json.dumps(
        _ser(
            {
                "source": tool_name,
                "copy": _name(new),
                "id": reg,
                "verified": not mismatches,
                "mismatches": mismatches,
            }
        ),
        indent=2,
    )


# ---------------------------------------------------------------------------
# P-013 add_mask
# ---------------------------------------------------------------------------

_MASKS = {"rectangle": "RectangleMask", "rect": "RectangleMask", "ellipse": "EllipseMask"}


@mcp.tool
@safe_resolve_call
def cutmaster_fusion_add_mask(
    target_tool: str,
    shape: str = "rectangle",
    center: str = "[0.5, 0.5]",
    width: float = 0.5,
    height: float = 0.5,
    soft_edge: float = 0.0,
    invert: bool = False,
    name: str = "",
    comp_index: int = 1,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
    comp_name: str = "",
    scope: str = "item",
    effect_index: int = 0,
) -> str:
    """Add a Rectangle or Ellipse mask and wire it to a tool's ``EffectMask`` (one undo step).

    Coordinates are normalised ((0, 0) bottom-left, (1, 1) top-right). The mask is
    added unconnected, its values are written (never under a lock), then it is
    connected by passing the mask tool (its output is ``Mask``, so ``mask.Output``
    is None). Every value and the connection are read back.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        target_tool: Tool whose ``EffectMask`` receives the mask.
        shape: ``rectangle`` or ``ellipse``.
        center: ``[x, y]``.
        width: Normalised width.
        height: Normalised height.
        soft_edge: 0 to 0.2.
        invert: Invert the mask.
        name: Name for the mask tool.
        scope: item (default), page (Fusion page comp) or effect (with effect_index).
        comp_name: pick a comp by name, not comp_index.
    """
    kind = _MASKS.get((shape or "").strip().lower())
    if kind is None:
        raise InvalidAddress(f"shape '{shape}' is not 'rectangle' or 'ellipse'.")
    _, project, _ = _boilerplate()
    _, comp = comp_target(
        project,
        track_type,
        track_index,
        item_index,
        comp_index,
        timeline_item_id,
        timeline,
        comp_name=comp_name,
        scope=scope,
        effect_index=effect_index,
    )
    target = find_tool(comp, target_tool)
    require_input(target, "EffectMask")
    writes = (
        ("Center", center),
        ("Width", str(width)),
        ("Height", str(height)),
        ("SoftEdge", str(soft_edge)),
        ("Invert", "1" if invert else "0"),
    )
    with undo_group(comp, "CutMaster add mask"):
        added = add_tool_to_comp(comp, kind, name)
        mask = find_tool(comp, added["tool"])
        values = [write_input(mask, key, raw) for key, raw in writes]
        link = connect_tools(comp, added["tool"], target_tool, "EffectMask")
    bad = [v["input"] for v in values if v["verified"] is not True]
    return json.dumps(
        _ser(
            {
                "mask": added["tool"],
                "id": kind,
                "target": f"{target_tool}.EffectMask",
                "values": {v["input"]: v["readback"] for v in values},
                "connected": link["verified"],
                "verified": not bad and link["verified"],
                "unverified": bad,
            }
        ),
        indent=2,
    )
