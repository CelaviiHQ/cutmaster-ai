"""Fusion comp introspection — pre-flight inspection of comps before mutation.

Pure-read wrappers around ``Comp.GetToolList()`` / ``Tool.GetAttrs()`` /
``Tool.GetInputList()`` so a vfx agent can probe a Fusion comp's structure
*before* calling any of the mutating fusion tools. Two flavours:

- ``cutmaster_fusion_boundary_report`` — terse summary: tool count, input
  tools, output tool, sources, named tools, render range. Use this first.
- ``cutmaster_fusion_probe_comp`` — full graph snapshot with pagination
  cursor for deep comps. Use this when the boundary report flags something
  worth investigating.

Two-helpers (``list_animated_inputs``, ``check_render_safe``) layer on top
of those for common questions.

Verified live on Resolve 21.0.0b.20 — see ``api_verification.md``.
"""

from __future__ import annotations

import base64
import json

from ..config import mcp
from ..errors import safe_resolve_call
from ..resolve import _boilerplate
from .fusion import (
    attrs_of,
    comp_target,
    connected_tool,
    inputs_of,
    render_safety,
    tool_id,
    tool_name,
    tool_summary,
    tools_iter,
)

#: Ids of the modifier and spline tools (FusionToolReference.md, Modifiers). A trailing
#: ``*`` is a prefix (``Perturb*``, ``Publish*``, ``Switch*``).
MODIFIER_IDS: frozenset[str] = frozenset(
    {
        "NURBSpline", "KD_NumberBeat", "BezierSpline", "BSplinePath", "Calculation",
        "StyledTextCLS", "KD_NumberColorSwitchboard", "CompName", "CoordTransform3D",
        "CubicSpline", "CustomPoly", "Expression", "FairlightAnimator", "StyledTextFollower",
        "KD_TextFormula", "KD_TextFromFile", "GradientFromImage", "GradientColorModifier",
        "KD_TextJuggle", "KeyStretcherMod", "LUTLookup", "MIDI", "NaturalCubicSpline", "Offset", "PolyPath",
        "Probe", "KD_NumberRandom", "ResolveParameter", "Shake", "TextScramble", "TextTimer",
        "TimeCode", "TrackerModifier", "Vector", "KD_TextWrite", "XYPath",
    }
)  # fmt: skip
_MODIFIER_PREFIXES = ("Perturb", "Publish", "Switch")
_SPLINE_IDS = frozenset({"BezierSpline", "NURBSpline", "CubicSpline", "NaturalCubicSpline"})
_IMAGE_TYPES = frozenset({"Image", "Mask"})


def is_modifier_id(reg_id: str) -> bool:
    return reg_id in MODIFIER_IDS or reg_id.startswith(_MODIFIER_PREFIXES)


def _encode_cursor(index: int) -> str:
    return base64.urlsafe_b64encode(f"i:{index}".encode()).decode()


def _decode_cursor(cursor: str | None) -> int:
    if not cursor:
        return 0
    try:
        raw = base64.urlsafe_b64decode(cursor.encode()).decode()
    except Exception as exc:
        raise ValueError(f"Invalid cursor: {exc}") from None
    if not raw.startswith("i:"):
        raise ValueError("Invalid cursor format.")
    return int(raw[2:])


@mcp.tool
@safe_resolve_call
def cutmaster_fusion_boundary_report(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    comp_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
    comp_name: str = "",
    scope: str = "item",
    effect_index: int = 0,
) -> str:
    """Summarise a Fusion comp before any mutation.

    Returns counts + sources + the output tool name + render range. Useful
    as a pre-flight check before `cutmaster_fusion_add_tool` or
    `cutmaster_fusion_render` so the agent can spot "this comp has 3
    MediaOuts, my AddTool will go nowhere" before making a mess.

    Args:
        track_type: ``video`` (typical) / ``audio`` / ``subtitle``.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        comp_index: 1-based comp index (most items have 1).
        scope: item (default), page (Fusion page comp) or effect (with effect_index).
        comp_name: pick a comp by name, not comp_index.
    """
    _, project, _ = _boilerplate()
    item, comp = comp_target(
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

    tools = list(tools_iter(comp))
    summaries = [tool_summary(t) for t in tools]
    inputs = [s["name"] for s in summaries if s["is_input"]]
    outputs = [s["name"] for s in summaries if s["is_output"]]
    attrs = attrs_of(comp)

    return json.dumps(
        {
            "item": item.GetName(),
            "comp_index": comp_index,
            "tool_count": len(tools),
            "input_tools": inputs,
            "output_tools": outputs,
            "render_start": attrs.get("COMPN_RenderStart"),
            "render_end": attrs.get("COMPN_RenderEnd"),
            "global_start": attrs.get("COMPN_GlobalStart"),
            "global_end": attrs.get("COMPN_GlobalEnd"),
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_fusion_probe_comp(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    comp_index: int = 1,
    cursor: str = "",
    limit: int = 100,
    timeline_item_id: str = "",
    timeline: str = "",
    comp_name: str = "",
    scope: str = "item",
    effect_index: int = 0,
) -> str:
    """Walk every tool in a Fusion comp; paginated for deep graphs.

    Returns each tool's name, id, and input ids (values aren't expanded to keep
    the payload small). Pass back the ``next_cursor`` field in subsequent calls
    to continue.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        track_type / track_index / item_index / comp_index: target comp.
        cursor: opaque cursor from a prior call. Empty for first page.
        limit: max tools per page (1..500, default 100). Use larger pages
            for fast surveys, smaller for memory-conscious clients.
        scope: item (default), page (Fusion page comp) or effect (with effect_index).
        comp_name: pick a comp by name, not comp_index.
    """
    if not (1 <= limit <= 500):
        raise ValueError("limit must be 1..500.")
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

    tools = list(tools_iter(comp))
    page = tools[start : start + limit]
    next_idx = start + len(page)
    next_cursor = _encode_cursor(next_idx) if next_idx < len(tools) else None

    entries = []
    for t in page:
        info = tool_summary(t)
        info["inputs"] = list(inputs_of(t))
        entries.append(info)

    return json.dumps(
        {
            "page": entries,
            "page_size": len(page),
            "total": len(tools),
            "next_cursor": next_cursor,
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_fusion_list_animated_inputs(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    comp_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
    comp_name: str = "",
    scope: str = "item",
    effect_index: int = 0,
) -> str:
    """List inputs driven by a spline, modifier or expression.

    An input counts when its connected output belongs to a modifier tool
    (BezierSpline, Path, Expression, ...), when it has an expression, or when it
    is not an image or mask input but has a connected output. A plain image link
    such as ``Blur.Input`` fed by ``MediaIn`` is not animation. Spline-driven
    inputs also list their ``keyframes``.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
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

    animated: list[dict] = []
    for tool in tools_iter(comp):
        name = tool_name(tool)
        for iid, inp in inputs_of(tool).items():
            attrs = attrs_of(inp)
            if attrs.get("INPID_InputControl") == "NestControl" or attrs.get("INPB_Passive"):
                continue
            getexpr = getattr(inp, "GetExpression", None)
            try:
                expr = getexpr() if callable(getexpr) else ""
            except Exception:
                expr = ""
            owner = connected_tool(inp)
            owner_id = tool_id(owner) if owner is not None else ""
            driven = (
                owner is not None
                and (is_modifier_id(owner_id) or attrs.get("INPS_DataType") not in _IMAGE_TYPES)
            )  # fmt: skip
            if not (expr or driven):
                continue
            entry = {
                "tool": name,
                "input": iid,
                "expression": expr or None,
                "connected": owner is not None,
                "modifier": owner_id or None,
            }
            if owner is not None and owner_id in _SPLINE_IDS:
                getkeys = getattr(owner, "GetKeyFrames", None)
                try:
                    entry["keyframes"] = getkeys() if callable(getkeys) else None
                except Exception:
                    entry["keyframes"] = None
            animated.append(entry)

    return json.dumps({"animated_inputs": animated, "count": len(animated)}, default=str, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_fusion_check_render_safe(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    comp_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
    comp_name: str = "",
    scope: str = "item",
    effect_index: int = 0,
) -> str:
    """Boolean check + reasons: is this comp safe to render right now?

    Returns ``{"safe": bool, "reasons": [...], "tool_count": n}``. Walks upstream
    from every output tool (``MediaOut`` / ``Saver``) through connected inputs to
    a source. Reasons are given when:

    - the comp has no tools, no source tools or no output tools;
    - an output tool has no connected path from a source;
    - the item is a media clip and an output does not descend from ``MediaIn``
      (a ``Background`` or ``TextPlus`` root alone does not make it render).

    A title or generator comp has no ``MediaIn``; ``TextPlus`` or ``Background``
    counts as its source. This is structural only: an invalid value (misspelled
    FuID, missing font) still renders nothing, so confirm with a captured frame.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        scope: item (default), page (Fusion page comp) or effect (with effect_index).
        comp_name: pick a comp by name, not comp_index.
    """
    _, project, _ = _boilerplate()
    item, comp = comp_target(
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
    return json.dumps(render_safety(comp, item), indent=2)
