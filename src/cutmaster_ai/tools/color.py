"""Color grading tools — nodes, CDL, LUTs, grades, stills, and node graph.

Build floors measured or documented for 21.2.1 (see ``ledger/floors.py``):
``Graph.SetNodeLabel`` / ``GetNodeColor`` 21.1.2, ``TimelineItem.GetCDL`` and
``Graph.GetNodeEnabled`` 21.2.  ``Graph.AddNode``, ``Graph.SetNodeKeyOutputGain``
and ``Timeline.ApplyGradeFromDRX`` exist on no build.  After a successful
``Graph.ApplyGradeFromDRX`` the Graph it was called on is invalid: every helper here
that applies a grade and then reads a graph fetches the graph again (``apply_grade_checked``).

Plain functions (importable by ``workflows/grade.py``, ``tools/graph.py`` and other lanes):
``resolve_graph``, ``get_item``, ``pick_gradeable_item``, ``read_graph_nodes``,
``graph_fingerprint``, ``set_cdl_checked``, ``apply_grade_checked``, ``reset_graph_checked``,
``copy_grades_checked``, ``api_constant``.
"""

import datetime
import json
import math
import os
import xml.etree.ElementTree as ET

from .. import addressing, context
from ..compat import get_setting
from ..config import mcp
from ..errors import (
    AddressNotFound,
    ConfirmationRequired,
    InvalidAddress,
    ResolveError,
    ResolveVersionTooOld,
    WriteNotApplied,
    _requires_method,
    api_has,
    parse_build,
    safe_resolve_call,
)
from ..resolve import _boilerplate, known_build_string
from ..safety.destructive import register_destructive
from ..utils.paths import confine_output_path
from .gallery import locate_stills
from .lut_files import parse_lut
from .lut_registry import master_lut_dir, require_lut_applied, set_lut_staged

_CLIP_LEVEL_NOTE = (
    "clip_level is ignored: it was passed to GetNodeGraph as a bool, which Resolve "
    "reads as an invalid layer index. Use layer_index (1-based) or timeline_graph."
)
_CDL_TOLERANCE = 1e-3
_CACHE_CONSTANTS = ("CACHE_AUTO_ENABLED", "CACHE_DISABLED", "CACHE_ENABLED")
_CACHE_ALIASES = {
    "none": "CACHE_DISABLED",
    "disabled": "CACHE_DISABLED",
    "smart": "CACHE_AUTO_ENABLED",
    "auto": "CACHE_AUTO_ENABLED",
    "on": "CACHE_ENABLED",
    "enabled": "CACHE_ENABLED",
}
_KEYFRAME_MODES = {
    "all": "KEYFRAME_MODE_ALL",
    "color": "KEYFRAME_MODE_COLOR",
    "sizing": "KEYFRAME_MODE_SIZING",
}

# Seed entry (safety/destructive.py) says snapshot "timeline"; the lane asks for one project
# snapshot per call.  The registry only grows stricter, so this tightens it.
register_destructive(
    "copy_grades", rating="high", snapshot="project", confirm=True, trap="TimelineItem.CopyGrades"
)
register_destructive(
    "copy_grade_to_all",
    rating="high",
    snapshot="project",
    confirm=True,
    trap="TimelineItem.CopyGrades",
)
# These apply on a new grade version (the original stays in restore_version), so no project
# snapshot is asked for.
register_destructive("apply_auto_color", rating="medium")
register_destructive("apply_arri_cdl_lut", rating="medium")
register_destructive("clear_auto_color", rating="medium")


# ---------------------------------------------------------------------------
# Shared helpers (plain functions)
# ---------------------------------------------------------------------------


def _build() -> str:
    return known_build_string() or "unknown"


def _unsupported(message: str, remediation: str = "") -> ResolveError:
    return ResolveError(
        message, code="NOT_SUPPORTED_BY_API", category="unsupported", remediation=remediation
    )


def api_constant(resolve, name: str, project=None):
    """A ``resolve.<NAME>`` constant, fetching the timeline first.

    Some constants (``CACHE_*``, ``EXPORT_LUT_*``) read ``None`` until a timeline or
    media pool object has been fetched.  Test ``is None`` on the result, never truthiness:
    0 is a valid value (``CACHE_DISABLED``).
    """
    value = getattr(resolve, name, None)
    if value is None and project is not None:
        project.GetCurrentTimeline()
        value = getattr(resolve, name, None)
    return value


def _node_stack_layers(project) -> int:
    try:
        return max(1, int(get_setting(project, "nodeStackLayers") or 1))
    except (TypeError, ValueError):
        return 1


def get_item(project, track_type="video", track_index=1, item_index=1, timeline_item_id=""):
    """``(timeline, item)`` by unique id (wins when given) or ``(track, index)``.

    Item indexes shift on 21.1+ (transitions are listed); the id does not.
    """
    tl = project.GetCurrentTimeline()
    if not tl:
        raise AddressNotFound("No current timeline.", unresolved=["current timeline"])
    if timeline_item_id:
        return tl, addressing.resolve_item(tl, timeline_item_id)
    return tl, addressing.resolve_item(tl, (track_type, track_index, item_index))


def is_gradeable(item, track_type=None) -> bool:
    """True for a clip with a node graph; titles, generators and transitions have none."""
    return addressing.classify_item(item, track_type=track_type) == "clip"


def pick_gradeable_item(project, track_type="video", track_index=1, item_index=1, item_id=""):
    """``(timeline, item, note)``: the addressed item, or the first gradeable one by default.

    An explicit id or an index other than the default (1) naming a title, generator or
    transition is an error that names the item type.  The default (index 1) falls through to
    the first gradeable item on the track and the note says which one was used.
    """
    tl, item = get_item(project, track_type, track_index, item_index, item_id)
    if is_gradeable(item, track_type):
        return tl, item, None
    kind = addressing.classify_item(item, track_type=track_type)
    if item_id or item_index != 1:
        raise InvalidAddress(
            f"The item is a {kind}; it has no node graph. Address a clip (video with media)."
        )
    for pos, other in enumerate(tl.GetItemListInTrack(track_type, track_index) or [], 1):
        if is_gradeable(other, track_type):
            name = other.GetName() if api_has(other, "GetName") else ""
            return (
                tl,
                other,
                f"item 1 is a {kind}; used the first gradeable item (index {pos}: {name})",
            )
    raise InvalidAddress(f"No gradeable clip on {track_type} track {track_index}.")


def resolve_graph(project, item=None, timeline_graph=False, layer_index=1):
    """A fresh Graph: the timeline's, or the item's graph for a 1-based node-stack layer.

    ``GetNodeGraph`` takes a layer index (``1 <= layer <= nodeStackLayers``); a bool or 0
    makes it return False.  The Graph is never cached: it is invalid after a DRX apply.
    """
    if timeline_graph:
        tl = project.GetCurrentTimeline()
        graph = tl.GetNodeGraph() if tl else None
        if not graph:
            raise ResolveError(
                "Resolve returned no timeline node graph.",
                code="NO_NODE_GRAPH",
                category="not_applied",
            )
        return graph
    if item is None:
        raise InvalidAddress("an item is required unless timeline_graph is set")
    layers = _node_stack_layers(project)
    if isinstance(layer_index, bool) or not isinstance(layer_index, int):
        raise InvalidAddress("layer_index must be an integer (1-based)")
    if not 1 <= layer_index <= layers:
        raise InvalidAddress(f"layer_index {layer_index} is outside 1..{layers} (nodeStackLayers)")
    graph = item.GetNodeGraph(layer_index)
    if graph:
        return graph
    kind = addressing.classify_item(item)
    if kind != "clip":
        raise ResolveError(
            f"The item is a {kind}; it has no node graph.",
            code="NO_NODE_GRAPH",
            category="bad_address",
        )
    raise ResolveError(
        f"GetNodeGraph({layer_index}) returned nothing for this clip.",
        code="NO_NODE_GRAPH",
        category="not_applied",
    )


def _graph_target(
    project,
    track_type,
    track_index,
    item_index,
    timeline_item_id,
    layer_index,
    timeline_graph,
    clip_level=None,
):
    """``(graph, item, notes)`` for the node tools."""
    notes = [_CLIP_LEVEL_NOTE] if clip_level is not None else []
    if timeline_graph:
        return resolve_graph(project, None, True), None, notes
    _, item, note = pick_gradeable_item(
        project, track_type, track_index, item_index, timeline_item_id
    )
    if note:
        notes.append(note)
    return resolve_graph(project, item, False, layer_index), item, notes


def _node_count(graph) -> int:
    return int(graph.GetNumNodes() or 0)


def _check_node(graph, node_index) -> int:
    count = _node_count(graph)
    if isinstance(node_index, bool) or not isinstance(node_index, int):
        raise InvalidAddress("node_index must be an integer (1-based)")
    if not 1 <= node_index <= count:
        raise InvalidAddress(f"node_index {node_index} is outside 1..{count}")
    return count


def _cache_names(resolve, project=None) -> dict:
    """``{value: CONSTANT_NAME}`` for the live ``CACHE_*`` constants (those that resolve)."""
    out = {}
    for name in _CACHE_CONSTANTS:
        value = api_constant(resolve, name, project)
        if value is not None:
            out[value] = name
    return out


def read_graph_nodes(graph, resolve=None, project=None, include_tools=False) -> dict:
    """Node records for a graph: ``{num_nodes, nodes, notes}``.

    Each node has ``index``, ``label``, ``lut``, ``cache_mode`` (live constant name when
    ``resolve`` is given) and, where the build has them, ``enabled`` (21.2+) and ``color``
    (21.1.2+).  A field a build lacks is left out and named in ``notes``; nothing is
    defaulted.  ``GetToolsInNode`` is opt-in and under-reports OFX-only nodes, so neither it
    nor ``GetNumNodes`` is a node-existence test.
    """
    count = _node_count(graph)
    has_enabled = api_has(graph, "GetNodeEnabled")
    has_color = api_has(graph, "GetNodeColor")
    has_label = api_has(graph, "GetNodeLabel")
    has_lut = api_has(graph, "GetLUT")
    has_cache = api_has(graph, "GetNodeCacheMode")
    names = _cache_names(resolve, project) if resolve is not None and has_cache else {}
    notes = []
    if not has_enabled:
        notes.append("enabled: unavailable (needs 21.2)")
    if not has_color:
        notes.append("color: unavailable (needs 21.1.2)")
    nodes = []
    for i in range(1, count + 1):
        node = {"index": i}
        if has_label:
            node["label"] = graph.GetNodeLabel(i)
        if has_enabled:
            node["enabled"] = graph.GetNodeEnabled(i)
        if has_color:
            node["color"] = graph.GetNodeColor(i)
        if has_lut:
            node["lut"] = graph.GetLUT(i) or ""
        if has_cache:
            raw = graph.GetNodeCacheMode(i)
            node["cache_mode"] = names.get(raw, raw)
        if include_tools:
            node["tools"] = graph.GetToolsInNode(i) or []
        nodes.append(node)
    return {"num_nodes": count, "nodes": nodes, "notes": notes}


def graph_fingerprint(graph) -> dict | None:
    """Node count, labels and LUT per node: enough to see that a grade apply changed a graph."""
    if not graph:
        return None
    count = _node_count(graph)
    return {
        "num_nodes": count,
        "labels": [graph.GetNodeLabel(i) for i in range(1, count + 1)],
        "luts": [graph.GetLUT(i) or "" for i in range(1, count + 1)],
    }


# ---------------------------------------------------------------------------
# CDL (ASC Color Decision List)
# ---------------------------------------------------------------------------


def _triple(raw) -> list[float]:
    """Three floats from ``'r g b'``, a 3-sequence or an ``{r, g, b}`` dict."""
    if isinstance(raw, str):
        parts = raw.split()
    elif isinstance(raw, dict):
        low = {str(k).lower(): v for k, v in raw.items()}
        parts = [low.get("r"), low.get("g"), low.get("b")]
    else:
        parts = list(raw)
    if len(parts) != 3:
        raise InvalidAddress(f"expected three values, got {raw!r}")
    out = []
    for p in parts:
        if isinstance(p, bool):
            raise InvalidAddress(f"not a number: {p!r}")
        value = float(p)
        if not math.isfinite(value):
            raise InvalidAddress(f"not a finite number: {p!r}")
        out.append(value)
    return out


def parse_cdl(raw) -> dict | None:
    """Normalise a ``GetCDL`` result to ``{node_index, slope, offset, power, saturation}``."""
    if not raw or not isinstance(raw, dict):
        return None
    low = {str(k).lower(): v for k, v in raw.items()}
    try:
        out = {
            "slope": _triple(low["slope"]),
            "offset": _triple(low["offset"]),
            "power": _triple(low["power"]),
            "saturation": float(low["saturation"]),
        }
    except (KeyError, TypeError, ValueError, InvalidAddress):
        return None
    if "nodeindex" in low:
        out = {"node_index": int(float(low["nodeindex"])), **out}
    return out


def _cdl_close(a: dict, b: dict) -> bool:
    for key in ("slope", "offset", "power"):
        if any(abs(x - y) > _CDL_TOLERANCE for x, y in zip(a[key], b[key], strict=True)):
            return False
    return abs(a["saturation"] - b["saturation"]) <= _CDL_TOLERANCE


def set_cdl_checked(item, node_index, slope, offset, power, saturation=1.0) -> dict:
    """Write a CDL to one node, check it and say why a refusal happened.

    ``slope`` / ``offset`` / ``power`` are three floats each (slope and power >= 0).  Keys are
    PascalCase (anything else is dropped by Resolve).  The node index is checked against the
    graph's ``GetNumNodes()``.  Returns ``{requested, applied, verified, readback, diagnosis}``:
    ``verified`` comes from ``GetCDL`` (21.2+, compared within 1e-3 because it is the
    "ASC CDL equivalent of the primaries") and is None on earlier builds.
    """
    sop = {"Slope": _triple(slope), "Offset": _triple(offset), "Power": _triple(power)}
    if any(v < 0 for v in sop["Slope"]) or any(v < 0 for v in sop["Power"]):
        raise InvalidAddress("slope and power must be >= 0")
    sat = float(saturation)
    if not math.isfinite(sat) or sat < 0:
        raise InvalidAddress("saturation must be a finite number >= 0")
    graph = item.GetNodeGraph(1)
    if not graph:
        raise ResolveError(
            f"The item is a {addressing.classify_item(item)}; it has no node graph.",
            code="NO_NODE_GRAPH",
            category="bad_address",
        )
    count = _check_node(graph, node_index)
    requested = {
        "node_index": node_index,
        "slope": sop["Slope"],
        "offset": sop["Offset"],
        "power": sop["Power"],
        "saturation": sat,
    }

    def payload(index):
        return {
            "NodeIndex": index,
            **{k: " ".join(str(x) for x in v) for k, v in sop.items()},
            "Saturation": str(sat),
        }

    # The stub types NodeIndex as int; the form this tool has always sent is a string.
    # Keep whichever Resolve accepts.
    ok = bool(item.SetCDL(payload(str(node_index))))
    form = "str"
    if not ok:
        ok = bool(item.SetCDL(payload(node_index)))
        form = "int"
    result: dict = {
        "requested": requested,
        "applied": ok,
        "verified": None,
        "readback": None,
        "node_index_form": form if ok else None,
        "diagnosis": None,
    }
    if not ok:
        kind = addressing.classify_item(item)
        reasons = []
        if kind != "clip":
            reasons.append(f"the item is a {kind}")
        reasons.append(f"node_index {node_index} (graph has {count} nodes)")
        reasons.append("the clip's current version may be locked")
        result["diagnosis"] = "SetCDL returned False: check " + "; ".join(reasons)
        return result
    if api_has(item, "GetCDL"):
        read = parse_cdl(item.GetCDL(node_index))
        result["readback"] = read
        if read is not None:
            result["verified"] = _cdl_close(read, {**requested})
    return result


@mcp.tool
@safe_resolve_call
def cutmaster_get_cdl(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    node_index: int = 1,
    timeline_item_id: str = "",
) -> str:
    """Get the CDL values of a node on a timeline item (Resolve 21.2 or newer).

    Returns ``{node_index, slope, offset, power, saturation}`` with the three colour
    values as [r, g, b] floats. The value is Resolve's "ASC CDL equivalent of the
    primaries of the node", so it may not equal what ``cutmaster_set_cdl`` wrote exactly.
    Before 21.2 a CDL can be written but not read.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        node_index: 1-based node index.
        timeline_item_id: Unique id of the item (wins over the track/index).
    """
    _, project, _ = _boilerplate()
    _, item, _ = pick_gradeable_item(project, track_type, track_index, item_index, timeline_item_id)
    if not api_has(item, "GetCDL"):
        raise ResolveVersionTooOld(
            f"CDL is write-only before 21.2: TimelineItem.GetCDL needs Resolve 21.2 or newer; "
            f"this is {_build()}.",
            build=_build(),
            floor="21.2",
            remediation="Read the grade back from an exported frame, or decode a DRX.",
        )
    _check_node(resolve_graph(project, item, False, 1), node_index)
    raw = item.GetCDL(node_index)
    parsed = parse_cdl(raw)
    if parsed is None:
        raise ResolveError(
            f"GetCDL({node_index}) returned nothing readable: {raw!r}",
            code="CDL_UNREADABLE",
            category="not_applied",
        )
    parsed["node_index"] = node_index
    return json.dumps(parsed, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_set_cdl(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    slope_r: float = 1.0,
    slope_g: float = 1.0,
    slope_b: float = 1.0,
    offset_r: float = 0.0,
    offset_g: float = 0.0,
    offset_b: float = 0.0,
    power_r: float = 1.0,
    power_g: float = 1.0,
    power_b: float = 1.0,
    saturation: float = 1.0,
    node_index: int = 1,
    timeline_item_id: str = "",
) -> str:
    """Set CDL values on a node of a timeline item and read them back where possible.

    Returns ``{requested, applied, verified, readback, diagnosis}``. ``verified`` is
    filled on Resolve 21.2+ (via GetCDL, within 1e-3) and null on earlier builds.
    Known report (issue 437): on Studio 21.2.1.7 a SetCDL grade was missing from single
    exported frames while it held on all frames of ProRes renders on 19.1.3.7, so check
    the grade on a rendered frame when it matters.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        slope_r/g/b: Slope (gain) for each channel.
        offset_r/g/b: Offset for each channel.
        power_r/g/b: Power (gamma) for each channel.
        saturation: Global saturation.
        node_index: 1-based node index.
        timeline_item_id: Unique id of the item (wins over the track/index).
    """
    _, project, _ = _boilerplate()
    _, item, _ = pick_gradeable_item(project, track_type, track_index, item_index, timeline_item_id)
    result = set_cdl_checked(
        item,
        node_index,
        (slope_r, slope_g, slope_b),
        (offset_r, offset_g, offset_b),
        (power_r, power_g, power_b),
        saturation,
    )
    if not result["applied"]:
        raise WriteNotApplied(result["diagnosis"])
    return json.dumps(result, indent=2)


# ---------------------------------------------------------------------------
# Node graph
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_get_node_graph(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    clip_level: bool | None = None,
    layer_index: int = 1,
    timeline_graph: bool = False,
    timeline_item_id: str = "",
    include_tools: bool = False,
    allow_tools_on_old_builds: bool = False,
) -> str:
    """Get the node graph of a timeline item (or of the timeline).

    Each node reports index, label, LUT and cache mode, plus ``enabled`` (Resolve 21.2+)
    and ``color`` (21.1.2+) where the build has them. ``GetNumNodes`` and ``GetToolsInNode``
    under-report nodes that hold only an OFX plugin, so neither proves a node exists.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        layer_index: 1-based node-stack layer (1..nodeStackLayers).
        timeline_graph: Read the timeline's graph instead of an item's.
        timeline_item_id: Unique id of the item (wins over the track/index).
        include_tools: Also list the tools in each node (crashed Resolve 19.1.3 on some graphs).
        allow_tools_on_old_builds: Allow include_tools below Resolve 21.
        clip_level: Deprecated, ignored (it was passed to GetNodeGraph as a bool).
    """
    resolve, project, _ = _boilerplate()
    if include_tools and not allow_tools_on_old_builds and parse_build(_build())[0] < 21:
        raise _unsupported(
            f"GetToolsInNode crashed Resolve 19.1.3 on some graphs; refused on build {_build()}.",
            "Pass allow_tools_on_old_builds=True to try it anyway.",
        )
    graph, _, notes = _graph_target(
        project,
        track_type,
        track_index,
        item_index,
        timeline_item_id,
        layer_index,
        timeline_graph,
        clip_level,
    )
    data = read_graph_nodes(graph, resolve, project, include_tools)
    data["notes"] = notes + data["notes"]
    return json.dumps(data, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_add_node(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    clip_level: bool | None = None,
    layer_index: int = 1,
    timeline_graph: bool = False,
    timeline_item_id: str = "",
) -> str:
    """Not supported: no Resolve build creates nodes through the scripting API.

    ``Graph.AddNode`` is absent on 21.0 and in the 21.2.1 API. This tool stays one
    release and raises that error (deprecated, to be removed). Use
    ``cutmaster_apply_grade_from_drx`` with a node-structure .drx, or
    ``cutmaster_setup_log_grade`` for the six-node log tree.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
    """
    resolve, project, _ = _boilerplate()
    graph, _, _ = _graph_target(
        project,
        track_type,
        track_index,
        item_index,
        timeline_item_id,
        layer_index,
        timeline_graph,
        clip_level,
    )
    present = api_has(graph, "AddNode")
    raise _unsupported(
        f"Graph.AddNode {'appeared on' if present else 'does not exist on'} build {_build()}"
        + ("; its behaviour is unverified and this tool does not call it." if present else "."),
        "Use cutmaster_apply_grade_from_drx with a node-structure .drx, or cutmaster_setup_log_grade.",
    )


@mcp.tool
@safe_resolve_call
def cutmaster_set_node_label(
    node_index: int,
    label: str,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    clip_level: bool | None = None,
    layer_index: int = 1,
    timeline_graph: bool = False,
    timeline_item_id: str = "",
) -> str:
    """Set the label on a color node (Resolve 21.1.2 or newer) and read it back.

    Labels are cleared by ``ResetAllGrades``. Returns ``{requested, readback, verified}``.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        node_index: 1-based node index.
        label: Label text.
    """
    _, project, _ = _boilerplate()
    graph, _, notes = _graph_target(
        project,
        track_type,
        track_index,
        item_index,
        timeline_item_id,
        layer_index,
        timeline_graph,
        clip_level,
    )
    _requires_method(graph, "SetNodeLabel", "21.1.2", build=_build())
    _check_node(graph, node_index)
    ok = graph.SetNodeLabel(node_index, label)
    read = graph.GetNodeLabel(node_index)
    if read != label:
        raise WriteNotApplied(
            f"SetNodeLabel returned {ok!r} but node {node_index} reads back {read!r}, not {label!r}"
        )
    return json.dumps(
        {"requested": label, "readback": read, "verified": True, "notes": notes}, indent=2
    )


@mcp.tool
@safe_resolve_call
def cutmaster_set_node_enabled(
    node_index: int,
    enabled: bool,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    clip_level: bool | None = None,
    layer_index: int = 1,
    timeline_graph: bool = False,
    timeline_item_id: str = "",
) -> str:
    """Enable or disable a color node.

    On Resolve 21.2+ the state is read back (``GetNodeEnabled``); on earlier builds there
    is no getter, so ``verified`` is null and the only proof is a rendered frame.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        node_index: 1-based node index.
        enabled: True to enable, False to disable.
    """
    _, project, _ = _boilerplate()
    graph, _, notes = _graph_target(
        project,
        track_type,
        track_index,
        item_index,
        timeline_item_id,
        layer_index,
        timeline_graph,
        clip_level,
    )
    _check_node(graph, node_index)
    applied = bool(graph.SetNodeEnabled(node_index, enabled))
    out = {"requested": enabled, "applied": applied, "readback": None, "verified": None}
    if api_has(graph, "GetNodeEnabled"):
        out["readback"] = bool(graph.GetNodeEnabled(node_index))
        out["verified"] = out["readback"] == enabled
        if not out["verified"]:
            raise WriteNotApplied(
                f"SetNodeEnabled returned {applied!r} but node {node_index} reads back "
                f"enabled={out['readback']}"
            )
    else:
        notes.append("no GetNodeEnabled on this build (needs 21.2): not verified")
    if not applied:
        raise WriteNotApplied("Resolve refused SetNodeEnabled.")
    out["notes"] = notes
    return json.dumps(out, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_set_lut(
    node_index: int,
    lut_path: str,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    clip_level: bool | None = None,
    layer_index: int = 1,
    timeline_graph: bool = False,
    timeline_item_id: str = "",
) -> str:
    """Apply a LUT to a color node, reading back what Resolve took.

    SetLUT is tried with the path as given, again after ``RefreshLUTList()``, then with a
    byte copy staged under Resolve's master LUT folder (``MCP/``). Returns
    ``{requested, set_form, readback, verified}``; ``readback`` is the master-relative path
    Resolve reports. The target is the clip's own graph unless ``timeline_graph`` is set.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        node_index: 1-based node index.
        lut_path: Path to the LUT (.cube, .3dl, ...): absolute, or relative to the master LUT folder.
    """
    _, project, _ = _boilerplate()
    graph, _, notes = _graph_target(
        project,
        track_type,
        track_index,
        item_index,
        timeline_item_id,
        layer_index,
        timeline_graph,
        clip_level,
    )
    outcome = require_lut_applied(set_lut_staged(graph, node_index, lut_path, project=project))
    return json.dumps(
        {
            "requested": outcome["requested"],
            "set_form": outcome["set_form"],
            "readback": outcome["readback"],
            "verified": outcome["verified"],
            "notes": notes,
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_get_lut(
    node_index: int,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    clip_level: bool | None = None,
    layer_index: int = 1,
    timeline_graph: bool = False,
    timeline_item_id: str = "",
) -> str:
    """Get the LUT applied to a node: Resolve's master-relative path and, when found, the file.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        node_index: 1-based node index.
    """
    _, project, _ = _boilerplate()
    graph, _, notes = _graph_target(
        project,
        track_type,
        track_index,
        item_index,
        timeline_item_id,
        layer_index,
        timeline_graph,
        clip_level,
    )
    _check_node(graph, node_index)
    lut = graph.GetLUT(node_index) or ""
    resolved = None
    master = master_lut_dir()
    if lut and master is not None and (master / lut).is_file():
        resolved = str(master / lut)
    return json.dumps(
        {"node_index": node_index, "lut": lut, "resolved_path": resolved, "notes": notes},
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_set_node_cache_mode(
    node_index: int,
    mode: str = "Smart",
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    clip_level: bool | None = None,
    layer_index: int = 1,
    timeline_graph: bool = False,
    timeline_item_id: str = "",
) -> str:
    """Set the cache mode on a color node and read it back.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        node_index: 1-based node index.
        mode: 'None' (CACHE_DISABLED), 'Smart' (CACHE_AUTO_ENABLED) or 'On' (CACHE_ENABLED);
            'disabled', 'auto' and 'enabled' are accepted too.
    """
    constant_name = _CACHE_ALIASES.get(str(mode).strip().lower())
    if constant_name is None:
        raise InvalidAddress(f"Invalid mode '{mode}'. Valid: None, Smart, On.")
    resolve, project, _ = _boilerplate()
    value = api_constant(resolve, constant_name, project)
    if value is None:
        raise _unsupported(f"Resolve constant {constant_name} is not available on this build.")
    graph, _, notes = _graph_target(
        project,
        track_type,
        track_index,
        item_index,
        timeline_item_id,
        layer_index,
        timeline_graph,
        clip_level,
    )
    _check_node(graph, node_index)
    ok = graph.SetNodeCacheMode(node_index, value)
    read = graph.GetNodeCacheMode(node_index)
    names = _cache_names(resolve, project)
    if read != value:
        raise WriteNotApplied(
            f"SetNodeCacheMode returned {ok!r} but node {node_index} reads back "
            f"{names.get(read, read)!r}, not {constant_name}"
        )
    return json.dumps(
        {
            "requested": constant_name,
            "readback": names.get(read, read),
            "verified": True,
            "notes": notes,
        },
        indent=2,
    )


# ---------------------------------------------------------------------------
# Grade copy
# ---------------------------------------------------------------------------


def _version_name(item) -> str | None:
    cur = item.GetCurrentVersion() if api_has(item, "GetCurrentVersion") else None
    return cur.get("versionName") if isinstance(cur, dict) else None


def _unique_id(item) -> str:
    return item.GetUniqueId()


def copy_grades_checked(project, resolve, source, targets, *, label="copied") -> dict:
    """Copy ``source``'s grade to ``targets`` safely; the caller has checked ``confirm``.

    ``CopyGrades`` replaces every target's whole graph and makes no version, so each target
    first gets ``AddVersion("<label> <time>", 0)``, read back. ``AddVersion`` makes the new
    version current, so the copy lands on it and the target's original grade stays in the
    version that was current before (``restore_version``). A target whose new version is not
    active is refused.  Items with no node graph are skipped.  Only the current
    node-stack layer's grade is copied.  Runs on the Color page and puts the page back.
    Returns ``{source, copied, skipped, refused, layers_note}``.
    """
    if not is_gradeable(source):
        raise InvalidAddress(
            f"The source is a {addressing.classify_item(source)}; it has no grade to copy."
        )
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    copied, skipped, refused = [], [], []
    tl = project.GetCurrentTimeline()
    with context.restoring_page(resolve, "color", timeline=tl):
        for target in targets:
            tid = _unique_id(target)
            if not is_gradeable(target):
                skipped.append(
                    {"id": tid, "reason": f"a {addressing.classify_item(target)} has no node graph"}
                )
                continue
            previous = _version_name(target)
            name = f"{label} {stamp}"
            made = target.AddVersion(name, 0)
            if _version_name(target) != name:
                refused.append(
                    {
                        "id": tid,
                        "reason": f"AddVersion returned {made!r} but the new version is not active",
                    }
                )
                continue
            ok = source.CopyGrades([target])
            (copied if ok else refused).append(
                {"id": tid, "new_version": name, "restore_version": previous}
                if ok
                else {"id": tid, "reason": "CopyGrades returned False"}
            )
    layers = _node_stack_layers(project)
    return {
        "source": _unique_id(source),
        "copied": copied,
        "skipped": skipped,
        "refused": refused,
        "node_stack_layers": layers,
        "layers_note": (
            "only the current node-stack layer's grade is copied"
            + (
                f"; this project has {layers} layers, so a multi-layer source is partially copied"
                if layers > 1
                else ""
            )
        ),
    }


def _confirm_text(source, targets) -> str:
    rows = [
        {
            "id": _unique_id(t),
            "name": t.GetName(),
            "version": _version_name(t),
            "kind": addressing.classify_item(t),
        }
        for t in targets
    ]
    return json.dumps({"source": _unique_id(source), "targets": rows}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_copy_grades(
    source_track_type: str = "video",
    source_track_index: int = 1,
    source_item_index: int = 1,
    target_item_indices: list[int] | None = None,
    target_track_type: str = "video",
    target_track_index: int = 1,
    confirm: bool = False,
    source_item_id: str = "",
    target_item_ids: list[str] | None = None,
) -> str:
    """Copy the current node-stack layer's grade from one timeline item to others.

    DESTRUCTIVE: ``CopyGrades`` replaces each target's whole node graph and creates no
    version. Without ``confirm=True`` this lists the resolved targets (name, id, current
    version) and refuses. With it, every target first gets a new version ("copied <time>")
    that receives the copy, and its original grade stays in the version reported as
    ``restore_version`` (load it with ``cutmaster_load_version`` to undo); targets that are
    not clips are skipped. All target references are validated before anything is written.

    Args:
        source_track_type: Source track type.
        source_track_index: Source 1-based track index.
        source_item_index: Source 1-based item position on the track (ignored with source_item_id).
        target_item_indices: 1-based item positions of the targets on the target track.
        target_track_type: Target track type.
        target_track_index: Target 1-based track index.
        confirm: Must be True to write.
        source_item_id: Unique id of the source item (wins over the indices).
        target_item_ids: Unique ids of the targets (used instead of the indices).
    """
    resolve, project, _ = _boilerplate()
    tl, source = get_item(
        project, source_track_type, source_track_index, source_item_index, source_item_id
    )
    if target_item_ids:
        targets = addressing.resolve_items(tl, target_item_ids)
    else:
        if not target_item_indices:
            raise InvalidAddress("give target_item_ids or a non-empty target_item_indices")
        targets = [
            addressing.resolve_item(tl, (target_track_type, target_track_index, i))
            for i in target_item_indices
        ]
    if any(_unique_id(t) == _unique_id(source) for t in targets):
        raise InvalidAddress("the source item cannot be one of its own targets")
    if not confirm:
        raise ConfirmationRequired(
            "CopyGrades replaces each target's whole graph. Targets:\n"
            + _confirm_text(source, targets)
            + "\nCall again with confirm=True."
        )
    return json.dumps(copy_grades_checked(project, resolve, source, targets), indent=2)


# ---------------------------------------------------------------------------
# Stills (grab from timeline)
# ---------------------------------------------------------------------------


def grab_still_checked(project) -> dict:
    """Grab a still of the current frame; return album, counts and the new still's index."""
    tl = project.GetCurrentTimeline()
    if not tl:
        raise AddressNotFound("No current timeline.", unresolved=["current timeline"])
    context.playback_guard(tl)
    gallery = project.GetGallery()
    album = gallery.GetCurrentStillAlbum() if gallery else None
    before = len(album.GetStills() or []) if album else None
    still = tl.GrabStill()
    album = gallery.GetCurrentStillAlbum() if gallery else None
    after = len(album.GetStills() or []) if album else None
    grew = before is not None and after is not None and after == before + 1
    if not still and not grew:
        raise WriteNotApplied("GrabStill produced no still.")
    # A still is sorted in by clip position, not appended: find it by a momentary label.
    index = locate_stills(album, [still])[0] if still and grew else None
    name = gallery.GetAlbumName(album) if album and api_has(gallery, "GetAlbumName") else None
    return {
        "album": name,
        "stills_before": before,
        "stills_after": after,
        "new_still_index": index,
        "verified": grew,
    }


@mcp.tool
@safe_resolve_call
def cutmaster_grab_still() -> str:
    """Grab a still from the current frame in the timeline into the Gallery.

    Every grab adds a still to the current album; remove it with ``cutmaster_delete_stills``.
    Refused while the playhead is moving. Returns the album name, the still counts before
    and after and the new still's 1-based index (a still has no id; the index is its address).
    Measured on 21.2.1.7: the grab works from any page and itself switches Resolve to the
    Color page, so the starting page is put back.
    """
    resolve, project, _ = _boilerplate()
    with context.restoring_page(resolve):
        return json.dumps(grab_still_checked(project), indent=2)


# ---------------------------------------------------------------------------
# Grade from DRX
# ---------------------------------------------------------------------------


def _fetch_graph(project, item, target, layer_index, group):
    if target == "timeline":
        return resolve_graph(project, None, True)
    if target in ("group_pre", "group_post"):
        if group is None:
            raise InvalidAddress(f"target {target!r} needs a color group")
        graph = (
            group.GetPreClipNodeGraph() if target == "group_pre" else group.GetPostClipNodeGraph()
        )
        if not graph:
            raise ResolveError(
                f"The color group has no {target[6:]}-clip graph.",
                code="NO_NODE_GRAPH",
                category="not_applied",
            )
        return graph
    if target == "item":
        return resolve_graph(project, item, False, layer_index)
    raise InvalidAddress("target must be one of item, timeline, group_pre, group_post")


def apply_grade_checked(
    project,
    item,
    drx_path,
    grade_mode,
    *,
    target="item",
    layer_index=1,
    group=None,
    all_layers=False,
    apply_type=None,
    resolve=None,
) -> dict:
    """Apply a DRX grade to a graph and hand back a fresh graph; the one apply call site.

    After a successful apply the Graph it was called on is invalid (every call on it returns
    None except another apply), so the same graph is fetched again and returned as ``graph``.
    ``all_layers`` (21.1.1) and ``apply_type`` ("all", "color", "sizing"; 21.1.2) are passed
    positionally and only when asked for, so the two-argument call still runs on older
    builds.  When the graph cannot be read afterwards this raises: the grade may have been
    applied, which is not a success.  Returns ``{applied, graph}``.
    """
    if grade_mode not in (0, 1, 2) or isinstance(grade_mode, bool):
        raise InvalidAddress(
            "grade_mode must be 0 (no keyframes), 1 (source timecode) or 2 (start frames)"
        )
    graph = _fetch_graph(project, item, target, layer_index, group)
    args = [drx_path, grade_mode]
    if all_layers or apply_type:
        args.append(bool(all_layers))
    if apply_type:
        const = _KEYFRAME_MODES.get(str(apply_type).lower())
        if const is None:
            raise InvalidAddress("apply_type must be all, color or sizing")
        if resolve is None:
            from ..resolve import get_resolve

            resolve = get_resolve()
        value = api_constant(resolve, const, project)
        if value is None:
            raise _unsupported(f"Resolve constant {const} is not available on this build.")
        args.append(value)
    ok = graph.ApplyGradeFromDRX(*args)
    if not ok:
        return {"applied": False, "graph": graph}
    del graph  # invalid now; never read through it
    try:
        fresh = _fetch_graph(project, item, target, layer_index, group)
    except ResolveError:
        fresh = None
    if not fresh:
        raise ResolveError(
            "The grade may have been applied, but the graph could not be read afterwards.",
            code="GRAPH_UNREADABLE",
            category="not_applied",
        )
    return {"applied": True, "graph": fresh}


def _drx_has_correction(path: str) -> bool | None:
    """False when the DRX wrapper says its timeline track has no correction; None if unknown."""
    try:
        if os.path.getsize(path) > 50_000_000:
            return None
        tree = ET.parse(path)  # noqa: S314 - a local DRX the caller named
    except (OSError, ET.ParseError):
        return None
    for el in tree.iter():
        if el.tag.split("}")[-1] != "pTrackVer":
            continue
        values = [el.attrib.get("HasCorrection")] + [
            c.text for c in el.iter() if c.tag.split("}")[-1] == "HasCorrection"
        ]
        for v in values:
            if v is not None:
                return str(v).strip().lower() not in ("false", "0")
    return None


def _item_group(item):
    return item.GetColorGroup() if item is not None and api_has(item, "GetColorGroup") else None


def _fingerprints(project, item, layer_index, group=None) -> dict:
    """Fresh fingerprints of the item, its group pre/post and the timeline graphs."""
    out: dict = {}
    out["item"] = graph_fingerprint(item.GetNodeGraph(layer_index)) if item is not None else None
    if out["item"] is not None and api_has(item, "GetCDL"):
        # A DRX that only moves the primaries leaves count, labels and LUTs alone (measured
        # 21.2.1.7), so the item fingerprint carries each node's CDL as well.
        out["item"]["cdl"] = [str(item.GetCDL(i)) for i in range(1, out["item"]["num_nodes"] + 1)]
    grp = group or _item_group(item)
    out["group_pre"] = graph_fingerprint(grp.GetPreClipNodeGraph()) if grp else None
    out["group_post"] = graph_fingerprint(grp.GetPostClipNodeGraph()) if grp else None
    tl = project.GetCurrentTimeline()
    out["timeline"] = graph_fingerprint(tl.GetNodeGraph()) if tl else None
    return out


def reset_graph_checked(project, item, layer_index=1, restore_labels=False, resolve=None) -> dict:
    """``ResetAllGrades`` on an item graph with before/after node records.

    Resolve clears node labels on reset.  Returns ``{before, after, labels_cleared,
    labels_restored}``; ``after`` is read from a graph fetched again.  With
    ``restore_labels`` the saved labels are set back where ``SetNodeLabel`` exists
    (21.1.2+) and read back.  ``resolve`` names ``cache_mode`` by its live constant (measured
    21.2.1.7: a reset also returns the cache mode to ``CACHE_AUTO_ENABLED``).
    """
    graph = resolve_graph(project, item, False, layer_index)
    before = read_graph_nodes(graph, resolve, project)
    if not graph.ResetAllGrades():
        raise WriteNotApplied("Resolve refused to reset grades on this graph.")
    fresh = resolve_graph(project, item, False, layer_index)
    after = read_graph_nodes(fresh, resolve, project)
    cleared = [
        b["index"]
        for b in before["nodes"]
        if b.get("label")
        and (b["index"] > after["num_nodes"] or not after["nodes"][b["index"] - 1].get("label"))
    ]
    restored = []
    if restore_labels and cleared and api_has(fresh, "SetNodeLabel"):
        for b in before["nodes"]:
            if b["index"] in cleared and b["index"] <= after["num_nodes"]:
                fresh.SetNodeLabel(b["index"], b["label"])
                if fresh.GetNodeLabel(b["index"]) == b["label"]:
                    restored.append(b["index"])
        after = read_graph_nodes(resolve_graph(project, item, False, layer_index), resolve, project)
    return {
        "before": before,
        "after": after,
        "labels_cleared": cleared,
        "labels_restored": restored,
    }


def _find_group(project, name):
    group = next((g for g in project.GetColorGroupsList() or [] if g.GetName() == name), None)
    if group is None:
        raise AddressNotFound(f"Color group '{name}' not found.", unresolved=[name])
    return group


@mcp.tool
@safe_resolve_call
def cutmaster_apply_grade_from_drx(
    drx_path: str,
    grade_mode: int = 0,
    track_type: str = "video",
    track_index: int = 1,
    item_indices: list[int] | None = None,
    grade_index: int | None = None,
    item_ids: list[str] | None = None,
    target: str = "item",
    layer_index: int = 1,
    group_name: str = "",
    reset_first: bool = False,
    preserve_previous_version: bool = True,
    all_layers: bool = False,
    apply_type: str = "",
) -> str:
    """Apply a grade from a .drx file to timeline items, the timeline or a color group.

    DESTRUCTIVE. Runs ``Graph.ApplyGradeFromDRX`` on the Color page. A .drx carries the
    node graph but not color-group grades, Color-page input sizing, or keyframes at
    ``grade_mode`` 0. Resolve answers True for an apply that changed nothing, so the node
    count, labels and LUTs of the item, group (pre/post) and timeline graphs are compared
    before and after and the result lists ``changed_graphs``. With
    ``preserve_previous_version`` each item first gets a new version that receives the grade;
    the original stays in ``restore_version``.

    Args:
        drx_path: Path to the .drx grade file.
        grade_mode: 0 no keyframes, 1 source timecode aligned, 2 start frames aligned.
        track_type: Track type of the targets.
        track_index: 1-based track index.
        item_indices: 1-based item positions of the target items on the track.
        grade_index: Deprecated alias of grade_mode (it was never an index in the file).
        item_ids: Unique ids of target items (used instead of the indices).
        target: 'item', 'timeline', 'group_pre' or 'group_post'.
        layer_index: 1-based node-stack layer for item targets.
        group_name: Color group for the group targets.
        reset_first: Reset the graph first (applying the same node structure keeps the old layout; reset clears labels).
        preserve_previous_version: AddVersion before applying (default on).
        all_layers: Apply to every node-stack layer (21.1.1+).
        apply_type: 'all', 'color' or 'sizing' keyframe handling (21.1.2+).
    """
    if grade_index is not None:
        grade_mode = grade_index
    if not drx_path or not drx_path.lower().endswith(".drx") or not os.path.isfile(drx_path):
        raise InvalidAddress(f"drx_path must be an existing .drx file: {drx_path!r}")
    if target not in ("item", "timeline", "group_pre", "group_post"):
        raise InvalidAddress("target must be one of item, timeline, group_pre, group_post")
    resolve, project, _ = _boilerplate()
    tl = project.GetCurrentTimeline()
    if not tl:
        raise AddressNotFound("No current timeline.", unresolved=["current timeline"])
    notes = []
    if grade_index is not None:
        notes.append("grade_index is deprecated: use grade_mode")
    group = None
    items: list = [None]
    if target == "timeline":
        if _drx_has_correction(drx_path) is False:
            raise InvalidAddress(
                "The .drx says its timeline track has no correction (HasCorrection false); "
                "applying it would empty the timeline graph."
            )
    elif target in ("group_pre", "group_post"):
        group = _find_group(project, group_name)
    else:
        if item_ids:
            items = addressing.resolve_items(tl, item_ids)
        else:
            if not item_indices:
                raise InvalidAddress("give item_ids or a non-empty item_indices")
            items = [
                addressing.resolve_item(tl, (track_type, track_index, i)) for i in item_indices
            ]
        bad = [addressing.classify_item(i) for i in items if not is_gradeable(i, track_type)]
        if bad:
            raise InvalidAddress(f"target items must be clips; got {bad}")

    results = []
    with context.restoring_page(resolve, "color", timeline=tl):
        for item in items:
            entry: dict = {"id": _unique_id(item) if item is not None else None}
            before = _fingerprints(project, item, layer_index, group)
            if item is not None and preserve_previous_version:
                previous = _version_name(item)
                name = f"drx {datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
                made = item.AddVersion(name, 0)
                if _version_name(item) != name:
                    entry.update(
                        status="refused",
                        reason=f"AddVersion returned {made!r} but the new version is not active",
                    )
                    results.append(entry)
                    continue
                entry["new_version"] = name
                entry["restore_version"] = previous
            if reset_first and item is not None:
                reset_graph_checked(project, item, layer_index)
            applied = apply_grade_checked(
                project,
                item,
                drx_path,
                grade_mode,
                target=target,
                layer_index=layer_index,
                group=group,
                all_layers=all_layers,
                apply_type=apply_type or None,
                resolve=resolve,
            )
            after = _fingerprints(project, item, layer_index, group)
            changed = [k for k in after if after[k] != before[k]]
            entry["changed_graphs"] = changed
            key = target if target in ("timeline", "group_pre", "group_post") else "item"
            if not applied["applied"]:
                reason = f"ApplyGradeFromDRX returned False for the {key} graph"
                if key in ("group_pre", "group_post"):
                    # Measured 21.2.1.7: a group pre/post graph refuses the apply on the Color
                    # page, with a clip assigned to the group; the same file applies to the item.
                    reason += " (group graphs refused it on 21.2.1.7 even on the Color page)"
                else:
                    reason += " (the Color page was open; check the file and grade_mode)"
                entry.update(status="refused", reason=reason)
            elif key not in changed and changed:
                entry.update(
                    status="graph_mismatch",
                    reason=f"the {key} graph is unchanged but {changed} changed",
                )
            elif not changed and key != "item":
                # Count, labels and LUTs are all a timeline or group graph can show: a DRX
                # that moves only the primaries looks like no change here.
                entry.update(
                    status="unverified",
                    reason="Resolve returned True; the graph's primaries cannot be read back",
                )
            elif not changed:
                entry.update(
                    status="no_change", reason="Resolve returned True but no graph changed"
                )
            elif key == "item" and layer_index > 1:
                # Measured 21.2.1.7 (L4-P-020): with nodeStackLayers 2 and no layer made in the
                # layer mixer, layer_index=2 landed in layer 1's graph and read back as changed.
                entry.update(
                    status="unverified",
                    reason=f"a change read through layer {layer_index} cannot be told apart "
                    "from layer 1 on 21.2.1.7; check the layer mixer on the Color page",
                )
            else:
                entry["status"] = "applied"
            results.append(entry)
    ok = [r for r in results if r["status"] in ("applied", "unverified")]
    out = {"ok": len(ok) == len(results), "applied": len(ok), "results": results, "notes": notes}
    if not ok:
        raise WriteNotApplied(
            "ApplyGradeFromDRX changed nothing: " + json.dumps(results),
            remediation="Open the Color page.",
        )
    return json.dumps(out, indent=2)


# ---------------------------------------------------------------------------
# v5 · Per-clip grade reset (Graph.ResetAllGrades)
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_reset_clip_grade(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    layer_index: int = 1,
    timeline_item_id: str = "",
    restore_labels: bool = False,
) -> str:
    """Reset every node's grade on a single timeline-item's color graph.

    Snapshots the project *before* mutating (rollback via existing snapshot
    tooling). Calls ``item.GetNodeGraph(layer_index).ResetAllGrades()``.

    DESTRUCTIVE: every node's grade values are wiped, and Resolve's own documentation says
    node labels are cleared too. The result reports the node records before and after (the
    graph is fetched again) and which labels were cleared; the node count after a reset is
    recorded as observed, not assumed. With ``restore_labels`` (Resolve 21.1.2+) the saved
    labels are set back and read back.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        layer_index: 1-based node-stack layer (1..nodeStackLayers).
        timeline_item_id: Unique id of the item (wins over the track/index).
        restore_labels: Re-apply the labels that the reset cleared.
    """
    from ..cutmaster.core.snapshot import snapshot_project  # local import — keeps cold-start light

    resolve, project, _ = _boilerplate()
    _, item, note = pick_gradeable_item(
        project, track_type, track_index, item_index, timeline_item_id
    )
    snap = snapshot_project(resolve, project, label="pre_reset_clip_grade")
    outcome = reset_graph_checked(project, item, layer_index, restore_labels, resolve)
    return json.dumps(
        {
            "reset": True,
            "item": item.GetName(),
            "layer_index": layer_index,
            "snapshot": snap.get("path"),
            **outcome,
            "notes": [note] if note else [],
        },
        indent=2,
    )


# ---------------------------------------------------------------------------
# Phase 3 · node colours, cache state, auto color, LUT export, ARRI CDL
# ---------------------------------------------------------------------------

#: The sixteen node colours of the 21.2.1 stub (the same names as clip colours); "" clears.
NODE_COLORS = (
    "Orange",
    "Apricot",
    "Yellow",
    "Lime",
    "Olive",
    "Green",
    "Teal",
    "Navy",
    "Blue",
    "Purple",
    "Violet",
    "Pink",
    "Tan",
    "Beige",
    "Brown",
    "Chocolate",
)
#: Measured 21.2.1.7: both cache getters return ints and both setters want ints (the stub says
#: bool and string, and Resolve refuses those).  The Fusion cache uses the ``CACHE_*`` values.
_FUSION_CACHE_VALUES = {"auto": -1, "enabled": 1, "disabled": 0}
_FUSION_CACHE_NAMES = {v: k for k, v in _FUSION_CACHE_VALUES.items()}
_LUT_EXPORTS = {
    "17": "EXPORT_LUT_17PTCUBE",
    "33": "EXPORT_LUT_33PTCUBE",
    "65": "EXPORT_LUT_65PTCUBE",
    "vlut": "EXPORT_LUT_PANASONICVLUT",
}


def _node_color_name(color) -> str:
    text = str(color).strip()
    if not text:
        return ""
    for name in NODE_COLORS:
        if name.lower() == text.lower():
            return name
    raise InvalidAddress(
        f"unknown node colour {color!r}; use one of {', '.join(NODE_COLORS)} or ''"
    )


def _graph_for(
    project,
    track_type,
    track_index,
    item_index,
    timeline_item_id,
    layer_index,
    timeline_graph,
    group_name="",
    graph_type="pre",
):
    """``(graph, notes)``: a colour group's pre or post graph when named, else ``_graph_target``."""
    if group_name:
        if graph_type not in ("pre", "post"):
            raise InvalidAddress("graph_type must be 'pre' or 'post'")
        group = _find_group(project, group_name)
        return _fetch_graph(project, None, f"group_{graph_type}", 1, group), []
    graph, _, notes = _graph_target(
        project, track_type, track_index, item_index, timeline_item_id, layer_index, timeline_graph
    )
    return graph, notes


def _has_method(obj, name: str) -> None:
    """Raise an unsupported error when ``obj`` lacks ``name`` (for methods with no version floor)."""
    if not api_has(obj, name):
        raise _unsupported(f"{name}() is not available on this Resolve build ({_build()}).")


def _new_version(item, label: str) -> tuple[str, str]:
    """``AddVersion("<label> <time>", 0)`` read back: ``(new_version, restore_version)``.

    ``AddVersion`` makes the new version current, so the write that follows lands on it and the
    original grade stays in the version that was current before. Raises when the new version
    is not active.
    """
    previous = _version_name(item)
    name = f"{label} {datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    if name == previous:  # a second call in the same second: the readback must see a new name
        name += "-2"
    made = item.AddVersion(name, 0)
    if _version_name(item) != name:
        raise WriteNotApplied(f"AddVersion returned {made!r} but the new version is not active.")
    return name, previous


@mcp.tool
@safe_resolve_call
def cutmaster_get_node_color(
    node_index: int,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    layer_index: int = 1,
    timeline_graph: bool = False,
    timeline_item_id: str = "",
    group_name: str = "",
    graph_type: str = "pre",
) -> str:
    """Get a node's colour tag (Resolve 21.1.2+); '' when none. Targets a clip, the timeline or a group graph.

    Args:
        item_index: 1-based item position on the track; ignored with timeline_item_id.
        node_index: 1-based node index.
        group_name: Read a color group's graph instead; graph_type is 'pre' or 'post'.
    """
    _, project, _ = _boilerplate()
    graph, notes = _graph_for(
        project,
        track_type,
        track_index,
        item_index,
        timeline_item_id,
        layer_index,
        timeline_graph,
        group_name,
        graph_type,
    )
    _requires_method(graph, "GetNodeColor", "21.1.2", build=_build())
    _check_node(graph, node_index)
    color = graph.GetNodeColor(node_index) or ""
    return json.dumps({"node_index": node_index, "color": color, "notes": notes}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_set_node_color(
    node_index: int,
    color: str,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    layer_index: int = 1,
    timeline_graph: bool = False,
    timeline_item_id: str = "",
    group_name: str = "",
    graph_type: str = "pre",
) -> str:
    """Set a node's colour tag (Resolve 21.1.2+) and read it back; '' clears it.

    Args:
        item_index: 1-based item position on the track; ignored with timeline_item_id.
        node_index: 1-based node index.
        color: One of Orange, Apricot, Yellow, Lime, Olive, Green, Teal, Navy, Blue, Purple, Violet, Pink, Tan, Beige, Brown, Chocolate, or ''.
        group_name: Target a color group's graph instead; graph_type is 'pre' or 'post'.
    """
    name = _node_color_name(color)
    _, project, _ = _boilerplate()
    graph, notes = _graph_for(
        project,
        track_type,
        track_index,
        item_index,
        timeline_item_id,
        layer_index,
        timeline_graph,
        group_name,
        graph_type,
    )
    _requires_method(graph, "SetNodeColor", "21.1.2", build=_build())
    _check_node(graph, node_index)
    ok = graph.SetNodeColor(node_index, name)
    read = graph.GetNodeColor(node_index) or ""
    if read != name:
        raise WriteNotApplied(
            f"SetNodeColor returned {ok!r} but node {node_index} reads back {read!r}, not {name!r}"
        )
    return json.dumps(
        {"requested": name, "readback": read, "verified": True, "notes": notes}, indent=2
    )


@mcp.tool
@safe_resolve_call
def cutmaster_reset_node_colors(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    layer_index: int = 1,
    timeline_item_id: str = "",
) -> str:
    """Clear every node colour tag on a clip's active version (Resolve 20.2+), colours read before and after.

    Args:
        item_index: 1-based item position on the track; ignored with timeline_item_id.
    """
    _, project, _ = _boilerplate()
    _, item, note = pick_gradeable_item(
        project, track_type, track_index, item_index, timeline_item_id
    )
    _requires_method(item, "ResetAllNodeColors", "20.2", build=_build())

    def colours():
        graph = resolve_graph(project, item, False, layer_index)
        if not api_has(graph, "GetNodeColor"):
            return None
        return [graph.GetNodeColor(i) or "" for i in range(1, _node_count(graph) + 1)]

    before = colours()
    ok = item.ResetAllNodeColors()
    after = colours()
    if after is not None and any(after):
        raise WriteNotApplied(f"ResetAllNodeColors returned {ok!r} but colours remain: {after}")
    if not ok and after is None:
        raise WriteNotApplied("Resolve refused ResetAllNodeColors.")
    cleared = (
        [i for i, c in enumerate(before, 1) if c]
        if before is not None and after is not None
        else []
    )
    return json.dumps(
        {
            "item": _unique_id(item),
            "colors_before": before,
            "colors_after": after,
            "cleared": cleared,
            "verified": after is not None,
            "notes": [note] if note else [],
        },
        indent=2,
    )


# --- item output cache (L4-P-009, P-010; ruling 18) -----------------------------------------


def _cache_state(item) -> dict:
    color = (
        item.GetIsColorOutputCacheEnabled()
        if api_has(item, "GetIsColorOutputCacheEnabled")
        else None
    )
    fusion = (
        item.GetIsFusionOutputCacheEnabled()
        if api_has(item, "GetIsFusionOutputCacheEnabled")
        else None
    )
    return {
        "color_output_cache": None if color is None else bool(color),
        "fusion_output_cache": _FUSION_CACHE_NAMES.get(fusion, fusion),
    }


@mcp.tool
@safe_resolve_call
def cutmaster_get_item_cache_state(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
) -> str:
    """Get a timeline item's colour output cache (bool) and Fusion output cache ('auto', 'enabled' or 'disabled').

    Args:
        item_index: 1-based item position on the track; ignored with timeline_item_id.
    """
    _, project, _ = _boilerplate()
    _, item = get_item(project, track_type, track_index, item_index, timeline_item_id)
    return json.dumps({"item": _unique_id(item), **_cache_state(item)}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_set_item_cache_state(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    color_output_cache: bool | None = None,
    fusion_output_cache: str = "",
) -> str:
    """Set a timeline item's colour and/or Fusion output cache and read each back.

    Args:
        item_index: 1-based item position on the track; ignored with timeline_item_id.
        color_output_cache: True or False; omit to leave it.
        fusion_output_cache: 'auto', 'enabled' or 'disabled'; empty to leave it.
    """
    fusion = str(fusion_output_cache).strip().lower()
    if color_output_cache is None and not fusion:
        raise InvalidAddress("give color_output_cache and/or fusion_output_cache")
    if fusion and fusion not in _FUSION_CACHE_VALUES:
        raise InvalidAddress(
            f"fusion_output_cache must be one of {', '.join(_FUSION_CACHE_VALUES)}"
        )
    _, project, _ = _boilerplate()
    _, item = get_item(project, track_type, track_index, item_index, timeline_item_id)
    before = _cache_state(item)
    problems = []
    if color_output_cache is not None:
        _has_method(item, "SetColorOutputCache")
        ok = item.SetColorOutputCache(1 if color_output_cache else 0)
        read = _cache_state(item)["color_output_cache"]
        if read != bool(color_output_cache):
            problems.append(f"SetColorOutputCache returned {ok!r}, item reads back {read!r}")
    if fusion:
        _has_method(item, "SetFusionOutputCache")
        ok = item.SetFusionOutputCache(_FUSION_CACHE_VALUES[fusion])
        read = _cache_state(item)["fusion_output_cache"]
        if read != fusion:
            problems.append(f"SetFusionOutputCache returned {ok!r}, item reads back {read!r}")
    after = _cache_state(item)
    if problems:
        raise WriteNotApplied("; ".join(problems))
    return json.dumps(
        {"item": _unique_id(item), "before": before, "after": after, "verified": True}, indent=2
    )


# --- auto color (21.2) ----------------------------------------------------------------------


def _auto_color_state(item) -> str:
    """'enabled', 'disabled' or 'none' from ``GetAutoColorEnabled`` (True, False, None)."""
    value = item.GetAutoColorEnabled()
    return "none" if value is None else ("enabled" if value else "disabled")


@mcp.tool
@safe_resolve_call
def cutmaster_apply_auto_color(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    layer_index: int = 1,
) -> str:
    """Analyse a clip and replace its grade with the automatic balance (Resolve 21.2+).

    DESTRUCTIVE. It grades the frame under the playhead, or the clip's first frame when the
    playhead is elsewhere, and replaces a previous auto color. It is applied on a new version
    ``autocolor <time>``; the earlier grade stays in ``restore_version`` (reload it with
    ``cutmaster_load_version`` to undo).
    Works from any page (measured on 21.2.1.7). Returns the node records before and after.

    Args:
        item_index: 1-based item position on the track; ignored with timeline_item_id.
    """
    resolve, project, _ = _boilerplate()
    tl, item, note = pick_gradeable_item(
        project, track_type, track_index, item_index, timeline_item_id
    )
    _requires_method(item, "ApplyAutoColor", "21.2", build=_build())
    context.playback_guard(tl)
    new, restore = _new_version(item, "autocolor")
    before = read_graph_nodes(resolve_graph(project, item, False, layer_index), resolve, project)
    ok = item.ApplyAutoColor()
    state = _auto_color_state(item)
    after = read_graph_nodes(resolve_graph(project, item, False, layer_index), resolve, project)
    if not ok or state != "enabled":
        raise WriteNotApplied(
            f"ApplyAutoColor returned {ok!r} and auto color reads {state!r}; "
            f"version {restore!r} still holds the earlier grade."
        )
    return json.dumps(
        {
            "item": _unique_id(item),
            "auto_color": state,
            "new_version": new,
            "restore_version": restore,
            "nodes_before": before,
            "nodes_after": after,
            "notes": [note] if note else [],
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_get_auto_color(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
) -> str:
    """Whether a clip's auto color is 'enabled', 'disabled' or 'none' (Resolve 21.2+).

    Args:
        item_index: 1-based item position on the track; ignored with timeline_item_id.
    """
    _, project, _ = _boilerplate()
    _, item = get_item(project, track_type, track_index, item_index, timeline_item_id)
    _requires_method(item, "GetAutoColorEnabled", "21.2", build=_build())
    return json.dumps({"item": _unique_id(item), "auto_color": _auto_color_state(item)}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_set_auto_color_enabled(
    enabled: bool,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
) -> str:
    """Turn the grade a previous auto color produced on or off (Resolve 21.2+) and read it back.

    Args:
        item_index: 1-based item position on the track; ignored with timeline_item_id.
    """
    _, project, _ = _boilerplate()
    _, item = get_item(project, track_type, track_index, item_index, timeline_item_id)
    _requires_method(item, "SetAutoColorEnabled", "21.2", build=_build())
    if _auto_color_state(item) == "none":
        raise InvalidAddress("The clip has no auto color; run cutmaster_apply_auto_color first.")
    ok = item.SetAutoColorEnabled(bool(enabled))
    state = _auto_color_state(item)
    want = "enabled" if enabled else "disabled"
    if state != want:
        raise WriteNotApplied(f"SetAutoColorEnabled returned {ok!r} but auto color reads {state!r}")
    return json.dumps(
        {"item": _unique_id(item), "requested": want, "readback": state, "verified": True},
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_clear_auto_color(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
) -> str:
    """Discard a clip's auto color grade (Resolve 21.2+); it must then read 'none'.

    Args:
        item_index: 1-based item position on the track; ignored with timeline_item_id.
    """
    _, project, _ = _boilerplate()
    _, item = get_item(project, track_type, track_index, item_index, timeline_item_id)
    _requires_method(item, "ClearAutoColor", "21.2", build=_build())
    before = _auto_color_state(item)
    ok = item.ClearAutoColor()
    state = _auto_color_state(item)
    if state != "none":
        raise WriteNotApplied(f"ClearAutoColor returned {ok!r} but auto color reads {state!r}")
    return json.dumps(
        {"item": _unique_id(item), "before": before, "auto_color": state, "verified": True},
        indent=2,
    )


# --- ARRI CDL and LUT -----------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_apply_arri_cdl_lut(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
    layer_index: int = 1,
    preserve_previous_version: bool = True,
) -> str:
    """Apply the clip's ARRI CDL and LUT (Graph.ApplyArriCdlLut) and report what changed.

    DESTRUCTIVE: the call rewrites the node graph. It is applied on a new version
    ``arri <time>``; the earlier grade stays in ``restore_version``. Works from any page; on a clip with no ARRI metadata Resolve answers True and
    changes nothing (measured 21.2.1.7). Node count, labels and LUTs are compared on graphs fetched before and after.

    Args:
        item_index: 1-based item position on the track; ignored with timeline_item_id.
    """
    resolve, project, _ = _boilerplate()
    tl, item, note = pick_gradeable_item(
        project, track_type, track_index, item_index, timeline_item_id
    )
    context.playback_guard(tl)
    graph = resolve_graph(project, item, False, layer_index)
    _has_method(graph, "ApplyArriCdlLut")
    before = graph_fingerprint(graph)
    new, restore = _new_version(item, "arri") if preserve_previous_version else (None, None)
    if new:
        graph = resolve_graph(project, item, False, layer_index)
    ok = graph.ApplyArriCdlLut()
    del graph  # the call rewrites the graph; read the result through a fresh one
    after = graph_fingerprint(resolve_graph(project, item, False, layer_index))
    changed = after != before
    if not ok:
        raise WriteNotApplied(
            "Resolve returned False for ApplyArriCdlLut (the clip may carry no ARRI CDL)."
        )
    return json.dumps(
        {
            "item": _unique_id(item),
            "applied": True,
            "changed": changed,
            "new_version": new,
            "restore_version": restore,
            "before": before,
            "after": after,
            "notes": ([note] if note else [])
            + (
                []
                if changed
                else ["Resolve returned True but the node count, labels and LUTs are unchanged"]
            ),
        },
        indent=2,
    )


# --- LUT export -----------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_export_lut(
    output_path: str,
    lut_type: str = "33",
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
) -> str:
    """Bake a clip's grade to a LUT file (TimelineItem.ExportLUT) and check the file.

    Runs on the Color page and puts the page back. Refuses to overwrite an existing file. The
    file is checked for size, not for look: see ``notes``.

    Args:
        item_index: 1-based item position on the track; ignored with timeline_item_id.
        output_path: File to write; Resolve adds ``.cube``, and writes a VLUT as ``.vlt``.
        lut_type: '17', '33' or '65' point cube, or 'vlut' (Panasonic VLUT).
    """
    if not output_path or not str(output_path).strip():
        raise InvalidAddress("output_path must not be empty")
    kind = str(lut_type).strip().lower().replace("pt", "").replace("cube", "").strip("-_ ")
    if kind not in _LUT_EXPORTS:
        raise InvalidAddress("lut_type must be 17, 33, 65 or vlut")
    resolve, project, _ = _boilerplate()
    tl, item, note = pick_gradeable_item(
        project, track_type, track_index, item_index, timeline_item_id
    )
    _has_method(item, "ExportLUT")
    const = _LUT_EXPORTS[kind]
    value = api_constant(resolve, const, project)
    if value is None:
        raise _unsupported(f"Resolve constant {const} is not available on this build.")
    target = confine_output_path(output_path)
    # Measured 21.2.1.7: Resolve appends ".cube" to a name without it and writes a Panasonic
    # VLUT as "<stem>.vlt", whatever extension was asked for.
    if kind == "vlut":
        written = os.path.splitext(target)[0] + ".vlt"
    else:
        written = target if target.lower().endswith(".cube") else target + ".cube"
    if os.path.exists(written):
        raise InvalidAddress(f"{written} already exists; give a new file name.")
    os.makedirs(os.path.dirname(target), exist_ok=True)
    context.playback_guard(tl)
    with context.restoring_page(resolve, "color", timeline=tl):
        ok = item.ExportLUT(value, target)
    if not os.path.isfile(written) or os.path.getsize(written) == 0:
        raise WriteNotApplied(f"ExportLUT returned {ok!r} and wrote no file at {written}.")
    summary = None
    if kind != "vlut":
        summary = parse_lut(written, samples=0)
        if summary.get("size") != int(kind):
            raise WriteNotApplied(
                f"The exported cube has size {summary.get('size')}, expected {kind} points: {written}"
            )
    notes = [note] if note else []
    if summary and summary["zero_rows"] > summary["entries"] // 2:
        notes.append(
            f"{summary['zero_rows']} of {summary['entries']} rows are exactly 0 0 0: this does "
            "not look like a baked grade. Resolve 21.2.1.7 wrote 17-point data into a 33-point "
            "file here; check the LUT against a rendered frame before using it."
        )
    return json.dumps(
        {
            "item": _unique_id(item),
            "path": written,
            "lut_type": const,
            "bytes": os.path.getsize(written),
            "lut": summary,
            "verified": not any("baked grade" in n for n in notes),
            "notes": notes,
        },
        indent=2,
    )
