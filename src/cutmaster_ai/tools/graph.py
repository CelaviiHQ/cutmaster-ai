"""Color group graph tools — pre/post-clip node graphs and color group management."""

import json

from .. import addressing
from ..config import mcp
from ..errors import (
    AddressNotFound,
    InvalidAddress,
    ResolveError,
    WriteNotApplied,
    api_has,
    safe_resolve_call,
)
from ..resolve import _boilerplate, build_at_least, known_build_string
from ..safety.destructive import register_destructive
from .color import get_item, is_gradeable, read_graph_nodes, resolve_graph
from .lut_registry import require_lut_applied, set_lut_staged

register_destructive("remove_from_color_group", rating="medium")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _group_names(project) -> list[str]:
    return [g.GetName() for g in project.GetColorGroupsList() or []]


def _find_group(project, name: str):
    group = next((g for g in project.GetColorGroupsList() or [] if g.GetName() == name), None)
    if group is None:
        raise AddressNotFound(f"Color group '{name}' not found.", unresolved=[name])
    return group


def _group_graph(group, graph_type: str):
    """A fresh pre- or post-clip graph of ``group`` (graphs are never kept between calls)."""
    if graph_type not in ("pre", "post"):
        raise InvalidAddress("graph_type must be 'pre' or 'post'")
    graph = group.GetPreClipNodeGraph() if graph_type == "pre" else group.GetPostClipNodeGraph()
    if not graph:
        raise ResolveError(
            f"The color group has no {graph_type}-clip graph.",
            code="NO_NODE_GRAPH",
            category="not_applied",
        )
    return graph


def _timeline(project, ref: str):
    """The timeline named by ``ref`` (id or name), else the current one, without switching."""
    if ref:
        return addressing.resolve_timeline(project, ref)
    tl = project.GetCurrentTimeline()
    if not tl:
        raise AddressNotFound("No current timeline.", unresolved=["current timeline"])
    return tl


# ---------------------------------------------------------------------------
# Color group CRUD
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_create_color_group(name: str) -> str:
    """Create a new color group; the group list is read back to prove it exists.

    Args:
        name: Name for the color group.
    """
    _, project, _ = _boilerplate()
    before = _group_names(project)
    group = project.AddColorGroup(name)
    after = _group_names(project)
    if not group and len(after) <= len(before):
        raise WriteNotApplied(f"AddColorGroup refused '{name}' (does it already exist?).")
    if name not in after:
        raise WriteNotApplied(f"AddColorGroup returned a group but '{name}' is not in the list.")
    return json.dumps(
        {
            "requested": name,
            "groups_before": len(before),
            "groups_after": len(after),
            "verified": True,
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_delete_color_group(name: str) -> str:
    """Delete a color group by name; the group list is read back to prove it is gone.

    Args:
        name: Color group name.
    """
    _, project, _ = _boilerplate()
    group = _find_group(project, name)
    before = _group_names(project)
    ok = project.DeleteColorGroup(group)
    after = _group_names(project)
    if name in after or len(after) >= len(before):
        raise WriteNotApplied(f"DeleteColorGroup returned {ok!r} but '{name}' is still listed.")
    return json.dumps(
        {
            "deleted": name,
            "groups_before": len(before),
            "groups_after": len(after),
            "verified": True,
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_rename_color_group(group_name: str, new_name: str) -> str:
    """Rename a color group and read the name back; a name already in use is refused.

    Args:
        group_name: Current color group name.
        new_name: New name.
    """
    if not new_name or not str(new_name).strip():
        raise InvalidAddress("new_name must not be empty")
    _, project, _ = _boilerplate()
    group = _find_group(project, group_name)
    if new_name != group_name and new_name in _group_names(project):
        raise InvalidAddress(f"A color group named '{new_name}' already exists.")
    ok = group.SetName(new_name)
    read = group.GetName()
    if read != new_name or new_name not in _group_names(project):
        raise WriteNotApplied(f"SetName returned {ok!r} but the group reads back {read!r}.")
    return json.dumps(
        {"previous": group_name, "requested": new_name, "readback": read, "verified": True},
        indent=2,
    )


def _group_of(item) -> str | None:
    group = item.GetColorGroup() if api_has(item, "GetColorGroup") else None
    return group.GetName() if group else None


@mcp.tool
@safe_resolve_call
def cutmaster_get_item_color_group(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
) -> str:
    """Get the color group a timeline item belongs to (null when none).

    Args:
        item_index: 1-based item position on the track; ignored with timeline_item_id.
    """
    _, project, _ = _boilerplate()
    _, item = get_item(project, track_type, track_index, item_index, timeline_item_id)
    return json.dumps({"item": item.GetUniqueId(), "group": _group_of(item)}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_remove_from_color_group(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    timeline_item_id: str = "",
) -> str:
    """Remove a timeline item from its color group and read the membership back.

    The item keeps its own grade; the group's pre and post clip grades stop applying to it.

    Args:
        item_index: 1-based item position on the track; ignored with timeline_item_id.
    """
    _, project, _ = _boilerplate()
    _, item = get_item(project, track_type, track_index, item_index, timeline_item_id)
    before = _group_of(item)
    ok = item.RemoveFromColorGroup() if before else None
    after = _group_of(item)
    if after is not None:
        raise WriteNotApplied(f"RemoveFromColorGroup returned {ok!r} but the item is in '{after}'.")
    return json.dumps(
        {"item": item.GetUniqueId(), "was_in": before, "group": None, "verified": True}, indent=2
    )


@mcp.tool
@safe_resolve_call
def cutmaster_get_color_group_clips(
    group_name: str,
    timeline: str = "",
) -> str:
    """Get all timeline items assigned to a color group, with their unique ids.

    Args:
        group_name: Color group name.
        timeline: Timeline unique id or name (default: the current timeline).
    """
    _, project, _ = _boilerplate()
    group = _find_group(project, group_name)
    tl = _timeline(project, timeline)
    clips = group.GetClipsInTimeline(tl) or []
    rows = [{"id": c.GetUniqueId(), "name": c.GetName()} for c in clips]
    return json.dumps({"group": group_name, "clips": rows, "count": len(rows)}, indent=2)


# ---------------------------------------------------------------------------
# Pre-clip / post-clip node graphs
# ---------------------------------------------------------------------------


def _read_group_graph(group_name: str, graph_type: str) -> str:
    resolve, project, _ = _boilerplate()
    group = _find_group(project, group_name)
    data = read_graph_nodes(_group_graph(group, graph_type), resolve, project)
    return json.dumps({"graph": f"{graph_type}-clip", "group": group_name, **data}, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_get_pre_clip_graph(group_name: str) -> str:
    """Get the pre-clip node graph for a color group.

    Nodes report label, LUT and cache mode, plus ``enabled`` (Resolve 21.2+) and
    ``color`` (21.1.2+) where the build has them.

    Args:
        group_name: Color group name.
    """
    return _read_group_graph(group_name, "pre")


@mcp.tool
@safe_resolve_call
def cutmaster_get_post_clip_graph(group_name: str) -> str:
    """Get the post-clip node graph for a color group.

    Nodes report label, LUT and cache mode, plus ``enabled`` (Resolve 21.2+) and
    ``color`` (21.1.2+) where the build has them.

    Args:
        group_name: Color group name.
    """
    return _read_group_graph(group_name, "post")


@mcp.tool
@safe_resolve_call
def cutmaster_set_group_graph_lut(
    group_name: str,
    node_index: int,
    lut_path: str,
    graph_type: str = "pre",
) -> str:
    """Apply a LUT to a node in a color group's pre/post-clip graph and read it back.

    Returns ``{requested, set_form, readback, verified}`` (see ``cutmaster_set_lut``).

    Args:
        group_name: Color group name.
        node_index: 1-based node index.
        lut_path: Path to the LUT file.
        graph_type: 'pre' for pre-clip, 'post' for post-clip.
    """
    _, project, _ = _boilerplate()
    group = _find_group(project, group_name)
    graph = _group_graph(group, graph_type)
    outcome = require_lut_applied(set_lut_staged(graph, node_index, lut_path, project=project))
    return json.dumps(
        {
            "requested": outcome["requested"],
            "set_form": outcome["set_form"],
            "readback": outcome["readback"],
            "verified": outcome["verified"],
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_add_group_graph_node(
    group_name: str,
    graph_type: str = "pre",
) -> str:
    """Not supported: no Resolve build creates nodes through the scripting API.

    ``Graph.AddNode`` is absent on 21.0 and in the 21.2.1 API. This tool stays one
    release and raises that error (deprecated, to be removed). Use
    ``cutmaster_apply_grade_from_drx`` with a node-structure .drx instead.

    Args:
        group_name: Color group name.
        graph_type: 'pre' for pre-clip, 'post' for post-clip.
    """
    _, project, _ = _boilerplate()
    graph = _group_graph(_find_group(project, group_name), graph_type)
    present = api_has(graph, "AddNode")
    build = known_build_string() or "unknown"
    raise ResolveError(
        f"Graph.AddNode {'appeared on' if present else 'does not exist on'} build {build}"
        + ("; its behaviour is unverified and this tool does not call it." if present else "."),
        code="NOT_SUPPORTED_BY_API",
        category="unsupported",
        remediation="Use cutmaster_apply_grade_from_drx with a node-structure .drx.",
    )


# ---------------------------------------------------------------------------
# Tool scan across graphs (plain function; L1's Magic Mask finder wraps it)
# ---------------------------------------------------------------------------


def _node_tools(graph) -> list[tuple[int, list]]:
    rows = []
    for i in range(1, int(graph.GetNumNodes() or 0) + 1):
        tools = graph.GetToolsInNode(i) or []
        if tools:
            rows.append((i, list(tools)))
    return rows


def scan_graph_tools(
    project,
    items=None,
    *,
    frame_range: tuple[int, int] | None = None,
    include_groups: bool = True,
    include_timeline: bool = True,
    allow_unsafe: bool = False,
) -> dict:
    """``GetToolsInNode`` over item, color-group pre and post, and timeline graphs.

    ``items`` defaults to every video item of the current timeline; ``frame_range`` is
    ``(start, end)`` in timeline frames and keeps the items that overlap it.  Returns
    ``{found: [{graph, item_id, group, node_index, tools}], skipped: [{item_id, reason}],
    notes}``; only nodes that list at least one tool appear.  ``GetToolsInNode`` and
    ``GetNumNodes`` under-report OpenFX-only nodes, so an empty result is not proof that a
    Magic Mask is absent.  On a Resolve older than 21 it is refused unless ``allow_unsafe``
    (it crashed 19.1.3 on some graphs).  Every graph is fetched fresh.
    """
    if not allow_unsafe and build_at_least("21.0") is not True:
        raise ResolveError(
            "GetToolsInNode crashed Resolve 19.1.3 on some graphs; it is refused below "
            "Resolve 21 (or when the build is unknown) unless allow_unsafe is set.",
            code="UNSAFE_BEFORE_21",
            category="unsupported",
        )
    tl = project.GetCurrentTimeline()
    if not tl:
        raise AddressNotFound("No current timeline.", unresolved=["current timeline"])
    if items is None:
        items = []
        for track in range(1, int(tl.GetTrackCount("video") or 0) + 1):
            items += tl.GetItemListInTrack("video", track) or []
    found: list[dict] = []
    skipped: list[dict] = []
    for item in items:
        uid = item.GetUniqueId()
        if frame_range is not None and not (
            item.GetStart() < frame_range[1] and item.GetEnd() > frame_range[0]
        ):
            continue
        if not is_gradeable(item):
            skipped.append(
                {"item_id": uid, "reason": "no node graph (generator, title or transition)"}
            )
            continue
        try:
            graph = resolve_graph(project, item, False, 1)
        except ResolveError as exc:
            skipped.append({"item_id": uid, "reason": str(exc)})
            continue
        found += [
            {"graph": "item", "item_id": uid, "group": None, "node_index": i, "tools": t}
            for i, t in _node_tools(graph)
        ]
    if include_groups:
        for group in project.GetColorGroupsList() or []:
            for kind in ("pre", "post"):
                graph = (
                    group.GetPreClipNodeGraph() if kind == "pre" else group.GetPostClipNodeGraph()
                )
                if not graph:
                    continue
                found += [
                    {
                        "graph": f"group_{kind}",
                        "item_id": None,
                        "group": group.GetName(),
                        "node_index": i,
                        "tools": t,
                    }
                    for i, t in _node_tools(graph)
                ]
    if include_timeline:
        graph = tl.GetNodeGraph()
        if graph:
            found += [
                {"graph": "timeline", "item_id": None, "group": None, "node_index": i, "tools": t}
                for i, t in _node_tools(graph)
            ]
    return {
        "found": found,
        "skipped": skipped,
        "notes": ["GetToolsInNode under-reports OpenFX-only nodes: an empty result is not proof"],
    }
