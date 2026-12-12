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
from ..resolve import _boilerplate, known_build_string
from .color import read_graph_nodes
from .lut_registry import require_lut_applied, set_lut_staged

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
