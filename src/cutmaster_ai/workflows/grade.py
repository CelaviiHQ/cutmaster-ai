"""Grade workflow — apply LUTs, adjust CDL, copy grades, and save stills.

Compound tools for common color grading workflows.  LUT paths are stored master-relative
(the form ``SetLUT`` resolves and ``GetLUT`` reports) and applied through ``set_lut_staged``.
A node graph is always fetched fresh: a Graph is invalid after a DRX apply.
"""

import contextlib
import datetime
import json
import os
from pathlib import Path

from .. import addressing, context, readback
from ..compat import get_setting, set_settings
from ..config import mcp
from ..errors import (
    AddressNotFound,
    ConfirmationRequired,
    InvalidAddress,
    ResolveError,
    api_has,
    safe_resolve_call,
)
from ..resolve import _boilerplate
from ..safety.destructive import register_destructive
from ..tools.color import (
    _auto_color_state,
    _fingerprints,
    _item_group,
    _version_name,
    apply_grade_checked,
    copy_grades_checked,
    get_item,
    grab_still_checked,
    is_gradeable,
    parse_cdl,
    pick_gradeable_item,
    read_graph_nodes,
    resolve_graph,
    set_cdl_checked,
)
from ..tools.lut_files import attenuate_lut_checked
from ..tools.lut_registry import (
    get_cst_lut_for_camera,
    master_lut_candidates,
    master_lut_dir,
    set_lut_staged,
)
from ..tools.timeline_items import _version_state

register_destructive(
    "copy_grade_to_all",
    rating="high",
    snapshot="project",
    confirm=True,
    trap="TimelineItem.CopyGrades",
)

# ---------------------------------------------------------------------------
# Camera format → built-in Resolve CST LUT mapping
# ---------------------------------------------------------------------------
# Paths are relative to Resolve's master LUT folder: that is what SetLUT resolves and
# GetLUT reports.  ``master_lut_path`` turns one into a file on this machine.

CAMERA_CST_LUTS: dict[str, str] = {
    # Sony
    "sony-slog3": "Sony/SLog3SGamut3.CineToLC-709TypeA.cube",
    "sony-slog3-lc709": "Sony/SLog3SGamut3.CineToLC-709.cube",
    "sony-slog3-slog2": "Sony/SLog3SGamut3.CineToSLog2-709.cube",
    "sony-slog3-cine709": "Sony/SLog3SGamut3.CineToCine+709.cube",
    # ARRI
    "arri-logc": "Arri/Arri Alexa LogC to Rec709.dat",
    # Blackmagic
    "braw-4k": "Blackmagic Design/Blackmagic 4K Film to Rec709.cube",
    "braw-46k": "Blackmagic Design/Blackmagic 4.6K Film to Rec709.cube",
    "braw-pocket4k": "Blackmagic Design/Blackmagic Pocket 4K Film to Extended Video v4.cube",
    "braw-pocket6k": "Blackmagic Design/Blackmagic Pocket 6K Film to Extended Video v4.cube",
    "braw-gen5": "Blackmagic Design/Blackmagic Gen 5 Film to Extended Video.cube",
    # RED
    "red-log3g10": "RED/RWG_Log3G10_to_REC709_BT1886_with_LOW_CONTRAST_and_R_3_Soft_size_33.cube",
    # DJI (older cameras with standard D-Log)
    "dji-dlog-phantom4": "DJI/DJI_Phantom4_DLOG2Rec709.cube",
    "dji-dlog-x7": "DJI/DJI_X7_DLOG2Rec709.cube",
    # DJI Osmo Pocket 3 (D-Log M): shipped in Resolve's master folder since 21.0
    "dji-osmo-pocket-3": "DJI/DJI OSMO Pocket 3 D-Log M to Rec.709 V1.cube",
    # Panasonic
    "panasonic-vlog": "Panasonic/V-Log to V-709.cube",
    # Olympus
    "olympus-omlog400": "Olympus/Olympus OM-Log400_to_BT.709_v1.0.cube",
    # Samsung
    "samsung-log": "Samsung/Samsung Log to Rec709.cube",
}

# Cameras that require manual CST (no built-in Resolve LUT exists for them).
# These cameras use newer/proprietary log formats not yet in Resolve's library.
# For these, users should apply the Color Space Transform OFX to node 5 manually,
# or install manufacturer LUTs and pass the path via cst_lut_path.
CAMERA_MANUAL_CST: dict[str, dict] = {
    # DJI D-Log M — newer format used by Mini 3 Pro, Mini 4 Pro, Air 3, Mavic 3, Avata 2.
    # NOT the same as D-Log.  (The Osmo Pocket 3 has a LUT in Resolve's own master folder:
    # see CAMERA_CST_LUTS["dji-osmo-pocket-3"].)
    "dji-dlog-m": {
        "cameras": ["Mini 3 Pro", "Mini 4 Pro", "Air 3", "Mavic 3", "Avata 2"],
        "resolve_cst": {
            "input_color_space": "DJI D-Gamut",
            "input_gamma": "D-Log M",
        },
        "lut_url": "https://www.dji.com/downloads/video/D-Log-M-LUT",
        "note": (
            "D-Log M is supported in Resolve's Color Space Transform OFX (Resolve 18.5+). "
            "In node 5: Effects > Color Space Transform > Input: DJI D-Gamut / D-Log M. "
            "Or download the official DJI D-Log M LUTs and pass cst_lut_path."
        ),
    },
    # Insta360 — uses a proprietary log profile. No Resolve CST OFX support.
    "insta360": {
        "cameras": ["X4", "X3", "X2", "Ace Pro", "Ace", "GO 3", "ONE RS"],
        "resolve_cst": None,
        "lut_url": "https://www.insta360.com/download/insta360-x4",
        "note": (
            "Insta360 Log is not in Resolve's Color Space Transform library. "
            "Download the official Insta360 LUT pack from insta360.com, "
            "install it to ~/Library/.../DaVinci Resolve/LUT/, "
            "then pass the path as cst_lut_path."
        ),
    },
    # GoPro — Protune is a mild log-like profile, not a true log format.
    "gopro": {
        "cameras": ["GoPro Hero 12/11/10/9/8 (Protune flat)"],
        "resolve_cst": {
            "input_color_space": "Rec.709",
            "input_gamma": "GoPro Protune Flat",
        },
        "lut_url": "https://community.gopro.com/s/article/How-to-Download-GoPro-LUTs",
        "note": (
            "GoPro Protune Flat is supported in Resolve's CST OFX. "
            "Alternatively download official GoPro LUTs from the GoPro Community Hub."
        ),
    },
    # iPhone ProRes Log (iPhone 15 Pro, 16 Pro)
    "iphone-log": {
        "cameras": ["iPhone 15 Pro", "iPhone 16 Pro"],
        "resolve_cst": {
            "input_color_space": "Apple Log",
            "input_gamma": "Apple Log",
        },
        "lut_url": "https://support.apple.com/downloads/luts",
        "note": (
            "Apple Log is supported in Resolve's Color Space Transform OFX (Resolve 18+). "
            "In node 5: Effects > Color Space Transform > Input Color Space: Apple Log. "
            "Or use Apple's official LUTs from developer.apple.com/download/all/."
        ),
    },
}

# Alias expansions so users can type natural names
_CAMERA_ALIASES: dict[str, str] = {
    # Sony
    "slog3": "sony-slog3",
    "s-log3": "sony-slog3",
    "sony fx3": "sony-slog3",
    "sony fx6": "sony-slog3",
    "sony fx9": "sony-slog3",
    "sony fx30": "sony-slog3",
    "sony a7": "sony-slog3",
    "sony a7s": "sony-slog3",
    "sony a1": "sony-slog3",
    "sony zv-e1": "sony-slog3",
    # ARRI
    "arri alexa": "arri-logc",
    "logc": "arri-logc",
    "log-c": "arri-logc",
    "alexa": "arri-logc",
    # Blackmagic
    "blackmagic": "braw-4k",
    "bmpcc4k": "braw-pocket4k",
    "bmpcc6k": "braw-pocket6k",
    "pocket 4k": "braw-pocket4k",
    "pocket 6k": "braw-pocket6k",
    # RED
    "red": "red-log3g10",
    "red komodo": "red-log3g10",
    "red monstro": "red-log3g10",
    # DJI legacy D-Log
    "dji": "dji-dlog-phantom4",
    "dji phantom": "dji-dlog-phantom4",
    "dji phantom4": "dji-dlog-phantom4",
    "dji x7": "dji-dlog-x7",
    # DJI D-Log M (manual CST; the Osmo Pocket 3 is built in)
    "dji-dlogm": "dji-dlog-m",
    "dlog-m": "dji-dlog-m",
    "dlogm": "dji-dlog-m",
    "osmo pocket 3": "dji-osmo-pocket-3",
    "osmo pocket": "dji-osmo-pocket-3",
    "dji mini 3": "dji-dlog-m",
    "dji mini 4": "dji-dlog-m",
    "dji mini3": "dji-dlog-m",
    "dji mini4": "dji-dlog-m",
    "dji air 3": "dji-dlog-m",
    "dji mavic 3": "dji-dlog-m",
    "mavic 3": "dji-dlog-m",
    "avata 2": "dji-dlog-m",
    # Insta360
    "insta360 x4": "insta360",
    "insta360 x3": "insta360",
    "insta360 x2": "insta360",
    "insta360 ace": "insta360",
    "insta360 go": "insta360",
    "x4": "insta360",
    "x3": "insta360",
    # GoPro
    "gopro hero": "gopro",
    "protune": "gopro",
    # iPhone
    "iphone": "iphone-log",
    "apple log": "iphone-log",
    "iphone 15 pro": "iphone-log",
    "iphone 16 pro": "iphone-log",
    # Panasonic
    "vlog": "panasonic-vlog",
    "v-log": "panasonic-vlog",
    "lumix": "panasonic-vlog",
    "gh5": "panasonic-vlog",
    "gh6": "panasonic-vlog",
    "s5": "panasonic-vlog",
    # Olympus / OM System
    "olympus": "olympus-omlog400",
    "om system": "olympus-omlog400",
    "omlog": "olympus-omlog400",
    # Samsung
    "samsung": "samsung-log",
    "samsung log": "samsung-log",
}

# Film look LUTs (node 6 defaults when no custom LUT provided), master-relative
FILM_LOOK_LUTS: dict[str, str] = {
    "kodak2383": "Film Looks/Rec709 Kodak 2383 D65.cube",
    "fuji3513-d55": "Film Looks/Rec709 Fujifilm 3513DI D55.cube",
    "fuji3513-d60": "Film Looks/Rec709 Fujifilm 3513DI D60.cube",
    "fuji3513-d65": "Film Looks/Rec709 Fujifilm 3513DI D65.cube",
}

# DECSFILM custom LUT (installed to the user folder; the package does not ship it)
_USER_LUT_BASE = os.path.expanduser(
    "~/Library/Application Support/Blackmagic Design/DaVinci Resolve/LUT"
)
DECSFILM_LUT = f"{_USER_LUT_BASE}/CutMaster/DECSFILM.cube"

# 6-node structure labels
_NODE_LABELS = ["WB", "EXP", "SAT", "CURVES", "CST", "LUT"]

# Node tree captured from Resolve (L4-R-033): six serial nodes labelled as above, node 6 Key
# Output Gain 0.20.  It is a Resolve capture, not something this package writes; until it is
# added the tree is built by the degraded strategies.
LOG6_TEMPLATE = Path(__file__).resolve().parent.parent / "tools" / "_grade_templates" / "log6.drx"
_TEMPLATE_GAIN = 0.20
#: L4-W-006: a node's Key Output Gain cannot be set through the API, so a gain other than the
#: template's is approximated by blending the look LUT toward identity.  That the blend equals the
#: Key tab gain is an inference until one person compares frames in the UI (api_verification.md);
#: until then ``lut_gain_applied`` stays false for that route.  Flip this when the check passes.
ATTENUATION_EQUIVALENCE_VERIFIED = False


def master_lut_path(rel: str) -> str:
    """Absolute path of a master-relative LUT on this machine (its default place if absent)."""
    root = master_lut_dir() or master_lut_candidates()[0]
    return str(root / rel)


def _lut_file(form: str) -> str:
    """An existing file for a LUT given master-relative or absolute, else ''."""
    path = form if os.path.isabs(form) else master_lut_path(form)
    return path if os.path.isfile(path) else ""


# ---------------------------------------------------------------------------
# Quick grade, batch LUT, copy grade
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_quick_grade(
    lut_path: str = "",
    node_label: str = "LUT",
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
    grab_still: bool = False,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    node_index: int = 1,
    timeline_item_id: str = "",
) -> str:
    """Apply a LUT and/or CDL to a clip's node in one step and report what Resolve took.

    This workflow:
    1. Gets the item's node graph (the first gradeable clip when item 0 is a title or transition)
    2. Applies a LUT to the node (if lut_path provided)
    3. Sets CDL values (if non-default values provided)
    4. Labels the node (Resolve 21.1.2 or newer)
    5. Optionally grabs a still to the gallery

    Each action reports what was requested, what Resolve read back and whether they match.

    Args:
        lut_path: Path to a LUT file (.cube, .3dl). Skip if empty.
        node_label: Label for the graded node.
        slope_r/g/b: CDL slope (gain) values.
        offset_r/g/b: CDL offset values.
        power_r/g/b: CDL power (gamma) values.
        saturation: CDL saturation.
        grab_still: Grab a still of the result to the gallery.
        track_type: Track type.
        track_index: 1-based track index.
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        node_index: 1-based node the LUT, CDL and label go to.
        timeline_item_id: Unique id of the clip (wins over the track/index).
    """
    _, project, _ = _boilerplate()
    _, item, note = pick_gradeable_item(
        project, track_type, track_index, item_index, timeline_item_id
    )
    actions: dict = {}

    if lut_path:
        out = set_lut_staged(resolve_graph(project, item), node_index, lut_path, project=project)
        actions["lut"] = {
            k: out[k] for k in ("requested", "set_form", "readback", "verified", "applied")
        }

    cdl = {
        "slope": (slope_r, slope_g, slope_b),
        "offset": (offset_r, offset_g, offset_b),
        "power": (power_r, power_g, power_b),
    }
    identity = {"slope": (1.0,) * 3, "offset": (0.0,) * 3, "power": (1.0,) * 3}
    if cdl != identity or saturation != 1.0:
        actions["cdl"] = set_cdl_checked(
            item, node_index, cdl["slope"], cdl["offset"], cdl["power"], saturation
        )

    graph = resolve_graph(project, item)
    if api_has(graph, "SetNodeLabel"):
        graph.SetNodeLabel(node_index, node_label)
        read = graph.GetNodeLabel(node_index)
        actions["label"] = {
            "requested": node_label,
            "readback": read,
            "verified": read == node_label,
        }
    else:
        actions["label"] = {
            "requested": node_label,
            "label_applied": False,
            "reason": "SetNodeLabel needs Resolve 21.1.2",
        }

    if grab_still:
        actions["still"] = grab_still_checked(project)

    failed = [
        k for k, v in actions.items() if v.get("applied") is False or v.get("verified") is False
    ]
    return json.dumps(
        {
            "clip": item.GetName(),
            "id": item.GetUniqueId(),
            "actions": actions,
            "failed": failed,
            "notes": [note] if note else [],
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_batch_apply_lut(
    lut_path: str,
    track_type: str = "video",
    track_index: int = 1,
    item_indices: list[int] | None = None,
    node_index: int = 1,
    item_ids: list[str] | None = None,
) -> str:
    """Apply a LUT to multiple clips at once; each item's row says why it failed.

    Targets are validated before anything is written (one bad index refuses the call).
    Titles, generators and transitions have no node graph; they are skipped and listed. The
    first clip stages the LUT under Resolve's master LUT folder if needed and the form that
    worked is reused for the rest.

    Args:
        lut_path: Path to the LUT file.
        track_type: Track type.
        track_index: 1-based track index.
        item_indices: 1-based item positions on the track. Applies to all clips if omitted.
        node_index: 1-based node index to apply the LUT to.
        item_ids: Unique ids of items (used instead of the indices).
    """
    _, project, _ = _boilerplate()
    tl = project.GetCurrentTimeline()
    if not tl:
        raise AddressNotFound("No current timeline.", unresolved=["current timeline"])
    if item_ids:
        items = addressing.resolve_items(tl, item_ids)
    elif item_indices is not None:
        if not item_indices:
            raise InvalidAddress("item_indices is empty")
        items = [addressing.resolve_item(tl, (track_type, track_index, i)) for i in item_indices]
    else:
        items = tl.GetItemListInTrack(track_type, track_index) or []
        if not items:
            raise InvalidAddress(f"No items on {track_type} track {track_index}.")
    if os.path.isabs(lut_path) and not os.path.isfile(lut_path):
        raise InvalidAddress(f"LUT file not found: {lut_path}")
    rows, applied, form = [], 0, lut_path
    for item in items:
        row = {"item": item.GetName(), "id": item.GetUniqueId(), "ok": False, "reason": None}
        if not is_gradeable(item, track_type):
            row["reason"] = f"skipped: a {addressing.classify_item(item)} has no node graph"
        else:
            out = set_lut_staged(resolve_graph(project, item), node_index, form, project=project)
            row["ok"] = bool(out["applied"])
            if out["applied"]:
                applied += 1
                form = out["set_form"] or form
            else:
                row["reason"] = f"SetLUT refused (tried {[s.get('step') for s in out['steps']]})"
        rows.append(row)
    return json.dumps(
        {"lut": lut_path, "applied": applied, "total": len(items), "items": rows}, indent=2
    )


@mcp.tool
@safe_resolve_call
def cutmaster_copy_grade_to_all(
    source_item_index: int = 1,
    track_type: str = "video",
    track_index: int = 1,
    confirm: bool = False,
    source_item_id: str = "",
) -> str:
    """Copy the current node-stack layer's grade from one clip to all other clips on the track.

    DESTRUCTIVE: ``CopyGrades`` replaces every target's whole graph and creates no version.
    Without ``confirm=True`` this lists the targets and refuses. With it each target first
    gets a new version ("copied <time>") that receives the copy, and its original grade stays
    in the version reported as ``restore_version``; items with no node graph are skipped.

    Args:
        source_item_index: 1-based item position of the source clip on the track.
        track_type: Track type.
        track_index: 1-based track index.
        confirm: Must be True to write.
        source_item_id: Unique id of the source clip (wins over the index).
    """
    resolve, project, _ = _boilerplate()
    tl, source = get_item(project, track_type, track_index, source_item_index, source_item_id)
    sid = source.GetUniqueId()
    items = tl.GetItemListInTrack(track_type, track_index) or []
    targets = [i for i in items if i.GetUniqueId() != sid]
    if not targets:
        raise InvalidAddress("No other clips on this track to copy to.")
    if not confirm:
        rows = [
            {"id": t.GetUniqueId(), "name": t.GetName(), "version": _version_name(t)}
            for t in targets
        ]
        raise ConfirmationRequired(
            "CopyGrades replaces each target's whole graph. Targets:\n"
            + json.dumps(rows, indent=2)
            + "\nCall again with confirm=True."
        )
    result = copy_grades_checked(project, resolve, source, targets)
    result["source_name"] = source.GetName()
    return json.dumps(result, indent=2)


# ---------------------------------------------------------------------------
# Log footage 6-node grading workflow
# ---------------------------------------------------------------------------


def _resolve_camera_format(camera: str) -> tuple[str | None, bool]:
    """Resolve a camera name/alias to a CST LUT key or manual-CST key.

    Returns (key, is_manual) where is_manual=True means no built-in LUT
    exists and the user must apply the Color Space Transform OFX manually.
    """
    key = camera.lower().strip()

    # Explicit skip
    if key in ("none", "manual", "skip", ""):
        return None, True

    # Direct match in LUT library
    if key in CAMERA_CST_LUTS:
        return key, False

    # Direct match in manual-CST table
    if key in CAMERA_MANUAL_CST:
        return key, True

    # Alias lookup
    alias_target = _CAMERA_ALIASES.get(key)
    if alias_target:
        if alias_target in CAMERA_MANUAL_CST:
            return alias_target, True
        return alias_target, False

    # Partial / fuzzy match — check aliases
    for alias, target in _CAMERA_ALIASES.items():
        if alias in key or key in alias:
            if target in CAMERA_MANUAL_CST:
                return target, True
            return target, False

    return None, True  # unknown camera → treat as manual


def _labels(graph, count: int) -> list:
    return [graph.GetNodeLabel(i) for i in range(1, count + 1)]


def _label_nodes(graph, count: int) -> bool:
    """Set the six labels natively (Resolve 21.1.2+) on the nodes that exist; read all back."""
    for i, label in enumerate(_NODE_LABELS[:count], start=1):
        graph.SetNodeLabel(i, label)
    return _labels(graph, count) == _NODE_LABELS[:count]


def _build_log_tree(project, resolve, item, template=None) -> dict:
    """Build the six-node log structure on one clip; every claim is read back.

    Strategies, in order.  **B**: apply the node-tree template through ``apply_grade_checked``
    (it fetches the graph again) and read 6 nodes with the expected labels.  **B+**: the same,
    with labels repaired natively by ``SetNodeLabel`` (Resolve 21.1.2+).  **C**: keep the nodes
    that exist and label them where possible (``structure_built`` false).  **D**: nothing
    available.  ``Graph.AddNode`` exists on no build, so no strategy adds nodes.
    Returns the record plus ``graph``, a graph fetched after the last write.
    """
    template = Path(template) if template else LOG6_TEMPLATE
    can_label = api_has(resolve_graph(project, item), "SetNodeLabel")
    warnings: list[str] = []
    record: dict = {
        "strategy": "D",
        "structure_built": False,
        "nodes_expected": len(_NODE_LABELS),
        "new_version": None,
        "restore_version": None,
        "labels_applied": None,
    }
    built = False
    if not template.is_file():
        warnings.append(
            "node template log6.drx is not installed: the six-node structure cannot be built "
            "through the API (Graph.AddNode does not exist)"
        )
    else:
        previous = _version_name(item)
        name = f"log6 {datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
        made = item.AddVersion(name, 0)
        if _version_name(item) != name:
            warnings.append(
                f"AddVersion returned {made!r} but the new version is not active; "
                "the template was not applied"
            )
        else:
            record["new_version"] = name
            record["restore_version"] = previous
            applied = apply_grade_checked(project, item, str(template), 0, resolve=resolve)
            if not applied["applied"]:
                warnings.append("ApplyGradeFromDRX returned False (is the Color page open?)")
            else:
                graph = applied["graph"]
                count = int(graph.GetNumNodes() or 0)
                if count != len(_NODE_LABELS):
                    warnings.append(f"the template produced {count} nodes, expected 6")
                elif _labels(graph, count) == _NODE_LABELS:
                    record.update(strategy="B", labels_applied=True)
                    built = True
                elif can_label:
                    record.update(strategy="B+", labels_applied=_label_nodes(graph, count))
                    built = True
                else:
                    record.update(strategy="B", labels_applied=False)
                    built = True
                    warnings.append(
                        "labels differ from WB EXP SAT CURVES CST LUT; SetNodeLabel needs 21.1.2"
                    )
    graph = resolve_graph(project, item)  # fresh after any write
    count = int(graph.GetNumNodes() or 0)
    if built:
        record["structure_built"] = True
    elif count >= 1:
        record["strategy"] = "C"
        record["labels_applied"] = _label_nodes(graph, min(count, 6)) if can_label else False
        warnings.append(f"structure not built: {count} node(s) kept")
    graph = resolve_graph(project, item)
    count = int(graph.GetNumNodes() or 0)
    record.update(
        nodes_actual=count, labels_actual=_labels(graph, count), warnings=warnings, graph=graph
    )
    return record


def _key_tab_hint(lut_gain: float) -> str:
    return f"select node 6 > Key tab > Key Output Gain = {lut_gain:.2f}"


def _lut_gain_route(record: dict, look_file: str, lut_gain: float) -> dict:
    """How node 6's strength follows ``lut_gain`` (L4-W-006), decided before anything is written.

    The template carries Key Output Gain 0.20 on node 6; a graph kept without the template is
    assumed to have the default 1.0.  ``strength`` is the share of that gain the request needs:
    ``lut_gain / base``.  Routes: ``template`` (the template's gain is what was asked for),
    ``attenuated_lut`` (a ``.cube`` blended toward identity into ``MCP/``, applied to node 6 in
    place of the look) and ``none`` (the template gain stays; ``warnings`` says why).
    """
    from_template = bool(record["structure_built"] and record["strategy"] in ("B", "B+"))
    base = _TEMPLATE_GAIN if from_template else 1.0
    route = {
        "route": "none",
        "base_gain": base,
        "strength": None,
        "lut": "",
        "applied": False,
        "warnings": [],
    }
    if from_template and abs(lut_gain - _TEMPLATE_GAIN) < 1e-9:
        route.update(route="template", applied=True)
        return route
    hint = f"Key Output Gain not set by the API: {_key_tab_hint(lut_gain)}"
    if not look_file or record["nodes_actual"] < 6:
        route["warnings"].append(hint)
        return route
    strength = lut_gain / base
    if strength > 1.0 + 1e-9 or abs(strength - 1.0) < 1e-9:
        why = (
            f"lut_gain {lut_gain:.2f} is more than node 6 gives ({base:.2f}); a LUT cannot be amplified"
            if strength > 1.0
            else "the node already has this gain"
        )
        route["warnings"].append(f"{why}. {hint}")
        return route
    if os.path.splitext(look_file)[1].lower() != ".cube":
        route["warnings"].append(
            f"only a .cube look can be attenuated, so the look is applied at full strength. {hint}"
        )
        return route
    try:
        made = attenuate_lut_checked(look_file, strength, overwrite=True)
    except ResolveError as exc:
        route["warnings"].append(f"could not write an attenuated look ({exc}). {hint}")
        return route
    route.update(
        route="attenuated_lut",
        strength=round(strength, 6),
        lut=made["set_lut_path"],
        applied=ATTENUATION_EQUIVALENCE_VERIFIED,
    )
    route["warnings"].append(
        f"Key Output Gain {lut_gain:.2f} approximated: node 6 carries {made['set_lut_path']}, the "
        f"look blended to {strength:.0%} of the node's {base:.2f} gain. That this equals the Key tab "
        f"gain is unmeasured; for the exact value {_key_tab_hint(lut_gain)}"
    )
    return route


def _apply_cst_and_look(project, item, record: dict, cst_path: str, look_path: str) -> dict:
    """CST on node 5 and look LUT on node 6, where those nodes exist, through ``set_lut_staged``."""
    actions, warnings = [], []
    failed = False
    count = record["nodes_actual"]
    for node, path, what in ((5, cst_path, "CST"), (6, look_path, "look")):
        if not path:
            continue
        if count < node:
            warnings.append(f"{what} LUT not applied: the graph has {count} node(s), not {node}")
            failed = True
            continue
        out = set_lut_staged(resolve_graph(project, item), node, path, project=project)
        if out["applied"]:
            actions.append(f"{what} node ({node}): applied {os.path.basename(path)}")
        else:
            failed = True
            warnings.append(f"{what} LUT apply failed on node {node}: {out['requested']}")
    return {"actions": actions, "warnings": warnings, "failed": failed}


def _set_color_management(project, value: str = "Rec.709-A") -> dict:
    """Set the timeline and output colour space and report what Resolve reads back."""
    keys = {"colorSpaceTimeline": value, "colorSpaceOutput": value}
    before = {k: get_setting(project, k) for k in keys}
    written = set_settings(project, keys)
    after = {k: get_setting(project, k) for k in keys}
    return {
        "requested": keys,
        "before": before,
        "readback": after,
        "applied": bool(written),
        "verified": after == keys,
    }


def _resolve_cst(camera: str, cst_lut_path: str, warnings: list) -> tuple[str, dict | None, bool]:
    """``(file, manual_info, requested)``: the CST LUT file for node 5, if one applies."""
    if cst_lut_path:
        if os.path.isfile(cst_lut_path):
            return cst_lut_path, None, True
        warnings.append(f"cst_lut_path '{cst_lut_path}' not found — node 5 left empty.")
        return "", None, True
    key = camera.lower().strip()
    cam_key, is_manual = _resolve_camera_format(camera)
    if key in ("none", "manual", "skip", ""):
        return "", None, False
    if not is_manual and cam_key:
        rel = CAMERA_CST_LUTS.get(cam_key, "")
        found = _lut_file(rel)
        if not found:
            warnings.append(f"Expected LUT not found: {master_lut_path(rel)}. Node 5 left empty.")
        return found, None, True
    # Manual CST: the user's installed LUT library, or Resolve's own folder, may still have one
    library = get_cst_lut_for_camera(camera)
    if library and _lut_file(library):
        warnings.append(f"Using LUT from the CutMaster library: {os.path.basename(library)}")
        return _lut_file(library), None, False
    if cam_key and cam_key in CAMERA_MANUAL_CST:
        warnings.append(
            f"'{camera}' has no built-in Resolve CST LUT. Install one with "
            f"cutmaster_install_lut_file() or see 'manual_cst_instructions' for node 5."
        )
        return "", CAMERA_MANUAL_CST[cam_key], False
    warnings.append(
        f"Camera '{camera}' not recognised. Node 5 (CST) left empty. Apply Color Space "
        f"Transform OFX manually, or pass cst_lut_path."
    )
    return "", None, False


def _resolve_look(look_lut: str, warnings: list) -> tuple[str, bool]:
    """``(file, requested)`` for the node-6 look LUT."""
    key = look_lut.lower().strip()
    if key in ("none", "skip", ""):
        return "", False
    if key == "decsfilm":
        if os.path.isfile(DECSFILM_LUT):
            return DECSFILM_LUT, True
        warnings.append(
            f"look_lut='decsfilm' not found at {DECSFILM_LUT}: DECSFILM is not shipped with "
            f"CutMaster. Install it there, choose another look, or pass 'none'."
        )
        return "", True
    if key in FILM_LOOK_LUTS:
        found = _lut_file(FILM_LOOK_LUTS[key])
        if not found:
            warnings.append(f"Look LUT not found: {master_lut_path(FILM_LOOK_LUTS[key])}")
        return found, True
    if os.path.isabs(look_lut) and os.path.isfile(look_lut):
        return look_lut, True
    warnings.append(
        f"Look LUT '{look_lut}' not found. Built-ins: decsfilm, "
        f"{', '.join(FILM_LOOK_LUTS.keys())}. Or pass an absolute .cube path."
    )
    return "", True


@mcp.tool
@safe_resolve_call
def cutmaster_setup_log_grade(
    camera: str = "sony-slog3",
    look_lut: str = "decsfilm",
    lut_gain: float = 0.20,
    cst_lut_path: str = "",
    apply_to_all: bool = False,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    set_color_management: bool = True,
    timeline_item_id: str = "",
    stay_on_color_page: bool = False,
) -> str:
    """Set up the 6-node log footage grading structure on a clip or all clips.

    Works with ANY camera that shoots in a log profile — Sony, ARRI, Blackmagic,
    RED, DJI (both D-Log and D-Log M), Panasonic, Olympus, Samsung, iPhone,
    GoPro, Insta360, and more. Natural camera names and aliases all work.

    Node structure:
      Node 1 — WB     (White Balance via Offset wheel)
      Node 2 — EXP    (Exposure via Lift/Gamma/Gain)
      Node 3 — SAT    (Saturation)
      Node 4 — CURVES (S-curve contrast + Hue vs Sat)
      Node 5 — CST    (Log → Rec.709 Color Space Transform)
      Node 6 — LUT    (Film look at reduced gain, ~0.15–0.25)

    Nodes 1-4 work in Log space for maximum dynamic range. Node 5 converts to
    Rec.709. Node 6 is the 'icing on the cake' — subtle, tasteful, not destructive.

    Cameras with built-in Resolve LUTs (CST applied automatically):
      Sony     — 'slog3', 'sony fx3', 'sony a7s', 'zv-e1', etc.
      ARRI     — 'arri-logc', 'alexa'
      BMD      — 'bmpcc4k', 'bmpcc6k', 'braw-4k', 'braw-46k', 'braw-gen5'
      RED      — 'red', 'red komodo', 'red monstro'
      DJI legacy — 'dji', 'dji phantom4', 'dji x7'
      DJI Osmo Pocket 3 (D-Log M) — 'osmo pocket 3' (LUT ships in Resolve's own folder)
      Panasonic — 'vlog', 'gh5', 'gh6', 's5', 'lumix'
      Olympus  — 'olympus', 'om system', 'omlog'
      Samsung  — 'samsung', 'samsung-log'

    Cameras requiring manual CST (node 5 left for you, instructions provided):
      DJI D-Log M — 'dji mini 4', 'mavic 3', 'air 3', 'avata 2'
      Insta360    — 'insta360', 'x4', 'x3', 'insta360 ace'
      GoPro       — 'gopro', 'gopro hero', 'protune'
      iPhone      — 'iphone', 'iphone 16 pro', 'apple log'

    The node tree is built by applying a Resolve-captured template .drx, then the node
    count and labels are read back: ``strategy`` says which route ran and
    ``structure_built`` is true only when six nodes were read. Without the template the
    existing nodes are kept (and labelled on Resolve 21.1.2+) and the missing structure is
    reported. The result's ``ok`` is false when the structure or a requested LUT is missing.

    Args:
        camera: Camera name or log format key. Natural names work (see above).
                Use 'none' or 'manual' to skip CST entirely.
        look_lut: Look LUT for node 6:
                  'decsfilm' — DECSFILM.cube (your custom LUT, installed)
                  'kodak2383', 'fuji3513-d55', 'fuji3513-d60', 'fuji3513-d65'
                  Or an absolute .cube file path. Use 'none' to skip.
        lut_gain: Strength of the look on node 6 (0.0–1.0). Default 0.20, which is the Key
                  Output Gain the node template carries. The API cannot set that gain, so any
                  other value up to 0.20 is approximated by blending a .cube look toward
                  identity and applying that copy (``lut_gain_route`` "attenuated_lut"); the
                  blend is not proven equal to the Key-tab gain, so ``lut_gain_applied`` stays
                  false and the Key-tab instruction is repeated. A larger value, or a look that
                  is not a .cube, keeps the template gain and says so.
        cst_lut_path: Override — absolute path to any .cube file to use as the CST.
                      Use this if you've downloaded the manufacturer's LUT
                      (e.g. DJI D-Log M LUT, Insta360 LUT, GoPro LUT).
        apply_to_all: True to apply to every clip on the track.
        track_type: Track type ('video').
        track_index: 1-based track index.
        item_index: 1-based item position on the track (ignored when apply_to_all=True).
        set_color_management: Set project timeline + output color space to Rec.709-A
                  (read back and reported in `color_management`).
        timeline_item_id: Unique id of the clip (wins over the track/index).
        stay_on_color_page: Leave Resolve on the Color page (default: put the page back).
    """
    if (
        isinstance(lut_gain, bool)
        or not isinstance(lut_gain, int | float)
        or not 0.0 <= lut_gain <= 1.0
    ):
        raise InvalidAddress("lut_gain must be a number from 0.0 to 1.0")
    resolve, project, _ = _boilerplate()
    tl = project.GetCurrentTimeline()
    if not tl:
        raise AddressNotFound("No current timeline open.", unresolved=["current timeline"])

    warnings_global: list[str] = []
    cst_file, manual_cst_info, cst_requested = _resolve_cst(camera, cst_lut_path, warnings_global)
    look_file, look_requested = _resolve_look(look_lut, warnings_global)

    skipped: list[dict] = []
    if apply_to_all:
        items = tl.GetItemListInTrack(track_type, track_index) or []
        if not items:
            raise InvalidAddress(f"No clips on {track_type} track {track_index}.")
        targets = []
        for it in items:
            if is_gradeable(it, track_type):
                targets.append(it)
            else:
                skipped.append(
                    {"id": it.GetUniqueId(), "reason": f"a {addressing.classify_item(it)}"}
                )
    else:
        _, it, note = pick_gradeable_item(
            project, track_type, track_index, item_index, timeline_item_id
        )
        targets = [it]
        if note:
            warnings_global.append(note)

    color_management = _set_color_management(project) if set_color_management else None
    if color_management and not color_management["verified"]:
        warnings_global.append(
            f"Colour management was not set to Rec.709-A: Resolve reads back "
            f"{color_management['readback']}. Check the name this build uses in "
            f"Project Settings > Color Management."
        )

    if stay_on_color_page:
        context.playback_guard(tl)
        readback.open_page_checked(resolve, "color")
        page_scope = contextlib.nullcontext()
    else:
        page_scope = context.restoring_page(resolve, "color", timeline=tl)

    results = []
    with page_scope:
        for item in targets:
            record = _build_log_tree(project, resolve, item)
            record.pop("graph")
            gain = _lut_gain_route(record, look_file, lut_gain)
            applied = _apply_cst_and_look(project, item, record, cst_file, gain["lut"] or look_file)
            applied["warnings"].extend(gain["warnings"])
            gain_applied = gain["applied"]
            missing = (cst_requested and not cst_file) or (look_requested and not look_file)
            ok = bool(record["structure_built"] and not applied["failed"] and not missing)
            results.append(
                {
                    "clip": item.GetName(),
                    "id": item.GetUniqueId(),
                    "ok": ok,
                    "actions": applied["actions"],
                    "warnings": record.pop("warnings") + applied["warnings"],
                    "lut_gain_applied": gain_applied,
                    "lut_gain_route": gain["route"],
                    "lut_strength": gain["strength"],
                    **record,
                }
            )

    output: dict = {
        "setup": "6-Node Log Grade",
        "ok": bool(results) and all(r["ok"] for r in results),
        "camera": camera,
        "cst_lut": os.path.basename(cst_file) if cst_file else "⚠ manual required",
        "look_lut": os.path.basename(look_file) if look_file else "none",
        "lut_gain": lut_gain,
        "clips_processed": len(results),
        "skipped": skipped,
        "results": results,
        "color_management": color_management,
        "global_notes": warnings_global,
        "next_steps": [
            "1. WB node: Use Offset wheel to center the vectorscope blob",
            "2. EXP node: Use Lift/Gamma/Gain wheels with Waveform (0=black, 100=white)",
            "3. SAT node: Bump Sat 50 → 60–70, use Hue vs Sat for individual colors",
            "4. CURVES node: Draw an S-curve (highlights up, shadows down)",
            "5. CST node: Verify log → Rec.709 conversion matches your camera",
            f"6. LUT node: Key output gain = {lut_gain:.2f} — adjust in Key tab if needed",
        ],
    }

    # Detailed instructions for cameras that need manual CST
    if manual_cst_info:
        cst_block: dict = {
            "what": f"'{camera}' has no built-in Resolve LUT — apply CST manually to node 5.",
            "cameras_this_applies_to": manual_cst_info.get("cameras", []),
            "note": manual_cst_info.get("note", ""),
            "lut_download": manual_cst_info.get("lut_url", ""),
        }
        if manual_cst_info.get("resolve_cst"):
            cst_block["resolve_cst_settings"] = {
                "how": "Effects panel → search 'Color Space Transform' → drag onto node 5",
                **manual_cst_info["resolve_cst"],
            }
        output["manual_cst_instructions"] = cst_block

    return json.dumps(output, indent=2)


def _lut_entry(rel: str) -> dict:
    path = master_lut_path(rel)
    return {"set_lut_path": rel, "path": path, "exists": os.path.isfile(path)}


@mcp.tool
@safe_resolve_call
def cutmaster_list_cst_luts() -> str:
    """List all supported cameras and CST LUTs for the 6-node log grading workflow.

    Shows:
    - Cameras with automatic built-in Resolve LUTs (CST applied automatically), each with
      ``set_lut_path`` (the master-relative string SetLUT resolves) and the file on this machine
    - Cameras that need manual CST OFX setup, with exact settings and LUT download links
    - Available film look LUTs for node 6
    - Your custom DECSFILM LUT
    - All camera name aliases
    """
    builtin = {k: {**_lut_entry(rel), "mode": "automatic"} for k, rel in CAMERA_CST_LUTS.items()}

    manual = {}
    for key, info in CAMERA_MANUAL_CST.items():
        manual[key] = {
            "cameras": info.get("cameras", []),
            "mode": "manual — apply Color Space Transform OFX to node 5",
            "resolve_cst_settings": info.get("resolve_cst"),
            "lut_download": info.get("lut_url", ""),
            "note": info.get("note", ""),
        }

    film_looks = {k: _lut_entry(rel) for k, rel in FILM_LOOK_LUTS.items()}
    custom = {
        "decsfilm": {
            "path": DECSFILM_LUT,
            "exists": os.path.isfile(DECSFILM_LUT),
            "note": "not shipped with CutMaster; install it at this path to use look_lut='decsfilm'",
        }
    }

    return json.dumps(
        {
            "master_lut_dir": str(master_lut_dir()) if master_lut_dir() else None,
            "automatic_cst_cameras": builtin,
            "manual_cst_cameras": manual,
            "film_look_luts": film_looks,
            "custom_luts": custom,
            "camera_aliases": sorted(_CAMERA_ALIASES.keys()),
            "tip": (
                "Pass cst_lut_path to cutmaster_setup_log_grade to use any .cube file "
                "as the CST for cameras not listed here."
            ),
        },
        indent=2,
    )


# ---------------------------------------------------------------------------
# Probe a grade (L4-W-001)
# ---------------------------------------------------------------------------


def _graph_record(graph, resolve, project, item=None) -> dict:
    """``read_graph_nodes`` of a fresh graph, plus each node's CDL where ``GetCDL`` exists.

    ``cdl`` is ``unavailable`` where the build lacks ``GetCDL`` (21.2), and ``None`` for a graph
    that is not an item's (a group or timeline graph has no ``GetCDL``).
    """
    record = read_graph_nodes(graph, resolve, project)
    if item is not None:
        has_cdl = api_has(item, "GetCDL")
        for node in record["nodes"]:
            node["cdl"] = parse_cdl(item.GetCDL(node["index"])) if has_cdl else "unavailable"
        if not has_cdl:
            record["notes"].append("cdl: unavailable (needs 21.2)")
    return record


def probe_grade(project, resolve, item, layer_index: int = 1) -> dict:
    """Everything that describes one item's grade, read fresh and in one result (no writes).

    Item graph (per node: label, LUT, cache mode, and where the build has them ``enabled``,
    ``color`` and ``cdl``), auto-colour state, colour group with its pre and post graphs, the
    timeline graph, the grade versions, and ``fingerprint`` (node count, labels, LUTs and CDLs of
    each graph) to diff before and after a change.  Every graph is fetched for this call: a Graph
    held across an ``ApplyGradeFromDRX`` is invalid, so two probes around a change never compare
    through a stale object.
    """
    group = _item_group(item)
    result: dict = {
        "item": {"id": item.GetUniqueId(), "name": item.GetName()},
        "layer_index": layer_index,
        "graph": _graph_record(
            resolve_graph(project, item, False, layer_index), resolve, project, item
        ),
        "auto_color": _auto_color_state(item)
        if api_has(item, "GetAutoColorEnabled")
        else "unavailable",
        "color_group": None,
        "timeline_graph": _graph_record(resolve_graph(project, None, True), resolve, project),
        "versions": _version_state(item, 0),
    }
    if group:
        result["color_group"] = {
            "name": group.GetName(),
            "pre": _graph_record(group.GetPreClipNodeGraph(), resolve, project),
            "post": _graph_record(group.GetPostClipNodeGraph(), resolve, project),
        }
    result["fingerprint"] = _fingerprints(project, item, layer_index, group)
    return result


@mcp.tool
@safe_resolve_call
def cutmaster_probe_grade(
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    layer_index: int = 1,
    timeline_item_id: str = "",
) -> str:
    """Read everything about a clip's grade in one call: nodes, labels, LUTs, CDLs, colour group graphs, timeline graph and versions.

    Read-only. Per node: label, LUT, cache mode and, where the Resolve build has them, enabled
    (21.2), colour (21.1.2) and CDL (21.2); a field the build lacks is reported as unavailable,
    never defaulted. Also the auto-colour state, the colour group's pre and post clip graphs,
    the timeline graph, the current grade version and the version list, and ``fingerprint``: node
    count, labels, LUTs and CDLs to compare before and after a grade change. Graphs are read fresh
    on every call.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        layer_index: 1-based node-stack layer (1..nodeStackLayers).
        timeline_item_id: Unique id of the clip (wins over the track/index).
    """
    resolve, project, _ = _boilerplate()
    _, item, note = pick_gradeable_item(
        project, track_type, track_index, item_index, timeline_item_id
    )
    result = probe_grade(project, resolve, item, layer_index)
    if note:
        result["note"] = note
    return json.dumps(result, indent=2, default=str)
