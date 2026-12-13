"""Match a look: fit a grade from (raw frame, reference), write it on a new version, measure it (L7-O-013).

``cutmaster_match_look`` takes the folder ``cutmaster_generate_look_reference`` made (or a
reference image of your own), fits a CDL and a 3D LUT with ``utils/lookfit`` (colour statistics on
a coarse grid, never pixel pairs), adds a new grade version on the clip (a copy of the current
grade, so the previous version stays and can be loaded again), writes the CDL on a node or
installs the fitted ``.cube`` and applies it on that node, exports the graded frame at the same
timeline frame and reports how far it is from the reference, beside how far the raw frame was.

Resolve cannot add a node by script, so the look goes on an existing node (``node_index``, default
1); a node that already carries a grade stacks the look on top of it and a warning says so.
"""

from __future__ import annotations

import datetime
import json
import os
import shutil

from ..config import mcp
from ..errors import AddressNotFound, InvalidAddress, WriteNotApplied, safe_resolve_call
from ..intelligence.look_reference import DEFAULT_LOOKS_DIR, MANIFEST
from ..resolve import _boilerplate
from ..tools.color import pick_gradeable_item, resolve_graph, set_cdl_checked
from ..tools.lut_files import install_lut_checked
from ..tools.lut_registry import require_lut_applied, set_lut_staged
from ..tools.timeline_items import cutmaster_add_version, cutmaster_list_versions
from ..utils import lookfit, media, paths

MODES = ("auto", "cdl", "lut")
#: ``auto`` picks the LUT when it beats the CDL on the held-out half of the grid by this much.
AUTO_LUT_GAIN = 0.75
#: Flat-cell delta E between the clip with the target node cleared and the raw frame, above which a warning is raised.
PRE_CHECK_DELTA_E = 1.5


def _read_manifest(look_dir: str) -> dict:
    path = os.path.join(os.path.expanduser(look_dir), MANIFEST)
    if not os.path.isfile(path):
        raise AddressNotFound(
            f"No {MANIFEST} in {look_dir}.",
            remediation="Pass the folder cutmaster_generate_look_reference returned, or reference_path.",
        )
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def choose_mode(mode: str, report: dict) -> str:
    """``cdl`` or ``lut``: as asked, or for ``auto`` the LUT only when it clearly beats the CDL held out."""
    if mode in ("cdl", "lut"):
        return mode
    held = report.get("holdout") or {}
    if held and held["lut"]["delta_e_mean"] < AUTO_LUT_GAIN * held["cdl"]["delta_e_mean"]:
        return "lut"
    return "cdl"


def _export_frame(tl, frame: int, dest: str) -> str:
    """Export the viewer's output at an absolute timeline frame to ``dest`` (png)."""
    with media.captured_frames([frame], timeline=tl, format="png") as rows:
        row = rows[0]
        if "error" in row:
            raise media.FrameExportError(row["error"])
        shutil.copyfile(row["path"], dest)
    return dest


_IDENTITY_CDL = ((1.0, 1.0, 1.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), 1.0)


def _neutralize(item, graph, node_index: int) -> dict:
    """Make ``node_index`` hold no CDL and no LUT on the item's current version; say what it held.

    The new version is a copy of the old grade, so a node that carried a previous look (or a
    CDL) would otherwise stack under the new one.  ``SetLUT(node, "")`` clears a LUT and an
    identity ``SetCDL`` clears the CDL (both measured on 21.2.1.7).
    """
    cleared: dict = {}
    lut = (graph.GetLUT(node_index) or "").strip()
    if lut:
        if not graph.SetLUT(node_index, "") or (graph.GetLUT(node_index) or "").strip():
            raise WriteNotApplied(f"could not clear the LUT {lut!r} on node {node_index}")
        cleared["lut"] = lut
    held = set_cdl_checked(item, node_index, *_IDENTITY_CDL)
    if not held["applied"] or held["verified"] is False:
        raise WriteNotApplied(held["diagnosis"] or f"could not reset the CDL on node {node_index}")
    return cleared


def _write_look(
    item, graph, project, node_index: int, mode: str, fit: dict, look_dir: str, tag: str
) -> dict:
    """Write the CDL or the LUT of ``fit`` on one node and say what Resolve read back."""
    if mode == "cdl":
        cdl = fit["cdl"]
        out = set_cdl_checked(item, node_index, cdl.slope, cdl.offset, cdl.power, cdl.saturation)
        if not out["applied"]:
            raise WriteNotApplied(out["diagnosis"] or "SetCDL refused the fitted CDL")
        return {
            "kind": "cdl",
            "values": cdl.to_dict(),
            "verified": out["verified"],
            "readback": out["readback"],
        }
    name = f"cm-look-{tag}.cube"
    cube = os.path.join(look_dir, name)
    paths.write_atomically(cube, fit["lut"].to_cube(f"CutMaster look {tag}"))
    installed = install_lut_checked(cube, overwrite=True, project=project)
    outcome = require_lut_applied(
        set_lut_staged(graph, node_index, installed["set_lut_path"], project=project)
    )
    return {
        "kind": "lut",
        "cube": cube,
        "set_lut_path": installed["set_lut_path"],
        "verified": outcome["verified"],
        "readback": outcome["readback"],
    }


def match_look(
    look_dir: str = "",
    *,
    reference_path: str = "",
    raw_path: str = "",
    timeline_item_id: str = "",
    track_type: str = "video",
    track_index: int | None = None,
    item_index: int | None = None,
    frame: int | None = None,
    mode: str = "auto",
    node_index: int = 1,
    version_name: str = "",
    apply: bool = True,
    second_pass: bool = False,
    long_edge: int = lookfit.DEFAULT_LONG_EDGE,
    lut_size: int = 17,
) -> dict:
    """Plain function behind the tool: see ``cutmaster_match_look``."""
    if mode not in MODES:
        raise InvalidAddress(f"mode must be one of {MODES}, got {mode!r}")
    if second_pass and mode == "cdl":
        raise InvalidAddress("second_pass refits the residual into a LUT; use mode 'lut' or 'auto'")

    manifest = _read_manifest(look_dir) if look_dir else {}
    reference_path = reference_path or manifest.get("reference_path", "")
    if not reference_path or not os.path.isfile(os.path.expanduser(reference_path)):
        raise AddressNotFound(
            "Give look_dir (from cutmaster_generate_look_reference) or an existing reference_path."
        )
    reference_path = os.path.expanduser(reference_path)
    timeline_item_id = timeline_item_id or manifest.get("item_id", "")
    frame = frame if frame is not None else manifest.get("frame")
    raw_path = os.path.expanduser(raw_path or manifest.get("raw_path", ""))

    _, project, _ = _boilerplate()
    tl = project.GetCurrentTimeline()
    if not tl:
        raise AddressNotFound("No current timeline.")
    if manifest.get("timeline_id") and manifest["timeline_id"] != tl.GetUniqueId():
        raise AddressNotFound(
            f"The reference was made on timeline '{manifest.get('timeline')}', which is not the current one.",
            remediation="Make that timeline current first.",
        )
    if not (timeline_item_id or track_index or item_index):
        raise InvalidAddress(
            "Name the clip: timeline_item_id (or track_index and item_index), or pass a look_dir."
        )
    _, item, _ = pick_gradeable_item(
        project, track_type, track_index or 1, item_index or 1, timeline_item_id
    )
    start, end = int(item.GetStart()), int(item.GetEnd())
    if frame is None:
        frame = start + (end - start) // 2
    if not start <= frame < end:
        raise AddressNotFound(f"frame {frame} is outside the clip ({start}..{end - 1}).")

    out_dir = (
        os.path.expanduser(look_dir)
        if look_dir
        else paths.confine_output_path(
            os.path.join(DEFAULT_LOOKS_DIR, datetime.datetime.now().strftime("%Y%m%d-%H%M%S-match"))
        )
    )
    os.makedirs(out_dir, exist_ok=True)
    if not raw_path or not os.path.isfile(raw_path):
        raw_path = _export_frame(tl, frame, os.path.join(out_dir, "raw.png"))

    fit = lookfit.fit_look(raw_path, reference_path, long_edge=long_edge, lut_size=lut_size)
    chosen = "lut" if second_pass else choose_mode(mode, fit["report"])
    structure = lookfit.structure_report(raw_path, reference_path)
    paths.write_atomically(
        os.path.join(out_dir, "fit.cube"), fit["lut"].to_cube("CutMaster look fit")
    )
    result = {
        "look_dir": out_dir,
        "item_id": item.GetUniqueId(),
        "frame": frame,
        "mode_requested": mode,
        "mode": chosen,
        "fit": fit["report"],
        "cdl": fit["cdl"].to_dict(),
        "structure": structure,
        "applied": False,
        "warnings": list(structure["concerns"]),
    }
    if not apply:
        result["note"] = "apply=False: nothing was written to Resolve."
        return result

    before = json.loads(cutmaster_list_versions(timeline_item_id=item.GetUniqueId()))
    result["previous_version"] = before["current"]

    stamp = datetime.datetime.now().strftime("%H%M%S")
    stages = []
    passes = 2 if second_pass else 1
    current_fit = fit
    for number in range(1, passes + 1):
        name = version_name or f"CM-look-{chosen}-{stamp}"
        if number > 1:
            name = f"{name}-p{number}"
        added = json.loads(cutmaster_add_version(name, timeline_item_id=item.GetUniqueId()))
        graph = resolve_graph(
            project, item, False, 1
        )  # a Graph is only valid for the call that fetched it
        cleared = _neutralize(item, graph, node_index)
        graph = resolve_graph(project, item, False, 1)
        pre = _export_frame(tl, frame, os.path.join(out_dir, f"pre-{chosen}-p{number}.png"))
        pre_check = lookfit.measure(pre, raw_path, long_edge)
        if pre_check.get("delta_e_mean_flat", 0.0) > PRE_CHECK_DELTA_E:
            result["warnings"].append(
                f"pass {number}: with node {node_index} cleared the clip differs from the raw frame the "
                f"reference was made from (delta E {pre_check['delta_e_mean_flat']}); the fit assumes they match"
            )
        written = _write_look(
            item, graph, project, node_index, chosen, current_fit, out_dir, f"{stamp}-p{number}"
        )
        graded = _export_frame(tl, frame, os.path.join(out_dir, f"graded-{chosen}-p{number}.png"))
        model = current_fit["cdl"] if chosen == "cdl" else current_fit["lut"]
        stage = {
            "pass": number,
            "version": added["current"],
            "node_cleared": cleared,
            "pre_check_vs_raw": pre_check,
            "written": written,
            "graded_path": graded,
            "vs_reference": lookfit.measure(graded, reference_path, long_edge),
            "model_vs_resolve": lookfit.model_vs_image(model, raw_path, graded, long_edge),
        }
        stages.append(stage)
        if number < passes:
            residual = lookfit.fit_look(
                graded, reference_path, long_edge=long_edge, lut_size=lut_size
            )
            composed = lookfit.compose(current_fit["lut"], residual["lut"])
            current_fit = {"cdl": fit["cdl"], "lut": composed, "report": residual["report"]}
    result.update(
        applied=True,
        version=stages[-1]["version"],
        node_index=node_index,
        baseline_vs_reference=lookfit.measure(raw_path, reference_path, long_edge),
        passes=stages,
        after_vs_reference=stages[-1]["vs_reference"],
        graded_path=stages[-1]["graded_path"],
    )
    with open(
        os.path.join(out_dir, f"match-{stages[-1]['version']}.json"), "w", encoding="utf-8"
    ) as fh:
        json.dump(result, fh, indent=2, default=str)
    return result


@mcp.tool
@safe_resolve_call
def cutmaster_match_look(
    look_dir: str = "",
    reference_path: str = "",
    raw_path: str = "",
    timeline_item_id: str = "",
    track_type: str = "video",
    track_index: int | None = None,
    item_index: int | None = None,
    frame: int | None = None,
    mode: str = "auto",
    node_index: int = 1,
    version_name: str = "",
    apply: bool = True,
    second_pass: bool = False,
) -> str:
    """Fit a grade from a raw frame and a reference image, apply it on a new grade version and measure it.

    Fits colour statistics on a coarse grid (not pixel pairs, so a model's changed detail does
    not matter much): a CDL (10 numbers) and a 3D LUT (17^3, a CDL plus a smoothed residual). Adds
    a new version on the clip (a copy of the current grade; the previous version stays and
    ``previous_version`` names it), writes the CDL on node ``node_index`` or installs and applies the
    ``.cube`` there, exports the graded frame and returns ``baseline_vs_reference`` (raw against
    the reference), ``after_vs_reference`` (graded against it) and ``model_vs_resolve`` (does Resolve
    do what the fit assumed). Errors are 8-bit RGB levels and CIE76 delta E. ``structure`` and
    ``warnings`` say when the reference is not just a regrade. A fit from one frame holds
    only for colours that frame contains. Needs a Resolve node to put the look on; Resolve cannot add one.

    Args:
        look_dir: Folder from ``cutmaster_generate_look_reference`` (raw frame, reference, clip id, frame).
        reference_path: Your own reference image instead; the raw frame is then exported now.
        raw_path: The raw frame the reference was made from, when it is not in ``look_dir``.
        timeline_item_id: Unique id of the clip (default: from ``look_dir``).
        track_type: Track type (only with track_index/item_index).
        track_index: 1-based track index of the clip.
        item_index: 1-based item position on the track.
        frame: Absolute timeline frame (default: from ``look_dir``, else the clip's middle).
        mode: 'cdl', 'lut' or 'auto' (the LUT when it clearly beats the CDL held out).
        node_index: Node that receives the look; it should be neutral.
        version_name: Name of the new version (default ``CM-look-<mode>-<time>``).
        apply: False fits and reports without touching Resolve.
        second_pass: Refit the residual of the applied look into a LUT on another new version.
    """
    result = match_look(
        look_dir,
        reference_path=reference_path,
        raw_path=raw_path,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
        frame=frame,
        mode=mode,
        node_index=node_index,
        version_name=version_name,
        apply=apply,
        second_pass=second_pass,
    )
    return json.dumps(result, indent=2, default=str)
