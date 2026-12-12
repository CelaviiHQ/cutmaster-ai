#!/usr/bin/env python3
"""Probes that decide the six-node log-grade route and the LUT path forms (L4-R-032, L4-R-026).

  default     read-only, on whatever project is open: P1 ``AddNode`` / ``SetNodeKeyOutputGain``
              callable on the item, timeline and group graphs, P2 ``SetNodeLabel`` /
              ``GetNodeColor`` / ``SetNodeColor``, ``GetNodeGraph`` argument variants, the
              ``CACHE_*`` and ``KEYFRAME_MODE_*`` constants, ``GetCDL`` return types.
  --scratch   writes; refuses unless ``CutMaster-v7-Test`` is open and the playhead is on a
              clip with a spare node: P3 apply ``--template`` (a ``log6.drx``) then read the
              graph fetched again (node count, labels), repeat after ``ResetAllGrades``;
              P4 ``SetLUT`` on nodes 5 and 6; P5 ``AddVersion`` then P3; P6 ``gradeMode``
              0, 1, 2; P7 P3 from the Edit page (expect False); P8 the Graph the apply was
              made on, then a second apply on that same object; P9 ``applyToAllLayers`` and
              ``keyframeMode``; plus the LUT path-form matrix (a) to (i) of R-026 with
              ``--lut`` (a ``.cube`` outside every LUT folder).

Results go to ``.probe/l4_grade_route-<build>.json``; paste the rows into
``api_verification.md``, section L4.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _resolve_conn import PROBE_DIR, connect, open_scratch, safe  # noqa: E402


def has(obj, name) -> bool:
    return callable(getattr(obj, name, None))


def first_clip(tl):
    for t in range(1, (tl.GetTrackCount("video") or 0) + 1):
        for it in tl.GetItemListInTrack("video", t) or []:
            if it.GetMediaPoolItem():
                return it
    return None


def read_only(resolve, project) -> dict:
    tl = project.GetCurrentTimeline()
    item = first_clip(tl) if tl else None
    out: dict = {"build": resolve.GetVersionString()}
    for name in ("CACHE_AUTO_ENABLED", "CACHE_DISABLED", "CACHE_ENABLED"):
        out[name] = getattr(resolve, name, None)
    for name in ("KEYFRAME_MODE_ALL", "KEYFRAME_MODE_COLOR", "KEYFRAME_MODE_SIZING"):
        out[name] = getattr(resolve, name, None)
    if tl:
        out["Timeline.ApplyGradeFromDRX"] = has(tl, "ApplyGradeFromDRX")
    if item is None:
        out["note"] = "no clip with media on a video track"
        return out
    out["TimelineItem.ApplyGradeFromDRX"] = has(item, "ApplyGradeFromDRX")
    out["GetNodeGraph_variants"] = {
        label: safe(lambda a=a: bool(item.GetNodeGraph(*a)))
        for label, a in (
            ("()", ()),
            ("(1)", (1,)),
            ("(True)", (True,)),
            ("(False)", (False,)),
            ("(0)", (0,)),
        )
    }
    graphs = {"item": item.GetNodeGraph(1), "timeline": tl.GetNodeGraph()}
    group = item.GetColorGroup() if has(item, "GetColorGroup") else None
    if group:
        graphs["group_pre"] = group.GetPreClipNodeGraph()
        graphs["group_post"] = group.GetPostClipNodeGraph()
    out["graph_methods"] = {
        where: {
            n: has(g, n)
            for n in (
                "AddNode",
                "SetNodeKeyOutputGain",
                "SetNodeLabel",
                "GetNodeColor",
                "SetNodeColor",
                "GetNodeEnabled",
                "ApplyGradeFromDRX",
                "ApplyArriCdlLut",
            )
        }
        for where, g in graphs.items()
        if g
    }
    if has(item, "GetCDL"):
        raw = item.GetCDL(1)
        out["GetCDL(1)"] = {"type": type(raw).__name__, "value": raw}
    return out


def scratch(resolve, project, template: str | None, lut: str | None) -> dict:
    open_scratch(resolve)
    tl = project.GetCurrentTimeline()
    item = first_clip(tl)
    out: dict = {}
    if item is None:
        return {"error": "the scratch timeline has no clip with media"}

    def fresh():
        return item.GetNodeGraph(1)

    def record(graph) -> dict:
        n = graph.GetNumNodes() if graph else None
        return {
            "nodes": n,
            "labels": [graph.GetNodeLabel(i) for i in range(1, (n or 0) + 1)] if graph else None,
            "luts": [graph.GetLUT(i) for i in range(1, (n or 0) + 1)] if graph else None,
        }

    out["before"] = record(fresh())
    if template:
        resolve.OpenPage("color")
        g = fresh()
        out["P3_apply"] = safe(g.ApplyGradeFromDRX, template, 0)
        out["P8_old_graph_after_apply"] = safe(g.GetNumNodes)
        out["P3_fresh"] = record(fresh())
        out["P8_second_apply_on_old_object"] = safe(g.ApplyGradeFromDRX, template, 0)
        g2 = fresh()
        out["P3_reset"] = safe(g2.ResetAllGrades)
        out["P3_after_reset"] = record(fresh())
        out["P5_add_version"] = safe(item.AddVersion, "l4-probe", 0)
        out["P5_apply_on_new_version"] = safe(fresh().ApplyGradeFromDRX, template, 0)
        out["P5_fresh"] = record(fresh())
        for mode in (1, 2):
            out[f"P6_mode_{mode}"] = safe(fresh().ApplyGradeFromDRX, template, mode)
            out[f"P6_mode_{mode}_fresh"] = record(fresh())
        out["P9_all_layers"] = safe(fresh().ApplyGradeFromDRX, template, 0, True)
        out["P9_keyframe_color"] = safe(
            fresh().ApplyGradeFromDRX,
            template,
            0,
            False,
            getattr(resolve, "KEYFRAME_MODE_COLOR", None),
        )
        resolve.OpenPage("edit")
        out["P7_from_edit_page"] = safe(fresh().ApplyGradeFromDRX, template, 0)
        resolve.OpenPage("color")
    if lut:
        g = fresh()
        master = "/Library/Application Support/Blackmagic Design/DaVinci Resolve/LUT"
        cases = {
            "a_absolute_master": f"{master}/Sony/SLog3SGamut3.CineToLC-709TypeA.cube",
            "b_master_relative": "Sony/SLog3SGamut3.CineToLC-709TypeA.cube",
            "c_absolute_outside_no_refresh": lut,
            "d_basename": Path(lut).name,
        }
        matrix = {}
        for key, path in cases.items():
            matrix[key] = {"set": safe(g.SetLUT, 1, path), "readback": safe(g.GetLUT, 1)}
        matrix["RefreshLUTList"] = safe(project.RefreshLUTList)
        matrix["c_absolute_outside_after_refresh"] = {
            "set": safe(g.SetLUT, 1, lut),
            "readback": safe(g.GetLUT, 1),
        }
        out["R026_matrix"] = matrix
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--scratch", action="store_true")
    ap.add_argument("--template", help="path to log6.drx (P3 to P9)")
    ap.add_argument("--lut", help="a .cube outside every LUT folder (R-026 matrix)")
    args = ap.parse_args()
    resolve = connect()
    project = resolve.GetProjectManager().GetCurrentProject()
    result = {"read_only": read_only(resolve, project)}
    if args.scratch:
        result["scratch"] = scratch(resolve, project, args.template, args.lut)
    PROBE_DIR.mkdir(exist_ok=True)
    build = resolve.GetVersionString()
    path = PROBE_DIR / f"l4_grade_route-{build}.json"
    path.write_text(json.dumps(result, indent=2, default=str))
    print(json.dumps(result, indent=2, default=str))
    print(f"wrote {path}", file=sys.stderr)


if __name__ == "__main__":
    main()
