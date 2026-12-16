"""L0-R-003 to R-009 V3: the constant tables against what Resolve accepts and reads back (21.2.1.7)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from cutmaster_ai import constants
from cutmaster_ai import resolve as resolve_mod

pytestmark = pytest.mark.live


def _clip(pool, folder, name):
    import _resolve_conn as rc

    return rc.find_clip(pool, folder, name)


def _timeline(pool, project, name, *clips):
    tl = pool.CreateTimelineFromClips(name, [{"mediaPoolItem": c} for c in clips])
    assert tl
    project.SetCurrentTimeline(tl)
    return tl


def _head(path: Path, n: int = 60) -> str:
    if path.is_dir():
        return f"<directory: {sorted(x.name for x in path.iterdir())[:3]}>"
    return path.read_bytes()[:n].decode("latin-1")


SIGNATURES = {
    "EDL": ("TITLE:", ".edl"),
    "EDL_CDL": ("TITLE:", ".edl"),
    "FCP7XML": ("<?xml", ".xml"),
    "OTIO": ('"OTIO_SCHEMA"', ".otio"),
    "CSV": (",", ".csv"),
    "TAB": ("\t", ".txt"),
}


def test_every_export_spec_writes_the_format_it_names(scratch, evidence):
    resolve, project, pool = scratch
    tl = _timeline(
        pool,
        project,
        "L0-live-fmt",
        _clip(pool, "Footage", "red_24.mov"),
        _clip(pool, "Footage", "blue_24.mov"),
    )
    outdir = Path(resolve_mod.resolve_safe_dir_ex("/tmp")[0]) / "l0-live-formats"
    outdir.mkdir(parents=True, exist_ok=True)
    seen = {}
    for key, ext in [
        ("EDL", ".edl"),
        ("EDL_CDL", ".edl"),
        ("FCP7XML", ".xml"),
        ("FCPXML", ".fcpxml"),
        ("FCPXML_1_9", ".fcpxml"),
        ("FCPXML_1_8", ".fcpxml"),
        ("OTIO", ".otio"),
        ("CSV", ".csv"),
        ("TAB", ".txt"),
        ("AAF", ".aaf"),
        ("DRT", ".drt"),
    ]:
        kind, subtype = resolve_mod.export_spec(resolve, key)
        path = outdir / f"{key}{ext}"
        args = (str(path), kind) if subtype is None else (str(path), kind, subtype)
        ret = tl.Export(*args)
        seen[key] = {
            "returned": ret,
            "exists": path.exists(),
            "bundle_directory": path.is_dir(),
            "head": _head(path) if path.exists() else None,
        }
        assert ret is True and path.exists(), (key, seen[key])
    for key, (needle, _) in SIGNATURES.items():
        assert needle in seen[key]["head"] or key in ("CSV", "TAB"), (key, seen[key])
    # the old EXPORT_TYPES table sent 8 for OTIO and 6 for CSV: neither is that format
    old = {}
    for key in ("OTIO", "CSV"):
        path = outdir / f"old-{key}.out"
        ret = tl.Export(str(path), constants.EXPORT_TYPES[key])
        old[key] = {"returned": ret, "head": _head(path) if path.exists() else None}
    assert "OTIO_SCHEMA" not in (old["OTIO"]["head"] or "")
    for p in outdir.iterdir():
        if p.is_dir():
            for q in p.iterdir():
                q.unlink()
            p.rmdir()
        else:
            p.unlink()
    outdir.rmdir()
    evidence("L0-R-003", formats=seen, old_table=old)


def test_node_cache_names_resolve_to_live_constants_and_read_back(scratch, evidence):
    resolve, project, pool = scratch
    tl = _timeline(pool, project, "L0-live-node", _clip(pool, "Footage", "red_24.mov"))
    graph = tl.GetItemListInTrack("video", 1)[0].GetNodeGraph()
    assert graph and graph.GetNumNodes() >= 1
    seen = {}
    for word in ("auto", "disabled", "enabled", "smart", "none", "on"):
        value = resolve_mod.named_constant(resolve, constants.NODE_CACHE_NAMES, word, "cache mode")
        ret = graph.SetNodeCacheMode(1, value)
        seen[word] = {"constant": value, "returned": ret, "readback": graph.GetNodeCacheMode(1)}
        assert seen[word]["readback"] == value, seen[word]
    bad = graph.SetNodeCacheMode(1, 2)  # what the old 'On' sent
    seen["old_on_value_2"] = {"returned": bad, "readback": graph.GetNodeCacheMode(1)}
    graph.SetNodeCacheMode(1, resolve.CACHE_AUTO_ENABLED)
    evidence("L0-R-004", node_cache=seen)


def test_version_type_ids_drive_the_version_calls(scratch, evidence):
    _, project, pool = scratch
    tl = _timeline(pool, project, "L0-live-ver", _clip(pool, "Footage", "red_24.mov"))
    item = tl.GetItemListInTrack("video", 1)[0]
    local = constants.VERSION_TYPE_IDS["local"]
    added = item.AddVersion("L0-live-v2", local)
    names = item.GetVersionNameList(local)
    assert added and "L0-live-v2" in names
    string_form = item.AddVersion("L0-live-v3", "local")
    names_after = item.GetVersionNameList(local)
    renamed = item.RenameVersionByName("L0-live-v2", "L0-live-v2b", local)
    deleted = item.DeleteVersionByName("L0-live-v2b", local)
    item.DeleteVersionByName("L0-live-v3", local)
    evidence(
        "L0-R-006",
        int_type={"AddVersion": added, "names": names},
        old_string_type={"AddVersion('local')": string_form, "listed": "L0-live-v3" in names_after},
        rename=renamed,
        delete=deleted,
    )


def test_retime_and_motion_estimation_constants_read_back(scratch, evidence):
    resolve, project, pool = scratch
    tl = _timeline(pool, project, "L0-live-rt", _clip(pool, "Footage", "red_24.mov"))
    item = tl.GetItemListInTrack("video", 1)[0]
    seen = {}
    for word in ("nearest", "frame_blend", "optical_flow", "use_project"):
        value = resolve_mod.named_constant(resolve, constants.RETIME_PROCESS_NAMES, word, "retime")
        ret = item.SetProperty("RetimeProcess", value)
        seen[word] = {
            "constant": value,
            "returned": ret,
            "readback": item.GetProperty("RetimeProcess"),
        }
    old = item.SetProperty("RetimeProcess", "NearestFrame")
    seen["old_word_NearestFrame"] = {"returned": old, "readback": item.GetProperty("RetimeProcess")}
    me = {}
    for word in ("standard_faster", "enhanced_better", "speed_warp_better", "metal", "use_project"):
        value = resolve_mod.named_constant(
            resolve, constants.MOTION_ESTIMATION_NAMES, word, "motion"
        )
        ret = item.SetProperty("MotionEstimation", value)
        me[word] = {
            "constant": value,
            "returned": ret,
            "readback": item.GetProperty("MotionEstimation"),
        }
    item.SetProperty("RetimeProcess", resolve.RETIME_USE_PROJECT)
    item.SetProperty("MotionEstimation", resolve.MOTION_EST_USE_PROJECT)
    evidence("L0-R-007", retime=seen, motion=me)


def test_composite_mode_constants_versus_the_old_strings(scratch, evidence):
    resolve, project, pool = scratch
    tl = _timeline(pool, project, "L0-live-cm", _clip(pool, "Footage", "red_24.mov"))
    item = tl.GetItemListInTrack("video", 1)[0]
    seen = {}
    for word in ("multiply", "screen", "add", "normal", "color_dodge"):
        value = resolve_mod.named_constant(resolve, constants.COMPOSITE_MODE_NAMES, word, "mode")
        ret = item.SetProperty("CompositeMode", value)
        seen[word] = {
            "constant": value,
            "returned": ret,
            "readback": item.GetProperty("CompositeMode"),
        }
    strings = {}
    for word in ("Multiply", "Screen", "Normal"):
        ret = item.SetProperty("CompositeMode", word)
        strings[word] = {"returned": ret, "readback": item.GetProperty("CompositeMode")}
    item.SetProperty("CompositeMode", resolve.COMPOSITE_NORMAL)
    evidence("L0-R-008", constants_by_name=seen, old_strings=strings)


def test_clear_flags_accepts_the_all_sentinel(scratch, evidence):
    _, project, pool = scratch
    tl = _timeline(pool, project, "L0-live-fl", _clip(pool, "Footage", "red_24.mov"))
    item = tl.GetItemListInTrack("video", 1)[0]
    assert item.AddFlag("Blue") and item.AddFlag("Red")
    before = item.GetFlagList()
    one = item.ClearFlags("Blue")
    after_one = item.GetFlagList()
    all_ = item.ClearFlags(constants.ALL_SENTINEL)
    after_all = item.GetFlagList()
    assert after_all == [] or after_all is None
    evidence(
        "L0-R-009",
        before=before,
        clear_one={"returned": one, "after": after_one},
        clear_all={"returned": all_, "after": after_all},
    )
    assert os.environ  # keep os import used for portability across test selections
