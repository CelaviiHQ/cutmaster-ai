"""L4 colour tools: graph resolver, node tools, CDL, copy grades, DRX apply, reset."""

import inspect
import json
import re
from pathlib import Path

import pytest
from _l4_fakes import (
    TEMPLATE_LABELS,
    FakeGroup,
    FakeItem,
    FakeProject,
    FakeResolve,
    FakeTimeline,
    GState,
    OldGraph,
)

from cutmaster_ai.errors import (
    ConfirmationRequired,
    InvalidAddress,
    ResolveError,
    ResolveVersionTooOld,
    WriteNotApplied,
)
from cutmaster_ai.tools import color as real_color


class _Raw:
    """The module with each tool unwrapped, so failures surface as the typed exception."""

    def __getattr__(self, name):
        return inspect.unwrap(getattr(real_color, name))


color = _Raw()
SRC = Path(real_color.__file__).resolve().parent.parent


def world(monkeypatch, items=None, build="21.2.1.7", **project_kw):
    items = items if items is not None else [FakeItem("a", state=GState(("Node 1",)))]
    tl = FakeTimeline(items)
    project = FakeProject(tl, **project_kw)
    resolve = FakeResolve()
    monkeypatch.setattr(real_color, "_boilerplate", lambda: (resolve, project, None))
    monkeypatch.setattr(real_color, "known_build_string", lambda: build)
    return resolve, project, tl


def call(fn, *a, **k):
    return json.loads(fn(*a, **k))


# --- R-001 resolver ---------------------------------------------------------------------


def test_resolver_passes_an_int_layer_never_a_bool(monkeypatch):
    _, project, _ = world(monkeypatch)
    item = FakeItem("x")
    assert color.resolve_graph(project, item) is not None
    assert item.layer_calls == [1]
    assert item.GetNodeGraph(False) is False  # what the old clip_level=False call got


def test_resolver_checks_layer_range_and_type(monkeypatch):
    _, project, _ = world(monkeypatch)
    item = FakeItem("x")
    for bad in (0, 2, True, "1"):
        with pytest.raises(InvalidAddress):
            color.resolve_graph(project, item, layer_index=bad)
    project.settings["nodeStackLayers"] = "3"
    assert color.resolve_graph(project, item, layer_index=3)


def test_resolver_names_the_item_type_when_there_is_no_graph(monkeypatch):
    _, project, _ = world(monkeypatch)
    with pytest.raises(ResolveError, match="generator"):
        color.resolve_graph(project, FakeItem("t", kind="generator"))


def test_timeline_graph_takes_no_argument(monkeypatch):
    _, project, tl = world(monkeypatch)
    graph = color.resolve_graph(project, None, timeline_graph=True)
    assert graph.s is tl.tl_state


def test_a_new_graph_is_fetched_on_every_call(monkeypatch):
    _, project, _ = world(monkeypatch)
    item = FakeItem("x")
    assert color.resolve_graph(project, item) is not color.resolve_graph(project, item)


def test_default_item_one_falls_through_to_first_gradeable(monkeypatch):
    title = FakeItem("t", kind="generator")
    clip = FakeItem("c", name="clip")
    world(monkeypatch, items=[title, clip])
    out = call(color.cutmaster_get_node_graph)
    assert out["num_nodes"] == 1
    assert any("first gradeable" in n for n in out["notes"])


def test_explicit_non_gradeable_item_is_an_error_naming_the_type(monkeypatch):
    title = FakeItem("t", kind="generator")
    world(monkeypatch, items=[FakeItem("c"), title])
    with pytest.raises(InvalidAddress, match="generator"):
        color.cutmaster_get_node_graph(item_index=2)
    with pytest.raises(InvalidAddress, match="generator"):
        color.cutmaster_get_node_graph(timeline_item_id="t")


def test_item_id_wins_over_a_stale_index(monkeypatch):
    a, b = FakeItem("a", state=GState(("A",))), FakeItem("b", state=GState(("B1", "B2")))
    world(monkeypatch, items=[a, b])
    assert (
        call(color.cutmaster_get_node_graph, item_index=0, timeline_item_id="b")["num_nodes"] == 2
    )


def test_clip_level_is_ignored_with_a_note(monkeypatch):
    world(monkeypatch)
    out = call(color.cutmaster_get_node_graph, clip_level=False)
    assert any("clip_level is ignored" in n for n in out["notes"])
    assert out["num_nodes"] == 1


# --- R-002 reader -----------------------------------------------------------------------


def test_reader_reports_enabled_and_color_on_21_2(monkeypatch):
    world(monkeypatch)
    node = call(color.cutmaster_get_node_graph)["nodes"][0]
    assert {"index", "label", "lut", "cache_mode", "enabled", "color"} <= set(node)
    assert node["cache_mode"] == "CACHE_DISABLED"


def test_reader_leaves_enabled_out_on_old_builds(monkeypatch):
    item = FakeItem("a", graph_cls=OldGraph)
    world(monkeypatch, items=[item], build="21.0.0b.20")
    out = call(color.cutmaster_get_node_graph)
    node = out["nodes"][0]
    assert "enabled" not in node and "color" not in node
    assert "enabled: unavailable (needs 21.2)" in out["notes"]


def test_tools_in_node_is_opt_in_and_refused_below_21(monkeypatch):
    world(monkeypatch, build="19.1.3.7")
    assert "tools" not in call(color.cutmaster_get_node_graph)["nodes"][0]
    with pytest.raises(ResolveError, match="crashed"):
        color.cutmaster_get_node_graph(include_tools=True)
    assert call(color.cutmaster_get_node_graph, include_tools=True, allow_tools_on_old_builds=True)[
        "nodes"
    ][0]["tools"]


def test_tools_in_node_allowed_on_21(monkeypatch):
    world(monkeypatch)
    assert call(color.cutmaster_get_node_graph, include_tools=True)["nodes"][0]["tools"]


# --- R-003 add / label ------------------------------------------------------------------


def test_add_node_is_unsupported_and_names_the_route(monkeypatch):
    world(monkeypatch)
    with pytest.raises(ResolveError) as exc:
        color.cutmaster_add_node()
    assert exc.value.code == "NOT_SUPPORTED_BY_API"
    assert "cutmaster_apply_grade_from_drx" in exc.value.remediation


def test_set_node_label_round_trip(monkeypatch):
    world(monkeypatch)
    out = call(color.cutmaster_set_node_label, 1, "WB")
    assert out["verified"] and out["readback"] == "WB"


def test_set_node_label_names_the_floor_before_21_1_2(monkeypatch):
    world(monkeypatch, items=[FakeItem("a", graph_cls=OldGraph)], build="21.0.0b.20")
    with pytest.raises(ResolveVersionTooOld) as exc:
        color.cutmaster_set_node_label(1, "WB")
    assert "21.1.2" in str(exc.value) and "21.0.0b.20" in str(exc.value)


def test_set_node_label_validates_the_node_index(monkeypatch):
    world(monkeypatch)
    with pytest.raises(InvalidAddress):
        color.cutmaster_set_node_label(2, "x")


# --- R-004 / R-005 CDL ------------------------------------------------------------------


def test_parse_cdl_accepts_strings_lists_and_dicts():
    s = color.parse_cdl(
        {
            "NodeIndex": 1,
            "Slope": "1 2 3",
            "Offset": [0, 0, 0],
            "Power": {"r": 1, "g": 1, "b": 1},
            "Saturation": 1.0,
        }
    )
    assert s["slope"] == [1.0, 2.0, 3.0] and s["power"] == [1.0, 1.0, 1.0] and s["node_index"] == 1
    assert color.parse_cdl(None) is None and color.parse_cdl({"Slope": "x"}) is None


def test_get_cdl_returns_float_triples(monkeypatch):
    item = FakeItem("a")
    world(monkeypatch, items=[item])
    color.set_cdl_checked(item, 1, (1.3, 1.3, 1.3), (0, 0, 0), (1, 1, 1), 1.0)
    out = call(color.cutmaster_get_cdl)
    assert out["slope"] == [1.3, 1.3, 1.3] and out["node_index"] == 1


def test_get_cdl_says_write_only_before_21_2(monkeypatch):
    world(monkeypatch, items=[FakeItem("a", cdl_api=False)], build="21.0.0b.20")
    with pytest.raises(ResolveVersionTooOld, match="write-only before 21.2"):
        color.cutmaster_get_cdl()


def test_set_cdl_payload_is_pascal_case_and_verified(monkeypatch):
    item = FakeItem("a")
    out = color.set_cdl_checked(item, 1, (1.4, 1.2, 1.0), (0, 0, 0), (1, 1, 1), 1.1)
    assert set(item.set_cdl_calls[0]) == {"NodeIndex", "Slope", "Offset", "Power", "Saturation"}
    assert item.set_cdl_calls[0]["Slope"] == "1.4 1.2 1.0"
    assert out["applied"] and out["verified"] is True and out["diagnosis"] is None


def test_set_cdl_unverified_without_get_cdl():
    item = FakeItem("a", cdl_api=False)
    out = color.set_cdl_checked(item, 1, (1, 1, 1), (0, 0, 0), (1, 1, 1), 1.0)
    assert out["applied"] and out["verified"] is None


def test_set_cdl_readback_mismatch_is_reported_not_raised():
    item = FakeItem("a")
    original = item.GetCDL
    item.GetCDL = lambda n: {**original(n), "Slope": "1.0 1.0 1.0"}
    out = color.set_cdl_checked(item, 1, (1.5, 1.5, 1.5), (0, 0, 0), (1, 1, 1), 1.0)
    assert out["applied"] and out["verified"] is False


def test_set_cdl_validates_inputs():
    item = FakeItem("a")
    with pytest.raises(InvalidAddress):
        color.set_cdl_checked(item, 1, (-1, 1, 1), (0, 0, 0), (1, 1, 1), 1.0)
    with pytest.raises(InvalidAddress):
        color.set_cdl_checked(item, 1, (float("nan"), 1, 1), (0, 0, 0), (1, 1, 1), 1.0)
    with pytest.raises(InvalidAddress):
        color.set_cdl_checked(item, 2, (1, 1, 1), (0, 0, 0), (1, 1, 1), 1.0)  # one node only
    assert item.set_cdl_calls == []


def test_set_cdl_refusal_carries_a_diagnosis(monkeypatch):
    item = FakeItem("a")
    item.set_cdl_ok = False
    out = color.set_cdl_checked(item, 1, (1, 1, 1), (0, 0, 0), (1, 1, 1), 1.0)
    assert out["applied"] is False and "node_index 1" in out["diagnosis"]
    world(monkeypatch, items=[item])
    with pytest.raises(WriteNotApplied, match="SetCDL returned False"):
        color.cutmaster_set_cdl()
    assert len(item.set_cdl_calls) == 4  # str form, then int form, twice


def test_set_cdl_falls_back_to_an_int_node_index():
    item = FakeItem("a")
    seen = []
    real = item.SetCDL

    def pick(d):
        seen.append(type(d["NodeIndex"]))
        return real(d) if isinstance(d["NodeIndex"], int) else False

    item.SetCDL = pick
    out = color.set_cdl_checked(item, 1, (1, 1, 1), (0, 0, 0), (1, 1, 1), 1.0)
    assert seen == [str, int] and out["applied"] and out["node_index_form"] == "int"


# --- R-006 enable / R-007 cache / R-008 LUT --------------------------------------------


def test_set_node_enabled_reads_back_on_21_2(monkeypatch):
    _, _, _ = world(monkeypatch)
    out = call(color.cutmaster_set_node_enabled, 1, False)
    assert out["verified"] is True and out["readback"] is False


def test_set_node_enabled_unverified_on_old_builds(monkeypatch):
    world(monkeypatch, items=[FakeItem("a", graph_cls=OldGraph)], build="21.0.0b.20")
    out = call(color.cutmaster_set_node_enabled, 1, False)
    assert out["verified"] is None and out["applied"] is True


def test_cache_mode_uses_the_live_constants(monkeypatch):
    world(monkeypatch)
    out = call(color.cutmaster_set_node_cache_mode, 1, "Smart")
    assert out["requested"] == "CACHE_AUTO_ENABLED" and out["readback"] == "CACHE_AUTO_ENABLED"
    assert call(color.cutmaster_set_node_cache_mode, 1, "On")["readback"] == "CACHE_ENABLED"
    # 0 is a real value (CACHE_DISABLED), not "missing"
    assert call(color.cutmaster_set_node_cache_mode, 1, "None")["readback"] == "CACHE_DISABLED"
    with pytest.raises(InvalidAddress):
        color.cutmaster_set_node_cache_mode(1, "Maybe")


def test_cache_mode_fetches_the_timeline_before_reading_constants(monkeypatch):
    resolve, project, _ = world(monkeypatch)
    delattr(FakeResolve, "CACHE_ENABLED")
    try:
        project_calls = []
        real = project.GetCurrentTimeline

        def fetch():
            project_calls.append(1)
            resolve.CACHE_ENABLED = 1  # appears only once a timeline has been fetched
            return real()

        project.GetCurrentTimeline = fetch
        assert color.api_constant(resolve, "CACHE_ENABLED", project) == 1
        assert project_calls
    finally:
        FakeResolve.CACHE_ENABLED = 1


def test_set_lut_reports_form_and_readback(monkeypatch):
    item = FakeItem("a")
    item.state.set_lut_accepts = lambda n, p: True
    world(monkeypatch, items=[item])
    out = call(color.cutmaster_set_lut, 1, "Sony/x.cube")
    assert out["verified"] and out["set_form"] == "Sony/x.cube"


def test_set_lut_refusal_is_write_not_applied(monkeypatch):
    item = FakeItem("a")
    item.state.set_lut_accepts = lambda n, p: False
    world(monkeypatch, items=[item])
    with pytest.raises(WriteNotApplied):
        color.cutmaster_set_lut(1, "/nowhere/x.cube")


def test_get_lut_returns_the_relative_form(monkeypatch, tmp_path):
    item = FakeItem("a")
    item.state.luts[0] = "Sony/x.cube"
    world(monkeypatch, items=[item])
    (tmp_path / "Sony").mkdir()
    (tmp_path / "Sony" / "x.cube").write_text("x")
    monkeypatch.setattr(real_color, "master_lut_dir", lambda: tmp_path)
    out = call(color.cutmaster_get_lut, 1)
    assert out["lut"] == "Sony/x.cube" and out["resolved_path"].endswith("Sony/x.cube")


# --- R-009 copy grades ------------------------------------------------------------------


def three(monkeypatch):
    src = FakeItem("src")
    t1, t2 = FakeItem("t1"), FakeItem("t2")
    resolve, project, tl = world(monkeypatch, items=[src, t1, t2])
    return src, t1, t2, resolve


def test_copy_grades_without_confirm_lists_targets_and_changes_nothing(monkeypatch):
    src, t1, t2, _ = three(monkeypatch)
    with pytest.raises(ConfirmationRequired) as exc:
        color.cutmaster_copy_grades(target_item_indices=[2, 3])
    assert "t1" in str(exc.value) and "t2" in str(exc.value) and "Version 1" in str(exc.value)
    assert src.copy_calls == [] and t1.v.names == ["Version 1"]


def test_copy_grades_backs_up_every_target_first(monkeypatch):
    src, t1, t2, resolve = three(monkeypatch)
    out = call(color.cutmaster_copy_grades, target_item_indices=[2, 3], confirm=True)
    assert [c["id"] for c in out["copied"]] == ["t1", "t2"]
    assert all(v.startswith("copied") for v in (t1.v.current, t2.v.current))
    assert out["copied"][0]["restore_version"] == "Version 1"
    assert len(src.copy_calls) == 2 and "current node-stack layer" in out["layers_note"]
    assert resolve.page == "edit"  # page restored


def test_copy_grades_refuses_a_target_whose_backup_is_not_active(monkeypatch):
    src, t1, t2, _ = three(monkeypatch)
    t1.add_version_works = False
    out = call(color.cutmaster_copy_grades, target_item_indices=[2, 3], confirm=True)
    assert [r["id"] for r in out["refused"]] == ["t1"] and [c["id"] for c in out["copied"]] == [
        "t2"
    ]
    assert src.copy_calls == [[t2]]


def test_copy_grades_is_all_or_nothing_on_bad_targets(monkeypatch):
    src, t1, _, _ = three(monkeypatch)
    for bad in ([2, 9], [-1], [], [0]):
        with pytest.raises((InvalidAddress, Exception)):
            color.cutmaster_copy_grades(target_item_indices=bad, confirm=True)
    assert src.copy_calls == [] and t1.v.names == ["Version 1"]


def test_copy_grades_skips_items_without_a_graph(monkeypatch):
    src = FakeItem("src")
    title = FakeItem("title", kind="generator")
    world(monkeypatch, items=[src, title, FakeItem("t")])
    out = call(color.cutmaster_copy_grades, target_item_indices=[2, 3], confirm=True)
    assert [s["id"] for s in out["skipped"]] == ["title"] and len(out["copied"]) == 1


def test_copy_grades_accepts_ids(monkeypatch):
    src, t1, t2, _ = three(monkeypatch)
    out = call(
        color.cutmaster_copy_grades, target_item_ids=["t2"], confirm=True, source_item_id="src"
    )
    assert [c["id"] for c in out["copied"]] == ["t2"]


# --- R-044 / R-010 DRX apply ------------------------------------------------------------


def test_apply_grade_checked_returns_a_fresh_graph(monkeypatch):
    item = FakeItem("a", state=GState(("Node 1",), drx_labels=TEMPLATE_LABELS))
    _, project, _ = world(monkeypatch, items=[item])
    handed_out = []
    real = item.GetNodeGraph
    item.GetNodeGraph = lambda layer=None: handed_out.append(real(layer)) or handed_out[-1]
    out = color.apply_grade_checked(project, item, "/x/log6.drx", 0)
    assert out["applied"] and out["graph"].GetNumNodes() == 6
    assert out["graph"] is handed_out[-1] and handed_out[0] is not out["graph"]
    assert handed_out[0].GetNumNodes() is None  # the Graph the apply was made on is unusable
    assert item.state.apply_calls == [("/x/log6.drx", 0)]  # no optional args unless asked


def test_apply_grade_checked_passes_optional_args_positionally(monkeypatch):
    item = FakeItem("a")
    resolve, project, _ = world(monkeypatch, items=[item])
    color.apply_grade_checked(project, item, "/x.drx", 1, all_layers=True)
    color.apply_grade_checked(project, item, "/x.drx", 2, apply_type="color", resolve=resolve)
    assert item.state.apply_calls == [
        ("/x.drx", 1, True),
        ("/x.drx", 2, False, FakeResolve.KEYFRAME_MODE_COLOR),
    ]
    with pytest.raises(InvalidAddress):
        color.apply_grade_checked(project, item, "/x.drx", 3)


def test_apply_grade_checked_false_keeps_the_graph(monkeypatch):
    item = FakeItem("a", state=GState(drx_ok=False))
    _, project, _ = world(monkeypatch, items=[item])
    out = color.apply_grade_checked(project, item, "/x.drx", 0)
    assert out["applied"] is False and out["graph"].GetNumNodes() == 1


def test_apply_grade_checked_errors_when_the_graph_cannot_be_read_after(monkeypatch):
    item = FakeItem("a")
    _, project, _ = world(monkeypatch, items=[item])
    calls = {"n": 0}
    real = item.GetNodeGraph

    def flaky(layer=None):
        calls["n"] += 1
        return real(layer) if calls["n"] == 1 else None

    item.GetNodeGraph = flaky
    with pytest.raises(ResolveError, match="could not be read"):
        color.apply_grade_checked(project, item, "/x.drx", 0)


def drx(tmp_path, name="g.drx", text="<x/>"):
    p = tmp_path / name
    p.write_text(text)
    return str(p)


def test_apply_grade_from_drx_reports_changed_graphs(monkeypatch, tmp_path):
    item = FakeItem("a", state=GState(("Node 1",), drx_labels=TEMPLATE_LABELS))
    resolve, _, _ = world(monkeypatch, items=[item])
    out = call(color.cutmaster_apply_grade_from_drx, drx(tmp_path), item_indices=[1])
    assert out["ok"] and out["results"][0]["changed_graphs"] == ["item"]
    assert out["results"][0]["new_version"].startswith("drx")
    assert out["results"][0]["restore_version"] == "Version 1"
    assert resolve.page == "edit"


def test_apply_grade_from_drx_on_layer_2_is_unverified_not_applied(monkeypatch, tmp_path):
    # Measured 21.2.1.7: layer_index=2 wrote layer 1's graph and read back as changed.
    item = FakeItem("a", state=GState(("Node 1",), drx_labels=TEMPLATE_LABELS))
    _, project, _ = world(monkeypatch, items=[item])
    project.settings["nodeStackLayers"] = "2"
    out = call(color.cutmaster_apply_grade_from_drx, drx(tmp_path), item_indices=[1], layer_index=2)
    assert out["ok"] and out["results"][0]["status"] == "unverified"
    assert "layer 1" in out["results"][0]["reason"]


def test_apply_grade_from_drx_no_change_is_an_error(monkeypatch, tmp_path):
    item = FakeItem("a", state=GState(("Node 1",)))
    world(monkeypatch, items=[item])
    path = drx(tmp_path)
    item.state.luts = [path]  # applying writes the same LUT string: nothing changes
    with pytest.raises(WriteNotApplied, match="no_change"):
        color.cutmaster_apply_grade_from_drx(path, item_indices=[1])


def test_apply_grade_from_drx_sees_a_primaries_only_change_on_an_item(monkeypatch, tmp_path):
    # Measured 21.2.1.7: the DRX moved only the CDL; count, labels and LUTs were identical.
    state = GState(("Node 1",))
    item = FakeItem("a", state=state)
    item.cdl = {"Slope": "1 1 1", "Offset": "0 0 0", "Power": "1 1 1", "Saturation": 1.0}
    state.apply_noop = True
    state.on_apply = lambda: setattr(
        item,
        "cdl",
        {"Slope": "0.8 0.9 1", "Offset": "0 0 0.02", "Power": "1 1 1", "Saturation": 1.1},
    )
    world(monkeypatch, items=[item])
    out = call(color.cutmaster_apply_grade_from_drx, drx(tmp_path), item_indices=[1])
    assert out["ok"] and out["results"][0]["status"] == "applied"
    assert out["results"][0]["changed_graphs"] == ["item"]


def test_apply_grade_from_drx_on_a_timeline_cannot_see_primaries_so_it_does_not_fail(
    monkeypatch, tmp_path
):
    _, _, tl = world(monkeypatch, items=[FakeItem("a")])
    tl.tl_state.apply_noop = True
    ok = (
        "<Gallery::GyStill><pTrackVer><HasCorrection>true</HasCorrection></pTrackVer>"
        "</Gallery::GyStill>"
    )
    out = call(color.cutmaster_apply_grade_from_drx, drx(tmp_path, "ok.drx", ok), target="timeline")
    assert out["ok"] and out["results"][0]["status"] == "unverified"


def test_apply_grade_from_drx_checks_the_file_and_target(monkeypatch, tmp_path):
    world(monkeypatch)
    with pytest.raises(InvalidAddress):
        color.cutmaster_apply_grade_from_drx(str(tmp_path / "missing.drx"), item_indices=[1])
    with pytest.raises(InvalidAddress):
        color.cutmaster_apply_grade_from_drx(drx(tmp_path, "g.txt"), item_indices=[1])
    with pytest.raises(InvalidAddress):
        color.cutmaster_apply_grade_from_drx(drx(tmp_path), item_indices=[1], target="nope")
    with pytest.raises(InvalidAddress):
        color.cutmaster_apply_grade_from_drx(drx(tmp_path))  # no targets


def test_apply_grade_from_drx_grade_index_is_a_deprecated_alias(monkeypatch, tmp_path):
    item = FakeItem("a", state=GState(("Node 1",), drx_labels=TEMPLATE_LABELS))
    world(monkeypatch, items=[item])
    out = call(color.cutmaster_apply_grade_from_drx, drx(tmp_path), item_indices=[1], grade_index=2)
    assert any("deprecated" in n for n in out["notes"])
    assert item.state.apply_calls[0][1] == 2


def test_apply_grade_from_drx_refuses_a_timeline_drx_without_correction(monkeypatch, tmp_path):
    _, _, tl = world(monkeypatch)
    xml = "<Drx><pTrackVer><HasCorrection>false</HasCorrection></pTrackVer></Drx>"
    with pytest.raises(InvalidAddress, match="HasCorrection"):
        color.cutmaster_apply_grade_from_drx(drx(tmp_path, text=xml), target="timeline")
    assert tl.tl_state.apply_calls == []
    ok = "<Drx><pTrackVer><HasCorrection>true</HasCorrection></pTrackVer></Drx>"
    out = call(color.cutmaster_apply_grade_from_drx, drx(tmp_path, "ok.drx", ok), target="timeline")
    assert out["results"][0]["changed_graphs"] == ["timeline"]


def test_apply_grade_from_drx_group_target(monkeypatch, tmp_path):
    _, project, _ = world(monkeypatch)
    group = FakeGroup("G")
    project.groups.append(group)
    out = call(
        color.cutmaster_apply_grade_from_drx, drx(tmp_path), target="group_pre", group_name="G"
    )
    assert out["results"][0]["changed_graphs"] == ["group_pre"]
    with pytest.raises(Exception, match="not found"):
        color.cutmaster_apply_grade_from_drx(drx(tmp_path), target="group_post", group_name="Z")


def test_apply_grade_from_drx_reset_first_clears_before_applying(monkeypatch, tmp_path):
    item = FakeItem("a", state=GState(("Keep me",), drx_labels=TEMPLATE_LABELS))
    world(monkeypatch, items=[item])
    call(color.cutmaster_apply_grade_from_drx, drx(tmp_path), item_indices=[1], reset_first=True)
    assert item.state.labels == TEMPLATE_LABELS


# --- R-045 reset ------------------------------------------------------------------------


@pytest.fixture
def snapshot_stub(monkeypatch):
    import cutmaster_ai.cutmaster.core.snapshot as snap

    monkeypatch.setattr(snap, "snapshot_project", lambda *a, **k: {"path": "/snap"})


def test_reset_reports_cleared_labels_from_a_fresh_graph(monkeypatch, snapshot_stub):
    item = FakeItem("a", state=GState(("WB", "EXP", "SAT")))
    world(monkeypatch, items=[item])
    out = call(color.cutmaster_reset_clip_grade)
    assert out["labels_cleared"] == [1, 2, 3]
    assert [n["label"] for n in out["before"]["nodes"]] == ["WB", "EXP", "SAT"]
    assert out["after"]["num_nodes"] == 3 and out["labels_restored"] == []
    assert "preserved" not in real_color.cutmaster_reset_clip_grade.__doc__.lower().replace(
        "labels", ""
    )


def test_reset_names_cache_mode_by_constant_and_shows_the_reset_to_auto(monkeypatch, snapshot_stub):
    state = GState(("WB",))
    state.cache = [1]  # CACHE_ENABLED
    world(monkeypatch, items=[FakeItem("a", state=state)])
    out = call(color.cutmaster_reset_clip_grade)
    assert out["before"]["nodes"][0]["cache_mode"] == "CACHE_ENABLED"
    assert out["after"]["nodes"][0]["cache_mode"] == "CACHE_AUTO_ENABLED"


def test_reset_can_restore_labels(monkeypatch, snapshot_stub):
    item = FakeItem("a", state=GState(("WB", "EXP")))
    world(monkeypatch, items=[item])
    out = call(color.cutmaster_reset_clip_grade, restore_labels=True)
    assert out["labels_restored"] == [1, 2] and item.state.labels == ["WB", "EXP"]


def test_reset_refusal_raises(monkeypatch, snapshot_stub):
    item = FakeItem("a")
    item.state.reset_ok = False
    world(monkeypatch, items=[item])
    with pytest.raises(WriteNotApplied):
        color.cutmaster_reset_clip_grade()


# --- R-011 grab still -------------------------------------------------------------------


def test_grab_still_reports_the_new_index(monkeypatch):
    from _l4_fakes import FakeAlbum, FakeGallery

    _, project, tl = world(monkeypatch)
    album = FakeAlbum("Stills 1", labels=("a", "b"))
    project.gallery = FakeGallery([album])
    tl.still_album = album
    out = call(color.cutmaster_grab_still)
    assert out == {
        "album": "Stills 1",
        "stills_before": 2,
        "stills_after": 3,
        "new_still_index": 1,  # a new still is sorted in at the front here, as in Resolve
        "verified": True,
    }
    tl.grab_ok = False
    with pytest.raises(WriteNotApplied):
        color.cutmaster_grab_still()


def test_grab_still_puts_the_page_back_when_the_grab_moves_it(monkeypatch):
    # Measured 21.2.1.7: GrabStill works from Edit and itself switches Resolve to Color.
    from _l4_fakes import FakeAlbum, FakeGallery

    resolve, project, tl = world(monkeypatch)
    album = FakeAlbum("Stills 1")
    project.gallery = FakeGallery([album])
    resolve.page = "edit"
    grab = tl.GrabStill

    def moving_grab():
        resolve.page = "color"
        return grab()

    tl.GrabStill = moving_grab
    tl.still_album = album
    call(color.cutmaster_grab_still)
    assert resolve.page == "edit"


# --- V0: the whole lane's call-site rules -----------------------------------------------


def _src(*rel):
    return (SRC.joinpath(*rel)).read_text()


def test_apply_grade_from_drx_has_one_call_site_in_src():
    hits = []
    for path in SRC.rglob("*.py"):
        if "ledger" in path.parts:  # the ledger names the symbol; it never calls it
            continue
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if re.search(r"\.ApplyGradeFromDRX\(", line):
                hits.append(f"{path.relative_to(SRC)}:{n}")
    assert len(hits) == 1 and hits[0].startswith("tools/color.py"), hits


def test_no_bool_graph_calls_and_no_phantom_methods_remain():
    for rel in (("tools", "color.py"), ("tools", "graph.py"), ("workflows", "grade.py")):
        text = _src(*rel)
        assert "GetNodeGraph(clip_level" not in text and "GetNodeGraph(False" not in text, rel
        assert "SetNodeKeyOutputGain(" not in text and ".AddNode(" not in text, rel
        assert "Timeline.ApplyGradeFromDRX(" not in text and "tl.ApplyGradeFromDRX(" not in text
    assert "_get_timeline_item(" not in _src("tools", "color.py")


def test_node_tools_have_layer_and_timeline_graph_parameters():
    for name in (
        "cutmaster_get_node_graph",
        "cutmaster_add_node",
        "cutmaster_set_node_label",
        "cutmaster_set_node_enabled",
        "cutmaster_set_lut",
        "cutmaster_get_lut",
        "cutmaster_set_node_cache_mode",
    ):
        params = inspect.signature(getattr(real_color, name)).parameters
        assert {"layer_index", "timeline_graph", "timeline_item_id", "clip_level"} <= set(params)


def test_item_tools_accept_a_timeline_item_id():
    for name in (
        "cutmaster_get_cdl",
        "cutmaster_set_cdl",
        "cutmaster_reset_clip_grade",
        "cutmaster_copy_grades",
    ):
        params = inspect.signature(getattr(real_color, name)).parameters
        assert any("item_id" in p for p in params), name
