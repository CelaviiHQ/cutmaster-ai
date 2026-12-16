"""L5 Fusion: comp addressing, tool/input tools, readback, undo, inspection (fakes, no Resolve)."""

from __future__ import annotations

import json

import pytest
from l5_fakes import (
    FakeComp,
    FakeFusionItem,
    patch_project,
    project_with,
    rooted_clip_comp,
)

from cutmaster_ai.errors import AddressNotFound, ResolveError
from cutmaster_ai.tools import fusion, fusion_inspect, scripting


@pytest.fixture
def env(monkeypatch):
    comp = rooted_clip_comp()
    item = FakeFusionItem("item1", "Clip", {"Composition 1": comp})
    project, tl = project_with(item)
    patch_project(monkeypatch, project)
    monkeypatch.setattr(fusion, "READBACK_INTERVAL", 0.0)
    monkeypatch.delenv(scripting.CODE_EXEC_ENV, raising=False)
    return type("E", (), {"comp": comp, "item": item, "project": project, "tl": tl})


def call(fn, *a, **k):
    return json.loads(fn(*a, **k))


# R-009 ----------------------------------------------------------------------


def test_id_and_index_reach_the_same_item(env):
    by_idx = fusion.resolve_comp(env.project)[0]
    by_id = fusion.resolve_comp(env.project, timeline_item_id="item1")[0]
    assert by_idx is by_id is env.item


def test_resolve_comp_errors(monkeypatch, env):
    empty = FakeFusionItem("e1", "NoComp", {})
    project, _ = project_with(empty)
    with pytest.raises(AddressNotFound, match="no Fusion comps"):
        fusion.resolve_comp(project)
    with pytest.raises(AddressNotFound, match="out of range"):
        fusion.resolve_comp(env.project, comp_index=3)
    with pytest.raises(AddressNotFound):
        fusion.resolve_comp(env.project, timeline_item_id="nope")


def test_timeline_by_name(env):
    assert fusion.resolve_comp(env.project, timeline="T1", timeline_item_id="item1")[0] is env.item


# R-010 ----------------------------------------------------------------------


def test_tool_list_names_round_trip_through_find_tool(env):
    out = call(fusion.cutmaster_fusion_get_tool_list)
    assert out["count"] == 3
    for t in out["tools"]:
        assert isinstance(t["name"], str)
        assert env.comp.FindTool(t["name"]) is not None
    assert [t["id"] for t in out["tools"]] == ["MediaIn", "Blur", "MediaOut"]


# R-011 ----------------------------------------------------------------------


def test_add_tool_is_unconnected_even_with_a_selection(env):
    env.comp.autoconnect_to_selected = True
    env.comp.selected = env.comp.FindTool("Blur1")
    out = call(fusion.cutmaster_fusion_add_tool, "Blur", name="CM_Blur")
    tool = env.comp.FindTool("CM_Blur")
    assert out["tool"] == "CM_Blur" and out["id"] == "Blur"
    assert tool.inputs["Input"].source is None
    assert ("AddTool", "Blur", (True, False, False), False) in env.comp.calls
    assert env.comp.undo_depth == 0


def test_add_tool_reports_rename_on_collision(env):
    call(fusion.cutmaster_fusion_add_tool, "Blur", name="CM_Blur")
    out = call(fusion.cutmaster_fusion_add_tool, "Blur", name="CM_Blur")
    assert out["tool"] == "CM_Blur1" and "renamed" in out


def test_add_loader_is_locked_and_unlocked(env):
    call(fusion.cutmaster_fusion_add_tool, "Loader")
    assert ("AddTool", "Loader", (True, False, False), True) in env.comp.calls
    assert env.comp.locked is False


def test_add_tool_failure_is_an_error_and_closes_undo(env):
    env.comp.refuse_add = True
    with pytest.raises(ResolveError):
        fusion.cutmaster_fusion_add_tool.__wrapped__("Nope")
    assert env.comp.undo_depth == 0 and not env.comp.locked


# R-012 ----------------------------------------------------------------------


def test_connect_reads_back(env):
    env.comp.add("Background", "Background1")
    out = call(fusion.cutmaster_fusion_connect, "Background1", "MediaOut1")
    assert out["verified"] is True
    assert env.comp.FindTool("MediaOut1").inputs["Input"].source.name == "Background1"


def test_connect_missing_input_names_the_choices(env):
    with pytest.raises(AddressNotFound, match="Did you mean"):
        fusion.cutmaster_fusion_connect.__wrapped__("Blur1", "MediaOut1", input_name="Inpt")


def test_connect_that_does_not_take_is_an_error(env, monkeypatch):
    mo = env.comp.FindTool("MediaOut1")
    monkeypatch.setattr(mo, "ConnectInput", lambda name, src: True)
    with pytest.raises(ResolveError, match="did not read back"):
        fusion.cutmaster_fusion_connect.__wrapped__("MediaIn1", "MediaOut1")


def test_connect_unknown_tool(env):
    with pytest.raises(AddressNotFound):
        fusion.cutmaster_fusion_connect.__wrapped__("Nope", "MediaOut1")


# R-013 ----------------------------------------------------------------------


def _text_tool(env):
    return env.comp.add(
        "TextPlus", "Template", {"StyledText": ("Text", ""), "Blend": ("Number", 1.0),
                                 "Center": ("Point", {1: 0.5, 2: 0.5, 3: 0.0}),
                                 "ApplyMode": ("FuID", "Normal"),
                                 "FrameRenderScript": ("Text", "")}
    )  # fmt: skip


def test_text_input_keeps_a_numeric_looking_string(env):
    _text_tool(env)
    out = call(fusion.cutmaster_fusion_set_input, "Template", "StyledText", "2024")
    assert out["verified"] is True and out["readback"] == "2024"
    assert env.comp.FindTool("Template").inputs["StyledText"].value == "2024"


def test_number_input_and_infinite_refused(env):
    _text_tool(env)
    out = call(fusion.cutmaster_fusion_set_input, "Template", "Blend", "0.5")
    assert out["verified"] is True and out["data_type"] == "Number"
    for bad in ("inf", "nan", "abc"):
        with pytest.raises(ResolveError):
            fusion.cutmaster_fusion_set_input.__wrapped__("Template", "Blend", bad)


@pytest.mark.parametrize("raw", ["[0.25, 0.75]", '{"1": 0.25, "2": 0.75}', "0.25, 0.75"])
def test_point_forms(env, raw):
    _text_tool(env)
    out = call(fusion.cutmaster_fusion_set_input, "Template", "Center", raw)
    assert out["verified"] is True


def test_misspelled_id_is_an_error_with_hint(env):
    _text_tool(env)
    with pytest.raises(AddressNotFound, match="Did you mean"):
        fusion.cutmaster_fusion_set_input.__wrapped__("Template", "Blnd", "0.5")


def test_wrong_type_value_reports_unverified_with_type(env):
    tool = _text_tool(env)
    # the input is typed Text in the fake but reports Number, so a Text value is the wrong type
    tool.inputs["Blend"].dtype = "FuID"
    out = call(fusion.cutmaster_fusion_set_input, "Template", "Blend", "0.5")
    assert out["verified"] is True  # text stored as text: the type decides, not the string
    tool.inputs["Blend"].dtype = "Number"
    tool.SetInput = lambda *a, **k: None  # a write the bridge ignores
    tool.inputs["Blend"].value = 1.0
    out = call(fusion.cutmaster_fusion_set_input, "Template", "Blend", "0.25")
    assert out["verified"] is False and "Blend" in out["warning"] and "Number" in out["warning"]


def test_animated_input_refused(env):
    tool = _text_tool(env)
    spline = env.comp.add("BezierSpline", "BezierSpline1")
    tool.inputs["Blend"].source = spline
    with pytest.raises(ResolveError, match="animated"):
        fusion.cutmaster_fusion_set_input.__wrapped__("Template", "Blend", "0.5")


def test_unsupported_types_refused(env):
    with pytest.raises(ResolveError, match="Image"):
        fusion.cutmaster_fusion_set_input.__wrapped__("Blur1", "Input", "x")


def test_value_writes_happen_unlocked(env):
    _text_tool(env)
    call(fusion.cutmaster_fusion_set_input, "Template", "Blend", "0.5")
    assert env.comp.FindTool("Template").set_log == [("Blend", 0.5, False)]


def test_get_input(env):
    _text_tool(env)
    out = call(fusion.cutmaster_fusion_get_input, "Template", "Blend")
    assert out["value"] == 1.0 and out["data_type"] == "Number"
    with pytest.raises(AddressNotFound):
        fusion.cutmaster_fusion_get_input.__wrapped__("Template", "Nope")


# R-046 ----------------------------------------------------------------------


def test_deferred_write_reads_back_after_retries(env):
    tool = _text_tool(env)
    tool.pending_reads = 2  # the first two reads still see the old value
    out = call(fusion.cutmaster_fusion_set_input, "Template", "Blend", "0.5")
    assert out["verified"] is True and out["deferred"] is True


def test_write_that_never_changes_is_unverified(env):
    tool = _text_tool(env)
    tool.pending_reads = 99
    out = call(fusion.cutmaster_fusion_set_input, "Template", "Blend", "0.5")
    assert out["verified"] is False


def test_immediate_write_is_not_deferred(env):
    _text_tool(env)
    out = call(fusion.cutmaster_fusion_set_input, "Template", "Blend", "0.5")
    assert out["deferred"] is False


# R-047 ----------------------------------------------------------------------


def test_script_inputs_refused_when_switch_set(env, monkeypatch):
    _text_tool(env)
    monkeypatch.setenv(scripting.CODE_EXEC_ENV, "1")
    with pytest.raises(scripting.CodeExecutionDisabled):
        fusion.cutmaster_fusion_set_input.__wrapped__("Template", "FrameRenderScript", "print(1)")
    assert env.comp.FindTool("Template").set_log == []
    out = call(fusion.cutmaster_fusion_set_input, "Template", "Blend", "0.5")
    assert out["verified"] is True


def test_script_input_allowed_with_note(env):
    _text_tool(env)
    out = call(fusion.cutmaster_fusion_set_input, "Template", "FrameRenderScript", "print(1)")
    assert "Automatic scripted actions" in out["note"]


COMP_WITH_SCRIPT = """{
  Tools = ordered() {
    Blur1 = Blur {
      Inputs = {
        FrameRenderScript = Input { Value = "print(1)", },
      },
    },
  },
}"""
CLEAN_COMP = COMP_WITH_SCRIPT.replace("print(1)", "")


def test_scan_embedded_scripts():
    assert fusion.scan_embedded_scripts(COMP_WITH_SCRIPT) == ["FrameRenderScript"]
    assert fusion.scan_embedded_scripts(CLEAN_COMP) == []
    assert fusion.scan_embedded_scripts("{}") == []


def test_import_refused_with_script_when_switch_set(env, tmp_path, monkeypatch):
    f = tmp_path / "a.comp"
    f.write_text(COMP_WITH_SCRIPT)
    monkeypatch.setenv(scripting.CODE_EXEC_ENV, "1")
    with pytest.raises(scripting.CodeExecutionDisabled):
        fusion.cutmaster_import_fusion_comp.__wrapped__(str(f))
    assert len(env.item.comps) == 1
    clean = tmp_path / "b.comp"
    clean.write_text(CLEAN_COMP)
    out = call(fusion.cutmaster_import_fusion_comp, str(clean))
    assert out["embedded_scripts"] == [] and out["comp_count"] == 2


def test_import_lists_scripts_when_enabled(env, tmp_path):
    f = tmp_path / "a.comp"
    f.write_text(COMP_WITH_SCRIPT)
    out = call(fusion.cutmaster_import_fusion_comp, str(f))
    assert out["embedded_scripts"] == ["FrameRenderScript"]


# R-015 ----------------------------------------------------------------------


def test_every_mutation_closes_its_undo_group_even_on_failure(env):
    with pytest.raises(AddressNotFound):
        fusion.cutmaster_fusion_set_input.__wrapped__("Blur1", "Nope", "1")
    assert env.comp.undo_depth == 0
    env.comp.refuse_add = True
    with pytest.raises(ResolveError):
        fusion.cutmaster_fusion_add_tool.__wrapped__("Nope")
    assert env.comp.undo_depth == 0


def test_end_undo_with_none_open_is_safe(env):
    out = call(fusion.cutmaster_fusion_end_undo)
    assert out["undo_group"] == "none open" and env.comp.undo_log == []


def test_undo_group_started_across_calls_ends(env):
    call(fusion.cutmaster_fusion_undo)
    assert env.comp.undo_depth == 1
    out = call(fusion.cutmaster_fusion_end_undo)
    assert out["undo_group"] == "ended" and env.comp.undo_depth == 0


# R-016 ----------------------------------------------------------------------


def test_render_refuses_unrooted_comp(env):
    env.comp.FindTool("MediaOut1").inputs["Input"].source = None
    with pytest.raises(ResolveError, match="no connected path"):
        fusion.cutmaster_fusion_render.__wrapped__()
    assert not any(c[0] == "Render" for c in env.comp.calls)


def test_render_reports_what_render_returned(env):
    out = call(fusion.cutmaster_fusion_render)
    assert out["render_returned"] is True and "captured frame" in out["note"]
    env.comp.render_result = False
    assert call(fusion.cutmaster_fusion_render)["render_returned"] is False


# R-017 ----------------------------------------------------------------------


def test_comp_lifecycle_round_trip(env, tmp_path):
    out = call(fusion.cutmaster_add_fusion_comp)
    assert out["comp_count"] == 2 and out["comp_name"] == "Composition 2"
    assert out["comp_index"] == 2 and out["rooted"] is False  # an empty new comp
    out = call(fusion.cutmaster_rename_fusion_comp, "Composition 2", "Lower third")
    assert out["comp_name"] == "Lower third" and out["comp_index"] == 2
    exp = call(fusion.cutmaster_export_fusion_comp, str(tmp_path / "x.comp"), 2)
    assert exp["comp_name"] == "Lower third"
    out = call(fusion.cutmaster_load_fusion_comp, "Lower third")
    assert out["active"] == "Lower third" and out["comp_index"] == 2
    out = call(fusion.cutmaster_delete_fusion_comp, "Lower third")
    assert out["comp_count"] == 1 and out["deleted"] == "Lower third"


def test_lifecycle_errors(env):
    with pytest.raises(AddressNotFound):
        fusion.cutmaster_delete_fusion_comp.__wrapped__("nope")
    with pytest.raises(AddressNotFound):
        fusion.cutmaster_rename_fusion_comp.__wrapped__("nope", "x")
    with pytest.raises(AddressNotFound):
        fusion.cutmaster_load_fusion_comp.__wrapped__("nope")


# R-018 ----------------------------------------------------------------------


def test_insert_returns_track_and_frames(env, monkeypatch):
    new = FakeFusionItem("n1", "Fusion Composition", {}, start=10, end=130)
    monkeypatch.setattr(env.tl, "InsertFusionCompositionIntoTimeline", lambda: new, raising=False)
    out = call(fusion.cutmaster_insert_fusion_comp_into_timeline)
    assert out["track"] == ["video", 1] and (out["start"], out["end"], out["duration"]) == (
        10,
        130,
        120,
    )


def test_insert_none_explains_v1_lock(env, monkeypatch):
    monkeypatch.setattr(env.tl, "InsertFusionCompositionIntoTimeline", lambda: None, raising=False)
    with pytest.raises(ResolveError, match="Video track 1 may be locked"):
        fusion.cutmaster_insert_fusion_comp_into_timeline.__wrapped__()


# R-021 ----------------------------------------------------------------------


def _rooted(comp, item):
    return fusion.render_safety(comp, item)


def test_four_comps_from_the_lane(env):
    clip = FakeFusionItem(media=True)
    title = FakeFusionItem(media=False)
    # 1. clip comp MediaIn -> MediaOut: rooted
    assert _rooted(env.comp, clip)["safe"] is True
    # 2. title comp TextPlus -> MediaOut: rooted
    t = FakeComp()
    tp = t.add("TextPlus", "Text1")
    mo = t.add("MediaOut", "MediaOut1", {"Input": ("Image", None)})
    mo.inputs["Input"].source = tp
    assert _rooted(t, title)["safe"] is True
    # 3. MediaOut disconnected
    c = rooted_clip_comp()
    c.FindTool("MediaOut1").inputs["Input"].source = None
    res = _rooted(c, clip)
    assert not res["safe"] and any("no connected path" in r for r in res["reasons"])
    # 4. clip comp whose MediaOut descends only from a Background
    d = FakeComp()
    d.add("MediaIn", "MediaIn1")
    bg = d.add("Background", "Background1")
    out = d.add("MediaOut", "MediaOut1", {"Input": ("Image", None)})
    out.inputs["Input"].source = bg
    res = _rooted(d, clip)
    assert not res["safe"] and any("MediaIn" in r for r in res["reasons"])
    assert _rooted(d, title)["safe"] is True  # the same graph on a title comp is fine


def test_check_render_safe_tool(env):
    out = call(fusion_inspect.cutmaster_fusion_check_render_safe)
    assert out == {"safe": True, "reasons": [], "tool_count": 3}


def test_empty_comp_reasons(env):
    out = fusion.render_safety(FakeComp(), None)
    assert out["safe"] is False and "Comp has no tools." in out["reasons"]


# R-022 / R-023 --------------------------------------------------------------


def test_animated_inputs_ignores_image_links_and_lists_keyed_ones(env):
    blur = env.comp.FindTool("Blur1")
    spline = env.comp.add("BezierSpline", "BezierSpline1")
    spline.GetKeyFrames = lambda: {1: 0.0, 24: 1.0}
    blur.inputs["XBlurSize"].source = spline
    out = call(fusion_inspect.cutmaster_fusion_list_animated_inputs)
    assert out["count"] == 1
    entry = out["animated_inputs"][0]
    assert entry["tool"] == "Blur1" and entry["input"] == "XBlurSize"
    assert entry["modifier"] == "BezierSpline" and entry["keyframes"] == {"1": 0.0, "24": 1.0}


def test_expression_counts_as_animated(env):
    env.comp.FindTool("Blur1").inputs["XBlurSize"].expression = "time"
    out = call(fusion_inspect.cutmaster_fusion_list_animated_inputs)
    assert out["count"] == 1 and out["animated_inputs"][0]["expression"] == "time"


def test_modifier_ids():
    assert fusion_inspect.is_modifier_id("PolyPath")
    assert fusion_inspect.is_modifier_id("PerturbNumber")
    assert not fusion_inspect.is_modifier_id("Blur")


def test_probe_lists_real_input_ids_not_dict_keys(env):
    out = call(fusion_inspect.cutmaster_fusion_probe_comp)
    blur = next(t for t in out["page"] if t["name"] == "Blur1")
    assert blur["inputs"] == ["Input", "XBlurSize"]
    assert all(isinstance(i, str) for t in out["page"] for i in t["inputs"])


def test_probe_pagination(env):
    first = call(fusion_inspect.cutmaster_fusion_probe_comp, limit=2)
    assert first["page_size"] == 2 and first["next_cursor"]
    second = call(fusion_inspect.cutmaster_fusion_probe_comp, cursor=first["next_cursor"], limit=2)
    assert second["page_size"] == 1 and second["next_cursor"] is None


def test_boundary_report(env):
    out = call(fusion_inspect.cutmaster_fusion_boundary_report)
    assert out["tool_count"] == 3 and out["output_tools"] == ["MediaOut1"]
    assert out["input_tools"] == ["MediaIn1"] and out["render_end"] == 100


# Live 21.2.1.7 measurements: import replaces the active comp; the active comp cannot be deleted.


def test_import_onto_an_item_with_a_comp_reports_replacement(env, tmp_path):
    env.item.import_replaces_active = True
    f = tmp_path / "a.comp"
    f.write_text("Composition {}")
    res = call(fusion.cutmaster_import_fusion_comp, str(f), timeline_item_id="item1")
    assert res["replaced_active_comp"] is True
    assert res["comp_name"] is None and res["comp_count"] == 1


def test_delete_of_the_active_comp_names_the_cause(env):
    env.item.comps["Second"] = FakeComp()
    env.item.active = "Second"
    out = fusion.cutmaster_delete_fusion_comp("Second", timeline_item_id="item1")
    assert out.startswith("Error") and "active composition" in out
