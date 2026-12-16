"""L5 Phase 3: comp scopes, modifiers, keyframes, bulk writes, graph edits, title text (fakes, no Resolve)."""

from __future__ import annotations

import json

import pytest
from l5_anim_fakes import AnimComp, EffectItem, FakeEffect, FakeSpline, text_comp
from l5_fakes import patch_project, project_with

from cutmaster_ai.errors import AddressNotFound, InvalidAddress, ResolveError, WriteNotApplied
from cutmaster_ai.tools import fusion, fusion_anim, fusion_inspect, scripting


@pytest.fixture
def env(monkeypatch):
    comp = text_comp()
    item = EffectItem("title1", "Text+", {"Composition 1": comp}, media=False)
    project, tl = project_with(item)
    patch_project(monkeypatch, project)
    monkeypatch.setattr(fusion_anim, "_boilerplate", lambda: (None, project, None))
    monkeypatch.setattr(fusion, "READBACK_INTERVAL", 0.0)
    monkeypatch.delenv(scripting.CODE_EXEC_ENV, raising=False)
    return type("E", (), {"comp": comp, "item": item, "project": project})


def call(fn, *a, **k):
    return json.loads(fn(*a, **k))


def tpl(env):
    return env.comp.FindTool("Template")


# P-001 / P-041: scopes -------------------------------------------------------


def test_comp_by_name(env):
    item, comp = fusion.resolve_comp(
        env.project, timeline_item_id="title1", comp_name="Composition 1"
    )
    assert comp is env.comp and item is env.item
    with pytest.raises(AddressNotFound, match="has: \\['Composition 1'\\]"):
        fusion.resolve_comp(env.project, timeline_item_id="title1", comp_name="Nope")


def test_bogus_scope_is_refused(env):
    with pytest.raises(InvalidAddress, match="scope"):
        fusion.resolve_comp(env.project, scope="everywhere")


def test_page_scope_uses_the_fusion_page_comp(env, monkeypatch):
    class Fu:
        def GetCurrentComp(self):
            return env.comp

    class App:
        def __init__(self, fu):
            self._fu = fu

        def Fusion(self):
            return self._fu

    monkeypatch.setattr(fusion, "get_resolve", lambda: App(Fu()))
    item, comp = fusion.resolve_comp(env.project, scope="page")
    assert item is None and comp is env.comp
    monkeypatch.setattr(
        fusion, "get_resolve", lambda: App(type("N", (), {"GetCurrentComp": lambda s: None})())
    )
    with pytest.raises(AddressNotFound, match="Fusion page"):
        fusion.resolve_comp(env.project, scope="page")


def test_effect_scope_errors_and_hits(env):
    other = AnimComp()
    eff1 = FakeEffect(
        {"id": "Fusion/Fusion Effects/Glow", "name": "Glow", "category": "fusion"}, env.comp
    )
    eff2 = FakeEffect(
        {"id": "Fusion/Fusion Effects/Blur", "name": "Blur", "category": "fusion"}, other
    )
    odd = FakeEffect({"id": "x", "name": "Not fusion", "category": "fusion"}, None)
    with pytest.raises(AddressNotFound, match="no Fusion effects"):
        fusion.resolve_comp(env.project, timeline_item_id="title1", scope="effect")
    env.item.effects = {"fusion": [eff1, eff2, odd]}
    with pytest.raises(AddressNotFound, match="pass effect_index"):
        fusion.resolve_comp(env.project, timeline_item_id="title1", scope="effect")
    with pytest.raises(AddressNotFound, match="out of range"):
        fusion.resolve_comp(env.project, timeline_item_id="title1", scope="effect", effect_index=9)
    with pytest.raises(AddressNotFound, match="not a Fusion effect"):
        fusion.resolve_comp(env.project, timeline_item_id="title1", scope="effect", effect_index=3)
    assert (
        fusion.resolve_comp(env.project, timeline_item_id="title1", scope="effect", effect_index=1)[
            1
        ]
        is env.comp
    )
    assert (
        fusion.resolve_comp(
            env.project,
            timeline_item_id="title1",
            scope="effect",
            effect_id="Fusion/Fusion Effects/Blur",
        )[1]
        is other
    )
    with pytest.raises(AddressNotFound, match="No Fusion effect with id"):
        fusion.resolve_comp(
            env.project, timeline_item_id="title1", scope="effect", effect_id="nope"
        )
    env.item.effects = {"fusion": [eff1]}
    assert (
        fusion.resolve_comp(env.project, timeline_item_id="title1", scope="effect")[1] is env.comp
    )


def test_tools_take_the_new_scope_params(env):
    env.item.effects = {
        "fusion": [FakeEffect({"id": "e", "name": "E", "category": "fusion"}, env.comp)]
    }
    out = call(fusion.cutmaster_fusion_get_tool_list, timeline_item_id="title1", scope="effect")
    assert out["count"] == 2
    out = call(
        fusion_inspect.cutmaster_fusion_boundary_report,
        timeline_item_id="title1",
        comp_name="Composition 1",
    )
    assert out["tool_count"] == 2


# P-002 ----------------------------------------------------------------------


def test_modifier_aliases():
    assert fusion_anim.modifier_id("Follower") == "StyledTextFollower"
    assert fusion_anim.modifier_id("B-Spline") == "NURBSpline"
    assert fusion_anim.modifier_id("Path") == "PolyPath"
    assert fusion_anim.modifier_id("Anim Curves") == "LUTLookup"
    assert fusion_anim.modifier_id("BezierSpline") == "BezierSpline"
    with pytest.raises(InvalidAddress, match="family"):
        fusion_anim.modifier_id("Perturb")


def test_add_modifier_attaches_and_reads_back(env):
    out = call(
        fusion_anim.cutmaster_fusion_add_modifier,
        tool_name="Template",
        input_name="StyledText",
        modifier="Follower",
        timeline_item_id="title1",
    )
    assert out["modifier"] == "StyledTextFollower" and out["verified"] is True
    assert env.comp.undo_depth == 0


def test_add_modifier_refuses_a_nest_control_and_names_its_members(env):
    before = len(env.comp.tools)
    with pytest.raises(InvalidAddress, match="SoftnessX1"):
        fusion_anim.cutmaster_fusion_add_modifier.__wrapped__(
            tool_name="Template", input_name="Softness1", timeline_item_id="title1"
        )
    assert len(env.comp.tools) == before  # no orphan left behind


def test_add_modifier_bad_id_removes_the_orphan_tool(env):
    before = len(env.comp.tools)
    with pytest.raises(WriteNotApplied, match="orphan"):
        fusion_anim.cutmaster_fusion_add_modifier.__wrapped__(
            tool_name="Template", input_name="Size", modifier="BSpline", timeline_item_id="title1"
        )
    assert len(env.comp.tools) == before
    assert env.comp.undo_depth == 0


def test_add_modifier_refuses_an_input_that_is_connected(env):
    fusion_anim.cutmaster_fusion_add_modifier(
        tool_name="Template", input_name="Size", timeline_item_id="title1"
    )
    with pytest.raises(ResolveError, match="already has a connected output"):
        fusion_anim.cutmaster_fusion_add_modifier.__wrapped__(
            tool_name="Template", input_name="Size", timeline_item_id="title1"
        )


# P-003 to P-005 ---------------------------------------------------------------


def key(env, frame, value, input_name="Size"):
    return call(
        fusion_anim.cutmaster_fusion_add_keyframe,
        tool_name="Template",
        input_name=input_name,
        frame=frame,
        value=value,
        timeline_item_id="title1",
    )


def test_add_keyframe_attaches_a_spline_and_removes_the_stray_key(env):
    out = key(env, 10, "0.1")
    assert out["attached"] is True and out["modifier"] == "BezierSpline"
    assert out["keys"] == [10.0] and out["removed_stray_keys"] == [0.0]
    assert out["verified"] is True and out["readback"] == pytest.approx(0.1)
    out = key(env, 20, "0.4")
    assert out["attached"] is False and out["keys"] == [10.0, 20.0]
    assert tpl(env).GetInput("Size", 15) == pytest.approx(0.25)
    assert env.comp.locked is False and env.comp.undo_depth == 0


def test_add_keyframe_at_the_current_frame_keeps_the_initial_key(env):
    out = key(env, 0, "0.2")
    assert out["keys"] == [0.0] and out["removed_stray_keys"] == []


def test_add_keyframe_on_a_point_uses_a_path_and_deletes_the_stray_key_by_keyed_none(env):
    out = key(env, 5, "[0.2, 0.3]", "Center")
    assert out["modifier"] == "PolyPath" and out["keys"] == [5.0]
    assert out["removed_stray_keys"] == [0.0] and out["stray_keys_remaining"] == []
    assert out["verified"] is True


def test_add_keyframe_refuses_text_expression_and_non_key_modifiers(env):
    with pytest.raises(ResolveError, match="only Number and Point"):
        fusion_anim.cutmaster_fusion_add_keyframe.__wrapped__(
            tool_name="Template",
            input_name="StyledText",
            frame=0,
            value="x",
            timeline_item_id="title1",
        )
    tpl(env).inputs["Size"].expression = "time"
    with pytest.raises(ResolveError, match="expression"):
        fusion_anim.cutmaster_fusion_add_keyframe.__wrapped__(
            tool_name="Template", input_name="Size", frame=5, value="0.1", timeline_item_id="title1"
        )
    tpl(env).inputs["Size"].expression = ""
    tpl(env).inputs["Red1"].source = env.comp.add("Expression", "Expression1")
    with pytest.raises(ResolveError, match="holds no keys"):
        fusion_anim.cutmaster_fusion_add_keyframe.__wrapped__(
            tool_name="Template", input_name="Red1", frame=5, value="0.1", timeline_item_id="title1"
        )


def test_get_keyframes_reads_both_shapes(env):
    key(env, 10, "0.1")
    key(env, 20, "0.4")
    out = call(
        fusion_anim.cutmaster_fusion_get_keyframes,
        tool_name="Template",
        input_name="Size",
        timeline_item_id="title1",
    )
    assert out["modifier"] == "BezierSpline"
    assert [(k["frame"], round(k["value"], 2)) for k in out["keys"]] == [(10.0, 0.1), (20.0, 0.4)]
    key(env, 5, "[0.2, 0.3]", "Center")
    out = call(
        fusion_anim.cutmaster_fusion_get_keyframes,
        tool_name="Template",
        input_name="Center",
        timeline_item_id="title1",
    )
    assert out["modifier"] == "PolyPath" and out["keys"][0]["frame"] == 5.0
    assert out["keys"][0]["value"]["1"] == pytest.approx(0.2)
    empty = call(
        fusion_anim.cutmaster_fusion_get_keyframes,
        tool_name="Template",
        input_name="Red1",
        timeline_item_id="title1",
    )
    assert empty["keys"] == [] and empty["modifier"] is None


def test_delete_keyframe_and_its_three_refusals(env):
    key(env, 10, "0.1")
    key(env, 20, "0.4")
    out = call(
        fusion_anim.cutmaster_fusion_delete_keyframe,
        tool_name="Template",
        input_name="Size",
        frame=10,
        timeline_item_id="title1",
    )
    assert out["keys"] == [20.0] and out["verified"] is True
    with pytest.raises(AddressNotFound, match="no key at frame 99"):
        fusion_anim.cutmaster_fusion_delete_keyframe.__wrapped__(
            tool_name="Template", input_name="Size", frame=99, timeline_item_id="title1"
        )
    with pytest.raises(ResolveError, match="only key"):
        fusion_anim.cutmaster_fusion_delete_keyframe.__wrapped__(
            tool_name="Template", input_name="Size", frame=20, timeline_item_id="title1"
        )
    with pytest.raises(ResolveError, match="not animated"):
        fusion_anim.cutmaster_fusion_delete_keyframe.__wrapped__(
            tool_name="Template", input_name="Red1", frame=0, timeline_item_id="title1"
        )


def test_delete_keyframe_on_a_path_goes_through_a_keyed_none(env):
    key(env, 5, "[0.2, 0.3]", "Center")
    key(env, 15, "[0.8, 0.7]", "Center")
    out = call(
        fusion_anim.cutmaster_fusion_delete_keyframe,
        tool_name="Template",
        input_name="Center",
        frame=5,
        timeline_item_id="title1",
    )
    assert out["keys"] == [15.0]


# P-006 / P-007 ------------------------------------------------------------------


def test_bulk_set_inputs_applies_the_good_ones_and_reports_the_bad(env):
    ops = [{"tool": "Template", "input": "Size", "value": 0.2}]
    ops += [{"tool": "Template", "input": "Red1", "value": 0.5}]
    ops += [{"tool": "Template", "input": "Nope", "value": 1}]
    ops += [{"tool": "Nope", "input": "Size", "value": 1}]
    ops += [{"tool": "Template", "input": "Center", "value": [0.3, 0.4]}]
    ops += [{"tool": "Template", "input": "StyledText", "value": "Hi"}]
    out = call(fusion_anim.cutmaster_fusion_bulk_set_inputs, ops=ops, timeline_item_id="title1")
    assert out["applied"] == 4 and out["failed"] == 2
    assert [r["ok"] for r in out["results"]] == [True, True, False, False, True, True]
    assert tpl(env).GetInput("StyledText") == "Hi"
    assert tpl(env).GetInput("Center")[1] == pytest.approx(0.3)
    assert env.comp.undo_depth == 0 and env.comp.locked is False


def test_bulk_set_inputs_stop_on_error_runs_nothing_after_a_bad_validation(env):
    ops = [
        {"tool": "Template", "input": "Size", "value": 0.2},
        {"tool": "Template", "input": "Nope", "value": 1},
    ]
    out = call(
        fusion_anim.cutmaster_fusion_bulk_set_inputs,
        ops=ops,
        stop_on_error=True,
        timeline_item_id="title1",
    )
    assert out["applied"] == 0
    assert tpl(env).GetInput("Size") == 0.5


def test_bulk_set_inputs_with_time_keys_the_value(env):
    ops = [{"tool": "Template", "input": "Size", "value": 0.1, "time": 12}]
    out = call(fusion_anim.cutmaster_fusion_bulk_set_inputs, ops=ops, timeline_item_id="title1")
    assert out["applied"] == 1
    assert tpl(env).inputs["Size"].source.keys == {12.0: pytest.approx(0.1)}


def test_bulk_set_inputs_gates_render_script_inputs(env, monkeypatch):
    env.comp.FindTool("Template").inputs["FrameRenderScript"] = fusion_anim_input(
        env, "FrameRenderScript"
    )
    monkeypatch.setenv(scripting.CODE_EXEC_ENV, "1")
    ops = [
        {"tool": "Template", "input": "FrameRenderScript", "value": "print(1)"},
        {"tool": "Template", "input": "Size", "value": 0.3},
    ]
    out = call(fusion_anim.cutmaster_fusion_bulk_set_inputs, ops=ops, timeline_item_id="title1")
    assert [r["ok"] for r in out["results"]] == [False, True]
    assert out["results"][0]["code"] == "CODE_EXECUTION_DISABLED"


def fusion_anim_input(env, iid):
    from l5_anim_fakes import AnimInput

    return AnimInput(tpl(env), iid, "Text", "")


def test_bulk_set_inputs_limits(env):
    with pytest.raises(InvalidAddress, match="non-empty"):
        fusion_anim.cutmaster_fusion_bulk_set_inputs.__wrapped__(ops=[], timeline_item_id="title1")
    with pytest.raises(InvalidAddress, match="limit"):
        fusion_anim.cutmaster_fusion_bulk_set_inputs.__wrapped__(
            ops=[{"tool": "Template", "input": "Size", "value": 1}] * 201, timeline_item_id="title1"
        )


def test_bulk_set_expressions_set_clear_and_refuse(env, monkeypatch):
    ops = [{"tool": "Template", "input": "Size", "expression": "time * 0.01"}]
    out = call(
        fusion_anim.cutmaster_fusion_bulk_set_expressions, ops=ops, timeline_item_id="title1"
    )
    assert out["applied"] == 1 and out["results"][0]["expression"] == "time * 0.01"
    ops = [{"tool": "Template", "input": "Size", "expression": None}]
    out = call(
        fusion_anim.cutmaster_fusion_bulk_set_expressions, ops=ops, timeline_item_id="title1"
    )
    assert out["applied"] == 1 and out["results"][0]["cleared"] is True
    assert out["results"][0]["expression"] is None
    ops = [{"tool": "Template", "input": "Size", "expression": ""}]
    out = call(
        fusion_anim.cutmaster_fusion_bulk_set_expressions, ops=ops, timeline_item_id="title1"
    )
    assert out["failed"] == 1 and "empty string" in out["results"][0]["error"]
    monkeypatch.setenv(scripting.CODE_EXEC_ENV, "1")
    with pytest.raises(scripting.CodeExecutionDisabled):
        fusion_anim.cutmaster_fusion_bulk_set_expressions.__wrapped__(
            ops=ops, timeline_item_id="title1"
        )


# P-008 ----------------------------------------------------------------------


def test_disconnect_removes_a_modifier_a_link_and_reports_nothing_to_do(env):
    key(env, 10, "0.1")
    out = call(
        fusion_anim.cutmaster_fusion_disconnect,
        tool_name="Template",
        input_name="Size",
        timeline_item_id="title1",
    )
    assert out["removed"] == "modifier" and out["verified"] is True
    assert tpl(env).inputs["Size"].source is None
    out = call(
        fusion_anim.cutmaster_fusion_disconnect,
        tool_name="MediaOut1",
        input_name="Input",
        timeline_item_id="title1",
    )
    assert out["removed"] == "connection"
    out = call(
        fusion_anim.cutmaster_fusion_disconnect,
        tool_name="MediaOut1",
        input_name="Input",
        timeline_item_id="title1",
    )
    assert out["removed"] is None
    # the plain write that did nothing while animated works now
    assert call(
        fusion.cutmaster_fusion_set_input,
        tool_name="Template",
        input_name="Size",
        value="0.9",
        timeline_item_id="title1",
    )["verified"]


# P-009 to P-011 ---------------------------------------------------------------


def test_get_inputs_pages_and_marks_passive_and_animated(env):
    key(env, 10, "0.1")
    out = call(
        fusion_anim.cutmaster_fusion_get_inputs,
        tool_name="Template",
        limit=3,
        timeline_item_id="title1",
    )
    assert len(out["inputs"]) == 3 and out["next_cursor"]
    more = call(
        fusion_anim.cutmaster_fusion_get_inputs,
        tool_name="Template",
        cursor=out["next_cursor"],
        limit=500,
        timeline_item_id="title1",
    )
    rows = {r["id"]: r for r in out["inputs"] + more["inputs"]}
    assert rows["Softness1"]["passive"] is True
    assert rows["Size"]["animated"] is True and rows["Size"]["connected_to"].startswith(
        "TemplateSize"
    )
    assert rows["Red1"]["animated"] is False and rows["StyledText"]["data_type"] == "Text"
    with pytest.raises(InvalidAddress):
        fusion_anim.cutmaster_fusion_get_inputs.__wrapped__(
            tool_name="Template", limit=0, timeline_item_id="title1"
        )


def test_get_outputs_lists_connected_inputs(env):
    out = call(
        fusion_anim.cutmaster_fusion_get_outputs, tool_name="Template", timeline_item_id="title1"
    )
    assert out["outputs"] == [
        {
            "id": "Output",
            "name": "Output",
            "data_type": "Image",
            "connected_inputs": ["MediaOut1.Input"],
        }
    ]


def test_set_attrs_reads_back_and_refuses_other_prefixes(env):
    out = call(
        fusion_anim.cutmaster_fusion_set_attrs,
        attrs={"COMPN_RenderEnd": 99},
        timeline_item_id="title1",
    )
    assert out["verified"] is True and out["results"]["COMPN_RenderEnd"]["before"] == 100
    with pytest.raises(InvalidAddress, match="COMPN_"):
        fusion_anim.cutmaster_fusion_set_attrs.__wrapped__(
            attrs={"Foo": 1}, timeline_item_id="title1"
        )
    out = call(
        fusion_anim.cutmaster_fusion_set_attrs,
        attrs={"COMPN_NoSuchKey": 1},
        timeline_item_id="title1",
    )
    assert out["verified"] is False  # Fusion ignores an unknown key silently
    out = call(
        fusion_anim.cutmaster_fusion_set_attrs,
        attrs={"TOOLB_PassThrough": True},
        tool_name="Template",
        timeline_item_id="title1",
    )
    assert out["target"] == "Template" and out["verified"] is True


# P-012 / P-013 ------------------------------------------------------------------


def test_copy_tool_round_trips_values_without_links(env):
    tpl(env).SetInput("Size", 0.77)
    tpl(env).SetInput("StyledText", "Copy me")
    tpl(env).inputs["EffectMask"].source = env.comp.add("RectangleMask", "Mask1")
    out = call(
        fusion_anim.cutmaster_fusion_copy_tool,
        tool_name="Template",
        new_name="CM_Copy",
        timeline_item_id="title1",
    )
    assert out["copy"] == "CM_Copy" and out["verified"] is True and out["mismatches"] == []
    new = env.comp.FindTool("CM_Copy")
    assert new.GetInput("Size") == 0.77 and new.GetInput("StyledText") == "Copy me"
    assert new.inputs["EffectMask"].source is None
    assert env.comp.undo_depth == 0


def test_add_mask_adds_writes_and_connects(env):
    out = call(
        fusion_anim.cutmaster_fusion_add_mask,
        target_tool="Template",
        shape="ellipse",
        center="[0.3, 0.6]",
        width=0.4,
        height=0.2,
        soft_edge=0.05,
        invert=True,
        name="CM_Mask",
        timeline_item_id="title1",
    )
    assert out["verified"] is True and out["connected"] is True and out["id"] == "EllipseMask"
    mask = env.comp.FindTool("CM_Mask")
    assert tpl(env).inputs["EffectMask"].source is mask
    assert mask.GetInput("Width") == 0.4 and mask.GetInput("Invert") == 1.0
    # values are written outside any lock
    assert all(not locked for (name, _v, locked) in mask.set_log)
    with pytest.raises(InvalidAddress, match="shape"):
        fusion_anim.cutmaster_fusion_add_mask.__wrapped__(
            target_tool="Template", shape="star", timeline_item_id="title1"
        )


# P-014 / P-015 ------------------------------------------------------------------


def test_set_and_get_title_text(env):
    out = call(fusion.cutmaster_set_title_text, text="LIVE", timeline_item_id="title1")
    assert out["verified"] is True and out["previous"] == "Hello" and out["tool"] == "Template"
    got = call(fusion.cutmaster_get_title_text, timeline_item_id="title1")
    assert got == {"tool": "Template", "text": "LIVE", "animated": False, "modifier": None}
    out = call(fusion.cutmaster_set_title_text, text="2024", timeline_item_id="title1")
    assert out["readback"] == "2024"  # a string stays a string


def test_set_title_text_refuses_animated_text_and_does_not_disconnect(env):
    fusion_anim.cutmaster_fusion_add_modifier(
        tool_name="Template",
        input_name="StyledText",
        modifier="Follower",
        timeline_item_id="title1",
    )
    with pytest.raises(ResolveError, match="animated"):
        fusion.cutmaster_set_title_text.__wrapped__(text="X", timeline_item_id="title1")
    assert tpl(env).inputs["StyledText"].source is not None
    assert call(fusion.cutmaster_get_title_text, timeline_item_id="title1")["animated"] is True


def test_title_tool_is_found_by_regid_when_it_is_not_called_template(env):
    tpl(env).name = "Title1"
    assert call(fusion.cutmaster_get_title_text, timeline_item_id="title1")["tool"] == "Title1"
    for t in list(env.comp.tools):
        if t.reg_id == "TextPlus":
            env.comp.tools.remove(t)
    with pytest.raises(AddressNotFound, match="No Text\\+ tool"):
        fusion.cutmaster_get_title_text.__wrapped__(timeline_item_id="title1")


def test_spline_fake_is_a_fake_tool():
    assert issubclass(FakeSpline, object)


def test_a_sentinel_frame_is_not_a_key(env):
    spl = FakeSpline("LUTLookup", "AnimCurves1", env.comp, tpl(env).inputs["Size"])
    spl.GetKeyFrames = lambda: {1: 1000000000.0}
    env.comp.tools.append(spl)
    tpl(env).inputs["Size"].source = spl
    out = call(
        fusion_anim.cutmaster_fusion_get_keyframes,
        tool_name="Template",
        input_name="Size",
        timeline_item_id="title1",
    )
    assert out["modifier"] == "LUTLookup" and out["keys"] == []
