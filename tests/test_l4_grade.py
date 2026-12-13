"""L4 grade workflows: quick grade, batch LUT, copy to all, six-node log setup, camera tables."""

import inspect
import json

import pytest
from _l4_fakes import (
    TEMPLATE_LABELS,
    FakeAlbum,
    FakeGallery,
    FakeItem,
    FakeProject,
    FakeResolve,
    FakeTimeline,
    GState,
    OldGraph,
)

from cutmaster_ai.errors import ConfirmationRequired, InvalidAddress
from cutmaster_ai.tools import color as real_color
from cutmaster_ai.workflows import grade as real_grade


class _Raw:
    def __getattr__(self, name):
        return inspect.unwrap(getattr(real_grade, name))


grade = _Raw()


def call(fn, *a, **k):
    return json.loads(fn(*a, **k))


@pytest.fixture
def master(tmp_path, monkeypatch):
    """A fake master LUT folder holding every table entry, plus a look and the DECSFILM LUT."""
    root = tmp_path / "LUT"
    for rel in [*real_grade.CAMERA_CST_LUTS.values(), *real_grade.FILM_LOOK_LUTS.values()]:
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("lut")
    decs = tmp_path / "DECSFILM.cube"
    decs.write_text("decs")
    monkeypatch.setattr(real_grade, "master_lut_dir", lambda: root)
    monkeypatch.setattr(real_grade, "DECSFILM_LUT", str(decs))
    return root


def world(monkeypatch, items, build="21.2.1.7"):
    tl = FakeTimeline(items)
    project = FakeProject(tl)
    project.gallery = FakeGallery([FakeAlbum("Stills 1")])
    resolve = FakeResolve()
    tl.still_album = project.gallery.current
    for mod in (real_grade, real_color):
        monkeypatch.setattr(mod, "_boilerplate", lambda: (resolve, project, None))
    monkeypatch.setattr(real_color, "known_build_string", lambda: build)
    return resolve, project, tl


# --- camera and look tables (R-039, R-040) -----------------------------------------------


def test_every_alias_still_resolves_to_a_known_camera():
    known = set(real_grade.CAMERA_CST_LUTS) | set(real_grade.CAMERA_MANUAL_CST)
    for alias in real_grade._CAMERA_ALIASES:
        key, manual = real_grade._resolve_camera_format(alias)
        assert key in known, alias
        assert manual == (key in real_grade.CAMERA_MANUAL_CST), alias
    for key in known:
        assert real_grade._resolve_camera_format(key)[0] == key


def test_table_entries_are_master_relative_and_resolve_under_a_fake_root(master):
    for rel in [*real_grade.CAMERA_CST_LUTS.values(), *real_grade.FILM_LOOK_LUTS.values()]:
        assert not rel.startswith("/") and "Application Support" not in rel
        assert real_grade._lut_file(rel), rel
    assert real_grade.master_lut_path("Sony/x.cube") == str(master / "Sony" / "x.cube")


def test_osmo_pocket_3_is_a_builtin_camera_now():
    assert real_grade._resolve_camera_format("osmo pocket 3") == ("dji-osmo-pocket-3", False)
    assert real_grade._resolve_camera_format("dji mini 4") == ("dji-dlog-m", True)
    assert "Osmo Pocket 3" not in real_grade.CAMERA_MANUAL_CST["dji-dlog-m"]["cameras"]


def test_list_cst_luts_reports_both_forms(master):
    out = call(grade.cutmaster_list_cst_luts)
    sony = out["automatic_cst_cameras"]["sony-slog3"]
    assert sony["set_lut_path"] == "Sony/SLog3SGamut3.CineToLC-709TypeA.cube" and sony["exists"]
    assert sony["path"] == str(master / sony["set_lut_path"])
    assert all(v["exists"] for v in out["automatic_cst_cameras"].values())
    assert out["custom_luts"]["decsfilm"]["exists"] is True


# --- quick grade (R-037) -----------------------------------------------------------------


def test_quick_grade_reports_each_action_from_a_read_back(monkeypatch):
    item = FakeItem("a")
    world(monkeypatch, [item])
    out = call(
        grade.cutmaster_quick_grade,
        lut_path="Sony/a.cube",
        slope_r=1.2,
        grab_still=True,
    )
    assert out["failed"] == []
    assert out["actions"]["lut"]["verified"] and out["actions"]["lut"]["readback"] == "Sony/a.cube"
    assert out["actions"]["cdl"]["verified"] is True
    assert out["actions"]["label"] == {"requested": "LUT", "readback": "LUT", "verified": True}
    assert out["actions"]["still"]["new_still_index"] == 1
    assert item.layer_calls and all(isinstance(layer, int) for layer in item.layer_calls)


def test_quick_grade_label_needs_21_1_2(monkeypatch):
    world(monkeypatch, [FakeItem("a", graph_cls=OldGraph, cdl_api=False)], build="21.0.0b.20")
    out = call(grade.cutmaster_quick_grade, slope_r=1.2)
    assert out["actions"]["label"]["label_applied"] is False
    assert out["actions"]["cdl"]["verified"] is None


def test_quick_grade_uses_the_first_gradeable_clip_and_says_so(monkeypatch):
    world(monkeypatch, [FakeItem("t", kind="generator"), FakeItem("c", name="clip")])
    out = call(grade.cutmaster_quick_grade)
    assert out["id"] == "c" and "first gradeable" in out["notes"][0]


def test_quick_grade_reports_a_lut_that_did_not_apply(monkeypatch):
    item = FakeItem("a")
    item.state.set_lut_accepts = lambda n, p: False
    world(monkeypatch, [item])
    out = call(grade.cutmaster_quick_grade, lut_path="/nowhere/x.cube")
    assert out["failed"] == ["lut"]


# --- batch LUT (R-038) -------------------------------------------------------------------


def test_batch_lut_lists_a_reason_per_item(monkeypatch):
    clip, title, clip2 = FakeItem("c1"), FakeItem("t", kind="generator"), FakeItem("c2")
    world(monkeypatch, [clip, title, clip2])
    out = call(grade.cutmaster_batch_apply_lut, "Sony/a.cube")
    assert out["applied"] == 2 and out["total"] == 3
    skipped = [r for r in out["items"] if not r["ok"]]
    assert skipped[0]["id"] == "t" and "generator" in skipped[0]["reason"]


def test_batch_lut_refuses_bad_indices_before_writing(monkeypatch):
    clip = FakeItem("c1")
    world(monkeypatch, [clip])
    for bad in ([0, 5], [-1], []):
        with pytest.raises(Exception):  # noqa: B017 - typed errors, any
            grade.cutmaster_batch_apply_lut("Sony/a.cube", item_indices=bad)
    assert clip.state.lut_calls == []
    with pytest.raises(InvalidAddress, match="not found"):
        grade.cutmaster_batch_apply_lut("/missing/x.cube")


def test_batch_lut_failure_says_why(monkeypatch):
    clip = FakeItem("c1")
    clip.state.set_lut_accepts = lambda n, p: False
    world(monkeypatch, [clip])
    out = call(grade.cutmaster_batch_apply_lut, "Sony/a.cube")
    assert out["applied"] == 0 and "SetLUT refused" in out["items"][0]["reason"]


# --- copy grade to all (R-009, R-040) ----------------------------------------------------


def test_copy_grade_to_all_requires_confirm_and_makes_backups(monkeypatch):
    src, a, b = FakeItem("src"), FakeItem("a"), FakeItem("b")
    world(monkeypatch, [src, a, b])
    with pytest.raises(ConfirmationRequired):
        grade.cutmaster_copy_grade_to_all()
    assert src.copy_calls == []
    out = call(grade.cutmaster_copy_grade_to_all, confirm=True)
    assert [c["id"] for c in out["copied"]] == ["a", "b"] and out["source_name"] == "src"
    assert a.v.current.startswith("pre-copy")


def test_copy_grade_to_all_refuses_a_source_that_has_no_graph(monkeypatch):
    # Live 21.2.1.7: a generator source answered "copied: []" as if it had worked.
    title, a = FakeItem("title", kind="generator"), FakeItem("a")
    world(monkeypatch, [title, a])
    with pytest.raises(InvalidAddress, match="generator"):
        grade.cutmaster_copy_grade_to_all(confirm=True)
    assert title.copy_calls == []


# --- six-node log tree (R-034, R-035) ----------------------------------------------------


@pytest.fixture
def template(tmp_path, monkeypatch):
    f = tmp_path / "log6.drx"
    f.write_text("<Drx/>")
    monkeypatch.setattr(real_grade, "LOG6_TEMPLATE", f)
    return f


def build(monkeypatch, state, graph_cls=None, **kw):
    item = FakeItem("a", state=state, **({"graph_cls": graph_cls} if graph_cls else {}))
    resolve, project, _ = world(monkeypatch, [item])
    return item, real_grade._build_log_tree(project, resolve, item, **kw)


def test_strategy_b_template_gives_six_labelled_nodes(monkeypatch, template):
    state = GState(("Node 1",), drx_labels=TEMPLATE_LABELS)
    item, rec = build(monkeypatch, state)
    assert rec["strategy"] == "B" and rec["structure_built"] and rec["nodes_actual"] == 6
    assert rec["labels_actual"] == TEMPLATE_LABELS and rec["backup_version"].startswith("log6")
    assert item.v.names[0] == "Version 1"  # the previous version is still there
    assert rec["graph"].GetNumNodes() == 6  # a fresh graph, not the one the apply was made on


def test_strategy_b_plus_repairs_labels_natively(monkeypatch, template):
    state = GState(("Node 1",), drx_labels=["a", "b", "c", "d", "e", "f"])
    _, rec = build(monkeypatch, state)
    assert (
        rec["strategy"] == "B+"
        and rec["labels_applied"]
        and rec["labels_actual"] == TEMPLATE_LABELS
    )


def test_labels_below_21_1_2_are_reported_not_fixed(monkeypatch, template):
    state = GState(("Node 1",), drx_labels=["a", "b", "c", "d", "e", "f"])
    _, rec = build(monkeypatch, state, graph_cls=OldGraph)
    assert rec["strategy"] == "B" and rec["labels_applied"] is False
    assert rec["labels_actual"] == ["a", "b", "c", "d", "e", "f"]
    assert any("21.1.2" in w for w in rec["warnings"])


def test_without_the_template_the_structure_is_not_claimed(monkeypatch, tmp_path):
    monkeypatch.setattr(real_grade, "LOG6_TEMPLATE", tmp_path / "absent.drx")
    state = GState(("Node 1", "Node 2"))
    _, rec = build(monkeypatch, state)
    assert rec["strategy"] == "C" and rec["structure_built"] is False and rec["nodes_actual"] == 2
    assert rec["labels_actual"] == ["WB", "EXP"] and rec["backup_version"] is None
    assert any("template" in w for w in rec["warnings"])


def test_strategy_d_when_there_are_no_nodes(monkeypatch, tmp_path):
    monkeypatch.setattr(real_grade, "LOG6_TEMPLATE", tmp_path / "absent.drx")
    _, rec = build(monkeypatch, GState(()))
    assert rec["strategy"] == "D" and rec["nodes_actual"] == 0 and not rec["structure_built"]


def test_a_template_that_makes_the_wrong_node_count_falls_back(monkeypatch, template):
    state = GState(("Node 1",), drx_labels=["x", "y", "z"])
    _, rec = build(monkeypatch, state)
    assert rec["strategy"] == "C" and not rec["structure_built"]
    assert any("expected 6" in w for w in rec["warnings"])


def test_a_refused_template_apply_is_reported(monkeypatch, template):
    state = GState(("Node 1",), drx_ok=False)
    _, rec = build(monkeypatch, state)
    assert rec["strategy"] == "C" and any("returned False" in w for w in rec["warnings"])


# --- the tool ----------------------------------------------------------------------------


def setup_world(monkeypatch, state, master, items=None):
    item = FakeItem("a", state=state)
    resolve, project, tl = world(monkeypatch, items or [item])
    return item, resolve, project


def test_setup_log_grade_full_success_reads_everything_back(monkeypatch, master, template):
    item, resolve, project = setup_world(
        monkeypatch, GState(("Node 1",), drx_labels=TEMPLATE_LABELS), master
    )
    out = call(grade.cutmaster_setup_log_grade, camera="sony fx3", look_lut="kodak2383")
    result = out["results"][0]
    assert out["ok"] and result["structure_built"] and result["nodes_actual"] == 6
    assert result["lut_gain_applied"] is True
    assert item.state.luts[4].endswith("SLog3SGamut3.CineToLC-709TypeA.cube")
    assert item.state.luts[5].endswith("Rec709 Kodak 2383 D65.cube")
    assert out["color_management"]["verified"] is True
    assert project.settings["colorSpaceTimeline"] == "Rec.709-A"
    assert resolve.page == "edit"  # the user's page is put back


def test_setup_log_grade_can_stay_on_the_color_page(monkeypatch, master, template):
    _, resolve, _ = setup_world(
        monkeypatch, GState(("Node 1",), drx_labels=TEMPLATE_LABELS), master
    )
    call(grade.cutmaster_setup_log_grade, look_lut="none", stay_on_color_page=True)
    assert resolve.page == "color"


def test_setup_log_grade_never_claims_six_nodes_it_did_not_read(monkeypatch, master, tmp_path):
    monkeypatch.setattr(real_grade, "LOG6_TEMPLATE", tmp_path / "absent.drx")
    item, _, _ = setup_world(monkeypatch, GState(("Node 1",)), master)
    text = grade.cutmaster_setup_log_grade(look_lut="kodak2383")
    out = json.loads(text)
    assert "Created 6 nodes" not in text
    result = out["results"][0]
    assert out["ok"] is False and result["ok"] is False and result["structure_built"] is False
    assert result["nodes_actual"] == 1 and result["strategy"] == "C"
    # nodes 5 and 6 do not exist, so the LUTs are not applied and the result says so
    assert any("not 5" in w for w in result["warnings"])
    assert item.state.luts == [""]


def test_a_gain_other_than_the_templates_is_reported_not_applied(monkeypatch, master, template):
    setup_world(monkeypatch, GState(("Node 1",), drx_labels=TEMPLATE_LABELS), master)
    out = call(grade.cutmaster_setup_log_grade, look_lut="none", lut_gain=0.3)
    result = out["results"][0]
    assert result["lut_gain_applied"] is False
    assert any("Key Output Gain = 0.30" in w for w in result["warnings"])


def test_a_missing_requested_look_lut_makes_ok_false(monkeypatch, master, template, tmp_path):
    monkeypatch.setattr(real_grade, "DECSFILM_LUT", str(tmp_path / "gone.cube"))
    setup_world(monkeypatch, GState(("Node 1",), drx_labels=TEMPLATE_LABELS), master)
    out = call(grade.cutmaster_setup_log_grade)  # default look is decsfilm
    assert out["ok"] is False and out["results"][0]["structure_built"] is True
    assert any("decsfilm" in n and "not shipped" in n for n in out["global_notes"])


def test_apply_to_all_skips_titles_and_lists_them(monkeypatch, master, template):
    clip1 = FakeItem("c1", state=GState(("Node 1",), drx_labels=TEMPLATE_LABELS))
    title = FakeItem("t", kind="generator")
    clip2 = FakeItem("c2", state=GState(("Node 1",), drx_labels=TEMPLATE_LABELS))
    world(monkeypatch, [clip1, title, clip2])
    out = call(grade.cutmaster_setup_log_grade, look_lut="none", apply_to_all=True)
    assert out["clips_processed"] == 2 and [s["id"] for s in out["skipped"]] == ["t"]


def test_manual_camera_gives_instructions_and_no_failure_for_node_five(
    monkeypatch, master, template
):
    setup_world(monkeypatch, GState(("Node 1",), drx_labels=TEMPLATE_LABELS), master)
    out = call(grade.cutmaster_setup_log_grade, camera="insta360", look_lut="none")
    assert out["manual_cst_instructions"]["cameras_this_applies_to"]
    assert out["ok"] is True and out["cst_lut"].startswith("⚠")


def test_unknown_camera_is_reported_not_silent(monkeypatch, master, template):
    setup_world(monkeypatch, GState(("Node 1",), drx_labels=TEMPLATE_LABELS), master)
    out = call(grade.cutmaster_setup_log_grade, camera="zorg 9000", look_lut="none")
    assert any("not recognised" in n for n in out["global_notes"])


def test_color_management_that_does_not_stick_is_reported(monkeypatch, master, template):
    _, _, project = setup_world(
        monkeypatch, GState(("Node 1",), drx_labels=TEMPLATE_LABELS), master
    )
    project.SetSettings = lambda mapping: False  # a build that does not know "Rec.709-A"
    project.settings.update(
        colorSpaceTimeline="Rec.709 (Scene)", colorSpaceOutput="Rec.709 (Scene)"
    )
    out = call(grade.cutmaster_setup_log_grade, look_lut="none")
    assert (
        out["color_management"]["verified"] is False and out["color_management"]["applied"] is False
    )
    assert any("Rec.709 (Scene)" in n for n in out["global_notes"])


def test_the_log6_template_when_present_is_a_small_clean_xml():
    import xml.etree.ElementTree as ET

    path = real_grade.LOG6_TEMPLATE
    if not path.is_file():
        pytest.skip("log6.drx is a Resolve capture that has not been added yet (L4-R-033)")
    assert path.stat().st_size < 100_000
    ET.parse(path)
    text = path.read_text(errors="replace")
    assert "/Users/" not in text and "C:\\" not in text
