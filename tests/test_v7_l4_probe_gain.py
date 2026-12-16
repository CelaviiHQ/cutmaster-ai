"""L4-W-001 (probe a grade) and L4-W-006 (``lut_gain`` honoured) against the L4 fakes.

The fakes model what 21.2.1.7 measured: a Graph is invalid after a DRX apply that changes the
node structure, ``GetCDL`` / ``GetNodeEnabled`` / ``GetNodeColor`` exist from 21.2 / 21.1.2, and a
new LUT is read back master-relative.  No Resolve.
"""

import inspect
import json

import pytest
from _l4_fakes import (
    TEMPLATE_LABELS,
    FakeAlbum,
    FakeGallery,
    FakeGroup,
    FakeItem,
    FakeProject,
    FakeResolve,
    FakeTimeline,
    GState,
    OldGraph,
)

from cutmaster_ai.errors import InvalidAddress
from cutmaster_ai.tools import color as real_color
from cutmaster_ai.tools import lut_files
from cutmaster_ai.workflows import grade as real_grade


def raw(name):
    return inspect.unwrap(getattr(real_grade, name))


class ProbeItem(FakeItem):
    """A FakeItem that also lists its grade versions."""

    def GetVersionNameList(self, kind):
        return list(self.v.names)


def world(monkeypatch, items):
    tl = FakeTimeline(items)
    project = FakeProject(tl)
    project.gallery = FakeGallery([FakeAlbum("Stills 1")])
    resolve = FakeResolve()
    for mod in (real_grade, real_color):
        monkeypatch.setattr(mod, "_boilerplate", lambda: (resolve, project, None))
    return resolve, project, tl


# --- W-001 -------------------------------------------------------------------------------


def test_probe_reports_every_node_field_the_build_has(monkeypatch):
    state = GState(("WB", "EXP"))
    state.luts[1] = "MCP/look.cube"
    state.colors[0] = "Blue"
    item = ProbeItem("a", state=state)
    item.SetCDL(
        {
            "NodeIndex": "1",
            "Slope": "1.2 1.1 1.0",
            "Offset": "0 0 0",
            "Power": "1 1 1",
            "Saturation": 0.9,
        }
    )
    item.auto = True
    world(monkeypatch, [item])
    out = json.loads(raw("cutmaster_probe_grade")())
    nodes = out["graph"]["nodes"]
    assert [n["label"] for n in nodes] == ["WB", "EXP"]
    assert (
        nodes[1]["lut"] == "MCP/look.cube"
        and nodes[0]["color"] == "Blue"
        and nodes[0]["enabled"] is True
    )
    assert nodes[0]["cdl"]["slope"] == [1.2, 1.1, 1.0] and nodes[0]["cdl"][
        "saturation"
    ] == pytest.approx(0.9)
    assert out["auto_color"] == "enabled"
    assert out["versions"] == {"versions": ["Version 1"], "current": "Version 1"}
    assert out["timeline_graph"]["num_nodes"] == 1 and out["color_group"] is None
    assert out["fingerprint"]["item"]["labels"] == ["WB", "EXP"]
    assert out["fingerprint"]["item"]["luts"] == ["", "MCP/look.cube"]


def test_a_field_the_build_lacks_is_unavailable_not_defaulted(monkeypatch):
    item = ProbeItem("a", state=GState(("Node 1",)), graph_cls=OldGraph, cdl_api=False)
    item.GetAutoColorEnabled = None  # not on this build
    world(monkeypatch, [item])
    out = json.loads(raw("cutmaster_probe_grade")())
    node = out["graph"]["nodes"][0]
    assert "enabled" not in node and "color" not in node
    assert node["cdl"] == "unavailable" and out["auto_color"] == "unavailable"
    assert "cdl: unavailable (needs 21.2)" in out["graph"]["notes"]
    assert "enabled: unavailable (needs 21.2)" in out["graph"]["notes"]
    assert "cdl" not in out["fingerprint"]["item"]


def test_colour_group_graphs_are_read_and_a_title_is_not_probed(monkeypatch):
    item = ProbeItem("a", state=GState(("Node 1",)))
    group = FakeGroup("Scene 1", [item])
    group.pre_state.luts[0] = "pre.cube"
    item.group = group
    world(monkeypatch, [FakeItem("t", kind="generator"), item])
    out = json.loads(raw("cutmaster_probe_grade")())
    assert out["item"]["id"] == "a" and "used the first gradeable item" in out["note"]
    assert out["color_group"]["name"] == "Scene 1"
    assert out["color_group"]["pre"]["nodes"][0]["lut"] == "pre.cube"
    assert out["color_group"]["post"]["nodes"][0]["label"] == "Post 1"
    assert out["fingerprint"]["group_pre"]["luts"] == ["pre.cube"]


def test_two_probes_around_a_node_changing_apply_never_touch_a_stale_graph(monkeypatch):
    """The Graph an apply goes through is invalid afterwards; probes fetch their own."""
    state = GState(("Node 1",), drx_labels=TEMPLATE_LABELS)
    item = ProbeItem("a", state=state)
    resolve, project, _ = world(monkeypatch, [item])
    before = real_grade.probe_grade(project, resolve, item)
    old_graph = item.GetNodeGraph(1)
    assert old_graph.ApplyGradeFromDRX("x.drx", 0)  # the structure changes; old_graph is now dead
    assert old_graph.GetNumNodes() is None
    after = real_grade.probe_grade(project, resolve, item)
    assert before["fingerprint"]["item"]["num_nodes"] == 1
    assert after["fingerprint"]["item"]["num_nodes"] == 6
    assert after["fingerprint"]["item"]["labels"] == TEMPLATE_LABELS
    assert all(n["label"] for n in after["graph"]["nodes"])  # no None from a stale object
    assert before["fingerprint"] != after["fingerprint"]


def test_a_primaries_only_change_is_visible_in_the_fingerprint(monkeypatch):
    item = ProbeItem("a", state=GState(("Node 1",)))
    resolve, project, _ = world(monkeypatch, [item])
    item.SetCDL(
        {"NodeIndex": 1, "Slope": "1 1 1", "Offset": "0 0 0", "Power": "1 1 1", "Saturation": 1.0}
    )
    a = real_grade.probe_grade(project, resolve, item)["fingerprint"]
    item.SetCDL(
        {"NodeIndex": 1, "Slope": "1.3 1 1", "Offset": "0 0 0", "Power": "1 1 1", "Saturation": 1.0}
    )
    b = real_grade.probe_grade(project, resolve, item)["fingerprint"]
    assert a["item"]["labels"] == b["item"]["labels"] and a["item"]["cdl"] != b["item"]["cdl"]


def test_probe_is_classed_read_only():
    from cutmaster_ai.safety import classes

    assert classes.class_of("cutmaster_probe_grade") == "read"


# --- W-006 -------------------------------------------------------------------------------


def cube(path, size=5, gamma=0.8):
    last = size - 1
    rows = [
        "{:.6f} {:.6f} {:.6f}".format(
            *((r / last) ** gamma, (g / last) ** gamma, (b / last) ** gamma)
        )
        for b in range(size)
        for g in range(size)
        for r in range(size)
    ]
    path.write_text(f"LUT_3D_SIZE {size}\n" + "\n".join(rows) + "\n")
    return str(path)


@pytest.fixture
def setup(monkeypatch, tmp_path):
    master = tmp_path / "LUT"
    master.mkdir()
    for mod in (real_grade, lut_files):
        monkeypatch.setattr(mod, "master_lut_dir", lambda: master)
    monkeypatch.setattr(lut_files, "_project_or_none", lambda: None)
    template = tmp_path / "log6.drx"
    template.write_text("<Drx/>")
    monkeypatch.setattr(real_grade, "LOG6_TEMPLATE", template)

    def make(drx_labels=TEMPLATE_LABELS):
        item = FakeItem("a", state=GState(("Node 1",), drx_labels=drx_labels))
        world(monkeypatch, [item])
        return item

    return make, master


def run(**kw):
    return json.loads(
        raw("cutmaster_setup_log_grade")(camera="none", set_color_management=False, **kw)
    )


def test_a_gain_below_the_templates_blends_the_look_and_applies_the_copy_to_node_6(setup, tmp_path):
    make, master = setup
    item = make()
    look = cube(tmp_path / "look.cube")
    out = run(look_lut=look, lut_gain=0.10)
    result = out["results"][0]
    assert result["lut_gain_route"] == "attenuated_lut" and result["lut_strength"] == pytest.approx(
        0.5
    )
    assert item.state.luts[5] == "MCP/look-att050.cube"
    written = lut_files.read_cube(master / "MCP" / "look-att050.cube")["values"]
    original = lut_files.read_cube(look)["values"]
    for idx in (1, 6, 62, 124):
        ident = ((idx % 5) / 4, ((idx // 5) % 5) / 4, (idx // 25) / 4)
        for c in range(3):
            assert written[idx][c] == pytest.approx(
                ident[c] + 0.5 * (original[idx][c] - ident[c]), abs=2e-6
            )
    # the equivalence with the Key tab gain is an inference: the flag stays false until it is checked
    assert result["lut_gain_applied"] is False
    assert any(
        "approximated" in w and "unmeasured" in w and "Key Output Gain = 0.10" in w
        for w in result["warnings"]
    )


def test_the_flag_follows_the_constant_that_records_the_ui_check(setup, tmp_path, monkeypatch):
    make, _ = setup
    make()
    monkeypatch.setattr(real_grade, "ATTENUATION_EQUIVALENCE_VERIFIED", True)
    assert (
        run(look_lut=cube(tmp_path / "look.cube"), lut_gain=0.05)["results"][0]["lut_gain_applied"]
        is True
    )


def test_the_templates_own_gain_applies_the_look_unchanged(setup, tmp_path):
    make, _ = setup
    item = make()
    look = cube(tmp_path / "look.cube")
    result = run(look_lut=look, lut_gain=0.20)["results"][0]
    assert result["lut_gain_route"] == "template" and result["lut_gain_applied"] is True
    assert item.state.luts[5].endswith("look.cube") and "att" not in item.state.luts[5]


def test_a_gain_above_what_the_node_gives_keeps_the_template_gain_and_says_so(setup, tmp_path):
    make, _ = setup
    item = make()
    result = run(look_lut=cube(tmp_path / "look.cube"), lut_gain=0.35)["results"][0]
    assert result["lut_gain_route"] == "none" and result["lut_gain_applied"] is False
    assert "att" not in item.state.luts[5]
    assert any(
        "cannot be amplified" in w and "Key Output Gain = 0.35" in w for w in result["warnings"]
    )


def test_a_look_that_is_not_a_cube_is_applied_at_full_strength_with_a_warning(setup, tmp_path):
    make, _ = setup
    item = make()
    f = tmp_path / "look.3dl"
    f.write_text("x")
    result = run(look_lut=str(f), lut_gain=0.1)["results"][0]
    assert result["lut_gain_route"] == "none" and item.state.luts[5].endswith("look.3dl")
    assert any("only a .cube" in w for w in result["warnings"])


def test_no_template_means_a_full_gain_node_and_the_request_is_the_strength(
    setup, tmp_path, monkeypatch
):
    make, master = setup
    monkeypatch.setattr(real_grade, "LOG6_TEMPLATE", tmp_path / "absent.drx")
    item = FakeItem("a", state=GState(tuple(f"n{i}" for i in range(6))))
    world(monkeypatch, [item])
    result = run(look_lut=cube(tmp_path / "look.cube"), lut_gain=0.30)["results"][0]
    assert result["strategy"] == "C" and result["lut_gain_route"] == "attenuated_lut"
    assert (
        result["lut_strength"] == pytest.approx(0.3)
        and item.state.luts[5] == "MCP/look-att030.cube"
    )
    assert (master / "MCP" / "look-att030.cube").is_file()


def test_a_failure_to_write_the_copy_falls_back_to_the_template_gain(setup, tmp_path, monkeypatch):
    make, _ = setup
    item = make()
    monkeypatch.setattr(lut_files, "master_lut_dir", lambda: None)
    result = run(look_lut=cube(tmp_path / "look.cube"), lut_gain=0.10)["results"][0]
    assert result["lut_gain_route"] == "none" and result["lut_gain_applied"] is False
    assert any("could not write an attenuated look" in w for w in result["warnings"])
    assert item.state.luts[5].endswith("look.cube")  # the look is still applied


@pytest.mark.parametrize("bad", [-0.1, 1.5, True, "0.2"])
def test_lut_gain_is_validated(setup, bad):
    make, _ = setup
    make()
    with pytest.raises(InvalidAddress):
        raw("cutmaster_setup_log_grade")(camera="none", look_lut="none", lut_gain=bad)
