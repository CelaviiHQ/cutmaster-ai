"""L4 Phase 3 (parity): gallery albums and grabs, node colours, cache state, auto color,
ARRI CDL, LUT export, colour-group item tools and the graph tool scan."""

import inspect
import json
import os

import pytest
from _l4_fakes import (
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

from cutmaster_ai.errors import (
    AddressNotFound,
    InvalidAddress,
    PlaybackActive,
    ResolveError,
    ResolveVersionTooOld,
    WriteNotApplied,
)
from cutmaster_ai.tools import color as real_color
from cutmaster_ai.tools import gallery as real_gallery
from cutmaster_ai.tools import graph as real_graph


class _Raw:
    def __init__(self, module):
        self._m = module

    def __getattr__(self, name):
        return inspect.unwrap(getattr(self._m, name))


color, gallery, graph = _Raw(real_color), _Raw(real_gallery), _Raw(real_graph)


def call(fn, *a, **k):
    return json.loads(fn(*a, **k))


def world(monkeypatch, items=None, build="21.2.1.7"):
    items = items if items is not None else [FakeItem("a", state=GState(("Node 1",)))]
    tl = FakeTimeline(items)
    project = FakeProject(tl)
    project.gallery = FakeGallery([FakeAlbum("Stills 1")], [FakeAlbum("PowerGrade 1")])
    tl.still_album = project.gallery.current
    resolve = FakeResolve()
    for mod in (real_color, real_graph, real_gallery):
        monkeypatch.setattr(mod, "_boilerplate", lambda: (resolve, project, None))
    monkeypatch.setattr(real_color, "known_build_string", lambda: build)
    monkeypatch.setattr(real_graph, "known_build_string", lambda: build)
    monkeypatch.setattr(real_gallery, "resolve_safe_dir_ex", lambda p: (p, None))
    return resolve, project, tl


# --- P-001 to P-003: albums ---------------------------------------------------------------


def test_create_album_reports_the_new_one_and_puts_the_current_album_back(monkeypatch):
    _, project, _ = world(monkeypatch)
    g = project.gallery
    first = g.current
    out = call(gallery.cutmaster_create_still_album)
    assert out["album"] == {"index": 2, "name": "Stills 2", "still_count": 0}
    assert out["albums_before"] == 1 and out["albums_after"] == 2
    assert g.current is first and out["current_album_restored"] is True
    assert "cannot delete" in out["note"]


def test_album_calls_that_move_resolve_to_color_put_the_page_back(monkeypatch):
    resolve, project, _ = world(monkeypatch)
    project.gallery.page_owner = resolve
    resolve.page = "edit"
    call(gallery.cutmaster_create_still_album)
    assert resolve.page == "edit"
    assert call(gallery.cutmaster_set_current_album, 2)["verified"] and resolve.page == "edit"


def test_create_power_grade_album_and_a_refused_create(monkeypatch):
    _, project, _ = world(monkeypatch)
    out = call(gallery.cutmaster_create_power_grade_album)
    assert out["album"]["index"] == 2 and out["album"]["name"] == "PowerGrade 2"
    assert out["current_album_restored"] is None  # PowerGrade creation did not move it
    project.gallery.create_works = False
    for tool in (gallery.cutmaster_create_still_album, gallery.cutmaster_create_power_grade_album):
        with pytest.raises(WriteNotApplied, match="album count"):
            tool()


def test_rename_album_reads_the_name_back(monkeypatch):
    _, project, _ = world(monkeypatch)
    out = call(gallery.cutmaster_rename_album, 1, "Hero")
    assert out["readback"] == "Hero" and out["previous"] == "Stills 1"
    assert call(gallery.cutmaster_rename_album, 1, "Grades", True)["previous"] == "PowerGrade 1"
    project.gallery.rename_works = False
    with pytest.raises(WriteNotApplied):
        gallery.cutmaster_rename_album(1, "Other")
    for args in ((1, ""), (1, "   ")):
        with pytest.raises(InvalidAddress):
            gallery.cutmaster_rename_album(*args)
    for bad in (0, 2, -1):
        with pytest.raises(InvalidAddress):
            gallery.cutmaster_rename_album(bad, "x")


# --- P-004, P-006: grabs --------------------------------------------------------------------


def test_locate_stills_finds_the_position_and_leaves_labels_as_they_were():
    album = FakeAlbum("A", labels=("old-1", "old-2"))
    new = album.add("", front=True)  # sorted in ahead of the older stills
    kept = album.add("mine")
    assert real_gallery.locate_stills(album, [new, kept]) == [1, 4]
    assert [s.label for s in album.stills] == ["", "old-1", "old-2", "mine"]


def test_grab_all_stills_counts_and_locates_the_new_stills(monkeypatch):
    items = [FakeItem(str(i)) for i in range(3)]
    _, project, _ = world(monkeypatch, items)
    album = project.gallery.current
    album.add("old")
    out = call(gallery.cutmaster_grab_all_stills, 2)
    assert out["added"] == 3 and out["stills_before"] == 1 and out["stills_after"] == 4
    assert out["new_still_indices"] == [1, 2, 3] and out["still_frame_source"] == 2
    assert [s.label for s in album.stills] == ["", "", "", "old"]


def test_grab_all_stills_validates_the_source_and_proves_the_grab(monkeypatch):
    _, project, tl = world(monkeypatch, [FakeItem("a")])
    for bad in (0, 3, True, "1"):
        with pytest.raises(InvalidAddress):
            gallery.cutmaster_grab_all_stills(bad)
    tl.grab_ok = False
    with pytest.raises(WriteNotApplied, match="no still was added"):
        gallery.cutmaster_grab_all_stills(1)


def test_grab_all_stills_refuses_a_moving_playhead(monkeypatch):
    _, _, _ = world(monkeypatch)

    def moving(tl, allow=False):
        raise PlaybackActive("the playhead is moving")

    monkeypatch.setattr(real_gallery.context, "playback_guard", moving)
    with pytest.raises(PlaybackActive):
        gallery.cutmaster_grab_all_stills(1)
    with pytest.raises(PlaybackActive):
        gallery.cutmaster_grab_and_export_still("/x")


def test_grab_and_export_returns_image_and_drx_and_leaves_the_album_as_it_was(
    monkeypatch, tmp_path
):
    _, project, _ = world(monkeypatch)
    album = project.gallery.current
    album.add("keep")
    album.sidecar = True
    out = call(gallery.cutmaster_grab_and_export_still, str(tmp_path), "g", "png")
    assert out["image"].endswith(".png") and out["drx"].endswith(".drx")
    assert out["still_deleted"] is True and len(album.stills) == 1
    assert sorted(os.listdir(tmp_path)) == sorted(os.path.basename(f) for f in out["files"])


def test_grab_and_export_deletes_the_still_when_the_export_fails(monkeypatch, tmp_path):
    _, project, _ = world(monkeypatch)
    album = project.gallery.current
    album.export_writes = False
    album.export_result = False
    with pytest.raises(ResolveError, match="Gallery panel") as exc:
        gallery.cutmaster_grab_and_export_still(str(tmp_path))
    assert exc.value.code == "GALLERY_PANEL_CLOSED"
    assert album.stills == [] and os.listdir(tmp_path) == []


def test_grab_and_export_says_so_when_the_still_cannot_be_deleted(monkeypatch, tmp_path):
    _, project, _ = world(monkeypatch)
    album = project.gallery.current
    album.DeleteStills = lambda stills: False
    with pytest.raises(WriteNotApplied, match="could not be deleted"):
        gallery.cutmaster_grab_and_export_still(str(tmp_path))


def test_grab_and_export_validates_its_inputs(monkeypatch, tmp_path):
    _, _, tl = world(monkeypatch)
    with pytest.raises(InvalidAddress):
        gallery.cutmaster_grab_and_export_still("")
    with pytest.raises(InvalidAddress, match="format"):
        gallery.cutmaster_grab_and_export_still(str(tmp_path), "s", "gif")
    tl.grab_ok = False
    with pytest.raises(WriteNotApplied, match="no still"):
        gallery.cutmaster_grab_and_export_still(str(tmp_path))


# --- P-023, P-008: node colours -------------------------------------------------------------


def test_node_color_round_trip_canonicalises_the_name(monkeypatch):
    item = FakeItem("a", state=GState(("N1", "N2")))
    world(monkeypatch, [item])
    out = call(color.cutmaster_set_node_color, 2, "blue")  # Resolve itself needs "Blue"
    assert out["requested"] == "Blue" and out["readback"] == "Blue" and out["verified"]
    assert item.state.colors == ["", "Blue"]
    assert call(color.cutmaster_get_node_color, 2)["color"] == "Blue"
    assert call(color.cutmaster_get_node_color, 1)["color"] == ""
    assert call(color.cutmaster_set_node_color, 2, "")["readback"] == ""


def test_node_color_refuses_bad_input_and_old_builds(monkeypatch):
    item = FakeItem("a", state=GState(("N1",)))
    world(monkeypatch, [item])
    with pytest.raises(InvalidAddress, match="unknown node colour"):
        color.cutmaster_set_node_color(1, "Magenta")
    for bad in (0, 2):
        with pytest.raises(InvalidAddress):
            color.cutmaster_set_node_color(bad, "Blue")
    item.state.colors = ["Blue"]
    old = FakeItem("o", graph_cls=OldGraph)
    world(monkeypatch, [old], build="21.0.0")
    for fn, args in (
        (color.cutmaster_get_node_color, (1,)),
        (color.cutmaster_set_node_color, (1, "Blue")),
    ):
        with pytest.raises(ResolveVersionTooOld, match="21.1.2"):
            fn(*args)


def test_node_color_not_applied_is_an_error(monkeypatch):
    item = FakeItem("a")
    world(monkeypatch, [item])
    item.state.colors = [""]
    graph_cls = type("Stuck", (item.graph_cls,), {"SetNodeColor": lambda self, i, c: True})
    item.graph_cls = graph_cls
    with pytest.raises(WriteNotApplied, match="reads back"):
        color.cutmaster_set_node_color(1, "Blue")


def test_node_color_on_timeline_and_group_graphs(monkeypatch):
    _, project, tl = world(monkeypatch)
    out = call(color.cutmaster_set_node_color, 1, "Teal", timeline_graph=True)
    assert out["readback"] == "Teal" and tl.tl_state.colors == ["Teal"]
    group = FakeGroup("G")
    project.groups.append(group)
    out = call(color.cutmaster_set_node_color, 1, "Pink", group_name="G", graph_type="post")
    assert out["readback"] == "Pink" and group.post_state.colors == ["Pink"]
    assert group.pre_state.colors == [""]
    with pytest.raises(InvalidAddress):
        color.cutmaster_get_node_color(1, group_name="G", graph_type="middle")
    with pytest.raises(AddressNotFound):
        color.cutmaster_get_node_color(1, group_name="nope")


def test_reset_node_colors_reports_what_it_cleared(monkeypatch):
    item = FakeItem("a", state=GState(("N1", "N2", "N3")))
    item.state.colors = ["Blue", "", "Lime"]
    world(monkeypatch, [item])
    out = call(color.cutmaster_reset_node_colors)
    assert out["colors_before"] == ["Blue", "", "Lime"] and out["colors_after"] == ["", "", ""]
    assert out["cleared"] == [1, 3] and out["verified"] is True


def test_reset_node_colors_notices_colours_that_stay(monkeypatch):
    item = FakeItem("a", state=GState(("N1",)))
    item.state.colors = ["Blue"]
    item.ResetAllNodeColors = lambda: True
    world(monkeypatch, [item])
    with pytest.raises(WriteNotApplied, match="colours remain"):
        color.cutmaster_reset_node_colors()


# --- P-009, P-010: item cache state ---------------------------------------------------------


def test_cache_state_reads_ints_as_a_bool_and_a_name(monkeypatch):
    item = FakeItem("a")
    world(monkeypatch, [item])
    assert call(color.cutmaster_get_item_cache_state) == {
        "item": "a",
        "color_output_cache": False,
        "fusion_output_cache": "auto",
    }
    item.color_cache, item.fusion_cache = 1, 0
    out = call(color.cutmaster_get_item_cache_state)
    assert out["color_output_cache"] is True and out["fusion_output_cache"] == "disabled"


def test_cache_state_is_set_with_the_ints_resolve_accepts(monkeypatch):
    item = FakeItem("a")
    world(monkeypatch, [item])
    out = call(
        color.cutmaster_set_item_cache_state, color_output_cache=True, fusion_output_cache="enabled"
    )
    assert (item.color_cache, item.fusion_cache) == (1, 1)  # a bool or a string is refused live
    assert out["after"] == {"color_output_cache": True, "fusion_output_cache": "enabled"}
    assert out["before"]["fusion_output_cache"] == "auto"
    call(color.cutmaster_set_item_cache_state, fusion_output_cache="AUTO")
    assert (item.color_cache, item.fusion_cache) == (1, -1)  # only what was asked changes
    call(color.cutmaster_set_item_cache_state, color_output_cache=False)
    assert item.color_cache == 0


def test_cache_state_checks_arguments_and_readback(monkeypatch):
    item = FakeItem("a")
    world(monkeypatch, [item])
    with pytest.raises(InvalidAddress, match="give"):
        color.cutmaster_set_item_cache_state()
    with pytest.raises(InvalidAddress, match="auto, enabled, disabled"):
        color.cutmaster_set_item_cache_state(fusion_output_cache="on")
    item.SetColorOutputCache = lambda v: True  # claims success, changes nothing
    with pytest.raises(WriteNotApplied, match="reads back"):
        color.cutmaster_set_item_cache_state(color_output_cache=True)


# --- P-022: auto color ----------------------------------------------------------------------


def test_apply_auto_color_backs_up_applies_and_reads_back(monkeypatch):
    item = FakeItem("a")
    world(monkeypatch, [item])
    out = call(color.cutmaster_apply_auto_color)
    assert out["auto_color"] == "enabled" and out["new_version"].startswith("autocolor ")
    assert item.v.names[-1] == out["new_version"]
    assert out["restore_version"] != out["new_version"]
    assert out["nodes_before"]["num_nodes"] == out["nodes_after"]["num_nodes"] == 1
    assert item.auto is True


def test_apply_auto_color_failure_names_the_version_to_restore(monkeypatch):
    item = FakeItem("a")
    item.auto_ok = False
    world(monkeypatch, [item])
    with pytest.raises(WriteNotApplied, match="Version 1"):
        color.cutmaster_apply_auto_color()
    item.add_version_works = False
    with pytest.raises(WriteNotApplied, match="new version is not active"):
        color.cutmaster_apply_auto_color()


def test_auto_color_states_are_enabled_disabled_none_never_a_bool(monkeypatch):
    item = FakeItem("a")
    world(monkeypatch, [item])
    assert call(color.cutmaster_get_auto_color)["auto_color"] == "none"
    with pytest.raises(InvalidAddress, match="no auto color"):
        color.cutmaster_set_auto_color_enabled(True)
    call(color.cutmaster_apply_auto_color)
    assert call(color.cutmaster_get_auto_color)["auto_color"] == "enabled"
    out = call(color.cutmaster_set_auto_color_enabled, False)
    assert out["readback"] == "disabled" and item.auto is False
    assert call(color.cutmaster_get_auto_color)["auto_color"] == "disabled"
    assert call(color.cutmaster_set_auto_color_enabled, True)["readback"] == "enabled"
    out = call(color.cutmaster_clear_auto_color)
    assert out["before"] == "enabled" and out["auto_color"] == "none" and item.auto is None


def test_clear_auto_color_that_leaves_it_is_an_error(monkeypatch):
    item = FakeItem("a")
    item.auto = True
    item.ClearAutoColor = lambda: True
    world(monkeypatch, [item])
    with pytest.raises(WriteNotApplied, match="reads"):
        color.cutmaster_clear_auto_color()


def test_auto_color_needs_21_2(monkeypatch):
    item = FakeItem("a")
    for name in ("ApplyAutoColor", "GetAutoColorEnabled", "SetAutoColorEnabled", "ClearAutoColor"):
        setattr(item, name, None)
    world(monkeypatch, [item], build="21.1.2")
    for fn in (
        color.cutmaster_apply_auto_color,
        color.cutmaster_get_auto_color,
        lambda: color.cutmaster_set_auto_color_enabled(True),
        color.cutmaster_clear_auto_color,
    ):
        with pytest.raises(ResolveVersionTooOld, match="21.2"):
            fn()


# --- P-011: ARRI CDL and LUT ----------------------------------------------------------------


def test_arri_cdl_lut_reports_the_change_from_fresh_graphs(monkeypatch):
    item = FakeItem("a", state=GState(("N1",)))
    world(monkeypatch, [item])
    out = call(color.cutmaster_apply_arri_cdl_lut)
    assert out["applied"] and out["changed"] and out["new_version"].startswith("arri ")
    assert out["before"]["luts"] == [""] and out["after"]["luts"] == ["ARRI/arri.cube"]


def test_arri_cdl_lut_that_changes_nothing_says_so(monkeypatch):
    item = FakeItem("a", state=GState(("N1",)))
    item.state.arri_changes_luts = False
    world(monkeypatch, [item])
    out = call(color.cutmaster_apply_arri_cdl_lut, preserve_previous_version=False)
    assert out["changed"] is False and out["new_version"] is None
    assert "unchanged" in out["notes"][-1]


def test_arri_cdl_lut_false_is_an_error(monkeypatch):
    item = FakeItem("a", state=GState(("N1",)))
    item.state.arri_ok = False
    world(monkeypatch, [item])
    with pytest.raises(WriteNotApplied, match="ARRI"):
        color.cutmaster_apply_arri_cdl_lut()


# --- P-007: LUT export ----------------------------------------------------------------------


def test_export_lut_writes_checks_and_names_the_file_resolve_made(monkeypatch, tmp_path):
    item = FakeItem("a")
    resolve, _, _ = world(monkeypatch, [item])
    resolve.page = "edit"
    out = call(color.cutmaster_export_lut, str(tmp_path / "look"), "17pt")
    assert out["path"] == str(tmp_path / "look.cube")  # Resolve appends the extension
    assert out["lut"]["size"] == 17 and out["lut_type"] == "EXPORT_LUT_17PTCUBE"
    assert item.export_calls[0][0] == 1.0 and resolve.page == "edit"  # page put back
    out = call(color.cutmaster_export_lut, str(tmp_path / "pana.vlut"), "vlut")
    assert out["path"] == str(tmp_path / "pana.vlt") and out["lut"] is None


def test_export_lut_warns_when_the_cube_is_mostly_zeros(monkeypatch, tmp_path):
    item = FakeItem("a")
    world(monkeypatch, [item])
    ok = call(color.cutmaster_export_lut, str(tmp_path / "ok"), "17")
    assert ok["verified"] is True and ok["notes"] == [] and ok["lut"]["zero_rows"] == 1
    item.export_zeros = True  # measured 21.2.1.7: a 33-point export holding 17-point data
    bad = call(color.cutmaster_export_lut, str(tmp_path / "bad"), "17")
    assert bad["verified"] is False and "does not look like a baked grade" in bad["notes"][0]


def test_export_lut_refuses_an_existing_file_and_a_bad_type(monkeypatch, tmp_path):
    item = FakeItem("a")
    world(monkeypatch, [item])
    (tmp_path / "x.cube").write_text("mine")
    with pytest.raises(InvalidAddress, match="already exists"):
        color.cutmaster_export_lut(str(tmp_path / "x.cube"))
    assert (tmp_path / "x.cube").read_text() == "mine" and item.export_calls == []
    for bad in ("5", "cube", ""):
        with pytest.raises(InvalidAddress, match="lut_type"):
            color.cutmaster_export_lut(str(tmp_path / "y.cube"), bad)
    with pytest.raises(InvalidAddress):
        color.cutmaster_export_lut("")


def test_export_lut_that_writes_nothing_is_an_error(monkeypatch, tmp_path):
    item = FakeItem("a")
    item.export_ok = False
    world(monkeypatch, [item])
    with pytest.raises(WriteNotApplied, match="wrote no file"):
        color.cutmaster_export_lut(str(tmp_path / "z.cube"), "17")


def test_export_lut_checks_the_size_of_the_cube(monkeypatch, tmp_path):
    item = FakeItem("a")
    world(monkeypatch, [item])
    real = item.ExportLUT

    def wrong_size(kind, path):  # asked 33, Resolve writes a 17-point cube
        return real(1.0, path)

    item.ExportLUT = wrong_size
    with pytest.raises(WriteNotApplied, match="size 17, expected 33"):
        color.cutmaster_export_lut(str(tmp_path / "w.cube"), "33")


# --- P-012 to P-014: colour groups ----------------------------------------------------------


@pytest.fixture
def groups(monkeypatch):
    item = FakeItem("clip-1", name="Clip One")
    _, project, _ = world(monkeypatch, [item])
    return project, item


def test_rename_color_group_reads_the_name_back(groups):
    project, _ = groups
    project.groups += [FakeGroup("A"), FakeGroup("B")]
    out = call(graph.cutmaster_rename_color_group, "A", "Hero")
    assert out == {"previous": "A", "requested": "Hero", "readback": "Hero", "verified": True}
    assert [g.name for g in project.groups] == ["Hero", "B"]


def test_rename_color_group_refuses_duplicates_and_empty_names(groups):
    project, _ = groups
    a = FakeGroup("A")
    project.groups += [a, FakeGroup("B")]
    with pytest.raises(InvalidAddress, match="already exists"):
        graph.cutmaster_rename_color_group("A", "B")
    with pytest.raises(InvalidAddress):
        graph.cutmaster_rename_color_group("A", " ")
    with pytest.raises(AddressNotFound):
        graph.cutmaster_rename_color_group("missing", "C")
    a.taken = {"Z"}  # Resolve itself refuses this one
    with pytest.raises(WriteNotApplied, match="SetName returned False"):
        graph.cutmaster_rename_color_group("A", "Z")
    assert a.name == "A"


def test_item_color_group_get_and_remove(groups):
    project, item = groups
    assert call(graph.cutmaster_get_item_color_group)["group"] is None
    item.group = FakeGroup("G")
    assert call(graph.cutmaster_get_item_color_group, timeline_item_id="clip-1") == {
        "item": "clip-1",
        "group": "G",
    }
    out = call(graph.cutmaster_remove_from_color_group)
    assert out["was_in"] == "G" and out["group"] is None and item.group is None
    out = call(graph.cutmaster_remove_from_color_group)  # not a member: nothing to remove
    assert out["was_in"] is None and out["verified"] is True


def test_remove_from_color_group_that_stays_is_an_error(groups):
    project, item = groups
    item.group = FakeGroup("G")
    item.RemoveFromColorGroup = lambda: True
    with pytest.raises(WriteNotApplied, match="in 'G'"):
        graph.cutmaster_remove_from_color_group()


# --- P-021: scan_graph_tools ----------------------------------------------------------------


def _scan_world(monkeypatch, build_ok=True):
    clip_a = FakeItem("a", state=GState(("N1", "N2")))
    clip_a.state.tool_map = {2: ["Magic Mask"]}
    clip_b = FakeItem("b", state=GState(("N1",)))
    clip_b.state.tool_map = {}
    clip_b.start, clip_b.end = 100, 200
    title = FakeItem("t", kind="generator")
    _, project, tl = world(monkeypatch, [clip_a, clip_b, title])
    clip_a.start, clip_a.end = 0, 100
    title.start, title.end = 200, 300
    group = FakeGroup("G")
    group.pre_state.tool_map = {1: ["Magic Mask"]}
    group.post_state.tool_map = {}
    project.groups.append(group)
    tl.tl_state.tool_map = {1: ["Qualifier"]}
    monkeypatch.setattr(real_graph, "build_at_least", lambda floor: build_ok)
    return project


def test_scan_graph_tools_covers_item_group_and_timeline_graphs(monkeypatch):
    project = _scan_world(monkeypatch)
    out = real_graph.scan_graph_tools(project)
    rows = {
        (r["graph"], r["item_id"], r["group"], r["node_index"]): r["tools"] for r in out["found"]
    }
    assert rows == {
        ("item", "a", None, 2): ["Magic Mask"],
        ("group_pre", None, "G", 1): ["Magic Mask"],
        ("timeline", None, None, 1): ["Qualifier"],
    }
    assert [s["item_id"] for s in out["skipped"]] == ["t"]
    assert "under-reports" in out["notes"][0]


def test_scan_graph_tools_filters_by_range_and_graph_kind(monkeypatch):
    project = _scan_world(monkeypatch)
    out = real_graph.scan_graph_tools(
        project, frame_range=(120, 150), include_groups=False, include_timeline=False
    )
    assert out["found"] == [] and out["skipped"] == []  # only clip b overlaps; it lists no tools
    out = real_graph.scan_graph_tools(project, frame_range=(10, 20), include_groups=False)
    assert {r["graph"] for r in out["found"]} == {"item", "timeline"}
    assert out["skipped"] == []


def test_scan_graph_tools_refuses_below_21_without_the_flag(monkeypatch):
    project = _scan_world(monkeypatch, build_ok=False)
    with pytest.raises(ResolveError) as exc:
        real_graph.scan_graph_tools(project)
    assert exc.value.code == "UNSAFE_BEFORE_21"
    monkeypatch.setattr(real_graph, "build_at_least", lambda floor: None)  # build unknown
    with pytest.raises(ResolveError):
        real_graph.scan_graph_tools(project)
    assert real_graph.scan_graph_tools(project, allow_unsafe=True)["found"]


def test_scan_graph_tools_fetches_every_graph_fresh(monkeypatch):
    project = _scan_world(monkeypatch)
    item = project.tl.items[0]
    real_graph.scan_graph_tools(project)
    assert item.layer_calls == [1]  # one GetNodeGraph(1) per call, never kept
