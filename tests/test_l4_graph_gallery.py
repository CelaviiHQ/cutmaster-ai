"""L4 colour groups and Gallery tools."""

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
)

from cutmaster_ai.errors import (
    AddressNotFound,
    ConfirmationRequired,
    InvalidAddress,
    ResolveError,
    WriteNotApplied,
)
from cutmaster_ai.tools import gallery as real_gallery
from cutmaster_ai.tools import graph as real_graph


class _Raw:
    def __init__(self, module):
        self._m = module

    def __getattr__(self, name):
        return inspect.unwrap(getattr(self._m, name))


gallery, graph = _Raw(real_gallery), _Raw(real_graph)


def call(fn, *a, **k):
    return json.loads(fn(*a, **k))


# --- colour groups ------------------------------------------------------------------------


@pytest.fixture
def groups(monkeypatch):
    item = FakeItem("clip-1", name="Clip One")
    tl = FakeTimeline([item])
    project = FakeProject(tl)
    monkeypatch.setattr(real_graph, "_boilerplate", lambda: (FakeResolve(), project, None))
    monkeypatch.setattr(real_graph, "known_build_string", lambda: "21.2.1.7")
    return project, item


def test_create_and_delete_are_proved_by_the_group_list(groups):
    project, _ = groups
    out = call(graph.cutmaster_create_color_group, "Hero")
    assert out["groups_after"] == 1 and out["verified"]
    project.add_group_works = False
    with pytest.raises(WriteNotApplied):
        graph.cutmaster_create_color_group("Other")
    assert call(graph.cutmaster_delete_color_group, "Hero")["groups_after"] == 0
    with pytest.raises(AddressNotFound):
        graph.cutmaster_delete_color_group("Hero")


def test_delete_that_leaves_the_group_is_an_error(groups):
    project, _ = groups
    project.groups.append(FakeGroup("Stuck"))
    project.DeleteColorGroup = lambda g: True  # claims success, deletes nothing
    with pytest.raises(WriteNotApplied, match="still listed"):
        graph.cutmaster_delete_color_group("Stuck")


def test_group_clips_return_ids_and_use_the_requested_timeline(groups):
    project, item = groups
    group = FakeGroup("G", [item])
    project.groups.append(group)
    out = call(graph.cutmaster_get_color_group_clips, "G")
    assert out["clips"] == [{"id": "clip-1", "name": "Clip One"}] and out["count"] == 1
    assert group.last_timeline is project.tl
    with pytest.raises(AddressNotFound):
        graph.cutmaster_get_color_group_clips("G", timeline="missing")


def test_pre_post_readers_share_the_node_reader(groups):
    project, _ = groups
    project.groups.append(FakeGroup("G"))
    pre = call(graph.cutmaster_get_pre_clip_graph, "G")
    post = call(graph.cutmaster_get_post_clip_graph, "G")
    assert pre["graph"] == "pre-clip" and pre["nodes"][0]["label"] == "Pre 1"
    assert post["nodes"][0]["label"] == "Post 1"
    assert {"enabled", "color", "lut", "cache_mode"} <= set(pre["nodes"][0])


def test_group_lut_goes_through_the_staged_setter(groups):
    project, _ = groups
    g = FakeGroup("G")
    project.groups.append(g)
    out = call(graph.cutmaster_set_group_graph_lut, "G", 1, "Sony/a.cube", "post")
    assert out["verified"] and g.post_state.luts[0] == "Sony/a.cube" and g.pre_state.luts[0] == ""
    with pytest.raises(InvalidAddress):
        graph.cutmaster_set_group_graph_lut("G", 1, "x", "sideways")


def test_add_group_graph_node_is_unsupported(groups):
    project, _ = groups
    project.groups.append(FakeGroup("G"))
    with pytest.raises(ResolveError) as exc:
        graph.cutmaster_add_group_graph_node("G")
    assert exc.value.code == "NOT_SUPPORTED_BY_API"


# --- gallery ------------------------------------------------------------------------------


@pytest.fixture
def gal(monkeypatch):
    stills = FakeAlbum("Stills 1", labels=("a", "b", "c"))
    other = FakeAlbum("Stills 2")
    power = FakeAlbum("PowerGrade 1", labels=("p",))
    g = FakeGallery([stills, other], [power])
    project = FakeProject(FakeTimeline())
    project.gallery = g
    monkeypatch.setattr(real_gallery, "_boilerplate", lambda: (FakeResolve(), project, None))
    # macOS pytest temp dirs sit under /var, which resolve_safe_dir_ex would redirect into the
    # real ~/Documents; keep the tests inside tmp_path.
    monkeypatch.setattr(real_gallery, "resolve_safe_dir_ex", lambda p: (p, None))
    return g, stills, other, power


def test_albums_use_get_album_name_and_flag_the_current_one(gal):
    g, stills, other, power = gal
    out = call(gallery.cutmaster_list_gallery_albums)
    assert out["albums"] == [
        {"index": 1, "name": "Stills 1", "still_count": 3, "current": True},
        {"index": 2, "name": "Stills 2", "still_count": 0, "current": False},
    ]
    assert call(gallery.cutmaster_get_current_album)["name"] == "Stills 1"
    assert call(gallery.cutmaster_list_power_grade_albums)["power_grade_albums"] == [
        {"index": 1, "name": "PowerGrade 1", "still_count": 1}
    ]


def test_set_current_album_is_read_back_and_empty_gallery_message(gal, monkeypatch):
    g, *_ = gal
    assert call(gallery.cutmaster_set_current_album, 2)["verified"]
    assert g.current is g.albums[1]
    g.set_current_works = False
    g.current = g.albums[0]
    with pytest.raises(WriteNotApplied):
        gallery.cutmaster_set_current_album(2)
    for bad in (0, 3, -1):  # 0 was the first album before indexes were 1-based
        with pytest.raises(InvalidAddress, match="outside 1..2"):
            gallery.cutmaster_set_current_album(bad)
    g.albums = []
    with pytest.raises(InvalidAddress, match="no album"):
        gallery.cutmaster_set_current_album(1)


def test_list_stills_by_album_without_changing_the_current_one(gal):
    g, stills, other, power = gal
    assert call(gallery.cutmaster_list_stills, 2)["count"] == 0
    assert call(gallery.cutmaster_list_stills, 1, True)["stills"] == [{"index": 1, "label": "p"}]
    assert [r["index"] for r in call(gallery.cutmaster_list_stills)["stills"]] == [1, 2, 3]
    with pytest.raises(InvalidAddress):
        gallery.cutmaster_list_stills(0)
    assert g.current is stills
    with pytest.raises(InvalidAddress):
        gallery.cutmaster_list_stills(None, True)


def test_set_label_validates_and_reads_back(gal):
    g, stills, *_ = gal
    assert call(gallery.cutmaster_set_still_label, 2, "new")["verified"]
    assert stills.stills[1].label == "new"  # still 2 is the second one
    for bad in (4, 0, -1):
        with pytest.raises(InvalidAddress):
            gallery.cutmaster_set_still_label(bad, "x")


def test_delete_needs_confirm_and_refuses_bad_indices_whole(gal):
    g, stills, *_ = gal
    with pytest.raises(ConfirmationRequired) as exc:
        gallery.cutmaster_delete_stills([1, 2])
    assert '"label": "a"' in str(exc.value) and '"index": 1' in str(exc.value)
    assert len(stills.stills) == 3
    for bad in ([1, 9], [0], [-1], []):
        with pytest.raises(InvalidAddress):
            gallery.cutmaster_delete_stills(bad, confirm=True)
    assert len(stills.stills) == 3  # the mixed list changed nothing
    out = call(gallery.cutmaster_delete_stills, [1, 3], confirm=True)
    assert out["stills_after"] == 1 and [s.label for s in stills.stills] == ["b"]
    assert [r["index"] for r in out["deleted"]] == [1, 3]


def test_delete_that_does_not_apply_is_an_error(gal):
    g, stills, *_ = gal
    stills.DeleteStills = lambda s: True
    with pytest.raises(WriteNotApplied):
        gallery.cutmaster_delete_stills([1], confirm=True)


def test_export_moves_only_this_calls_files_and_counts_them(gal, tmp_path):
    g, stills, *_ = gal
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "keep.txt").write_text("not ours")
    (out_dir / "still_0.png").write_text("older file with a colliding name")
    out = call(gallery.cutmaster_export_stills, str(out_dir), [1, 2], "still", "png")
    names = sorted(os.path.basename(f) for f in out["files"])
    assert names == ["still_0-1.png", "still_1.png"]
    assert (out_dir / "keep.txt").read_text() == "not ours"
    assert (out_dir / "still_0.png").read_text() == "older file with a colliding name"
    assert [p for p in os.listdir(out_dir) if p.startswith(".cutmaster-stage")] == []


def test_export_with_the_panel_closed_names_the_panel(gal, tmp_path):
    g, stills, *_ = gal
    stills.export_writes = False
    stills.export_result = False
    with pytest.raises(ResolveError, match="Gallery panel") as exc:
        gallery.cutmaster_export_stills(str(tmp_path), None, "s", "png")
    assert exc.value.code == "GALLERY_PANEL_CLOSED"
    assert os.listdir(tmp_path) == []  # the staging folder is gone


def test_export_checks_inputs_and_count(gal, tmp_path):
    g, stills, *_ = gal
    with pytest.raises(InvalidAddress):
        gallery.cutmaster_export_stills("", None, "s", "png")
    with pytest.raises(InvalidAddress, match="format"):
        gallery.cutmaster_export_stills(str(tmp_path), None, "s", "gif")
    with pytest.raises(InvalidAddress):
        gallery.cutmaster_export_stills(str(tmp_path), [1, 7], "s", "png")
    with pytest.raises(InvalidAddress):
        gallery.cutmaster_export_stills(str(tmp_path), [0], "s", "png")
    stills.ExportStills = lambda *a: True  # claims success, writes nothing... but Resolve said True
    with pytest.raises(WriteNotApplied, match="Exported 0"):
        gallery.cutmaster_export_stills(str(tmp_path), [1], "s", "drx")


def test_export_drx_is_an_accepted_format(gal, tmp_path):
    out = call(gallery.cutmaster_export_stills, str(tmp_path), [1], "g", "drx")
    assert out["files"][0].endswith(".drx")


def test_import_reports_the_real_delta_and_missing_paths(gal, tmp_path):
    g, stills, *_ = gal
    good = tmp_path / "a.png"
    good.write_text("x")
    out = call(gallery.cutmaster_import_stills, [str(good), str(tmp_path / "missing.png")])
    assert out["imported"] == 1 and out["requested"] == 2
    assert out["refused_missing"] == [str(tmp_path / "missing.png")]
    assert call(gallery.cutmaster_import_stills, [str(tmp_path / "missing.png")])["imported"] == 0
    stills.import_ok_paths = []
    with pytest.raises(WriteNotApplied):
        gallery.cutmaster_import_stills([str(good)])


# --- R-043: output paths are confined (L0's confine_output_path, enforce policy) --------------


def test_export_stills_refuses_a_path_outside_the_allowed_roots(gal, monkeypatch, tmp_path):
    from cutmaster_ai.errors import OutputPathRefused as Refused
    from cutmaster_ai.utils import paths
    from cutmaster_ai.utils.paths import OutputPathRefused as PathsRefused

    monkeypatch.setenv("CUTMASTER_OUTPUT_POLICY", "enforce")
    # default_output_roots() lists /Volumes/Macintosh HD, a symlink to / on macOS, which makes
    # every path "inside" a root; pin the roots so the test says what it means.
    monkeypatch.setattr(paths, "default_output_roots", lambda: [str(tmp_path)])
    with pytest.raises((Refused, PathsRefused)):
        gallery.cutmaster_export_stills("/etc/cutmaster-test", [1], "s", "png")
    with pytest.raises((Refused, PathsRefused)):
        gallery.cutmaster_export_stills(str(tmp_path / ".." / ".." / "etc"), [1], "s", "png")
    ok = call(gallery.cutmaster_export_stills, str(tmp_path / "fine"), [1], "s", "png")
    assert ok["files"]
