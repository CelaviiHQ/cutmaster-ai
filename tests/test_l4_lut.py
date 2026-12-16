"""L4 LUT registry: set_lut_staged, install, scan, camera lookup."""

import inspect
import json
import zipfile
from pathlib import Path

import pytest
from _l4_fakes import FakeGraph, FakeProject, GState

from cutmaster_ai.errors import InvalidAddress, WriteNotApplied
from cutmaster_ai.tools import lut_registry as lr


def raw(name):
    return inspect.unwrap(getattr(lr, name))


@pytest.fixture
def master(tmp_path, monkeypatch):
    root = tmp_path / "LUT"
    (root / "Sony").mkdir(parents=True)
    (root / "DJI").mkdir()
    (root / "DJI" / "DJI OSMO Pocket 3 D-Log M to Rec.709 V1.cube").write_text("x")
    (root / "Sony" / "a.cube").write_text("a")
    monkeypatch.setattr(lr, "master_lut_dir", lambda: root)
    monkeypatch.setattr(lr, "_USER_LUT_BASE", tmp_path / "user")
    monkeypatch.setattr(lr, "CUTMASTER_LUT_DIR", tmp_path / "user" / "CutMaster")
    return root


def graph(accept):
    state = GState(("Node 1",))
    state.set_lut_accepts = accept
    return FakeGraph(state), state


# --- set_lut_staged -----------------------------------------------------------------------


def test_path_as_given_works_first(master):
    g, state = graph(lambda n, p: True)
    out = lr.set_lut_staged(g, 1, "Sony/a.cube")
    assert out["applied"] and out["set_form"] == "Sony/a.cube" and out["verified"]
    assert len(state.lut_calls) == 1


def test_readback_is_master_relative_so_an_absolute_request_still_verifies(master):
    g, state = graph(lambda n, p: True)

    def set_and_report_relative(i, path):
        state.luts[i - 1] = "Sony/a.cube"
        return True

    g.SetLUT = set_and_report_relative
    out = lr.set_lut_staged(g, 1, str(master / "Sony" / "a.cube"))
    assert out["applied"]


def test_refresh_then_retry_before_staging(master):
    project = FakeProject()
    seen = {"refreshed": False}

    def accept(n, p):
        return seen["refreshed"]

    g, state = graph(accept)
    real_refresh = project.RefreshLUTList

    def refresh():
        seen["refreshed"] = True
        return real_refresh()

    project.RefreshLUTList = refresh
    out = lr.set_lut_staged(g, 1, str(master / "Sony" / "a.cube"), project=project)
    assert out["applied"] and out["set_form"].endswith("a.cube")
    assert [s["step"] for s in out["steps"]] == [
        "as given",
        "RefreshLUTList",
        "as given after RefreshLUTList",
    ]
    assert not (master / "MCP").exists()  # nothing staged


def test_stages_a_byte_copy_as_the_last_resort(master, tmp_path):
    user = tmp_path / "elsewhere.cube"
    user.write_bytes(b"TITLE \xe9\xe8 latin-1\n0 0 0\n")
    project = FakeProject()
    g, state = graph(lambda n, p: p.startswith("MCP/"))
    out = lr.set_lut_staged(g, 1, str(user), project=project)
    assert out["applied"] and out["set_form"] == "MCP/elsewhere.cube"
    assert (master / "MCP" / "elsewhere.cube").read_bytes() == user.read_bytes()
    assert project.refresh_calls == 2  # once after the first miss, once after staging
    assert out["readback"] == "MCP/elsewhere.cube"


def test_staging_never_overwrites_different_content(master, tmp_path):
    (master / "MCP").mkdir()
    (master / "MCP" / "x.cube").write_bytes(b"old")
    src = tmp_path / "x.cube"
    src.write_bytes(b"new")
    res = lr.stage_lut(src, master)
    assert res["staged"] and res["relative"] != "MCP/x.cube"
    assert (master / "MCP" / "x.cube").read_bytes() == b"old"
    same = tmp_path / "again" / "x.cube"
    same.parent.mkdir()
    same.write_bytes(b"old")
    assert lr.stage_lut(same, master) == {"staged": True, "relative": "MCP/x.cube", "copied": False}


def test_unwritable_master_gives_the_manual_command(master, tmp_path, monkeypatch):
    src = tmp_path / "y.cube"
    src.write_text("y")

    def boom(*a, **k):
        raise PermissionError("read-only")

    monkeypatch.setattr(lr.shutil, "copyfile", boom)
    res = lr.stage_lut(src, master)
    assert (
        res["staged"] is False and "cp " in res["manual_command"] and "MCP" in res["manual_command"]
    )
    g, _ = graph(lambda n, p: False)
    out = lr.set_lut_staged(g, 1, str(src))
    assert out["applied"] is False and "cp " in out["manual_command"]
    with pytest.raises(WriteNotApplied, match="Copy it yourself"):
        lr.require_lut_applied(out)


def test_missing_file_and_bad_node_are_refused(master):
    g, state = graph(lambda n, p: False)
    out = lr.set_lut_staged(g, 1, "/nope.cube")
    assert out["applied"] is False
    with pytest.raises(InvalidAddress):
        lr.set_lut_staged(g, 2, "Sony/a.cube")
    with pytest.raises(InvalidAddress):
        lr.set_lut_staged(g, 1, "  ")


def test_readback_matching_is_by_name_and_path_suffix():
    assert lr.lut_readback_matches("Sony/a.cube", "/Library/LUT/Sony/a.cube")
    assert lr.lut_readback_matches("sony\\A.CUBE", "Sony/a.cube")
    assert not lr.lut_readback_matches("Sony/b.cube", "Sony/a.cube")
    assert not lr.lut_readback_matches("", "Sony/a.cube")
    assert not lr.lut_readback_matches("MCP_old/a.cube", "MCP/a.cube")


# --- camera lookup (R-029) ---------------------------------------------------------------


def test_osmo_pocket_3_resolves_to_resolves_own_lut(master):
    rel = "DJI/DJI OSMO Pocket 3 D-Log M to Rec.709 V1.cube"
    assert lr.get_cst_lut_for_camera("osmo pocket 3") == rel
    assert lr.builtin_lut_for_camera("dji mini 4 pro") is None  # a different D-Log M camera


def test_user_installed_lut_still_found_as_an_absolute_path(master):
    vendor = lr.CUTMASTER_LUT_DIR / "Insta360"
    vendor.mkdir(parents=True)
    (vendor / "Insta360_Log_to_Rec709.cube").write_text("x")
    assert lr.get_cst_lut_for_camera("insta360").endswith("Insta360_Log_to_Rec709.cube")


# --- install (R-027) ----------------------------------------------------------------------


def test_install_reports_overwrite_from_the_disk_and_mirrors_into_mcp(master, tmp_path):
    src = tmp_path / "dl.cube"
    src.write_bytes(b"one")
    out = json.loads(raw("cutmaster_install_lut_file")(str(src), "insta360"))
    item = out["installed"][0]
    assert item["file"].endswith("Insta360_Log_to_Rec709.cube")  # final name stated
    assert item["renamed_from"] == "dl.cube" and item["overwritten"] is False
    assert (master / "MCP" / "Insta360_Log_to_Rec709.cube").read_bytes() == b"one"
    assert out["staged"][0]["staged"] and out["refresh_lut_list"] is None  # no Resolve offline
    # second install without overwrite keeps the file and says so
    src.write_bytes(b"two")
    again = json.loads(raw("cutmaster_install_lut_file")(str(src), "insta360"))
    assert again["installed"][0]["skipped"] and "already exists" in again["warnings"][0]
    assert Path(item["file"]).read_bytes() == b"one"
    forced = json.loads(raw("cutmaster_install_lut_file")(str(src), "insta360", True))
    assert forced["installed"][0]["overwritten"] is True
    assert Path(item["file"]).read_bytes() == b"two"


def test_install_accepts_the_lut_types_and_refuses_others(master, tmp_path):
    for ext in (".3dl", ".dat", ".lut", ".olut"):
        f = tmp_path / f"x{ext}"
        f.write_text("x")
        out = json.loads(raw("cutmaster_install_lut_file")(str(f), "gopro"))
        assert (
            out["installed"][0]["file"].endswith(f"x{ext}") or out["installed"][0]["renamed_from"]
        )
    bad = tmp_path / "x.txt"
    bad.write_text("x")
    with pytest.raises(InvalidAddress, match="Unsupported"):
        raw("cutmaster_install_lut_file")(str(bad), "gopro")


def test_install_zip_skips_macosx_and_non_luts_and_refuses_traversal(master, tmp_path):
    z = tmp_path / "pack.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("__MACOSX/._a.cube", "junk")
        zf.writestr("readme.txt", "no")
        zf.writestr("sub/a.cube", "A")
        zf.writestr("b.3dl", "B")
    out = json.loads(raw("cutmaster_install_lut_file")(str(z), "gopro"))
    assert sorted(i["file"].rsplit("/", 1)[-1] for i in out["installed"]) == ["a.cube", "b.3dl"]
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as zf:
        zf.writestr("../x.cube", "bad")
    with pytest.raises(InvalidAddress, match="climbs"):
        raw("cutmaster_install_lut_file")(str(evil), "gopro")
    assert not (tmp_path / "x.cube").exists()


# --- scan (R-028) -------------------------------------------------------------------------


def test_scan_reads_the_master_folder_and_reports_set_lut_paths(master, tmp_path):
    (master / "MCP").mkdir()
    (master / "MCP" / "m.cube").write_text("m")
    out = json.loads(raw("cutmaster_scan_lut_folder")())
    by_label = {f["label"]: f for f in out["folders"]}
    master_paths = {e["set_lut_path"] for e in by_label["master"]["luts"]}
    assert "Sony/a.cube" in master_paths and "MCP/m.cube" not in master_paths
    assert {e["set_lut_path"] for e in by_label["master/MCP"]["luts"]} == {"MCP/m.cube"}
    assert by_label["user"]["exists"] is False
    assert out["master_lut_dir"] == str(master)


def test_install_refuses_a_symlinked_target_under_enforce(master, tmp_path, monkeypatch):
    from cutmaster_ai.utils.paths import OutputPathRefused

    monkeypatch.setenv("CUTMASTER_OUTPUT_POLICY", "enforce")
    vendor = lr.CUTMASTER_LUT_DIR / "Insta360"
    vendor.mkdir(parents=True)
    outside = tmp_path / "outside.cube"
    outside.write_text("keep")
    (vendor / "Insta360_Log_to_Rec709.cube").symlink_to(outside)
    src = tmp_path / "dl.cube"
    src.write_text("new")
    with pytest.raises(OutputPathRefused):
        raw("cutmaster_install_lut_file")(str(src), "insta360", True)
    assert outside.read_text() == "keep"
