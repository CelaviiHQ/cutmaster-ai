"""L4 LUT file tools: read, list, install, remove, attenuate (P-015 to P-019)."""

import inspect
import json
import os

import pytest
from _l4_fakes import FakeProject

from cutmaster_ai.errors import (
    AddressNotFound,
    ConfirmationRequired,
    InvalidAddress,
    ResolveError,
)
from cutmaster_ai.tools import lut_files as real_lut_files
from cutmaster_ai.tools.lut_files import (
    LutFormatError,
    attenuate_cube,
    attenuate_values,
    install_lut_checked,
    list_luts,
    parse_lut,
    read_cube,
    remove_lut_checked,
)


class _Raw:
    def __getattr__(self, name):
        return inspect.unwrap(getattr(real_lut_files, name))


lut = _Raw()


def call(fn, *a, **k):
    return json.loads(fn(*a, **k))


def identity_cube(size, title=None, header="") -> str:
    rows = [
        f"{r / (size - 1):.6f} {g / (size - 1):.6f} {b / (size - 1):.6f}"
        for b in range(size)
        for g in range(size)
        for r in range(size)
    ]
    head = f'TITLE "{title}"\n' if title else ""
    return head + f"LUT_3D_SIZE {size}\n{header}" + "\n".join(rows) + "\n"


@pytest.fixture
def folders(tmp_path, monkeypatch):
    """A master LUT folder (with one LUT and a vendor folder), a user folder and a project."""
    master = tmp_path / "LUT"
    (master / "Sony").mkdir(parents=True)
    (master / "Sony" / "slog.cube").write_text(identity_cube(2))
    (master / "plain.3dl").write_text(
        "0 1\n0 0 0\n0 0 1\n0 1 0\n0 1 1\n1 0 0\n1 0 1\n1 1 0\n1 1 1\n"
    )
    (master / "Canon.ilut").write_text("x")
    (master / "notes.txt").write_text("not a LUT")
    user = tmp_path / "user-lut"
    (user / "CutMaster").mkdir(parents=True)
    (user / "mine.cube").write_text(identity_cube(2))
    project = FakeProject()
    monkeypatch.setattr(real_lut_files, "master_lut_dir", lambda: master)
    monkeypatch.setattr(real_lut_files, "_USER_LUT_BASE", user)
    monkeypatch.setattr(real_lut_files, "CUTMASTER_LUT_DIR", user / "CutMaster")
    monkeypatch.setattr(real_lut_files, "_project_or_none", lambda: project)
    return master, user, project


# --- reading --------------------------------------------------------------------------------


def test_read_cube_survives_a_bom_a_latin1_title_and_input_range(tmp_path):
    f = tmp_path / "a.cube"
    body = "# made by hand\n" + identity_cube(2, header="LUT_3D_INPUT_RANGE 0.0 1.0\n")
    f.write_bytes(b"\xef\xbb\xbf" + body.replace("TITLE", "TITLE").encode())
    out = read_cube(f)
    assert out["size"] == 2 and out["dimension"] == "3D" and len(out["values"]) == 8
    f.write_bytes(b'TITLE "Caf\xe9 look"\nLUT_3D_SIZE 2\n' + b"0 0 0\n" * 8)
    assert read_cube(f)["title"] == "Caf\xe9 look"
    f.write_text("LUT_3D_SIZE 2\nLUT_3D_INPUT_RANGE -0.5 2.0\n" + "0 0 0\n" * 8)
    got = read_cube(f)
    assert got["domain_min"] == [-0.5] * 3 and got["domain_max"] == [2.0] * 3


def test_read_cube_reads_domain_lines_and_1d_cubes(tmp_path):
    f = tmp_path / "d.cube"
    f.write_text("LUT_1D_SIZE 3\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 2 2 2\n0 0 0\n1 1 1\n2 2 2\n")
    out = read_cube(f)
    assert out["dimension"] == "1D" and out["size"] == 3 and out["domain_max"] == [2.0] * 3
    summary = parse_lut(f)
    assert summary["unit_range"] is False and summary["entries"] == 3 and summary["samples"]


@pytest.mark.parametrize(
    "text, line, keyword",
    [
        ("LUT_3D_SIZE 2\n0 0 0\n", None, "LUT_3D_SIZE"),  # short table
        ("LUT_3D_SIZE 2\nBOGUS 1\n", 2, "BOGUS"),  # unknown keyword
        ("LUT_3D_SIZE 2\n0 0 x\n", 2, "data"),  # not a number
        ("0 0 0\n", None, "LUT_3D_SIZE"),  # no size
        ("LUT_3D_SIZE 1\n", 1, "LUT_3D_SIZE"),  # size too small
        ("LUT_1D_SIZE 2\nLUT_3D_SIZE 2\n", None, "LUT_3D_SIZE"),  # both
        ("LUT_3D_SIZE 2\nDOMAIN_MIN 0 0\n", 2, "DOMAIN_MIN"),  # wrong arity
    ],
)
def test_bad_cubes_raise_one_error_naming_file_line_and_keyword(tmp_path, text, line, keyword):
    f = tmp_path / "bad.cube"
    f.write_text(text)
    with pytest.raises(LutFormatError) as exc:
        read_cube(f)
    assert str(f) in str(exc.value) and exc.value.line == line and exc.value.keyword == keyword
    if line:
        assert f"line {line}" in str(exc.value)


def test_parse_lut_summarises_3dl_and_refuses_other_types(tmp_path):
    f = tmp_path / "p.3dl"
    f.write_text("0 1\n0 0 0\n0 0 1\n0 1 0\n0 1 1\n1 0 0\n1 0 1\n1 1 0\n1 1 1\n")
    out = parse_lut(f, samples=2)
    assert out["format"] == "3dl" and out["size"] == 2 and out["mesh_points"] == 2
    assert len(out["samples"]) == 2
    g = tmp_path / "p.dat"
    g.write_text("x")
    with pytest.raises(LutFormatError, match="cannot summarise"):
        parse_lut(g)
    bad = tmp_path / "q.3dl"
    bad.write_text("0 0 0\n0 0 1\n0 1 0\n")
    with pytest.raises(LutFormatError, match="do not form a cube"):
        parse_lut(bad)


def test_read_lut_tool_resolves_master_relative_paths(folders):
    master, _, _ = folders
    out = call(lut.cutmaster_read_lut, "Sony/slog.cube")
    assert out["size"] == 2 and out["path"] == str(master / "Sony" / "slog.cube")
    assert call(lut.cutmaster_read_lut, str(master / "Sony" / "slog.cube"))["unit_range"] is True
    with pytest.raises(AddressNotFound):
        lut.cutmaster_read_lut("Sony/none.cube")
    with pytest.raises(InvalidAddress):
        lut.cutmaster_read_lut(" ")


# --- listing --------------------------------------------------------------------------------


def test_list_luts_gives_the_path_setlut_takes_for_each_folder(folders):
    master, user, _ = folders
    out = list_luts()
    by_name = {r["name"]: r for r in out["luts"]}
    assert by_name["slog.cube"]["set_lut_path"] == "Sony/slog.cube"
    assert by_name["slog.cube"]["folder"] == "master"
    assert by_name["Canon.ilut"]["type"] == "ilut"  # listed, though not installable
    assert by_name["mine.cube"]["set_lut_path"] == str(user / "mine.cube")
    assert "notes.txt" not in by_name and out["total"] == 4
    assert out["folders"]["mcp"]["exists"] is False


def test_list_luts_filters_and_pages_and_lists_mcp_once(folders):
    master, _, _ = folders
    install_lut_checked(master / "Sony" / "slog.cube")
    everything = list_luts(limit=500)
    assert [r["folder"] for r in everything["luts"]].count("mcp") == 1
    assert [r["set_lut_path"] for r in list_luts(folder="mcp")["luts"]] == ["MCP/slog.cube"]
    assert [r["name"] for r in list_luts("SONY", "master")["luts"]] == ["slog.cube"]
    page1 = list_luts(limit=2)
    page2 = list_luts(limit=2, offset=page1["next_offset"])
    assert page1["returned"] == 2 and page1["next_offset"] == 2
    assert page2["next_offset"] is None or page2["offset"] == 2
    paths = [r["set_lut_path"] for r in page1["luts"] + page2["luts"]]
    assert len(paths) == len(set(paths))


def test_list_luts_validates_its_arguments(folders):
    for kwargs in ({"folder": "x"}, {"limit": 0}, {"limit": 501}, {"offset": -1}, {"limit": True}):
        with pytest.raises(InvalidAddress):
            list_luts(**kwargs)
    assert call(lut.cutmaster_list_luts, "slog")["total"] == 1


# --- install / remove -----------------------------------------------------------------------


def test_install_copies_byte_for_byte_and_refreshes(folders, tmp_path):
    master, _, project = folders
    src = tmp_path / "look.cube"
    src.write_bytes(b'TITLE "Caf\xe9"\nLUT_3D_SIZE 2\n' + b"0 0 0\n" * 8)  # latin-1 title
    out = install_lut_checked(src, project=project)
    dest = master / "MCP" / "look.cube"
    assert dest.read_bytes() == src.read_bytes() and out["set_lut_path"] == "MCP/look.cube"
    assert out["copied"] is True and out["overwritten"] is False and out["refreshed"] is True
    assert project.refresh_calls == 1


def test_install_leaves_identical_alone_and_refuses_different_without_overwrite(folders, tmp_path):
    master, _, project = folders
    src = tmp_path / "look.cube"
    src.write_text(identity_cube(2))
    install_lut_checked(src, project=project)
    again = install_lut_checked(src, project=project)
    assert again["copied"] is False and again["overwritten"] is False
    src.write_text(identity_cube(2, title="changed"))
    with pytest.raises(ResolveError) as exc:
        install_lut_checked(src, project=project)
    assert (
        exc.value.code == "LUT_EXISTS" and "title" not in (master / "MCP" / "look.cube").read_text()
    )
    out = install_lut_checked(src, overwrite=True, project=project)
    assert out["overwritten"] is True and "changed" in (master / "MCP" / "look.cube").read_text()


def test_install_checks_the_file_and_the_destination(folders, tmp_path, monkeypatch):
    master, _, _ = folders
    with pytest.raises(AddressNotFound):
        install_lut_checked(tmp_path / "missing.cube")
    txt = tmp_path / "x.txt"
    txt.write_text("x")
    with pytest.raises(InvalidAddress, match="plain LUT file name"):
        install_lut_checked(txt)
    src = tmp_path / "ok.cube"
    src.write_text(identity_cube(2))
    (master / "MCP").mkdir()
    outside = tmp_path / "elsewhere.cube"
    outside.write_text("keep")
    (master / "MCP" / "ok.cube").symlink_to(outside)
    with pytest.raises(InvalidAddress, match="not a plain file"):
        install_lut_checked(src, overwrite=True)
    assert outside.read_text() == "keep"
    monkeypatch.setattr(real_lut_files, "master_lut_dir", lambda: None)
    with pytest.raises(ResolveError, match="master LUT folder"):
        install_lut_checked(src)


def test_install_works_without_resolve(folders, tmp_path, monkeypatch):
    monkeypatch.setattr(real_lut_files, "_project_or_none", lambda: None)
    src = tmp_path / "a.cube"
    src.write_text(identity_cube(2))
    assert call(lut.cutmaster_install_lut, str(src))["refreshed"] is None


def test_remove_deletes_only_inside_mcp(folders, tmp_path):
    master, _, project = folders
    src = tmp_path / "a.cube"
    src.write_text(identity_cube(2))
    install_lut_checked(src, project=project)
    (master / "MCP_old").mkdir()
    (master / "MCP_old" / "a.cube").write_text("older")
    (master / "MCP" / "sub").mkdir()
    (master / "MCP" / "sub" / "deep.cube").write_text("deep")
    outside = tmp_path / "out.cube"
    outside.write_text("keep")
    (master / "MCP" / "link.cube").symlink_to(outside)
    for ref in (
        "../Sony/slog.cube",
        "MCP/../Sony/slog.cube",
        str(master / "MCP_old" / "a.cube"),
        "MCP_old/a.cube",
        "sub/deep.cube",
        str(master / "Sony" / "slog.cube"),
        "link.cube",
        "/etc/hosts",
    ):
        with pytest.raises((InvalidAddress, AddressNotFound)):
            remove_lut_checked(ref, project=project)
    assert (master / "Sony" / "slog.cube").exists() and (master / "MCP_old" / "a.cube").exists()
    assert (master / "MCP" / "sub" / "deep.cube").exists() and outside.exists()
    out = remove_lut_checked("MCP/a.cube", project=project)
    assert out["removed"] == "MCP/a.cube" and not (master / "MCP" / "a.cube").exists()
    assert out["refreshed"] is True
    with pytest.raises(AddressNotFound):
        remove_lut_checked("a.cube", project=project)


def test_remove_tool_needs_confirm_and_takes_a_bare_name_or_absolute_path(folders, tmp_path):
    master, _, _ = folders
    src = tmp_path / "a.cube"
    src.write_text(identity_cube(2))
    install_lut_checked(src)
    with pytest.raises(ConfirmationRequired):
        lut.cutmaster_remove_lut("a.cube")
    assert (master / "MCP" / "a.cube").exists()
    call(lut.cutmaster_remove_lut, "a.cube", confirm=True)
    install_lut_checked(src)
    call(lut.cutmaster_remove_lut, str(master / "MCP" / "a.cube"), confirm=True)
    assert not (master / "MCP" / "a.cube").exists()
    notlut = master / "MCP" / "readme.txt"
    notlut.write_text("x")
    with pytest.raises(InvalidAddress, match="not a LUT"):
        lut.cutmaster_remove_lut("readme.txt", confirm=True)


# --- attenuate ------------------------------------------------------------------------------


def _warm(size=3):
    """A cube that pushes red up: not the identity."""
    rows = []
    for b in range(size):
        for g in range(size):
            for r in range(size):
                rows.append((min(1.0, r / (size - 1) + 0.2), g / (size - 1), b / (size - 1) * 0.5))
    return rows


def _write_cube(path, rows, size=3, extra=""):
    text = f"LUT_3D_SIZE {size}\n{extra}" + "\n".join(
        f"{r:.6f} {g:.6f} {b:.6f}" for r, g, b in rows
    )
    path.write_text(text + "\n")


def test_attenuation_blends_toward_identity():
    rows = _warm()
    ident = attenuate_values(rows, 3, 0.0)
    assert ident[1] == pytest.approx((0.5, 0.0, 0.0)) and ident[3] == pytest.approx((0.0, 0.5, 0.0))
    assert attenuate_values(rows, 3, 1.0) == pytest.approx(rows)
    half = attenuate_values(rows, 3, 0.5)
    for h, r, i in zip(half, rows, ident, strict=True):
        assert h == pytest.approx(tuple((a + b) / 2 for a, b in zip(r, i, strict=True)))


def test_attenuate_cube_text_reads_back_and_refuses_non_unit_ranges(tmp_path):
    f = tmp_path / "w.cube"
    _write_cube(f, _warm())
    text, summary = attenuate_cube(f, 0.25)
    out = tmp_path / "o.cube"
    out.write_text(text)
    assert read_cube(out)["size"] == 3 == summary["size"] and "attenuated 0.25" in text
    g = tmp_path / "range.cube"
    _write_cube(g, _warm(), extra="DOMAIN_MAX 2 2 2\n")
    with pytest.raises(LutFormatError, match="not 0 to 1"):
        attenuate_cube(g, 0.5)
    one_d = tmp_path / "one.cube"
    one_d.write_text("LUT_1D_SIZE 2\n0 0 0\n1 1 1\n")
    with pytest.raises(LutFormatError, match="3D"):
        attenuate_cube(one_d, 0.5)
    for bad in (-0.1, 1.1, float("nan"), float("inf"), True, "0.5", None):
        with pytest.raises(InvalidAddress):
            attenuate_cube(f, bad)


def test_attenuate_tool_stages_into_mcp_and_names_the_path(folders, tmp_path):
    master, _, project = folders
    f = tmp_path / "warm.cube"
    _write_cube(f, _warm())
    out = call(lut.cutmaster_attenuate_lut, str(f), 0.5)
    assert out["set_lut_path"] == "MCP/warm-att050.cube" and out["refreshed"] is True
    assert read_cube(master / "MCP" / "warm-att050.cube")["size"] == 3
    with pytest.raises(ResolveError) as exc:
        lut.cutmaster_attenuate_lut(str(f), 0.5)
    assert exc.value.code == "LUT_EXISTS"
    again = call(lut.cutmaster_attenuate_lut, str(f), 0.5, "", True)
    assert again["overwritten"] is True
    named = call(lut.cutmaster_attenuate_lut, "Sony/slog.cube", 1.0, "full.cube")
    assert named["set_lut_path"] == "MCP/full.cube"
    for bad_name in ("../x.cube", "sub/x.cube", "x.3dl", "x.txt"):
        with pytest.raises(InvalidAddress):
            lut.cutmaster_attenuate_lut(str(f), 0.5, bad_name)
    with pytest.raises(InvalidAddress, match="only a .cube"):
        lut.cutmaster_attenuate_lut(str(master / "plain.3dl"), 0.5)
    assert sorted(os.listdir(master / "MCP")) == ["full.cube", "warm-att050.cube"]
