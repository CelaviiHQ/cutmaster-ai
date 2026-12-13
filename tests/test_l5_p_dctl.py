"""L5-P-018..P-025 and P-027 (DCTL half): native validate, encrypt, ACES categories, templates, marker."""

from __future__ import annotations

import json

import pytest

from cutmaster_ai.errors import (
    InvalidAddress,
    ResolveNotRunning,
    ResolveVersionTooOld,
    WriteNotApplied,
)
from cutmaster_ai.tools import dctl

DCTL_OK = (
    "__DEVICE__ float3 transform(int p_Width, int p_Height, int p_X, int p_Y,\n"
    "float p_R, float p_G, float p_B)\n{\n    return make_float3(p_R, p_G, p_B);\n}\n"
)
ACES_SRC = "DEFINE_ACES_PARAM(IS_PARAMETRIC_ACES_TRANSFORM: 0)\n" + DCTL_OK


@pytest.fixture
def dctl_dir(monkeypatch, tmp_path):
    d = tmp_path / "LUT"
    d.mkdir()
    monkeypatch.setenv("CUTMASTER_DCTL_DIR", str(d))
    monkeypatch.setattr(dctl, "_system_dctl_dir", lambda: tmp_path / "SYSTEM" / "LUT")
    monkeypatch.setattr(dctl, "_refresh_lut_list", lambda: True)
    return d


def call(fn, *a, **k):
    return json.loads(fn(*a, **k))


def src_file(tmp_path, name, text=DCTL_OK):
    p = tmp_path / name
    p.write_text(text)
    return p


class FakeResolve:
    """``ValidateDCTL`` / ``EncryptDCTL`` the way 21.2.1.7 answers (measured)."""

    def __init__(self, validate=None, encrypt_ok=True):
        self.validate_answer = validate
        self.encrypt_ok = encrypt_ok
        self.validated: list[str] = []
        self.encrypt_calls: list[tuple] = []

    def ValidateDCTL(self, source):
        self.validated.append(source)
        return self.validate_answer

    def EncryptDCTL(self, path, opts):
        self.encrypt_calls.append((path, dict(opts)))
        if not self.encrypt_ok or opts.get("Expiry") == "":
            return False  # an empty Expiry returns False on 21.2.1.7
        from pathlib import Path

        out = Path(opts["OutputFolder"]) / (opts["Name"] + ".dctle")
        out.write_bytes(b"\xef\x03\xd1B!")
        return True


@pytest.fixture
def fake_resolve(monkeypatch):
    r = FakeResolve()
    monkeypatch.setattr(dctl, "get_resolve", lambda: r)
    return r


# P-018 ----------------------------------------------------------------------


def test_native_validate_none_is_valid_and_text_passes_through_verbatim(fake_resolve):
    assert call(dctl.cutmaster_validate_dctl_native, DCTL_OK) == {"valid": True, "error": None}
    assert fake_resolve.validated == [DCTL_OK]  # never reflowed
    msg = "DCTL Error: main DCTL function does not have return value.\n"
    fake_resolve.validate_answer = msg
    assert call(dctl.cutmaster_validate_dctl_native, "x") == {"valid": False, "error": msg}


def test_native_validate_unexpected_type_is_an_error_not_success(fake_resolve):
    fake_resolve.validate_answer = True
    with pytest.raises(Exception, match="expected None or a string"):
        dctl.cutmaster_validate_dctl_native.__wrapped__("x")


def test_native_validate_needs_source_resolve_and_method(monkeypatch, fake_resolve):
    with pytest.raises(InvalidAddress):
        dctl.cutmaster_validate_dctl_native.__wrapped__("  ")
    monkeypatch.setattr(dctl, "get_resolve", lambda: None)
    with pytest.raises(ResolveNotRunning):
        dctl.cutmaster_validate_dctl_native.__wrapped__("x")

    class Old:
        pass

    monkeypatch.setattr(dctl, "get_resolve", lambda: Old())
    with pytest.raises(ResolveVersionTooOld):
        dctl.cutmaster_validate_dctl_native.__wrapped__("x")


# P-019 ----------------------------------------------------------------------


def test_encrypt_sends_stem_none_expiry_and_output_folder(dctl_dir, tmp_path, fake_resolve):
    src = src_file(tmp_path, "id.dctl")
    out = call(dctl.cutmaster_encrypt_dctl, str(src), name="enc.dctle")
    path, opts = fake_resolve.encrypt_calls[0]
    assert opts == {"Name": "enc", "Expiry": None, "OutputFolder": str(dctl_dir)}
    assert out["encrypted"] and out["path"] == str(dctl_dir / "enc.dctle")
    assert out["size_bytes"] > 0 and out["expiry"] is None and out["lut_list_refreshed"] is True


def test_encrypt_refuses_existing_target_unless_overwrite(dctl_dir, tmp_path, fake_resolve):
    src = src_file(tmp_path, "id.dctl")
    dctl.cutmaster_encrypt_dctl(str(src))
    with pytest.raises(WriteNotApplied, match="overwrite"):
        dctl.cutmaster_encrypt_dctl.__wrapped__(str(src))
    assert call(dctl.cutmaster_encrypt_dctl, str(src), overwrite=True)["encrypted"]


def test_encrypt_expiry_must_be_iso_and_goes_through_unchanged(dctl_dir, tmp_path, fake_resolve):
    src = src_file(tmp_path, "id.dctl")
    with pytest.raises(InvalidAddress, match="ISO 8601"):
        dctl.cutmaster_encrypt_dctl.__wrapped__(str(src), expiry="tomorrow")
    call(dctl.cutmaster_encrypt_dctl, str(src), expiry="2030-01-01T00:00:00Z")
    assert fake_resolve.encrypt_calls[0][1]["Expiry"] == "2030-01-01T00:00:00Z"


def test_encrypt_false_return_is_an_error_and_other_folder_is_confined(
    dctl_dir, tmp_path, fake_resolve, monkeypatch
):
    src = src_file(tmp_path, "id.dctl")
    fake_resolve.encrypt_ok = False
    with pytest.raises(WriteNotApplied, match="EncryptDCTL returned False"):
        dctl.cutmaster_encrypt_dctl.__wrapped__(str(src))
    fake_resolve.encrypt_ok = True
    seen = []
    monkeypatch.setattr(dctl, "confine_output_path", lambda p: seen.append(p) or p)
    out = call(dctl.cutmaster_encrypt_dctl, str(src), output_folder=str(tmp_path / "elsewhere"))
    assert seen == [str(tmp_path / "elsewhere")]
    assert out["path"] == str(tmp_path / "elsewhere" / "id.dctle")
    assert out["lut_list_refreshed"] is None  # not the LUT folder


def test_encrypt_rejects_bad_names(dctl_dir, tmp_path, fake_resolve):
    src = src_file(tmp_path, "id.dctl")
    for bad in ("../x", "a/b", ".hidden"):
        with pytest.raises(InvalidAddress):
            dctl.cutmaster_encrypt_dctl.__wrapped__(str(src), name=bad)
    assert fake_resolve.encrypt_calls == []


# P-020 ----------------------------------------------------------------------


def test_aces_folders_are_siblings_of_lut_on_a_real_layout(monkeypatch, tmp_path):
    monkeypatch.delenv("CUTMASTER_DCTL_DIR", raising=False)
    monkeypatch.setattr("sys.platform", "darwin")
    lut = dctl._user_dctl_dir()
    assert lut.name == "LUT"
    assert dctl._user_dctl_dir("aces_idt") == lut.parent / "ACES Transforms" / "IDT"
    assert dctl._user_dctl_dir("aces_odt") == lut.parent / "ACES Transforms" / "ODT"
    assert dctl._system_dir_for("aces_odt").parts[-2:] == ("ACES Transforms", "ODT")
    with pytest.raises(InvalidAddress):
        dctl._user_dctl_dir("nope")


def test_install_into_aces_category_needs_a_restart_and_does_not_refresh(
    dctl_dir, tmp_path, monkeypatch
):
    monkeypatch.setattr(dctl, "_refresh_lut_list", lambda: pytest.fail("refreshed"))
    src = src_file(tmp_path, "My_IDT.dctl", ACES_SRC)
    out = call(dctl.cutmaster_install_dctl, str(src), category="aces_idt")
    dest = dctl_dir / "ACES Transforms" / "IDT" / "My_IDT.dctl"
    assert out["path"] == str(dest) and dest.is_file()
    assert out["lifecycle"] == "restart_resolve" and out["lut_list_refreshed"] is None
    assert "warnings" not in out
    again = call(dctl.cutmaster_install_dctl, str(src), category="aces_idt", overwrite=True)
    assert again["lifecycle"] == "restart_resolve" and again["overwritten"]


def test_install_into_aces_warns_when_the_file_is_not_an_aces_dctl(dctl_dir, tmp_path):
    out = call(dctl.cutmaster_install_dctl, str(src_file(tmp_path, "p.dctl")), category="aces_odt")
    assert "DEFINE_ACES" in out["warnings"][0]


def test_list_per_category_and_lut_listing_skips_the_aces_folders(dctl_dir, tmp_path):
    dctl.cutmaster_install_dctl(str(src_file(tmp_path, "a.dctl")))
    dctl.cutmaster_install_dctl(str(src_file(tmp_path, "i.dctl", ACES_SRC)), category="aces_idt")
    lut = call(dctl.cutmaster_list_dctls)
    assert [e["name"] for e in lut["user"]] == ["a.dctl"]
    idt = call(dctl.cutmaster_list_dctls, category="aces_idt")
    assert [e["name"] for e in idt["user"]] == ["i.dctl"] and idt["category"] == "aces_idt"
    assert call(dctl.cutmaster_list_dctls, category="aces_odt")["user"] == []
    with pytest.raises(InvalidAddress):
        dctl.cutmaster_list_dctls.__wrapped__(category="x")


def test_dctle_is_installed_listed_removed_and_never_read(dctl_dir, tmp_path):
    enc = tmp_path / "locked.dctle"
    enc.write_bytes(b"\xef\x03\xd1B!\x00binary")
    out = call(dctl.cutmaster_install_dctl, str(enc), category="aces_odt")
    dest = dctl_dir / "ACES Transforms" / "ODT" / "locked.dctle"
    assert dest.read_bytes() == enc.read_bytes()  # byte-exact, no marker in a binary
    assert out["lifecycle"] == "restart_resolve"
    entry = call(dctl.cutmaster_list_dctls, category="aces_odt")["user"][0]
    assert entry["encrypted"] is True and entry["managed"] is False
    text = dctl.cutmaster_read_dctl("locked", category="aces_odt")
    assert text.startswith("encrypted, not readable")
    assert dctl.cutmaster_read_dctl("locked.dctle", category="aces_odt").startswith("encrypted")
    gone = call(dctl.cutmaster_remove_dctl, "locked", category="aces_odt")
    assert gone["removed"] and gone["lifecycle"] == "restart_resolve" and not dest.exists()


def test_read_prefers_dctl_and_stays_contained_per_category(dctl_dir, tmp_path):
    dctl.cutmaster_install_dctl(str(src_file(tmp_path, "i.dctl", ACES_SRC)), category="aces_idt")
    assert "IS_PARAMETRIC_ACES_TRANSFORM" in dctl.cutmaster_read_dctl("i", category="aces_idt")
    from cutmaster_ai.errors import AddressNotFound

    with pytest.raises(AddressNotFound):
        dctl.cutmaster_read_dctl.__wrapped__("i", category="lut")
    with pytest.raises((InvalidAddress, AddressNotFound)):
        dctl.cutmaster_read_dctl.__wrapped__("../LUT/i", category="aces_idt")


def test_search_paths_report_the_aces_folders(dctl_dir):
    out = call(dctl.cutmaster_get_dctl_search_paths)
    assert out["aces_idt_dir"].endswith("ACES Transforms/IDT")
    assert out["aces_odt_dir_exists"] is False


# P-027 (DCTL half) ----------------------------------------------------------


def test_install_stamps_the_marker_once(dctl_dir, tmp_path):
    src = src_file(tmp_path, "m.dctl")
    call(dctl.cutmaster_install_dctl, str(src))
    text = (dctl_dir / "m.dctl").read_text()
    assert text.startswith(dctl.MARKER + "\n") and text.endswith(DCTL_OK)
    marked = src_file(tmp_path, "m2.dctl", dctl.MARKER + "\n" + DCTL_OK)
    call(dctl.cutmaster_install_dctl, str(marked))
    assert (dctl_dir / "m2.dctl").read_text().count(dctl.MARKER) == 1


def test_managed_only_lists_just_marked_files(dctl_dir, tmp_path):
    call(dctl.cutmaster_install_dctl, str(src_file(tmp_path, "ours.dctl")))
    (dctl_dir / "theirs.dctl").write_text(DCTL_OK)
    both = call(dctl.cutmaster_list_dctls)["user"]
    assert {e["name"]: e["managed"] for e in both} == {"ours.dctl": True, "theirs.dctl": False}
    only = call(dctl.cutmaster_list_dctls, managed_only=True)["user"]
    assert [e["name"] for e in only] == ["ours.dctl"]


def test_marker_beyond_the_first_512_bytes_does_not_count(dctl_dir):
    (dctl_dir / "late.dctl").write_text("// pad\n" * 100 + dctl.MARKER + "\n" + DCTL_OK)
    assert call(dctl.cutmaster_list_dctls, managed_only=True)["user"] == []


def test_require_marker_refuses_an_unmarked_file_and_default_is_unchanged(dctl_dir, tmp_path):
    call(dctl.cutmaster_install_dctl, str(src_file(tmp_path, "ours.dctl")))
    (dctl_dir / "theirs.dctl").write_text(DCTL_OK)
    with pytest.raises(WriteNotApplied, match="marker"):
        dctl.cutmaster_remove_dctl.__wrapped__("theirs", require_marker=True)
    assert (dctl_dir / "theirs.dctl").exists()
    assert call(dctl.cutmaster_remove_dctl, "ours", require_marker=True)["removed"]
    assert call(dctl.cutmaster_remove_dctl, "theirs")["removed"]  # default behaviour kept


def test_rendered_file_is_stamped_but_returned_source_is_not(dctl_dir, tmp_path):
    out = call(
        dctl.cutmaster_render_dctl_template, "identity", None, str(tmp_path / "o" / "id.dctl")
    )
    assert dctl.MARKER not in out["source"]
    assert (tmp_path / "o" / "id.dctl").read_text().startswith(dctl.MARKER)


# P-021..P-025 templates -------------------------------------------------------


def render(tid, **params):
    return call(dctl.cutmaster_render_dctl_template, tid, params or None)


@pytest.mark.parametrize(
    "tid",
    ["transform_alpha", "transition", "matrix", "lut_apply", "aces_idt", "aces_odt"],
)
def test_new_templates_render_valid_with_no_warnings_and_no_leftover_tokens(tid):
    out = render(tid)
    assert out["valid"] is True, out["issues"]
    assert out["warnings"] == []
    assert "{{" not in out["source"]
    assert "@mcp-dctl" not in out["source"]


def test_transform_alpha_modes_and_signature():
    src = render("transform_alpha")["source"]
    assert "DEFINE_DCTL_ALPHA_MODE_STRAIGHT" in src and "float p_A)" in src
    assert (
        "DEFINE_DCTL_ALPHA_MODE_PREMULTIPLY"
        in render("transform_alpha", ALPHA_MODE="Premultiply")["source"]
    )
    with pytest.raises(InvalidAddress, match="ALPHA_MODE"):
        dctl._render_template("transform_alpha", {"ALPHA_MODE": "both"})
    assert (
        "alpha_gain, Alpha Gain, DCTLUI_SLIDER_FLOAT, 2.0,"
        in render("transform_alpha", ALPHA_GAIN=2)["source"]
    )


def test_transition_reads_progress_and_returns_float4():
    src = render("transition")["source"]
    assert "float4 transition(" in src and "TRANSITION_PROGRESS" in src
    assert dctl._validate_dctl(src) == (True, [])


def test_matrix_defaults_to_identity_and_takes_nine_floats_with_f_suffix():
    src = render("matrix")["source"]
    assert "{ 1.0f, 0.0f, 0.0f }," in src and "{ 0.0f, 0.0f, 1.0f }" in src
    custom = render("matrix", M01=0.25, M22="2")["source"]
    assert "{ 1.0f, 0.25f, 0.0f }" in custom and "{ 0.0f, 0.0f, 2.0f }" in custom
    for bad in ("nan", "inf", "x"):
        with pytest.raises(InvalidAddress):
            dctl._render_template("matrix", {"M00": bad})
    with pytest.raises(ValueError, match="Unknown params"):
        dctl._render_template("matrix", {"M33": 1})


def test_lut_apply_takes_a_cube_path_and_refuses_anything_that_breaks_the_define():
    assert "DEFINE_LUT(ExternalLut, YourLut.cube)" in render("lut_apply")["source"]
    assert (
        "DEFINE_LUT(ExternalLut, ../LUT/My Look.cube)"
        in render("lut_apply", LUT_PATH="../LUT/My Look.cube")["source"]
    )
    for bad in ("look.3dl", "a.cube)\nsystem('x')", "a,b.cube", 'a".cube', "x(.cube"):
        with pytest.raises(InvalidAddress):
            dctl._render_template("lut_apply", {"LUT_PATH": bad})


def test_aces_idt_and_odt_forms():
    idt = render("aces_idt")
    assert idt["category"] == "aces_idt" and idt["valid"]
    assert "DEFINE_ACES_PARAM(Y_MIN: 0.0001" in idt["source"]
    assert "AcesInvOutputTransform(p_R, p_G, p_B)" in idt["source"]
    assert "EOTF: 0," in idt["source"] and "INVERSE_EOTF: 0," in idt["source"]
    odt = render("aces_odt", PARAMETRIC="v2", EOTF=6)
    assert odt["category"] == "aces_odt" and "DEFINE_ACES_V2_PARAM(PEAK_LUMINANCE" in odt["source"]
    assert "AcesOutputTransform(p_R, p_G, p_B)" in odt["source"] and "EOTF: 6," in odt["source"]
    flat = render("aces_idt", PARAMETRIC="none")["source"]
    assert (
        "IS_PARAMETRIC_ACES_TRANSFORM: 0" in flat and "return make_float3(p_R, p_G, p_B);" in flat
    )
    assert "AcesInvOutputTransform" not in flat.split("__DEVICE__")[1]


def test_aces_eotf_range_depends_on_the_form():
    with pytest.raises(InvalidAddress, match="0..5"):
        dctl._render_template("aces_odt", {"PARAMETRIC": "v1", "EOTF": 6})
    with pytest.raises(InvalidAddress):
        dctl._render_template("aces_odt", {"EOTF": 1.5})
    assert dctl._render_template("aces_odt", {"PARAMETRIC": "v2", "EOTF": 6})


def test_multiline_define_aces_is_not_flagged_but_a_later_float_is():
    src = render("aces_odt")["source"]
    assert dctl._dctl_warnings(src) == []
    bad = src.replace("return result;", "float k = 0.5; return result;")
    assert len(dctl._dctl_warnings(bad)) == 1


def test_list_templates_gives_defaults_and_category():
    out = call(dctl.cutmaster_list_dctl_templates)["templates"]
    assert out["aces_idt"]["category"] == "aces_idt" and out["matrix"]["category"] == "lut"
    assert out["aces_odt"]["defaults"]["PARAMETRIC"] == "v1"
    assert out["identity"]["defaults"] == {}


def test_rendered_identity_stays_multiline_for_the_native_validator():
    src = render("identity")["source"]
    body = [ln for ln in src.splitlines() if "transform(" in ln or "return" in ln]
    assert (
        len(body) == 2
    )  # signature and return on separate lines (ValidateDCTL is layout-sensitive)
