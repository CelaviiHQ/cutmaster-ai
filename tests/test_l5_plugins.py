"""L5-R-031..R-045: DCTL and Fuse tools, validators, templates and path confinement."""

from __future__ import annotations

import json
import os
import sys

import pytest
from l5_fakes import FakeFusionItem, project_with

from cutmaster_ai.errors import (
    AddressNotFound,
    AmbiguousAddress,
    InvalidAddress,
    TrapRefused,
    WriteNotApplied,
)
from cutmaster_ai.tools import dctl, fuse_plugins, lut_registry, scripting
from cutmaster_ai.utils import plugin_paths as _plugin_paths
from cutmaster_ai.utils.paths import OutputPathRefused

DCTL_OK = (
    "__DEVICE__ float3 transform(int p_Width, int p_Height, int p_X, int p_Y, "
    "float p_R, float p_G, float p_B) { return make_float3(p_R, p_G, p_B); }\n"
)


@pytest.fixture(autouse=True)
def _no_syntax_checker(monkeypatch):
    """The Lua syntax check starts ``fuscript``: not in offline tests (see test_l5_p_fuse.py)."""
    monkeypatch.setattr(
        fuse_plugins,
        "check_lua_syntax",
        lambda source, timeout=15.0: {
            "checker": "unavailable",
            "tool": None,
            "ok": None,
            "error": None,
            "line": None,
        },
    )


@pytest.fixture
def dctl_dir(monkeypatch, tmp_path):
    d = tmp_path / "LUT"
    d.mkdir()
    monkeypatch.setenv("CUTMASTER_DCTL_DIR", str(d))
    monkeypatch.setattr(dctl, "_system_dctl_dir", lambda: tmp_path / "SYSTEM_LUT")
    monkeypatch.setattr(dctl, "_refresh_lut_list", lambda: True)
    return d


@pytest.fixture
def fuse_dir(monkeypatch, tmp_path):
    d = tmp_path / "Fuses"
    d.mkdir()
    monkeypatch.setenv("CUTMASTER_FUSE_DIR", str(d))
    monkeypatch.setattr(fuse_plugins, "_system_fuse_dir", lambda: tmp_path / "SYSTEM_FUSES")
    monkeypatch.delenv(scripting.CODE_EXEC_ENV, raising=False)
    return d


def src_file(tmp_path, name, text=DCTL_OK):
    p = tmp_path / name
    p.write_text(text)
    return p


def call(fn, *a, **k):
    return json.loads(fn(*a, **k))


# R-032 validator -------------------------------------------------------------

TRANSITION = (
    "__DEVICE__ float4 transition(int p_Width, int p_Height, int p_X, int p_Y, "
    "__TEXTURE__ p_FromTexR, __TEXTURE__ p_ToTexR) { return make_float4(1.0f, 0.0f, 0.0f, 1.0f); }"
)
ALPHA = (
    "__DEVICE__ float4 transform(int p_Width, int p_Height, int p_X, int p_Y, "
    "float p_R, float p_G, float p_B, float p_A) { return make_float4(p_R, p_G, p_B, p_A); }"
)


@pytest.mark.parametrize("src", [DCTL_OK, TRANSITION, ALPHA])
def test_valid_entry_forms(src):
    assert dctl._validate_dctl(src) == (True, [])


def test_returned_variable_is_enough_no_make_float3_needed():
    src = "__DEVICE__ float3 transform(int w, int h, int x, int y, float r, float g, float b) { float3 o; return o; }"
    assert dctl._validate_dctl(src)[0] is True


def test_commented_out_entry_does_not_count():
    src = "// __DEVICE__ float3 transform(int a) { return make_float3(0,0,0); }\n__DEVICE__ float foo() { return 1.0f; }"
    valid, issues = dctl._validate_dctl(src)
    assert not valid and any("entry function" in i for i in issues)


def test_brace_inside_comment_or_string_is_ignored():
    src = DCTL_OK + "// } stray brace\n/* { */\n"
    assert dctl._validate_dctl(src)[0] is True
    src2 = DCTL_OK.replace("return", 'const char* s = "}"; return')
    assert dctl._validate_dctl(src2)[0] is True


def test_two_entries_and_wrong_return_type_rejected():
    valid, issues = dctl._validate_dctl(DCTL_OK + TRANSITION)
    assert not valid and any("more than one" in i for i in issues)
    bad = "__DEVICE__ float transform(int a) { return 1.0f; }"
    assert any("float3 or float4" in i for i in dctl._validate_dctl(bad)[1])


def test_missing_device_and_system_call():
    src = "float3 transform(int a) { system('ls'); return make_float3(0,0,0); }"
    issues = dctl._validate_dctl(src)[1]
    assert any("__DEVICE__" in i for i in issues) and any("system" in i for i in issues)


def test_aces_param_lines_are_accepted():
    src = "DEFINE_ACES_PARAM(IS_PARAMETRIC_ACES_TRANSFORM: 0)\n" + DCTL_OK
    assert dctl._validate_dctl(src)[0] is True


def test_float_literal_without_suffix_is_warned_not_invalid():
    src = DCTL_OK.replace("{ return", "{ float k = 0.5; // 0.25\n return")
    assert dctl._validate_dctl(src)[0] is True
    warns = dctl._dctl_warnings(src)
    assert len(warns) == 1 and "0.5" in warns[0]
    assert dctl._dctl_warnings(DCTL_OK.replace("{ return", "{ float k = 0.5f; return")) == []


def test_every_bundled_template_validates_and_has_no_warnings():
    for tid in dctl._BUNDLED_TEMPLATES:
        out = call(dctl.cutmaster_render_dctl_template, tid)
        assert out["valid"] is True, (tid, out["issues"])
        assert out["warnings"] == [], (tid, out["warnings"])


# R-036 templates -------------------------------------------------------------


def test_identity_renders_without_params_and_has_no_empty_define():
    out = call(dctl.cutmaster_render_dctl_template, "identity")
    assert out["valid"] is True
    assert "DEFINE_UI_PARAMS" not in out["source"].replace("// ", "")


def test_identity_with_one_and_several_controls():
    line = "amount, Amount, DCTLUI_SLIDER_FLOAT, 0.5, 0.0, 1.0, 0.001"
    out = call(dctl.cutmaster_render_dctl_template, "identity", {"UI_PARAMS": line})
    assert f"DEFINE_UI_PARAMS({line})" in out["source"]
    two = line + "\nflag, Flag, DCTLUI_CHECK_BOX, 1"
    out = call(dctl.cutmaster_render_dctl_template, "identity", {"UI_PARAMS": two})
    assert out["source"].count("DEFINE_UI_PARAMS(") == 2 and out["valid"]


def test_ui_params_limits_and_shape():
    with pytest.raises(InvalidAddress, match="expected"):
        dctl._render_template("identity", {"UI_PARAMS": "x, X, NOT_A_WIDGET, 1"})
    six = "\n".join(f"c{i}, C{i}, DCTLUI_COLOR_PICKER, 0.5" for i in range(6))
    with pytest.raises(InvalidAddress, match="more than 5"):
        dctl._render_template("identity", {"UI_PARAMS": six})


def test_unknown_params_refused_and_value_is_not_resubstituted():
    with pytest.raises(ValueError, match="Unknown params"):
        dctl._render_template("identity", {"NOPE": "x"})
    with pytest.raises(ValueError, match="Unknown params"):
        dctl._render_template("gamut_clip", {"UI_PARAMS": "x"})


def test_render_output_path_goes_through_confine(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(dctl, "confine_output_path", lambda p: seen.append(p) or p)
    out = call(
        dctl.cutmaster_render_dctl_template, "identity", None, str(tmp_path / "o" / "a.dctl")
    )
    assert out["written"] and seen == [str(tmp_path / "o" / "a.dctl")]


# R-033 install / R-034 read ------------------------------------------------------


def test_install_refuses_overwrite_then_replaces_with_lifecycle(dctl_dir, tmp_path):
    src = src_file(tmp_path, "My.dctl")
    out = call(dctl.cutmaster_install_dctl, str(src), subfolder="Custom")
    assert (
        out["installed"]
        and out["lifecycle"] == "refresh_lut_list"
        and out["lut_list_refreshed"] is True
    )
    with pytest.raises(WriteNotApplied, match="overwrite"):
        dctl.cutmaster_install_dctl.__wrapped__(str(src), subfolder="Custom")
    src.write_text(DCTL_OK + "// v2\n")
    out = call(dctl.cutmaster_install_dctl, str(src), subfolder="Custom", overwrite=True)
    assert out["overwritten"] and out["lifecycle"] == "reset_in_inspector"
    assert "v2" in (dctl_dir / "Custom" / "My.dctl").read_text()


def test_install_without_refresh_does_not_call_it(dctl_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(dctl, "_refresh_lut_list", lambda: pytest.fail("refreshed"))
    out = call(dctl.cutmaster_install_dctl, str(src_file(tmp_path, "a.dctl")), refresh=False)
    assert out["lut_list_refreshed"] is None


def test_dctl_install_is_not_gated_by_the_code_switch(dctl_dir, tmp_path, monkeypatch):
    monkeypatch.setenv(scripting.CODE_EXEC_ENV, "1")
    assert call(dctl.cutmaster_install_dctl, str(src_file(tmp_path, "a.dctl")))["installed"]


def test_read_dctl_cannot_escape(dctl_dir, tmp_path):
    outside = src_file(tmp_path, "other.dctl", "SECRET")
    for name in (str(outside), "../other", "/etc/passwd.dctl", "sub/../../other"):
        with pytest.raises((InvalidAddress, AddressNotFound)):
            dctl.cutmaster_read_dctl.__wrapped__(name)
    (dctl_dir / "in.dctl").write_text("INSIDE")
    assert dctl.cutmaster_read_dctl("in") == "INSIDE"


def test_symlink_inside_dir_pointing_out_is_not_readable(dctl_dir, tmp_path):
    outside = src_file(tmp_path, "secret.dctl", "SECRET")
    os.symlink(outside, dctl_dir / "link.dctl")
    with pytest.raises(AddressNotFound):
        dctl.cutmaster_read_dctl.__wrapped__("link")


# R-035 platform dirs ------------------------------------------------------------


def test_windows_dirs_have_support(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("APPDATA", "C:/Users/user/AppData/Roaming")
    monkeypatch.delenv("CUTMASTER_DCTL_DIR", raising=False)
    monkeypatch.delenv("CUTMASTER_FUSE_DIR", raising=False)
    assert dctl._user_dctl_dir().parts[-3:] == ("DaVinci Resolve", "Support", "LUT")
    assert fuse_plugins._user_fuse_dir().parts[-3:] == ("Support", "Fusion", "Fuses")


def test_macos_dirs_unchanged(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.delenv("CUTMASTER_DCTL_DIR", raising=False)
    monkeypatch.delenv("CUTMASTER_FUSE_DIR", raising=False)
    assert str(dctl._user_dctl_dir()).endswith(
        "Application Support/Blackmagic Design/DaVinci Resolve/LUT"
    )
    assert str(fuse_plugins._user_fuse_dir()).endswith("DaVinci Resolve/Fusion/Fuses")


# R-031 apply -----------------------------------------------------------------


class FakeGraph:
    """Accepts only master-relative LUT paths, like Resolve."""

    def __init__(self, nodes=3):
        self.nodes, self.lut = nodes, {}

    def GetNumNodes(self):
        return self.nodes

    def SetLUT(self, i, form):
        if form.startswith("MCP/"):
            self.lut[i] = form
            return True
        return False

    def GetLUT(self, i):
        return self.lut.get(i, "")


class FakeLutProject:
    def RefreshLUTList(self):
        return True


@pytest.fixture
def apply_env(monkeypatch, dctl_dir, tmp_path):
    master = tmp_path / "MASTER"
    master.mkdir()
    monkeypatch.setattr(lut_registry, "master_lut_dir", lambda: master)
    item = FakeFusionItem("item1", "Clip")
    project, _ = project_with(item)
    graph = FakeGraph()
    monkeypatch.setattr(dctl, "_boilerplate", lambda: (None, FakeLutProject(), None))
    monkeypatch.setattr(dctl, "locate_item", lambda *a, **k: item)
    monkeypatch.setattr(dctl, "resolve_graph", lambda *a, **k: graph)
    return type("E", (), {"master": master, "graph": graph, "dctl_dir": dctl_dir})


def test_apply_stages_into_master_and_reads_back(apply_env):
    (apply_env.dctl_dir / "identity.dctl").write_text(DCTL_OK)
    out = call(dctl.cutmaster_apply_dctl_to_node, 1, "identity")
    assert out["verified"] is True and out["set_form"] == "MCP/identity.dctl"
    assert (apply_env.master / "MCP" / "identity.dctl").is_file()
    assert apply_env.graph.GetLUT(1) == "MCP/identity.dctl"
    assert "defaults" in out["note"]


class _CheckingResolve:
    """``ValidateDCTL`` the way 21.2.1.7 answers: None when valid, else the error text."""

    def __init__(self, answer=None):
        self.answer, self.seen = answer, []

    def ValidateDCTL(self, source):
        self.seen.append(source)
        return self.answer


def _with_resolve(monkeypatch, resolve):
    monkeypatch.setattr(dctl, "_boilerplate", lambda: (resolve, FakeLutProject(), None))


def test_apply_refuses_a_dctl_resolve_cannot_compile(apply_env, monkeypatch):
    # Measured 21.2.1.7: SetLUT accepts it and the Color page then opens a blocking
    # "Error Processing DaVinci CTL" dialog, so it must never reach SetLUT.
    (apply_env.dctl_dir / "bad.dctl").write_text("not a dctl")
    resolve = _CheckingResolve("DCTL Error: main DCTL function's return value must be float3\n")
    _with_resolve(monkeypatch, resolve)
    with pytest.raises(TrapRefused) as exc:
        dctl.cutmaster_apply_dctl_to_node.__wrapped__(1, "bad")
    assert "return value must be float3" in str(exc.value)
    assert exc.value.symbol == "Graph.SetLUT(DCTL compile error)"
    assert apply_env.graph.GetLUT(1) == "" and not (apply_env.master / "MCP").exists()
    assert resolve.seen == ["not a dctl"]


def test_apply_validate_false_skips_the_native_check(apply_env, monkeypatch):
    (apply_env.dctl_dir / "oneline.dctl").write_text(DCTL_OK)
    resolve = _CheckingResolve("main DCTL function does not have return value")
    _with_resolve(monkeypatch, resolve)
    assert call(dctl.cutmaster_apply_dctl_to_node, 1, "oneline", validate=False)["verified"]
    assert resolve.seen == []


def test_apply_accepts_a_dctl_resolve_compiles_and_skips_encrypted_files(apply_env, monkeypatch):
    (apply_env.dctl_dir / "fine.dctl").write_text(DCTL_OK)
    (apply_env.dctl_dir / "locked.dctle").write_bytes(b"\x00\x01")
    resolve = _CheckingResolve(None)
    _with_resolve(monkeypatch, resolve)
    assert call(dctl.cutmaster_apply_dctl_to_node, 1, "fine")["verified"]
    assert resolve.seen == [DCTL_OK]
    resolve.answer = "would fail if asked"
    assert call(dctl.cutmaster_apply_dctl_to_node, 1, "locked.dctle")["verified"]
    assert resolve.seen == [DCTL_OK]  # a .dctle is never read


def test_apply_unwritable_master_names_the_cause(apply_env):
    (apply_env.dctl_dir / "identity.dctl").write_text(DCTL_OK)
    apply_env.master.chmod(0o500)
    try:
        if os.access(apply_env.master, os.W_OK):
            pytest.skip("running as a user that ignores directory permissions")
        with pytest.raises(WriteNotApplied) as exc:
            dctl.cutmaster_apply_dctl_to_node.__wrapped__(1, "identity")
        assert "cp " in str(exc.value)
    finally:
        apply_env.master.chmod(0o700)


def test_apply_ambiguous_name_lists_candidates(apply_env):
    for sub in ("A", "B"):
        (apply_env.dctl_dir / sub).mkdir()
        (apply_env.dctl_dir / sub / "same.dctl").write_text(DCTL_OK)
    with pytest.raises(AmbiguousAddress) as exc:
        dctl.cutmaster_apply_dctl_to_node.__wrapped__(1, "same")
    assert len(exc.value.candidates) == 2
    out = call(dctl.cutmaster_apply_dctl_to_node, 1, "A/same")
    assert out["verified"]


def test_apply_missing_dctl(apply_env):
    with pytest.raises(AddressNotFound):
        dctl.cutmaster_apply_dctl_to_node.__wrapped__(1, "nope")


# R-045 path confinement -------------------------------------------------------


def test_name_and_subfolder_traversal_refused(dctl_dir):
    root = dctl_dir
    for bad in ("../x", "a/b", "a\\b", ".hidden", "", " x", "x:y"):
        with pytest.raises(InvalidAddress):
            _plugin_paths.user_target(root, bad, ".dctl")
    for bad_sub in ("../up", "/abs", "a/../../b", "C:/x"):
        with pytest.raises(InvalidAddress):
            _plugin_paths.user_target(root, "ok", ".dctl", bad_sub)
    assert _plugin_paths.user_target(root, "Blur Merge", ".fuse").name == "Blur Merge.fuse"


def test_sibling_prefix_directory_is_not_inside(tmp_path):
    root = tmp_path / "LUT"
    root.mkdir()
    (tmp_path / "LUT2").mkdir()
    os.symlink(tmp_path / "LUT2", root / "evil")
    with pytest.raises(InvalidAddress, match="outside"):
        _plugin_paths.user_target(root, "x", ".dctl", "evil")


def test_source_policy_warn_allows_and_enforce_refuses(tmp_path, monkeypatch, caplog):
    outside = tmp_path / "x.dctl"
    outside.write_text(DCTL_OK)
    monkeypatch.setenv("CUTMASTER_OUTPUT_DIR", str(tmp_path / "elsewhere"))
    monkeypatch.setattr(
        "cutmaster_ai.utils.paths.default_output_roots", lambda: [str(tmp_path / "roots")]
    )
    monkeypatch.setenv("CUTMASTER_OUTPUT_POLICY", "warn")
    assert _plugin_paths.confine_source(str(outside), ".dctl") == outside
    monkeypatch.setenv("CUTMASTER_OUTPUT_POLICY", "enforce")
    with pytest.raises(OutputPathRefused):
        _plugin_paths.confine_source(str(outside), ".dctl")


def test_symlinked_source_refused_when_enforcing(tmp_path, monkeypatch):
    real = tmp_path / "real.dctl"
    real.write_text(DCTL_OK)
    link = tmp_path / "link.dctl"
    os.symlink(real, link)
    monkeypatch.setenv("CUTMASTER_OUTPUT_POLICY", "enforce")
    monkeypatch.setattr("cutmaster_ai.utils.paths.default_output_roots", lambda: [str(tmp_path)])
    with pytest.raises(OutputPathRefused, match="symlink"):
        _plugin_paths.confine_source(str(link), ".dctl")


def test_source_suffix_and_missing(tmp_path):
    bad = src_file(tmp_path, "a.txt")
    with pytest.raises(InvalidAddress, match="not a .dctl"):
        _plugin_paths.confine_source(str(bad), ".dctl")
    with pytest.raises(InvalidAddress, match="not found"):
        _plugin_paths.confine_source(str(tmp_path / "gone.dctl"), ".dctl")


# Fuse ---------------------------------------------------------------------------

FUSE_OK = (
    'FuRegisterClass("T", CT_Tool, { REGS_Name = "T" })\n'
    "function Create() end\nfunction Process(req) end\n"
)


def test_fuse_install_overwrite_lifecycle_and_spaces(fuse_dir, tmp_path):
    src = src_file(tmp_path, "Blur Merge.fuse", FUSE_OK)
    out = call(fuse_plugins.cutmaster_install_fuse, str(src))
    assert out["lifecycle"] == "restart_resolve" and (fuse_dir / "Blur Merge.fuse").is_file()
    assert out["tool_id"] == "Fuse.T"  # measured 21.2.1.7: AddTool needs the Fuse. prefix
    with pytest.raises(WriteNotApplied, match="overwrite"):
        fuse_plugins.cutmaster_install_fuse.__wrapped__(str(src))
    out = call(fuse_plugins.cutmaster_install_fuse, str(src), overwrite=True)
    assert out["lifecycle"] == "reload_in_inspector"
    rem = call(fuse_plugins.cutmaster_remove_fuse, "Blur Merge")
    assert rem["removed"] and rem["lifecycle"] == "restart_resolve"


def test_fuse_hidden_name_refused(fuse_dir, tmp_path):
    src = src_file(tmp_path, ".hidden.fuse", FUSE_OK)
    with pytest.raises(InvalidAddress):
        fuse_plugins.cutmaster_install_fuse.__wrapped__(str(src))
    good = src_file(tmp_path, "g.fuse", FUSE_OK)
    with pytest.raises(InvalidAddress):
        fuse_plugins.cutmaster_install_fuse.__wrapped__(str(good), name=".dot")
    with pytest.raises(InvalidAddress):
        fuse_plugins.cutmaster_install_fuse.__wrapped__(str(good), name="../escape")


def test_fuse_tool_id_is_prefixed_and_a_view_lut_has_none():
    assert (
        fuse_plugins._fuse_tool_id('-- x\nFuRegisterClass("Mine", CT_SourceTool, {})')
        == "Fuse.Mine"
    )
    assert fuse_plugins._fuse_tool_id("FuRegisterClass('Mine', CT_ViewLUTPlugin, {})") is None
    assert fuse_plugins._fuse_tool_id("-- no registration") is None


def test_fuse_install_refused_when_code_execution_disabled(fuse_dir, tmp_path, monkeypatch):
    monkeypatch.setenv(scripting.CODE_EXEC_ENV, "1")
    src = src_file(tmp_path, "g.fuse", FUSE_OK)
    with pytest.raises(scripting.CodeExecutionDisabled):
        fuse_plugins.cutmaster_install_fuse.__wrapped__(str(src))
    assert list(fuse_dir.iterdir()) == []


def test_fuse_read_absolute_refused(fuse_dir, tmp_path):
    outside = src_file(tmp_path, "other.fuse", "SECRET")
    for name in (str(outside), "../other", "/etc/x.fuse"):
        with pytest.raises((InvalidAddress, AddressNotFound)):
            fuse_plugins.cutmaster_read_fuse.__wrapped__(name)
    (fuse_dir / "in.fuse").write_text("INSIDE")
    assert fuse_plugins.cutmaster_read_fuse("in") == "INSIDE"


def test_refresh_docstring_does_not_promise_hot_load():
    assert "hot-loads" not in fuse_plugins.__doc__
    assert "restart" in fuse_plugins.cutmaster_refresh_fuses.__doc__.lower()


# R-041 lint -----------------------------------------------------------------------


def test_create_only_in_a_comment_fails():
    src = 'FuRegisterClass("T", CT_Tool, {})\n-- function Create() end\nfunction Process(req) end\n'
    valid, issues = fuse_plugins._validate_lua(src)
    assert not valid and any("Create" in i for i in issues)


def test_braces_in_strings_and_comments_ignored():
    src = FUSE_OK + 'local s = "}}}"\n-- { { {\n--[[ { ]]\nlocal t = [[ } ]]\n'
    assert fuse_plugins._validate_lua(src)[0] is True


@pytest.mark.parametrize(
    "call_text, needle",
    [
        ("loadstring('x')()", "loadstring"),
        ("load('x')", "load("),
        ("os.remove('x')", "os.remove"),
        ("os.rename('a','b')", "os.rename"),
        ("package.loadlib('x','y')", "package.loadlib"),
        ("os['exec' .. 'ute']('ls')", "os[...]"),
        ("os.execute('ls')", "os.execute"),
        ("dofile('x')", "dofile"),
    ],
)
def test_flagged_calls(call_text, needle):
    valid, issues = fuse_plugins._validate_lua(FUSE_OK + call_text + "\n")
    assert not valid and any(needle.split("(")[0] in i for i in issues)


def test_flagged_word_in_comment_or_identifier_is_not_flagged():
    src = (
        FUSE_OK
        + "-- os.execute is banned\nlocal download = 1\nself:preload(2)\nlocal s = 'dofile('\n"
    )
    assert fuse_plugins._validate_lua(src)[0] is True


def test_lua_52_syntax_rejected():
    assert not fuse_plugins._validate_lua(FUSE_OK + "goto done\n::done::\n")[0]


# R-042 template injection ---------------------------------------------------------

FUSE_PARAMS = {
    "NAME": 'My "Fuse"',
    "CLASS_ID": "MyFuse",
    "CATEGORY": "Custom",
    "DESCRIPTION": 'say "hi" ]] \\ and\nnewline {{NAME}}',
}


def test_description_with_quotes_brackets_and_placeholder_renders_valid_lua():
    out = call(fuse_plugins.cutmaster_render_fuse_template, "pass_through", FUSE_PARAMS)
    assert out["valid"] is True, out["issues"]
    assert 'REGS_Name        = "My \\"Fuse\\""' in out["source"]
    assert "{{NAME}}" in out["source"]  # a value is not substituted a second time
    assert 'say \\"hi\\" ]] \\\\ and\\nnewline' in out["source"]


def test_class_id_and_numbers_validated():
    for bad in ("a b", "1x", "Fuse.X", 'a"b', ""):
        with pytest.raises(InvalidAddress):
            fuse_plugins._render_template("pass_through", {**FUSE_PARAMS, "CLASS_ID": bad})
    full = {
        **FUSE_PARAMS,
        "SLIDER_LABEL": "Amt",
        "SLIDER_MIN": "0",
        "SLIDER_MAX": "2",
        "SLIDER_DEFAULT": "1",
    }
    assert "INP_MaxScale = 2.0" in fuse_plugins._render_template("single_input_image_op", full)
    for bad in ("abc", "nan", "inf", "1);os.execute('x'"):
        with pytest.raises(InvalidAddress):
            fuse_plugins._render_template("single_input_image_op", {**full, "SLIDER_MAX": bad})


def test_unknown_param_refused():
    with pytest.raises(ValueError, match="Unknown params"):
        fuse_plugins._render_template("pass_through", {**FUSE_PARAMS, "EXTRA": "x"})


def test_fuse_render_output_path_goes_through_confine(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(fuse_plugins, "confine_output_path", lambda p: seen.append(p) or p)
    out = call(
        fuse_plugins.cutmaster_render_fuse_template,
        "pass_through",
        FUSE_PARAMS,
        str(tmp_path / "a.fuse"),
    )
    assert out["written"] and seen
