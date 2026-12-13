"""L5-P-026..P-034: Fuse syntax check, marker, and the seven new templates (offline)."""

from __future__ import annotations

import json
import re

import pytest

from cutmaster_ai.errors import InvalidAddress, WriteNotApplied
from cutmaster_ai.tools import fuse_plugins, scripting
from cutmaster_ai.tools.fuse_plugins import check_lua_syntax as REAL_CHECK
from cutmaster_ai.utils.proc import ProcResult

FUSE_OK = (
    'FuRegisterClass("T", CT_Tool, { REGS_Name = "T" })\n'
    "function Create() end\nfunction Process(req) end\n"
)
NO_CHECKER = {"checker": "unavailable", "tool": None, "ok": None, "error": None, "line": None}

NEW_TEMPLATES = [
    "color_matrix",
    "per_pixel",
    "channel_op",
    "transform",
    "text_overlay",
    "source_generator",
    "view_lut",
]


def call(fn, *a, **k):
    return json.loads(fn(*a, **k))


@pytest.fixture(autouse=True)
def _no_checker(monkeypatch):
    monkeypatch.setattr(fuse_plugins, "check_lua_syntax", lambda s, timeout=15.0: dict(NO_CHECKER))
    monkeypatch.delenv(scripting.CODE_EXEC_ENV, raising=False)


@pytest.fixture
def fuse_dir(monkeypatch, tmp_path):
    d = tmp_path / "Fuses"
    d.mkdir()
    monkeypatch.setenv("CUTMASTER_FUSE_DIR", str(d))
    monkeypatch.setattr(fuse_plugins, "_system_fuse_dir", lambda: tmp_path / "SYSTEM")
    return d


# P-026 syntax check ---------------------------------------------------------------------------


@pytest.fixture
def checker(monkeypatch):
    """The real ``check_lua_syntax`` with ``safe_run`` and the tool lookups replaced."""
    state = {"runs": [], "fuscript": "/fake/fuscript", "tools": {}, "reply": None}

    def fake_run(cmd, timeout=None, env=None, cwd=None):
        state["runs"].append(list(cmd))
        return state["reply"](cmd, env)

    monkeypatch.setattr(fuse_plugins, "safe_run", fake_run)
    monkeypatch.setattr(fuse_plugins, "_fuscript_path", lambda: state["fuscript"])
    monkeypatch.setattr(fuse_plugins, "find_tool", lambda n: state["tools"].get(n))
    return REAL_CHECK, state


def _token(env):
    return env["CUTMASTER_LUA_TOKEN"]


def test_fuscript_ok(checker):
    check, st = checker
    st["reply"] = lambda cmd, env: ProcResult(
        cmd, 0, stdout=f"DaVinci Resolve Script Interpreter\n\n{_token(env)}:ok\n"
    )
    out = check(FUSE_OK)
    assert out["checker"] == "fuscript" and out["ok"] is True
    assert st["runs"][0][:3] == ["/fake/fuscript", "-l", "lua"]


def test_fuscript_error_reports_line_and_hides_the_temp_path(checker):
    check, st = checker
    st["reply"] = lambda cmd, env: ProcResult(
        cmd,
        0,
        stdout=f"{_token(env)}:error:...ch/tmp/cutmaster-fuse-x/source.lua:2: unexpected symbol near 'end'\n",
    )
    out = check("x")
    assert out["ok"] is False and out["line"] == 2
    assert out["error"] == "line 2: unexpected symbol near 'end'"


def test_no_completion_token_falls_through_to_luac(checker):
    check, st = checker
    st["tools"] = {"luac5.1": "/fake/luac5.1"}

    def reply(cmd, env):
        if cmd[0] == "/fake/fuscript":
            return ProcResult(cmd, 0, stdout="banner only\n")  # fuscript died before the wrapper
        return ProcResult(cmd, 1, stderr="luac5.1: /t/source.lua:3: '=' expected near 'x'\n")

    st["reply"] = reply
    out = check("x")
    assert (out["checker"], out["tool"], out["ok"], out["line"]) == ("luac", "luac5.1", False, 3)
    assert out["error"] == "line 3: '=' expected near 'x'"
    assert st["runs"][1][:2] == ["/fake/luac5.1", "-p"]


def test_luac_ok_and_unavailable(checker):
    check, st = checker
    st["fuscript"] = None
    st["tools"] = {"luac": "/fake/luac"}
    st["reply"] = lambda cmd, env: ProcResult(cmd, 0)
    assert check("x")["checker"] == "luac"
    st["tools"] = {}
    out = check("x")
    assert (out["checker"], out["ok"]) == ("unavailable", None)


def test_validate_source_reports_syntax_and_a_syntax_error_is_invalid(monkeypatch):
    bad = {
        "checker": "fuscript",
        "tool": "fuscript",
        "ok": False,
        "error": "line 2: boom",
        "line": 2,
    }
    monkeypatch.setattr(fuse_plugins, "check_lua_syntax", lambda s, timeout=15.0: bad)
    out = call(fuse_plugins.cutmaster_validate_fuse_source, FUSE_OK)
    assert out["valid"] is False and "syntax error: line 2: boom" in out["issues"]
    assert out["syntax"]["checker"] == "fuscript"


def test_validate_source_passes_without_a_checker():
    out = call(fuse_plugins.cutmaster_validate_fuse_source, FUSE_OK)
    assert out["valid"] is True and out["syntax"]["checker"] == "unavailable"


def test_view_lut_lint_wants_shade_functions_and_balanced_glsl():
    ok = fuse_plugins._render_template("view_lut", {"NAME": "V", "CLASS_ID": "CT_V"})
    assert fuse_plugins._validate_lua(ok)[0] is True
    no_shader = ok.replace("void ShadePixel", "void Other")
    valid, issues = fuse_plugins._validate_lua(no_shader)
    assert not valid and any("ShadePixel" in i for i in issues)
    unbalanced = ok.replace("f.Color.rgb = sign", "{ f.Color.rgb = sign")
    assert any(
        "unbalanced braces in the ShadePixel" in i
        for i in fuse_plugins._validate_lua(unbalanced)[1]
    )
    assert not fuse_plugins._validate_lua(ok.replace("function SetupParams", "function Other"))[0]


# P-027 marker ---------------------------------------------------------------------------------


def test_marker_stamped_on_install_listed_and_not_doubled(fuse_dir, tmp_path):
    (tmp_path / "a.fuse").write_text(FUSE_OK)
    (tmp_path / "b.fuse").write_text(FUSE_OK)
    out = call(fuse_plugins.cutmaster_install_fuse, str(tmp_path / "a.fuse"))
    assert out["managed"] is True and out["syntax"]["checker"] == "unavailable"
    text = (fuse_dir / "a.fuse").read_text()
    assert text.startswith("-- @cutmaster-fuse\n") and text.endswith(FUSE_OK)
    # a file that already carries the marker is not stamped again
    call(fuse_plugins.cutmaster_install_fuse, str(fuse_dir / "a.fuse"), name="a2")
    assert (fuse_dir / "a2.fuse").read_text().count("@cutmaster-fuse") == 1
    (fuse_dir / "hand.fuse").write_text(FUSE_OK)
    allfiles = call(fuse_plugins.cutmaster_list_fuses)["user"]
    assert {e["name"]: e["managed"] for e in allfiles} == {
        "a.fuse": True,
        "a2.fuse": True,
        "hand.fuse": False,
    }
    only = call(fuse_plugins.cutmaster_list_fuses, managed_only=True)["user"]
    assert [e["name"] for e in only] == ["a.fuse", "a2.fuse"]


def test_marker_beyond_512_bytes_does_not_count():
    assert fuse_plugins.has_marker("-- @cutmaster-fuse\n" + FUSE_OK)
    assert not fuse_plugins.has_marker("-- " + "x" * 600 + " @cutmaster-fuse\n")


def test_remove_require_marker_refuses_a_hand_made_fuse(fuse_dir):
    (fuse_dir / "hand.fuse").write_text(FUSE_OK)
    (fuse_dir / "ours.fuse").write_text("-- @cutmaster-fuse\n" + FUSE_OK)
    with pytest.raises(WriteNotApplied, match="marker"):
        fuse_plugins.cutmaster_remove_fuse.__wrapped__("hand", require_marker=True)
    assert (fuse_dir / "hand.fuse").exists()
    assert call(fuse_plugins.cutmaster_remove_fuse, "ours", require_marker=True)["removed"]
    assert call(fuse_plugins.cutmaster_remove_fuse, "hand")["removed"]  # default unchanged


def test_render_with_output_path_carries_the_marker(tmp_path):
    out = call(
        fuse_plugins.cutmaster_render_fuse_template,
        "transform",
        {"NAME": "X", "CLASS_ID": "CM_X"},
        str(tmp_path / "x.fuse"),
    )
    assert out["written"] and fuse_plugins.has_marker((tmp_path / "x.fuse").read_bytes())
    assert out["source"].startswith("-- @cutmaster-fuse template=transform\n")


# P-028..P-034 templates -----------------------------------------------------------------------


@pytest.mark.parametrize("tid", NEW_TEMPLATES)
def test_every_new_template_renders_with_name_and_class_id_alone(tid):
    out = call(
        fuse_plugins.cutmaster_render_fuse_template, tid, {"NAME": 'My "T"', "CLASS_ID": "CM_T"}
    )
    assert out["valid"] is True, out["issues"]
    assert not re.search(r"\{\{[A-Z_]+\}\}", out["source"]), "an unsubstituted token is left"
    assert 'My \\"T\\"' in out["source"]
    assert "MIT" in out["source"]  # the upstream notice stays in the file


def test_templates_are_listed_with_optional_defaults_and_choices():
    t = call(fuse_plugins.cutmaster_list_fuse_templates)["templates"]
    assert set(NEW_TEMPLATES) <= set(t) and len(t) == 11
    assert t["channel_op"]["optional"]["OPERATION"] == "Copy"
    assert "Duplicate" in t["transform"]["choices"]["EDGE_MODE"]
    assert t["pass_through"]["params"] == ["NAME", "CLASS_ID", "CATEGORY", "DESCRIPTION"]


def test_missing_required_and_unknown_params():
    with pytest.raises(ValueError, match="Missing"):
        fuse_plugins._render_template("transform", {"NAME": "X"})
    with pytest.raises(ValueError, match="Unknown"):
        fuse_plugins._render_template("transform", {"NAME": "X", "CLASS_ID": "X", "SIZE": 1})
    with pytest.raises(InvalidAddress):
        fuse_plugins._render_template("transform", {"NAME": "X", "CLASS_ID": "a.b"})


def test_color_matrix_ops():
    src = fuse_plugins._render_template(
        "color_matrix", {"NAME": "C", "CLASS_ID": "C", "OPS": ["gain", "Invert"]}
    )
    assert "InGain" in src and "InInvert" in src and "InSat" not in src
    assert (
        fuse_plugins._render_template(
            "color_matrix", {"NAME": "C", "CLASS_ID": "C", "OPS": "brightness, contrast"}
        ).count("SliderControl")
        == 2
    )
    for bad in (["nope"], [], ["gain", "gain"], 5):
        with pytest.raises(InvalidAddress):
            fuse_plugins._render_template(
                "color_matrix", {"NAME": "C", "CLASS_ID": "C", "OPS": bad}
            )


@pytest.mark.parametrize(
    "expr", ["r * amount", "v * amount + 0.1", "math.max(v, v2) ^ 2", "(r + g + b) / 3", "x % 2"]
)
def test_per_pixel_accepts_arithmetic(expr):
    src = fuse_plugins._render_template(
        "per_pixel", {"NAME": "P", "CLASS_ID": "P", "EXPRESSION": expr, "INPUTS": 2}
    )
    assert f"p1.R = {expr}" in src and "InImage2" in src and "img1, img2, pixel_op" in src


@pytest.mark.parametrize(
    "expr",
    [
        'os.execute("x")',
        "os.exit()",
        "v; os.exit()",
        'v .. "x"',
        "v --x",
        "load('x')()",
        "math.randomseed(1)",
        "{v}",
        "v[1]",
        "v and r",
        "",
        "x" * 301,
    ],
)
def test_per_pixel_rejects_anything_but_arithmetic(expr):
    with pytest.raises(InvalidAddress):
        fuse_plugins._render_template(
            "per_pixel", {"NAME": "P", "CLASS_ID": "P", "EXPRESSION": expr}
        )


def test_per_pixel_custom_expression_is_code_writing(monkeypatch):
    fuse_plugins._render_template("per_pixel", {"NAME": "P", "CLASS_ID": "P"})  # default is fine
    monkeypatch.setenv(scripting.CODE_EXEC_ENV, "1")
    fuse_plugins._render_template("per_pixel", {"NAME": "P", "CLASS_ID": "P"})
    with pytest.raises(scripting.CodeExecutionDisabled):
        fuse_plugins._render_template(
            "per_pixel", {"NAME": "P", "CLASS_ID": "P", "EXPRESSION": "v"}
        )


def test_per_pixel_options():
    one = fuse_plugins._render_template(
        "per_pixel", {"NAME": "P", "CLASS_ID": "P", "AMOUNT": False, "EXPRESSION": "v * amount"}
    )
    assert "InAmount" not in one and "local amount = 1" in one and "InImage2" not in one
    with pytest.raises(InvalidAddress):
        fuse_plugins._render_template("per_pixel", {"NAME": "P", "CLASS_ID": "P", "INPUTS": 3})


def test_enum_params_are_checked_and_case_folded():
    src = fuse_plugins._render_template(
        "channel_op", {"NAME": "C", "CLASS_ID": "C", "OPERATION": "multiply"}
    )
    assert "INP_Default = 3," in src
    src = fuse_plugins._render_template(
        "transform", {"NAME": "T", "CLASS_ID": "T", "EDGE_MODE": "wrap"}
    )
    assert 'XF_EdgeMode = "Wrap"' in src
    src = fuse_plugins._render_template(
        "text_overlay", {"NAME": "T", "CLASS_ID": "T", "JUSTIFY": "RIGHT"}
    )
    assert "INP_Default = 2," in src
    for tid, key in (
        ("channel_op", "OPERATION"),
        ("transform", "EDGE_MODE"),
        ("source_generator", "KIND"),
    ):
        with pytest.raises(InvalidAddress):
            fuse_plugins._render_template(tid, {"NAME": "T", "CLASS_ID": "T", key: "nope"})


def test_text_overlay_default_text_is_escaped():
    src = fuse_plugins._render_template(
        "text_overlay", {"NAME": "T", "CLASS_ID": "T", "DEFAULT_TEXT": 'a "q"\nb \\ ]]'}
    )
    assert 'INPS_DefaultText = "a \\"q\\"\\nb \\\\ ]]"' in src


@pytest.mark.parametrize("kind", ["noise", "gradient", "checkerboard", "solid"])
def test_source_generator_kinds(kind):
    src = fuse_plugins._render_template(
        "source_generator", {"NAME": "G", "CLASS_ID": "G", "KIND": kind}
    )
    assert ("InColorR" in src) == (kind == "solid")
    assert "REG_Source_SizeCtrls" in src and 'AddInput("Input"' not in src


def test_view_lut_params_and_shader():
    params = [
        {"name": "Gamma", "type": "float", "default": 2.2, "min": 0.1, "max": 4},
        {"name": "Shift", "type": "vec2"},
        {"name": "Tint", "type": "vec3_rgb"},
        {"name": "Mix", "type": "vec4_rgba"},
    ]
    src = fuse_plugins._render_template(
        "view_lut",
        {"NAME": "V", "CLASS_ID": "V", "PARAMS": params, "SHADER": "    f.Color.rgb *= Tint;"},
    )
    assert "vsnode:Set(1, InGamma:GetValue(req).Value)" in src
    assert "vsnode:Set(2, p_Shift.X, p_Shift.Y)" in src
    assert "vsnode:Set(3, InTintRed:GetValue(req).Value" in src and "InMixAlpha" in src
    assert "float Gamma\nvec2 Shift\nvec3 Tint\nvec4 Mix" in src
    assert "f.Color.rgb *= Tint;" in src and fuse_plugins._validate_lua(src)[0] is True
    for bad in (
        [{"name": "bad name"}],
        [{"name": "A"}, {"name": "A"}],
        [{"name": "A", "type": "mat4"}],
        [],
        [{"name": "A", "default": "x"}],
    ):
        with pytest.raises(InvalidAddress):
            fuse_plugins._render_template("view_lut", {"NAME": "V", "CLASS_ID": "V", "PARAMS": bad})
    with pytest.raises(InvalidAddress):
        fuse_plugins._render_template(
            "view_lut", {"NAME": "V", "CLASS_ID": "V", "SHADER": "x ]] y"}
        )


def test_every_template_has_the_class_id_registered_once():
    for tid in NEW_TEMPLATES:
        src = fuse_plugins._render_template(tid, {"NAME": "N", "CLASS_ID": "CM_Q"})
        assert len(re.findall(r'FuRegisterClass\("CM_Q"', src)) == 1


@pytest.mark.live
@pytest.mark.parametrize("tid", NEW_TEMPLATES)
def test_live_fuscript_parses_every_new_template(tid, monkeypatch):
    """Needs Resolve's ``fuscript`` (no Resolve connection): CUTMASTER_LIVE=1."""
    monkeypatch.undo()
    out = call(
        fuse_plugins.cutmaster_render_fuse_template, tid, {"NAME": "N", "CLASS_ID": "CM_Live"}
    )
    assert out["syntax"]["checker"] in ("fuscript", "luac") and out["syntax"]["ok"] is True


# Live render (Resolve 21.2.1.7): which template idioms really render ---------------------------


def _template_text(name):
    return (fuse_plugins._TEMPLATE_DIR / f"{name}.fuse").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "name", ["pass_through", "single_input_image_op", "dual_input_blend", "time_modulator"]
)
def test_the_four_basic_templates_use_global_inputs_and_multiprocesspixels(name):
    # Measured: `self.Input:GetValue(req)` in Process fails ("bad argument #5 to 'ffi_op_getvalue'")
    # and the tool renders black; globals returned by AddInput/AddOutput work, and so does
    # MultiProcessPixels with named parameters (Image:ProcessPixels with a closure does not).
    text = _template_text(name)
    assert not re.search(
        r"self\.(Input|Output|Background|Foreground|Amount|Blend|Frequency)\b", text
    )
    assert "InImage:GetValue(req)" in text or "InBackground:GetValue(req)" in text
    assert "OutImage:Set(req" in text
    assert ":ProcessPixels(" not in text


def test_source_generator_is_a_source_tool_so_width_and_height_exist():
    # Measured: registered as CT_Tool, `Width` is nil in Process ("attempt to perform arithmetic").
    text = _template_text("source_generator")
    assert "CT_SourceTool" in text and "CT_Tool," not in text


def test_text_overlay_falls_back_when_the_font_inputs_read_empty():
    # Measured: Font and Style read "" until a person picks one; "" gives no glyph shapes.
    text = _template_text("text_overlay")
    assert 'font == ""' in text and 'style == ""' in text
