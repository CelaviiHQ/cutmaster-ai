"""L0-F-004/F-005/F-006: typed failures, MCP errors, capability test, build ordering."""

import asyncio

import pytest
from fastmcp import Client, FastMCP

from cutmaster_ai import errors
from cutmaster_ai.errors import (
    CATEGORIES,
    ResolveError,
    ResolveVersionTooOld,
    api_has,
    compare_builds,
    parse_build,
    safe_resolve_call,
)

ALL_CLASSES = [
    c
    for c in vars(errors).values()
    if isinstance(c, type) and issubclass(c, ResolveError) and c is not ResolveError
]


def test_every_class_has_unique_code_and_valid_category():
    codes = [c.code for c in ALL_CLASSES]
    assert len(codes) == len(set(codes)), "duplicate codes"
    assert all(c.category in CATEGORIES for c in ALL_CLASSES)
    assert len(ALL_CLASSES) >= 24


def test_retryable_only_for_busy():
    for c in ALL_CLASSES:
        if c.category in ("not_connected", "unsupported", "refused"):
            assert c.retryable is False, c
    retryable = {c.__name__ for c in ALL_CLASSES if c.retryable}
    assert retryable == {"ResolveBusy", "PlaybackActive", "ResolveLaunchStalled"}
    assert all(c.category == "busy" for c in ALL_CLASSES if c.retryable)


def test_new_classes_exist_and_carry_data():
    e = errors.AddressNotFound("x", unresolved=["a"])
    assert e.unresolved == ["a"]
    assert errors.AmbiguousAddress("x", candidates=["1", "2"]).candidates == ["1", "2"]
    v = ResolveVersionTooOld("m", build="21.0", floor="21.2")
    assert (v.build, v.floor) == ("21.0", "21.2")
    assert errors.ResolveBusy("m", holder={"tool": "t"}).holder == {"tool": "t"}
    assert errors.TrapRefused("m", symbol="Timeline.X").symbol == "Timeline.X"
    assert errors.InvalidClipInfo("m", code="TRACK_LOCKED", row=2).code == "TRACK_LOCKED"


def test_boilerplate_errors_are_still_value_errors():
    # panel/route code catches ValueError from _boilerplate
    for c in (errors.ResolveNotRunning, errors.ScriptingUnavailable, errors.ProjectNotOpen):
        assert issubclass(c, ValueError)


# --- capability test --------------------------------------------------------


class Real:
    def GetName(self):
        return "x"


class Fabricating:
    """Fabricates a callable for any name, like the bridge on some builds."""

    def __getattr__(self, name):
        return lambda *a, **k: None


class FusionTool:
    def __dir__(self):
        return []  # dir() omits real methods on Fusion objects

    def GetAttrs(self):
        return {}


FusionTool.__name__ = "Tool"


def test_api_has_two_part_check():
    assert api_has(Real(), "GetName")
    assert not api_has(Real(), "Nope")
    assert not api_has(Fabricating(), "AnythingAtAll")  # callable but not in dir()
    assert not api_has(None, "GetName")
    obj = Real()
    obj.attr = 3
    assert not api_has(obj, "attr")  # not callable


def test_api_has_exempts_fusion_objects():
    assert api_has(FusionTool(), "GetAttrs")


def test_requires_method_alias_compares_build():
    with pytest.raises(ResolveVersionTooOld) as ei:
        errors._requires_method(Real(), "GetCDL", "21.2", build="21.1.2.1")
    assert "requires Resolve" in str(ei.value) and "21.1.2.1" in str(ei.value)
    assert ei.value.floor == "21.2"
    with pytest.raises(ResolveVersionTooOld) as ei:
        errors._requires_method(Real(), "GetCDL", "21.2", build="21.2.1.7")
    assert "documented floor" in str(ei.value)
    errors._requires_method(Real(), "GetName", "99")  # present: no raise


def test_build_ordering_beta_below_release():
    assert compare_builds("21.0.0b.20", "21.0") < 0
    assert compare_builds("21.2.1.7", "21.2") > 0
    assert compare_builds("21.2.1.7", "21.2.1.7") == 0
    assert compare_builds("20.3.2.9", "21.0.0b.20") < 0
    assert compare_builds(None, "20.0") < 0
    assert parse_build("DaVinci Resolve Studio 21.2.1.7")[:4] == (21, 2, 1, 7)


# --- safe_resolve_call ------------------------------------------------------


def test_bare_and_called_forms():
    @safe_resolve_call
    def a():
        return "a"

    @safe_resolve_call(gate=False)
    def b():
        return "b"

    assert a() == "a" and b() == "b"


def test_legacy_strings_unchanged_by_default():
    @safe_resolve_call
    def f():
        raise errors.ResolveNotRunning("DaVinci Resolve is not running or not reachable.")

    assert f() == "Error: DaVinci Resolve is not running or not reachable."


def test_mcp_mode_raises_tool_error_with_code_and_remediation():
    from fastmcp.exceptions import ToolError

    @safe_resolve_call(mcp_errors=True)
    def f():
        raise ResolveVersionTooOld("GetCDL() missing", remediation="Update Resolve.")

    with pytest.raises(ToolError) as ei:
        f()
    lines = str(ei.value).splitlines()
    assert lines[0] == "VERSION_TOO_OLD: GetCDL() missing"
    assert lines[1] == "Update Resolve."


def test_value_error_text_passes_through_in_mcp_mode():
    from fastmcp.exceptions import ToolError

    @safe_resolve_call(mcp_errors=True)
    def f():
        raise ValueError("clean message")

    with pytest.raises(ToolError, match="^clean message$"):
        f()


def test_none_not_callable_reported_as_unsupported_on_this_build(monkeypatch):
    from fastmcp.exceptions import ToolError

    monkeypatch.setattr(errors, "_known_build", lambda: "20.3.2.9")

    @safe_resolve_call(mcp_errors=True)
    def f():
        raise TypeError("'NoneType' object is not callable")

    with pytest.raises(ToolError) as ei:
        f()
    assert str(ei.value).startswith("VERSION_TOO_OLD:")
    assert "20.3.2.9" in str(ei.value)


def test_env_switch_and_escape_hatch(monkeypatch):
    @safe_resolve_call
    def f():
        raise ResolveError("boom")

    monkeypatch.setenv("CUTMASTER_MCP_ERRORS", "1")
    from fastmcp.exceptions import ToolError

    with pytest.raises(ToolError):
        f()
    monkeypatch.setenv("CUTMASTER_LEGACY_ERRORS", "1")
    assert f() == "Error: boom"


def test_tool_error_inside_body_is_not_rewrapped():
    from fastmcp.exceptions import ToolError

    @safe_resolve_call(mcp_errors=False)
    def f():
        raise ToolError("already an MCP error")

    with pytest.raises(ToolError, match="already an MCP error"):
        f()


def test_gate_option_holds_the_gate():
    from cutmaster_ai import resolve_gate

    seen = []

    @safe_resolve_call(gate=True)
    def f():
        seen.append(resolve_gate._depth)
        return "ok"

    assert f() == "ok" and seen == [1]
    assert resolve_gate._depth == 0


def test_busy_gate_becomes_error_text(tmp_path, monkeypatch):
    import threading

    from cutmaster_ai import resolve_gate

    monkeypatch.setenv("CUTMASTER_GATE_TIMEOUT", "0.2")
    release, started = threading.Event(), threading.Event()

    def holder():
        with resolve_gate.hold("transcribe"):
            started.set()
            release.wait(5)

    t = threading.Thread(target=holder)
    t.start()
    started.wait(2)

    @safe_resolve_call(gate=True)
    def f():
        return "ran"

    out = f()
    release.set()
    t.join()
    assert out.startswith("Error:") and "transcribe" in out


# --- the one-tool experiment, in-memory client ------------------------------


def _experiment_server():
    from cutmaster_ai._error_experiment import register

    server = FastMCP("exp")
    register(server)
    return server


def test_experiment_error_reaches_client_as_is_error():
    async def go():
        async with Client(_experiment_server()) as c:
            ok = await c.call_tool("cutmaster_zz_experiment_read")
            assert ok.content[0].text == "ok"
            for name in ("cutmaster_zz_experiment_error", "cutmaster_zz_experiment_image_error"):
                res = await c.call_tool(name, raise_on_error=False)
                assert res.is_error
                text = res.content[0].text
                assert text.startswith("VERSION_TOO_OLD:")
            res = await c.call_tool("cutmaster_zz_experiment_error", raise_on_error=False)
            assert "Update Resolve to 21.2" in res.content[0].text

    asyncio.run(go())
