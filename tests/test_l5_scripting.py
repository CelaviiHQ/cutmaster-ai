"""L5-R-001..R-007: execute_python / execute_lua harness (no Resolve needed)."""

from __future__ import annotations

import json
import sys
import threading

import pytest

from cutmaster_ai.tools import scripting
from cutmaster_ai.utils.proc import ProcResult


class FakeResolve:
    def GetProjectManager(self):
        return None

    def Fusion(self):
        return None


@pytest.fixture
def fake_resolve(monkeypatch):
    monkeypatch.setattr(scripting, "get_resolve", lambda: FakeResolve())


def _call(code):
    return json.loads(scripting.cutmaster_execute_python(code))


# R-001 ----------------------------------------------------------------------


def test_print_and_stderr_are_returned(fake_resolve):
    out = _call('print("a")\nimport sys\nsys.stderr.write("b")\n1')
    assert out["stdout"] == "a\n"
    assert out["stderr"] == "b"
    assert out["result"] == 1


def test_streams_are_capped(fake_resolve):
    out = _call('print("x" * 150000)')
    assert out["truncated"] is True
    assert len(out["stdout"]) == scripting.MAX_STREAM_CHARS


def test_two_threads_do_not_cross_output(fake_resolve):
    results = {}

    def work(tag):
        code = f"import time\nfor i in range(30):\n    print({tag!r}); time.sleep(0.002)\n"
        results[tag] = _call(code)["stdout"]

    threads = [threading.Thread(target=work, args=(t,)) for t in ("AAA", "BBB")]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert set(results["AAA"].split()) == {"AAA"}
    assert set(results["BBB"].split()) == {"BBB"}


# R-002 ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "code, expected",
    [
        ("k = 3\nlist(k + i for i in range(3))", [3, 4, 5]),
        ("k = 3\n[k + i for i in range(3)]", [3, 4, 5]),
        ("k = 4\ndef f():\n    return k * 2\nf()", 8),
        ("k = 5\n(lambda: k + 1)()", 6),
        ("def g():\n    exec('__result__ = 5')\n    return 1\ng()\nNone", None),
    ],
)
def test_single_namespace(fake_resolve, code, expected):
    assert _call(code)["result"] == expected


def test_inner_exec_sets_result(fake_resolve):
    assert _call("exec('__result__ = 5')")["result"] == 5


def test_scope_names_present(fake_resolve):
    assert _call("(resolve is not None, pm, project, mp, tl)")["result"] == [
        True,
        None,
        None,
        None,
        None,
    ]


# R-003 ----------------------------------------------------------------------


def test_result_forms(fake_resolve):
    assert _call("1 + 1") == {**_call("1 + 1"), "result": 2, "result_type": "int", "ok": True}
    assert _call("a = 2\na * 3")["result"] == 6
    assert _call("__result__ = {'x': 1}")["result"] == {"x": 1}
    none = _call("a = 1")
    assert none["result"] is None and none["result_type"] == "NoneType"


def test_non_json_result_falls_back(fake_resolve):
    assert _call("object()")["result"].startswith("<object object")


def test_runtime_syntaxerror_runs_once(fake_resolve):
    code = "import builtins\nbuiltins._runs = getattr(builtins, '_runs', 0) + 1\neval('1+')"
    import builtins

    try:
        with pytest.raises(scripting.ScriptError) as exc:
            scripting.run_python(code)
        assert builtins._runs == 1
        assert "SyntaxError" in str(exc.value)
    finally:
        builtins.__dict__.pop("_runs", None)


# R-004 ----------------------------------------------------------------------


def test_error_carries_type_line_and_prior_output():
    code = 'print("before")\nx = 1\n1 / 0'
    with pytest.raises(scripting.ScriptError) as exc:
        scripting.run_python(code)
    msg = str(exc.value)
    assert "ZeroDivisionError" in msg
    assert "line 3" in msg and "1 / 0" in msg
    assert "before" in msg


def test_syntax_error_has_line_and_column():
    with pytest.raises(scripting.ScriptError) as exc:
        scripting.run_python("x = 1\ny = (")
    assert "SyntaxError" in str(exc.value) and "line 2" in str(exc.value)


def test_sys_exit_is_caught_and_server_continues(fake_resolve):
    with pytest.raises(scripting.ScriptError) as exc:
        scripting.run_python("import sys\nsys.exit(3)")
    assert "SystemExit(3)" in str(exc.value)
    assert _call("1")["result"] == 1


def test_tool_reports_error_as_text_by_default(fake_resolve):
    # the decorator turns the raise into the legacy error string (MCP errors off by default)
    out = scripting.cutmaster_execute_python("raise KeyError('k')")
    assert isinstance(out, str) and "KeyError" in out


# R-005 ----------------------------------------------------------------------


@pytest.mark.parametrize("value", ["1", "true", "YES", "On"])
def test_switch_refuses_both_tools_before_touching_resolve(monkeypatch, value):
    monkeypatch.setenv(scripting.CODE_EXEC_ENV, value)
    monkeypatch.setattr(scripting, "get_resolve", lambda: pytest.fail("touched Resolve"))
    for tool, arg in (
        (scripting.cutmaster_execute_python, "1"),
        (scripting.cutmaster_execute_lua, "return 1"),
    ):
        out = tool(arg)
        assert scripting.CODE_EXEC_ENV in out
    assert scripting.code_execution_enabled() is False


def test_switch_unset_or_falsy_runs(monkeypatch, fake_resolve):
    monkeypatch.delenv(scripting.CODE_EXEC_ENV, raising=False)
    assert scripting.code_execution_enabled() is True
    monkeypatch.setenv(scripting.CODE_EXEC_ENV, "0")
    assert scripting.code_execution_enabled() is True
    assert _call("2")["result"] == 2


def test_safety_package_reads_this_switch(monkeypatch):
    from cutmaster_ai.safety import destructive

    monkeypatch.setenv(scripting.CODE_EXEC_ENV, "1")
    assert destructive.code_execution_enabled() is False


# R-006 (lua) ----------------------------------------------------------------


def _proc(stdout, stderr="", **kw):
    return ProcResult(["fuscript"], 0, stdout, stderr, **kw)


BANNER = "\nDaVinci Resolve Script Interpreter\nCopyright (C) 2005 - 2026 Blackmagic Design Pty. Ltd.\n\n"


def _fake_fuscript(monkeypatch, lines):
    monkeypatch.setattr(scripting, "_fuscript_path", lambda: "/x/fuscript")

    def fake_run(cmd, timeout=None, env=None, cwd=None):
        token = env["CUTMASTER_LUA_TOKEN"]
        return _proc(BANNER + lines.replace("TOKEN", token))

    monkeypatch.setattr(scripting, "safe_run", fake_run)


def test_lua_route_returns_stdout_and_result(monkeypatch, fake_resolve):
    _fake_fuscript(monkeypatch, "hello\nTOKEN:ok:42\n")
    out = json.loads(scripting.cutmaster_execute_lua("print('hello') return 42"))
    assert out["route"] == "fuscript"
    assert out["stdout"] == "hello"
    assert out["result"] == "42"


def test_lua_error_is_an_error_with_output(monkeypatch, fake_resolve):
    _fake_fuscript(monkeypatch, "partial\nTOKEN:error:boom\n")
    out = scripting.cutmaster_execute_lua("error('boom')")
    assert "boom" in out and "partial" in out


def test_lua_without_completion_line_is_an_error(monkeypatch, fake_resolve):
    _fake_fuscript(monkeypatch, "partial\n")
    assert "did not complete" in scripting.cutmaster_execute_lua("x")


def test_lua_timeout(monkeypatch, fake_resolve):
    monkeypatch.setattr(scripting, "_fuscript_path", lambda: "/x/fuscript")
    monkeypatch.setattr(scripting, "safe_run", lambda *a, **k: _proc("", timed_out=True))
    assert "timed out" in scripting.cutmaster_execute_lua("while true do end", timeout=1)


def test_lua_fallback_reports_unverified(monkeypatch):
    class Fusion:
        def Execute(self, script):
            return None

    class R(FakeResolve):
        def Fusion(self):
            return Fusion()

    monkeypatch.setattr(scripting, "get_resolve", lambda: R())
    monkeypatch.setattr(scripting, "_fuscript_path", lambda: None)
    out = json.loads(scripting.cutmaster_execute_lua("x = 1"))
    assert out["route"] == "Fusion.Execute" and out["executed"] == "unverified"


def test_wrapper_names_the_globals():
    for needle in ('bmd.scriptapp("Resolve")', 'bmd.scriptapp("Fusion")', "xpcall"):
        assert needle in scripting._LUA_WRAPPER


# V3 (transport): a large print must not reach the JSON-RPC stream ---------------

_SERVER = """
import cutmaster_ai
from cutmaster_ai.tools import scripting

class R:
    def GetProjectManager(self):
        return None

scripting.get_resolve = lambda: R()
cutmaster_ai.mcp.run()
"""


def test_stdio_transport_survives_large_print(tmp_path):
    import asyncio

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    server = tmp_path / "server.py"
    server.write_text(_SERVER)
    params = StdioServerParameters(command=sys.executable, args=[str(server)])

    async def go():
        async with (
            stdio_client(params) as (read, write),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            code = (
                'print("x" * 20000)\nimport subprocess\n'
                'subprocess.run(["echo", "child"], capture_output=True, stdin=subprocess.DEVNULL)\n7'
            )
            res = await session.call_tool("cutmaster_execute_python", {"code": code})
            return json.loads(res.content[0].text)

    out = asyncio.run(asyncio.wait_for(go(), 60))
    assert out["result"] == 7
    assert out["stdout"] == "x" * 20000 + "\n"
