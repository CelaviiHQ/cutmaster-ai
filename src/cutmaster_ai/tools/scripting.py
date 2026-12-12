"""Scripting escape hatches — execute arbitrary Python or Lua code.

These are power-user tools for operations the specific tools do not cover.
They run caller-supplied code, so they are classed destructive and open-world
and can be turned off with ``CUTMASTER_DISABLE_CODE_EXECUTION`` (any of ``1``,
``true``, ``yes``, ``on``).  The switch is read on every call.

``code_execution_enabled()`` is the one reader of that switch: the tools that
install code Resolve runs later (Fuses, scripts, Lua carried by Fusion inputs)
call it too.
"""

from __future__ import annotations

import ast
import builtins
import contextlib
import io
import json
import os
import secrets
import tempfile
import threading
import traceback
from pathlib import Path

from ..config import mcp
from ..errors import ResolveError, ResolveNotRunning, safe_resolve_call
from ..resolve import _ser, get_resolve
from ..utils.proc import child_env, find_tool, safe_run

CODE_EXEC_ENV = "CUTMASTER_DISABLE_CODE_EXECUTION"
_TRUTHY = {"1", "true", "yes", "on"}

#: Characters kept of each captured stream (head kept, tail dropped).
MAX_STREAM_CHARS = 100_000

_FILENAME = "<cutmaster_execute_python>"
_FUSCRIPT_MAC = (
    "/Applications/DaVinci Resolve/DaVinci Resolve.app/Contents/Libraries/Fusion/fuscript"
)

# ``redirect_stdout`` swaps ``sys.stdout`` for the whole process and FastMCP runs
# synchronous tools in a thread pool, so one execution at a time.
_EXEC_LOCK = threading.Lock()


class CodeExecutionDisabled(ResolveError):
    code = "CODE_EXECUTION_DISABLED"
    category = "refused"
    remediation = f"Unset {CODE_EXEC_ENV} (and restart the MCP server) to allow code execution."


class ScriptError(ResolveError):
    """The caller's script raised; the message holds the type, traceback and captured output."""

    code = "SCRIPT_ERROR"
    category = "not_applied"


def code_execution_enabled() -> bool:
    """False when ``CUTMASTER_DISABLE_CODE_EXECUTION`` is set to a truthy value."""
    return os.environ.get(CODE_EXEC_ENV, "").strip().lower() not in _TRUTHY


def require_code_execution(what: str = "code execution") -> None:
    """Raise ``CodeExecutionDisabled`` naming the switch when it is on."""
    if not code_execution_enabled():
        raise CodeExecutionDisabled(f"{what} is disabled: {CODE_EXEC_ENV} is set.")


def _cap(text: str) -> tuple[str, bool]:
    if len(text) <= MAX_STREAM_CHARS:
        return text, False
    return text[:MAX_STREAM_CHARS], True


def _json_safe(value):
    try:
        return json.loads(json.dumps(_ser(value), default=repr))
    except (TypeError, ValueError):
        return repr(value)


def _traceback_text(exc: BaseException, code: str) -> str:
    """Frames from the caller's script only, with line numbers and source lines."""
    lines = code.splitlines()
    out: list[str] = []
    for frame in traceback.extract_tb(exc.__traceback__):
        if frame.filename != _FILENAME:
            continue
        src = lines[frame.lineno - 1].strip() if 0 < (frame.lineno or 0) <= len(lines) else ""
        out.append(f"  line {frame.lineno}, in {frame.name}: {src}")
    return "\n".join(out)


def run_python(code: str, scope: dict | None = None) -> dict:
    """Run ``code`` with one shared namespace and capture its output.

    Returns ``{"ok": True, "result", "result_type", "stdout", "stderr",
    "truncated"}``; a script error raises ``ScriptError`` whose message carries
    the exception type, the traceback limited to the script, and what the
    script printed before it failed.
    """
    ns: dict = {"__builtins__": builtins, "__name__": "__cutmaster_exec__"}
    ns.update(scope or {})
    out, err = io.StringIO(), io.StringIO()
    failure: BaseException | None = None
    value = None
    with _EXEC_LOCK, contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            tree = ast.parse(code, _FILENAME, "exec")
            body = tree.body
            tail = None
            if body and isinstance(body[-1], ast.Expr):
                tail = ast.Expression(body[-1].value)
                body = body[:-1]
            exec(compile(ast.Module(body=body, type_ignores=[]), _FILENAME, "exec"), ns)
            if tail is not None:
                value = eval(compile(tail, _FILENAME, "eval"), ns)
            if value is None:
                value = ns.get("__result__")
        except (Exception, SystemExit) as exc:
            failure = exc
    stdout, cut_out = _cap(out.getvalue())
    stderr, cut_err = _cap(err.getvalue())
    if failure is not None:
        if isinstance(failure, SyntaxError):
            head = f"SyntaxError: {failure.msg} (line {failure.lineno}, column {failure.offset})"
        elif isinstance(failure, SystemExit):
            head = f"SystemExit({failure.code!r}): the script called exit()"
        else:
            head = f"{type(failure).__name__}: {failure}"
        parts = [head]
        trace = _traceback_text(failure, code)
        if trace:
            parts.append("Traceback (script frames only):\n" + trace)
        if stdout:
            parts.append("stdout before the failure:\n" + stdout)
        if stderr:
            parts.append("stderr before the failure:\n" + stderr)
        raise ScriptError("\n".join(parts)) from None
    return {
        "ok": True,
        "result": _json_safe(value),
        "result_type": type(value).__name__,
        "stdout": stdout,
        "stderr": stderr,
        "truncated": cut_out or cut_err,
    }


@mcp.tool
@safe_resolve_call
def cutmaster_execute_python(code: str) -> str:
    """Execute arbitrary Python code with DaVinci Resolve API objects in scope.

    Runs in this MCP server's own interpreter, not in Resolve's. Disabled when
    ``CUTMASTER_DISABLE_CODE_EXECUTION`` is set.

    Available variables in scope (one namespace, so comprehensions, nested
    functions, lambdas and classes see the names the script assigns):
        - resolve: The Resolve application object
        - pm: ProjectManager
        - project: Current project (if open)
        - mp: MediaPool (if project open)
        - tl: Current timeline at the start of the call (not updated if the
          script switches timelines)

    ``print()`` and ``sys.stderr`` output are captured and returned. The value
    of a final expression is the result; otherwise set ``__result__``.

    Returns JSON: ``{"ok", "result", "result_type", "stdout", "stderr",
    "truncated"}``. Each stream is capped at 100,000 characters. A script error
    is a tool error naming the exception, the failing script lines and the
    output so far. ``exit()`` and ``sys.exit()`` end the script, not the server.

    A subprocess started by the script inherits the server's stdio, which is
    the MCP transport: use ``capture_output=True, stdin=subprocess.DEVNULL``.

    Args:
        code: Python code to execute.
    """
    require_code_execution("cutmaster_execute_python")
    resolve = get_resolve()
    if not resolve:
        raise ResolveNotRunning("DaVinci Resolve is not running.")

    pm = resolve.GetProjectManager()
    project = pm.GetCurrentProject() if pm else None
    mp = project.GetMediaPool() if project else None
    tl = project.GetCurrentTimeline() if project else None
    scope = {"resolve": resolve, "pm": pm, "project": project, "mp": mp, "tl": tl}
    return json.dumps(run_python(code, scope), indent=2, default=repr)


# ---------------------------------------------------------------------------
# Lua
# ---------------------------------------------------------------------------

_LUA_WRAPPER = r"""
resolve = bmd.scriptapp("Resolve")
fusion = bmd.scriptapp("Fusion")
comp = fusion and fusion:GetCurrentComp() or nil
local token = os.getenv("CUTMASTER_LUA_TOKEN")
local function oneline(v) return (tostring(v):gsub("\n", "\\n")) end
local chunk, perr = loadfile(os.getenv("CUTMASTER_LUA_FILE"))
if not chunk then
  print(token .. ":error:" .. oneline(perr))
else
  setfenv(chunk, getfenv(1)) -- fuscript keeps script globals in a per-script environment
  local ok, res = xpcall(chunk, debug.traceback)
  if ok then
    print(token .. ":ok:" .. (res == nil and "" or oneline(res)))
  else
    print(token .. ":error:" .. oneline(res))
  end
end
"""


def _fuscript_path() -> str | None:
    if Path(_FUSCRIPT_MAC).is_file():
        return _FUSCRIPT_MAC
    return find_tool("fuscript")


def run_lua(script: str, timeout: float = 30.0) -> dict:
    """Run Lua through Resolve's ``fuscript`` interpreter (LuaJIT 5.1, 21.1+).

    The child sees ``resolve``, ``fusion`` and ``comp`` (the Fusion page's
    current comp, or nil) as globals. Exit status is not reported by
    ``fuscript``, so completion is signalled by a token line the wrapper prints.
    """
    exe = _fuscript_path()
    if not exe:
        raise ResolveError(
            "fuscript was not found", code="FUSCRIPT_NOT_FOUND", category="unsupported"
        )
    token = "__CM_" + secrets.token_hex(8)
    with tempfile.TemporaryDirectory(prefix="cutmaster-lua-") as tmp:
        user = Path(tmp) / "user.lua"
        wrapper = Path(tmp) / "wrapper.lua"
        user.write_text(script, encoding="utf-8")
        wrapper.write_text(_LUA_WRAPPER, encoding="utf-8")
        proc = safe_run(
            [exe, "-l", "lua", str(wrapper)],
            timeout=timeout,
            env=child_env({"CUTMASTER_LUA_FILE": str(user), "CUTMASTER_LUA_TOKEN": token}),
        )
    if proc.error:
        raise ResolveError(f"could not start fuscript: {proc.error}", code="FUSCRIPT_FAILED")
    lines = proc.stdout.splitlines()
    status = None
    kept: list[str] = []
    for line in lines:
        if line.startswith(token + ":"):
            status = line[len(token) + 1 :]
        else:
            kept.append(line)
    # drop the interpreter banner (title, copyright line, blank line)
    for i, line in enumerate(kept[:4]):
        if "Pty. Ltd." in line:
            kept = kept[i + 1 :]
            break
    text = "\n".join(kept).lstrip("\n")
    stdout, cut_out = _cap(text)
    stderr, cut_err = _cap(proc.stderr)
    if proc.timed_out:
        raise ScriptError(f"Lua script timed out after {timeout:g} s.\nstdout so far:\n{stdout}")
    if status is None:
        raise ScriptError(
            "Lua script did not complete (fuscript ended without a completion line)."
            f"\nstdout:\n{stdout}\nstderr:\n{stderr}"
        )
    kind, _, rest = status.partition(":")
    rest = rest.replace("\\n", "\n")
    if kind == "error":
        raise ScriptError(
            f"Lua error: {rest}\nstdout before the failure:\n{stdout}\nstderr:\n{stderr}"
        )
    return {
        "ok": True,
        "route": "fuscript",
        "result": rest or None,
        "stdout": stdout,
        "stderr": stderr,
        "truncated": cut_out or cut_err,
    }


@mcp.tool
@safe_resolve_call
def cutmaster_execute_lua(script: str, timeout: float = 30.0) -> str:
    """Execute a Lua script against the running Resolve and Fusion.

    Needs Resolve 21.1 or newer, which ships the LuaJIT 5.1 ``fuscript``
    interpreter. The script runs in a child process with ``resolve``,
    ``fusion`` and ``comp`` (the Fusion page's current comp, or nil) as
    globals. ``print()`` output comes back as ``stdout``; a final ``return``
    value comes back as ``result`` (as text). Lua has ``os`` and ``io``.
    Disabled when ``CUTMASTER_DISABLE_CODE_EXECUTION`` is set.

    When ``fuscript`` is not installed the script is handed to
    ``Fusion.Execute`` instead. On 21.2.1.7 that call does run the script (a
    ``SetData`` / ``GetData`` round trip reads back), but it returns nothing and
    gives no completion signal or error, so the reply says ``"executed":
    "unverified"``: read the state back to learn what it did.

    Returns JSON: ``{"ok", "route", "result", "stdout", "stderr", "truncated"}``.

    Args:
        script: Lua code.
        timeout: Seconds before the child process is killed (fuscript route).
    """
    require_code_execution("cutmaster_execute_lua")
    resolve = get_resolve()
    if not resolve:
        raise ResolveNotRunning("DaVinci Resolve is not running.")
    if _fuscript_path():
        return json.dumps(run_lua(script, timeout), indent=2)
    fusion = resolve.Fusion()
    if not fusion:
        raise ResolveError(
            "Could not access Fusion. Make sure a Fusion comp is loaded.",
            code="FUSION_UNAVAILABLE",
            category="not_connected",
        )
    returned = fusion.Execute(script)
    return json.dumps(
        {
            "ok": True,
            "route": "Fusion.Execute",
            "executed": "unverified",
            "result": _json_safe(returned),
            "stdout": "",
            "stderr": "",
            "truncated": False,
            "note": "Fusion.Execute returns no output or status; check the state it should have changed.",
        },
        indent=2,
    )
