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
from functools import cache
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


# ---------------------------------------------------------------------------
# API surface search (L5-P-040)
# ---------------------------------------------------------------------------

_PACKAGE_DIR = Path(__file__).resolve().parent.parent
#: Calls that take a method name as a string literal in argument 2 (``api_has(obj, "Name")``).
_NAME_ARG_CALLS = frozenset({"getattr", "api_has", "_requires_method", "_try", "_call"})


@cache
def _wrapped_methods() -> frozenset[str]:
    """Method names (``GetName``, ``AddTool``, ...) that a module of this package calls or references.

    Built once from the package source with ``ast``: an attribute call or reference whose name
    starts with a capital letter and is not all capitals, plus a string literal in the second
    argument of ``getattr`` / ``api_has`` / ``_requires_method``. By name, not by receiver class,
    so ``wrapped`` is true for ``Timeline.GetName`` if any object's ``GetName`` is called.
    """
    names: set[str] = set()

    def is_method(n: str) -> bool:
        return n[:1].isupper() and not n.isupper()

    for path in sorted(_PACKAGE_DIR.rglob("*.py")):
        if "ledger" in path.parts:
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
                if is_method(node.attr):
                    names.add(node.attr)
            elif isinstance(node, ast.Call) and len(node.args) >= 2:
                fn = node.func
                fname = fn.id if isinstance(fn, ast.Name) else getattr(fn, "attr", "")
                arg = node.args[1]
                if (
                    fname in _NAME_ARG_CALLS
                    and isinstance(arg, ast.Constant)
                    and isinstance(arg.value, str)
                    and is_method(arg.value)
                ):
                    names.add(arg.value)
    return frozenset(names)


def _surface_symbols() -> dict[str, list[str]]:
    """``{"Class.method": [build, ...]}`` over every surface file (live builds, then the documented one)."""
    from ..ledger import surface

    out: dict[str, list[str]] = {}
    for build in surface.available_builds():
        data = surface.load(build[: -len(".doc")] if build.endswith(".doc") else build)
        if data is None:
            continue
        label = f"{build[: -len('.doc')]} (documented)" if build.endswith(".doc") else build
        for cls, methods in data.get("classes", {}).items():
            for m in methods:
                out.setdefault(f"{cls}.{m}", []).append(label)
    return out


def _newest_live_build() -> str | None:
    from ..ledger import surface

    live = [b for b in surface.available_builds() if not b.endswith(".doc")]
    return live[-1] if live else None


def _api_row(symbol: str, builds: list[str], *, detail: bool = False) -> dict:
    from ..ledger import availability, effective_traps

    build = _newest_live_build()
    verdict = availability(symbol, build)
    traps = effective_traps(symbol)
    row = {
        "symbol": symbol,
        "object": symbol.partition(".")[0],
        "available_on": builds,
        "verdict": str(verdict),
        "wrapped": symbol.partition(".")[2] in _wrapped_methods(),
    }
    if getattr(verdict, "floor", None):
        row["floor"] = verdict.floor
    if traps:
        top = traps[0]
        row["trap"] = (
            {
                "status": top.status,
                "reality": top.reality,
                "recommended": top.recommended,
                "evidence": top.evidence,
                "lane_step": list(top.lane_step),
            }
            if detail
            else {"status": top.status, "reality": top.reality[:200]}
        )
    if detail:
        row["verdict_evidence"] = getattr(verdict, "evidence", "")
        row["verdict_note"] = getattr(verdict, "note", "")
        row["more_traps"] = len(traps) - 1 if traps else 0
    return row


def search_api(query: str, object: str = "", limit: int = 30) -> dict:
    """Search the per-build API surface and the trap table; see ``cutmaster_search_api``."""
    from ..ledger import traps as ledger_traps

    needle = (query or "").strip().lower()
    if not needle:
        raise ValueError("query is required.")
    cls = (object or "").strip().lower()
    symbols = _surface_symbols()
    names = set(symbols)
    for row in ledger_traps.all_traps():  # a symbol we know is absent is still an answer
        if row.api_symbol and row.active:
            names.add(row.api_symbol)
    hits = sorted(
        s for s in names if needle in s.lower() and (not cls or s.partition(".")[0].lower() == cls)
    )
    rows = [_api_row(s, symbols.get(s, [])) for s in hits[:limit]]
    return {"query": query, "count": len(hits), "shown": len(rows), "results": rows}


@mcp.tool
@safe_resolve_call(gate=False)
def cutmaster_search_api(query: str, object: str = "", limit: int = 30) -> str:
    """Does Resolve have X? Search the API surface by name, with no Resolve connection.

    Substring match over ``Class.method`` on every captured build (a live capture
    of 21.0.0b.20 and 21.2.1.7, and Blackmagic's 21.2.1 stub). Each result says which
    builds list it (``available_on``), the ledger ``verdict``, whether one of our
    tools calls a method of that name (``wrapped``) and the known trap if there is one.
    A name that does not exist (``AddKeyframe``) still answers when the ledger
    records it as absent.

    Args:
        query: Part of a name, e.g. ``Fusion``, ``GetEffects``, ``Keyframe``.
        object: Limit to one class (``Timeline``, ``TimelineItem``, ``MediaPool``, ...).
        limit: Most results returned (default 30).
    """
    return json.dumps(search_api(query, object, limit), indent=2)


@mcp.tool
@safe_resolve_call(gate=False)
def cutmaster_describe_api(symbol: str) -> str:
    """Describe one API symbol, ``Class.method``: where it exists, its floor, whether we wrap it, its trap.

    Adds the ledger's trap record (``reality``, ``recommended``, ``evidence``,
    ``lane_step``) when there is one. A bare method name lists every class that has it.

    Args:
        symbol: ``Class.method`` (e.g. ``TimelineItem.AddKeyframe``) or a method name.
    """
    wanted = (symbol or "").strip()
    if not wanted:
        raise ValueError("symbol is required.")
    symbols = _surface_symbols()
    from ..ledger import traps as ledger_traps

    known = set(symbols) | {t.api_symbol for t in ledger_traps.all_traps() if t.api_symbol}
    exact = [s for s in known if s.lower() == wanted.lower()]
    if not exact and "." not in wanted:
        exact = [s for s in known if s.partition(".")[2].lower() == wanted.lower()]
    if not exact:
        return json.dumps(
            {
                "symbol": wanted,
                "found": False,
                "note": "No such symbol in any captured surface or trap row.",
            },
            indent=2,
        )
    rows = [_api_row(s, symbols.get(s, []), detail=True) for s in sorted(exact)]
    return json.dumps(rows[0] if len(rows) == 1 else {"symbol": wanted, "matches": rows}, indent=2)
