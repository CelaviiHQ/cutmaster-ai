"""Fuse plugin authoring — list / read / install / validate / template-render.

A Fuse is a Lua file (``.fuse``) Resolve picks up from a known directory.
This module provides:

- Read-only inspectors (``list_fuses`` / ``get_fuse_search_paths`` /
  ``read_fuse``).
- Write operations confined to the user-level Fuses directory
  (``install_fuse`` / ``remove_fuse``). The system directory is read-only.
  Installing a Fuse installs Lua that Resolve runs with ``os`` and ``io`` in
  scope, so ``install_fuse`` is refused when ``CUTMASTER_DISABLE_CODE_EXECUTION``
  is set.
- Source validation (``validate_fuse_source``): a lint for the required
  ``FuRegisterClass`` block and a list of flagged calls (``os.execute``,
  ``io.popen``, ``loadfile`` ...), plus a syntax check through Resolve's own
  ``fuscript`` (LuaJIT 5.1) or a ``luac`` on PATH. It is not a sandbox.
- Template rendering (``list_fuse_templates`` / ``render_fuse_template``)
  for the bundled scaffolds. Files installed or rendered to disk carry a
  ``-- @cutmaster-fuse`` marker so an agent can be confined to its own files
  (``list_fuses(managed_only=True)``, ``remove_fuse(require_marker=True)``).
- ``refresh_fuses`` re-lists the user directory. It does not make Resolve load
  anything: a new Fuse needs a Resolve restart, and an edited Fuse needs
  "Reload" in the Inspector (UI only).

Destination paths are confined to the user-level dir (``utils/plugin_paths.py``);
nothing here writes to the system Fuses directory. Override
``CUTMASTER_FUSE_DIR`` for tests.
"""

from __future__ import annotations

import json
import math
import os
import re
import secrets
import sys
import tempfile
from pathlib import Path

from ..config import mcp
from ..errors import AddressNotFound, InvalidAddress, WriteNotApplied, safe_resolve_call
from ..utils.paths import confine_output_path, is_within, write_atomically
from ..utils.plugin_paths import check_relative, confine_source, user_target
from ..utils.proc import child_env, find_tool, safe_run
from .fusion import scan_embedded_scripts
from .scripting import (
    CodeExecutionDisabled,
    _fuscript_path,
    code_execution_enabled,
    require_code_execution,
)

# ---------------------------------------------------------------------------
# Search paths
# ---------------------------------------------------------------------------

_TEMPLATE_DIR = Path(__file__).resolve().parent / "_fuse_templates"

_BUNDLED_TEMPLATES: dict[str, dict] = {
    "pass_through": {
        "file": "pass_through.fuse",
        "description": "Minimal pass-through Fuse — input → output, zero processing. Edit `Process()` to add work.",
        "params": ["NAME", "CLASS_ID", "CATEGORY", "DESCRIPTION"],
    },
    "single_input_image_op": {
        "file": "single_input_image_op.fuse",
        "description": "One image input + one float slider. Per-pixel processing via ProcessPixels.",
        "params": [
            "NAME",
            "CLASS_ID",
            "CATEGORY",
            "DESCRIPTION",
            "SLIDER_LABEL",
            "SLIDER_MIN",
            "SLIDER_MAX",
            "SLIDER_DEFAULT",
        ],
    },
    "dual_input_blend": {
        "file": "dual_input_blend.fuse",
        "description": "Two image inputs + blend slider. Demonstrates multi-input setup.",
        "params": ["NAME", "CLASS_ID", "CATEGORY", "DESCRIPTION"],
    },
    "time_modulator": {
        "file": "time_modulator.fuse",
        "description": "Time-driven modulation via req:GetTime() — animated effects without keyframes.",
        "params": ["NAME", "CLASS_ID", "CATEGORY", "DESCRIPTION"],
    },
}


def _user_fuse_dir() -> Path:
    """Return the user-level Fuses directory (override via env)."""
    override = os.environ.get("CUTMASTER_FUSE_DIR")
    if override:
        return Path(override).expanduser().resolve()
    if sys.platform == "darwin":
        return (
            Path.home()
            / "Library"
            / "Application Support"
            / "Blackmagic Design"
            / "DaVinci Resolve"
            / "Fusion"
            / "Fuses"
        )
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA", "")
        return (
            Path(appdata) / "Blackmagic Design" / "DaVinci Resolve" / "Support" / "Fusion" / "Fuses"
        )
    return Path.home() / ".local" / "share" / "DaVinciResolve" / "Fusion" / "Fuses"


def _system_fuse_dir() -> Path:
    """Return the system-level Fuses directory (read-only for us)."""
    if sys.platform == "darwin":
        return Path("/Library/Application Support/Blackmagic Design/DaVinci Resolve/Fusion/Fuses")
    if sys.platform == "win32":
        program_data = os.environ.get("PROGRAMDATA", "C:/ProgramData")
        return Path(program_data) / "Blackmagic Design" / "DaVinci Resolve" / "Fusion" / "Fuses"
    return Path("/opt/resolve/Fusion/Fuses")


# ---------------------------------------------------------------------------
# Marker: which files are ours (L5-P-027)
# ---------------------------------------------------------------------------

MARKER = "@cutmaster-fuse"
#: The marker must sit in the first bytes of the file to count.
MARKER_SCAN_BYTES = 512


def has_marker(data: bytes | str) -> bool:
    """Is the ``@cutmaster-fuse`` marker in the first 512 bytes?"""
    raw = data.encode("utf-8", "replace") if isinstance(data, str) else data
    return MARKER.encode() in raw[:MARKER_SCAN_BYTES]


def stamp_marker(data: bytes, template: str = "") -> bytes:
    """``data`` with a ``-- @cutmaster-fuse`` first line, unless it already has the marker."""
    if has_marker(data):
        return data
    tag = f" template={template}" if template else ""
    return f"-- {MARKER}{tag}\n".encode() + data


# ---------------------------------------------------------------------------
# Syntax check (L5-P-026)
# ---------------------------------------------------------------------------

#: Same completion-token protocol as ``scripting.run_lua``: ``fuscript`` exits 0 whatever happens.
_SYNTAX_WRAPPER = """\
local token = os.getenv("CUTMASTER_LUA_TOKEN")
local f, err = loadfile(os.getenv("CUTMASTER_LUA_FILE"))
if f then
  print(token .. ":ok")
else
  print(token .. ":error:" .. (tostring(err):gsub("\\n", "\\\\n")))
end
"""
_LUAC_NAMES = ("luac5.1", "luac5.4", "luac5.3", "luac")


def _syntax_error(text: str) -> tuple[str, int | None]:
    """``text`` with the temp-file prefix replaced by ``line N:``, and N."""
    text = text.strip().replace("\\n", "\n")
    m = re.search(r"source\.lua:(\d+):", text)
    line = int(m.group(1)) if m else None
    cleaned = re.sub(r"(?:\.\.\.)?\S*source\.lua:(\d+):\s*", r"line \1: ", text)
    return cleaned, line


def check_lua_syntax(source: str, timeout: float = 15.0) -> dict:
    """Syntax-check Lua with the checker whose dialect is Resolve's.

    Order: Resolve's ``fuscript`` (LuaJIT 5.1, 21.1+; driven with ``loadfile``, since
    its exit status is always 0), then a ``luajit``, ``luac5.1``, ``luac5.4``,
    ``luac5.3`` or ``luac`` on PATH. Returns ``{"checker": "fuscript" | "luac" |
    "unavailable", "tool", "ok": bool | None, "error", "line"}``; ``ok`` is None
    when no checker ran.
    """
    token = "__CM_" + secrets.token_hex(8)
    with tempfile.TemporaryDirectory(prefix="cutmaster-fuse-") as tmp:
        src = Path(tmp) / "source.lua"
        wrapper = Path(tmp) / "wrapper.lua"
        src.write_text(source, encoding="utf-8")
        wrapper.write_text(_SYNTAX_WRAPPER, encoding="utf-8")
        env = child_env({"CUTMASTER_LUA_FILE": str(src), "CUTMASTER_LUA_TOKEN": token})

        def via_wrapper(exe: str, args: list[str], checker: str) -> dict | None:
            proc = safe_run([exe, *args, str(wrapper)], timeout=timeout, env=env)
            status = next(
                (
                    ln[len(token) + 1 :]
                    for ln in proc.stdout.splitlines()
                    if ln.startswith(token + ":")
                ),
                None,
            )
            if status is None:
                return None  # did not run to the end: try the next checker
            tool = Path(exe).name
            if status == "ok":
                return {"checker": checker, "tool": tool, "ok": True, "error": None, "line": None}
            error, line = _syntax_error(status.partition(":")[2])
            return {"checker": checker, "tool": tool, "ok": False, "error": error, "line": line}

        fuscript = _fuscript_path()
        if fuscript:
            found = via_wrapper(fuscript, ["-l", "lua"], "fuscript")
            if found:
                return found
        luajit = find_tool("luajit")
        if luajit:
            found = via_wrapper(luajit, [], "luac")
            if found:
                return found
        for name in _LUAC_NAMES:
            exe = find_tool(name)
            if not exe:
                continue
            proc = safe_run([exe, "-p", str(src)], timeout=timeout, env=env)
            if proc.error or proc.timed_out:
                continue
            if proc.returncode == 0:
                return {"checker": "luac", "tool": name, "ok": True, "error": None, "line": None}
            error, line = _syntax_error(re.sub(r"^\S*luac\S*:\s*", "", proc.stderr or proc.stdout))
            return {"checker": "luac", "tool": name, "ok": False, "error": error, "line": line}
    return {"checker": "unavailable", "tool": None, "ok": None, "error": None, "line": None}


# ---------------------------------------------------------------------------
# Inspectors
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_get_fuse_search_paths() -> str:
    """Return the user + system Fuse directories for the current platform."""
    return json.dumps(
        {
            "user_dir": str(_user_fuse_dir()),
            "user_dir_exists": _user_fuse_dir().is_dir(),
            "system_dir": str(_system_fuse_dir()),
            "system_dir_exists": _system_fuse_dir().is_dir(),
            "platform": sys.platform,
        },
        indent=2,
    )


def _is_managed(entry: Path) -> bool:
    try:
        with open(entry, "rb") as fh:
            return has_marker(fh.read(MARKER_SCAN_BYTES))
    except OSError:
        return False


def _list_dir(directory: Path, managed_only: bool = False) -> list[dict]:
    if not directory.is_dir():
        return []
    out: list[dict] = []
    for entry in sorted(directory.iterdir()):
        if entry.suffix.lower() != ".fuse":
            continue
        managed = _is_managed(entry)
        if managed_only and not managed:
            continue
        out.append(
            {
                "name": entry.name,
                "path": str(entry),
                "size_bytes": entry.stat().st_size,
                "managed": managed,
            }
        )
    return out


@mcp.tool
@safe_resolve_call
def cutmaster_list_fuses(managed_only: bool = False) -> str:
    """List every ``.fuse`` in the user + system search paths.

    ``managed`` marks files carrying the ``@cutmaster-fuse`` marker (the ones this
    server installed or rendered); ``managed_only`` lists only those.
    """
    return json.dumps(
        {
            "user": _list_dir(_user_fuse_dir(), managed_only),
            "system": _list_dir(_system_fuse_dir(), managed_only),
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_read_fuse(name: str) -> str:
    """Return the Lua source of a Fuse by name.

    Looks in the user dir first, then the system dir. ``name`` may omit the
    ``.fuse`` extension. An absolute name or ``..`` is refused, and so is a path
    that resolves outside the search directory.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name is required.")
    needle = check_relative(name if name.endswith(".fuse") else name + ".fuse", "Fuse name")
    for directory in (_user_fuse_dir(), _system_fuse_dir()):
        candidate = directory / needle
        if is_within(candidate, directory) and candidate.is_file():
            return candidate.read_text(encoding="utf-8", errors="replace")
    raise AddressNotFound(
        f"Fuse '{needle}' not found in user or system paths.", unresolved=[needle]
    )


# ---------------------------------------------------------------------------
# Write ops (user dir only)
# ---------------------------------------------------------------------------


def _fuse_tool_id(source: str) -> str | None:
    """``Fuse.<id>`` for the first ``FuRegisterClass`` of a tool Fuse, else ``None``."""
    match = re.search(r"\bFuRegisterClass\s*\(\s*[\"']([^\"']+)[\"']\s*,\s*(CT_\w+)", source)
    if not match or match.group(2) == "CT_ViewLUTPlugin":
        return None
    return f"Fuse.{match.group(1)}"


@mcp.tool
@safe_resolve_call
def cutmaster_install_fuse(source_path: str, name: str = "", overwrite: bool = False) -> str:
    """Copy a ``.fuse`` from disk into the user-level Fuses directory.

    A Fuse is Lua that Resolve runs with ``os`` and ``io`` in scope: this tool
    is refused when ``CUTMASTER_DISABLE_CODE_EXECUTION`` is set, and the
    validator is a lint, not a sandbox. An existing file of that name is refused
    unless ``overwrite`` is true. A ``-- @cutmaster-fuse`` marker line is added
    when the file has none, and ``syntax`` reports a syntax check (``fuscript``).
    ``lifecycle`` says what Resolve needs:
    ``restart_resolve`` for a new Fuse (``AddTool`` refuses it until Resolve restarts: measured
    on 21.2.1.7), ``reload_in_inspector`` when a file was replaced (press Reload in the
    Inspector). ``tool_id`` is the id to give ``AddTool`` / ``cutmaster_fusion_add_tool``:
    ``Fuse.<registered id>``, not the bare id (the bare id is refused even after a restart).
    A ``CT_ViewLUTPlugin`` has no ``tool_id``: it is a viewer LUT, not a tool.

    The source file is checked by the output-path policy
    (``CUTMASTER_OUTPUT_POLICY``). The system Fuses directory is never written to.

    Args:
        source_path: Absolute path to the ``.fuse`` to install.
        name: Destination filename (without ``.fuse``). Empty = reuse the
            source filename. Spaces are allowed; a leading ``.``, separators and
            ``..`` are not.
        overwrite: Replace an existing file of that name.
    """
    require_code_execution("cutmaster_install_fuse")
    src = confine_source(source_path, ".fuse")
    dest = user_target(_user_fuse_dir(), name.strip() or src.stem, ".fuse")
    existed = dest.exists()
    if existed and not overwrite:
        raise WriteNotApplied(
            f"'{dest}' already exists; pass overwrite=true to replace it.", code="ALREADY_EXISTS"
        )
    data = stamp_marker(src.read_bytes())
    write_atomically(dest, data)
    if not dest.is_file() or dest.read_bytes() != data:
        raise WriteNotApplied(f"'{dest}' is missing or differs from the source after the write.")
    return json.dumps(
        {
            "installed": True,
            "path": str(dest),
            "overwritten": existed,
            "managed": True,
            "syntax": check_lua_syntax(data.decode("utf-8", "replace")),
            "tool_id": _fuse_tool_id(data.decode("utf-8", "replace")),
            "lifecycle": "reload_in_inspector" if existed else "restart_resolve",
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_remove_fuse(name: str, require_marker: bool = False) -> str:
    """Remove a Fuse from the user-level Fuses directory.

    Refuses to touch the system directory. ``name`` may omit ``.fuse``. Resolve
    keeps the Fuse loaded until it restarts (``lifecycle``: ``restart_resolve``).
    With ``require_marker`` a file without the ``@cutmaster-fuse`` marker is refused.
    """
    target = user_target(_user_fuse_dir(), name, ".fuse")
    if not target.is_file():
        raise AddressNotFound(f"User-level Fuse '{target.name}' not found.")
    if require_marker and not _is_managed(target):
        raise WriteNotApplied(
            f"'{target.name}' has no {MARKER} marker, so it was not installed by this server; "
            "remove it without require_marker if that is intended.",
            code="NOT_MANAGED",
        )
    target.unlink()
    if target.exists():
        raise WriteNotApplied(f"'{target}' is still present after removal.")
    return json.dumps(
        {"removed": True, "path": str(target), "lifecycle": "restart_resolve"}, indent=2
    )


# ---------------------------------------------------------------------------
# Validation (lint, not a sandbox)
# ---------------------------------------------------------------------------

#: Calls the lint flags. Installing a Fuse runs Lua with ``os`` and ``io`` in scope.
_BANNED_LUA_CALLS = (
    "os.execute",
    "io.popen",
    "os.remove",
    "os.rename",
    "package.loadlib",
)
_BANNED_LUA_FUNCTIONS = ("loadfile", "dofile", "loadstring", "load")

_LUA_NON_CODE = re.compile(
    r"""--\[(?P<c>=*)\[.*?\](?P=c)\]"""  # long comment
    r"""|--[^\n]*"""  # line comment
    r"""|\[(?P<s>=*)\[.*?\](?P=s)\]"""  # long string
    r"""|"(?:[^"\\\n]|\\.)*\""""  # double-quoted string
    r"""|'(?:[^'\\\n]|\\.)*'""",  # single-quoted string
    re.S,
)


def _strip_lua(source: str) -> str:
    """The source with comments and strings blanked (newlines kept)."""
    return _LUA_NON_CODE.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), source)


def _has_function(text: str, name: str) -> bool:
    return bool(
        re.search(rf"\bfunction\s+(?:\w+[.:])?{name}\s*\(", text)
        or re.search(rf"\b{name}\s*=\s*function\b", text)
    )


_SHADE_PIXEL = re.compile(r"\bvoid\s+ShadePixel\s*\(")
_LONG_STRING = re.compile(r"\[(=*)\[(.*?)\]\1\]", re.S)


def _glsl_issues(source: str) -> list[str]:
    """A view LUT carries GLSL in a Lua long string: it needs ``ShadePixel`` and balanced braces."""
    shaders = [m.group(2) for m in _LONG_STRING.finditer(source) if _SHADE_PIXEL.search(m.group(2))]
    if not shaders:
        return ["view LUT has no GLSL 'void ShadePixel(inout FuPixel f)' in a [[ ]] string"]
    out = []
    for body in shaders:
        if body.count("{") != body.count("}"):
            out.append("unbalanced braces in the ShadePixel GLSL")
    return out


def _validate_lua(source: str) -> tuple[bool, list[str]]:
    """Lint Fuse source: structure, braces and flagged calls, ignoring comments and strings.

    Lua 5.1 semantics (Resolve ships LuaJIT 5.1): ``loadstring`` is the 5.1 spelling
    of ``load``, and 5.2+ syntax (``goto``, ``::labels::``) is not accepted.
    """
    issues: list[str] = []
    text = _strip_lua(source)
    if not re.search(r"\bFuRegisterClass\s*\(", text):
        issues.append("missing FuRegisterClass(...) call — Fuse will not register")
    if not _has_function(text, "Create"):
        issues.append("missing Create() function — Fuse won't expose inputs/outputs")
    if re.search(r"\bCT_ViewLUTPlugin\b", text):
        for fn in ("SetupShadeNode", "SetupParams"):
            if not _has_function(text, fn):
                issues.append(f"missing {fn}() function — the view LUT will not load")
        issues.extend(_glsl_issues(source))
    elif not _has_function(text, "Process"):
        issues.append("missing Process(req) function — Fuse will not produce output")
    open_braces, close_braces = text.count("{"), text.count("}")
    if open_braces != close_braces:
        issues.append(
            f"unbalanced braces: {open_braces} '{{' vs {close_braces} '}}' — Lua will fail to load"
        )
    for banned in _BANNED_LUA_CALLS:
        if re.search(rf"(?<![\w.:]){re.escape(banned)}\b", text):
            issues.append(f"flagged call '{banned}' present — shell or file access refused")
    for func in _BANNED_LUA_FUNCTIONS:
        if re.search(rf"(?<![\w.:]){func}\s*\(", text):
            issues.append(f"flagged call '{func}(' present — runs code or files from disk")
    if re.search(r"\b(?:os|io|package)\s*\[", text):
        issues.append("flagged dynamic access to os/io/package ('os[...]') — call by name instead")
    if re.search(r"\bgoto\b|::\w+::", text):
        issues.append("Lua 5.2+ syntax (goto / labels) is not available in Resolve's Lua 5.1")
    return (not issues, issues)


def _full_check(source: str) -> tuple[bool, list[str], dict]:
    """Lint plus syntax check: ``(valid, issues, syntax)``; a syntax error makes it invalid."""
    valid, issues = _validate_lua(source)
    syntax = check_lua_syntax(source)
    if syntax["ok"] is False:
        valid = False
        issues = [*issues, f"syntax error: {syntax['error']}"]
    return valid, issues, syntax


@mcp.tool
@safe_resolve_call
def cutmaster_validate_fuse_source(lua_source: str) -> str:
    """Lint and syntax-check a Fuse Lua source string before installing.

    A lint, not a sandbox: an installed Fuse runs Lua with ``os`` and ``io`` in
    scope. Checks (comments and strings ignored): ``FuRegisterClass``,
    ``Create()`` and ``Process()`` defined (a view LUT: ``SetupShadeNode``,
    ``SetupParams`` and a balanced GLSL ``ShadePixel``), balanced braces, no
    flagged calls (``os.execute``, ``io.popen``, ``os.remove``, ``os.rename``,
    ``loadfile``, ``dofile``, ``loadstring``, ``load``, ``package.loadlib``,
    ``os[...]``), no Lua 5.2+ syntax. The syntax check uses Resolve's ``fuscript``
    (LuaJIT 5.1) or a ``luac`` on PATH; ``syntax.checker`` is ``unavailable`` when
    neither exists.
    """
    if not lua_source:
        raise ValueError("lua_source is empty.")
    valid, issues, syntax = _full_check(lua_source)
    return json.dumps({"valid": valid, "issues": issues, "syntax": syntax}, indent=2)


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------

_CLASS_ID = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_NUMERIC_PARAMS = ("SLIDER_MIN", "SLIDER_MAX", "SLIDER_DEFAULT")
_STRING_PARAMS = ("NAME", "CATEGORY", "DESCRIPTION", "SLIDER_LABEL", "DEFAULT_TEXT")
_PLACEHOLDER = re.compile(r"\{\{([A-Z_]+)\}\}")

#: Resolve's tool-picker category for rendered templates (``\\`` separates levels).
_DEFAULT_CATEGORY = "Fuses\\CutMaster"


def _choice(key: str, raw, choices: tuple[str, ...]) -> str:
    text = str(raw).strip()
    for c in choices:
        if c.lower() == text.lower():
            return c
    raise InvalidAddress(f"{key} {raw!r} is not one of {list(choices)}.")


def _flag(key: str, raw) -> bool:
    if isinstance(raw, bool):
        return raw
    text = str(raw).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    raise InvalidAddress(f"{key} {raw!r} is not true or false.")


def _number(key: str, raw) -> float:
    try:
        v = float(raw)
    except (TypeError, ValueError):
        raise InvalidAddress(f"{key} {raw!r} is not a number.") from None
    if not math.isfinite(v):
        raise InvalidAddress(f"{key} {raw!r} is not a finite number.")
    return v


def _slider(var: str, label: str, default: float, lo: float, hi: float) -> str:
    return (
        f'    {var} = self:AddInput("{label}", "{label}", {{\n'
        f'        LINKID_DataType = "Number",\n'
        f'        INPID_InputControl = "SliderControl",\n'
        f"        INP_Default = {default!r},\n"
        f"        INP_MinScale = {lo!r},\n"
        f"        INP_MaxScale = {hi!r},\n"
        f"    }})\n"
    )


def _checkbox(var: str, label: str) -> str:
    return (
        f'    {var} = self:AddInput("{label}", "{label}", {{\n'
        f'        LINKID_DataType = "Number",\n'
        f'        INPID_InputControl = "CheckboxControl",\n'
        f"        INP_Integer = true,\n"
        f"        INP_Default = 0,\n"
        f"    }})\n"
    )


# -- color_matrix -----------------------------------------------------------------------------

_MATRIX_OPS: dict[str, tuple[str, str]] = {
    "brightness": (
        _slider("InBright", "Brightness", 0.0, -1.0, 1.0),
        "    local b = InBright:GetValue(req).Value\n    m:Offset(b, b, b, 0)",
    ),
    "contrast": (
        _slider("InContrast", "Contrast", 1.0, 0.0, 2.0),
        "    local c = InContrast:GetValue(req).Value\n"
        "    m:Offset(-0.5, -0.5, -0.5, 0)\n"
        "    m:Scale(c, c, c, 1)\n"
        "    m:Offset(0.5, 0.5, 0.5, 0)",
    ),
    "gain": (
        _slider("InGain", "Gain", 1.0, 0.0, 4.0),
        "    local g = InGain:GetValue(req).Value\n    m:Scale(g, g, g, 1)",
    ),
    "saturation": (
        _slider("InSat", "Saturation", 1.0, 0.0, 4.0),
        "    local s = InSat:GetValue(req).Value\n"
        "    m:RGBtoYUV()\n    m:Scale(1, s, s, 1)\n    m:YUVtoRGB()",
    ),
    "invert": (
        _checkbox("InInvert", "Invert"),
        "    if InInvert:GetValue(req).Value > 0.5 then\n"
        "        m:Scale(-1, -1, -1, 1)\n        m:Offset(1, 1, 1, 0)\n    end",
    ),
}


def _names(key: str, raw) -> list[str]:
    if isinstance(raw, str):
        raw = [p for p in re.split(r"[,\s]+", raw) if p]
    if not isinstance(raw, list | tuple) or not raw:
        raise InvalidAddress(f"{key} must be a non-empty list or comma-separated string.")
    return [str(x) for x in raw]


def _build_color_matrix(raw: dict) -> dict[str, str]:
    ops = [_choice("OPS", o, tuple(_MATRIX_OPS)) for o in _names("OPS", raw["OPS"])]
    if len(set(ops)) != len(ops):
        raise InvalidAddress(f"OPS lists an operation twice: {ops}.")
    return {
        "INPUTS": "\n".join(_MATRIX_OPS[o][0] for o in ops),
        "STEPS": "\n".join(_MATRIX_OPS[o][1] for o in ops),
    }


# -- per_pixel --------------------------------------------------------------------------------

_EXPR_NAMES = frozenset({"v", "v2", "r", "g", "b", "a", "r2", "g2", "b2", "a2", "x", "y", "amount"})
_EXPR_MATH = frozenset(
    {"abs", "min", "max", "floor", "ceil", "sqrt", "sin", "cos", "exp", "log", "pow", "fmod"}
)
_EXPR_TOKEN = re.compile(
    r"\s+|(?P<num>\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+)|(?P<math>math\.(?P<fn>[a-z]+))"
    r"|(?P<name>[A-Za-z_]\w*)|(?P<op>[-+*/^%(),])"
)


def check_expression(expr: str) -> str:
    """The expression if it is arithmetic over the allowed names, else ``InvalidAddress``.

    A character-level allowlist: numbers, ``+ - * / ^ % ( ) ,``, the names
    ``v v2 r g b a r2 g2 b2 a2 x y amount`` and ``math.abs/min/max/floor/ceil/
    sqrt/sin/cos/exp/log/pow/fmod``. Anything else (quotes, brackets, ``..``,
    ``--``, calls to other functions, keywords) is refused.
    """
    if not isinstance(expr, str) or not expr.strip():
        raise InvalidAddress("EXPRESSION is empty.")
    if len(expr) > 300:
        raise InvalidAddress("EXPRESSION is longer than 300 characters.")
    if "--" in expr:
        raise InvalidAddress("EXPRESSION may not contain '--'.")
    pos = 0
    while pos < len(expr):
        m = _EXPR_TOKEN.match(expr, pos)
        if not m:
            raise InvalidAddress(
                f"EXPRESSION has a character outside the allowed set at {pos}: {expr[pos]!r}."
            )
        if m.group("name") and m.group("name") not in _EXPR_NAMES:
            raise InvalidAddress(
                f"EXPRESSION name {m.group('name')!r} is not allowed "
                f"(allowed: {sorted(_EXPR_NAMES)} and math.<{'/'.join(sorted(_EXPR_MATH))}>)."
            )
        if m.group("math") and m.group("fn") not in _EXPR_MATH:
            raise InvalidAddress(f"EXPRESSION function math.{m.group('fn')} is not allowed.")
        pos = m.end()
    return expr.strip()


def _build_per_pixel(raw: dict) -> dict[str, str]:
    inputs = int(_number("INPUTS", raw["INPUTS"]))
    if inputs not in (1, 2):
        raise InvalidAddress("INPUTS must be 1 or 2.")
    expr = check_expression(raw["EXPRESSION"])
    amount = _flag("AMOUNT", raw["AMOUNT"])
    body = ["    local r, g, b, a = p1.R, p1.G, p1.B, p1.A"]
    body.append("    local r2, g2, b2, a2 = p2.R, p2.G, p2.B, p2.A")
    if not amount:
        body.append("    local amount = 1")
    body.append("    local v, v2")
    for ch in "rgb":
        body.append(f"    v, v2 = {ch}, {ch}2")
        body.append(f"    p1.{ch.upper()} = {expr}")
    second = ""
    fetch = ""
    if inputs == 2:
        second = (
            '    InImage2 = self:AddInput("Input 2", "Input2", {\n'
            '        LINKID_DataType = "Image",\n'
            "        LINK_Main = 2,\n"
            "        INP_Required = false,\n"
            "    })\n"
        )
        fetch = "    local img2 = InImage2:GetValue(req)\n    if img2 == nil then img2 = img1 end"
    return {
        "PIXEL_ARGS": "x, y, p1, p2",
        "PIXEL_BODY": "\n".join(body),
        "AMOUNT_INPUT": _slider("InAmount", "Amount", 1.0, 0.0, 2.0) if amount else "",
        "AMOUNT_PASS": "{ amount = InAmount:GetValue(req).Value }" if amount else "{}",
        "EXTRA_INPUT": second,
        "FETCH_EXTRA": fetch,
        "SECOND_IMAGE": "img2" if inputs == 2 else "img1",
    }


# -- channel_op, transform, text_overlay, source_generator -----------------------------------

_CHANNEL_OPS = (
    "Copy",
    "Add",
    "Subtract",
    "Multiply",
    "Divide",
    "Max",
    "Min",
    "Invert",
    "Difference",
    "SignedAdd",
    "Threshold",
)


def _build_channel_op(raw: dict) -> dict[str, str]:
    op = _choice("OPERATION", raw["OPERATION"], _CHANNEL_OPS)
    return {"OPERATION_INDEX": str(_CHANNEL_OPS.index(op))}


def _build_transform(raw: dict) -> dict[str, str]:
    return {
        "EDGE_MODE": _choice(
            "EDGE_MODE", raw["EDGE_MODE"], ("Black", "Canvas", "Wrap", "Duplicate")
        )
    }


def _build_text_overlay(raw: dict) -> dict[str, str]:
    justify = _choice("JUSTIFY", raw["JUSTIFY"], ("left", "center", "right"))
    return {"JUSTIFY_INDEX": str(("left", "center", "right").index(justify))}


_GENERATORS: dict[str, tuple[str, str]] = {
    "noise": (
        "",
        "    local p = Pixel({A = 1})\n"
        "    for y = 0, out.Height - 1 do\n"
        "        for x = 0, out.Width - 1 do\n"
        "            p.R = math.random()\n            p.G = math.random()\n"
        "            p.B = math.random()\n"
        "            out:SetPixel(x, y, p)\n        end\n    end",
    ),
    "gradient": (
        "",
        "    local p = Pixel({A = 1})\n"
        "    for y = 0, out.Height - 1 do\n"
        "        local v = y / (out.Height - 1)\n"
        "        for x = 0, out.Width - 1 do\n"
        "            local u = x / (out.Width - 1)\n"
        "            p.R = u\n            p.G = v\n            p.B = 1 - u\n"
        "            out:SetPixel(x, y, p)\n        end\n    end",
    ),
    "checkerboard": (
        "",
        "    local p = Pixel({A = 1})\n"
        "    local cell = 64\n"
        "    for y = 0, out.Height - 1 do\n"
        "        for x = 0, out.Width - 1 do\n"
        "            local on = ((math.floor(x / cell) + math.floor(y / cell)) % 2) == 0\n"
        "            local v = on and 1 or 0\n"
        "            p.R, p.G, p.B = v, v, v\n"
        "            out:SetPixel(x, y, p)\n        end\n    end",
    ),
    "solid": (
        _slider("InColorR", "Red", 1.0, 0.0, 1.0)
        + _slider("InColorG", "Green", 1.0, 0.0, 1.0)
        + _slider("InColorB", "Blue", 1.0, 0.0, 1.0),
        "    local r = InColorR:GetValue(req).Value\n"
        "    local g = InColorG:GetValue(req).Value\n"
        "    local b = InColorB:GetValue(req).Value\n"
        "    out:Fill(Pixel({R = r, G = g, B = b, A = 1}))",
    ),
}


def _build_source_generator(raw: dict) -> dict[str, str]:
    kind = _choice("KIND", raw["KIND"], tuple(_GENERATORS))
    extra, body = _GENERATORS[kind]
    return {"EXTRA_INPUTS": extra, "BODY": body}


# -- view_lut ---------------------------------------------------------------------------------

_VIEW_TYPES = ("float", "vec2", "vec3_rgb", "vec4_rgba")
_DEFAULT_SHADER = (
    "    EvalShadePixel(f);\n"
    "    f.Color.rgb = sign(f.Color.rgb) * pow(abs(f.Color.rgb), vec3(Gamma));"
)
_DEFAULT_VIEW_PARAMS = [{"name": "Gamma", "type": "float", "default": 1.0, "min": 0.0, "max": 5.0}]


def _view_params(raw) -> list[dict]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            raise InvalidAddress("PARAMS is not valid JSON.") from None
    if not isinstance(raw, list) or not raw or len(raw) > 16:
        raise InvalidAddress("PARAMS must be a list of 1 to 16 parameters.")
    seen: set[str] = set()
    out = []
    for p in raw:
        if not isinstance(p, dict) or not _CLASS_ID.match(str(p.get("name", ""))):
            raise InvalidAddress(f"PARAMS entry {p!r} needs an identifier 'name'.")
        name = str(p["name"])
        if name in seen:
            raise InvalidAddress(f"PARAMS names {name!r} twice.")
        seen.add(name)
        out.append(
            {
                "name": name,
                "type": _choice(f"PARAMS[{name}].type", p.get("type", "float"), _VIEW_TYPES),
                "default": _number("default", p.get("default", 1.0)),
                "min": _number("min", p.get("min", 0.0)),
                "max": _number("max", p.get("max", 5.0)),
            }
        )
    return out


def _build_view_lut(raw: dict) -> dict[str, str]:
    params = _view_params(raw["PARAMS"])
    shader = str(raw["SHADER"] or _DEFAULT_SHADER)
    if re.search(r"\]=*\]", shader) or len(shader) > 8000:
        raise InvalidAddress("SHADER may not contain ']]' (it sits in a Lua long string).")
    inputs: list[str] = []
    setters: list[str] = []
    decls: list[str] = []
    for i, p in enumerate(params, start=1):
        name, ptype = p["name"], p["type"]
        if ptype == "float":
            inputs.append(_slider(f"In{name}", name, p["default"], p["min"], p["max"]))
            setters.append(f"    vsnode:Set({i}, In{name}:GetValue(req).Value)")
            decls.append(f"float {name}")
        elif ptype == "vec2":
            inputs.append(
                f'    In{name} = self:AddInput("{name}", "{name}", {{\n'
                '        LINKID_DataType = "Point",\n'
                '        INPID_InputControl = "OffsetControl",\n'
                '        INPID_PreviewControl = "CrosshairControl",\n'
                "        INP_DefaultX = 0.5, INP_DefaultY = 0.5,\n"
                "    })\n"
            )
            setters.append(
                f"    local p_{name} = In{name}:GetValue(req)\n"
                f"    vsnode:Set({i}, p_{name}.X, p_{name}.Y)"
            )
            decls.append(f"vec2 {name}")
        else:
            chans = ["Red", "Green", "Blue", "Alpha"][: 3 if ptype == "vec3_rgb" else 4]
            for j, chan in enumerate(chans):
                inputs.append(
                    f'    In{name}{chan} = self:AddInput("{name} {chan}", "{name}{chan}", {{\n'
                    '        LINKID_DataType = "Number",\n'
                    '        INPID_InputControl = "ColorControl",\n'
                    f"        IC_ControlGroup = {100 + i},\n"
                    f"        IC_ControlID = {j},\n"
                    "        INP_Default = 1.0,\n"
                    "    })\n"
                )
            getters = ", ".join(f"In{name}{c}:GetValue(req).Value" for c in chans)
            setters.append(f"    vsnode:Set({i}, {getters})")
            decls.append(f"{'vec3' if ptype == 'vec3_rgb' else 'vec4'} {name}")
    return {
        "INPUTS": "\n".join(inputs),
        "SETPARAMS": "\n".join(setters),
        "PARAM_DECLS": "\n".join(decls),
        "SHADER_BODY": shader.rstrip("\n"),
    }


# -- registry ---------------------------------------------------------------------------------

#: Optional parameters every L5-P template shares.
_SHARED_OPTIONAL = {"CATEGORY": _DEFAULT_CATEGORY, "DESCRIPTION": ""}

_BUNDLED_TEMPLATES.update(
    {
        "color_matrix": {
            "file": "color_matrix.fuse",
            "special": ("OPS",),
            "description": "Colour tool (Color, risk Low): sliders composed into one ColorMatrixFull.",
            "params": ["NAME", "CLASS_ID"],
            "optional": {**_SHARED_OPTIONAL, "OPS": "brightness,contrast,saturation"},
            "choices": {"OPS": list(_MATRIX_OPS)},
            "builder": _build_color_matrix,
        },
        "per_pixel": {
            "file": "per_pixel.fuse",
            "special": ("INPUTS", "EXPRESSION", "AMOUNT"),
            "description": "Per-pixel tool (Color, Low): 1 or 2 inputs, arithmetic EXPRESSION per channel.",
            "params": ["NAME", "CLASS_ID"],
            "optional": {
                **_SHARED_OPTIONAL,
                "INPUTS": 1,
                "EXPRESSION": "v * amount",
                "AMOUNT": True,
            },
            "builder": _build_per_pixel,
            "code": ("EXPRESSION",),
        },
        "channel_op": {
            "file": "channel_op.fuse",
            "special": ("OPERATION",),
            "description": "Channel operation (Color, Low): combines foreground into background.",
            "params": ["NAME", "CLASS_ID"],
            "optional": {**_SHARED_OPTIONAL, "OPERATION": "Copy"},
            "choices": {"OPERATION": list(_CHANNEL_OPS)},
            "builder": _build_channel_op,
        },
        "transform": {
            "file": "transform.fuse",
            "special": ("EDGE_MODE",),
            "description": "Transform (Geometric, Low): Center crosshair, Angle, Size.",
            "params": ["NAME", "CLASS_ID"],
            "optional": {**_SHARED_OPTIONAL, "EDGE_MODE": "Black"},
            "choices": {"EDGE_MODE": ["Black", "Canvas", "Wrap", "Duplicate"]},
            "builder": _build_transform,
        },
        "text_overlay": {
            "file": "text_overlay.fuse",
            "special": ("JUSTIFY",),
            "description": "Text overlay (Text, Med): styled text drawn into the input image.",
            "params": ["NAME", "CLASS_ID"],
            "optional": {**_SHARED_OPTIONAL, "DEFAULT_TEXT": "", "JUSTIFY": "center"},
            "choices": {"JUSTIFY": ["left", "center", "right"]},
            "builder": _build_text_overlay,
        },
        "source_generator": {
            "file": "source_generator.fuse",
            "special": ("KIND",),
            "description": "Source generator (Source, Med): no input; noise, gradient, checkerboard or solid.",
            "params": ["NAME", "CLASS_ID"],
            "optional": {**_SHARED_OPTIONAL, "KIND": "noise"},
            "choices": {"KIND": list(_GENERATORS)},
            "builder": _build_source_generator,
        },
        "view_lut": {
            "file": "view_lut.fuse",
            "special": ("PARAMS", "SHADER"),
            "description": "View LUT (Lua + GLSL, Med): CT_ViewLUTPlugin shader with Inspector controls.",
            "params": ["NAME", "CLASS_ID"],
            "optional": {
                "DESCRIPTION": "",
                "PARAMS": _DEFAULT_VIEW_PARAMS,
                "SHADER": "",
            },
            "builder": _build_view_lut,
        },
    }
)


# ---------------------------------------------------------------------------
# .setting templates for the Edit page and the Fusion page (L5-P-016, P-017)
# ---------------------------------------------------------------------------

_SETTINGS_DIR = _TEMPLATE_DIR / "settings"
#: Bundled templates, adapted from upstream (MIT, see ``settings/NOTICE``).
_SETTINGS_TEMPLATES: dict[str, dict] = {
    "color_tint": (
        "Color Tint",
        "Effects",
        "Tint a clip with a colour (Background merged over the clip).",
    ),
    "glow": ("Glow", "Effects", "Soft glow on a clip."),
    "vignette": ("Vignette", "Effects", "Darkened edges."),
    "cross_dissolve": ("Cross Dissolve", "Transitions", "Plain dissolve with a Mix ramp."),
    "iris": ("Iris", "Transitions", "Iris-shaped transition."),
    "wipe": ("Wipe", "Transitions", "Wipe transition with a progress curve."),
    "title": (
        "Title",
        "Titles",
        "Text+ title with the text, font, size, position and colour exposed.",
    ),
    "fade_title": ("Fade Title", "Titles", "Title that fades in and out."),
    "lower_third": ("Lower Third", "Titles", "Lower third with a background bar."),
    "gradient": ("Gradient", "Generators", "Gradient generator."),
    "noise": ("Noise", "Generators", "Noise generator."),
    "solid_color": ("Solid Color", "Generators", "Solid colour generator."),
}  # type: ignore[assignment]
_EDIT_CATEGORIES = ("Transitions", "Titles", "Generators", "Effects")


def settings_listing() -> dict:
    return {
        tid: {"name": name, "page": "Edit", "category": cat, "description": desc}
        for tid, (name, cat, desc) in _SETTINGS_TEMPLATES.items()  # type: ignore[misc]
    }


def _fusion_templates_dir() -> Path:
    """The user-level ``Fusion/Templates`` directory (``CUTMASTER_FUSION_TEMPLATE_DIR`` overrides)."""
    override = os.environ.get("CUTMASTER_FUSION_TEMPLATE_DIR")
    if override:
        return Path(override).expanduser().resolve()
    if sys.platform == "darwin":
        return (
            Path.home()
            / "Library"
            / "Application Support"
            / "Blackmagic Design"
            / "DaVinci Resolve"
            / "Fusion"
            / "Templates"
        )
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA", "")
        return (
            Path(appdata)
            / "Blackmagic Design"
            / "DaVinci Resolve"
            / "Support"
            / "Fusion"
            / "Templates"
        )
    return Path.home() / ".local" / "share" / "DaVinciResolve" / "Fusion" / "Templates"


_SETTING_NON_CODE = re.compile(r'"(?:[^"\\\n]|\\.)*"|--\[(?P<c>=*)\[.*?\](?P=c)\]|--[^\n]*', re.S)
_SETTING_HEAD = re.compile(r"\A\s*\{\s*Tools\s*=\s*ordered\(\)\s*\{")


def check_setting_text(text: str) -> list[str]:
    """Problems found by the static check of a ``.setting`` file (empty when it passes)."""
    blanked = _SETTING_NON_CODE.sub(
        lambda m: re.sub(r"[^\n]", " ", m.group(0)), text.lstrip("\ufeff")
    )
    issues: list[str] = []
    if not _SETTING_HEAD.match(blanked):
        issues.append("does not start with a top-level `{ Tools = ordered() {`")
    opens, closes = blanked.count("{"), blanked.count("}")
    if opens != closes:
        issues.append(f"unbalanced braces: {opens} '{{' vs {closes} '}}'")
    return issues


@mcp.tool
@safe_resolve_call
def cutmaster_install_fusion_template(
    source_path: str = "",
    template_id: str = "",
    page: str = "Edit",
    category: str = "",
    name: str = "",
    overwrite: bool = False,
) -> str:
    """Install a ``.setting`` template into the user Fusion Templates folder.

    Give ``source_path`` (a ``.setting`` file) or a bundled ``template_id`` (see
    ``cutmaster_list_fuse_templates``, ``settings``). ``page`` ``Edit`` takes only
    the categories Resolve lists on the Edit and Cut pages: ``Transitions``,
    ``Titles``, ``Generators``, ``Effects``; ``Fusion`` takes any category folder
    (``Tools``, ``Backgrounds``, ...). A template is a macro saved from the Fusion
    page: a transition exposes two image inputs and one output, a generator no
    image input, an effect one input and one output, a title is a generator with
    ``StyledText``; the static check (braces, `Tools = ordered()` header) cannot
    verify those ports. Only the one file is installed: a template that needs side
    files (``Setting:`` assets, ``.drfx``) needs another route. Embedded render
    scripts are listed in ``embedded_scripts`` and refused when
    ``CUTMASTER_DISABLE_CODE_EXECUTION`` is set (a text scan, not a sandbox).
    ``lifecycle`` (measured on 21.2.1.7): ``available_now`` for titles, generators and
    transitions (found within about a minute by ``InsertFusionTitleIntoTimeline``,
    ``InsertFusionGeneratorIntoTimeline`` and ``AddTransition({'type': name, 'category':
    'fusion'})``, no restart), ``restart_resolve`` for effects (a new one was not in
    ``Resolve.GetEffectsList()`` until a restart).

    Args:
        source_path: A ``.setting`` file. Empty with ``template_id``.
        template_id: Bundled template id.
        page: ``Edit`` or ``Fusion``.
        category: Folder under the page; defaults to the bundled template's.
        name: File name without ``.setting``; defaults to the source or template name.
        overwrite: Replace an existing file.
    """
    if bool(source_path) == bool(template_id):
        raise InvalidAddress("Give exactly one of source_path and template_id.")
    if template_id:
        meta = _SETTINGS_TEMPLATES.get(template_id)
        if meta is None:
            raise AddressNotFound(
                f"No bundled template '{template_id}'. Available: {sorted(_SETTINGS_TEMPLATES)}.",
                unresolved=[template_id],
            )
        display, default_cat, _ = meta  # type: ignore[misc]
        src = _SETTINGS_DIR / f"{display}.setting"
        stem, category = name.strip() or display, category or default_cat
        text = src.read_text(encoding="utf-8")
    else:
        src = confine_source(source_path, ".setting")
        stem = name.strip() or src.stem
        text = src.read_text(encoding="utf-8", errors="replace")
    page_norm = (page or "").strip().capitalize()
    if page_norm not in ("Edit", "Fusion"):
        raise InvalidAddress(f"page '{page}' is not 'Edit' or 'Fusion'.")
    if not category:
        raise InvalidAddress("category is required (the folder under the page).")
    if page_norm == "Edit" and category not in _EDIT_CATEGORIES:
        raise InvalidAddress(
            f"The Edit page lists only {list(_EDIT_CATEGORIES)}; '{category}' is reachable from the "
            "Fusion page only (use page='Fusion')."
        )
    issues = check_setting_text(text)
    if issues:
        raise InvalidAddress(f"'{src.name}' is not a valid .setting file: {'; '.join(issues)}.")
    embedded = scan_embedded_scripts(text)
    if embedded and not code_execution_enabled():
        raise CodeExecutionDisabled(
            f"'{src.name}' carries Lua in {embedded}; install refused while code execution is disabled."
        )
    dest = user_target(_fusion_templates_dir(), stem, ".setting", f"{page_norm}/{category}")
    existed = dest.exists()
    if existed and not overwrite:
        raise WriteNotApplied(
            f"'{dest}' already exists; pass overwrite=true to replace it.", code="ALREADY_EXISTS"
        )
    write_atomically(dest, text)
    if not dest.is_file() or dest.read_text(encoding="utf-8") != text:
        raise WriteNotApplied(f"'{dest}' is missing or differs from the source after the write.")
    return json.dumps(
        {
            "installed": True,
            "path": str(dest),
            "page": page_norm,
            "category": category,
            "overwritten": existed,
            "embedded_scripts": embedded,
            "lifecycle": "restart_resolve" if category == "Effects" else "available_now",
            "note": (
                "Measured on 21.2.1.7: a new Effects template was not in Resolve.GetEffectsList() "
                "until a restart."
                if category == "Effects"
                else "Measured on 21.2.1.7: found by InsertFusionTitleIntoTimeline, "
                "InsertFusionGeneratorIntoTimeline and AddTransition within about a minute, "
                "with no restart."
            ),
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_list_fuse_templates() -> str:
    """List the bundled Fuse scaffolds you can render via ``render_fuse_template``.

    ``params`` are required; ``optional`` shows each default and ``choices`` the
    allowed values of an enum. ``settings`` lists the bundled ``.setting`` templates
    (titles, transitions, generators, effects) that ``cutmaster_install_fusion_template``
    installs by ``template_id``.
    """
    payload = {}
    for tid, meta in _BUNDLED_TEMPLATES.items():
        entry = {"description": meta["description"], "params": meta["params"]}
        if meta.get("optional"):
            entry["optional"] = meta["optional"]
        if meta.get("choices"):
            entry["choices"] = meta["choices"]
        payload[tid] = entry
    return json.dumps(
        {"templates": payload, "count": len(payload), "settings": settings_listing()}, indent=2
    )


def _lua_string(value) -> str:
    """The inside of a Lua double-quoted string literal."""
    text = str(value)
    if any(ord(c) < 32 and c not in "\n\r\t" for c in text):
        raise InvalidAddress("control characters are not allowed in template text")
    return (
        text.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\r", "\\r")
        .replace("\n", "\\n")
        .replace("\t", "\\t")
    )


def _render_template(tid: str, params: dict) -> str:
    if tid not in _BUNDLED_TEMPLATES:
        raise ValueError(f"Unknown template '{tid}'. Allowed: {sorted(_BUNDLED_TEMPLATES.keys())}.")
    meta = _BUNDLED_TEMPLATES[tid]
    optional = meta.get("optional", {})
    required = meta["params"]
    allowed = [*required, *optional]
    unknown = sorted(set(params) - set(allowed))
    if unknown:
        raise ValueError(f"Unknown params for '{tid}': {unknown}. Allowed: {allowed}.")
    missing = [p for p in required if p not in params]
    if missing:
        raise ValueError(f"Missing params for '{tid}': {missing}")
    if any(k in params for k in meta.get("code", ())):
        require_code_execution(f"rendering '{tid}' with a custom {'/'.join(meta['code'])}")
    raw = {**optional, **params}
    if "DESCRIPTION" in raw and not str(raw["DESCRIPTION"]).strip():
        raw["DESCRIPTION"] = str(raw.get("NAME", tid))
    blocks = meta["builder"](raw) if meta.get("builder") else {}
    values: dict[str, str] = {}
    for key in allowed:
        value = raw[key]
        if key in meta.get("special", ()):
            continue  # settled by the template's builder
        if key == "CLASS_ID":
            if not isinstance(value, str) or not _CLASS_ID.match(value):
                raise InvalidAddress(
                    f"CLASS_ID {value!r} must match [A-Za-z_][A-Za-z0-9_]* (letters, digits, underscore)."
                )
            values[key] = value
        elif key in _NUMERIC_PARAMS:
            values[key] = repr(_number(key, value))
        elif key in _STRING_PARAMS:
            values[key] = _lua_string(value)
        else:
            values[key] = str(value)
    values.update(blocks)
    body = (_TEMPLATE_DIR / meta["file"]).read_text(encoding="utf-8")
    return _PLACEHOLDER.sub(lambda m: values.get(m.group(1), m.group(0)), body)


@mcp.tool
@safe_resolve_call
def cutmaster_render_fuse_template(
    template_id: str,
    params: dict,
    output_path: str = "",
) -> str:
    """Render a bundled Fuse scaffold with ``params`` substituted in.

    ``CLASS_ID`` must be an identifier (letters, digits, underscore); ``NAME``,
    ``CATEGORY``, ``DESCRIPTION``, ``SLIDER_LABEL`` and ``DEFAULT_TEXT`` are escaped
    into Lua string literals; numbers must be numbers; enums are checked against
    ``choices``. Unknown params are refused. The result is linted and
    syntax-checked (``fuscript`` or ``luac``; ``syntax.checker`` says which ran)
    and starts with a ``-- @cutmaster-fuse`` marker line.

    ``per_pixel`` takes an ``EXPRESSION`` over ``v v2 r g b a r2 g2 b2 a2 x y
    amount`` and ``math.*``, nothing else; a custom expression is refused when
    ``CUTMASTER_DISABLE_CODE_EXECUTION`` is set.

    Args:
        template_id: ``pass_through``, ``single_input_image_op``, ``dual_input_blend``,
            ``time_modulator``, ``color_matrix``, ``per_pixel``, ``channel_op``,
            ``transform``, ``text_overlay``, ``source_generator`` or ``view_lut``.
            ``cutmaster_list_fuse_templates`` lists the params.
        params: Dict of ``{{TOKEN}}`` substitutions (``NAME`` and ``CLASS_ID`` at least).
        output_path: Optional absolute path to write to, checked by the output-path
            policy. Empty = return source only. Pair with ``cutmaster_install_fuse``
            once vetted.
    """
    source = stamp_marker(_render_template(template_id, params).encode(), template_id).decode()
    valid, issues, syntax = _full_check(source)
    written = False
    written_path = None
    if output_path:
        path = Path(confine_output_path(output_path))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
        written = True
        written_path = str(path)
    return json.dumps(
        {
            "template": template_id,
            "valid": valid,
            "issues": issues,
            "syntax": syntax,
            "source": source,
            "written": written,
            "path": written_path,
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_refresh_fuses() -> str:
    """Re-list user-level Fuses (with ``managed`` flags) after an install/remove.

    This only confirms the on-disk state; it does not make Resolve load or reload
    anything. A new Fuse can be added with ``AddTool("Fuse.<id>")`` only after Resolve restarts
    (measured on 21.2.1.7: absent before, present after). An edited Fuse that is already loaded
    needs "Reload" in the Inspector (UI only) or a restart.
    """
    return json.dumps({"user": _list_dir(_user_fuse_dir())}, indent=2)
