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
  ``io.popen``, ``loadfile`` ...). It is not a sandbox.
- Template rendering (``list_fuse_templates`` / ``render_fuse_template``)
  for the four bundled scaffolds.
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
import shutil
import sys
from pathlib import Path

from ..config import mcp
from ..errors import AddressNotFound, InvalidAddress, WriteNotApplied, safe_resolve_call
from ..utils.paths import confine_output_path, is_within
from ..utils.plugin_paths import check_relative, confine_source, user_target
from .scripting import require_code_execution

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


def _list_dir(directory: Path) -> list[dict]:
    if not directory.is_dir():
        return []
    out: list[dict] = []
    for entry in sorted(directory.iterdir()):
        if entry.suffix.lower() != ".fuse":
            continue
        out.append(
            {
                "name": entry.name,
                "path": str(entry),
                "size_bytes": entry.stat().st_size,
            }
        )
    return out


@mcp.tool
@safe_resolve_call
def cutmaster_list_fuses() -> str:
    """List every ``.fuse`` in the user + system search paths."""
    return json.dumps(
        {
            "user": _list_dir(_user_fuse_dir()),
            "system": _list_dir(_system_fuse_dir()),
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


@mcp.tool
@safe_resolve_call
def cutmaster_install_fuse(source_path: str, name: str = "", overwrite: bool = False) -> str:
    """Copy a ``.fuse`` from disk into the user-level Fuses directory.

    A Fuse is Lua that Resolve runs with ``os`` and ``io`` in scope: this tool
    is refused when ``CUTMASTER_DISABLE_CODE_EXECUTION`` is set, and the
    validator is a lint, not a sandbox. An existing file of that name is refused
    unless ``overwrite`` is true. ``lifecycle`` says what Resolve needs:
    ``restart_resolve`` for a new Fuse (it is not in the tool picker until
    Resolve restarts), ``reload_in_inspector`` when a file was replaced (press
    Reload in the Inspector).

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
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    if not dest.is_file() or dest.stat().st_size != src.stat().st_size:
        raise WriteNotApplied(f"'{dest}' is missing or the wrong size after the copy.")
    return json.dumps(
        {
            "installed": True,
            "path": str(dest),
            "overwritten": existed,
            "lifecycle": "reload_in_inspector" if existed else "restart_resolve",
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_remove_fuse(name: str) -> str:
    """Remove a Fuse from the user-level Fuses directory.

    Refuses to touch the system directory. ``name`` may omit ``.fuse``. Resolve
    keeps the Fuse loaded until it restarts (``lifecycle``: ``restart_resolve``).
    """
    target = user_target(_user_fuse_dir(), name, ".fuse")
    if not target.is_file():
        raise AddressNotFound(f"User-level Fuse '{target.name}' not found.")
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
    if not _has_function(text, "Process"):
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


@mcp.tool
@safe_resolve_call
def cutmaster_validate_fuse_source(lua_source: str) -> str:
    """Lint a Fuse Lua source string before installing.

    This is a lint, not a sandbox: an installed Fuse runs Lua with ``os`` and
    ``io`` in scope. Checks (comments and strings ignored): ``FuRegisterClass``,
    ``Create()`` and ``Process()`` defined, balanced braces, no flagged calls
    (``os.execute``, ``io.popen``, ``os.remove``, ``os.rename``, ``loadfile``,
    ``dofile``, ``loadstring``, ``load``, ``package.loadlib``, ``os[...]``), no
    Lua 5.2+ syntax. Syntax is not checked.
    """
    if not lua_source:
        raise ValueError("lua_source is empty.")
    valid, issues = _validate_lua(lua_source)
    return json.dumps({"valid": valid, "issues": issues}, indent=2)


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------

_CLASS_ID = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_NUMERIC_PARAMS = ("SLIDER_MIN", "SLIDER_MAX", "SLIDER_DEFAULT")
_STRING_PARAMS = ("NAME", "CATEGORY", "DESCRIPTION", "SLIDER_LABEL")
_PLACEHOLDER = re.compile(r"\{\{([A-Z_]+)\}\}")


@mcp.tool
@safe_resolve_call
def cutmaster_list_fuse_templates() -> str:
    """List the bundled Fuse scaffolds you can render via ``render_fuse_template``."""
    payload = {
        tid: {"description": meta["description"], "params": meta["params"]}
        for tid, meta in _BUNDLED_TEMPLATES.items()
    }
    return json.dumps({"templates": payload, "count": len(payload)}, indent=2)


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
    allowed = meta["params"]
    unknown = sorted(set(params) - set(allowed))
    if unknown:
        raise ValueError(f"Unknown params for '{tid}': {unknown}. Allowed: {allowed}.")
    missing = [p for p in allowed if p not in params]
    if missing:
        raise ValueError(f"Missing params for '{tid}': {missing}")
    values: dict[str, str] = {}
    for key in allowed:
        raw = params[key]
        if key == "CLASS_ID":
            if not isinstance(raw, str) or not _CLASS_ID.match(raw):
                raise InvalidAddress(
                    f"CLASS_ID {raw!r} must match [A-Za-z_][A-Za-z0-9_]* (letters, digits, underscore)."
                )
            values[key] = raw
        elif key in _NUMERIC_PARAMS:
            try:
                number = float(raw)
            except (TypeError, ValueError):
                raise InvalidAddress(f"{key} {raw!r} is not a number.") from None
            if not math.isfinite(number):
                raise InvalidAddress(f"{key} {raw!r} is not a finite number.")
            values[key] = repr(number)
        elif key in _STRING_PARAMS:
            values[key] = _lua_string(raw)
        else:
            values[key] = str(raw)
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
    ``CATEGORY``, ``DESCRIPTION`` and ``SLIDER_LABEL`` are escaped into Lua string
    literals; ``SLIDER_MIN`` / ``SLIDER_MAX`` / ``SLIDER_DEFAULT`` must be numbers.
    Unknown params are refused.

    Args:
        template_id: One of ``pass_through`` / ``single_input_image_op`` /
            ``dual_input_blend`` / ``time_modulator``. List the full
            param set via ``cutmaster_list_fuse_templates``.
        params: Dict of ``{{TOKEN}}`` substitutions. ``NAME`` / ``CLASS_ID`` /
            ``CATEGORY`` / ``DESCRIPTION`` are required on every template;
            some templates require extras.
        output_path: Optional absolute path to write to, checked by the
            output-path policy. Empty = return source only. Tip: pair with
            ``cutmaster_install_fuse`` when you've vetted the rendered source.
    """
    source = _render_template(template_id, params)
    valid, issues = _validate_lua(source)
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
            "source": source,
            "written": written,
            "path": written_path,
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_refresh_fuses() -> str:
    """Re-list user-level Fuses — useful after an install/remove.

    This only confirms the on-disk state; it does not make Resolve load or reload
    anything. A new Fuse appears in the tool picker after Resolve restarts. An
    edited Fuse that is already loaded needs "Reload" in the Inspector (UI only).
    """
    return json.dumps({"user": _list_dir(_user_fuse_dir())}, indent=2)
