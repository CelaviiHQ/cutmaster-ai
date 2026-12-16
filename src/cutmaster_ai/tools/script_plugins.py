"""Script plugins: Lua and Python scripts in Resolve's ``Fusion/Scripts/<category>/`` folders.

A script installed here appears under Workspace > Scripts and is run by the person at
the Resolve UI; this module only installs, lists, reads and removes (it never runs one;
``cutmaster_execute_python`` / ``cutmaster_execute_lua`` do that). Installing writes code
Resolve will run, so it honours ``CUTMASTER_DISABLE_CODE_EXECUTION``.

Resolve scans the folders on startup (README, "Script Menu and Folders"), so a new script
needs a Resolve restart before it shows. Destinations are confined to the user-level
folder (``utils/plugin_paths.py``); the all-users folder is never written to. Override the
folder with ``CUTMASTER_SCRIPTS_DIR`` for tests.
"""

from __future__ import annotations

import ast
import json
import os
import re
import sys
from pathlib import Path

from ..config import mcp
from ..errors import (
    AddressNotFound,
    AmbiguousAddress,
    InvalidAddress,
    WriteNotApplied,
    safe_resolve_call,
)
from ..resolve import build_at_least, resolve_process_state
from ..utils.paths import is_within, write_atomically
from ..utils.plugin_paths import check_relative, confine_source, user_target
from .fuse_plugins import check_lua_syntax
from .scripting import require_code_execution

#: Folders under ``Fusion/Scripts/``. The README documents the first six; ``Views`` exists
#: on disk and came from upstream.
CATEGORIES = ("Utility", "Comp", "Tool", "Edit", "Color", "Deliver", "Views")
DOCUMENTED = frozenset(CATEGORIES) - {"Views"}
_SUFFIX = {"lua": ".lua", "python": ".py"}
_LANGUAGE = {".lua": "lua", ".py": "python"}
_ALIASES = {"py": "python", "python": "python", "lua": "lua"}
MAX_BYTES = 1_000_000

_TEMPLATE_DIR = Path(__file__).resolve().parent / "_fuse_templates" / "scripts"
_TEMPLATES = ("scaffold",)
_SAFE_TEMPLATE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.-]*$")


def _scripts_dir() -> Path:
    """The user-level ``Fusion/Scripts`` folder (override ``CUTMASTER_SCRIPTS_DIR``)."""
    override = os.environ.get("CUTMASTER_SCRIPTS_DIR")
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
            / "Scripts"
        )
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA", "")
        return (
            Path(appdata)
            / "Blackmagic Design"
            / "DaVinci Resolve"
            / "Support"
            / "Fusion"
            / "Scripts"
        )
    return Path.home() / ".local" / "share" / "DaVinciResolve" / "Fusion" / "Scripts"


def _category(raw: str) -> str:
    text = str(raw).strip()
    for c in CATEGORIES:
        if c.lower() == text.lower():
            return c
    raise InvalidAddress(f"category {raw!r} is not one of {list(CATEGORIES)}.")


def _language(raw: str) -> str:
    key = str(raw).strip().lower()
    if key not in _ALIASES:
        raise InvalidAddress(f"language {raw!r} is not 'lua' or 'python'.")
    return _ALIASES[key]


def _python_runtime() -> str | None:
    """Which interpreter runs a ``.py`` script: Resolve's bundled one from 21.1, else a system Python."""
    try:
        if resolve_process_state().running is not True:
            return None
        newer = build_at_least("21.1")
    except Exception:
        return None
    if newer is None:
        return None
    return (
        "bundled Python 3.14 (Resolve 21.1+)"
        if newer
        else "system Python 3.6+ (Resolve below 21.1)"
    )


def _read_template(template: str, language: str, name: str) -> bytes:
    if template not in _TEMPLATES:
        raise InvalidAddress(f"template {template!r} is not one of {list(_TEMPLATES)}.")
    if not _SAFE_TEMPLATE_NAME.match(name):
        raise InvalidAddress(
            f"name {name!r} may only hold letters, digits, space, '_', '.' and '-' "
            "when a template is rendered."
        )
    body = (_TEMPLATE_DIR / f"{template}{_SUFFIX[language]}.tmpl").read_text(encoding="utf-8")
    return body.replace("{{NAME}}", name).encode("utf-8")


def _check_syntax(data: bytes, language: str) -> dict:
    text = data.decode("utf-8", "replace")
    if language == "python":
        try:
            ast.parse(text)
        except SyntaxError as exc:
            raise InvalidAddress(f"Python syntax error: {exc.msg} (line {exc.lineno}).") from None
        return {"checker": "ast", "ok": True}
    syntax = check_lua_syntax(text)
    if syntax["ok"] is False:
        raise InvalidAddress(f"Lua syntax error: {syntax['error']}")
    return syntax


@mcp.tool
@safe_resolve_call
def cutmaster_install_script(
    category: str = "Utility",
    name: str = "",
    source_path: str = "",
    content: str = "",
    template: str = "",
    language: str = "",
    overwrite: bool = False,
) -> str:
    """Install a Lua or Python script into ``Fusion/Scripts/<category>/`` (Workspace > Scripts).

    Give exactly one of ``source_path`` (a ``.lua`` or ``.py`` file), ``content`` (with
    ``language`` and ``name``) or ``template`` (``scaffold``, with ``name``; ``language`` lua
    by default). The script is syntax-checked first and refused if it does not parse.
    Resolve scans the folders on startup, so ``lifecycle`` is ``restart_resolve``; the tool
    runs nothing. The code runs when someone picks it from the menu, so the tool is refused
    when ``CUTMASTER_DISABLE_CODE_EXECUTION`` is set.

    ``category``: Utility (all pages), Comp or Tool (Fusion page), Edit, Color, Deliver (also
    offered as render start/end scripts) or Views (not in Blackmagic's README: ``documented``
    is false). An existing file is refused unless ``overwrite``.
    """
    require_code_execution("cutmaster_install_script")
    cat = _category(category)
    given = [bool(source_path), bool(content), bool(template)]
    if sum(given) != 1:
        raise InvalidAddress("Give exactly one of source_path, content or template.")
    if source_path:
        suffix = Path(source_path).suffix.lower()
        if suffix not in _LANGUAGE:
            raise InvalidAddress(f"Source '{source_path}' is not a .lua or .py file.")
        src = confine_source(source_path, suffix)
        lang = _LANGUAGE[suffix]
        stem = (name or src.stem).strip()
        data = src.read_bytes()
    else:
        if not name.strip():
            raise InvalidAddress("name is required with content or template.")
        lang = _language(language or ("lua" if template else ""))
        stem = name.strip()
        data = (
            _read_template(template, lang, stem.removesuffix(_SUFFIX[lang]))
            if template
            else content.encode("utf-8")
        )
    if len(data) > MAX_BYTES:
        raise InvalidAddress(f"The script is larger than {MAX_BYTES} bytes.")
    syntax = _check_syntax(data, lang)
    dest = user_target(_scripts_dir(), stem, _SUFFIX[lang], cat)
    existed = dest.exists()
    if existed and not overwrite:
        raise WriteNotApplied(
            f"'{dest}' already exists; pass overwrite=true to replace it.", code="ALREADY_EXISTS"
        )
    write_atomically(dest, data)
    if not dest.is_file() or dest.read_bytes() != data:
        raise WriteNotApplied(f"'{dest}' is missing or differs from the source after the write.")
    result = {
        "installed": True,
        "path": str(dest),
        "category": cat,
        "language": lang,
        "documented": cat in DOCUMENTED,
        "overwritten": existed,
        "syntax": syntax,
        "lifecycle": "restart_resolve",
    }
    if lang == "python":
        result["python_runtime"] = _python_runtime()
    return json.dumps(result, indent=2)


def _walk(category: str = "") -> list[dict]:
    base = _scripts_dir()
    cats = [_category(category)] if category else list(CATEGORIES)
    out: list[dict] = []
    for cat in cats:
        folder = base / cat
        if not folder.is_dir():
            continue
        for entry in sorted(folder.rglob("*")):
            if entry.suffix.lower() not in _LANGUAGE or not entry.is_file():
                continue
            if not is_within(entry, folder):
                continue
            out.append(
                {
                    "name": entry.stem,
                    "category": cat,
                    "relative": str(entry.relative_to(folder)),
                    "language": _LANGUAGE[entry.suffix.lower()],
                    "size_bytes": entry.stat().st_size,
                    "path": str(entry),
                }
            )
    return out


@mcp.tool
@safe_resolve_call
def cutmaster_list_scripts(category: str = "") -> str:
    """List scripts in the user-level ``Fusion/Scripts`` folders (name, category, language, size).

    ``category`` limits the listing to one folder. Scripts in the all-users folder are not listed.
    """
    scripts = _walk(category)
    return json.dumps(
        {"base_dir": str(_scripts_dir()), "scripts": scripts, "count": len(scripts)}, indent=2
    )


def _resolve_script(category: str, name: str) -> Path:
    """The one script ``category/name`` (``.lua`` or ``.py``), contained in its category folder."""
    cat = _category(category)
    if not isinstance(name, str) or not name.strip():
        raise InvalidAddress("name is required.")
    rel = check_relative(name.strip(), "script name")
    folder = _scripts_dir() / cat
    if Path(rel).suffix.lower() in _LANGUAGE:
        candidates = [folder / rel]
    else:
        candidates = [folder / (rel + s) for s in _LANGUAGE]
    found = [p for p in candidates if is_within(p, folder) and p.is_file()]
    if not found:
        raise AddressNotFound(f"No script '{name}' in {cat}.", unresolved=[name])
    if len(found) > 1:
        raise AmbiguousAddress(
            f"'{name}' matches {[p.name for p in found]} in {cat}; add the extension.",
            candidates=[str(p) for p in found],
        )
    return found[0]


@mcp.tool
@safe_resolve_call
def cutmaster_read_script(category: str, name: str) -> str:
    """Return the source of an installed script. ``name`` may omit ``.lua`` / ``.py``.

    Only files inside the category folder are readable (no ``..``, no absolute path).
    """
    path = _resolve_script(category, name)
    if path.stat().st_size > MAX_BYTES:
        raise InvalidAddress(f"'{path.name}' is larger than {MAX_BYTES} bytes.")
    return path.read_text(encoding="utf-8", errors="replace")


@mcp.tool
@safe_resolve_call
def cutmaster_remove_script(category: str, name: str) -> str:
    """Remove a script from the user-level ``Fusion/Scripts/<category>/`` folder.

    ``name`` may omit the extension. Resolve lists scripts at startup, so the menu entry
    stays until it restarts (``lifecycle``: ``restart_resolve``).
    """
    path = _resolve_script(category, name)
    path.unlink()
    if path.exists():
        raise WriteNotApplied(f"'{path}' is still present after removal.")
    return json.dumps(
        {"removed": True, "path": str(path), "lifecycle": "restart_resolve"}, indent=2
    )
