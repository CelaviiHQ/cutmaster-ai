"""DCTL authoring — list / read / install / validate / template-render.

A DCTL is a CUDA-flavoured C source file (``.dctl``) Resolve picks up
from a known LUT/DCTL directory. Same shape as the Fuse plugin module:

- Read-only inspectors (``list_dctls`` / ``get_dctl_search_paths`` /
  ``read_dctl``).
- Write ops confined to the user-level DCTL directory.
- Source validation (``validate_dctl_source``) — checks for the required
  ``transform`` signature.
- Five bundled templates (``identity``, ``lift_gamma_gain``,
  ``single_axis_curve``, ``false_color``, ``gamut_clip``).
- ``apply_dctl_to_node`` — bridges to Resolve's LUT setter by resolving
  a DCTL by name and calling ``cutmaster_set_lut`` under the hood.

Verified live on macOS — see ``api_verification.md``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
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
from ..resolve import _boilerplate, get_resolve, resolve_process_state
from ..utils.paths import confine_output_path, is_within
from ..utils.plugin_paths import check_relative, confine_source, user_target
from .color import resolve_graph
from .fusion import locate_item
from .lut_registry import require_lut_applied, set_lut_staged

_TEMPLATE_DIR = Path(__file__).resolve().parent / "_dctl_templates"

_BUNDLED_TEMPLATES: dict[str, dict] = {
    "identity": {
        "file": "identity.dctl",
        "description": "Identity pass-through. Replace `transform()` with real math.",
        "params": ["UI_PARAMS"],
        "required": [],
    },
    "lift_gamma_gain": {
        "file": "lift_gamma_gain.dctl",
        "description": "ASC Lift / Gamma / Gain primary — three sliders.",
        "params": [],
        "required": [],
    },
    "single_axis_curve": {
        "file": "single_axis_curve.dctl",
        "description": "Smoothstep luminance curve with strength slider.",
        "params": [],
        "required": [],
    },
    "false_color": {
        "file": "false_color.dctl",
        "description": "Exposure-zone false-colour overlay; toggle via checkbox.",
        "params": [],
        "required": [],
    },
    "gamut_clip": {
        "file": "gamut_clip.dctl",
        "description": "Last-stop RGB ceiling + desaturation clipper.",
        "params": [],
        "required": [],
    },
}


def _user_dctl_dir() -> Path:
    override = os.environ.get("CUTMASTER_DCTL_DIR")
    if override:
        return Path(override).expanduser().resolve()
    if sys.platform == "darwin":
        return (
            Path.home()
            / "Library"
            / "Application Support"
            / "Blackmagic Design"
            / "DaVinci Resolve"
            / "LUT"
        )
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA", "")
        return Path(appdata) / "Blackmagic Design" / "DaVinci Resolve" / "Support" / "LUT"
    return Path.home() / ".local" / "share" / "DaVinciResolve" / "LUT"


def _system_dctl_dir() -> Path:
    if sys.platform == "darwin":
        return Path("/Library/Application Support/Blackmagic Design/DaVinci Resolve/LUT")
    if sys.platform == "win32":
        program_data = os.environ.get("PROGRAMDATA", "C:/ProgramData")
        return Path(program_data) / "Blackmagic Design" / "DaVinci Resolve" / "LUT"
    return Path("/opt/resolve/LUT")


# ---------------------------------------------------------------------------
# Inspectors
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_get_dctl_search_paths() -> str:
    """Return the user + system DCTL directories for the current platform."""
    return json.dumps(
        {
            "user_dir": str(_user_dctl_dir()),
            "user_dir_exists": _user_dctl_dir().is_dir(),
            "system_dir": str(_system_dctl_dir()),
            "system_dir_exists": _system_dctl_dir().is_dir(),
            "platform": sys.platform,
        },
        indent=2,
    )


def _list_dir(directory: Path) -> list[dict]:
    if not directory.is_dir():
        return []
    out: list[dict] = []
    for entry in directory.rglob("*.dctl"):
        out.append(
            {
                "name": entry.name,
                "relative": str(entry.relative_to(directory)),
                "path": str(entry),
                "size_bytes": entry.stat().st_size,
            }
        )
    out.sort(key=lambda x: x["relative"])
    return out


@mcp.tool
@safe_resolve_call
def cutmaster_list_dctls() -> str:
    """List every ``.dctl`` in the user + system search paths (recursive)."""
    return json.dumps(
        {
            "user": _list_dir(_user_dctl_dir()),
            "system": _list_dir(_system_dctl_dir()),
        },
        indent=2,
    )


def _dctl_needle(name: str) -> str:
    """``name`` with the ``.dctl`` suffix; refuses an absolute name, a drive letter or ``..``."""
    if not isinstance(name, str) or not name.strip():
        raise InvalidAddress("name is required.")
    needle = name if name.endswith(".dctl") else name + ".dctl"
    return check_relative(needle, "DCTL name")


@mcp.tool
@safe_resolve_call
def cutmaster_read_dctl(name: str) -> str:
    """Return the C source of a DCTL by name.

    Looks in user dir then system dir. Supports nested names via
    ``subfolder/name``. An absolute name or a ``..`` is refused, and so is a
    path that resolves outside the search directory.
    """
    needle = _dctl_needle(name)
    for directory in (_user_dctl_dir(), _system_dctl_dir()):
        candidate = directory / needle
        if is_within(candidate, directory) and candidate.is_file():
            return candidate.read_text(encoding="utf-8", errors="replace")
    raise AddressNotFound(
        f"DCTL '{needle}' not found in user or system paths.", unresolved=[needle]
    )


# ---------------------------------------------------------------------------
# Write ops (user dir only)
# ---------------------------------------------------------------------------


def _refresh_lut_list() -> bool | None:
    """``Project.RefreshLUTList()`` when Resolve is running and a project is open, else None.

    Never launches Resolve: an installer must not start the application.
    """
    if resolve_process_state().running is not True:
        return None
    try:
        resolve = get_resolve()
        pm = resolve.GetProjectManager() if resolve else None
        project = pm.GetCurrentProject() if pm else None
        return bool(project.RefreshLUTList()) if project else None
    except Exception:
        return None


@mcp.tool
@safe_resolve_call
def cutmaster_install_dctl(
    source_path: str,
    subfolder: str = "",
    name: str = "",
    overwrite: bool = False,
    refresh: bool = True,
) -> str:
    """Copy a ``.dctl`` from disk into the user-level LUT directory.

    A DCTL is GPU compute code with no access to the operating system, so unlike
    Fuses and scripts this install is not gated by ``CUTMASTER_DISABLE_CODE_EXECUTION``.

    An existing file of that name is refused unless ``overwrite`` is true. With
    ``refresh`` and a running Resolve with a project open, ``RefreshLUTList()``
    is called. ``lifecycle`` says what is left to do: ``refresh_lut_list`` for a
    new file; ``reset_in_inspector`` when a file was replaced (press Reset on the
    DCTL combo box in the ResolveFX DCTL plugin; a compile error shows only as a
    "DCTL Build Error" dialog in the UI, so look there).

    The source file is checked by the output-path policy
    (``CUTMASTER_OUTPUT_POLICY``: warn by default, enforce on request).

    Args:
        source_path: Absolute path to the source ``.dctl``.
        subfolder: Optional subdirectory under the user LUT dir
            (e.g. ``Custom``). Must not contain ``..``.
        name: Destination filename without ``.dctl``. Empty = source stem.
        overwrite: Replace an existing file of that name.
        refresh: Call ``RefreshLUTList()`` after the copy (best effort).
    """
    src = confine_source(source_path, ".dctl")
    dest = user_target(_user_dctl_dir(), name.strip() or src.stem, ".dctl", subfolder)
    existed = dest.exists()
    if existed and not overwrite:
        raise WriteNotApplied(
            f"'{dest}' already exists; pass overwrite=true to replace it.", code="ALREADY_EXISTS"
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    if not dest.is_file() or dest.stat().st_size != src.stat().st_size:
        raise WriteNotApplied(f"'{dest}' is missing or the wrong size after the copy.")
    refreshed = _refresh_lut_list() if refresh else None
    return json.dumps(
        {
            "installed": True,
            "path": str(dest),
            "overwritten": existed,
            "lifecycle": "reset_in_inspector" if existed else "refresh_lut_list",
            "lut_list_refreshed": refreshed,
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_remove_dctl(name: str, subfolder: str = "") -> str:
    """Remove a user-level DCTL. System DCTLs are untouchable."""
    target = user_target(_user_dctl_dir(), name, ".dctl", subfolder)
    if not target.is_file():
        raise AddressNotFound(f"User-level DCTL '{target.name}' not found at '{target.parent}'.")
    target.unlink()
    if target.exists():
        raise WriteNotApplied(f"'{target}' is still present after removal.")
    return json.dumps({"removed": True, "path": str(target)}, indent=2)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

_COMMENTS_STRINGS = re.compile(
    r"""//[^\n]*|/\*.*?\*/|"(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*'""", re.S
)
_ENTRY = re.compile(
    r"(?P<dev>__DEVICE__\s+)?(?:__\w+__\s+)*(?P<ret>float[34]?|void|int)\s+(?P<name>transform|transition)\s*\("
)
_FLOAT_LITERAL = re.compile(r"(?<![\w.])(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?(?![\w.])")


def _strip(source: str) -> str:
    """The source with comments and string/char literals blanked (newlines kept)."""
    return _COMMENTS_STRINGS.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), source)


def _validate_dctl(source: str) -> tuple[bool, list[str]]:
    """Structure check: exactly one ``transform()`` or ``transition()`` entry, balanced braces.

    Per the DaVinciCTL README a transform returns ``float3`` or ``float4`` and a
    transition returns ``float4``. Comments and string literals are ignored.
    """
    issues: list[str] = []
    text = _strip(source)
    entries = list(_ENTRY.finditer(text))
    if not entries:
        issues.append(
            "missing transform(...) or transition(...) entry function — a DCTL needs exactly one"
        )
    elif len(entries) > 1:
        issues.append(
            "more than one entry function ("
            + ", ".join(m.group("name") for m in entries)
            + ") — a DCTL file may have only one transform() or transition()"
        )
    for m in entries:
        name, ret = m.group("name"), m.group("ret")
        if not m.group("dev"):
            issues.append(f"{name}() is missing the __DEVICE__ qualifier")
        if name == "transform" and ret not in ("float3", "float4"):
            issues.append(f"transform() must return float3 or float4, not {ret}")
        if name == "transition" and ret != "float4":
            issues.append(f"transition() must return float4, not {ret}")
    open_braces, close_braces = text.count("{"), text.count("}")
    if open_braces != close_braces:
        issues.append(
            f"unbalanced braces: {open_braces} '{{' vs {close_braces} '}}' — DCTL will fail to compile"
        )
    if re.search(r"\bsystem\s*\(", text):
        issues.append("banned call 'system(' present — DCTL must be pure compute")
    return (not issues, issues)


def _dctl_warnings(source: str) -> list[str]:
    """Float literals without an ``f`` suffix are doubles and can fail to compile on some GPUs."""
    out: list[str] = []
    for n, line in enumerate(_strip(source).splitlines(), start=1):
        if "DEFINE_UI" in line or "DEFINE_ACES" in line:
            continue
        for m in _FLOAT_LITERAL.finditer(line):
            out.append(f"line {n}: float literal '{m.group(0)}' has no 'f' suffix")
    return out


@mcp.tool
@safe_resolve_call
def cutmaster_validate_dctl_source(c_source: str) -> str:
    """Lint DCTL C source before installing.

    Checks: exactly one ``transform()`` (returns float3 or float4) or
    ``transition()`` (returns float4) entry function with ``__DEVICE__``,
    balanced braces and no ``system(`` calls, all ignoring comments and string
    literals. ``DEFINE_ACES_PARAM`` and ``DEFINE_ACES_V2_PARAM`` lines are
    accepted. ``warnings`` lists float literals without an ``f`` suffix.
    """
    if not c_source:
        raise ValueError("c_source is empty.")
    valid, issues = _validate_dctl(c_source)
    return json.dumps(
        {"valid": valid, "issues": issues, "warnings": _dctl_warnings(c_source)}, indent=2
    )


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------

_UI_WIDGETS = {
    "DCTLUI_SLIDER_FLOAT": 64,
    "DCTLUI_SLIDER_INT": 64,
    "DCTLUI_VALUE_BOX": 64,
    "DCTLUI_CHECK_BOX": 64,
    "DCTLUI_COMBO_BOX": 64,
    "DCTLUI_COLOR_PICKER": 5,
}
_PLACEHOLDER = re.compile(r"\{\{([A-Z_]+)\}\}")


@mcp.tool
@safe_resolve_call
def cutmaster_list_dctl_templates() -> str:
    """List the bundled DCTL scaffolds you can render via ``render_dctl_template``."""
    payload = {
        tid: {
            "description": meta["description"],
            "params": meta["params"],
            "required": meta["required"],
        }
        for tid, meta in _BUNDLED_TEMPLATES.items()
    }
    return json.dumps({"templates": payload, "count": len(payload)}, indent=2)


def _ui_params_lines(value: str) -> list[str]:
    """One ``DEFINE_UI_PARAMS(...)`` per non-empty line of ``value``; limits from the README."""
    counts: dict[str, int] = {}
    lines: list[str] = []
    for raw in value.splitlines():
        args = raw.strip()
        if not args:
            continue
        parts = [p.strip() for p in args.split(",")]
        if len(parts) < 4 or parts[2] not in _UI_WIDGETS:
            raise InvalidAddress(
                f"UI_PARAMS line {args!r}: expected 'variable, Label, DCTLUI_<widget>, default[, min, max, step]'."
            )
        counts[parts[2]] = counts.get(parts[2], 0) + 1
        if counts[parts[2]] > _UI_WIDGETS[parts[2]]:
            raise InvalidAddress(
                f"UI_PARAMS: more than {_UI_WIDGETS[parts[2]]} controls of type {parts[2]}."
            )
        lines.append(f"DEFINE_UI_PARAMS({args})")
    return lines


def _render_template(tid: str, params: dict) -> str:
    if tid not in _BUNDLED_TEMPLATES:
        raise ValueError(f"Unknown template '{tid}'. Allowed: {sorted(_BUNDLED_TEMPLATES)}.")
    meta = _BUNDLED_TEMPLATES[tid]
    unknown = sorted(set(params) - set(meta["params"]))
    if unknown:
        raise ValueError(f"Unknown params for '{tid}': {unknown}. Allowed: {meta['params']}.")
    missing = [p for p in meta["required"] if p not in params]
    if missing:
        raise ValueError(f"Missing params for '{tid}': {missing}")
    body = (_TEMPLATE_DIR / meta["file"]).read_text(encoding="utf-8")
    ui = _ui_params_lines(str(params.get("UI_PARAMS", ""))) if "UI_PARAMS" in meta["params"] else []
    out: list[str] = []
    for line in body.splitlines():
        if line.strip() == "DEFINE_UI_PARAMS({{UI_PARAMS}})":
            out.extend(ui)  # nothing at all when no controls were asked for
        else:
            out.append(line)
    text = "\n".join(out) + "\n"
    values = {k: str(v) for k, v in params.items() if k != "UI_PARAMS"}
    return _PLACEHOLDER.sub(lambda m: values.get(m.group(1), m.group(0)), text)


@mcp.tool
@safe_resolve_call
def cutmaster_render_dctl_template(
    template_id: str,
    params: dict | None = None,
    output_path: str = "",
) -> str:
    """Render a bundled DCTL scaffold with ``params`` substituted in.

    Most templates take zero ``params``; ``identity`` accepts an optional
    ``UI_PARAMS``: one control per line, each line the arguments of a
    ``DEFINE_UI_PARAMS`` call (``variable, Label, DCTLUI_SLIDER_FLOAT, default,
    min, max, step``; at most 64 controls of each of the first five widget
    types and 5 colour pickers). With none, the ``DEFINE_UI_PARAMS`` line is
    left out. Unknown params are refused.

    Args:
        template_id: ``identity`` / ``lift_gamma_gain`` /
            ``single_axis_curve`` / ``false_color`` / ``gamut_clip``.
        params: Substitution dict (empty for most templates).
        output_path: Optional absolute path. Empty = return source only.
            Checked by the output-path policy.
    """
    source = _render_template(template_id, params or {})
    valid, issues = _validate_dctl(source)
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
            "warnings": _dctl_warnings(source),
            "source": source,
            "written": written,
            "path": written_path,
        },
        indent=2,
    )


# ---------------------------------------------------------------------------
# Resolve bridge — apply a DCTL to a node
# ---------------------------------------------------------------------------


def _find_dctl(dctl_name: str) -> Path:
    """The one ``.dctl`` named ``dctl_name`` under the user and system directories.

    A bare name is searched recursively; several matches raise ``AmbiguousAddress``
    listing them, to be settled with a relative path such as ``Custom/name``.
    """
    needle = _dctl_needle(dctl_name)
    found: list[Path] = []
    for directory in (_user_dctl_dir(), _system_dctl_dir()):
        if not directory.is_dir():
            continue
        direct = directory / needle
        if direct.is_file() and is_within(direct, directory):
            found.append(direct)
        elif "/" not in needle.replace("\\", "/"):
            found.extend(p for p in sorted(directory.rglob(needle)) if is_within(p, directory))
    if not found:
        raise AddressNotFound(
            f"DCTL '{needle}' not found in user or system search paths.", unresolved=[needle]
        )
    if len(found) > 1:
        raise AmbiguousAddress(
            f"{len(found)} DCTLs match '{needle}': {[str(p) for p in found]}. "
            "Name one with a relative path such as 'Custom/name'.",
            candidates=[str(p) for p in found],
        )
    return found[0]


@mcp.tool
@safe_resolve_call
def cutmaster_apply_dctl_to_node(
    node_index: int,
    dctl_name: str,
    track_type: str = "video",
    track_index: int = 1,
    item_index: int = 1,
    layer_index: int = 1,
    timeline_item_id: str = "",
    timeline: str = "",
) -> str:
    """Apply a DCTL to a colour-graph node through ``Graph.SetLUT``, and read it back.

    Resolves the DCTL by name across the user and system DCTL dirs (several
    matches are an error: give a relative path). ``SetLUT`` is tried with the
    path as given, after ``Project.RefreshLUTList()``, and last with a byte copy
    staged under the master LUT folder's ``MCP/`` directory (that folder may
    need administrator rights; the error then says so and gives the copy
    command). The result is checked with ``GetLUT``.

    Measured on 21.2.1.7: ``SetLUT`` returns False for an absolute path into the
    per-user LUT folder and for a path relative to it, so the staged ``MCP/<name>``
    form is the one that applies (the staged copy stays in the master folder).

    A DCTL applied this way runs as a LUT with its ``DEFINE_UI_PARAMS`` at their
    defaults and no controls; the controls exist only in the ResolveFX DCTL
    plugin.

    Args:
        item_index: 1-based item position on the track. Ignored with ``timeline_item_id``.
        node_index: 1-based node index on the clip's colour graph.
        dctl_name: DCTL filename (with or without ``.dctl``), or a relative path.
        track_type / track_index / item_index / layer_index: target clip
            + node-stack layer; or pass ``timeline_item_id``.
    """
    found = _find_dctl(dctl_name)
    _, project, _ = _boilerplate()
    item = locate_item(
        project,
        track_type,
        track_index,
        item_index,
        timeline_item_id=timeline_item_id,
        timeline=timeline,
    )
    graph = resolve_graph(project, item, layer_index=layer_index)
    outcome = require_lut_applied(set_lut_staged(graph, node_index, str(found), project=project))
    return json.dumps(
        {
            "applied": True,
            "node_index": node_index,
            "dctl": found.name,
            "path": str(found),
            "set_form": outcome["set_form"],
            "readback": outcome["readback"],
            "verified": outcome["verified"],
            "note": "Runs as a LUT: DEFINE_UI_PARAMS stay at their defaults.",
        },
        indent=2,
    )
