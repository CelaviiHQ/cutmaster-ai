"""DCTL authoring — list / read / install / validate / template-render.

A DCTL is a CUDA-flavoured C source file (``.dctl``) Resolve picks up
from a known LUT/DCTL directory. Same shape as the Fuse plugin module:

- Read-only inspectors (``list_dctls`` / ``get_dctl_search_paths`` /
  ``read_dctl``).
- Write ops confined to the user-level DCTL directory.
- Source validation (``validate_dctl_source``) — checks for the required
  ``transform`` signature.
- ``validate_dctl_native`` (Resolve's own checker) and ``encrypt_dctl`` (21.1+).
- Bundled templates (``identity``, ``lift_gamma_gain``, ``single_axis_curve``,
  ``false_color``, ``gamut_clip``, ``transform_alpha``, ``transition``, ``matrix``,
  ``lut_apply``, ``aces_idt``, ``aces_odt``).
- ``category`` ``lut`` | ``aces_idt`` | ``aces_odt`` on install, list, read and remove;
  ``.dctle`` (encrypted) files are listed and installed but never read.
- Files this module writes carry a ``// @cutmaster-dctl`` marker so an agent can be
  confined to them (``managed_only``, ``require_marker``).
- ``apply_dctl_to_node`` — bridges to Resolve's LUT setter by resolving
  a DCTL by name and calling ``cutmaster_set_lut`` under the hood.

Verified live on macOS — see ``api_verification.md``.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
from datetime import datetime
from pathlib import Path

from ..config import mcp
from ..errors import (
    AddressNotFound,
    AmbiguousAddress,
    InvalidAddress,
    ResolveError,
    ResolveNotRunning,
    TrapRefused,
    WriteNotApplied,
    _requires_method,
    api_has,
    safe_resolve_call,
)
from ..resolve import _boilerplate, get_resolve, resolve_process_state
from ..utils.paths import confine_output_path, is_within
from ..utils.plugin_paths import check_name, check_relative, confine_source, user_target
from .color import resolve_graph
from .fusion import locate_item
from .lut_registry import require_lut_applied, set_lut_staged

_TEMPLATE_DIR = Path(__file__).resolve().parent / "_dctl_templates"

_IDENTITY_3X3 = {f"M{r}{c}": float(r == c) for r in range(3) for c in range(3)}

# Per template: ``params`` (all accepted keys), ``required``, ``kinds`` (how a value is checked
# and written: ``float`` gets the DCTL ``f`` suffix, ``number`` is plain, ``int``, ``path``,
# ``choice`` maps through ``choices``), ``defaults`` and the install ``category``.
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
    "transform_alpha": {
        "file": "transform_alpha.dctl",
        "description": "float4 transform with the alpha-mode tag (19.1+); runs in the ResolveFX DCTL plugin.",
        "params": ["ALPHA_MODE", "ALPHA_GAIN"],
        "required": [],
        "kinds": {"ALPHA_MODE": "choice", "ALPHA_GAIN": "number"},
        "choices": {"ALPHA_MODE": {"straight": "STRAIGHT", "premultiply": "PREMULTIPLY"}},
        "defaults": {"ALPHA_MODE": "straight", "ALPHA_GAIN": 1.0},
    },
    "transition": {
        "file": "transition.dctl",
        "description": "float4 transition reading TRANSITION_PROGRESS; used from the OpenFX DCTL Transition plugin.",
        "params": [],
        "required": [],
    },
    "matrix": {
        "file": "matrix.dctl",
        "description": "3x3 colour matrix constants M00..M22 (row, column); identity by default.",
        "params": list(_IDENTITY_3X3),
        "required": [],
        "kinds": dict.fromkeys(_IDENTITY_3X3, "float"),
        "defaults": _IDENTITY_3X3,
    },
    "lut_apply": {
        "file": "lut_apply.dctl",
        "description": "Wrap an external .cube (absolute or relative to the DCTL) with a mix slider.",
        "params": ["LUT_PATH"],
        "required": [],
        "kinds": {"LUT_PATH": "path"},
        "defaults": {"LUT_PATH": "YourLut.cube"},
    },
    "aces_idt": {
        "file": "aces_idt.dctl",
        "description": "ACES IDT; PARAMETRIC v1 | v2 | none. Installs in category aces_idt (restart Resolve).",
        "params": ["PARAMETRIC", "EOTF"],
        "required": [],
        "kinds": {"PARAMETRIC": "choice", "EOTF": "int"},
        "choices": {"PARAMETRIC": {"v1": "v1", "v2": "v2", "none": "none"}},
        "defaults": {"PARAMETRIC": "v1", "EOTF": 0},
        "category": "aces_idt",
    },
    "aces_odt": {
        "file": "aces_odt.dctl",
        "description": "ACES ODT; PARAMETRIC v1 | v2 | none. Installs in category aces_odt (restart Resolve).",
        "params": ["PARAMETRIC", "EOTF"],
        "required": [],
        "kinds": {"PARAMETRIC": "choice", "EOTF": "int"},
        "choices": {"PARAMETRIC": {"v1": "v1", "v2": "v2", "none": "none"}},
        "defaults": {"PARAMETRIC": "v1", "EOTF": 0},
        "category": "aces_odt",
    },
}

#: Install categories: ``lut`` is the user LUT folder; the ACES folders are scanned at startup only.
CATEGORIES = ("lut", "aces_idt", "aces_odt")
_ACES_SUBDIR = {"aces_idt": "IDT", "aces_odt": "ODT"}

#: Comment stamped on files this module writes; ``managed_only`` and ``require_marker`` read it.
MARKER = "// @cutmaster-dctl"
_MARKER_SCAN_BYTES = 512
_DCTL_SUFFIXES = (".dctl", ".dctle")


def _check_category(category: str) -> str:
    if category not in CATEGORIES:
        raise InvalidAddress(f"category '{category}' must be one of {list(CATEGORIES)}.")
    return category


def _support_dir() -> Path:
    """The folder holding ``LUT`` and ``ACES Transforms`` (with the env override: the override itself)."""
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
        )
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA", "")
        return Path(appdata) / "Blackmagic Design" / "DaVinci Resolve" / "Support"
    return Path.home() / ".local" / "share" / "DaVinciResolve"


def _user_dctl_dir(category: str = "lut") -> Path:
    """User folder for ``category``; the LUT folder is the override itself, the ACES ones sit inside it."""
    _check_category(category)
    if category == "lut":
        if os.environ.get("CUTMASTER_DCTL_DIR"):
            return _support_dir()
        return _support_dir() / "LUT"
    return _support_dir() / "ACES Transforms" / _ACES_SUBDIR[category]


def _system_dctl_dir() -> Path:
    if sys.platform == "darwin":
        return Path("/Library/Application Support/Blackmagic Design/DaVinci Resolve/LUT")
    if sys.platform == "win32":
        program_data = os.environ.get("PROGRAMDATA", "C:/ProgramData")
        return Path(program_data) / "Blackmagic Design" / "DaVinci Resolve" / "LUT"
    return Path("/opt/resolve/LUT")


def _system_dir_for(category: str = "lut") -> Path:
    if category == "lut":
        return _system_dctl_dir()
    return _system_dctl_dir().parent / "ACES Transforms" / _ACES_SUBDIR[category]


def _is_managed(path: Path) -> bool:
    """True when the file's first 512 bytes carry the marker (an encrypted file never does)."""
    if path.suffix.lower() == ".dctle":
        return False
    try:
        with open(path, "rb") as fh:
            return MARKER.encode() in fh.read(_MARKER_SCAN_BYTES)
    except OSError:
        return False


def stamp_marker(text: str) -> str:
    """``text`` with the marker comment as its first line, unless it already carries one."""
    if MARKER in text[:_MARKER_SCAN_BYTES]:
        return text
    return f"{MARKER}\n{text}"


# ---------------------------------------------------------------------------
# Inspectors
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_get_dctl_search_paths() -> str:
    """Return the user + system DCTL directories, and the ACES IDT / ODT folders, for this platform."""
    payload: dict = {
        "user_dir": str(_user_dctl_dir()),
        "user_dir_exists": _user_dctl_dir().is_dir(),
        "system_dir": str(_system_dctl_dir()),
        "system_dir_exists": _system_dctl_dir().is_dir(),
        "platform": sys.platform,
    }
    for cat in ("aces_idt", "aces_odt"):
        d = _user_dctl_dir(cat)
        payload[f"{cat}_dir"] = str(d)
        payload[f"{cat}_dir_exists"] = d.is_dir()
    return json.dumps(payload, indent=2)


def _list_dir(directory: Path, managed_only: bool = False) -> list[dict]:
    if not directory.is_dir():
        return []
    out: list[dict] = []
    for entry in directory.rglob("*"):
        if entry.suffix.lower() not in _DCTL_SUFFIXES or not entry.is_file():
            continue
        rel = entry.relative_to(directory)
        if "ACES Transforms" in rel.parts:
            continue  # a user folder that holds the ACES folders (env override) is not a LUT listing
        managed = _is_managed(entry)
        if managed_only and not managed:
            continue
        out.append(
            {
                "name": entry.name,
                "relative": str(rel),
                "path": str(entry),
                "size_bytes": entry.stat().st_size,
                "encrypted": entry.suffix.lower() == ".dctle",
                "managed": managed,
            }
        )
    out.sort(key=lambda x: x["relative"])
    return out


@mcp.tool
@safe_resolve_call
def cutmaster_list_dctls(category: str = "lut", managed_only: bool = False) -> str:
    """List every ``.dctl`` and encrypted ``.dctle`` in the user and system folders (recursive).

    Args:
        category: ``lut`` (default), ``aces_idt`` or ``aces_odt``.
        managed_only: Only files carrying the ``@cutmaster-dctl`` marker (written by these tools).
    """
    _check_category(category)
    return json.dumps(
        {
            "category": category,
            "user": _list_dir(_user_dctl_dir(category), managed_only),
            "system": _list_dir(_system_dir_for(category), managed_only),
        },
        indent=2,
    )


def _dctl_needle(name: str) -> str:
    """``name`` with a ``.dctl`` suffix unless it already has ``.dctl`` or ``.dctle``.

    Refuses an absolute name, a drive letter or ``..``.
    """
    if not isinstance(name, str) or not name.strip():
        raise InvalidAddress("name is required.")
    needle = name if name.lower().endswith(_DCTL_SUFFIXES) else name + ".dctl"
    return check_relative(needle, "DCTL name")


@mcp.tool
@safe_resolve_call
def cutmaster_read_dctl(name: str, category: str = "lut") -> str:
    """Return the C source of a DCTL by name.

    Looks in the user dir then the system dir of ``category`` (``lut``, ``aces_idt``,
    ``aces_odt``). Supports nested names via ``subfolder/name``. An absolute name or a
    ``..`` is refused, and so is a path that resolves outside the search directory. An
    encrypted ``.dctle`` is reported as not readable, never returned as bytes.
    """
    _check_category(category)
    needle = _dctl_needle(name)
    needles = [needle]
    if not name.lower().endswith(_DCTL_SUFFIXES):
        needles.append(needle[: -len(".dctl")] + ".dctle")
    for directory in (_user_dctl_dir(category), _system_dir_for(category)):
        for n in needles:
            candidate = directory / n
            if not (is_within(candidate, directory) and candidate.is_file()):
                continue
            if candidate.suffix.lower() == ".dctle":
                return f"encrypted, not readable: {candidate.name}"
            return candidate.read_text(encoding="utf-8", errors="replace")
    raise AddressNotFound(
        f"DCTL '{needle}' not found in user or system {category} paths.", unresolved=[needle]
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


def _suffix_of(path: Path) -> str:
    return ".dctle" if path.suffix.lower() == ".dctle" else ".dctl"


@mcp.tool
@safe_resolve_call
def cutmaster_install_dctl(
    source_path: str,
    subfolder: str = "",
    name: str = "",
    overwrite: bool = False,
    refresh: bool = True,
    category: str = "lut",
) -> str:
    """Copy a ``.dctl`` (or encrypted ``.dctle``) from disk into the user-level DCTL directory.

    A DCTL is GPU compute code with no access to the operating system, so unlike
    Fuses and scripts this install is not gated by ``CUTMASTER_DISABLE_CODE_EXECUTION``.
    A ``.dctl`` is stamped with a ``// @cutmaster-dctl`` first line (see ``managed_only``).

    An existing file of that name is refused unless ``overwrite`` is true. For
    ``category="lut"`` and a running Resolve with a project open, ``RefreshLUTList()``
    is called. ``lifecycle`` says what is left to do: ``refresh_lut_list`` for a new
    file; ``reset_in_inspector`` when a file was replaced (press Reset on the DCTL
    combo box in the ResolveFX DCTL plugin; a compile error shows only as a "DCTL Build
    Error" dialog in the UI); ``restart_resolve`` for ``aces_idt`` / ``aces_odt``, which
    Resolve scans at startup only.

    The source file is checked by the output-path policy
    (``CUTMASTER_OUTPUT_POLICY``: warn by default, enforce on request).

    Args:
        source_path: Absolute path to the source ``.dctl`` or ``.dctle``.
        subfolder: Optional subdirectory under the user dir (e.g. ``Custom``). Must not contain ``..``.
        name: Destination filename without extension. Empty = source stem.
        overwrite: Replace an existing file of that name.
        refresh: Call ``RefreshLUTList()`` after the copy (best effort, ``lut`` only).
        category: ``lut`` (default), ``aces_idt`` or ``aces_odt``.
    """
    _check_category(category)
    src_suffix = Path(source_path).suffix.lower()
    suffix = ".dctle" if src_suffix == ".dctle" else ".dctl"
    src = confine_source(source_path, suffix)
    dest = user_target(_user_dctl_dir(category), name.strip() or src.stem, suffix, subfolder)
    existed = dest.exists()
    if existed and not overwrite:
        raise WriteNotApplied(
            f"'{dest}' already exists; pass overwrite=true to replace it.", code="ALREADY_EXISTS"
        )
    data = src.read_bytes()
    warnings: list[str] = []
    if suffix == ".dctl":
        data = stamp_marker(data.decode("utf-8", errors="replace")).encode("utf-8")
        if category != "lut" and not re.search(rb"DEFINE_ACES(_V2)?_PARAM", data):
            warnings.append(
                "no DEFINE_ACES_PARAM / DEFINE_ACES_V2_PARAM found; Resolve will not treat this as ACES"
            )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    if not dest.is_file() or dest.read_bytes() != data:
        raise WriteNotApplied(f"'{dest}' is missing or differs from the source after the copy.")
    aces = category != "lut"
    refreshed = _refresh_lut_list() if refresh and not aces else None
    lifecycle = (
        "restart_resolve" if aces else ("reset_in_inspector" if existed else "refresh_lut_list")
    )
    result = {
        "installed": True,
        "path": str(dest),
        "category": category,
        "overwritten": existed,
        "lifecycle": lifecycle,
        "lut_list_refreshed": refreshed,
    }
    if warnings:
        result["warnings"] = warnings
    return json.dumps(result, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_remove_dctl(
    name: str, subfolder: str = "", category: str = "lut", require_marker: bool = False
) -> str:
    """Remove a user-level DCTL (``.dctl``, else ``.dctle``). System DCTLs are untouchable.

    Args:
        name: Name with or without extension.
        subfolder: Optional subdirectory under the user dir.
        category: ``lut`` (default), ``aces_idt`` or ``aces_odt``; ACES files stay loaded until Resolve restarts.
        require_marker: Refuse unless the file carries the ``@cutmaster-dctl`` marker
            (an encrypted ``.dctle`` never does).
    """
    _check_category(category)
    base = _user_dctl_dir(category)
    explicit = name.lower().endswith(_DCTL_SUFFIXES)
    suffixes = (Path(name).suffix.lower(),) if explicit else _DCTL_SUFFIXES
    stem = name[: -len(suffixes[0])] if explicit else name
    target = None
    for sfx in suffixes:
        cand = user_target(base, stem, sfx, subfolder)
        if cand.is_file():
            target = cand
            break
    if target is None:
        raise AddressNotFound(
            f"User-level DCTL '{stem}' not found in {base / subfolder if subfolder else base}."
        )
    if require_marker and not _is_managed(target):
        raise WriteNotApplied(
            f"'{target.name}' has no {MARKER} marker; refused because require_marker is set.",
            code="NOT_MANAGED",
            category="refused",
        )
    target.unlink()
    if target.exists():
        raise WriteNotApplied(f"'{target}' is still present after removal.")
    result = {"removed": True, "path": str(target), "category": category}
    if category != "lut":
        result["lifecycle"] = "restart_resolve"
    return json.dumps(result, indent=2)


# ---------------------------------------------------------------------------
# Resolve's own checker and encryption (21.1+)
# ---------------------------------------------------------------------------


def _resolve_app():
    resolve = get_resolve()
    if not resolve:
        raise ResolveNotRunning("DaVinci Resolve is not running.")
    return resolve


@mcp.tool
@safe_resolve_call
def cutmaster_validate_dctl_native(source: str) -> str:
    """Check DCTL source with Resolve's own ``ValidateDCTL`` (needs Resolve 21.1+).

    Returns ``{valid, error}``; ``error`` is Resolve's text, unchanged. It reads the
    source layout: a function collapsed onto one line can answer "main DCTL function does
    not have return value" although it returns, so lay the source out across lines. The
    source is a string, so an ``#include`` of a sibling file cannot resolve; a
    ``DEFINE_LUT`` path is not checked. For an offline lint use ``cutmaster_validate_dctl_source``.

    Args:
        source: The DCTL C source.
    """
    if not isinstance(source, str) or not source.strip():
        raise InvalidAddress("source is empty.")
    resolve = _resolve_app()
    _requires_method(resolve, "ValidateDCTL", "21.1")
    answer = resolve.ValidateDCTL(source)
    if answer is not None and not isinstance(answer, str):
        raise ResolveError(
            f"ValidateDCTL returned {type(answer).__name__} ({answer!r}), expected None or a string.",
            code="UNEXPECTED_RETURN",
        )
    return json.dumps({"valid": answer is None, "error": answer}, indent=2)


def _iso_expiry(expiry: str) -> str | None:
    """``expiry`` as given when it is an ISO 8601 timestamp; None for an empty value."""
    if not expiry or not expiry.strip():
        return None
    try:
        datetime.fromisoformat(expiry.strip())
    except ValueError:
        raise InvalidAddress(
            f"expiry '{expiry}' is not an ISO 8601 timestamp (e.g. 2030-01-01T00:00:00Z)."
        ) from None
    return expiry.strip()


@mcp.tool
@safe_resolve_call
def cutmaster_encrypt_dctl(
    source_path: str,
    name: str = "",
    expiry: str = "",
    output_folder: str = "",
    overwrite: bool = False,
) -> str:
    """Write an encrypted ``<name>.dctle`` copy of a ``.dctl`` with Resolve's ``EncryptDCTL`` (21.1+).

    Resolve appends ``.dctle`` itself, so ``name`` is the stem (a trailing ``.dctle`` is
    dropped). An empty ``expiry`` means no expiry (Resolve rejects an empty string, so
    None is sent); otherwise an ISO 8601 timestamp. ``output_folder`` is always passed to
    Resolve (its own default is the home folder); empty means the user LUT folder, where
    the file is listed after ``RefreshLUTList``. An existing target is refused unless
    ``overwrite``. The result cannot be read back: an encrypted file is never returned as text.

    Args:
        source_path: Absolute path to the ``.dctl`` to encrypt.
        name: Output stem. Empty = source stem.
        expiry: ISO 8601 expiry, or empty.
        output_folder: Directory to write to (checked by the output-path policy). Empty = user LUT folder.
        overwrite: Replace an existing ``.dctle`` of that name.
    """
    src = confine_source(source_path, ".dctl")
    stem = name.strip() or src.stem
    if stem.lower().endswith(".dctle"):
        stem = stem[: -len(".dctle")]
    check_name(stem, "encrypted DCTL name")
    when = _iso_expiry(expiry)
    user_dir = _user_dctl_dir()
    folder = Path(confine_output_path(output_folder)) if output_folder.strip() else user_dir
    target = folder / f"{stem}.dctle"
    if target.exists() and not overwrite:
        raise WriteNotApplied(
            f"'{target}' already exists; pass overwrite=true to replace it.", code="ALREADY_EXISTS"
        )
    resolve = _resolve_app()
    _requires_method(resolve, "EncryptDCTL", "21.1")
    folder.mkdir(parents=True, exist_ok=True)
    ok = resolve.EncryptDCTL(str(src), {"Name": stem, "Expiry": when, "OutputFolder": str(folder)})
    if not ok or not target.is_file() or target.stat().st_size == 0:
        raise WriteNotApplied(
            f"EncryptDCTL returned {ok!r} and '{target}' "
            f"{'is empty' if target.is_file() else 'was not written'}."
        )
    refreshed = _refresh_lut_list() if folder.resolve() == user_dir.resolve() else None
    return json.dumps(
        {
            "encrypted": True,
            "path": str(target),
            "size_bytes": target.stat().st_size,
            "expiry": when,
            "lut_list_refreshed": refreshed,
        },
        indent=2,
    )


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
    open_parens = 0  # a DEFINE_ACES_* call spans several lines
    for n, line in enumerate(_strip(source).splitlines(), start=1):
        if open_parens > 0 or "DEFINE_ACES" in line:
            open_parens = max(0, open_parens + line.count("(") - line.count(")"))
            continue
        if "DEFINE_UI" in line:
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
_PLACEHOLDER = re.compile(r"\{\{([A-Z][A-Z0-9_]*)\}\}")

_ACES_PRIMARIES = "{ 0.68000, 0.32000, 0.26500, 0.69000, 0.15000, 0.06000, 0.31270, 0.32900 }"


def _aces_tokens(tid: str, values: dict) -> dict:
    """``ACES_DEFINE`` and ``ACES_BODY`` for the ``aces_idt`` / ``aces_odt`` templates.

    The parametric values are Blackmagic's P3-D65 samples (README section IV): v1 108 nits,
    v2 625 nits. An IDT runs ``AcesInvOutputTransform``, an ODT ``AcesOutputTransform``.
    """
    mode, eotf = values["PARAMETRIC"], int(values["EOTF"])
    top = 6 if mode == "v2" else 5
    if not 0 <= eotf <= top:
        raise InvalidAddress(f"EOTF {eotf} is outside 0..{top} for parametric '{mode}'.")
    idt = tid == "aces_idt"
    if mode == "none":
        return {
            "ACES_DEFINE": "DEFINE_ACES_PARAM(IS_PARAMETRIC_ACES_TRANSFORM: 0)",
            "ACES_BODY": "return make_float3(p_R, p_G, p_B);",
        }
    call = "AcesInvOutputTransform" if idt else "AcesOutputTransform"
    body = f"const float3 result = {call}(p_R, p_G, p_B);\n    return result;"
    if mode == "v1":
        define = (
            "DEFINE_ACES_PARAM(Y_MIN: 0.0001,\n"
            "                  Y_MID: 7.2,\n"
            "                  Y_MAX: 108.0,\n"
            f"                  DISPLAY_PRI: {_ACES_PRIMARIES},\n"
            f"                  LIMITING_PRI: {_ACES_PRIMARIES},\n"
            f"                  EOTF: {eotf},\n"
            f"                  INVERSE_EOTF: {eotf},\n"
            "                  SURROUND: 0,\n"
            "                  STRETCH_BLACK: 1,\n"
            "                  D60_SIM: 0,\n"
            "                  LEGAL_RANGE: 0)"
        )
    else:
        define = (
            "DEFINE_ACES_V2_PARAM(PEAK_LUMINANCE: 625.0,\n"
            "                     LINEAR_SCALE_FACTOR: 0.48,\n"
            f"                     LIMITING_PRI: {_ACES_PRIMARIES},\n"
            "                     ENCODING_PRI: { 1.000, 0.000, 0.000, 1.000, 0.000, 0.000, 0.333, 0.333 },\n"
            f"                     EOTF: {eotf},\n"
            "                     IS_SCALE_WHITE: 0)"
        )
    return {"ACES_DEFINE": define, "ACES_BODY": body}


_DERIVE = {"aces_idt": _aces_tokens, "aces_odt": _aces_tokens}


@mcp.tool
@safe_resolve_call
def cutmaster_list_dctl_templates() -> str:
    """List the bundled DCTL scaffolds you can render via ``render_dctl_template``."""
    payload = {
        tid: {
            "description": meta["description"],
            "params": meta["params"],
            "required": meta["required"],
            "defaults": meta.get("defaults", {}),
            "category": meta.get("category", "lut"),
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


def _number(key: str, raw) -> float:
    try:
        value = float(str(raw).strip())
    except ValueError:
        raise InvalidAddress(f"{key} {raw!r} is not a number.") from None
    if not math.isfinite(value):
        raise InvalidAddress(f"{key} {raw!r} is not a finite number.")
    return value


def _coerce_param(tid: str, meta: dict, key: str, raw) -> str:
    """The text substituted for ``{{key}}`` after the check its kind asks for."""
    kind = meta.get("kinds", {}).get(key)
    if kind == "float":
        text = f"{_number(key, raw):.9g}"
        return (text if any(c in text for c in ".en") else text + ".0") + "f"
    if kind == "number":
        text = f"{_number(key, raw):.9g}"
        return text if any(c in text for c in ".en") else text + ".0"
    if kind == "int":
        value = _number(key, raw)
        if value != int(value):
            raise InvalidAddress(f"{key} {raw!r} is not a whole number.")
        return str(int(value))
    if kind == "choice":
        choices = meta["choices"][key]
        pick = str(raw).strip().lower()
        if pick not in choices:
            raise InvalidAddress(f"{key} {raw!r} must be one of {sorted(choices)}.")
        return choices[pick]
    if kind == "path":
        text = str(raw).strip()
        if not text.lower().endswith(".cube"):
            raise InvalidAddress(f"{key} {raw!r} must name a .cube file.")
        if any(c in text for c in '\r\n\x00(),"') or any(ord(c) < 32 for c in text):
            raise InvalidAddress(
                f"{key} {raw!r} may not contain newlines, quotes, commas or parentheses."
            )
        return text
    return str(raw)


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
    merged = {**meta.get("defaults", {}), **{k: v for k, v in params.items() if k != "UI_PARAMS"}}
    values = {k: _coerce_param(tid, meta, k, v) for k, v in merged.items()}
    derive = _DERIVE.get(tid)
    if derive:
        values.update(derive(tid, values))
    return _PLACEHOLDER.sub(lambda m: values.get(m.group(1), m.group(0)), text)


@mcp.tool
@safe_resolve_call
def cutmaster_render_dctl_template(
    template_id: str,
    params: dict | None = None,
    output_path: str = "",
) -> str:
    """Render a bundled DCTL scaffold with ``params`` substituted in.

    ``cutmaster_list_dctl_templates`` gives each template's params, defaults and
    install ``category``; unknown params are refused. ``identity`` takes an optional
    ``UI_PARAMS``: one control per line, each line the arguments of a
    ``DEFINE_UI_PARAMS`` call (``variable, Label, DCTLUI_SLIDER_FLOAT, default,
    min, max, step``; at most 64 controls of each of the first five widget types
    and 5 colour pickers). ``matrix`` takes ``M00``..``M22``, ``lut_apply`` a
    ``LUT_PATH`` to a ``.cube``, ``transform_alpha`` ``ALPHA_MODE``
    (straight | premultiply), ``aces_idt`` / ``aces_odt`` ``PARAMETRIC``
    (v1 | v2 | none) and ``EOTF``. The result names the install ``category``
    (``aces_idt`` / ``aces_odt`` need ``cutmaster_install_dctl`` with that category).
    A file written with ``output_path`` carries the ``@cutmaster-dctl`` marker.

    Args:
        template_id: A key of ``cutmaster_list_dctl_templates``.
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
        path.write_text(stamp_marker(source), encoding="utf-8")
        written = True
        written_path = str(path)
    return json.dumps(
        {
            "template": template_id,
            "category": _BUNDLED_TEMPLATES[template_id].get("category", "lut"),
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


def _native_compile_error(resolve, path: Path) -> str | None:
    """Resolve's own compile error for a ``.dctl`` file, or ``None`` (valid, or not checkable).

    An encrypted ``.dctle`` cannot be read, and a Resolve older than 21.1 has no ``ValidateDCTL``.
    """
    if path.suffix.lower() != ".dctl" or not api_has(resolve, "ValidateDCTL"):
        return None
    source = path.read_text(encoding="utf-8", errors="replace")
    answer = resolve.ValidateDCTL(source)
    return answer.strip() if isinstance(answer, str) and answer.strip() else None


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
    validate: bool = True,
) -> str:
    """Apply a DCTL to a colour-graph node through ``Graph.SetLUT``, and read it back.

    A DCTL that does not compile is refused first (Resolve's ``ValidateDCTL``, 21.1+): on
    21.2.1.7 ``SetLUT`` returns True for it, ``GetLUT`` reads it back and Edit-page frame exports
    work, then the Color page opens a blocking "Error Processing DaVinci CTL" dialog and every
    scripting call returns None until someone clicks OK.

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
        validate: Check the source with ``ValidateDCTL`` first. ``False`` only for a valid
            source Resolve's checker rejects (it reads layout: a function on one line).
        track_type / track_index / item_index / layer_index: target clip
            + node-stack layer; or pass ``timeline_item_id``.
    """
    found = _find_dctl(dctl_name)
    resolve, project, _ = _boilerplate()
    error = _native_compile_error(resolve, found) if validate else None
    if error:
        raise TrapRefused(
            f"{found.name} does not compile ({error}); applying it would open a modal "
            "'Error Processing DaVinci CTL' dialog on the Color page that blocks Resolve.",
            symbol="Graph.SetLUT(DCTL compile error)",
            remediation="Fix the source (cutmaster_validate_dctl_native shows the error). "
            "validate=False skips this check for a valid file laid out on one line.",
        )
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
