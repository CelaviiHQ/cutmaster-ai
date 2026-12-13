"""Layout and preset tools — UI layout presets, burn-in presets, LUT list, keyframe mode."""

from __future__ import annotations

import json
import os

from ..config import mcp
from ..context import restoring_page
from ..errors import (
    AddressNotFound,
    InvalidAddress,
    ResolveError,
    ResolveNotRunning,
    WriteNotApplied,
    _requires_method,
    api_has,
    safe_resolve_call,
)
from ..resolve import _boilerplate, build_at_least, get_resolve, resolve_safe_dir_ex
from ..safety.destructive import register_destructive
from .render import _confined, _export_to_folder

register_destructive("cutmaster_delete_burn_in_preset", rating="medium")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve():
    resolve = get_resolve()
    if not resolve:
        raise ResolveNotRunning("DaVinci Resolve is not running.")
    return resolve


def _layout_names(resolve) -> list[str] | None:
    """``GetLayoutPresetList()`` (21.0.4+), or ``None`` on a build without it."""
    if not api_has(resolve, "GetLayoutPresetList"):
        return None
    return [str(n) for n in (resolve.GetLayoutPresetList() or [])]


def _require_existing_file(path: str, what: str) -> str:
    full = _confined(path)
    if not os.path.isfile(full):
        raise AddressNotFound(f"{what} file {full!r} does not exist.", unresolved=[path])
    return full


# ---------------------------------------------------------------------------
# Layout presets
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_save_layout_preset(name: str) -> str:
    """Save the current UI layout as a new preset.

    ``SaveLayoutPreset`` returns False when a preset with that name already
    exists.  Where the preset list is available (Resolve 21.0.4+) the name is
    checked first and an existing one is refused with a pointer to
    ``cutmaster_update_layout_preset`` (overwriting is destructive and belongs to
    that tool); the new name is read back from the list afterwards.

    Args:
        name: Preset name.
    """
    resolve = _resolve()
    names = _layout_names(resolve)
    if names is not None and name in names:
        raise ResolveError(
            f"a preset named {name!r} exists; use cutmaster_update_layout_preset to overwrite it.",
            code="PRESET_EXISTS",
            category="refused",
        )
    result = resolve.SaveLayoutPreset(name)
    if names is not None:
        if name not in (_layout_names(resolve) or []):
            raise WriteNotApplied(
                f"SaveLayoutPreset({name!r}) returned {result!r} but the name is not in the preset list."
            )
    elif not result:
        raise WriteNotApplied(
            f"Failed to save preset {name!r}: false can mean the name already exists "
            "(use cutmaster_update_layout_preset to overwrite it)."
        )
    return f"Layout preset '{name}' saved."


@mcp.tool
@safe_resolve_call
def cutmaster_load_layout_preset(name: str) -> str:
    """Load a UI layout preset (this moves the Resolve UI).

    Args:
        name: Preset name.
    """
    resolve = _resolve()
    names = _layout_names(resolve)
    if names is not None and name not in names:
        raise AddressNotFound(
            f"layout preset {name!r} not found. Available: {', '.join(names) or 'none'}.",
            unresolved=[name],
        )
    if not resolve.LoadLayoutPreset(name):
        raise WriteNotApplied(f"Failed to load preset '{name}'.")
    return f"Layout preset '{name}' loaded."


@mcp.tool
@safe_resolve_call
def cutmaster_update_layout_preset(name: str) -> str:
    """Overwrite an existing layout preset with the current UI state.

    Args:
        name: Preset name to update.
    """
    resolve = _resolve()
    names = _layout_names(resolve)
    if names is not None and name not in names:
        raise AddressNotFound(
            f"layout preset {name!r} not found. Available: {', '.join(names) or 'none'}.",
            unresolved=[name],
        )
    if not resolve.UpdateLayoutPreset(name):
        raise WriteNotApplied(f"Failed to update preset '{name}'.")
    return f"Layout preset '{name}' updated."


@mcp.tool
@safe_resolve_call
def cutmaster_delete_layout_preset(name: str) -> str:
    """Delete a layout preset.

    Args:
        name: Preset name to delete.
    """
    resolve = _resolve()
    result = resolve.DeleteLayoutPreset(name)
    names = _layout_names(resolve)
    if names is not None:
        if name in names:
            raise WriteNotApplied(f"layout preset {name!r} is still in the list after delete.")
    elif not result:
        raise WriteNotApplied(f"Failed to delete preset '{name}'.")
    return f"Layout preset '{name}' deleted."


@mcp.tool
@safe_resolve_call
def cutmaster_export_layout_preset(name: str, path: str) -> str:
    """Export a layout preset to a file (the exact file path given).

    The parent folder must exist.  The file is checked after the call and its
    real path returned.

    Args:
        name: Preset name to export.
        path: Output file path.
    """
    resolve = _resolve()
    parent, note = resolve_safe_dir_ex(os.path.dirname(os.path.expanduser(path)) or ".")
    if not os.path.isdir(parent):
        raise AddressNotFound(f"parent folder {parent!r} does not exist.", unresolved=[parent])
    full = _confined(os.path.join(parent, os.path.basename(path)))
    result = resolve.ExportLayoutPreset(name, full)
    if not (os.path.isfile(full) and os.path.getsize(full) > 0):
        raise WriteNotApplied(
            f"ExportLayoutPreset returned {result!r} but {full!r} does not exist."
        )
    out = {"exported": True, "export_file": full}
    if note:
        out["redirect"] = note
    return json.dumps(out, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_import_layout_preset(path: str, name: str = "") -> str:
    """Import a layout preset from a file.

    Args:
        path: Path to an existing preset file.
        name: Optional name override for the imported preset.
    """
    resolve = _resolve()
    full = _require_existing_file(path, "layout preset")
    before = _layout_names(resolve)
    result = resolve.ImportLayoutPreset(full, name) if name else resolve.ImportLayoutPreset(full)
    after = _layout_names(resolve)
    if before is not None and after is not None:
        new = [n for n in after if n not in before]
        if not new and not (name and name in after):
            raise WriteNotApplied(
                f"ImportLayoutPreset returned {result!r} but no new preset appeared."
            )
        return json.dumps({"imported": True, "new_presets": new, "path": full})
    if not result:
        raise WriteNotApplied("Failed to import preset.")
    return f"Layout preset imported from {full}."


@mcp.tool
@safe_resolve_call
def cutmaster_list_layout_presets() -> str:
    """List the UI layout preset names (needs Resolve 21.0.4).

    Use these names with ``cutmaster_load_layout_preset``, ``cutmaster_update_layout_preset``,
    ``cutmaster_delete_layout_preset`` and ``cutmaster_export_layout_preset``.
    """
    resolve = _resolve()
    _requires_method(resolve, "GetLayoutPresetList", "21.0.4")
    return json.dumps(_layout_names(resolve) or [], indent=2)


# ---------------------------------------------------------------------------
# Burn-in presets
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_import_burn_in_preset(path: str) -> str:
    """Import a burn-in preset from a file.

    Args:
        path: Path to an existing burn-in preset file.
    """
    resolve = _resolve()
    full = _require_existing_file(path, "burn-in preset")
    if not resolve.ImportBurnInPreset(full):
        raise WriteNotApplied("Failed to import burn-in preset.")
    return f"Burn-in preset imported from {full}."


@mcp.tool
@safe_resolve_call
def cutmaster_export_burn_in_preset(name: str, path: str) -> str:
    """Export a burn-in preset to ``<folder>/<name>.xml``.

    Resolve treats the path argument as a folder and writes ``<name>.xml``
    inside it, as render presets do (Blackmagic's stub describes a file path;
    the folder behaviour is upstream's measurement and the file is checked
    either way).  A path ending in ``.xml`` is reduced to its folder and the
    real file name is reported.

    Args:
        name: Burn-in preset name.
        path: Output folder, or a path ending in .xml (its folder is used).
    """
    resolve = _resolve()
    return json.dumps(_export_to_folder(resolve.ExportBurnInPreset, name, path), indent=2)


def _burn_in_names(resolve) -> list[str] | None:
    """``GetBurnInPresetList()`` (21.0.4+), or ``None`` on a build without it."""
    if not api_has(resolve, "GetBurnInPresetList"):
        return None
    return [str(n) for n in (resolve.GetBurnInPresetList() or [])]


@mcp.tool
@safe_resolve_call
def cutmaster_list_burn_in_presets() -> str:
    """List the burn-in preset names (needs Resolve 21.0.4)."""
    resolve = _resolve()
    _requires_method(resolve, "GetBurnInPresetList", "21.0.4")
    return json.dumps(_burn_in_names(resolve) or [], indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_load_burn_in_preset(name: str) -> str:
    """Make a burn-in preset the project's active one.

    Resolve accepts a missing name, so a True return is not proof: the name is checked
    against the preset list first (Resolve 21.0.4+), and there is no call that reads the
    active preset back, so the result says it is not verified. The per-clip variant is
    ``TimelineItem.LoadBurnInPreset``.

    Args:
        name: A preset from ``cutmaster_list_burn_in_presets`` (import one with
            ``cutmaster_import_burn_in_preset``).
    """
    resolve, project, _ = _boilerplate()
    names = _burn_in_names(resolve)
    if names is not None and name not in names:
        raise AddressNotFound(
            f"burn-in preset {name!r} not found. Available: {', '.join(names) or 'none'}.",
            unresolved=[name],
        )
    with restoring_page(resolve):
        returned = project.LoadBurnInPreset(name)
    if not returned:
        raise WriteNotApplied(f"LoadBurnInPreset({name!r}) returned {returned!r}.")
    return json.dumps(
        {
            "loaded": True,
            "name": name,
            "validated_against_list": names is not None,
            "verified": False,
            "note": "Resolve has no call that reads the active burn-in preset back.",
        }
    )


@mcp.tool
@safe_resolve_call
def cutmaster_delete_burn_in_preset(name: str) -> str:
    """Delete a burn-in preset and confirm it is gone (needs Resolve 21.0.4).

    No scripting call creates a burn-in preset; only imported ones can be removed again.

    Args:
        name: A preset from ``cutmaster_list_burn_in_presets``.
    """
    resolve = _resolve()
    _requires_method(resolve, "DeleteBurnInPreset", "21.0.4")
    names = _burn_in_names(resolve) or []
    if name not in names:
        raise AddressNotFound(
            f"burn-in preset {name!r} not found. Available: {', '.join(names) or 'none'}.",
            unresolved=[name],
        )
    returned = resolve.DeleteBurnInPreset(name)
    if name in (_burn_in_names(resolve) or []):
        raise WriteNotApplied(
            f"DeleteBurnInPreset({name!r}) returned {returned!r} but the preset is still listed."
        )
    return json.dumps({"deleted": True, "name": name})


# ---------------------------------------------------------------------------
# LUT management
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_refresh_lut_list() -> str:
    """Refresh the project's LUT list (re-scan LUT directories)."""
    _, project, _ = _boilerplate()
    if not project.RefreshLUTList():
        raise WriteNotApplied("Failed to refresh LUT list.")
    return "LUT list refreshed."


# ---------------------------------------------------------------------------
# Keyframe mode
# ---------------------------------------------------------------------------

#: Name -> (live ``Resolve`` constant, documented number).  Blackmagic documents All 0,
#: Color 1, Sizing 2; there is no ``Composite``.
_KEYFRAME_MODES = {
    "All": ("KEYFRAME_MODE_ALL", 0),
    "Color": ("KEYFRAME_MODE_COLOR", 1),
    "Sizing": ("KEYFRAME_MODE_SIZING", 2),
}


def _mode_numbers(resolve) -> dict[str, int]:
    """Mode numbers from the live handle (constants register lazily), else the documented ones."""
    return {
        name: getattr(resolve, const, None)
        if isinstance(getattr(resolve, const, None), int)
        else num
        for name, (const, num) in _KEYFRAME_MODES.items()
    }


def _mode_name(resolve, value) -> str | None:
    return next((n for n, v in _mode_numbers(resolve).items() if v == value), None)


def _keyframe_getter(resolve):
    """Read the mode; before 21.1.2 the getter works from the Color page only."""
    mode = resolve.GetKeyframeMode()
    if mode is None and build_at_least("21.1.2") is not True:
        pm = resolve.GetProjectManager()
        project = pm.GetCurrentProject() if pm else None
        with restoring_page(
            resolve, "color", timeline=project.GetCurrentTimeline() if project else None
        ):
            mode = resolve.GetKeyframeMode()
    return mode


@mcp.tool
@safe_resolve_call
def cutmaster_get_keyframe_mode() -> str:
    """Get the current keyframe mode (All, Color or Sizing).

    From Resolve 21.1.2 this works from any page.  On earlier builds the getter
    returned None off the Color page, so it is retried there.
    """
    resolve = _resolve()
    mode = _keyframe_getter(resolve)
    if mode is None:
        raise WriteNotApplied(
            "GetKeyframeMode returned None: readable on the Color page only on builds before 21.1.2."
        )
    name = _mode_name(resolve, mode)
    return f"Keyframe mode: {name or mode} ({mode})"


@mcp.tool
@safe_resolve_call
def cutmaster_set_keyframe_mode(mode: str) -> str:
    """Set the keyframe mode and read it back.

    ``SetKeyframeMode`` returns False when set to the current value; that counts
    as success when the readback equals the request.

    Args:
        mode: 'All', 'Color', or 'Sizing'.
    """
    resolve = _resolve()
    numbers = _mode_numbers(resolve)
    match = next((n for n in numbers if n.lower() == (mode or "").strip().lower()), None)
    if match is None:
        raise InvalidAddress(f"Invalid mode '{mode}'. Valid: {', '.join(numbers)}")
    want = numbers[match]
    resolve.SetKeyframeMode(want)
    now = _keyframe_getter(resolve)
    if now != want:
        raise WriteNotApplied(
            f"SetKeyframeMode({match}) did not take: the mode reads {now!r}"
            + (" (readable on the Color page only before 21.1.2)." if now is None else ".")
        )
    return f"Keyframe mode set to {match}."
