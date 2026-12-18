"""Project management tools — CRUD, settings, databases, folders.

Conventions for this module (L1 Phase 2):

* Failures are raised as typed errors; ``@safe_resolve_call`` turns them into
  MCP errors (or the legacy ``Error:`` text while that default is off).
* A write is read back and the tool reports what Resolve now holds.
* Project settings go through ``compat.get_setting`` / ``compat.set_settings``
  (``GetSettings()`` / ``SetSettings({...})`` where callable); the 4-argument
  ``superScale`` form is the one place the singular call stays.
* Anything that closes or replaces the open project saves it first through
  ``_save_project_if_safe``.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

from .. import addressing, compat, readback
from ..config import mcp
from ..context import playback_guard
from ..errors import (
    AddressNotFound,
    ConfirmationRequired,
    InvalidAddress,
    ResolveError,
    ResolveNotRunning,
    ResolveVersionTooOld,
    ScriptingUnavailable,
    TimelineNotFound,
    TrapRefused,
    WriteNotApplied,
    _requires_method,
    api_has,
    safe_resolve_call,
)
from ..errors import OutputPathRefused as _OutputPathRefused
from ..resolve import (
    _boilerplate,
    _ser,
    build_at_least,
    get_resolve,
    last_failure,
    resolve_build,
    resolve_safe_dir_ex,
)
from ..safety.destructive import register_destructive
from ..utils import media as _media
from ..utils import paths as _paths
from .render import _stop_render_and_wait

register_destructive(
    "cutmaster_delete_project", rating="critical", snapshot="project", confirm=True
)
register_destructive("cutmaster_reset_intellisearch_analysis", rating="medium")
register_destructive("cutmaster_uninstall_extras_package", rating="high")

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _connect():
    """``(resolve, project_manager)`` or a typed error."""
    resolve = get_resolve()
    if not resolve:
        failure = last_failure()
        if isinstance(failure, ResolveNotRunning | ScriptingUnavailable):
            raise failure
        raise ResolveNotRunning("DaVinci Resolve is not running or not reachable.")
    pm = resolve.GetProjectManager()
    if not pm:
        raise ScriptingUnavailable("Could not access the Project Manager.")
    return resolve, pm


def _project_names(pm) -> list[str]:
    return [str(p) for p in (pm.GetProjectListInCurrentFolder() or [])]


def _current_name(pm) -> str | None:
    project = pm.GetCurrentProject()
    return project.GetName() if project else None


_UNSAVED_PROJECT_NAME = "Untitled Project"


def _save_project_if_safe(pm) -> dict:
    """Save the open project through ``ProjectManager.SaveProject``.

    ``SaveProject`` lives on ProjectManager only (not Project). A never-saved
    "Untitled Project" blocks the call headless and returns False in the GUI,
    so it is refused here without calling Resolve.

    Returns ``{"saved": bool, "project": name-or-None[, "error": str]}``.
    """
    project = pm.GetCurrentProject()
    if not project:
        return {"saved": False, "project": None, "error": "No project is open."}
    name = project.GetName()
    if name == _UNSAVED_PROJECT_NAME:
        return {
            "saved": False,
            "project": name,
            "error": (
                "The open project has never been saved ('Untitled Project'); "
                "SaveProject would block or fail. Use cutmaster_export_project instead."
            ),
        }
    return {"saved": bool(pm.SaveProject()), "project": name}


def _is_pristine_untitled(project) -> bool:
    """Is the open project the empty 'Untitled Project' (no timeline, no media pool content)?

    After ``CloseProject`` Resolve 21.2.1.7 opens a fresh 'Untitled Project' (measured: the
    current project is never ``None``).  It cannot be saved, but nothing is lost by leaving it,
    so it must not block ``create`` / ``open`` / ``switch``.  An Untitled project that holds a
    timeline or clips can be someone's unsaved work and still blocks.
    """
    if project.GetName() != _UNSAVED_PROJECT_NAME:
        return False
    try:
        if (project.GetTimelineCount() or 0) > 0:
            return False
        pool = project.GetMediaPool()
        root = pool.GetRootFolder() if pool else None
        if root and ((root.GetClipList() or []) or (root.GetSubFolderList() or [])):
            return False
    except Exception:  # noqa: BLE001 - when in doubt it is not pristine, and the guard stays on
        return False
    return True


def _save_current_or_raise(pm, action: str) -> dict | None:
    """Save the open project before ``action``; raise when it cannot be saved.

    Returns the save result, or ``None`` when no project is open or the open one is the
    empty 'Untitled Project' Resolve opens after a close (nothing to lose).
    """
    current = pm.GetCurrentProject()
    if not current or _is_pristine_untitled(current):
        return None
    saved = _save_project_if_safe(pm)
    if not saved["saved"]:
        raise WriteNotApplied(
            f"could not save open project {saved['project']!r} before {action}: "
            f"{saved.get('error', 'SaveProject returned False')}",
            remediation="Save or export the open project first, or choose another action.",
        )
    return saved


def _clear_render(project, action: str) -> None:
    """Stop a running render before ``action`` or raise; closing mid-render wedges Resolve."""
    if project.IsRenderingInProgress() and not _stop_render_and_wait(project):
        raise ResolveError(
            f"a render is still running and would not stop, so {action} was not attempted; "
            "Resolve may need to be restarted.",
            code="RENDER_WONT_STOP",
            category="busy",
        )


# ---------------------------------------------------------------------------
# Version / status
# ---------------------------------------------------------------------------

#: Ledger classes whose objects can be probed without a timeline or clip in hand.
_PROBE_CLASSES = ("Resolve", "ProjectManager", "Project", "MediaPool", "MediaStorage")


def _unavailable_on_this_build(resolve, pm, project, media_pool) -> list[str]:
    """Version-gated ledger symbols on reachable objects whose method is not callable here."""
    from ..ledger.floors import FLOORS

    objects = {
        "Resolve": resolve,
        "ProjectManager": pm,
        "Project": project,
        "MediaPool": media_pool,
        "MediaStorage": resolve.GetMediaStorage() if api_has(resolve, "GetMediaStorage") else None,
    }
    missing = []
    for symbol, row in sorted(FLOORS.items()):
        cls, _, method = symbol.partition(".")
        if "(" in method or cls not in _PROBE_CLASSES or row.floor is None:
            continue
        obj = objects.get(cls)
        if obj is not None and not api_has(obj, method):
            missing.append(f"{symbol} (needs {row.floor})")
    return missing


@mcp.tool
@safe_resolve_call
def cutmaster_get_version() -> str:
    """Get DaVinci Resolve product, version, edition, current page, and what this build lacks.

    ``version_fields`` is ``GetVersion()`` (``[major, minor, patch, build,
    suffix]``).  ``unavailable_on_this_build`` lists version-gated Resolve
    methods (ledger floors) that are not callable on the connected build.
    """
    resolve = get_resolve()
    if not resolve:
        raise ResolveNotRunning("DaVinci Resolve is not running.")
    fields = resolve.GetVersion() if api_has(resolve, "GetVersion") else None
    build = resolve_build()
    edition = None if build.studio is None else ("Studio" if build.studio else "Free")
    pm = resolve.GetProjectManager()
    project = pm.GetCurrentProject() if pm else None
    media_pool = project.GetMediaPool() if project else None
    return json.dumps(
        {
            "product": resolve.GetProductName(),
            "version": resolve.GetVersionString(),
            "page": resolve.GetCurrentPage(),
            "version_fields": _ser(fields),
            "edition": edition,
            "unavailable_on_this_build": _unavailable_on_this_build(
                resolve, pm, project, media_pool
            ),
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call(gate=True)
def cutmaster_switch_page(page: str, allow_during_playback: bool = False) -> str:
    """Switch to a Resolve page and confirm the switch.

    Valid pages: media, cut, edit, fusion, color, fairlight, deliver.  Refuses
    while the playhead is moving (a page switch during playback has hung every
    later scripting call) unless ``allow_during_playback`` is True.  Reports the
    requested and the actual page (``GetCurrentPage``); the page list does not
    include 'photo', which is out of scope, but a 'photo' reading is never
    reported as a mismatch.

    Args:
        page: Page name.
        allow_during_playback: Switch even though the playhead is moving.
    """
    from ..constants import PAGES

    resolve = get_resolve()
    if not resolve:
        raise ResolveNotRunning("DaVinci Resolve is not running.")
    page = page.lower()
    if page not in PAGES:
        raise InvalidAddress(f"Invalid page '{page}'. Valid: {', '.join(sorted(PAGES))}")
    previous = resolve.GetCurrentPage()
    if str(previous).lower() != page:
        pm = resolve.GetProjectManager()
        project = pm.GetCurrentProject() if pm else None
        tl = project.GetCurrentTimeline() if project else None
        if tl is not None:
            playback_guard(tl, allow_during_playback)
        readback.open_page_checked(resolve, page)
    return json.dumps({"requested": page, "actual": resolve.GetCurrentPage(), "previous": previous})


# ---------------------------------------------------------------------------
# Project CRUD
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_list_projects() -> str:
    """List all projects in the current database folder."""
    _, pm = _connect()
    projects = pm.GetProjectListInCurrentFolder() or []
    if not projects:
        return "No projects found in the current folder."
    return "Projects:\n" + "\n".join(f"  - {p}" for p in projects)


@mcp.tool
@safe_resolve_call
def cutmaster_get_current_project() -> str:
    """Get the name and details of the currently open project."""
    _, project, _ = _boilerplate()
    tl_count = project.GetTimelineCount() or 0
    current_tl = None
    try:
        tl = project.GetCurrentTimeline()
        current_tl = tl.GetName() if tl else None
    except (AttributeError, TypeError):
        pass
    return json.dumps(
        {
            "name": project.GetName(),
            "unique_id": project.GetUniqueId(),
            "timeline_count": tl_count,
            "current_timeline": current_tl,
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_create_project(name: str, media_location_path: str = "") -> str:
    """Create a new project, save the open one first, and confirm it is open.

    ``CreateProject`` silently discards an unsaved current project and returns
    None behind a modal dialog when the current project is 'Untitled Project'
    (and on 21.0.4.5 even with a named one), so the open project is saved first
    and an existing name is refused before Resolve is called.  If Resolve still
    returns None a modal dialog may be open: loading any clean project unblocks it.

    Args:
        name: New project name (must not exist in the current folder).
        media_location_path: Optional media location for the project; needs
            Resolve 20.2.2 or later.
    """
    name = (name or "").strip()
    if not name:
        raise InvalidAddress("project name must not be empty.")
    _, pm = _connect()
    if name in _project_names(pm):
        raise ResolveError(
            f"a project named {name!r} already exists in the current folder.",
            code="PROJECT_EXISTS",
            category="bad_address",
            remediation="Choose another name, or open it with cutmaster_open_project.",
        )
    if media_location_path:
        if build_at_least("20.2.2") is False:
            raise ResolveVersionTooOld(
                "CreateProject(name, mediaLocationPath) needs Resolve 20.2.2 or later.",
                build=resolve_build().version,
                floor="20.2.2",
            )
        if not os.path.isdir(media_location_path):
            raise InvalidAddress(f"media_location_path {media_location_path!r} is not a folder.")
    _save_current_or_raise(pm, f"creating project {name!r}")
    project = (
        pm.CreateProject(name, media_location_path)
        if media_location_path
        else pm.CreateProject(name)
    )
    now = _current_name(pm)
    if not project or now != name:
        raise WriteNotApplied(
            f"CreateProject({name!r}) returned {'a project' if project else 'None'}; the open "
            f"project is {now!r}. A modal dialog may be open in Resolve: loading any clean "
            "project unblocks it.",
        )
    return json.dumps({"created": True, "project": now, "media_location_path": media_location_path})


@mcp.tool
@safe_resolve_call
def cutmaster_open_project(name: str, discard_unsaved: bool = False) -> str:
    """Open an existing project by name, saving the open one first.

    Args:
        name: Project name in the current folder.
        discard_unsaved: Open even though the open project is 'Untitled Project'
            (it cannot be saved and its content is lost).
    """
    _, pm = _connect()
    projects = _project_names(pm)
    if name not in projects:
        raise AddressNotFound(
            f"Project '{name}' not found. Available: {', '.join(projects) if projects else 'none'}",
            unresolved=[name],
        )
    current = _current_name(pm)
    if current == name:
        return json.dumps({"opened": True, "project": name, "note": "already open"})
    if not (current == _UNSAVED_PROJECT_NAME and discard_unsaved):
        _save_current_or_raise(pm, f"opening {name!r}")
    result = pm.LoadProject(name)
    now = _current_name(pm)
    if now != name:
        raise WriteNotApplied(
            f"LoadProject({name!r}) returned {result!r}; the open project is {now!r}. "
            "A modal dialog may be open in Resolve."
        )
    return json.dumps({"opened": True, "project": now})


@mcp.tool
@safe_resolve_call
def cutmaster_save_project() -> str:
    """Save the current project (ProjectManager.SaveProject).

    Refuses a never-saved 'Untitled Project'; use cutmaster_export_project there.
    Returns JSON: {saved, project[, error]}.
    """
    _, pm = _connect()
    return json.dumps(_save_project_if_safe(pm), indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_close_project(stop_render: bool = False, save_first: bool = False) -> str:
    """Close the current project and report the real state.

    On 21.2.1.7 Resolve opens an empty 'Untitled Project' afterwards (``open_now``);
    the other project tools treat that empty project as nothing to save.
    ``CloseProject`` does not save.  Closing during a render orphans the render
    and wedges Resolve until restart, so this refuses while one runs unless
    ``stop_render`` is True (the render is stopped and must clear first).

    Args:
        stop_render: Stop a running render, wait for it to clear, then close.
        save_first: Save the project before closing; if it cannot be saved the
            project is left open.
    """
    _, pm = _connect()
    project = pm.GetCurrentProject()
    if not project:
        return json.dumps({"closed": False, "project": None, "note": "No project is open."})
    name = project.GetName()
    if project.IsRenderingInProgress():
        if not stop_render:
            raise ResolveError(
                f"a render is in progress; closing {name!r} would orphan it and wedge Resolve.",
                code="RENDER_IN_PROGRESS",
                category="busy",
                remediation="Wait for the render, or pass stop_render=True.",
            )
        _clear_render(project, "closing the project")
    saved = None
    if save_first:
        saved = _save_current_or_raise(pm, f"closing {name!r}")
    if _is_pristine_untitled(project):
        return json.dumps(
            {
                "closed": False,
                "project": name,
                "open_now": name,
                "note": "Only the empty 'Untitled Project' is open: Resolve opens it after a "
                "close and closing it changes nothing.",
            }
        )
    pm.CloseProject(project)
    after = _current_name(pm)
    closed = after != name
    if not closed:
        raise WriteNotApplied(f"CloseProject returned but {name!r} is still the open project.")
    return json.dumps(
        {
            "closed": True,
            "project": name,
            "saved": bool(saved and saved["saved"]),
            "open_now": after,
        }
    )


@mcp.tool
@safe_resolve_call
def cutmaster_delete_project(name: str, close_current: bool = False) -> str:
    """Delete a project by name; success means the name is gone from the project list.

    ``DeleteProject`` can return False while having succeeded and is flaky on
    the first attempt, so the project list is the evidence and one retry is made.
    Resolve cannot delete the open project: pass ``close_current=True`` to stop
    any render, save, close and then delete it.

    Args:
        name: Project name in the current folder.
        close_current: Allow deleting the open project (it is saved and closed first).
    """
    _, pm = _connect()
    if name not in _project_names(pm):
        raise AddressNotFound(f"Project '{name}' not found.", unresolved=[name])
    warnings: list[str] = []
    project = pm.GetCurrentProject()
    if project and project.GetName() == name:
        if not close_current:
            raise ResolveError(
                f"'{name}' is the open project; Resolve cannot delete it.",
                code="PROJECT_OPEN",
                category="refused",
                remediation="Pass close_current=True to save, close and delete it.",
            )
        _clear_render(project, "deleting the project")
        saved = _save_project_if_safe(pm)
        if not saved["saved"]:
            warnings.append(
                f"project was not saved before deletion: {saved.get('error', 'SaveProject returned False')}"
            )
        pm.CloseProject(project)
        if _current_name(pm) == name:
            raise WriteNotApplied(f"could not close '{name}' before deleting it.")
    result = pm.DeleteProject(name)
    if name in _project_names(pm):
        time.sleep(0.5)
        result = pm.DeleteProject(name)
    if name in _project_names(pm):
        raise WriteNotApplied(
            f"'{name}' is still in the project list after DeleteProject (returned {result!r})."
        )
    return json.dumps({"deleted": True, "project": name, "warnings": warnings})


# ---------------------------------------------------------------------------
# Project import / export / archive
# ---------------------------------------------------------------------------


def _output_file(path: str, suffix: str) -> tuple[str, str | None]:
    """Resolve-safe, confined absolute file path ending in ``suffix`` (+ redirect note)."""
    if not path or not path.lower().endswith(suffix):
        raise ValueError(f"path must end with {suffix}, got {path!r}.")
    folder, note = resolve_safe_dir_ex(os.path.dirname(os.path.expanduser(path)) or ".")
    try:
        full = _paths.confine_output_path(os.path.join(folder, os.path.basename(path)))
    except _paths.OutputPathRefused as exc:
        raise _OutputPathRefused(str(exc)) from None
    os.makedirs(os.path.dirname(full), exist_ok=True)
    return full, note


@mcp.tool
@safe_resolve_call
def cutmaster_export_project(name: str, path: str, with_stills: bool = True) -> str:
    """Export a project to a .drp file and verify the file.

    ``ExportProject`` exports the saved database state, so when ``name`` is the
    open project it is saved first (an unsaved timeline would export with empty
    tracks).  It works on any project in the current folder by name without
    loading it.  Returns the real path and size.

    Args:
        name: Project name to export.
        path: Destination file path ending in .drp.
        with_stills: Include gallery stills in the export.
    """
    _, pm = _connect()
    if name not in _project_names(pm):
        raise AddressNotFound(f"Project '{name}' not found.", unresolved=[name])
    full, note = _output_file(path, ".drp")
    warnings = [note] if note else []
    if _current_name(pm) == name:
        saved = _save_project_if_safe(pm)
        if not saved["saved"]:
            warnings.append(
                f"project was not saved first ({saved.get('error', 'SaveProject returned False')}); "
                "the export may miss unsaved changes."
            )
    result = pm.ExportProject(name, full, with_stills)
    if not (os.path.isfile(full) and os.path.getsize(full) > 0):
        raise WriteNotApplied(
            f"ExportProject returned {result!r} but {full!r} is missing or empty."
        )
    return json.dumps(
        {
            "exported": True,
            "project": name,
            "path": full,
            "size_bytes": os.path.getsize(full),
            "warnings": warnings,
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_import_project(path: str, name: str = "") -> str:
    """Import a project from a .drp file and confirm it appeared in the project list.

    Args:
        path: Path to the .drp file.
        name: Optional name for the imported project (uses file name if empty).
    """
    _, pm = _connect()
    if not os.path.isfile(path):
        raise AddressNotFound(f"project file {path!r} does not exist.", unresolved=[path])
    before = set(_project_names(pm))
    result = pm.ImportProject(path, name) if name else pm.ImportProject(path)
    new = [p for p in _project_names(pm) if p not in before]
    if not result and not new:
        raise WriteNotApplied(f"ImportProject({path!r}) returned False and added no project.")
    return json.dumps({"imported": bool(new), "new_projects": new, "path": path})


@mcp.tool
@safe_resolve_call
def cutmaster_archive_project(
    name: str,
    path: str,
    archive_src_media: bool = False,
    archive_render_cache: bool = False,
    archive_proxy_media: bool = False,
    acknowledge_trap: bool = False,
) -> str:
    """Archive a project to a .dra file with optional media.

    WARNING: archiving with source or proxy media crashed Resolve 21.1.0.14
    (4 of 4 upstream measurements), losing unsaved work. Blackmagic's 21.1.2
    changelog reports the ArchiveProject issues fixed, but 21.2.1 is unmeasured.
    All media flags therefore default to False, and source/proxy media are
    refused unless acknowledge_trap=True. The project to archive must not be the
    open one (close it first with cutmaster_close_project); the open project is
    saved first.

    Args:
        name: Project name to archive (must not be the open project).
        path: Destination archive path.
        archive_src_media: Include source media files (needs acknowledge_trap).
        archive_render_cache: Include render cache.
        archive_proxy_media: Include proxy media (needs acknowledge_trap).
        acknowledge_trap: Accept the crash risk of archiving source/proxy media.
    """
    flags = {
        "archive_src_media": archive_src_media,
        "archive_render_cache": archive_render_cache,
        "archive_proxy_media": archive_proxy_media,
        "acknowledge_trap": acknowledge_trap,
    }
    for key, value in flags.items():
        if not isinstance(value, bool):
            raise InvalidAddress(f"{key} must be a boolean, got {type(value).__name__}.")
    if (archive_src_media or archive_proxy_media) and not acknowledge_trap:
        raise TrapRefused(
            "archiving source or proxy media crashed Resolve 21.1.0.14 and is unmeasured on "
            "21.2.1. Pass acknowledge_trap=True to proceed at your own risk.",
            symbol="ProjectManager.ArchiveProject",
        )
    _, pm = _connect()
    current = pm.GetCurrentProject()
    if current and current.GetName() == name:
        raise ResolveError(
            f"'{name}' is the open project. Close it first (cutmaster_close_project) "
            "before archiving.",
            code="PROJECT_OPEN",
            category="refused",
        )
    if current:
        saved = _save_project_if_safe(pm)
        if not saved["saved"]:
            raise WriteNotApplied(
                f"could not save open project '{saved['project']}' before archiving: "
                f"{saved.get('error', 'SaveProject returned False')}"
            )
    result = pm.ArchiveProject(
        name, path, archive_src_media, archive_render_cache, archive_proxy_media
    )
    if result is True:
        if os.path.exists(path):
            return f"Project '{name}' archived to {path}."
        raise WriteNotApplied(
            f"ArchiveProject returned True for '{name}' but no file exists at {path}."
        )
    if result is False:
        raise WriteNotApplied(
            f"Failed to archive '{name}': Resolve returned False and wrote nothing."
        )
    raise ResolveError(
        f"ArchiveProject returned {result!r} for '{name}': Resolve probably crashed. "
        "Check that it is still running.",
        code="ARCHIVE_NO_RESULT",
        category="not_applied",
    )


@mcp.tool
@safe_resolve_call
def cutmaster_restore_project(path: str, name: str = "") -> str:
    """Restore a project from a .dra archive and check it appeared in the project list.

    Untested against a Resolve-made archive: no scriptable call has been seen to
    produce one.  Returns ``{restored, project, verified}``; ``verified`` is
    True when a project with the requested name (or the archive's file name)
    is in the current folder afterwards.

    Args:
        path: Path to the .dra archive file.
        name: Optional name for the restored project.
    """
    _, pm = _connect()
    if not os.path.exists(path):
        raise AddressNotFound(f"archive {path!r} does not exist.", unresolved=[path])
    expected = name or os.path.splitext(os.path.basename(path.rstrip("/\\")))[0]
    before = _project_names(pm)
    result = pm.RestoreProject(path, name) if name else pm.RestoreProject(path)
    after = _project_names(pm)
    verified = expected in after
    if not result and not verified:
        raise WriteNotApplied(
            f"RestoreProject({path!r}) returned False and {expected!r} did not appear."
        )
    return json.dumps(
        {
            "restored": bool(result),
            "project": expected,
            "verified": verified,
            "already_existed": expected in before,
        }
    )


# ---------------------------------------------------------------------------
# Project folders (in Project Manager)
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_list_project_folders() -> str:
    """List folders in the current Project Manager location."""
    _, pm = _connect()
    folders = pm.GetFolderListInCurrentFolder() or []
    names = [f.GetName() if api_has(f, "GetName") else str(f) for f in folders]
    if not names:
        return "No folders in the current location."
    return "Folders:\n" + "\n".join(f"  - {n}" for n in names)


@mcp.tool
@safe_resolve_call
def cutmaster_open_project_folder(name: str) -> str:
    """Navigate into a Project Manager folder."""
    _, pm = _connect()
    if not pm.OpenFolder(name):
        raise WriteNotApplied(f"Failed to open folder '{name}'.")
    return f"Opened folder '{name}'."


@mcp.tool
@safe_resolve_call
def cutmaster_goto_root_folder() -> str:
    """Navigate to the root of the Project Manager."""
    _, pm = _connect()
    if not pm.GotoRootFolder():
        raise WriteNotApplied("Failed to navigate to root folder.")
    return "Navigated to root folder."


@mcp.tool
@safe_resolve_call
def cutmaster_goto_parent_folder() -> str:
    """Navigate up one level in the Project Manager."""
    _, pm = _connect()
    return "Navigated to parent folder." if pm.GotoParentFolder() else "Already at root folder."


@mcp.tool
@safe_resolve_call
def cutmaster_create_project_folder(name: str) -> str:
    """Create a new folder in the current Project Manager location."""
    _, pm = _connect()
    if not pm.CreateFolder(name):
        raise WriteNotApplied(f"Failed to create folder '{name}'.")
    return f"Folder '{name}' created."


@mcp.tool
@safe_resolve_call
def cutmaster_delete_project_folder(name: str) -> str:
    """Delete a folder in the Project Manager. Must be empty."""
    _, pm = _connect()
    if not pm.DeleteFolder(name):
        raise WriteNotApplied(f"Failed to delete folder '{name}'.")
    return f"Folder '{name}' deleted."


# ---------------------------------------------------------------------------
# Database / project library management
# ---------------------------------------------------------------------------
#
# 21.2.1 renames the Database calls to project-library calls (README, stub): keys
# ``ProjectLibraryType`` / ``ProjectLibraryName`` and types ``Local`` / ``Network`` /
# ``Cloud`` instead of ``DbType`` / ``DbName`` and ``Disk`` / ``PostgreSQL``.  The
# values are NOT mapped to each other: a library build reports ``Local`` where the
# old call reported ``Disk`` and that is passed through untouched.

_LIBRARY_TYPES = ("Local", "Network")
_DATABASE_TYPES = ("Disk", "PostgreSQL")


def _library_vocabulary(pm) -> str:
    return "library" if api_has(pm, "GetCurrentProjectLibrary") else "database"


@mcp.tool
@safe_resolve_call
def cutmaster_get_current_database() -> str:
    """Get the currently active project library (21.2.1) or database (older builds).

    Returns ``{vocabulary, current}`` where ``current`` is Resolve's own dict
    (``ProjectLibraryType``/``ProjectLibraryName`` on a library build; on an
    older build the Database keys are renamed to the library names).
    """
    _, pm = _connect()
    return json.dumps(
        {
            "vocabulary": _library_vocabulary(pm),
            "current": _ser(compat.current_project_library(pm)),
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_list_databases() -> str:
    """List all available project libraries (21.2.1) or databases (older builds).

    Returns ``{vocabulary, libraries}``; entries are Resolve's own dicts.
    """
    _, pm = _connect()
    return json.dumps(
        {
            "vocabulary": _library_vocabulary(pm),
            "libraries": [_ser(d) for d in compat.project_library_list(pm)],
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_switch_database(
    db_name: str,
    db_type: str = "",
    ip_address: str = "",
    close_current: bool = False,
) -> str:
    """Switch to a different project library (21.2.1) or database (older builds).

    Switching closes any open project, so it is refused while one is open
    unless ``close_current`` is True (the project is saved first).  Cloud
    libraries are not supported (sign-in and sync need Blackmagic Cloud).

    Args:
        db_name: Library or database name.
        db_type: ``Local`` or ``Network`` on 21.2.1 builds, ``Disk`` or
            ``PostgreSQL`` on older ones.  Empty means the local type.
        ip_address: Server address for a Network / PostgreSQL entry.
        close_current: Allow closing the open project (saved first).
    """
    _, pm = _connect()
    vocab = _library_vocabulary(pm)
    allowed = _LIBRARY_TYPES if vocab == "library" else _DATABASE_TYPES
    db_type = db_type or allowed[0]
    if db_type.lower() == "cloud":
        raise InvalidAddress(
            "Cloud libraries are not supported: sign-in and sync need Blackmagic Cloud."
        )
    if db_type not in allowed:
        raise InvalidAddress(
            f"db_type {db_type!r} is not valid on this build; use one of {', '.join(allowed)}."
        )
    project = pm.GetCurrentProject()
    if project:
        if not close_current:
            raise ResolveError(
                f"project {project.GetName()!r} is open and switching closes it.",
                code="PROJECT_OPEN",
                category="refused",
                remediation="Pass close_current=True (the project is saved first).",
            )
        _clear_render(project, "switching the library")
        _save_current_or_raise(pm, "switching the library")
    info: dict[str, str] = {"ProjectLibraryType": db_type, "ProjectLibraryName": db_name}
    if ip_address:
        info["IpAddress"] = ip_address
    result = compat.set_current_project_library(pm, info)
    now = compat.current_project_library(pm) or {}
    if not isinstance(now, dict) or now.get("ProjectLibraryName") != db_name:
        raise WriteNotApplied(
            f"switch to {db_name!r} returned {result!r} but the current {vocab} is {_ser(now)!r}."
        )
    return json.dumps({"switched": True, "vocabulary": vocab, "current": _ser(now)}, indent=2)


# ---------------------------------------------------------------------------
# Project settings
# ---------------------------------------------------------------------------


def _setting_hint(key: str) -> str | None:
    """Known limit of an individual setting, attached when a write is refused."""
    if key == "timelineFrameRate":
        return (
            "timelineFrameRate cannot change once a timeline exists; on 21.2 and later setting it "
            "also updates timelinePlaybackFrameRate. A 'DF' suffix ('29.97 DF') turns drop frame on."
        )
    if key == "timelinePixelAspectRatio":
        return (
            "On 21.2.1.7 only 'square' and 'cinemascope' were accepted (measured live); "
            "'16_9' and '4_3', documented by Blackmagic, were refused and the old value kept."
        )
    if key == "timelinePlaybackFrameRate":
        if build_at_least("21.2") is False:
            return (
                "timelinePlaybackFrameRate refused every value on builds before 21.2 (UP-R); it "
                "is settable from 21.2."
            )
        return (
            "timelinePlaybackFrameRate is settable from 21.2; setting timelineFrameRate also "
            "updates it, so write the frame rate first and the playback rate after."
        )
    return None


def _get_setting(project, key: str):
    """Read one project setting (``GetSettings()[key]``, else ``GetSetting``)."""
    return compat.get_setting(project, key)


def _key_known(project, key: str) -> bool:
    """Is ``key`` in ``GetSettings()``?  (A known key can still read ``""``, e.g. a gamma key
    while ``separateColorSpaceAndGamma`` is off.)  Falls back to 'reads non-empty'."""
    settings = compat.get_settings(project)
    if settings:
        return key in settings
    return _get_setting(project, key) not in (None, "")


_DF_RATE = re.compile(r"\s*\d+(\.\d+)?\s+DF\s*", re.IGNORECASE)


def _set_setting(project, key: str, value: str):
    """Write one project setting (``SetSettings({key: value})``, else ``SetSetting``)."""
    is_df_rate = key == "timelineFrameRate" and isinstance(value, str) and _DF_RATE.fullmatch(value)
    if is_df_rate and api_has(project, "SetSettings"):
        # '29.97 DF' is a documented text form that Resolve takes (measured on 21.2.1.7); compat's
        # numeric typing of this key would reject it.  The space is required ('29.97DF' is refused).
        return project.SetSettings({key: value.strip()})
    return compat.set_settings(project, {key: value})


def _setting_text(value: Any) -> str:
    """Resolve refuses ints; ``"3840"`` works, ``3840`` does not.  Bools become ``1``/``0``."""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, str | int | float):
        return str(value)
    raise ValueError(
        f"setting value must be text, a number or a boolean, got {type(value).__name__}."
    )


#: Measured on 21.2.1.7 (2026-12-15, ``api_verification.md``).  A ``colorScienceMode`` write froze
#: Resolve for good (main thread in ``Fusion::FusionApp::SyncProjectSettings`` waiting for a mutex
#: held by a Fusion ``RenderTask``, while the scripting thread waits for the main thread; never
#: recovered in 11 minutes, ignored SIGTERM) in 4 of 9 runs where the Fusion page had been loaded
#: for the first time in the session just before the write (a write 1.3 to 2.5 s after the load,
#: and one 9 s after it, from the Edit page).  It never froze (8 runs) while the Fusion page had
#: not been loaded in the session (Edit page, also on a timeline with a Fusion comp, writes 1 s
#: apart), and 4 runs after the Fusion page was loaded passed (3 s to 15 s dwell, or an
#: already-loaded page), so the race is not a matter of waiting.  Resolve's log shows the load:
#: ``Fusion | Started FusionAudio Worker thread`` once per session, ``Main view page is changed
#: to 16`` on each visit.
_COLOR_FRAMEWORK_KEYS = frozenset({"colorScienceMode"})
_RESOLVE_STARTED = re.compile(r"\bMain\s+\|.*Running DaVinci Resolve")


def _resolve_log_path() -> Path:
    return (
        Path.home()
        / "Library/Application Support/Blackmagic Design/DaVinci Resolve/logs/davinci_resolve.log"
    )


def fusion_page_loaded_this_session(log_path: Path | None = None) -> bool | None:
    """True when Resolve's log shows the Fusion page was loaded since Resolve started; None if unknown."""
    path = log_path or _resolve_log_path()
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    session = text.splitlines()
    for index in range(len(session) - 1, -1, -1):
        if _RESOLVE_STARTED.search(session[index]):
            session = session[index:]
            break
    return any(
        "Started FusionAudio Worker thread" in line or "Main view page is changed to 16" in line
        for line in session
    )


def _require_safe_for_color_framework(key: str, acknowledge_trap: bool = False) -> None:
    """Refuse a colour-science write once the Fusion page was loaded in this Resolve session."""
    if key not in _COLOR_FRAMEWORK_KEYS or acknowledge_trap:
        return
    resolve = get_resolve()
    page = resolve.GetCurrentPage() if resolve else None
    if page != "fusion" and not fusion_page_loaded_this_session():
        return
    raise TrapRefused(
        f"Not writing {key}: the Fusion page was loaded in this Resolve session"
        + (" and is open now" if page == "fusion" else "")
        + ". On 21.2.1.7 that write froze Resolve for good in 4 of 9 runs (main thread in "
        "Fusion::FusionApp::SyncProjectSettings); only a force-quit and relaunch recovered it.",
        symbol="Project.SetSettings(colorScienceMode)",
        remediation=(
            "Change colour science before the Fusion page is opened (restart Resolve first), "
            "set it in Project Settings in the UI, or pass acknowledge_trap=true to "
            "cutmaster_set_color_science_mode and accept the risk of a frozen Resolve."
        ),
    )


def _write_setting_checked(
    project, key: str, value: Any, *, acknowledge_trap: bool = False
) -> dict:
    """Write ``key`` and read it back: ``{key, requested, readback, verified}``."""
    _require_safe_for_color_framework(key, acknowledge_trap)
    text = _setting_text(value)
    # '29.97 DF' reads back as 29.97 (the DF part lands in timelineDropFrameTimecode).
    expected = text.split()[0] if key == "timelineFrameRate" and _DF_RATE.fullmatch(text) else text
    res = readback.verify_by_readback(
        lambda: _set_setting(project, key, text),
        lambda: _get_setting(project, key),
        expected,
    )
    out = {
        "key": key,
        "requested": text,
        "readback": res["readback"],
        "verified": res["verified"],
    }
    if res["verified"] is not True:
        hint = _setting_hint(key)
        if hint:
            out["hint"] = hint
        if res["readback"] in (None, "") and not _key_known(project, key):
            out["unknown_key"] = True
    return out


def _require_applied(result: dict) -> dict:
    """Raise ``WriteNotApplied`` carrying the readback when a single-key write did not take."""
    if result["verified"] is False or result.get("unknown_key"):
        raise WriteNotApplied(
            f"{result['key']}: requested {result['requested']!r}, Resolve reads back "
            f"{result['readback']!r}." + (f" {result['hint']}" if result.get("hint") else ""),
            remediation="Check the key name and value; some changes need a project reload.",
        )
    return result


def _write_settings_ordered(project, pairs: list[tuple[str, Any]]) -> dict:
    """Write keys one ``SetSettings`` call each, in order; ``{ok, keys, failed}``.

    A multi-key ``SetSettings`` applies keys in an unspecified order, so each key
    is its own call and is judged by its own readback.
    """
    keys = {}
    failed = []
    for key, value in pairs:
        r = _write_setting_checked(project, key, value)
        keys[key] = {k: v for k, v in r.items() if k != "key"}
        if r["verified"] is False or r.get("unknown_key"):
            failed.append(key)
    return {"ok": not failed, "keys": keys, "failed": failed}


def _finish_multi(result: dict, what: str) -> str:
    if result["failed"] and len(result["failed"]) == len(result["keys"]):
        raise WriteNotApplied(f"{what}: no key was applied: {json.dumps(result['keys'])}")
    return json.dumps(result, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_get_project_setting(key: str = "") -> str:
    """Get a project setting by key, or all settings if key is empty.

    Common keys: timelineResolutionWidth, timelineResolutionHeight,
    timelineFrameRate, colorScienceMode, audioCaptureNumChannels.  An unknown key
    reads empty and is reported as ``unknown_key``; a key the README lists as
    replaced (perfProxyMediaOn, videoMonitorUseRec601For422SDI) is reported as
    ``replaced_key`` with its replacement.
    """
    _, project, _ = _boilerplate()
    if not key:
        settings = compat.get_settings(project) or compat.get_setting(project, "")
        return json.dumps(_ser(settings), indent=2)
    value = _get_setting(project, key)
    out: dict[str, Any] = {key: value}
    if value in (None, ""):
        if key in compat.UNSUPPORTED_SETTINGS:
            out["replaced_key"] = compat.UNSUPPORTED_SETTINGS[key]
        elif not _key_known(project, key):
            out["unknown_key"] = True
    return json.dumps(out, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_set_project_setting(key: str, value: str | int | float | bool) -> str:
    """Set a project setting and read it back.

    Resolve refuses ints (``"3840"`` works, ``3840`` does not), so every value is
    sent as text (a boolean becomes ``1`` or ``0``).  Returns ``{key, requested,
    readback, verified}``; a refused write raises with the known limitation:
    timelineFrameRate cannot change once a timeline exists; timelinePlaybackFrameRate
    is settable from 21.2.  Keys the README lists as replaced are refused with
    their replacement named.

    Args:
        key: Setting key (e.g. 'timelineResolutionWidth').
        value: Setting value (text, number or boolean).
    """
    _, project, _ = _boilerplate()
    return json.dumps(_require_applied(_write_setting_checked(project, key, value)), indent=2)


# ---------------------------------------------------------------------------
# v5 · Project-level setup helpers (enum-normalising wrappers over SetSettings)
# ---------------------------------------------------------------------------
#
# Every wrapper below is a thin call that (a) normalises an LLM-friendly enum to
# Resolve's exact string and (b) reads the key back.  Key names verified live on
# Resolve 21.0.0b.20 and against the 21.2.1 stub (see api_verification.md).

_COLOR_SCIENCE_MODES = {
    "davinciYRGB": "davinciYRGB",
    "yrgb": "davinciYRGB",
    "davinciYRGBColorManaged": "davinciYRGBColorManaged",
    "davinciYRGBColorManagedv2": "davinciYRGBColorManagedv2",
    "managed": "davinciYRGBColorManagedv2",
    "acescct": "acescct",
    "acescc": "acescc",
}

#: Blackmagic's documented values (README, stub): 0 disabled, 1 when available, 2 when
#: the source is not available.  The pre-v7 aliases named 1 and 2 the other way round.
_PROXY_MODES = {
    "off": "0",
    "0": "0",
    "use_proxies_when_available": "1",
    "1": "1",
    "use_proxies_when_source_missing": "2",
    "2": "2",
}
_PROXY_OLD_ALIASES = ("prefer_camera_originals", "prefer_proxies")

#: Order colour keys are written in: framework first (they decide which keys exist),
#: then the IDT/ODT, then the spaces, then the gammas.
SETTINGS_ORDER = (
    "colorScienceMode",
    "rcmPresetMode",
    "separateColorSpaceAndGamma",
    "colorAcesIDT",
    "colorAcesODT",
    "colorSpaceInput",
    "colorSpaceTimeline",
    "colorSpaceOutput",
    "colorSpaceInputGamma",
    "colorSpaceTimelineGamma",
    "colorSpaceOutputGamma",
)

_PIXEL_ASPECTS = {
    "square": "square",
    "16:9_anamorphic": "16_9",
    "16:9 anamorphic": "16_9",
    "16_9": "16_9",
    "4:3_anamorphic": "4_3",
    "4:3 anamorphic": "4_3",
    "4_3": "4_3",
    "cinemascope": "cinemascope",
}


def _normalise_enum(value: str, table: dict[str, str], field: str) -> str:
    """Look up ``value`` (case-insensitive) in ``table``; raise on miss."""
    key = (value or "").strip().lower()
    for k, v in table.items():
        if k.lower() == key:
            return v
    raise ValueError(f"Invalid {field} '{value}'. Allowed: {sorted(set(table.values()))}.")


@mcp.tool
@safe_resolve_call
def cutmaster_set_color_science_mode(mode: str, acknowledge_trap: bool = False) -> str:
    """Set the project's color science mode and read it back.

    Refused once the Fusion page has been loaded in this Resolve session (read from Resolve's
    log): on 21.2.1.7 such a write froze Resolve for good in 4 of 9 runs (Fusion's
    ``SyncProjectSettings`` deadlocked with a Fusion render task); until the Fusion page is
    loaded every mode round-trips in 0.00 s.  Restart Resolve, change it in the UI, or pass
    ``acknowledge_trap=true`` to accept the risk.  Some changes only take effect after the
    project reloads.

    Args:
        mode: One of ``davinciYRGB`` / ``davinciYRGBColorManaged`` /
            ``davinciYRGBColorManagedv2`` / ``acescct`` / ``acescc``. Aliases:
            ``yrgb`` (-> ``davinciYRGB``) and ``managed`` (-> ``davinciYRGBColorManagedv2``,
            the current color-managed pipeline; the legacy v1 is reachable only by its
            full name ``davinciYRGBColorManaged``).
        acknowledge_trap: Write even though the Fusion page was loaded in this session.
    """
    _, project, _ = _boilerplate()
    canonical = _normalise_enum(mode, _COLOR_SCIENCE_MODES, "color science mode")
    return json.dumps(
        _require_applied(
            _write_setting_checked(
                project, "colorScienceMode", canonical, acknowledge_trap=acknowledge_trap
            )
        ),
        indent=2,
    )


def set_color_space_keys(project, keys: dict[str, str]) -> dict:
    """Write colour-space keys in dependency order and read each back.

    Framework keys first, then IDT/ODT, spaces and gammas (``SETTINGS_ORDER``); keys not
    in the table go last in the order given.  One ``SetSettings`` call per key.  Values
    are strings (``SetSetting`` refuses ints).  IDT/ODT and space names are free text in
    Resolve, so a name it does not accept reads back different and is reported as not
    applied.  Returns ``{ok, keys: {key: {requested, readback, verified}}, failed}`` and,
    when a gamma key did not take, ``separateColorSpaceAndGamma``.
    """
    rank = {k: i for i, k in enumerate(SETTINGS_ORDER)}
    ordered = sorted(keys.items(), key=lambda kv: rank.get(kv[0], len(rank)))
    result = _write_settings_ordered(project, ordered)
    if any(k.endswith("Gamma") for k in result["failed"]):
        result["separateColorSpaceAndGamma"] = _get_setting(project, "separateColorSpaceAndGamma")
    return result


@mcp.tool
@safe_resolve_call
def cutmaster_set_color_space(
    input_space: str = "",
    timeline_space: str = "",
    output_space: str = "",
    input_gamma: str = "",
    timeline_gamma: str = "",
    output_gamma: str = "",
) -> str:
    """Set per-project input / timeline / output color spaces (and gammas).

    Each argument is optional — pass only the ones you want to change. Values
    are the exact Resolve labels (e.g. ``Rec.709 (Scene)``, ``Rec.2020``,
    ``DaVinci Wide Gamut``, ``ACES AP1``). Gamma examples: ``Rec.709``,
    ``Gamma 2.4``, ``Linear``.  Keys are written in dependency order (spaces
    before gammas), each read back; a gamma that does not take usually means
    ``separateColorSpaceAndGamma`` is off, and its value is reported.
    """
    _, project, _ = _boilerplate()
    pairs = {
        "colorSpaceInput": input_space,
        "colorSpaceTimeline": timeline_space,
        "colorSpaceOutput": output_space,
        "colorSpaceInputGamma": input_gamma,
        "colorSpaceTimelineGamma": timeline_gamma,
        "colorSpaceOutputGamma": output_gamma,
    }
    keys = {k: v for k, v in pairs.items() if v}
    if not keys:
        return "No color-space fields passed — nothing changed."
    return _finish_multi(set_color_space_keys(project, keys), "set_color_space")


@mcp.tool
@safe_resolve_call
def cutmaster_set_timeline_format(
    width: int,
    height: int,
    fps: float | str,
    pixel_aspect: str = "square",
    drop_frame: bool | None = None,
    output_width: int | None = None,
    output_height: int | None = None,
    playback_frame_rate: float | None = None,
) -> str:
    """Set the project-level timeline format defaults and read each key back.

    These are project keys: they affect new timelines only.  For an existing
    timeline use ``cutmaster_set_timeline_setting``.  A WAV imported afterwards
    takes the project's ``timelineFrameRate`` at import and keeps it when the
    project rate changes later.

    Args:
        width: Pixels (e.g. 1920, 1080, 3840).
        height: Pixels (e.g. 1080, 1920, 2160).
        fps: Frame rate (24, 25, 29.97, 30, 60) or text with a drop-frame suffix
            (``'29.97 DF'`` turns drop frame on, ``'29.97'`` off).  The rate locks
            once a timeline exists.
        pixel_aspect: ``square``, ``16:9_anamorphic`` (sent as ``16_9``),
            ``4:3_anamorphic`` (``4_3``) or ``cinemascope``; the raw ``16_9`` /
            ``4_3`` and the old capitalised spellings are accepted.
        drop_frame: Writes ``timelineDropFrameTimecode``; must agree with a ``DF``
            suffix on ``fps``.
        output_width: ``timelineOutputResolutionWidth``.
        output_height: ``timelineOutputResolutionHeight``.
        playback_frame_rate: ``timelinePlaybackFrameRate``; Resolve 21.2 or later.
            Written after ``fps`` (setting the frame rate also updates it).
    """
    _, project, _ = _boilerplate()
    pa = _PIXEL_ASPECTS.get(pixel_aspect.strip().lower())
    if pa is None:
        raise ValueError(
            f"Invalid pixel_aspect '{pixel_aspect}'. Allowed: {sorted(_PIXEL_ASPECTS)}."
        )
    fps_text = fps.strip() if isinstance(fps, str) else f"{fps:g}"
    fps_is_df = fps_text.upper().endswith("DF")
    if drop_frame is not None and bool(drop_frame) != fps_is_df:
        raise ValueError(
            f"drop_frame={drop_frame} disagrees with frame rate {fps_text!r}: a 'DF' suffix "
            "turns drop frame on, no suffix turns it off."
        )
    if playback_frame_rate is not None and build_at_least("21.2") is not True:
        raise ResolveVersionTooOld(
            "timelinePlaybackFrameRate is settable from Resolve 21.2; it is refused before.",
            build=resolve_build().version,
            floor="21.2",
        )
    pairs: list[tuple[str, Any]] = [
        ("timelineResolutionWidth", width),
        ("timelineResolutionHeight", height),
        ("timelineFrameRate", fps_text),
    ]
    if drop_frame is not None:
        pairs.append(("timelineDropFrameTimecode", bool(drop_frame)))
    pairs.append(("timelinePixelAspectRatio", pa))
    if output_width is not None:
        pairs.append(("timelineOutputResolutionWidth", output_width))
    if output_height is not None:
        pairs.append(("timelineOutputResolutionHeight", output_height))
    if playback_frame_rate is not None:
        pairs.append(("timelinePlaybackFrameRate", f"{playback_frame_rate:g}"))
    result = _write_settings_ordered(project, pairs)
    if "timelineFrameRate" in result["failed"]:
        result["note"] = "The frame rate locks once a timeline exists."
    elif fps_is_df and _get_setting(project, "timelineDropFrameTimecode") != "1":
        result["note"] = (
            "Resolve took the frame rate but left drop frame off: a 'DF' suffix only turns it on "
            "for 29.97, 30 and 59.94 (measured on 21.2.1.7)."
        )
    return _finish_multi(result, "set_timeline_format")


@mcp.tool
@safe_resolve_call
def cutmaster_set_proxy_mode(mode: str, resolution_ratio: str = "") -> str:
    """Set the project's proxy-media playback mode and read it back.

    Proxy generation is not in the scripting API; this only sets the playback
    preference (``perfProxyMediaMode``).

    Args:
        mode: ``off`` (0), ``use_proxies_when_available`` (1) or
            ``use_proxies_when_source_missing`` (2); the raw digits are accepted.
            The old names ``prefer_camera_originals`` and ``prefer_proxies`` meant
            the opposite of what Blackmagic documents and are refused.
        resolution_ratio: Optional ``original``, ``half`` or ``quarter``
            (``perfProxyResolutionRatio``).
    """
    _, project, _ = _boilerplate()
    if (mode or "").strip().lower() in _PROXY_OLD_ALIASES:
        raise ValueError(
            f"'{mode}' is no longer accepted: it mapped to the wrong value. Use "
            "off, use_proxies_when_available or use_proxies_when_source_missing."
        )
    canonical = _normalise_enum(mode, _PROXY_MODES, "proxy mode")
    pairs: list[tuple[str, Any]] = [("perfProxyMediaMode", canonical)]
    if resolution_ratio:
        ratio = _normalise_enum(
            resolution_ratio,
            {"original": "original", "half": "half", "quarter": "quarter"},
            "proxy resolution ratio",
        )
        pairs.append(("perfProxyResolutionRatio", ratio))
    return _finish_multi(_write_settings_ordered(project, pairs), "set_proxy_mode")


@mcp.tool
@safe_resolve_call
def cutmaster_set_optimized_media_mode(enabled: bool, resolution_ratio: str = "") -> str:
    """Enable or disable optimized-media playback for the project and read it back.

    Writes ``perfOptimisedMediaOn`` (British spelling).  Optimized media is
    generated separately via the Media page; this setter only flips the
    playback preference.

    Args:
        enabled: True to play back optimized media when available.
        resolution_ratio: Optional ``auto``, ``original``, ``half`` or ``quarter``
            (``perfOptimizedResolutionRatio``).
    """
    _, project, _ = _boilerplate()
    pairs: list[tuple[str, Any]] = [("perfOptimisedMediaOn", "1" if enabled else "0")]
    if resolution_ratio:
        ratio = _normalise_enum(
            resolution_ratio,
            {"auto": "auto", "original": "original", "half": "half", "quarter": "quarter"},
            "optimized resolution ratio",
        )
        pairs.append(("perfOptimizedResolutionRatio", ratio))
    result = _write_settings_ordered(project, pairs)
    if result["failed"]:
        raise WriteNotApplied(
            f"set_optimized_media_mode: not applied: {json.dumps(result['keys'])}"
        )
    return json.dumps(result, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_set_cache_mode(mode: str) -> str:
    """Set the project's render-cache mode and read it back.

    Args:
        mode: One of ``none``, ``smart``, ``user``. ``smart`` lets Resolve
            decide what to cache; ``user`` caches only explicitly-flagged
            clips/sections; ``none`` disables the render cache.  Written to
            ``perfRenderCacheMode`` as that string.
    """
    _, project, _ = _boilerplate()
    key = mode.strip().lower()
    if key not in ("none", "smart", "user"):
        raise ValueError(f"Invalid cache mode '{mode}'. Allowed: ['none', 'smart', 'user'].")
    return json.dumps(
        _require_applied(_write_setting_checked(project, "perfRenderCacheMode", key)), indent=2
    )


@mcp.tool
@safe_resolve_call
def cutmaster_set_superscale_settings(
    scale: int,
    sharpness: float | None = None,
    noise_reduction: float | None = None,
) -> str:
    """Set the project's default SuperScale upscaling factor and read it back.

    Args:
        scale: ``0`` (Auto), ``1`` (off, native) or ``2`` / ``3`` / ``4`` (multipliers).
            Applied to clips whose SuperScale property is set in the inspector;
            this setter only changes the project default.
        sharpness: 0.0-1.0; with ``noise_reduction`` selects '2x Enhanced'
            (``scale`` must be 2).
        noise_reduction: 0.0-1.0; give both or neither (fewer arguments silently
            mean plain 2x).

    For Enhanced the read-only ``superScaleSharpnessStrength`` and
    ``superScaleNoiseReductionStrength`` are returned too.
    """
    _, project, _ = _boilerplate()
    if isinstance(scale, bool) or scale not in (0, 1, 2, 3, 4):
        raise ValueError(f"Invalid superScale '{scale}'. Allowed: 0 (Auto), 1, 2, 3, 4.")
    enhanced = sharpness is not None or noise_reduction is not None
    if not enhanced:
        return json.dumps(
            _require_applied(_write_setting_checked(project, "superScale", scale)), indent=2
        )
    if sharpness is None or noise_reduction is None:
        raise ValueError("2x Enhanced needs both sharpness and noise_reduction.")
    if scale != 2:
        raise ValueError("sharpness and noise_reduction apply to scale 2 (2x Enhanced) only.")
    for label, v in (("sharpness", sharpness), ("noise_reduction", noise_reduction)):
        if isinstance(v, bool) or not 0.0 <= float(v) <= 1.0:
            raise ValueError(f"{label} must be between 0.0 and 1.0.")
    res = readback.verify_by_readback(
        lambda: compat.set_super_scale(project, 2, float(sharpness), float(noise_reduction)),
        lambda: _get_setting(project, "superScale"),
        "2",
    )
    out = {
        "key": "superScale",
        "requested": "2 (Enhanced)",
        "readback": res["readback"],
        "verified": res["verified"],
        "superScaleSharpnessStrength": _get_setting(project, "superScaleSharpnessStrength"),
        "superScaleNoiseReductionStrength": _get_setting(
            project, "superScaleNoiseReductionStrength"
        ),
    }
    if res["verified"] is False:
        raise WriteNotApplied(f"superScale Enhanced not applied: {json.dumps(out)}")
    return json.dumps(out, indent=2)


# ---------------------------------------------------------------------------
# Phase 3 (parity): frame export, folders, presets, diagnostics, Extras packages
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call(gate=True)
def cutmaster_export_current_frame(
    output_dir: str = "", format: str = "jpg", timecode: str = ""
) -> str:
    """Export the frame under the playhead (or at ``timecode``) to an image file.

    No Gallery panel is needed and no still is left behind. The Fairlight, Deliver, Media
    and Fusion pages cannot export a frame: the call uses the Edit page and puts the page
    back. Refuses while the playhead is moving. The frame is stale after UI-only Color-page
    grade edits. The image is not returned inline; read ``path`` (or use the vision tools).

    Args:
        output_dir: Directory to export into (empty: a safe temp location). The file is
            ``<output_dir>/cutmaster-frames/<unique>/frame.<ext>``.
        format: ``jpg``, ``png`` or ``tif``.
        timecode: Export this frame instead of the playhead; the playhead is restored.

    Returns ``{path, format, size_bytes, width, height, timecode, page, route}``.
    """
    resolve, project, _ = _boilerplate()
    frame = None
    if timecode:
        tl = project.GetCurrentTimeline()
        if tl is None:
            raise TimelineNotFound("No current timeline.")
        fps = addressing.timeline_frame_rate(tl)
        if fps is None:
            raise WriteNotApplied("cannot place a timecode: the timeline frame rate is unreadable")
        frame = addressing.timecode_to_frames(
            timecode, fps, drop=addressing.timeline_drop_frame(tl)
        )
    result = _media.export_current_frame(output_dir, format, frame=frame)
    path = result["path"]
    return json.dumps(
        {
            "path": path,
            "format": result["format"],
            "size_bytes": os.path.getsize(path),
            "width": result.get("width"),
            "height": result.get("height"),
            "timecode": result.get("timecode"),
            "page": resolve.GetCurrentPage(),
            "route": result.get("route"),
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_get_current_project_folder() -> str:
    """Get the Project Manager folder the user is in: ``{name, is_root}``.

    ``GetCurrentFolder`` returns a string (``""`` at the root, measured on 21.2.1.7); some
    builds return a folder object, which is normalised.
    """
    _, pm = _connect()
    raw = pm.GetCurrentFolder()
    name = raw.GetName() if api_has(raw, "GetName") else raw
    name = "" if name is None else str(name)
    return json.dumps(
        {"name": name, "is_root": name.strip().lower() in ("", "root", "root folder")}
    )


@mcp.tool
@safe_resolve_call
def cutmaster_list_project_attributes() -> str:
    """List the projects in the current folder with their dates, notes and collaboration mode.

    Needs Resolve 21.0.4. Reads ``{name: {lastModifiedDate, creationDate, notes,
    liveCollaborationMode}}`` without opening any project.
    """
    _, pm = _connect()
    _requires_method(pm, "GetProjectAttributesInCurrentFolder", "21.0.4")
    return json.dumps(_ser(pm.GetProjectAttributesInCurrentFolder() or {}), indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_rename_project(new_name: str) -> str:
    """Rename the open project and read the name back.

    Resolve has refused ``Project.SetName`` on an open project in upstream measurements;
    when it does, this raises "not supported on an open project" and changes nothing.

    Args:
        new_name: The new, unused project name.
    """
    _, pm = _connect()
    project = pm.GetCurrentProject()
    if not project:
        raise ResolveError("No project is open.", code="PROJECT_NOT_OPEN", category="refused")
    new = new_name.strip() if isinstance(new_name, str) else ""
    if not new:
        raise InvalidAddress("new_name must be a non-empty string.")
    old = project.GetName()
    if new == old:
        raise InvalidAddress(f"the open project is already named {new!r}.")
    if new in _project_names(pm):
        raise ResolveError(
            f"a project named {new!r} already exists in this folder.",
            code="PROJECT_EXISTS",
            category="refused",
        )
    returned = project.SetName(new)
    got = project.GetName()
    if got != new:
        raise WriteNotApplied(
            f"Project.SetName({new!r}) returned {returned!r} and the project is still named "
            f"{got!r}: renaming is not supported on an open project on this build."
        )
    return json.dumps(
        {
            "renamed": True,
            "old": old,
            "new": got,
            "in_folder_list": got in _project_names(pm),
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_list_project_presets() -> str:
    """List the project settings presets (``{Name, Width, Height}``).

    ``GetProjectSettingsPresetList`` on 21.1+; the older ``GetPresetList`` (deprecated in
    21.2.1) before that. Applying a preset is not offered: preset changes before a
    project's first save have been reported to destroy the project.
    """
    _, project, _ = _boilerplate()
    for method in ("GetProjectSettingsPresetList", "GetPresetList"):
        if api_has(project, method):
            rows = getattr(project, method)() or []
            presets = [_ser(r) if isinstance(r, dict) else {"Name": str(r)} for r in rows]
            return json.dumps({"source": method, "presets": presets}, indent=2)
    raise ResolveVersionTooOld(
        "this Resolve build has neither GetProjectSettingsPresetList nor GetPresetList."
    )


@mcp.tool
@safe_resolve_call
def cutmaster_reset_intellisearch_analysis() -> str:
    """Clear the project's IntelliSearch analysis data (needs Resolve 21.0.2).

    Destructive: the analysis has to be run again. When an AI Extras package is missing
    Resolve answers with a string instead of True; that is reported as a failure with the
    reason (see ``cutmaster_list_extras_packages``).
    """
    _, project, _ = _boilerplate()
    _requires_method(project, "ResetIntellisearchAnalysis", "21.0.2")
    result = readback.ai_result(project.ResetIntellisearchAnalysis())
    if not result.ok:
        raise WriteNotApplied(
            "ResetIntellisearchAnalysis did not run: "
            f"{result.reason or 'Resolve returned ' + repr(result.value)}."
        )
    return json.dumps({"reset": True})


@mcp.tool
@safe_resolve_call
def cutmaster_check_version_support(symbol: str = "", resolve_version: str = "") -> str:
    """Will a Resolve method or tool work on this build? Answers from the ledger, never guesses.

    Args:
        symbol: ``Class.method`` (``Project.ExportCurrentFrameAsStill``), a bare method name,
            or a tool name (``cutmaster_export_current_frame``). Empty lists everything
            unavailable on the build.
        resolve_version: Ask about another build (``21.0.4``); default is the connected one.

    Each answer is ``available``, ``unavailable`` or ``unknown`` with its floor, evidence
    source and note; ``unknown`` means the ledger has no row, not that the call fails.
    """
    from ..ledger import floors, tool_map

    build = resolve_version.strip() or resolve_build().version
    known = sorted(set(floors.FLOORS) | set(floors.UNDATED))

    def row(sym: str) -> dict:
        v = floors.availability(sym, build)
        return {
            "symbol": sym,
            "verdict": str(v),
            "floor": v.floor,
            "evidence": v.evidence,
            "note": v.note,
        }

    query = symbol.strip()
    if not query:
        rows = [row(s) for s in known]
        return json.dumps(
            {
                "build": build,
                "unavailable": [r for r in rows if r["verdict"] == "unavailable"],
                "unknown_count": sum(r["verdict"] == "unknown" for r in rows),
                "checked": len(rows),
            },
            indent=2,
        )
    if query.startswith("cutmaster_"):
        symbols = list(tool_map.symbols_for(query))
        if not symbols:
            return json.dumps(
                {
                    "build": build,
                    "tool": query,
                    "results": [],
                    "note": "the ledger lists no Resolve symbols for this tool",
                },
                indent=2,
            )
    elif "." in query:
        symbols = [query]
    else:
        symbols = [s for s in known if s.partition("(")[0].partition(".")[2] == query] or [query]
    return json.dumps({"build": build, "results": [row(s) for s in symbols]}, indent=2)


_MACHINE_TTL_S = 60.0
_machine_cache: dict[str, Any] = {}


def _machine_summary() -> dict | None:
    """Tier, device and memory of this computer, or None when it cannot be read.

    Kept for a minute: reading it can run ``nvidia-smi``, which takes seconds on some machines, and
    a status call should not pay that every time.
    """
    now = time.monotonic()
    if _machine_cache and now - _machine_cache["at"] < _MACHINE_TTL_S:
        return _machine_cache["value"]
    try:
        from ..utils import machine, model_advice

        p = machine.detect_profile()
        models = model_advice.models_report(p)
        warnings = [
            w for k in ("comfortable", "with_warnings") for r in models[k] for w in r["warnings"]
        ]
        value = {
            "tier": p.tier,
            "device": p.device,
            "chip": p.chip,
            "ram_gb": p.ram_total_gb,
            "gpu_memory_gb": p.gpu_memory_gb,
            "with_warnings": [r["feature"] for r in models["with_warnings"]],
            "not_recommended": [r["feature"] for r in models["not_recommended"]],
            "warnings": list(dict.fromkeys(warnings))[:5],
        }
    except Exception:  # noqa: BLE001 - a diagnostic field, never a failure
        return None
    _machine_cache.update(at=now, value=value)
    return value


@mcp.tool
@safe_resolve_call(gate=False)
def cutmaster_runtime_status() -> str:
    """One diagnostic read: connection, edition, version, project library, project, page, render.

    Every field is read on its own, so one failing call does not hide the others (a failure
    is listed under ``errors``). ``library`` None means Resolve is attached to no project
    library: calls then hang or return False forever, and ``wedged`` is true with the remedy.
    ``machine`` is this computer's tier for the local models (``cutmaster-ai doctor`` lists which
    ones it runs comfortably).
    """
    machine = _machine_summary()
    resolve = get_resolve()
    if not resolve:
        failure = last_failure()
        return json.dumps(
            {
                "connected": False,
                "reason": str(failure) if failure else "Resolve is not reachable.",
                "machine": machine,
            }
        )
    out: dict[str, Any] = {"connected": True, "machine": machine}
    errors: dict[str, str] = {}

    def field(key: str, read) -> Any:
        try:
            out[key] = value = read()
        except Exception as exc:  # noqa: BLE001 - a diagnostic reports each failure and goes on
            out[key] = value = None
            errors[key] = f"{type(exc).__name__}: {exc}"
        return value

    build = resolve_build()
    out["edition"] = None if build.studio is None else ("Studio" if build.studio else "Free")
    field("version", resolve.GetVersionString)
    field("version_fields", lambda: _ser(resolve.GetVersion()))
    pm = field("_pm", resolve.GetProjectManager)
    out.pop("_pm", None)
    project = None
    if pm:
        library = field("library", lambda: _ser(compat.current_project_library(pm)))
        project = field("_project", pm.GetCurrentProject)
        out.pop("_project", None)
        out["wedged"] = library is None and "library" not in errors
        if out["wedged"]:
            out["remedy"] = (
                "Resolve is attached to no project library; open the Project Manager in "
                "Resolve and select one (cutmaster_switch_database)."
            )
    field("project", lambda: project.GetName() if project else None)
    field("page", resolve.GetCurrentPage)
    field("rendering", lambda: bool(project.IsRenderingInProgress()) if project else None)
    if errors:
        out["errors"] = errors
    return json.dumps(out, indent=2)


# --- Extras packages (21.2) ------------------------------------------------

_EXTRAS_KEYS = ("name", "description", "status", "progress", "downloadSize", "installedSize")


def _extras_list(resolve) -> list[dict]:
    _requires_method(resolve, "GetExtrasPackages", "21.2")
    return [
        {k: row.get(k) for k in _EXTRAS_KEYS}
        for row in (resolve.GetExtrasPackages() or [])
        if isinstance(row, dict)
    ]


def _extras_entry(rows: list[dict], name: str) -> dict:
    wanted = name.strip().lower() if isinstance(name, str) else ""
    for row in rows:
        if str(row.get("name", "")).lower() == wanted and wanted:
            return row
    raise AddressNotFound(
        f"no Extras package named {name!r}. Available: "
        f"{', '.join(str(r.get('name')) for r in rows) or 'none'}.",
        unresolved=[name],
    )


@mcp.tool
@safe_resolve_call
def cutmaster_list_extras_packages() -> str:
    """List the Extras Download Manager packages (optional AI models and tools; needs 21.2).

    Each entry is ``{name, description, status, progress, downloadSize, installedSize}``;
    ``status`` is ``installed``, ``downloading``, ``installing`` or ``notInstalled`` and
    ``progress`` runs 0.0-1.0 for that phase. AI calls (extended transcription models,
    slate analysis, IntelliSearch, speech generation) fail or answer with an error string
    when their package is missing; this says which are installed.
    """
    resolve = get_resolve()
    if not resolve:
        raise ResolveNotRunning("DaVinci Resolve is not running.")
    return json.dumps(_extras_list(resolve), indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_install_extras_package(name: str, confirm: bool = False) -> str:
    """Queue the download and install of an Extras package and its dependencies (needs 21.2).

    Downloads gigabytes and uses disk, so it needs ``confirm=True``; the refusal states the
    size. The call only queues: it returns the status at once and never waits. Poll
    ``cutmaster_list_extras_packages``.

    Args:
        name: Package name from the list; it must be ``notInstalled``.
        confirm: Accept the download.
    """
    resolve = get_resolve()
    if not resolve:
        raise ResolveNotRunning("DaVinci Resolve is not running.")
    entry = _extras_entry(_extras_list(resolve), name)
    if entry["status"] != "notInstalled":
        raise ResolveError(
            f"Extras package {entry['name']!r} is {entry['status']!r}, not notInstalled.",
            code="PACKAGE_NOT_INSTALLABLE",
            category="refused",
        )
    if not confirm:
        size = entry.get("downloadSize") or 0
        raise ConfirmationRequired(
            f"Installing {entry['name']!r} downloads {size / 1e9:.1f} GB "
            f"({size} bytes) and installs {(entry.get('installedSize') or 0) / 1e9:.1f} GB. "
            "Call again with confirm=True."
        )
    returned = resolve.InstallExtrasPackage(entry["name"])
    now = _extras_entry(_extras_list(resolve), entry["name"])
    return json.dumps(
        {
            "queued": now["status"] != "notInstalled",
            "returned": returned,
            "status": now["status"],
            "progress": now["progress"],
            "next": "cutmaster_list_extras_packages",
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_uninstall_extras_package(name: str, confirm: bool = False) -> str:
    """Queue the removal of an Extras package, or cancel its download (needs 21.2).

    Removing a package makes the AI calls that depend on it fail. Needs ``confirm=True``.

    Args:
        name: Package name from the list; it must not be ``notInstalled``.
        confirm: Accept the removal.
    """
    resolve = get_resolve()
    if not resolve:
        raise ResolveNotRunning("DaVinci Resolve is not running.")
    entry = _extras_entry(_extras_list(resolve), name)
    if entry["status"] == "notInstalled":
        raise ResolveError(
            f"Extras package {entry['name']!r} is already notInstalled.",
            code="PACKAGE_NOT_INSTALLED",
            category="refused",
        )
    if not confirm:
        raise ConfirmationRequired(
            f"Removing {entry['name']!r} (status {entry['status']!r}) makes the AI calls that "
            "need it fail. Call again with confirm=True."
        )
    returned = resolve.UninstallExtrasPackage(entry["name"])
    now = _extras_entry(_extras_list(resolve), entry["name"])
    return json.dumps(
        {
            "queued": True,
            "returned": returned,
            "status": now["status"],
            "progress": now["progress"],
            "next": "cutmaster_list_extras_packages",
        },
        indent=2,
    )
