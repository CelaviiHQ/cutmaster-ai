"""Shared connection helpers for the v7 probe scripts (not a public module).

Connects to a running DaVinci Resolve Studio the same way ``research/work/probe.py``
did, and holds the scratch-project guard every write-capable probe uses.
"""

from __future__ import annotations

import contextlib
import faulthandler
import os
import sys
from collections.abc import Iterator
from pathlib import Path

SCRATCH_PROJECT = "CutMaster-v7-Test"
ROOT = Path(__file__).resolve().parent.parent
SURFACES_DIR = ROOT / "src" / "cutmaster_ai" / "ledger" / "surfaces"
DATA_DIR = ROOT / "src" / "cutmaster_ai" / "ledger" / "data"
PROBE_DIR = ROOT / ".probe"

_MAC_API = "/Library/Application Support/Blackmagic Design/DaVinci Resolve/Developer/Scripting"
_MAC_LIB = (
    "/Applications/DaVinci Resolve/DaVinci Resolve.app/Contents/Libraries/Fusion/fusionscript.so"
)


def connect():
    """Return the Resolve object or exit with a clear message."""
    api = os.environ.get("RESOLVE_SCRIPT_API", _MAC_API)
    sys.path.append(os.path.join(api, "Modules"))
    os.environ.setdefault("RESOLVE_SCRIPT_LIB", _MAC_LIB)
    try:
        import DaVinciResolveScript as dvr  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001 - report any import failure verbatim
        sys.exit(f"cannot import DaVinciResolveScript: {exc!r}")
    # A hung Resolve blocks scriptapp() in native code where SIGALRM never fires; faulthandler's C
    # watchdog still ends the process (measured 2026-12-12), so a probe cannot hang forever here.
    faulthandler.dump_traceback_later(45, exit=True)
    try:
        resolve = dvr.scriptapp("Resolve")
    finally:
        faulthandler.cancel_dump_traceback_later()
    if not resolve:
        sys.exit("DaVinci Resolve is not running, or external scripting is disabled.")
    return resolve


def open_scratch(resolve, *, create: bool = False):
    """Return the open ``CutMaster-v7-Test`` project, or exit.

    Never switches projects: the caller must already have it open (the
    production project is in use by other sessions). ``make_scratch_project.py``
    is the only script allowed to open or create it.
    """
    project = resolve.GetProjectManager().GetCurrentProject()
    name = project.GetName() if project else None
    if name != SCRATCH_PROJECT:
        sys.exit(
            f"refusing to run: the open project is {name!r}, not {SCRATCH_PROJECT!r}. "
            "Run scripts/make_scratch_project.py first (it prints how to restore the previous project)."
        )
    return project


def safe(fn, *args, **kwargs):
    """Call ``fn`` and return ``{"ok", "value" | "error"}``; never raises."""
    try:
        return {"ok": True, "value": fn(*args, **kwargs)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


@contextlib.contextmanager
def lane_session(label: str, *, timeout: float = 900.0, deadline: float = 600.0) -> Iterator[tuple]:
    """Hold the Resolve gate, require the scratch project, restore the user's state.

    Yields ``(resolve, project, media_pool)``. Resolve's current project, timeline,
    media-pool folder and page are global and shared with every other agent, so a
    probe holds ``cutmaster_ai.resolve_gate`` for its whole run and puts the
    current timeline, folder and page back when it ends. ``timeout`` is how long to
    wait for another holder (the default 30 s of the gate is too short for a queue
    of probes). ``deadline`` is how long this process may keep the gate: past it the
    process ends (faulthandler watchdog), because a call stuck inside a hung Resolve can
    be interrupted by nothing else and would block every other agent.
    """
    from cutmaster_ai.resolve_gate import hold

    with hold(f"probe:{label}", timeout=timeout, deadline=deadline):
        resolve = connect()
        project = open_scratch(resolve)
        pool = project.GetMediaPool()
        start_tl, start_folder, start_page = (
            project.GetCurrentTimeline(),
            pool.GetCurrentFolder(),
            resolve.GetCurrentPage(),
        )
        try:
            yield resolve, project, pool
        finally:
            with contextlib.suppress(Exception):
                if start_folder:
                    pool.SetCurrentFolder(start_folder)
            with contextlib.suppress(Exception):
                if start_tl:
                    project.SetCurrentTimeline(start_tl)
            with contextlib.suppress(Exception):
                if start_page and resolve.GetCurrentPage() != start_page:
                    resolve.OpenPage(start_page)


def timelines_by_name(project) -> dict:
    """``{name: Timeline}`` for the open project (last one wins on a duplicate name)."""
    out = {}
    for i in range(1, (project.GetTimelineCount() or 0) + 1):
        tl = project.GetTimelineByIndex(i)
        if tl:
            out[tl.GetName()] = tl
    return out


def find_clip(pool, folder_name: str, clip_name: str):
    """A clip by bin name and clip name from the scratch project's fixtures, or ``None``."""
    root = pool.GetRootFolder()
    folders = [root] if folder_name in ("", "Master") else []
    folders += [f for f in root.GetSubFolderList() or [] if f.GetName() == folder_name]
    for f in folders:
        for c in f.GetClipList() or []:
            if c.GetName() == clip_name:
                return c
    return None


def delete_timelines_named(project, pool, prefix: str) -> int:
    """Delete every timeline whose name starts with ``prefix``; returns how many."""
    doomed = [t for n, t in timelines_by_name(project).items() if n.startswith(prefix)]
    keep = next(
        (t for n, t in timelines_by_name(project).items() if not n.startswith(prefix)), None
    )
    if doomed and keep:
        project.SetCurrentTimeline(keep)
        pool.DeleteTimelines(doomed)
    return len(doomed)


def folder_named(pool, name: str):
    """A first-level bin of the scratch project by name (``Master`` is the root), or ``None``."""
    root = pool.GetRootFolder()
    if name in ("", "Master"):
        return root
    return next((f for f in root.GetSubFolderList() or [] if f.GetName() == name), None)
