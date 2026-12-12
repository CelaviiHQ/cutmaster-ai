"""Shared connection helpers for the v7 probe scripts (not a public module).

Connects to a running DaVinci Resolve Studio the same way ``research/work/probe.py``
did, and holds the scratch-project guard every write-capable probe uses.
"""

from __future__ import annotations

import os
import sys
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
    resolve = dvr.scriptapp("Resolve")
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
