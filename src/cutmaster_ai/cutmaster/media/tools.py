"""ffmpeg / ffprobe discovery and child-process calls for the pipeline.

Every subprocess in ``cutmaster/`` goes through :func:`run` (L0's ``safe_run``:
stdin closed, hard deadline with process-tree kill, UTF-8 output). Over MCP
stdio the server's stdin is the JSON-RPC stream and ffmpeg has been measured
reading it, so no child may inherit it.

Tool discovery uses L0's ``find_tool`` (PATH extended with the Homebrew
directories: a macOS app started from launchd has a minimal ``PATH``) and adds
``/opt/local/bin`` and the running interpreter's own script directory.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from ...utils import proc

#: Default deadlines, seconds. ``CUTMASTER_SUBPROCESS_TIMEOUT_S`` overrides every one.
FFPROBE_TIMEOUT_S = 30.0
FRAME_TIMEOUT_S = 120.0
SEGMENT_TIMEOUT_S = 120.0
CONCAT_TIMEOUT_S = 300.0
SCAN_TIMEOUT_S = 300.0

_EXTRA_DIRS = ("/opt/local/bin",)


def timeout(default: float) -> float:
    """``default`` unless ``CUTMASTER_SUBPROCESS_TIMEOUT_S`` holds a positive number."""
    raw = os.environ.get("CUTMASTER_SUBPROCESS_TIMEOUT_S")
    try:
        value = float(raw) if raw else 0.0
    except ValueError:
        return default
    return value if value > 0 else default


def search_dirs() -> list[str]:
    """Every directory :func:`find_tool` looks in, in order."""
    dirs = [d for d in proc.extend_path().split(os.pathsep) if d]
    dirs += [d for d in _EXTRA_DIRS if d not in dirs]
    script_dir = str(Path(sys.executable).parent)
    if script_dir not in dirs:
        dirs.append(script_dir)
    return dirs


def find_tool(name: str) -> str | None:
    """Absolute path of ``name`` or ``None``."""
    found = proc.find_tool(name)
    if found:
        return found
    return shutil.which(name, path=os.pathsep.join(search_dirs()))


def require_tool(*names: str) -> None:
    """Raise ``FileNotFoundError`` naming every directory searched when a tool is missing."""
    missing = [n for n in names if find_tool(n) is None]
    if missing:
        raise FileNotFoundError(
            f"{', '.join(missing)} not found. Searched: {', '.join(search_dirs())}. "
            "Install ffmpeg (for example `brew install ffmpeg`)."
        )


def refuse_option_like(path) -> None:
    """Raise ``ValueError`` when ``path`` would be read as a command-line option.

    A path starting with ``-`` reaches ffprobe/ffmpeg as an option (``-report``
    makes ffprobe write a log file). Absolute and ``./``-prefixed paths are fine.
    """
    message = proc.option_like_path_error(str(path))
    if message:
        raise ValueError(message)


def ffmpeg(*args: str) -> list[str]:
    """ffmpeg command line: resolved binary, ``-nostdin -hide_banner``, then ``args``."""
    return proc.ffmpeg_cmd(*args, ffmpeg=find_tool("ffmpeg"))


def ffprobe(*args: str) -> list[str]:
    return [find_tool("ffprobe") or "ffprobe", *args]


def run(cmd: list[str], default_timeout: float, what: str) -> proc.ProcResult:
    """Run ``cmd`` with stdin closed and a deadline. Non-zero exit is the caller's to check.

    Raises ``RuntimeError`` when the child times out or cannot be started, so a
    hung ffmpeg cannot hold a worker thread forever.
    """
    limit = timeout(default_timeout)
    result = proc.safe_run(cmd, timeout=limit)
    if result.timed_out:
        raise RuntimeError(f"{what} timed out after {limit:g}s and was killed")
    if result.error:
        raise RuntimeError(f"{what} could not start: {result.error}")
    return result
