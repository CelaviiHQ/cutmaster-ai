"""Subprocess helper: stdin closed, hard timeout, process-tree kill, tool discovery.

The MCP server speaks JSON-RPC over stdio, so a child that inherits stdin can
eat protocol bytes and a child that inherits stdout can write into the stream.
Every spawn in the package goes through this module (L0-F-020).

Stdlib only; never writes to stdout.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

__all__ = [
    "ProcResult",
    "child_env",
    "extend_path",
    "ffmpeg_cmd",
    "find_tool",
    "kill_tree",
    "launch_detached",
    "option_like_path_error",
    "safe_popen",
    "safe_run",
    "timeout_for",
    "which_tool",
]

_IS_WINDOWS = sys.platform == "win32"

#: Directories a launchd / GUI-launched process lacks on PATH.
EXTRA_PATH_DIRS = ("/opt/homebrew/bin", "/usr/local/bin")

#: Grace after SIGTERM before SIGKILL, and the longest we wait after SIGKILL.
_TERM_GRACE_S = 0.5
_KILL_WAIT_S = 1.0


@dataclass
class ProcResult:
    """Outcome of ``safe_run``. Never raises for non-zero exit or timeout."""

    args: list[str]
    returncode: int | None  # None when the child could not be reaped in time
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    elapsed: float = 0.0
    error: str | None = None  # spawn failure text (e.g. tool not found)
    extra: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out and self.error is None


# --------------------------------------------------------------------------
# Environment and tool discovery
# --------------------------------------------------------------------------


def extend_path(path: str | None = None) -> str:
    """Return PATH with the Homebrew directories appended when missing."""
    current = os.environ.get("PATH", "") if path is None else path
    parts = [p for p in current.split(os.pathsep) if p]
    for d in EXTRA_PATH_DIRS:
        if d not in parts and os.path.isdir(d):
            parts.append(d)
    return os.pathsep.join(parts)


def child_env(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """Environment for a child process.

    Scrubs ``PYTHONHOME``/``PYTHONPATH`` (a child Python, e.g. whisper, dies
    with 'SRE module mismatch' when it inherits ours) and extends PATH so
    Homebrew tools resolve under launchd and GUI clients.
    """
    env = dict(os.environ)
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    env["PATH"] = extend_path(env.get("PATH"))
    if extra:
        env.update(extra)
    return env


def which_tool(name: str) -> str | None:
    """Resolve *name* to an absolute path, or None.

    Searches PATH extended with the Homebrew directories, so ``ffmpeg`` is found
    when the server runs under Studio or a GUI MCP client with a minimal PATH.
    """
    return shutil.which(name, path=extend_path())


find_tool = which_tool  # L7 and L8 asked for different spellings of one function


def option_like_path_error(path: str) -> str | None:
    """Message when *path* would be read as an option by ffmpeg/ffprobe/whisper."""
    if isinstance(path, str | os.PathLike) and str(path).startswith("-"):
        return (
            f"Path {str(path)!r} begins with '-' and would be read as a command-line "
            "option; pass an absolute path or prefix it with './'."
        )
    return None


def ffmpeg_cmd(*args: str, ffmpeg: str | None = None, audio_only: bool = False) -> list[str]:
    """Build an ffmpeg command line with ``-nostdin -hide_banner`` (``-vn`` for audio scans)."""
    exe = ffmpeg or which_tool("ffmpeg") or "ffmpeg"
    cmd = [exe, "-nostdin", "-hide_banner"]
    if audio_only:
        cmd.append("-vn")
    cmd.extend(str(a) for a in args)
    return cmd


def timeout_for(
    duration_s: float | None,
    *,
    factor: float = 0.5,
    floor: float = 60.0,
    ceiling: float = 4 * 3600.0,
) -> float:
    """Scale a time limit with media duration so long files are not killed by a fixed limit."""
    if not duration_s or duration_s <= 0:
        return floor
    return max(floor, min(ceiling, floor + duration_s * factor))


# --------------------------------------------------------------------------
# Process-tree kill
# --------------------------------------------------------------------------


def kill_tree(proc: subprocess.Popen, *, wait: float = _KILL_WAIT_S) -> bool:
    """Kill *proc* and its whole process group. Returns True once reaped.

    A child in uninterruptible kernel wait ignores SIGKILL; we abandon it after
    *wait* seconds instead of blocking forever (returns False).
    """
    if proc.poll() is not None:
        return True
    if _IS_WINDOWS:  # pragma: no cover - macOS-first package
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
        except Exception:
            proc.kill()
    else:
        for sig, grace in ((signal.SIGTERM, _TERM_GRACE_S), (signal.SIGKILL, wait)):
            try:
                os.killpg(proc.pid, sig)
            except (ProcessLookupError, PermissionError):
                try:
                    proc.send_signal(sig)
                except Exception:
                    pass
            deadline = time.monotonic() + grace
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    return True
                time.sleep(0.02)
    return proc.poll() is not None


# --------------------------------------------------------------------------
# Spawning
# --------------------------------------------------------------------------


def _popen_kwargs(env: Mapping[str, str] | None, cwd: str | None) -> dict:
    kw: dict = {
        "stdin": subprocess.DEVNULL,
        "env": dict(env) if env is not None else child_env(),
        "cwd": cwd,
    }
    if not _IS_WINDOWS:
        kw["start_new_session"] = True
    return kw


def safe_popen(
    cmd: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    cwd: str | None = None,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
) -> subprocess.Popen:
    """``Popen`` with stdin closed and its own session (so ``kill_tree`` reaches children)."""
    return subprocess.Popen(
        [str(c) for c in cmd],
        stdout=stdout,
        stderr=stderr,
        encoding="utf-8",
        errors="replace",
        **_popen_kwargs(env, cwd),
    )


def safe_run(
    cmd: Sequence[str],
    timeout: float | None = 60.0,
    *,
    env: Mapping[str, str] | None = None,
    cwd: str | None = None,
) -> ProcResult:
    """Run *cmd* with stdin closed and a hard deadline; never raises for failures.

    On timeout the whole process group is killed and the call returns within
    about ``timeout`` plus the kill grace (``subprocess.run(timeout=)`` can wait
    forever on a child that ignores SIGKILL). ``timeout=None`` means no limit.
    """
    args = [str(c) for c in cmd]
    start = time.monotonic()
    try:
        proc = safe_popen(args, env=env, cwd=cwd)
    except OSError as exc:
        return ProcResult(args, None, error=f"{type(exc).__name__}: {exc}")
    try:
        out, err = proc.communicate(timeout=timeout)
        return ProcResult(
            args, proc.returncode, out or "", err or "", elapsed=time.monotonic() - start
        )
    except subprocess.TimeoutExpired:
        reaped = kill_tree(proc)
        out = err = ""
        if reaped:
            try:
                out, err = proc.communicate(timeout=1.0)
            except Exception:
                pass
        return ProcResult(
            args,
            proc.returncode if reaped else None,
            out or "",
            err or "",
            timed_out=True,
            elapsed=time.monotonic() - start,
            extra={"reaped": reaped},
        )


def launch_detached(cmd: Sequence[str], *, env: Mapping[str, str] | None = None) -> int:
    """Start *cmd* fully detached (own session, stdin/out/err to /dev/null); returns its pid.

    For launching Resolve: a child holding our stderr pipe outlives the MCP
    client and then refuses new scripting connections, and one holding stdout
    can write into the JSON-RPC stream.
    """
    kw: dict = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "env": dict(env) if env is not None else child_env(),
        "close_fds": True,
    }
    if not _IS_WINDOWS:
        kw["start_new_session"] = True
    return subprocess.Popen([str(c) for c in cmd], **kw).pid
