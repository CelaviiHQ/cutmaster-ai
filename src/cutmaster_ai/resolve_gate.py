"""Serialise Resolve scripting calls (L0-F-022).

The scripting bridge runs one call at a time.  Two parallel tool calls from
one client (FastMCP runs sync tools in a thread pool) or a call from the panel
process while the MCP server is mid-call can wedge it.  The gate is:

* an in-process re-entrant lock (threads), plus
* an ``fcntl.flock`` lock file shared by every process on the machine
  (``~/Library/Caches/cutmaster-ai/resolve.lock``; override with
  ``CUTMASTER_GATE_LOCK`` so tests and a second checkout can isolate), plus
* a holder sidecar (``<lock>.holder.json``) naming pid, tool and start time so
  a waiter's ``ResolveBusy`` says who it is waiting for.

Public API::

    with hold("tool_name"): ...        # also usable as @hold("tool_name")
    with released(): ...               # drop the gate around a non-Resolve segment
    with long_resolve_op("transcribe"):  # name a long operation for busy errors
    active_long_ops() -> dict

Wait time defaults to 30 s (``CUTMASTER_GATE_TIMEOUT``) and then raises
``ResolveBusy`` carrying ``.holder`` and ``.since``.  Windows ``msvcrt``
locking is not ported: without ``fcntl`` only the in-process half applies.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import threading
import time
from collections.abc import Iterator
from pathlib import Path

from .errors import ResolveBusy

try:  # pragma: no cover - platform dependent
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

log = logging.getLogger("cutmaster-ai")

_DEFAULT_TIMEOUT = 30.0
_POLL = 0.05

_rlock = threading.RLock()
_state_lock = threading.Lock()  # guards the fields below
_depth = 0
_owner: int | None = None
_fd: int | None = None
_label: str | None = None
_since: float | None = None
_ops: dict[str, float] = {}
_warned_no_fcntl = False


def lock_path() -> Path:
    """Lock file path, read at call time so tests can redirect it."""
    override = os.getenv("CUTMASTER_GATE_LOCK")
    if override:
        return Path(override)
    return Path.home() / "Library" / "Caches" / "cutmaster-ai" / "resolve.lock"


def _holder_path() -> Path:
    return Path(str(lock_path()) + ".holder.json")


def _ops_path() -> Path:
    return Path(str(lock_path()) + ".ops.json")


def default_timeout() -> float:
    try:
        return float(os.getenv("CUTMASTER_GATE_TIMEOUT", _DEFAULT_TIMEOUT))
    except ValueError:
        return _DEFAULT_TIMEOUT


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_json(path: Path, data: dict) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(data))
        os.replace(tmp, path)
    except OSError as exc:
        log.debug("gate sidecar write failed: %s", exc)


def active_long_ops() -> dict:
    """Long operations registered by any live process: ``{kind: {pid, since}}``."""
    ops: dict[str, dict] = {}
    for kind, info in _read_json(_ops_path()).items():
        if isinstance(info, dict) and _pid_alive(int(info.get("pid", 0) or 0)):
            ops[kind] = info
    return ops


def _busy(label: str, waited: float) -> ResolveBusy:
    holder = _read_json(_holder_path())
    in_proc = _label is not None and _owner is not None
    if not holder and in_proc:
        holder = {"tool": _label, "pid": os.getpid(), "since": _since}
    ops = active_long_ops()
    if holder and holder.get("pid") and not _pid_alive(int(holder["pid"])):
        holder = {}
    since = holder.get("since") if holder else None
    if holder:
        age = f" for {int(time.time() - since)} s" if since else ""
        who = f"busy with {holder.get('tool', 'another call')}{age} (pid {holder.get('pid')})"
    elif ops:
        kind, info = next(iter(ops.items()))
        age = f" for {int(time.time() - info['since'])} s" if info.get("since") else ""
        who = f"busy with {kind}{age}"
        holder = {"tool": kind, "pid": info.get("pid")}
        since = info.get("since")
    else:
        who = "busy"
    return ResolveBusy(
        f"Resolve is {who}; {label} waited {int(waited)} s.",
        holder=holder or None,
        since=since,
    )


def _acquire(label: str, timeout: float | None) -> None:
    global _depth, _owner, _fd, _label, _since
    timeout = default_timeout() if timeout is None else timeout
    start = time.monotonic()
    deadline = start + timeout
    me = threading.get_ident()

    if not _rlock.acquire(timeout=max(0.0, timeout)):
        raise _busy(label, time.monotonic() - start)
    try:
        if _depth > 0 and _owner == me:
            _depth += 1
            return
        fd = _take_file_lock(deadline, label, start)
        with _state_lock:
            _fd = fd
            _depth = 1
            _owner = me
            _label = label
            _since = time.time()
        _write_json(_holder_path(), {"pid": os.getpid(), "tool": label, "since": _since})
    except BaseException:
        _rlock.release()
        raise


def _take_file_lock(deadline: float, label: str, start: float) -> int | None:
    global _warned_no_fcntl
    if fcntl is None:
        if not _warned_no_fcntl:
            _warned_no_fcntl = True
            log.warning("fcntl unavailable: Resolve gate is per-process only")
        return None
    path = lock_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(path), os.O_RDWR | os.O_CREAT, 0o600)
    except OSError as exc:
        log.warning("Resolve gate lock file unavailable (%s); per-process only", exc)
        return None
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except OSError:
            if time.monotonic() >= deadline:
                os.close(fd)
                raise _busy(label, time.monotonic() - start) from None
            time.sleep(_POLL)


def _release() -> None:
    global _depth, _owner, _fd, _label, _since
    with _state_lock:
        _depth -= 1
        last = _depth == 0
        fd = _fd
        if last:
            _owner = None
            _fd = None
            _label = None
            _since = None
    if last:
        with contextlib.suppress(OSError):
            _holder_path().unlink()
        if fd is not None:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
            with contextlib.suppress(OSError):
                os.close(fd)
    _rlock.release()


@contextlib.contextmanager
def hold(label: str, timeout: float | None = None) -> Iterator[None]:
    """Hold the gate for the body.  Re-entrant per thread.  Also a decorator."""
    _acquire(label, timeout)
    try:
        yield
    finally:
        _release()


@contextlib.contextmanager
def released() -> Iterator[None]:
    """Drop the gate for this thread around a segment that does no Resolve calls.

    A no-op when this thread does not hold it.  Re-acquires (same label, full
    depth) afterwards; if it cannot, ``ResolveBusy`` is raised.
    """
    me = threading.get_ident()
    with _state_lock:
        mine = _depth > 0 and _owner == me
        n = _depth if mine else 0
        label = _label or "resolve"
    if not mine:
        yield
        return
    for _ in range(n):
        _release()
    try:
        yield
    finally:
        for _ in range(n):
            _acquire(label, None)


@contextlib.contextmanager
def long_resolve_op(kind: str) -> Iterator[None]:
    """Name a long operation so a second caller's busy error says what runs.

    Stays registered while the gate itself may be released between polls.
    """
    since = time.time()
    _ops[kind] = since
    ops = _read_json(_ops_path())
    ops[kind] = {"pid": os.getpid(), "since": since}
    _write_json(_ops_path(), ops)
    try:
        yield
    finally:
        _ops.pop(kind, None)
        ops = _read_json(_ops_path())
        if ops.get(kind, {}).get("pid") == os.getpid():
            ops.pop(kind, None)
            if ops:
                _write_json(_ops_path(), ops)
            else:
                with contextlib.suppress(OSError):
                    _ops_path().unlink()
