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
    with hold("x", exclusive=True):    # released() (and so jobwait's polling) keeps the gate
    with long_resolve_op("transcribe"):  # name a long operation for busy errors
    active_long_ops() -> dict

Wait time defaults to 30 s (``CUTMASTER_GATE_TIMEOUT``) and then raises
``ResolveBusy`` carrying ``.holder`` and ``.since``.  Windows ``msvcrt``
locking is not ported: without ``fcntl`` only the in-process half applies.

A hung Resolve (measured 2026-12-12: a deadlock inside Resolve's Fusion settings sync)
blocks the holder inside a native call that no signal or Python timeout interrupts, so the
gate has two ways out:

* **waiter side**: once the holder has kept the gate past ``CUTMASTER_GATE_HUNG_AFTER``
  seconds (default 120) the waiter asks Resolve for its version from a child process
  (``resolve.probe_responsive``); if that is also unanswered it raises ``ResolveHung``
  at once instead of waiting out its own timeout;
* **holder side** (opt in): ``hold(label, deadline=seconds)`` or ``CUTMASTER_GATE_DEADLINE``
  arms ``faulthandler.dump_traceback_later(seconds, exit=True)``, whose C watchdog thread
  prints every thread's traceback and ends the process even while the main thread is stuck
  in Resolve.  The kernel drops the lock with the process, so waiters proceed.  The probe
  scripts use it; the MCP server does not set it (it would end the server).
"""

from __future__ import annotations

import contextlib
import faulthandler
import json
import logging
import os
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

from .errors import ResolveBusy, ResolveHung

try:  # pragma: no cover - platform dependent
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

log = logging.getLogger("cutmaster-ai")

_DEFAULT_TIMEOUT = 30.0
_DEFAULT_HUNG_AFTER = 120.0
_HUNG_CHECK_EVERY = 10.0
_POLL = 0.05

_rlock = threading.RLock()
_tl = (
    threading.local()
)  # per thread: ``orphans`` (levels lost by a failed re-acquire), ``exclusive``
_state_lock = threading.Lock()  # guards the fields below
_depth = 0
_owner: int | None = None
_fd: int | None = None
_label: str | None = None
_since: float | None = None
_ops: dict[str, float] = {}
_warned_no_fcntl = False
_deadline_s: float | None = None
_hung_checked: tuple[float, bool] | None = None  # (monotonic time, probe said hung)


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


def hung_after() -> float:
    try:
        return float(os.getenv("CUTMASTER_GATE_HUNG_AFTER", _DEFAULT_HUNG_AFTER))
    except ValueError:
        return _DEFAULT_HUNG_AFTER


def default_deadline() -> float | None:
    try:
        value = float(os.getenv("CUTMASTER_GATE_DEADLINE", "0"))
    except ValueError:
        return None
    return value if value > 0 else None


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


def _diagnose_hung(label: str, waited: float) -> ResolveHung | None:
    """``ResolveHung`` when the holder is overdue and a child-process probe gets no answer.

    The probe runs at most once per ``_HUNG_CHECK_EVERY`` seconds across waiters in this process.
    """
    global _hung_checked
    holder = _read_json(_holder_path())
    pid = int(holder.get("pid", 0) or 0)
    since = holder.get("since")
    if not holder or not since or pid == os.getpid() or not _pid_alive(pid):
        return None
    held = time.time() - float(since)
    if held < hung_after():
        return None
    now = time.monotonic()
    if _hung_checked is not None and now - _hung_checked[0] < _HUNG_CHECK_EVERY:
        return _hung_error(holder, held, waited, label) if _hung_checked[1] else None
    from . import resolve

    probe = resolve.probe_responsive(float(os.getenv("CUTMASTER_PROBE_TIMEOUT", "6") or 6))
    _hung_checked = (time.monotonic(), bool(probe.get("hung")))
    return _hung_error(holder, held, waited, label) if probe.get("hung") else None


def _hung_error(holder: dict, held: float, waited: float, label: str) -> ResolveHung:
    return ResolveHung(
        f"{holder.get('tool', 'another call')} (pid {holder.get('pid')}) has held the Resolve gate "
        f"for {int(held)} s and Resolve did not answer a scripting probe either; {label} waited "
        f"{int(waited)} s. If {holder.get('tool', 'that call')} is a long export or render, it may "
        "still be working.",
        holder=holder,
        since=holder.get("since"),
    )


def _acquire(label: str, timeout: float | None, deadline: float | None = None) -> None:
    global _depth, _owner, _fd, _label, _since, _deadline_s
    timeout = default_timeout() if timeout is None else timeout
    start = time.monotonic()
    deadline_at = start + timeout
    me = threading.get_ident()

    if not _rlock.acquire(timeout=max(0.0, timeout)):
        raise _busy(label, time.monotonic() - start)
    try:
        if _depth > 0 and _owner == me:
            _depth += 1
            return
        fd = _take_file_lock(deadline_at, label, start)
        with _state_lock:
            _fd = fd
            _depth = 1
            _owner = me
            _label = label
            _since = time.time()
            _deadline_s = deadline if deadline is not None else default_deadline()
        _write_json(_holder_path(), {"pid": os.getpid(), "tool": label, "since": _since})
        if _deadline_s:
            faulthandler.dump_traceback_later(_deadline_s, exit=True, file=sys.stderr)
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
    next_check = time.monotonic() + _HUNG_CHECK_EVERY
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except OSError:
            now = time.monotonic()
            if now >= next_check:
                next_check = now + _HUNG_CHECK_EVERY
                hung = _diagnose_hung(label, now - start)
                if hung is not None:
                    os.close(fd)
                    raise hung from None
            if now >= deadline:
                os.close(fd)
                hung = _diagnose_hung(label, now - start)
                raise (hung or _busy(label, now - start)) from None
            time.sleep(_POLL)


def _release() -> None:
    global _depth, _owner, _fd, _label, _since, _deadline_s
    me = threading.get_ident()
    with _state_lock:
        holding = _depth > 0 and _owner == me
    if not holding and getattr(_tl, "orphans", 0) > 0:
        # A ``released()`` block could not re-acquire the gate (``ResolveBusy``), so the levels
        # its enclosing ``hold`` blocks are about to exit were already given up.
        _tl.orphans -= 1
        return
    with _state_lock:
        _depth -= 1
        last = _depth == 0
        fd = _fd
        if last:
            _owner = None
            _fd = None
            _label = None
            _since = None
            armed = _deadline_s
            _deadline_s = None
    if last:
        if armed:
            faulthandler.cancel_dump_traceback_later()
        with contextlib.suppress(OSError):
            _holder_path().unlink()
        if fd is not None:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
            with contextlib.suppress(OSError):
                os.close(fd)
    _rlock.release()


@contextlib.contextmanager
def hold(
    label: str,
    timeout: float | None = None,
    *,
    deadline: float | None = None,
    exclusive: bool = False,
) -> Iterator[None]:
    """Hold the gate for the body.  Re-entrant per thread.  Also a decorator.

    ``deadline`` (seconds) ends the whole process if the outermost hold lasts longer; see the
    module docstring.  Only the outermost hold's value counts.

    ``exclusive`` makes ``released()`` a no-op for this thread while the body runs, so nothing
    inside it (a ``utils.jobwait`` poll between status reads, a model round trip) lets another
    caller in: use it when several Resolve calls must not be interleaved with anyone else's.
    """
    _acquire(label, timeout, deadline)
    if exclusive:
        _tl.exclusive = getattr(_tl, "exclusive", 0) + 1
    try:
        yield
    finally:
        if exclusive:
            _tl.exclusive -= 1
        _release()


@contextlib.contextmanager
def released(*, strict: bool = True) -> Iterator[None]:
    """Drop the gate for this thread around a segment that does no Resolve calls.

    A no-op when this thread does not hold it, and inside ``hold(..., exclusive=True)``.
    Re-acquires (same label, full depth) afterwards.  When it cannot (another caller took the
    gate and kept it past the wait), the enclosing ``hold`` blocks still exit cleanly, and
    ``strict`` decides what the caller gets: ``ResolveBusy`` (the default: Resolve calls follow,
    and they must not run ungated), or, with ``strict=False``, the body's own outcome (for a
    segment of file work whose finished result nothing after it needs the gate for).  An
    exception from the body is never replaced by the re-acquire failure.
    """
    me = threading.get_ident()
    with _state_lock:
        mine = _depth > 0 and _owner == me
        n = _depth if mine else 0
        label = _label or "resolve"
        kept_deadline = _deadline_s
    if not mine or getattr(_tl, "exclusive", 0) > 0:
        yield
        return
    for _ in range(n):
        _release()

    def reacquire() -> ResolveBusy | None:
        try:
            for i in range(n):
                _acquire(label, None, kept_deadline if i == 0 else None)
        except ResolveBusy as busy:
            _tl.orphans = getattr(_tl, "orphans", 0) + n
            return busy
        return None

    try:
        yield
    except BaseException:
        reacquire()
        raise
    busy = reacquire()
    if busy is not None:
        if strict:
            raise busy
        log.warning("Resolve gate not re-acquired after released(): %s", busy)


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
