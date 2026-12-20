"""In-process background-job table (L0-F-043).

Thread-backed; results are kept in memory with a cap. A tool that outlasts the
client's tool timeout calls ``start_job`` and returns the job id; the client
polls ``job_status``. A job that wraps one of the six non-blocking Resolve calls
should run ``utils.jobwait.run_and_wait`` as its body, so there is one poll loop.
Stdlib only.
"""

from __future__ import annotations

import threading
import time
import traceback
import uuid
from collections.abc import Callable
from typing import Any

__all__ = ["MAX_JOBS", "clear_jobs", "job_status", "list_jobs", "report_progress", "start_job"]

MAX_JOBS = 100

_lock = threading.Lock()
_jobs: dict[str, dict] = {}
_current = threading.local()  # the job a job thread is running, for report_progress


def _prune() -> None:
    """Drop the oldest finished jobs once the table exceeds MAX_JOBS (caller holds lock)."""
    over = len(_jobs) - MAX_JOBS
    if over <= 0:
        return
    finished = sorted(
        (j for j in _jobs.values() if j["state"] != "running"), key=lambda j: j["started"]
    )
    for job in finished[:over]:
        _jobs.pop(job["id"], None)


def _snapshot(job: dict) -> dict:
    snap = {k: v for k, v in job.items() if k != "_thread"}
    end = job["finished"] or time.time()
    snap["elapsed"] = round(end - job["started"], 3)
    return snap


def start_job(name: str, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> str:
    """Run ``fn(*args, **kwargs)`` on a daemon thread; return the job id.

    State goes running -> done (``result`` holds the return value) or failed
    (``error`` holds the exception text; ``traceback`` the stack).
    """
    job_id = uuid.uuid4().hex[:12]
    job: dict = {
        "id": job_id,
        "name": name,
        "state": "running",
        "started": time.time(),
        "finished": None,
        "result": None,
        "error": None,
        "traceback": None,
    }

    def _run() -> None:
        _current.job = job
        try:
            result = fn(*args, **kwargs)
            with _lock:
                job["result"] = result
                job["state"] = "done"
        except BaseException as exc:  # noqa: BLE001 - a job must never kill the thread silently
            with _lock:
                job["error"] = f"{type(exc).__name__}: {exc}"
                job["traceback"] = traceback.format_exc()
                job["state"] = "failed"
        finally:
            with _lock:
                job["finished"] = time.time()

    thread = threading.Thread(target=_run, name=f"cutmaster-job-{job_id}", daemon=True)
    with _lock:
        _jobs[job_id] = job
        _prune()
    thread.start()
    return job_id


def report_progress(done: int, total: int, stage: str | None = None) -> None:
    """From inside a job function: record ``progress: {done, total}`` (and ``stage``, a few words
    on what the job is doing, when given) on the job's status.

    A no-op when called from any other thread, so a plain function that takes it as a callback
    still works outside a job.
    """
    job = getattr(_current, "job", None)
    if job is not None:
        with _lock:
            job["progress"] = {"done": done, "total": total, **({"stage": stage} if stage else {})}


def job_status(job_id: str) -> dict | None:
    """Snapshot of one job, or None when the id is unknown (or was pruned)."""
    with _lock:
        job = _jobs.get(job_id)
        return _snapshot(job) if job else None


def list_jobs() -> list[dict]:
    """Snapshots of all jobs, newest first, without results (use ``job_status`` for those)."""
    with _lock:
        rows = [_snapshot(j) for j in _jobs.values()]
    for row in rows:
        row.pop("result", None)
        row.pop("traceback", None)
    return sorted(rows, key=lambda r: r["started"], reverse=True)


def clear_jobs() -> None:
    """Forget every job (tests)."""
    with _lock:
        _jobs.clear()
