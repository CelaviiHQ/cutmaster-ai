"""The ``ai_usage`` table: write one row per model or speech-to-text call, read the sums (L9-E-009).

``intelligence.llm`` imports no database code; it calls whatever ``set_usage_sink`` installed
with a record ``{ts, agent, provider, model, tokens_in, tokens_out, images, scope[, units]}``.
:func:`install_usage_sink` installs the SQLite writer, from the panel (``main()``) and from any
other process that wants its calls counted (the MCP server, a command line tool). Both
processes write the same file, so the connection setup is the runner's (WAL, busy timeout).

Nothing here may fail a model call: a sink that cannot write logs once and goes quiet.

``cost_estimate`` comes from the record (``cost_estimate``, or ``units["est_cost_usd"]`` for
speech-to-text, which L8 prices); it is NULL when nobody priced the call.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import threading
import time
from collections.abc import Callable
from typing import Any

from .runner import apply_migrations, connect, default_db_path

log = logging.getLogger("cutmaster-ai.migrations.usage")

_RUN_ID = re.compile(r"[0-9a-f]{12}")
_migrated: set[str] = set()
_lock = threading.Lock()
_warned = False


def local_day(ts: float | None = None) -> str:
    """``YYYY-MM-DD`` in local time: the ``day`` bucket (and the chip's "today")."""
    return time.strftime("%Y-%m-%d", time.localtime(ts if ts is not None else time.time()))


def _ensure_migrated(db_path: str) -> None:
    with _lock:
        if db_path in _migrated:
            return
        apply_migrations(db_path)
        _migrated.add(db_path)


def _run_id_for(record: dict) -> str | None:
    from ..logging_setup import get_run_id

    rid = get_run_id()
    if rid and _RUN_ID.fullmatch(rid):
        return rid
    scope = record.get("scope")
    if isinstance(scope, str) and _RUN_ID.fullmatch(scope):
        return scope
    return None


def _cost_of(record: dict) -> float | None:
    for value in (record.get("cost_estimate"), (record.get("units") or {}).get("est_cost_usd")):
        if isinstance(value, int | float) and not isinstance(value, bool):
            return float(value)
    return None


def record_usage(record: dict, *, db_path: str | None = None, source: str = "panel") -> None:
    """Insert one usage record.  Raises on a database problem; the sink wrapper swallows it."""
    path = db_path or default_db_path()
    _ensure_migrated(path)
    ts = float(record.get("ts") or time.time())
    iso = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(ts))
    conn = connect(path)
    try:
        conn.execute(
            "insert into ai_usage (ts, day, run_id, agent, provider, model, input_tokens,"
            " output_tokens, frames, cost_estimate, source) values (?,?,?,?,?,?,?,?,?,?,?)",
            (
                iso,
                local_day(ts),
                _run_id_for(record),
                record.get("agent"),
                record.get("provider"),
                record.get("model"),
                int(record.get("tokens_in") or 0),
                int(record.get("tokens_out") or 0),
                int(record.get("images") or 0),
                _cost_of(record),
                source,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def make_usage_sink(db_path: str | None = None, *, source: str = "panel") -> Callable[[dict], None]:
    """A ``set_usage_sink`` callable that writes to ``db_path`` (resolved at call time if None)."""

    def sink(record: dict) -> None:
        global _warned
        try:
            record_usage(record, db_path=db_path, source=source)
        except Exception as exc:  # noqa: BLE001 - metering must never fail the call it measures
            if not _warned:
                _warned = True
                log.warning(
                    "ai_usage not recorded (%s: %s); further failures are silent",
                    type(exc).__name__,
                    exc,
                )

    return sink


def install_usage_sink(db_path: str | None = None, *, source: str = "panel") -> None:
    """Persist every model and speech-to-text call of this process to ``ai_usage``."""
    from ..intelligence import llm

    llm.set_usage_sink(make_usage_sink(db_path, source=source))


_ZERO = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "frames": 0, "cost_estimate": None}


def _fold(row: sqlite3.Row | tuple) -> dict[str, Any]:
    calls, tin, tout, frames, cost = row[-5:]
    return {
        "calls": int(calls or 0),
        "input_tokens": int(tin or 0),
        "output_tokens": int(tout or 0),
        "frames": int(frames or 0),
        "cost_estimate": None if cost is None else round(float(cost), 6),
    }


_SUM = (
    "count(*), sum(input_tokens), sum(output_tokens), sum(frames),"
    " sum(cost_estimate)"
)  # NULL when every row is unpriced


def read_usage(
    *, day: str | None = None, run_id: str | None = None, db_path: str | None = None
) -> dict[str, Any]:
    """Sums for ``day`` and/or ``run_id`` (default: today), grouped by agent and by model.

    ``today`` is always today's total, whatever the filter.  A missing database or table reads
    as zeros (nothing has been recorded yet); the file is never created here.
    """
    import os

    path = db_path or default_db_path()
    today = local_day()
    empty = {
        "day": day,
        "run_id": run_id,
        "today": {**_ZERO, "day": today},
        "total": dict(_ZERO),
        "by_agent": [],
        "by_model": [],
    }
    if not os.path.exists(path):
        return empty
    where, args = [], []
    if day:
        where.append("day = ?")
        args.append(day)
    if run_id:
        where.append("run_id = ?")
        args.append(run_id)
    if not where:
        where, args = ["day = ?"], [today]
        empty["day"] = today
    clause = " where " + " and ".join(where)
    conn = connect(path, timeout_s=5.0)
    try:
        total = conn.execute(f"select {_SUM} from ai_usage{clause}", args).fetchone()
        by_agent = conn.execute(
            f"select agent, {_SUM} from ai_usage{clause} group by agent order by 2 desc", args
        ).fetchall()
        by_model = conn.execute(
            f"select provider, model, {_SUM} from ai_usage{clause}"
            " group by provider, model order by 3 desc",
            args,
        ).fetchall()
        today_row = conn.execute(f"select {_SUM} from ai_usage where day = ?", [today]).fetchone()
    except sqlite3.OperationalError as exc:  # no table yet: a pre-0002 file
        log.debug("ai_usage unreadable: %s", exc)
        return empty
    finally:
        conn.close()
    return {
        "day": empty["day"] if empty["day"] else day,
        "run_id": run_id,
        "today": {**_fold(today_row), "day": today},
        "total": _fold(total),
        "by_agent": [{"agent": r[0], **_fold(r)} for r in by_agent],
        "by_model": [{"provider": r[0], "model": r[1], **_fold(r)} for r in by_model],
    }


def read_usage_by_run(*, limit: int = 500, db_path: str | None = None) -> dict[str, dict[str, Any]]:
    """``{run_id: totals}`` for the runs with recorded calls, most recent first (run list rows)."""
    import os

    path = db_path or default_db_path()
    if not os.path.exists(path):
        return {}
    conn = connect(path, timeout_s=5.0)
    try:
        rows = conn.execute(
            f"select run_id, {_SUM} from ai_usage where run_id is not null"
            " group by run_id order by max(id) desc limit ?",
            [int(limit)],
        ).fetchall()
    except sqlite3.OperationalError as exc:
        log.debug("ai_usage unreadable: %s", exc)
        return {}
    finally:
        conn.close()
    return {r[0]: _fold(r) for r in rows}
