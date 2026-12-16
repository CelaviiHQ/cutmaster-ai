"""Idempotent SQLite migration runner for the Panel app-state DB.

Applies every ``NNNN_*.sql`` file in this package in numeric order. Each
applied file is recorded in ``_cutmaster_schema_migrations`` so subsequent
boots skip it. Files are applied inside a transaction; a mid-file failure
rolls back that file only.

The runner is called from Panel startup and, since ``ai_usage`` is also written by the MCP
server, by any process before its first write. A missing DB file is created on demand —
callers own the path (:func:`default_db_path` is the shared default).

Two processes may start at once, so every connection sets ``busy_timeout`` and WAL, the
bookkeeping insert is ``insert or ignore``, and migration files must be idempotent
(``create ... if not exists``); a file that is not idempotent is a bug in the file.
"""

from __future__ import annotations

import logging
import os
import re
import sqlite3
from importlib import resources
from pathlib import Path

log = logging.getLogger("cutmaster-ai.migrations")

_FILENAME_RE = re.compile(r"^(\d{4})_[A-Za-z0-9_]+\.sql$")
_PACKAGE = "cutmaster_ai.migrations"


#: How long a connection waits for another process's write lock, in milliseconds.
BUSY_TIMEOUT_MS = 5000


def default_db_path() -> str:
    """The panel/MCP shared SQLite file: ``CUTMASTER_PANEL_DB``, else ``~/.cutmaster/panel/state.db``."""
    override = os.environ.get("CUTMASTER_PANEL_DB")
    if override:
        return override
    return os.path.join(os.path.expanduser("~"), ".cutmaster", "panel", "state.db")


def connect(db_path: str | Path, *, timeout_s: float = 30.0) -> sqlite3.Connection:
    """Open ``db_path`` for use by more than one process: WAL journal and a busy timeout.

    ``journal_mode=WAL`` is stored in the file, so setting it per connection is a cheap no-op
    after the first; ``busy_timeout`` is per connection and must be set on every one.
    """
    conn = sqlite3.connect(db_path, timeout=timeout_s)
    conn.execute(f"pragma busy_timeout={BUSY_TIMEOUT_MS}")
    try:
        conn.execute("pragma journal_mode=wal")
    except sqlite3.OperationalError:  # another process holds the switch; WAL is likely set already
        log.debug("could not switch %s to WAL", db_path)
    return conn


def _ensure_bookkeeping(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        create table if not exists _cutmaster_schema_migrations (
            name text primary key,
            applied_at text not null default (datetime('now'))
        )
        """
    )
    conn.commit()


def _applied(conn: sqlite3.Connection) -> set[str]:
    cur = conn.execute("select name from _cutmaster_schema_migrations")
    return {row[0] for row in cur.fetchall()}


def _discover() -> list[tuple[int, str, str]]:
    """Return ``[(seq, filename, sql_text), ...]`` sorted by sequence."""
    out: list[tuple[int, str, str]] = []
    for entry in resources.files(_PACKAGE).iterdir():
        if not entry.is_file():
            continue
        name = entry.name
        m = _FILENAME_RE.match(name)
        if not m:
            continue
        out.append((int(m.group(1)), name, entry.read_text(encoding="utf-8")))
    out.sort(key=lambda row: row[0])
    return out


def apply_migrations(db_path: str | Path) -> list[str]:
    """Apply any un-applied migration files to ``db_path``.

    Creates the parent directory and DB file if missing. Returns the list
    of migration filenames newly applied in this call (empty when the DB
    is already up-to-date).
    """
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    newly_applied: list[str] = []
    conn = connect(path)
    try:
        _ensure_bookkeeping(conn)
        already = _applied(conn)
        for _seq, name, sql in _discover():
            if name in already:
                continue
            log.info("Applying migration: %s", name)
            try:
                conn.executescript(f"begin;\n{sql}\ncommit;")
            except Exception:
                conn.execute("rollback")
                log.exception("Migration %s failed; rolled back", name)
                raise
            conn.execute(
                "insert or ignore into _cutmaster_schema_migrations (name) values (?)",
                (name,),
            )
            conn.commit()
            newly_applied.append(name)
    finally:
        conn.close()
    return newly_applied
