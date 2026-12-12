#!/usr/bin/env python3
"""Append-only run ledger for live tests (L0-F-030): 'live-tested' is a claim with a trail.

Each row is ``{commit, resolve_build, os, script, outcome, utc}`` appended to
``tests/live/evidence/live-runs.jsonl``. The ``live`` pytest fixture in ``tests/live/conftest.py``
calls :func:`append` after every live test; ``--run`` runs the live tier for you:

    CUTMASTER_LIVE=1 python scripts/live_ledger.py --run [pytest args]
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEDGER = ROOT / "tests" / "live" / "evidence" / "live-runs.jsonl"


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=10,
        )
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def append(
    script: str, outcome: str, resolve_build: str | None = None, path: Path = LEDGER
) -> dict:
    row = {
        "commit": _git_commit(),
        "resolve_build": resolve_build or "unknown",
        "os": f"{platform.system()} {platform.release()}",
        "script": script,
        "outcome": outcome,
        "utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")
    return row


def main(argv: list[str]) -> int:
    if "--run" not in argv:
        print(__doc__)
        return 0
    extra = [a for a in argv if a != "--run"]
    env = {**os.environ, "CUTMASTER_LIVE": "1"}
    cmd = [sys.executable, "-m", "pytest", "tests/live", "-m", "live", "-q", *extra]
    return subprocess.run(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
