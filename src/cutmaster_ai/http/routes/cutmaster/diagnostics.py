"""GET /diagnostics — the Setup and tools card (L9-E-012).

Read-only.  The checks are L0's ``cutmaster-ai doctor`` (``doctor.run_checks``): Resolve build and
scripting preference, ffmpeg and ffprobe on the PATH a GUI-launched process sees, Python arch,
optional packages.  This route adds the speech-to-text provider status and the panel's own state
database, and gives every failing row a copyable fix line.  It duplicates no check.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import os
from pathlib import Path

from fastapi import APIRouter

from .... import doctor
from ....migrations import default_db_path

log = logging.getLogger("cutmaster-ai.http.cutmaster")

router = APIRouter()


def _state_db_check() -> dict:
    path = Path(default_db_path())
    target = path if path.exists() else path.parent
    # A directory that does not exist yet is fine: the runner creates it. Walk up to one that does.
    while not target.exists() and target != target.parent:
        target = target.parent
    writable = os.access(target, os.W_OK)
    return {
        "name": "panel state database",
        "status": "ok" if writable else "fail",
        "detail": f"{path} ({'exists' if path.exists() else 'created on first use'})",
        "fix": ""
        if writable
        else f"Make {target} writable, or set CUTMASTER_PANEL_DB to a writable path.",
    }


def _stt_checks() -> list[dict]:
    from ....cutmaster.stt import provider_info

    rows = []
    for key, info in provider_info().items():
        ok = bool(info.get("available"))
        rows.append(
            {
                "name": f"speech-to-text: {info.get('label') or key}",
                "status": "ok" if ok else "warn",
                "detail": "ready" if ok else (info.get("reason") or "not configured"),
                "fix": "" if ok else (info.get("install_hint") or ""),
            }
        )
    return rows


def collect() -> dict:
    """Run every check; a check that crashes becomes a warn row instead of a 500."""
    rows: list[dict] = []
    for name, fn in (
        ("doctor", lambda: [dataclasses.asdict(c) for c in doctor.run_checks()]),
        ("speech-to-text", _stt_checks),
        ("panel state database", lambda: [_state_db_check()]),
    ):
        try:
            rows.extend(fn())
        except Exception as exc:  # noqa: BLE001
            log.warning("diagnostics section %s failed: %s", name, exc)
            rows.append(
                {
                    "name": name,
                    "status": "warn",
                    "detail": f"check crashed: {type(exc).__name__}: {exc}",
                    "fix": "",
                }
            )
    return {
        "checks": rows,
        "summary": {
            "fail": sum(r["status"] == "fail" for r in rows),
            "warn": sum(r["status"] == "warn" for r in rows),
            "total": len(rows),
        },
    }


@router.get("/diagnostics")
async def diagnostics() -> dict:
    """``{checks: [{name, status: ok|warn|fail|info, detail, fix}], summary: {fail, warn, total}}``."""
    return await asyncio.to_thread(collect)
