"""Importing the package must never touch Resolve (L0-F-029; L1 request H-013)."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "src"


def _run(code: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(SRC), "CUTMASTER_OFFLINE": "1"}
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        env=env,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=120,
    )


def test_import_makes_no_connection_and_no_popen():
    proc = _run(
        """
        import subprocess, sys
        class Boom(subprocess.Popen):
            def __init__(self, *a, **k):
                raise SystemExit("Popen called during import")
        subprocess.Popen = Boom
        import cutmaster_ai, cutmaster_ai.resolve as r
        assert "DaVinciResolveScript" not in sys.modules, "scripting module imported at import time"
        assert r._resolve is None, "a Resolve handle exists after import"
        """
    )
    assert proc.returncode == 0, proc.stderr[-2000:]


def test_hasattr_and_inspect_on_the_resolve_module_never_connect():
    proc = _run(
        """
        import inspect, sys
        import cutmaster_ai.resolve as r
        calls = []
        r._try_connect = lambda *a, **k: calls.append("connect")
        for name in dir(r):
            hasattr(r, name)
        inspect.getmembers(r)
        assert not calls, calls
        assert "DaVinciResolveScript" not in sys.modules
        """
    )
    assert proc.returncode == 0, proc.stderr[-2000:]


def test_unpatched_get_resolve_fails_loudly_in_the_suite():
    from cutmaster_ai import resolve

    with pytest.raises(Exception) as exc:
        resolve.get_resolve()
    assert "offline" in str(exc.value).lower() or "not running" in str(exc.value).lower()


def test_isolation_environment_is_set(tmp_path):
    assert os.environ["CUTMASTER_OFFLINE"] == "1"
    assert os.environ["CUTMASTER_GATE_LOCK"].startswith(str(tmp_path))
    assert os.environ["CUTMASTER_AUDIT_LOG"].startswith(str(tmp_path))
