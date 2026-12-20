"""Suite-wide isolation (L0-F-029): the tests can never reach a real Resolve.

Every test runs with the connection and launch paths patched to raise, the scripting module
import blocked, side-effect locations redirected under ``tmp_path`` and ``CUTMASTER_OFFLINE=1``
so a child process (a panel ``TestClient``, a subprocess) is offline too.
``live``-marked tests are skipped unless ``CUTMASTER_LIVE=1``.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

# The suite checks the registry: every registered tool, with its full text and schema.  The
# default surface is `slim` (src/cutmaster_ai/surface.py), tested on its own in test_surface.py.
os.environ["CUTMASTER_SURFACE"] = "full"
os.environ.pop("CUTMASTER_TOOLSETS", None)


def pytest_collection_modifyitems(config, items):
    if os.environ.get("CUTMASTER_REAL_MODELS") != "1":
        skip_real = pytest.mark.skip(
            reason="real-model test: set CUTMASTER_REAL_MODELS=1 (needs the extra; may download weights)"
        )
        for item in items:
            if "real_models" in item.keywords:
                item.add_marker(skip_real)
    if os.environ.get("CUTMASTER_LIVE") == "1":
        return
    skip = pytest.mark.skip(reason="live test: set CUTMASTER_LIVE=1 and run with -m live")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip)


def _offline_error(what: str) -> Exception:
    from cutmaster_ai.errors import ResolveNotRunning

    return ResolveNotRunning(
        f"offline test guard: {what} was called unpatched. Patch it in the test or mark the "
        "test `live` (needs CUTMASTER_LIVE=1)."
    )


@pytest.fixture(autouse=True)
def _offline_guard(request, monkeypatch, tmp_path):
    if "live" in request.keywords:  # the live tier talks to a real Resolve on purpose
        yield
        return
    # Tests live under the system temp dir, which the safe-dir redirect would send to the
    # user's real ~/Documents/resolve-exports.
    monkeypatch.setenv("CUTMASTER_SAFE_EXPORT_DIR", str(tmp_path / "resolve-exports"))
    from cutmaster_ai import resolve

    def _no_connect(*_a, **_k):
        raise _offline_error("resolve._try_connect")

    def _no_launch(*_a, **_k):
        raise _offline_error("resolve._launch_resolve")

    monkeypatch.setattr(resolve, "_try_connect", _no_connect, raising=False)
    monkeypatch.setattr(resolve, "_launch_resolve", _no_launch, raising=False)
    monkeypatch.setattr(resolve, "_launch_detached", _no_launch, raising=False)

    # Block the scripting module import (None in sys.modules makes `import` raise ImportError).
    monkeypatch.setitem(sys.modules, "DaVinciResolveScript", None)

    real_popen = subprocess.Popen

    class _GuardedPopen(real_popen):  # a subclass keeps ``Popen[bytes]`` subscriptable
        def __init__(self, args, *a, **k):
            text = " ".join(map(str, args)) if isinstance(args, list | tuple) else str(args)
            low = text.lower()
            if "resolve.app" in low or "/bin/resolve" in low or "resolve.exe" in low:
                raise _offline_error(f"subprocess.Popen({text[:80]!r})")
            super().__init__(args, *a, **k)

    monkeypatch.setattr(subprocess, "Popen", _GuardedPopen)

    monkeypatch.setenv("CUTMASTER_OFFLINE", "1")
    monkeypatch.setenv("CUTMASTER_AUDIT_LOG", str(tmp_path / "audit.jsonl"))
    monkeypatch.setenv("CUTMASTER_GATE_LOCK", str(tmp_path / "resolve.lock"))
    monkeypatch.setenv("CUTMASTER_OUTPUT_DIR", str(tmp_path / "out"))
    yield
