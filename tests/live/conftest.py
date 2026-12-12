"""Live tier: needs a running Resolve. Skipped unless CUTMASTER_LIVE=1 (see tests/conftest.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))


def pytest_collection_modifyitems(items):
    for item in items:
        if "tests/live/" in item.nodeid.replace("\\", "/"):
            item.add_marker(pytest.mark.live)


@pytest.fixture
def resolve_handle():
    from cutmaster_ai.resolve import get_resolve

    return get_resolve()


@pytest.fixture(autouse=True)
def _record(request):
    """Append one row to the live ledger per test, with the build when it is known."""
    yield
    import live_ledger

    outcome = "passed"
    rep = getattr(request.node, "rep_call", None)
    if rep is not None:
        outcome = rep.outcome
    build = None
    try:
        from cutmaster_ai.resolve import known_build_string

        build = known_build_string()
    except Exception:
        pass
    live_ledger.append(request.node.nodeid.split("::")[0], outcome, build)


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    setattr(item, f"rep_{rep.when}", rep)
