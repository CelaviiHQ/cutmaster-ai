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


EVIDENCE_FILE = Path(__file__).resolve().parents[2] / ".probe" / "l0_live_rows.jsonl"


@pytest.fixture
def evidence(request):
    """``evidence(step_id, **facts)``: append one measured row for ``api_verification.md``."""
    import json

    def write(step: str, **facts) -> None:
        EVIDENCE_FILE.parent.mkdir(exist_ok=True)
        row = {"step": step, "test": request.node.name, **facts}
        with EVIDENCE_FILE.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=repr, sort_keys=True) + "\n")

    return write


@pytest.fixture
def scratch(request):
    """Gate held, ``CutMaster-v7-Test`` required, current timeline/folder/page restored.

    Yields ``(resolve, project, pool)``; probe-owned timelines are named ``L0-<test>`` and
    removed on exit.
    """
    import _resolve_conn as rc

    with rc.lane_session(request.node.name[:40], deadline=300) as (resolve, project, pool):
        rc.delete_timelines_named(project, pool, "L0-live")
        try:
            yield resolve, project, pool
        finally:
            try:
                rc.delete_timelines_named(project, pool, "L0-live")
            except Exception:  # noqa: BLE001 - cleanup must not mask the test failure
                pass
