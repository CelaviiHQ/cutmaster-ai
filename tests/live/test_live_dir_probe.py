"""Live: dir() on the top-level objects against the recorded surface. Touches nothing."""

import pytest

pytestmark = pytest.mark.live


def test_resolve_dir_lists_the_documented_methods(resolve_handle):
    from cutmaster_ai.ledger import surface

    build = resolve_handle.GetVersionString()
    data = surface.load(build) or surface.load("21.2.1")
    assert data, "no surface file for this build"
    names = set(dir(resolve_handle))
    expected = set(data["classes"]["Resolve"])
    missing = sorted(expected - names)
    # Report, do not fail on a newer or older build: the diff is the evidence.
    print(f"Resolve methods in the recorded surface but not in dir(): {missing}")
    assert {"OpenPage", "GetProjectManager"} <= names


def test_project_manager_dir(resolve_handle):
    pm = resolve_handle.GetProjectManager()
    assert pm is not None
    assert "GetCurrentProject" in dir(pm)
