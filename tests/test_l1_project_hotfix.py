import json
from unittest.mock import MagicMock

import pytest

from cutmaster_ai.tools import project as P


def _pm(open_name="Main", save=True, archive=True):
    pm = MagicMock()
    if open_name:
        pm.GetCurrentProject.return_value.GetName.return_value = open_name
    else:
        pm.GetCurrentProject.return_value = None
    pm.SaveProject.return_value = save
    pm.ArchiveProject.return_value = archive
    return pm


@pytest.fixture
def run(monkeypatch):
    def _run(pm, fn, *a, **k):
        r = MagicMock()
        r.GetProjectManager.return_value = pm
        monkeypatch.setattr(P, "get_resolve", lambda: r)
        return fn(*a, **k)

    return _run


def test_save_uses_project_manager(run):
    pm = _pm()
    out = json.loads(run(pm, P.cutmaster_save_project))
    assert out == {"saved": True, "project": "Main"}
    pm.GetCurrentProject.return_value.SaveProject.assert_not_called()


def test_save_refuses_untitled(run):
    pm = _pm("Untitled Project")
    out = json.loads(run(pm, P.cutmaster_save_project))
    assert out["saved"] is False and "error" in out
    pm.SaveProject.assert_not_called()


def test_archive_defaults_all_false(run):
    pm = _pm()
    run(pm, P.cutmaster_archive_project, "Other", "/tmp/x.dra")
    pm.ArchiveProject.assert_called_once_with("Other", "/tmp/x.dra", False, False, False)
    pm.SaveProject.assert_called_once()


@pytest.mark.parametrize("kw", [{"archive_src_media": True}, {"archive_proxy_media": True}])
def test_archive_trap_refused(run, kw):
    pm = _pm()
    out = run(pm, P.cutmaster_archive_project, "Other", "/tmp/x.dra", **kw)
    assert out.startswith("Error") and "acknowledge_trap" in out
    pm.ArchiveProject.assert_not_called()


def test_archive_trap_acknowledged(run, tmp_path):
    pm = _pm()
    dest = tmp_path / "a.dra"
    dest.write_text("x")
    out = run(
        pm,
        P.cutmaster_archive_project,
        "Other",
        str(dest),
        archive_src_media=True,
        acknowledge_trap=True,
    )
    assert "archived" in out
    pm.ArchiveProject.assert_called_once_with("Other", str(dest), True, False, False)


def test_archive_non_bool_refused(run):
    pm = _pm()
    out = run(pm, P.cutmaster_archive_project, "Other", "/tmp/x.dra", archive_src_media="yes")
    assert out.startswith("Error") and "boolean" in out
    pm.ArchiveProject.assert_not_called()


def test_archive_open_project_refused(run):
    pm = _pm("Main")
    out = run(pm, P.cutmaster_archive_project, "Main", "/tmp/x.dra")
    assert "open project" in out
    pm.ArchiveProject.assert_not_called()


def test_archive_untitled_open_blocks(run):
    pm = _pm("Untitled Project")
    out = run(pm, P.cutmaster_archive_project, "Other", "/tmp/x.dra")
    assert out.startswith("Error")
    pm.ArchiveProject.assert_not_called()


def test_archive_return_values(run, tmp_path):
    ok = tmp_path / "ok.dra"
    assert "no file exists" in run(_pm(archive=True), P.cutmaster_archive_project, "O", str(ok))
    assert "wrote nothing" in run(_pm(archive=False), P.cutmaster_archive_project, "O", str(ok))
    assert "crashed" in run(_pm(archive=None), P.cutmaster_archive_project, "O", str(ok))
