"""snapshot_project: never calls SaveProject on an untitled project (L8-R-016/017)."""

from __future__ import annotations

import json

import pytest

from cutmaster_ai.cutmaster.core import snapshot
from cutmaster_ai.cutmaster.core.snapshot import SnapshotUnavailable, snapshot_project
from cutmaster_ai.errors import WriteNotApplied


class PM:
    def __init__(self, save=True, export=True, write_file=True):
        self.save, self.export, self.write_file = save, export, write_file
        self.saves = 0
        self.exports = []

    def SaveProject(self):
        self.saves += 1
        return self.save

    def ExportProject(self, name, path, with_stills):
        self.exports.append((name, path, with_stills))
        if self.export and self.write_file:
            with open(path, "wb") as fh:
                fh.write(b"x" * 2048)
        return self.export


class Resolve:
    def __init__(self, pm):
        self.pm = pm

    def GetProjectManager(self):
        return self.pm


class Project:
    def __init__(self, name):
        self.name = name

    def GetName(self):
        return self.name


def test_untitled_project_is_refused_without_calling_save(tmp_path):
    pm = PM()
    with pytest.raises(SnapshotUnavailable, match="Save Project As"):
        snapshot_project(Resolve(pm), Project("Untitled Project"), tmp_path)
    assert pm.saves == 0 and pm.exports == []  # SaveProject hangs headless: never reached


def test_saved_project_snapshots(tmp_path):
    pm = PM()
    out = snapshot_project(Resolve(pm), Project("Ep02"), tmp_path, label="pre_x")
    assert pm.saves == 1
    assert out["project"] == "Ep02" and out["size_kb"] > 0
    assert out["path"].startswith(str(tmp_path)) and out["path"].endswith(".drp")


def test_save_returning_false_on_a_titled_project_is_an_error(tmp_path):
    with pytest.raises(WriteNotApplied, match="SaveProject"):
        snapshot_project(Resolve(PM(save=False)), Project("Ep02"), tmp_path)


def test_export_false_and_missing_file_are_errors(tmp_path):
    with pytest.raises(WriteNotApplied, match="ExportProject returned False"):
        snapshot_project(Resolve(PM(export=False)), Project("Ep02"), tmp_path)
    with pytest.raises(WriteNotApplied, match="no file"):
        snapshot_project(Resolve(PM(write_file=False)), Project("Ep02"), tmp_path)


def test_empty_export_is_an_error(tmp_path):
    class Empty(PM):
        def ExportProject(self, name, path, with_stills):
            open(path, "wb").close()
            return True

    with pytest.raises(WriteNotApplied, match="empty file"):
        snapshot_project(Resolve(Empty()), Project("Ep02"), tmp_path)


def test_snapshot_unavailable_is_a_runtime_error_and_carries_a_code():
    exc = SnapshotUnavailable("x")
    assert isinstance(exc, RuntimeError) and exc.code == "SNAPSHOT_UNAVAILABLE"


def test_mcp_wrapper(monkeypatch, tmp_path):
    pm = PM()
    monkeypatch.setattr(snapshot, "_boilerplate", lambda: (Resolve(pm), Project("Ep02"), None))
    out = json.loads(snapshot.cutmaster_snapshot_project(str(tmp_path), "lab"))
    assert out["label"] == "lab"
