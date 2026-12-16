"""Behaviour pinned from the live verification wave (Resolve 21.2.1.7, 2026-12-12).

Each test names the measurement it keeps true; the evidence rows are in
``Implementation/cutmaster_ai/v7/api_verification.md`` (L0 live wave).
"""

from __future__ import annotations

import multiprocessing
import os
import textwrap
import time
import types

import pytest

from cutmaster_ai import resolve, resolve_gate
from cutmaster_ai.errors import ResolveBusy, ResolveHung, ResolveNotRunning
from cutmaster_ai.safety import destructive as d
from cutmaster_ai.safety import versioning as v


class _PM:
    def __init__(self, names, opened=None, tmp=None, write=True):
        self.names, self.opened, self.tmp, self.write = names, opened, tmp, write
        self.exported = []

    def GetProjectListInCurrentFolder(self):
        return self.names

    def GetCurrentProject(self):
        return self.opened

    def ExportProject(self, name, path, with_stills):
        self.exported.append((name, path, with_stills))
        if self.write:
            with open(path, "wb") as fh:
                fh.write(b"drp")
        return self.write


class _Resolve:
    def __init__(self, pm):
        self.pm = pm

    def GetProjectManager(self):
        return self.pm


def _snapshot_dir(monkeypatch, tmp_path):
    from cutmaster_ai.cutmaster.core import snapshot as snap

    monkeypatch.setattr(snap, "DEFAULT_SNAPSHOT_DIR", tmp_path)


def test_named_project_snapshot_exports_the_named_project_not_the_open_one(monkeypatch, tmp_path):
    _snapshot_dir(monkeypatch, tmp_path)
    opened = types.SimpleNamespace(GetName=lambda: "open-one")
    pm = _PM(["open-one", "doomed"], opened)
    res = v.snapshot_named_project(_Resolve(pm), "doomed", "pre_delete_project")
    assert res["archived"] and res["project"] == "doomed"
    assert [e[0] for e in pm.exported] == ["doomed"]
    assert "doomed_pre_delete_project_" in res["path"]


def test_named_project_snapshot_refuses_an_unknown_name_and_a_missing_file(monkeypatch, tmp_path):
    _snapshot_dir(monkeypatch, tmp_path)
    pm = _PM(["a"], None)
    res = v.snapshot_named_project(_Resolve(pm), "nope", "x")
    assert not res["archived"] and "not in the current project folder" in res["reason"]
    pm = _PM(["a"], None, write=False)
    res = v.snapshot_named_project(_Resolve(pm), "a", "x")
    assert not res["archived"] and "wrote no file" in res["reason"]


def test_archive_before_uses_the_name_argument_for_delete_project(monkeypatch, tmp_path):
    _snapshot_dir(monkeypatch, tmp_path)
    pm = _PM(["doomed"], None)
    monkeypatch.setattr("cutmaster_ai.resolve.get_resolve", lambda: _Resolve(pm))
    entry = d.DestructiveEntry("critical", "project", True, None)
    res = d.archive_before(entry, "cutmaster_delete_project", {"name": "doomed"})
    assert res["archived"] and [e[0] for e in pm.exported] == ["doomed"]
    res = d.archive_before(entry, "cutmaster_delete_project", {})
    assert not res["archived"] and "no project name" in res["reason"]


def test_middleware_passes_the_call_arguments_to_a_three_parameter_archive():
    seen = []

    def archive(entry, name, args):
        seen.append((name, args))
        return {"archived": True}

    mw = d.SafetyMiddleware("off", auto_archive=True, archive=archive)
    mw._archive_safely(d.DestructiveEntry("high", "project", False, None), "t", {"name": "x"})
    assert seen == [("t", {"name": "x"})]
    # a two-parameter archive (the original signature) still works
    mw2 = d.SafetyMiddleware("off", auto_archive=True, archive=lambda e, n: {"archived": True})
    assert mw2._archive_safely(d.DestructiveEntry("high", "project", False, None), "t", {})[
        "archived"
    ]


# --- a hung Resolve must not hold the gate forever (2026-12-12: Fusion settings-sync deadlock) ---


def _hold_in_child(lock, seconds, deadline, ready):
    os.environ["CUTMASTER_GATE_LOCK"] = lock
    with resolve_gate.hold("stuck-call", deadline=deadline):
        ready.set()
        time.sleep(seconds)


def _child(tmp_path, seconds, deadline=None):
    lock = str(tmp_path / "resolve.lock")
    ready = multiprocessing.Event()
    p = multiprocessing.Process(target=_hold_in_child, args=(lock, seconds, deadline, ready))
    p.start()
    assert ready.wait(10)
    return p


def test_waiter_raises_resolve_hung_when_holder_is_overdue_and_probe_gets_no_answer(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("CUTMASTER_GATE_TIMEOUT", "0.3")
    monkeypatch.setenv("CUTMASTER_GATE_HUNG_AFTER", "0")
    monkeypatch.setattr(resolve_gate, "_hung_checked", None)
    monkeypatch.setattr(
        resolve, "probe_responsive", lambda timeout=6: {"responsive": False, "hung": True}
    )
    child = _child(tmp_path, 5)
    try:
        with pytest.raises(ResolveHung) as ei, resolve_gate.hold("waiter"):
            pass
        assert ei.value.holder["tool"] == "stuck-call"
        assert not isinstance(ei.value, ResolveBusy) and not ei.value.retryable
        assert "force-quit" in ei.value.remediation
    finally:
        child.terminate()
        child.join()


def test_waiter_gets_plain_busy_while_the_holder_is_young_or_resolve_answers(monkeypatch, tmp_path):
    monkeypatch.setenv("CUTMASTER_GATE_TIMEOUT", "0.3")
    monkeypatch.setattr(resolve_gate, "_hung_checked", None)
    called = []
    monkeypatch.setattr(
        resolve, "probe_responsive", lambda timeout=6: called.append(1) or {"hung": False}
    )
    child = _child(tmp_path, 5)
    try:
        monkeypatch.setenv("CUTMASTER_GATE_HUNG_AFTER", "3600")
        with pytest.raises(ResolveBusy), resolve_gate.hold("waiter"):
            pass
        assert called == []  # a young holder is never probed
        monkeypatch.setenv("CUTMASTER_GATE_HUNG_AFTER", "0")
        with pytest.raises(ResolveBusy), resolve_gate.hold("waiter"):
            pass
        assert called  # overdue: probed, answered, so just busy
    finally:
        child.terminate()
        child.join()


def test_holder_deadline_ends_a_process_stuck_in_a_native_call(tmp_path):
    """faulthandler's C watchdog exits the process even though its main thread never returns."""
    child = _child(tmp_path, 60, deadline=1.0)
    child.join(15)
    try:
        assert not child.is_alive(), "the deadline did not end the holder"
        assert child.exitcode == 1
    finally:
        if child.is_alive():
            child.kill()
    os.environ["CUTMASTER_GATE_LOCK"] = str(tmp_path / "resolve.lock")
    with resolve_gate.hold("next", timeout=2):  # the kernel dropped the dead holder's lock
        pass


def _fake_scripting_dir(tmp_path, body):
    mod = tmp_path / "Modules"
    mod.mkdir(exist_ok=True)
    (mod / "DaVinciResolveScript.py").write_text(textwrap.dedent(body))
    return str(mod)


def test_probe_responsive_distinguishes_answer_hang_and_failure(monkeypatch, tmp_path):
    monkeypatch.delenv("CUTMASTER_OFFLINE", raising=False)
    monkeypatch.setattr(resolve, "_resolve_lib_path", lambda: None)
    answers = _fake_scripting_dir(
        tmp_path,
        """
        class R:
            def GetVersionString(self): return "21.2.1.7"
        def scriptapp(name): return R()
        """,
    )
    monkeypatch.setattr(resolve, "_resolve_module_path", lambda: answers)
    out = resolve.probe_responsive(10)
    assert out["responsive"] is True and out["build"] == "21.2.1.7" and not out["hung"]

    hangs = _fake_scripting_dir(
        tmp_path,
        """
        import time
        def scriptapp(name):
            time.sleep(60)
        """,
    )
    monkeypatch.setattr(resolve, "_resolve_module_path", lambda: hangs)
    t0 = time.monotonic()
    out = resolve.probe_responsive(1.0)
    assert out["responsive"] is False and out["hung"] is True
    assert time.monotonic() - t0 < 8

    refuses = _fake_scripting_dir(tmp_path, "def scriptapp(name): return None\n")
    monkeypatch.setattr(resolve, "_resolve_module_path", lambda: refuses)
    out = resolve.probe_responsive(10)
    assert out["responsive"] is False and out["hung"] is False


def test_probe_retries_once_when_scriptapp_gives_no_handle(monkeypatch, tmp_path):
    """Measured 2026-12-15: one NONE on the day's first connection, then answers."""
    monkeypatch.delenv("CUTMASTER_OFFLINE", raising=False)
    monkeypatch.setattr(resolve, "_resolve_lib_path", lambda: None)
    monkeypatch.setattr(resolve, "_PROBE_RETRY_PAUSE", 0.0)
    flag = tmp_path / "first_call_done"
    flaky = _fake_scripting_dir(
        tmp_path,
        f"""
        import os
        class R:
            def GetVersionString(self): return "21.2.1.7"
        def scriptapp(name):
            if os.path.exists({str(flag)!r}):
                return R()
            open({str(flag)!r}, "w").close()
            return None
        """,
    )
    monkeypatch.setattr(resolve, "_resolve_module_path", lambda: flaky)
    out = resolve.probe_responsive(10)
    assert out["responsive"] is True and out["build"] == "21.2.1.7" and out["retried"] is True

    refuses = _fake_scripting_dir(tmp_path, "def scriptapp(name): return None\n")
    monkeypatch.setattr(resolve, "_resolve_module_path", lambda: refuses)
    out = resolve.probe_responsive(10)
    assert out["responsive"] is False and out["hung"] is False and out["retried"] is True


def test_probe_is_a_no_op_offline():
    assert os.environ["CUTMASTER_OFFLINE"] == "1"
    assert resolve.probe_responsive(1)["responsive"] is None


def test_get_resolve_reports_a_hung_resolve_instead_of_blocking_in_scriptapp(monkeypatch):
    monkeypatch.delenv("CUTMASTER_OFFLINE", raising=False)
    monkeypatch.setattr(resolve, "_resolve", None)
    monkeypatch.setattr(resolve, "_last_failure", None)
    monkeypatch.setattr(
        resolve, "resolve_process_state", lambda: resolve.ProcessState(True, False, (6222,))
    )
    monkeypatch.setattr(
        resolve, "probe_responsive", lambda timeout=10: {"responsive": False, "hung": True}
    )

    def never(*_a, **_k):
        raise AssertionError("scriptapp() must not be called in-process against a hung Resolve")

    monkeypatch.setattr(resolve, "_try_connect", never)
    assert resolve.get_resolve() is None
    assert isinstance(resolve.last_failure(), ResolveHung)
    with pytest.raises(ResolveHung):
        resolve._boilerplate()
    monkeypatch.setenv("CUTMASTER_CONNECT_PROBE", "0")
    monkeypatch.setattr(resolve, "_try_connect", lambda: None)
    monkeypatch.setattr(resolve, "_connect_failure", lambda: ResolveNotRunning("x"))
    assert resolve.get_resolve() is None
    assert not isinstance(resolve.last_failure(), ResolveHung)


# --- G-005: the current-timeline table is the committed measurement ---------------------------


def test_current_timeline_sets_equal_the_committed_probe_output():
    import json
    from pathlib import Path

    from cutmaster_ai.ledger import current_timeline as ct

    data = json.loads(
        (Path(ct.__file__).parent / "data" / "current_timeline.json").read_text(encoding="utf-8")
    )
    assert data["build"].startswith("21.2.1")
    assert ct.MEASURED_FOLLOWS - {"AppendToTimeline"} == set(
        data["follows_current_timeline_methods"]
    )
    assert set(data["handle_bound_timeline_methods"]) | {"GetUniqueId"} == ct.HANDLE_BOUND
    assert not ct.FOLLOWS_CURRENT & ct.HANDLE_BOUND
    assert not ct.FOLLOWS_CURRENT & ct.MOVES_CURRENT
    moved = {c.split(".", 1)[1] for c in data["moves_current"]}
    assert moved == ct.MOVES_CURRENT - {"SetCurrentTimeline"}
    assert ct.MOVES_PAGE == {
        "GrabStill": "color",
        "GrabAllStills": "color",
        "SetCurrentStillAlbum": "color",
    }
    assert set(data["moves_page"]) == {
        "Timeline.GrabStill",
        "Timeline.GrabAllStills",
        "Gallery.SetCurrentStillAlbum",
    }


# --- G-013: forms measured on 21.2.1.7 ----------------------------------------------------------


def test_get_clip_property_uses_the_native_skip_empty_form_and_filters_anyway():
    from cutmaster_ai import compat

    calls = []

    class Mpi:
        def GetClipProperty(self, name=None, opts=None):
            calls.append((name, opts))
            return {"FPS": 24.0, "Comments": "", "Clip Name": "a"}

    assert compat.get_clip_property(Mpi(), skip_empty=True) == {"FPS": 24.0, "Clip Name": "a"}
    assert calls == [(None, {"skipEmpty": True})]
    assert compat.get_clip_property(Mpi(), "FPS", skip_empty=True) == 24.0
    assert compat.get_clip_property(Mpi()) == {"FPS": 24.0, "Comments": "", "Clip Name": "a"}


def test_import_media_second_try_is_safe_because_the_dict_form_imports_nothing():
    from cutmaster_ai import compat

    class Pool:
        calls: list = []

        def ImportMedia(self, arg):
            self.calls.append(arg)
            return None if isinstance(arg[0], str) else ["x"]

    pool = Pool()
    assert compat.import_media(pool, ["/a"]) == ["x"]
    assert pool.calls == [["/a"], [{"FilePath": "/a"}]]


# --- G-015: item types and id lookups measured on 21.2.1.7 --------------------------------------


def test_classify_item_follows_the_get_type_values_seen_live():
    from cutmaster_ai import addressing

    def item(kind, pool_item=True):
        return types.SimpleNamespace(
            GetType=lambda: kind,
            GetMediaPoolItem=lambda: object() if pool_item else None,
            GetName=lambda: "x",
            GetStart=lambda: 0,
            GetEnd=lambda: 1,
        )

    assert addressing.classify_item(item("transition", False)) == "transition"
    assert (
        addressing.classify_item(item("generator", False)) == "generator"
    )  # Text, Solid Color, Adjustment Clip
    assert addressing.classify_item(item("video")) == "clip"
    assert addressing.classify_item(item("audio")) == "clip"


def test_committed_id_lookup_measurement_says_what_addressing_assumes():
    import json
    from pathlib import Path

    from cutmaster_ai.ledger import current_timeline

    data = json.loads(
        (Path(current_timeline.__file__).parent / "data" / "id_lookup.json").read_text("utf-8")
    )
    by = data["GetItemsByUniqueIds"]
    assert by["all_ids_order_preserved"] and by["transition_ids_resolve"]
    assert by["mixed_with_unknown"] and by["id_from_another_timeline"] == [None]
    assert by["unknown_only_returns"].endswith("'value': [None]}")
    assert data["GetTimelineFromUniqueId"]["current_changed_by_any"] is False
    assert data["DuplicateTimeline"]["item_ids_differ_from_original"]
    assert data["item_types"]["by_track_and_type"]["video1"]["transition"] == 1


# --- F-023: what a dead handle looks like (seen live 2026-12-12 after a Resolve relaunch) ----------


def test_dead_handle_whose_methods_are_none_is_dropped_and_reconnected(monkeypatch):
    """A handle that outlived its Resolve answers every attribute with None, so the call raises
    ``TypeError: 'NoneType' object is not callable`` (the error a long-running server reported
    after the relaunch).  The liveness probe must treat that as dead."""

    class Dead:
        GetVersionString = None

    class Live:
        def GetVersionString(self):
            return "21.2.1.7"

        def GetProductName(self):
            return "DaVinci Resolve Studio"

        def GetProjectManager(self):
            return types.SimpleNamespace(
                GetCurrentProjectLibrary=lambda: {"ProjectLibraryName": "x"}
            )

    monkeypatch.setattr(resolve, "_resolve", Dead())
    monkeypatch.setattr(resolve, "_live_at", 0.0)
    monkeypatch.setattr(resolve, "_last_failure", None)
    monkeypatch.setattr(
        resolve, "_try_connect", lambda: setattr(resolve, "_resolve", Live()) or resolve._resolve
    )
    monkeypatch.setattr(resolve, "_check_edition", lambda h: None)
    monkeypatch.setattr(resolve, "_check_database", lambda h: None)
    monkeypatch.setattr(
        resolve, "resolve_process_state", lambda: resolve.ProcessState(True, False, (1,))
    )
    got = resolve.get_resolve()
    assert isinstance(got, Live)


# --- G-014: a failed start can carry its reason in the status ------------------------------------


def test_run_and_wait_reports_the_status_error_of_a_failed_start():
    from cutmaster_ai.utils import jobwait

    class Project:
        def __init__(self):
            self.status = {"JobStatus": "Inactive"}

        def GetCreateSubtitlesFromAudioStatus(self):
            return self.status

    project = Project()

    def start():
        project.status = {
            "JobStatus": "Failed",
            "Error": "Auto Caption: There is no audio from frame 86400 to frame 86400 to analyze.",
        }
        return False

    rec = jobwait.run_and_wait(start, "subtitles", timeout=5, project=project)
    assert rec["state"] == "not-started" and not rec["started"]
    assert "Resolve returned False" in rec["error"] and "no audio" in rec["error"]

    # a status that was already Failed before the call is not blamed on this call
    project.status = {"JobStatus": "Failed", "Error": "old failure"}
    rec = jobwait.run_and_wait(lambda: False, "subtitles", timeout=5, project=project)
    assert rec["error"] == "Resolve returned False"

    # a string return (AnalyzeForSlate without its package) is the reason as it is
    class Slate:
        def GetAnalyzeForSlateStatus(self):
            return {"JobStatus": "Inactive"}

    msg = "Required package 'AI Intellisearch - Faster' is not installed."
    rec = jobwait.run_and_wait(lambda: msg, "slate", timeout=5, project=Slate())
    assert rec["state"] == "not-started" and rec["error"] == msg


def test_quick_export_that_stays_inactive_is_untracked_not_not_started():
    """Measured 21.2.1.7: the render runs and the status getter says Inactive throughout."""
    from cutmaster_ai.utils import jobwait

    class Project:
        def GetRenderWithQuickExportStatus(self):
            return {"JobStatus": "Inactive"}

    rec = jobwait.run_and_wait(
        lambda: {"JobStatus": "Inactive"}, "quick_export", timeout=10, grace=0.1, project=Project()
    )
    assert rec["state"] == "untracked" and rec["started"] and "output file" in rec["note"]
    # a refusal arrives in the returned dict (Deliver page) and is a failure with its text
    rec = jobwait.run_and_wait(
        lambda: {
            "JobStatus": "Render Failed",
            "Error": "Quick Export is not supported on the current page",
        },
        "quick_export",
        timeout=10,
        project=Project(),
    )
    assert rec["state"] == "failed" and "not supported on the current page" in rec["error"]


def test_jobwait_state_table_covers_every_status_seen_live():
    import json
    from pathlib import Path

    from cutmaster_ai.ledger import current_timeline
    from cutmaster_ai.utils import jobwait

    data = json.loads(
        (Path(current_timeline.__file__).parent / "data" / "job_states.json").read_text("utf-8")
    )
    names = {
        "transcribe": "transcribe",
        "slate": "slate",
        "scene_cuts": "scene_cuts",
        "subtitles": "subtitles",
        "smart_reframe": "smart_reframe",
        "quick_export": "quick_export",
    }
    for key, kind in names.items():
        spec = jobwait.KINDS[kind]
        known = spec.active | spec.complete | spec.failed | spec.cancelled | {spec.inactive}
        assert set(data["kinds"][key]["states_seen"]) <= known, (kind, data["kinds"][key])


def test_ids_are_stable_across_save_and_close_reopen():
    import json
    from pathlib import Path

    from cutmaster_ai.ledger import current_timeline

    data = json.loads(
        (Path(current_timeline.__file__).parent / "data" / "id_lookup.json").read_text("utf-8")
    )
    assert data["ids_after_save"]["timeline_ids_same"]
    assert data["ids_after_reopen"] == {
        "closed": True,
        "timeline_ids_same": True,
        "item_ids_same": True,
    }
