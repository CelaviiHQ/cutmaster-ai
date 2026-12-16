"""L0-F-050 and L0-F-043: utils.jobwait and utils.jobs with fake getters (no Resolve)."""

import threading
import time

from cutmaster_ai.utils import jobs, jobwait


class FakeProject:
    """GetDetectSceneCutsStatus walks a script of readings; the last repeats."""

    def __init__(self, readings, getter="GetDetectSceneCutsStatus"):
        self.readings = list(readings)
        self.calls = 0
        setattr(self, getter, self._get)

    def _get(self):
        i = min(self.calls, len(self.readings) - 1)
        self.calls += 1
        return self.readings[i]


def run(proj, start=lambda: True, kind="scene_cuts", **kw):
    kw.setdefault("timeout", 5)
    kw.setdefault("poll", 0.01)
    kw.setdefault("grace", 0.05)
    return jobwait.run_and_wait(start, kind, project=proj, **kw)


def test_walks_to_complete_and_reports_progress():
    seen = []
    proj = FakeProject(
        [
            {"JobStatus": "Inactive"},  # pre-start read
            {"JobStatus": "Analyzing", "CompletionPercentage": 10},
            {"JobStatus": "Analyzing", "CompletionPercentage": 60},
            {"JobStatus": "Complete", "CompletionPercentage": 100},
        ]
    )
    r = run(proj, on_progress=lambda rec: seen.append(rec["percent"]))
    assert r["started"] and r["state"] == "complete" and not r["timed_out"]
    assert seen == [10, 60, 100]


def test_error_key_wins_over_status_string():
    proj = FakeProject(
        [{"JobStatus": "Inactive"}, {"JobStatus": "Analyzing", "Error": "boom"}],
        "GetSmartReframeStatus",
    )
    r = run(proj, kind="smart_reframe")
    assert r["state"] == "failed" and r["error"] == "boom"


def test_documented_failed_state():
    proj = FakeProject(
        [{"JobStatus": "Inactive"}, {"JobStatus": "Failed"}], "GetAnalyzeForSlateStatus"
    )
    assert run(proj, kind="slate")["state"] == "failed"


def test_stuck_analyzing_times_out_without_cancelling():
    proj = FakeProject(
        [{"JobStatus": "Inactive"}, {"JobStatus": "Analyzing", "CompletionPercentage": 5}]
    )
    r = run(proj, timeout=0.2)
    assert r["timed_out"] and r["state"] == "running"
    assert "GetDetectSceneCutsStatus" in r["note"] and "nothing was cancelled" in r["note"]


def test_unrecognised_status_keeps_polling_then_resolves_on_percent():
    proj = FakeProject(
        [
            {"JobStatus": "Inactive"},
            {"JobStatus": "Läuft", "CompletionPercentage": 40},
            {"JobStatus": "Fertig", "CompletionPercentage": 100},
        ]
    )
    r = run(proj)
    assert r["state"] == "complete" and r["status"] == "Fertig"


def test_unrecognised_status_below_100_times_out_with_raw():
    proj = FakeProject(
        [{"JobStatus": "Inactive"}, {"JobStatus": "Läuft", "CompletionPercentage": 40}]
    )
    r = run(proj, timeout=0.15)
    assert r["timed_out"] and r["raw"]["JobStatus"] == "Läuft"


def test_absent_getter_is_blocking_build():
    calls = []
    r = jobwait.run_and_wait(
        lambda: calls.append(1) or True, "scene_cuts", timeout=1, project=object()
    )
    assert r["state"] == "blocking-build" and r["started"] and calls == [1]


def test_start_false_or_string_is_not_started():
    proj = FakeProject([{"JobStatus": "Inactive"}])
    assert run(proj, start=lambda: False)["started"] is False
    r = run(proj, start=lambda: "No timeline open")
    assert r["state"] == "not-started" and r["error"] == "No timeline open"


def test_stays_inactive_after_grace_is_not_started():
    proj = FakeProject([{"JobStatus": "Inactive"}])
    r = run(proj, grace=0.05)
    assert r["state"] == "not-started"


def test_inactive_after_running_means_finished():
    proj = FakeProject(
        [
            {"JobStatus": "Inactive"},
            {"JobStatus": "Analyzing", "CompletionPercentage": 90},
            {"JobStatus": "Inactive"},
        ]
    )
    r = run(proj, grace=0.0)
    assert r["state"] == "complete"


def test_refuses_second_start_of_same_kind():
    proj = FakeProject([{"JobStatus": "Analyzing", "CompletionPercentage": 3}])
    started = []
    r = run(proj, start=lambda: started.append(1))
    assert r["state"] == "busy" and not r["started"] and not started


def test_concurrent_same_kind_second_is_busy():
    proj = FakeProject(
        [{"JobStatus": "Inactive"}, {"JobStatus": "Analyzing", "CompletionPercentage": 1}] * 1
    )
    first = []
    t = threading.Thread(target=lambda: first.append(run(proj, timeout=0.5)))
    t.start()
    time.sleep(0.1)
    second = run(FakeProject([{"JobStatus": "Inactive"}]))
    t.join()
    assert second["state"] == "busy"


def test_quick_export_dict_start_and_upload_flag():
    proj = FakeProject(
        [
            {"JobStatus": "Inactive"},
            {"JobStatus": "Render Complete", "CompletionPercentage": 100},
            {"JobStatus": "Upload Completed"},
        ],
        "GetRenderWithQuickExportStatus",
    )
    r = run(proj, kind="quick_export", upload=True)
    assert r["state"] == "complete" and r["status"] == "Upload Completed"
    proj2 = FakeProject(
        [{"JobStatus": "Inactive"}, {"JobStatus": "Render Complete"}],
        "GetRenderWithQuickExportStatus",
    )
    assert run(proj2, kind="quick_export")["state"] == "complete"


def test_abandon_check_ends_wait():
    proj = FakeProject(
        [{"JobStatus": "Inactive"}, {"JobStatus": "Analyzing", "CompletionPercentage": 1}]
    )
    r = run(proj, abandon_check=lambda: True)
    assert r["state"] == "abandoned"


def test_poll_once_does_not_start():
    r = jobwait.poll_once(
        "scene_cuts", project=FakeProject([{"JobStatus": "Analyzing", "CompletionPercentage": 7}])
    )
    assert r["state"] == "running" and r["percent"] == 7 and not r["started"]
    assert jobwait.poll_once("scene_cuts", project=object())["state"] == "blocking-build"


def test_all_six_kinds_have_getters_and_terminals():
    assert set(jobwait.KINDS) == {
        "transcribe",
        "slate",
        "subtitles",
        "scene_cuts",
        "smart_reframe",
        "quick_export",
    }
    for spec in jobwait.KINDS.values():
        assert spec.complete and spec.getter.startswith("Get") and spec.getter.endswith("Status")


# ---- job table ----


def test_job_lifecycle_fail_and_cap(monkeypatch):
    jobs.clear_jobs()
    jid = jobs.start_job("ok", lambda: {"v": 1})
    for _ in range(100):
        if jobs.job_status(jid)["state"] != "running":
            break
        time.sleep(0.01)
    assert jobs.job_status(jid)["state"] == "done" and jobs.job_status(jid)["result"] == {"v": 1}
    bad = jobs.start_job("bad", lambda: 1 / 0)
    time.sleep(0.1)
    st = jobs.job_status(bad)
    assert st["state"] == "failed" and "ZeroDivisionError" in st["error"]
    assert "result" not in jobs.list_jobs()[0]
    assert jobs.job_status("nope") is None
    monkeypatch.setattr(jobs, "MAX_JOBS", 3)
    for _ in range(6):
        jobs.start_job("n", lambda: None)
    time.sleep(0.1)
    jobs.start_job("n", lambda: None)
    assert len(jobs.list_jobs()) <= 4


def test_run_in_job_uses_jobwait():
    jobs.clear_jobs()
    proj = FakeProject(
        [{"JobStatus": "Inactive"}, {"JobStatus": "Complete", "CompletionPercentage": 100}]
    )
    jid = jobwait.run_in_job(
        lambda: True, "scene_cuts", timeout=2, poll=0.01, grace=0.05, project=proj
    )
    for _ in range(200):
        st = jobs.job_status(jid)
        if st["state"] != "running":
            break
        time.sleep(0.01)
    assert st["state"] == "done" and st["result"]["state"] == "complete"
