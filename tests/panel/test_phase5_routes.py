"""Phase 5 panel routes (L9-E-001 to E-013): accounting, stale source, hash-approved execute,
plan report, the Resolve gate, STT providers, usage, estimate, diagnostics, capabilities.

Resolve is never reached: ``_boilerplate`` and the executor are faked, and the L8 modules that
may not be in the tree yet (``core.report``, ``core.estimate``, ``check_source_fingerprint``) are
replaced through ``sys.modules`` / ``monkeypatch.setattr(..., raising=False)`` so the tests hold
whether or not those have landed.
"""

from __future__ import annotations

import sys
import threading
import types
from unittest.mock import MagicMock

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from _panel_client import make_client  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from tests.cutmaster.test_execute_accounting import _analysed, world  # noqa: E402, F401

from cutmaster_ai import resolve_gate  # noqa: E402
from cutmaster_ai.cutmaster.analysis.marker_agent import MarkerPlan  # noqa: E402
from cutmaster_ai.cutmaster.core import cuts as cuts_mod  # noqa: E402
from cutmaster_ai.cutmaster.core import execute as execute_mod  # noqa: E402
from cutmaster_ai.cutmaster.core import state  # noqa: E402
from cutmaster_ai.cutmaster.core.director import CutSegment, DirectorPlan  # noqa: E402
from cutmaster_ai.cutmaster.core.execute import (  # noqa: E402
    ExecuteError,
    PlanChangedSinceReview,
    SourceTimelineChanged,
)
from cutmaster_ai.http.routes import cutmaster as routes  # noqa: E402
from cutmaster_ai.http.routes.cutmaster._helpers import plan_fingerprint  # noqa: E402


@pytest.fixture(autouse=True)
def isolated_state(tmp_path, monkeypatch):
    monkeypatch.setattr(state, "RUN_ROOT", tmp_path / "runs")
    monkeypatch.setattr(state, "EXTRACT_ROOT", tmp_path / "audio")
    monkeypatch.setenv("CUTMASTER_PANEL_DB", str(tmp_path / "panel" / "state.db"))
    state._QUEUES.clear()
    yield
    state._QUEUES.clear()


@pytest.fixture
def client() -> TestClient:
    return make_client()


_WORDS = [
    {"word": "Hello", "start_time": 0.0, "end_time": 0.5, "speaker_id": "S1"},
    {"word": "world.", "start_time": 0.5, "end_time": 0.95, "speaker_id": "S1"},
    {"word": "Look", "start_time": 1.2, "end_time": 1.45, "speaker_id": "S1"},
]


def _make_run(**extra) -> dict:
    run = state.new_run("Timeline 1", preset="vlog")
    run["status"] = "done"
    run["scrubbed"] = list(_WORDS)
    run["transcript"] = list(_WORDS)
    run.update(extra)
    state.save(run)
    return run


def _with_plan(run: dict, **plan_extra) -> dict:
    run["plan"] = {
        "preset": "vlog",
        "user_settings": {},
        "director": {"hook_index": 0, "selected_clips": [], "reasoning": ""},
        "markers": {"markers": []},
        "resolved_segments": [{"start_s": 0.0, "end_s": 1.0}],
        **plan_extra,
    }
    state.save(run)
    return run


ACCOUNTING = {
    "verified": False,
    "readback": True,
    "tracks": {
        "video": {
            "planned": 3,
            "placed": 2,
            "delta": -1,
            "by_track": {"1": {"planned": 3, "placed": 2, "delta": -1}},
        },
        "audio": {
            "planned": 3,
            "placed": 3,
            "delta": 0,
            "by_track": {"1": {"planned": 3, "placed": 3, "delta": 0}},
        },
    },
    "notes": ["PLACED COUNT DISAGREES WITH THE PLAN: video 1 planned 3, placed 2"],
}


def _fake_result(**extra) -> dict:
    return {
        "new_timeline_name": "Timeline 1_AI_Cut",
        "appended": 2,
        "append_errors": [],
        "markers_added": 0,
        "markers_skipped": [],
        "snapshot_path": "/snap/x.drp",
        "snapshot_size_kb": 1.0,
        **extra,
    }


# ---------------------------------------------------------------------------
# L9-E-001  execute accounting passes through
# ---------------------------------------------------------------------------


def test_execute_passes_accounting_through_and_persists_it(client, monkeypatch):
    run = _with_plan(_make_run())
    monkeypatch.setattr(
        routes.execute,
        "execute_plan",
        lambda *_a, **_k: _fake_result(accounting=ACCOUNTING, source_unchanged=True),
    )
    r = client.post("/cutmaster/execute", json={"run_id": run["run_id"]})
    assert r.status_code == 200, r.text
    assert r.json()["accounting"] == ACCOUNTING

    stored = state.load(run["run_id"])
    assert stored["execute"]["accounting"]["tracks"]["video"]["delta"] == -1
    entry = stored["execute_history"][0]
    assert entry["accounting"] == ACCOUNTING
    assert entry["source_unchanged"] is True


def test_execute_without_accounting_leaves_history_entry_unchanged(client, monkeypatch):
    run = _with_plan(_make_run())
    monkeypatch.setattr(routes.execute, "execute_plan", lambda *_a, **_k: _fake_result())
    r = client.post("/cutmaster/execute", json={"run_id": run["run_id"]})
    assert r.status_code == 200
    entry = state.load(run["run_id"])["execute_history"][0]
    assert "accounting" not in entry and "source_unchanged" not in entry


# ---------------------------------------------------------------------------
# L9-E-002  stale source timeline
# ---------------------------------------------------------------------------


def test_execute_hands_the_stale_source_policy_to_the_executor(client, monkeypatch):
    """/execute no longer pre-checks in a separate hold: the executor compares the fingerprint in
    the hold that builds, strictly unless the editor chose "Build anyway"."""
    run = _with_plan(_make_run(source_fingerprint="abc123"))
    seen: list[dict] = []

    def fake_execute(*_a, **kw):
        seen.append(kw)
        if kw.get("strict_source"):
            raise SourceTimelineChanged("source timeline changed since analysis")
        return _fake_result()

    monkeypatch.setattr(routes.execute, "execute_plan", fake_execute)

    r = client.post("/cutmaster/execute", json={"run_id": run["run_id"]})
    assert r.status_code == 409
    assert r.json()["detail"]["code"] == "SOURCE_TIMELINE_CHANGED"
    assert "execute" not in state.load(run["run_id"])  # no stuck "running" marker

    r = client.post("/cutmaster/execute", json={"run_id": run["run_id"], "acknowledge_stale": True})
    assert r.status_code == 200, r.text
    assert [kw["strict_source"] for kw in seen] == [True, False]
    # The panel's own hash check is the one against /build-plan's stamp: the executor is not
    # asked to re-hash a plan a re-grade has added to since.
    assert all("approved_plan_fingerprint" not in kw for kw in seen)


def test_the_real_executor_refuses_a_re_cut_source_before_building(client, world):  # noqa: F811
    """The 409 comes from ``execute_plan`` itself against a fake project, not from a stub."""
    project, pool, src, _ = world
    analysed = _analysed(src)
    run = state.new_run("Src", preset="vlog")
    run.update(
        status="done",
        plan=analysed["plan"],
        source_timeline_id=analysed["source_timeline_id"],
        source_fingerprint=analysed["source_fingerprint"],
    )
    state.save(run)
    src.tracks["video"][0][0]._end = 86440  # the editor trimmed a clip after analyze

    r = client.post("/cutmaster/execute", json={"run_id": run["run_id"]})
    assert r.status_code == 409, r.text
    assert r.json()["detail"]["code"] == "SOURCE_TIMELINE_CHANGED"
    assert pool.created == [] and pool.appends == []  # refused before anything changed
    assert "execute" not in state.load(run["run_id"])

    r = client.post("/cutmaster/execute", json={"run_id": run["run_id"], "acknowledge_stale": True})
    assert r.status_code == 200, r.text
    assert r.json()["accounting"]["source_check"] == "changed"
    assert pool.created  # built, with the warning on the accounting


def test_execute_maps_executor_refusal_to_409(client, monkeypatch):
    run = _with_plan(_make_run())

    def refuse(*_a, **_k):
        raise SourceTimelineChanged("source timeline changed")

    monkeypatch.setattr(routes.execute, "execute_plan", refuse)
    r = client.post("/cutmaster/execute", json={"run_id": run["run_id"]})
    assert r.status_code == 409
    assert r.json()["detail"]["code"] == "SOURCE_TIMELINE_CHANGED"
    assert "execute" not in state.load(run["run_id"])

    def changed(*_a, **_k):
        raise PlanChangedSinceReview("the plan changed since it was reviewed")

    monkeypatch.setattr(routes.execute, "execute_plan", changed)
    r = client.post("/cutmaster/execute", json={"run_id": run["run_id"]})
    assert r.status_code == 409 and r.json()["detail"]["code"] == "PLAN_CHANGED"


def test_execute_unrelated_executor_error_is_still_400(client, monkeypatch):
    run = _with_plan(_make_run())

    def boom(*_a, **_k):
        raise ExecuteError("Source timeline 'X' not found")

    monkeypatch.setattr(routes.execute, "execute_plan", boom)
    r = client.post("/cutmaster/execute", json={"run_id": run["run_id"]})
    assert r.status_code == 400
    assert "not found" in r.text


def test_run_without_fingerprint_is_not_checked(client, world):  # noqa: F811
    """A run analysed before fingerprints has nothing to compare: the real executor builds."""
    project, pool, src, _ = world
    analysed = _analysed(src)
    run = state.new_run("Src", preset="vlog")
    run.update(status="done", plan=analysed["plan"])  # no source_fingerprint, no id
    state.save(run)
    src.tracks["video"][0][0]._end = 86440
    assert client.post("/cutmaster/execute", json={"run_id": run["run_id"]}).status_code == 200


# ---------------------------------------------------------------------------
# L9-E-003  hash-approved execute
# ---------------------------------------------------------------------------


def test_plan_fingerprint_ignores_key_order_and_itself():
    a = {"x": 1, "y": {"b": 2, "a": [1, 2]}}
    b = {"y": {"a": [1, 2], "b": 2}, "x": 1, "plan_fingerprint": "whatever"}
    assert plan_fingerprint(a) == plan_fingerprint(b)
    assert len(plan_fingerprint(a)) == 16
    assert plan_fingerprint(a) != plan_fingerprint({**a, "x": 2})


def test_execute_refuses_a_plan_the_editor_did_not_review(client, monkeypatch):
    run = _with_plan(_make_run(), plan_fingerprint="aaaaaaaaaaaaaaaa")
    ran = []
    monkeypatch.setattr(
        routes.execute, "execute_plan", lambda *_a, **_k: ran.append(1) or _fake_result()
    )

    r = client.post(
        "/cutmaster/execute",
        json={"run_id": run["run_id"], "plan_fingerprint": "bbbbbbbbbbbbbbbb"},
    )
    assert r.status_code == 409
    detail = r.json()["detail"]
    assert detail["code"] == "PLAN_CHANGED"
    assert detail["plan_fingerprint"] == "aaaaaaaaaaaaaaaa"
    assert ran == []

    # Matching value builds; an absent field (Studio today) builds too.
    ok = client.post(
        "/cutmaster/execute",
        json={"run_id": run["run_id"], "plan_fingerprint": "aaaaaaaaaaaaaaaa"},
    )
    assert ok.status_code == 200
    assert client.post("/cutmaster/execute", json={"run_id": run["run_id"]}).status_code == 200
    assert ran == [1, 1]


def test_execute_checks_a_plan_that_predates_fingerprints_by_recomputing(client, monkeypatch):
    run = _with_plan(_make_run())  # no stored plan_fingerprint
    current = plan_fingerprint(state.load(run["run_id"])["plan"])
    monkeypatch.setattr(routes.execute, "execute_plan", lambda *_a, **_k: _fake_result())
    bad = client.post(
        "/cutmaster/execute", json={"run_id": run["run_id"], "plan_fingerprint": "0" * 16}
    )
    assert bad.status_code == 409
    good = client.post(
        "/cutmaster/execute", json={"run_id": run["run_id"], "plan_fingerprint": current}
    )
    assert good.status_code == 200


def _fake_build_environment(monkeypatch, plan_clips=None):
    plan = DirectorPlan(
        hook_index=0,
        selected_clips=plan_clips or [CutSegment(start_s=0.0, end_s=0.95, reason="hook")],
        reasoning="ok",
    )
    monkeypatch.setattr(routes.build, "build_cut_plan", lambda *_a, **_k: plan)
    monkeypatch.setattr(routes.build, "suggest_markers", lambda *_a, **_k: MarkerPlan(markers=[]))
    import cutmaster_ai.cutmaster.core.pipeline as pipeline_mod
    import cutmaster_ai.resolve as resolve_mod

    fake_tl = MagicMock()
    monkeypatch.setattr(
        resolve_mod, "_boilerplate", lambda: (MagicMock(), MagicMock(), MagicMock())
    )
    monkeypatch.setattr(pipeline_mod, "_find_timeline_by_name", lambda _p, _n: fake_tl)
    monkeypatch.setattr(routes.build, "resolve_segments", lambda _tl, _segs, **_kw: [])


def test_build_plan_returns_and_stores_a_stable_fingerprint(client, monkeypatch):
    run = _make_run()
    _fake_build_environment(monkeypatch)
    body = {"run_id": run["run_id"], "preset": "vlog", "user_settings": {"target_length_s": 60}}
    first = client.post("/cutmaster/build-plan", json=body).json()
    assert len(first["plan_fingerprint"]) == 16
    assert first["plan_fingerprint"] == plan_fingerprint(first)
    assert state.load(run["run_id"])["plan"]["plan_fingerprint"] == first["plan_fingerprint"]
    # Same inputs, same plan, same fingerprint; different settings, different one.
    again = client.post("/cutmaster/build-plan", json=body).json()
    assert again["plan_fingerprint"] == first["plan_fingerprint"]
    other = client.post(
        "/cutmaster/build-plan",
        json={**body, "user_settings": {"target_length_s": 90}},
    ).json()
    assert other["plan_fingerprint"] != first["plan_fingerprint"]


# ---------------------------------------------------------------------------
# L9-E-005 / E-006  evidence rides on the plan
# ---------------------------------------------------------------------------


def test_build_plan_carries_l8_evidence_and_source_check(client, monkeypatch):
    evidence = {
        "cut_records": [
            {
                "kind": "filler",
                "span": [0.4, 0.6],
                "action": "remove",
                "confidence": "high",
                "rationale": "filler: um",
                "evidence": {},
            }
        ],
        "unverified": [{"what": "audio cues", "why": "no audio track"}],
        "skipped": [{"what": "speed-ramped piece", "why": "not carried"}],
        "take_evidence": [{"group": 0, "takes": [], "caveat": "fluency is not performance"}],
    }
    run = _make_run(source_fingerprint="abc", **evidence)
    _fake_build_environment(monkeypatch)
    monkeypatch.setattr(
        execute_mod,
        "check_source_fingerprint",
        lambda *_a, **_k: "source timeline changed",
        raising=False,
    )
    plan = client.post(
        "/cutmaster/build-plan",
        json={"run_id": run["run_id"], "preset": "vlog", "user_settings": {}},
    ).json()
    # What analyze wrote rides on the plan; the build adds its own director records after it.
    assert plan["cut_records"][: len(evidence["cut_records"])] == evidence["cut_records"]
    assert {c["evidence"].get("stage") for c in plan["cut_records"][1:]} <= {"director", "cut_snap"}
    assert plan["unverified"][0] == evidence["unverified"][0]
    for key in ("skipped", "take_evidence"):
        assert plan[key] == evidence[key]
    assert plan["source_unchanged"] is False
    assert plan["source_warning"] == "source timeline changed"
    assert state.load(run["run_id"])["plan"]["cut_records"] == plan["cut_records"]


def test_build_plan_without_analyze_evidence_only_carries_the_builds_own(client, monkeypatch):
    run = _make_run()
    _fake_build_environment(monkeypatch)
    plan = client.post(
        "/cutmaster/build-plan",
        json={"run_id": run["run_id"], "preset": "vlog", "user_settings": {}},
    ).json()
    for key in ("skipped", "take_evidence", "source_unchanged"):
        assert key not in plan
    assert {c["evidence"]["stage"] for c in plan["cut_records"]} <= {"director", "cut_snap"}
    # With no audio evidence the snapper says so: not analysed is not clean.
    assert [u["what"] for u in plan["unverified"]] == ["cut_snap"]


# ---------------------------------------------------------------------------
# L8-E-006 / E-012 / E-014 seams: the build writes director records, snaps, feeds the Director
# ---------------------------------------------------------------------------


def _spy_build(monkeypatch, clips=None):
    """_fake_build_environment plus spies on the Director's settings and ``resolve_segments``."""
    _fake_build_environment(monkeypatch, clips)
    seen: dict = {}
    plan = DirectorPlan(
        hook_index=0,
        selected_clips=clips or [CutSegment(start_s=0.0, end_s=0.95, reason="hook")],
        reasoning="ok",
    )

    def build_cut_plan(_transcript, _preset, settings=None, resolved=None):
        seen["settings"] = settings
        return plan

    def resolve_segments(_tl, _segs, **kw):
        seen["offsets"] = kw.get("offsets")
        return []

    monkeypatch.setattr(routes.build, "build_cut_plan", build_cut_plan)
    monkeypatch.setattr(routes.build, "resolve_segments", resolve_segments)
    monkeypatch.setattr(routes.build, "_timeline_fps", lambda _tl: 24.0)
    return seen


def _picks(doc: dict) -> list[dict]:
    """The Director's picks among a plan's or run's cut records (boundary snaps are kind
    ``director`` too, with action ``trim`` and their own stage)."""
    return [c for c in doc["cut_records"] if c["evidence"].get("stage") == "director"]


def _post_build(client, run, preset="vlog", **settings):
    r = client.post(
        "/cutmaster/build-plan",
        json={"run_id": run["run_id"], "preset": preset, "user_settings": settings},
    )
    assert r.status_code == 200, r.text
    return r.json()


def test_build_plan_writes_director_records_on_plan_and_run(client, monkeypatch):
    run = _make_run()
    _spy_build(monkeypatch)
    plan = _post_build(client, run)
    (rec,) = _picks(plan)
    assert rec["action"] == "keep" and rec["confidence"] is None
    assert rec["span"] == [0.0, 0.95] and rec["rationale"] == "hook"
    # the report and GET /plan-report read the run, so the records are there too
    stored = state.load(run["run_id"])
    assert _picks(stored) == [rec]
    # a rebuild replaces them instead of doubling
    again = _post_build(client, run)
    assert len(_picks(again)) == 1


def test_a_rebuild_with_another_preset_drops_the_old_plans_stage_records(client, monkeypatch):
    run = _make_run()
    run["transcript"] = [dict(w) for w in _WORDS]
    state.save(run)
    _spy_build(monkeypatch)
    _tightener_env(monkeypatch)
    first = _post_build(client, run)
    assert _picks(first)
    tight = _post_build(client, run, preset="tightener")
    assert "director" not in {c["evidence"].get("stage") for c in tight.get("cut_records", [])}


def test_build_plan_snaps_cut_points_through_resolve_segments(client, monkeypatch):
    run = _make_run()
    seen = _spy_build(monkeypatch)
    plan = _post_build(client, run)
    (row,) = seen["offsets"]  # one row per segment, from cut_snap.snap_plan_boundaries
    assert row["index"] == 0 and {"start", "end"} <= set(row)
    assert "offset_frames" in row["start"]
    # The Director's own picks stay verbatim word edges
    assert plan["director"]["selected_clips"][0]["start_s"] == 0.0
    assert plan["director"]["selected_clips"][0]["end_s"] == 0.95


def test_a_failing_snap_leaves_the_verbatim_cut_and_says_so(client, monkeypatch):
    run = _make_run()
    seen = _spy_build(monkeypatch)

    def boom(*_a, **_k):
        raise RuntimeError("no envelope")

    monkeypatch.setattr(routes.build.cuts, "snap_run_plan", boom)
    plan = _post_build(client, run)
    assert seen["offsets"] is None
    assert any(u["what"] == "cut_snap" and "no envelope" in u["why"] for u in plan["unverified"]), (
        plan["unverified"]
    )


def test_the_director_sees_take_evidence_but_the_plans_settings_do_not_carry_it(
    client, monkeypatch
):
    evidence = [{"group": 1, "clip_indexes": [0, 1], "takes": {}, "caveat": "c"}]
    run = _make_run(take_evidence=evidence)
    seen = _spy_build(monkeypatch)
    plan = _post_build(client, run)
    assert seen["settings"]["take_evidence"] == evidence
    assert "take_evidence" not in plan["user_settings"]
    assert plan["take_evidence"] == evidence  # the Review screen's "why this take"
    # no evidence on the run: the Director's settings are the editor's, untouched
    bare = _make_run()
    seen = _spy_build(monkeypatch)
    _post_build(client, bare)
    assert "take_evidence" not in seen["settings"]


# ---------------------------------------------------------------------------
# L9-E-004  plan report route
# ---------------------------------------------------------------------------


def _install_report(monkeypatch, fn):
    mod = types.ModuleType("cutmaster_ai.cutmaster.core.report")
    mod.render_plan_report = fn
    monkeypatch.setitem(sys.modules, "cutmaster_ai.cutmaster.core.report", mod)


def test_plan_report_serves_markdown_and_json(client, monkeypatch):
    run = _make_run()
    seen = {}

    def render(r):
        seen["run_id"] = r["run_id"]
        return {
            "markdown": "# Plan report\n\nNot verified: audio cues",
            "sections": {"not_verified": ["audio cues"]},
        }

    _install_report(monkeypatch, render)
    md = client.get(f"/cutmaster/plan-report/{run['run_id']}")
    assert md.status_code == 200
    assert md.headers["content-type"].startswith("text/markdown")
    assert md.text.startswith("# Plan report")
    assert seen["run_id"] == run["run_id"]

    js = client.get(f"/cutmaster/plan-report/{run['run_id']}?format=json")
    assert js.status_code == 200
    assert js.json() == {
        "run_id": run["run_id"],
        "markdown": "# Plan report\n\nNot verified: audio cues",
        "sections": {"not_verified": ["audio cues"]},
    }
    assert client.get(f"/cutmaster/plan-report/{run['run_id']}?format=html").status_code == 422


def test_plan_report_with_the_real_renderer_lists_unverified_as_not_verified(client):
    pytest.importorskip("cutmaster_ai.cutmaster.core.report")
    run = _make_run(
        cut_records=[
            {
                "kind": "filler",
                "span": [1.0, 1.4],
                "action": "remove",
                "confidence": "low",
                "rationale": "um",
                "evidence": {},
            }
        ],
        unverified=[{"what": "audio cues", "why": "no audio track"}],
    )
    md = client.get(f"/cutmaster/plan-report/{run['run_id']}").text
    assert "## Not verified" in md and "audio cues" in md and "no audio track" in md
    assert "NOT VERIFIED" in md  # the head says so; it is not buried
    body = client.get(f"/cutmaster/plan-report/{run['run_id']}?format=json").json()
    assert body["sections"]["verified"] is False
    assert body["sections"]["not_verified"][0]["what"] == "audio cues"


def test_plan_report_unknown_run_and_missing_module(client, monkeypatch):
    assert client.get("/cutmaster/plan-report/" + "0" * 12).status_code == 404
    run = _make_run()
    monkeypatch.setitem(sys.modules, "cutmaster_ai.cutmaster.core.report", None)
    r = client.get(f"/cutmaster/plan-report/{run['run_id']}")
    assert r.status_code == 501
    assert r.json()["detail"]["code"] == "REPORT_UNAVAILABLE"
    assert client.get("/cutmaster/plan-report/not-a-run-id").status_code == 422


def test_plan_report_renderer_failure_is_a_500_not_a_crash(client, monkeypatch):
    run = _make_run()

    def broken(_run):
        raise KeyError("execute")

    _install_report(monkeypatch, broken)
    assert client.get(f"/cutmaster/plan-report/{run['run_id']}").status_code == 500


# ---------------------------------------------------------------------------
# L9-E-007  the Resolve gate
# ---------------------------------------------------------------------------


def _holder_tool() -> str | None:
    return resolve_gate._read_json(resolve_gate._holder_path()).get("tool")


def test_execute_runs_inside_the_gate_and_the_director_does_not(client, monkeypatch):
    run = _make_run()
    held_during = {}

    def fake_execute(*_a, **_k):
        held_during["execute"] = _holder_tool()
        return _fake_result()

    monkeypatch.setattr(routes.execute, "execute_plan", fake_execute)
    _with_plan(run)
    assert client.post("/cutmaster/execute", json={"run_id": run["run_id"]}).status_code == 200
    assert held_during["execute"] == "panel:execute"
    assert _holder_tool() is None  # released afterwards

    # /build-plan: Director and Marker (model work) outside the gate, Resolve segments inside.
    seen = {}
    _fake_build_environment(monkeypatch)

    def director(*_a, **_k):
        seen["director"] = _holder_tool()
        return DirectorPlan(
            hook_index=0,
            selected_clips=[CutSegment(start_s=0.0, end_s=0.95, reason="h")],
            reasoning="",
        )

    def segments(_tl, _segs, **_kw):
        seen["segments"] = _holder_tool()
        return []

    monkeypatch.setattr(routes.build, "build_cut_plan", director)
    monkeypatch.setattr(routes.build, "resolve_segments", segments)
    r = client.post(
        "/cutmaster/build-plan",
        json={"run_id": run["run_id"], "preset": "vlog", "user_settings": {}},
    )
    assert r.status_code == 200, r.text
    assert seen["director"] is None
    assert seen["segments"] == "panel:build-plan"


@pytest.fixture
def mcp_holds_the_gate(monkeypatch):
    """Another caller (an MCP tool) holds the Resolve gate for the length of the test."""
    monkeypatch.setenv("CUTMASTER_GATE_TIMEOUT", "0.2")
    monkeypatch.setattr(routes.info, "READ_TIMEOUT_S", 0.2)
    monkeypatch.setattr(routes.analyze, "READ_TIMEOUT_S", 0.2)
    taken, release = threading.Event(), threading.Event()

    def holder():
        with resolve_gate.hold("cutmaster_render"):
            taken.set()
            release.wait(10)

    t = threading.Thread(target=holder, daemon=True)
    t.start()
    assert taken.wait(5)
    yield
    release.set()
    t.join(5)


def test_execute_reports_resolve_busy_with_the_holder(client, monkeypatch, mcp_holds_the_gate):
    run = _with_plan(_make_run())
    monkeypatch.setattr(
        routes.execute, "execute_plan", lambda *_a, **_k: pytest.fail("must not run ungated")
    )
    r = client.post("/cutmaster/execute", json={"run_id": run["run_id"]})
    assert r.status_code == 503
    detail = r.json()["detail"]
    assert detail["code"] == "RESOLVE_BUSY"
    assert detail["holder"] == "cutmaster_render"
    assert detail["since"] is not None
    assert detail["retryable"] is True
    assert "execute" not in state.load(run["run_id"])  # run can be retried


def test_read_routes_report_busy_instead_of_interleaving(client, mcp_holds_the_gate):
    for path in ("/cutmaster/project-info", "/cutmaster/tracks/Timeline%201"):
        r = client.get(path)
        assert r.status_code == 503, path
        assert r.json()["detail"]["code"] == "RESOLVE_BUSY"
        assert r.json()["detail"]["holder"] == "cutmaster_render"


def test_build_plan_reports_busy_when_the_gate_is_held(client, monkeypatch, mcp_holds_the_gate):
    run = _make_run()
    r = client.post(
        "/cutmaster/build-plan",
        json={"run_id": run["run_id"], "preset": "vlog", "user_settings": {}},
    )
    assert r.status_code == 503
    assert r.json()["detail"]["code"] == "RESOLVE_BUSY"


def test_unhandled_gate_errors_become_503_at_the_app_level(client):
    """A ``ResolveBusy`` raised anywhere in a route is a 503 with the holder, not a 500."""
    from cutmaster_ai.errors import ResolveBusy

    app = client.app

    def boom():
        raise ResolveBusy("busy", holder={"tool": "x", "pid": 1}, since=12.0)

    app.add_api_route("/_boom", boom)
    # The built bundle (if present) is mounted at "/"; put the probe route ahead of it.
    app.router.routes.insert(0, app.router.routes.pop())

    r = client.get("/_boom")
    assert r.status_code == 503
    detail = r.json()["detail"]
    assert detail["code"] == "RESOLVE_BUSY" and detail["holder"] == "x" and detail["since"] == 12.0


# ---------------------------------------------------------------------------
# L9-E-008  STT providers from the registry
# ---------------------------------------------------------------------------


def test_stt_providers_come_from_the_registry(client, monkeypatch):
    import cutmaster_ai.cutmaster.stt as stt

    monkeypatch.setattr(
        stt,
        "provider_info",
        lambda: {
            "deepgram": {
                "label": "Deepgram Nova-3",
                "available": True,
                "reason": "",
                "install_hint": "",
                "offline": False,
            },
            "whisper": {
                "label": "Whisper (local)",
                "available": False,
                "reason": "whisper not found on PATH",
                "install_hint": "pip install openai-whisper",
                "offline": True,
            },
        },
    )
    r = client.get("/cutmaster/stt-providers")
    assert r.status_code == 200
    body = r.json()
    assert body["default"] == stt.DEFAULT_PROVIDER
    by_key = {p["key"]: p for p in body["providers"]}
    # The keys Studio reads are unchanged.
    assert {"key", "label", "configured"} <= set(by_key["deepgram"])
    assert by_key["deepgram"]["label"] == "Deepgram Nova-3" and by_key["deepgram"]["configured"]
    # An unavailable provider is listed with why and how to fix it.
    assert by_key["whisper"]["configured"] is False
    assert by_key["whisper"]["reason"] == "whisper not found on PATH"
    assert by_key["whisper"]["install_hint"] == "pip install openai-whisper"
    assert by_key["whisper"]["offline"] is True


def test_stt_providers_real_registry_keeps_both_builtins(client):
    keys = {p["key"] for p in client.get("/cutmaster/stt-providers").json()["providers"]}
    assert {"gemini", "deepgram"} <= keys


# ---------------------------------------------------------------------------
# L9-E-009 / E-010  ai_usage
# ---------------------------------------------------------------------------


def test_usage_route_sums_by_agent_and_model_and_run(client):
    from cutmaster_ai.migrations.usage import local_day, record_usage

    now = __import__("time").time()
    rows = [
        {
            "agent": "director",
            "provider": "gemini",
            "model": "flash",
            "tokens_in": 1000,
            "tokens_out": 200,
            "images": 0,
            "ts": now,
        },
        {
            "agent": "shot_tagger",
            "provider": "gemini",
            "model": "flash",
            "tokens_in": 500,
            "tokens_out": 50,
            "images": 20,
            "ts": now,
        },
        {
            "agent": "stt",
            "provider": "deepgram",
            "model": "nova-3",
            "tokens_in": 0,
            "tokens_out": 0,
            "images": 0,
            "ts": now,
            "units": {"est_cost_usd": 0.02},
        },
        {
            "agent": "director",
            "provider": "gemini",
            "model": "flash",
            "tokens_in": 99,
            "tokens_out": 1,
            "images": 0,
            "ts": now - 3 * 86400,
        },
    ]
    for rec in rows:
        record_usage(rec)
    # one row belonging to a run
    from cutmaster_ai.logging_setup import with_run_id

    with with_run_id("abcdef012345"):
        record_usage(
            {
                "agent": "marker",
                "provider": "gemini",
                "model": "flash",
                "tokens_in": 7,
                "tokens_out": 3,
                "ts": now,
            }
        )

    body = client.get("/cutmaster/usage").json()
    assert body["day"] == local_day()
    assert body["today"]["input_tokens"] == 1507 and body["today"]["output_tokens"] == 253
    assert body["today"]["frames"] == 20
    assert body["today"]["cost_estimate"] == pytest.approx(0.02)  # only the priced call counts
    agents = {a["agent"]: a for a in body["by_agent"]}
    assert set(agents) == {"director", "shot_tagger", "stt", "marker"}
    models = {(m["provider"], m["model"]): m for m in body["by_model"]}
    assert models[("gemini", "flash")]["calls"] == 3

    run_body = client.get("/cutmaster/usage?run_id=abcdef012345").json()
    assert run_body["total"]["calls"] == 1 and run_body["total"]["input_tokens"] == 7
    assert run_body["today"]["calls"] == 4  # today's total whatever the filter

    old_day = __import__("time").strftime("%Y-%m-%d", __import__("time").localtime(now - 3 * 86400))
    assert client.get(f"/cutmaster/usage?day={old_day}").json()["total"]["input_tokens"] == 99


def test_usage_by_run_is_one_request_for_the_run_drawer(client):
    from cutmaster_ai.logging_setup import with_run_id
    from cutmaster_ai.migrations.usage import record_usage

    for rid, tin in (("aaaaaaaaaaaa", 10), ("bbbbbbbbbbbb", 20), ("aaaaaaaaaaaa", 5)):
        with with_run_id(rid):
            record_usage(
                {"agent": "director", "provider": "gemini", "model": "m", "tokens_in": tin}
            )
    record_usage(
        {"agent": "director", "provider": "gemini", "model": "m", "tokens_in": 99}
    )  # no run
    runs = client.get("/cutmaster/usage/runs").json()["runs"]
    assert set(runs) == {"aaaaaaaaaaaa", "bbbbbbbbbbbb"}
    assert runs["aaaaaaaaaaaa"]["input_tokens"] == 15 and runs["aaaaaaaaaaaa"]["calls"] == 2


def test_usage_route_with_no_database_is_all_zeros_and_creates_nothing(client, tmp_path):
    body = client.get("/cutmaster/usage").json()
    assert body["today"]["calls"] == 0 and body["by_agent"] == []
    assert body["today"]["cost_estimate"] is None
    assert not (tmp_path / "panel" / "state.db").exists()


def test_usage_route_validates_its_parameters(client):
    assert client.get("/cutmaster/usage?day=yesterday").status_code == 422
    assert client.get("/cutmaster/usage?run_id=../etc").status_code == 422


def test_usage_sink_writes_rows_and_never_raises(tmp_path, monkeypatch):
    import sqlite3

    from cutmaster_ai.migrations.usage import make_usage_sink

    db = tmp_path / "u.db"
    sink = make_usage_sink(str(db), source="mcp")
    sink(
        {
            "agent": "a",
            "provider": "p",
            "model": "m",
            "tokens_in": 4,
            "tokens_out": 2,
            "images": 3,
            "scope": "abcdef012345",
        }
    )
    row = (
        sqlite3.connect(db)
        .execute(
            "select agent, input_tokens, output_tokens, frames, run_id, source, cost_estimate from ai_usage"
        )
        .fetchone()
    )
    assert row == ("a", 4, 2, 3, "abcdef012345", "mcp", None)

    # A database that cannot be opened must not fail the model call.
    bad = make_usage_sink(str(tmp_path / "no" / "such" / "dir" / "\0bad"))
    bad({"agent": "a"})


def test_migrations_apply_0001_then_0002_and_rerun_is_a_noop(tmp_path):
    import sqlite3

    from cutmaster_ai.migrations.runner import apply_migrations

    db = tmp_path / "fresh.db"
    applied = apply_migrations(db)
    assert applied[:2] == ["0001_init.sql", "0002_ai_usage.sql"]
    assert apply_migrations(db) == []
    conn = sqlite3.connect(db)
    assert conn.execute("pragma journal_mode").fetchone()[0] == "wal"
    cols = {r[1] for r in conn.execute("pragma table_info(ai_usage)")}
    assert {
        "ts",
        "day",
        "run_id",
        "agent",
        "provider",
        "model",
        "input_tokens",
        "output_tokens",
        "frames",
        "cost_estimate",
        "source",
    } <= cols
    indexes = {r[1] for r in conn.execute("pragma index_list(ai_usage)")}
    assert {"idx_ai_usage_day", "idx_ai_usage_run_id"} <= indexes


def test_a_database_from_before_0002_upgrades_without_losing_rows(tmp_path):
    import sqlite3

    from cutmaster_ai.migrations import runner

    db = tmp_path / "old.db"
    conn = sqlite3.connect(db)
    conn.executescript(
        (__import__("pathlib").Path(runner.__file__).parent / "0001_init.sql").read_text()
    )
    conn.execute(
        "create table _cutmaster_schema_migrations (name text primary key, applied_at text not null default (datetime('now')))"
    )
    conn.execute("insert into _cutmaster_schema_migrations (name) values ('0001_init.sql')")
    conn.execute("insert into recent_projects (path, name) values ('/p', 'P')")
    conn.commit()
    conn.close()
    assert runner.apply_migrations(db) == ["0002_ai_usage.sql"]
    conn = sqlite3.connect(db)
    assert conn.execute("select name from recent_projects").fetchall() == [("P",)]
    assert conn.execute("select count(*) from ai_usage").fetchone() == (0,)


def test_default_db_path_is_one_helper_honouring_the_env(monkeypatch, tmp_path):
    from cutmaster_ai.http.app import _default_state_db_path
    from cutmaster_ai.migrations import default_db_path

    monkeypatch.setenv("CUTMASTER_PANEL_DB", str(tmp_path / "x.db"))
    assert default_db_path() == _default_state_db_path() == str(tmp_path / "x.db")
    monkeypatch.delenv("CUTMASTER_PANEL_DB")
    assert default_db_path().endswith("/.cutmaster/panel/state.db")


def test_two_processes_write_the_same_database_without_losing_rows(tmp_path):
    """The panel and the MCP server both write ai_usage: WAL and a busy timeout make that safe."""
    import subprocess

    db = tmp_path / "shared.db"
    code = (
        "import sys; from cutmaster_ai.migrations.usage import make_usage_sink\n"
        "sink = make_usage_sink(sys.argv[1], source=sys.argv[2])\n"
        "[sink({'agent': sys.argv[2], 'provider': 'p', 'model': 'm', 'tokens_in': 1}) for _ in range(60)]\n"
    )
    procs = [
        subprocess.Popen([sys.executable, "-c", code, str(db), src], stderr=subprocess.PIPE)
        for src in ("panel", "mcp")
    ]
    for p in procs:
        _, err = p.communicate(timeout=60)
        assert p.returncode == 0, err.decode()
    import sqlite3

    conn = sqlite3.connect(db)
    assert conn.execute("select count(*) from ai_usage").fetchone() == (120,)
    assert dict(conn.execute("select source, count(*) from ai_usage group by source")) == {
        "panel": 60,
        "mcp": 60,
    }


# ---------------------------------------------------------------------------
# L9-E-011  estimate-first confirm
# ---------------------------------------------------------------------------


def _install_estimate(monkeypatch, fn):
    mod = types.ModuleType("cutmaster_ai.cutmaster.core.estimate")
    mod.estimate_for_run = fn
    monkeypatch.setitem(sys.modules, "cutmaster_ai.cutmaster.core.estimate", mod)


_ESTIMATE = {
    "layers": [
        {
            "name": "shot_tags",
            "frames": 60,
            "calls": 3,
            "input_tokens_est": 15000,
            "output_tokens_est": 600,
            "est_cost_usd": 0.004,
        },
        {
            "name": "audio_cues",
            "frames": 0,
            "calls": 0,
            "input_tokens_est": 0,
            "output_tokens_est": 0,
            "est_cost_usd": 0.0,
        },
    ],
    "totals": {},
    "assumptions": ["258 tokens per frame (Gemini docs)"],
}


def test_estimate_route_flattens_the_estimator_and_asks_to_confirm(client, monkeypatch):
    seen = {}

    def estimator(run):
        seen.update(run)
        return _ESTIMATE

    _install_estimate(monkeypatch, estimator)
    r = client.post(
        "/cutmaster/analyze/estimate",
        json={
            "timeline_name": "T1",
            "preset": "vlog",
            "sensory_master_enabled": True,
            "layer_c_enabled": True,
            "layer_audio_enabled": False,
            "video_track": 2,
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body["frames"], body["calls"], body["tokens_estimate"]) == (60, 3, 15600)
    assert body["cost_estimate"] == pytest.approx(0.004)
    assert body["needs_confirm"] is True
    assert body["assumptions"] == ["258 tokens per frame (Gemini docs)"]
    # The estimator sees what a saved run would carry, and nothing was saved or analysed.
    assert (
        seen["timeline_name"] == "T1"
        and seen["layer_c_enabled"] is True
        and seen["video_track"] == 2
    )
    assert state.list_runs() == []


def test_estimate_does_not_ask_when_no_layer_is_on_or_below_the_threshold(client, monkeypatch):
    _install_estimate(monkeypatch, lambda _run: _ESTIMATE)
    off = client.post(
        "/cutmaster/analyze/estimate",
        json={
            "timeline_name": "T1",
            "preset": "vlog",
            "layer_c_enabled": False,
            "layer_audio_enabled": False,
        },
    ).json()
    assert off["needs_confirm"] is False

    monkeypatch.setenv("CUTMASTER_ESTIMATE_CONFIRM_FRAMES", "100")
    small = client.post(
        "/cutmaster/analyze/estimate",
        json={"timeline_name": "T1", "preset": "vlog", "layer_c_enabled": True},
    ).json()
    assert (
        small["frames"] == 60
        and small["needs_confirm"] is False
        and small["confirm_threshold_frames"] == 100
    )


def test_estimate_without_cost_data_is_null_not_zero(client, monkeypatch):
    _install_estimate(
        monkeypatch, lambda _run: {"layers": [{"name": "x", "frames": 5, "calls": 1}], "totals": {}}
    )
    body = client.post(
        "/cutmaster/analyze/estimate",
        json={"timeline_name": "T1", "preset": "vlog", "layer_c_enabled": True},
    ).json()
    assert body["cost_estimate"] is None and body["frames"] == 5


def test_estimate_route_maps_the_real_estimators_totals(client, monkeypatch):
    """The real ``estimate_for_run`` (timeline counts stubbed): the route's flat numbers are the
    estimator's ``totals``, ``tokens_estimate`` is input plus output."""
    from cutmaster_ai.cutmaster.core import estimate as estimate_mod

    monkeypatch.setattr(
        estimate_mod,
        "read_timeline_stats",
        lambda *_a, **_k: {"item_count": 4, "duration_s": 40.0, "audio_seconds": 120.0},
    )
    import cutmaster_ai.resolve as resolve_mod

    monkeypatch.setattr(
        resolve_mod, "_boilerplate", lambda: (MagicMock(), MagicMock(), MagicMock())
    )
    import cutmaster_ai.cutmaster.core.pipeline as pipeline_mod

    monkeypatch.setattr(pipeline_mod, "_find_timeline_by_name", lambda _p, _n: MagicMock())
    r = client.post(
        "/cutmaster/analyze/estimate",
        json={
            "timeline_name": "T1",
            "preset": "vlog",
            "layer_c_enabled": True,
            "layer_audio_enabled": False,
            "stt_provider": "deepgram",
            "audio_tracks": [1, 2],
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    names = {layer["name"]: layer for layer in body["layers"]}
    assert names["shot_tags"]["frames"] > 0 and body["frames"] == sum(
        layer["frames"] for layer in body["layers"]
    )
    assert body["tokens_estimate"] == sum(
        layer["input_tokens_est"] + layer["output_tokens_est"] for layer in body["layers"]
    )
    assert names["stt"]["audio_seconds"] == pytest.approx(120.0)
    assert body["cost_estimate"] is not None and body["needs_confirm"] is True
    assert any("2 tracks are transcribed" in a for a in body["assumptions"])


def test_analyze_passes_tracks_and_stt_choices_to_the_pipeline(client, monkeypatch):
    seen = {}

    async def fake_run_analyze(**kw):
        seen.update(kw)

    monkeypatch.setattr(routes.analyze, "run_analyze", fake_run_analyze)
    r = client.post(
        "/cutmaster/analyze",
        json={
            "timeline_name": "T1",
            "preset": "vlog",
            "audio_tracks": [1, 2],
            "mix_tracks": True,
            "stt_model": "nova-3",
            "stt_language": "de",
        },
    )
    assert r.status_code == 200, r.text
    # the task runs on the app's loop; let it finish before reading what it saw
    import time

    for _ in range(50):
        if seen:
            break
        time.sleep(0.02)
    assert seen["audio_tracks"] == [1, 2] and seen["mix_tracks"] is True
    assert seen["stt_model"] == "nova-3" and seen["stt_language"] == "de"


def test_estimate_unavailable_and_failing_estimator(client, monkeypatch):
    monkeypatch.setitem(sys.modules, "cutmaster_ai.cutmaster.core.estimate", None)
    r = client.post("/cutmaster/analyze/estimate", json={"timeline_name": "T1", "preset": "vlog"})
    assert r.status_code == 501 and r.json()["detail"]["code"] == "ESTIMATE_UNAVAILABLE"

    def broken(_run):
        raise RuntimeError("no timeline")

    _install_estimate(monkeypatch, broken)
    assert (
        client.post(
            "/cutmaster/analyze/estimate", json={"timeline_name": "T1", "preset": "vlog"}
        ).status_code
        == 500
    )


# ---------------------------------------------------------------------------
# L9-E-012  diagnostics
# ---------------------------------------------------------------------------


def test_diagnostics_lists_doctor_stt_and_state_db_with_fix_lines(client, monkeypatch):
    import cutmaster_ai.cutmaster.stt as stt
    from cutmaster_ai import doctor

    monkeypatch.setattr(
        doctor,
        "run_checks",
        lambda: [
            doctor.Check("python", "ok", "3.12"),
            doctor.Check("ffmpeg", "fail", "not found", "brew install ffmpeg"),
            doctor.Check("luac", "info", "not found"),
        ],
    )
    monkeypatch.setattr(
        stt,
        "provider_info",
        lambda: {
            "deepgram": {
                "label": "Deepgram",
                "available": False,
                "reason": "DEEPGRAM_API_KEY not set",
                "install_hint": "Set DEEPGRAM_API_KEY.",
                "offline": False,
            }
        },
    )
    body = client.get("/cutmaster/diagnostics").json()
    rows = {r["name"]: r for r in body["checks"]}
    assert rows["ffmpeg"]["status"] == "fail" and rows["ffmpeg"]["fix"] == "brew install ffmpeg"
    dg = rows["speech-to-text: Deepgram"]
    assert (
        dg["status"] == "warn"
        and dg["detail"] == "DEEPGRAM_API_KEY not set"
        and dg["fix"] == "Set DEEPGRAM_API_KEY."
    )
    assert rows["panel state database"]["status"] == "ok"
    assert body["summary"]["fail"] == 1 and body["summary"]["warn"] == 1


def test_diagnostics_survives_a_crashing_check(client, monkeypatch):
    from cutmaster_ai import doctor

    def boom():
        raise OSError("ps unavailable")

    monkeypatch.setattr(doctor, "run_checks", boom)
    r = client.get("/cutmaster/diagnostics")
    assert r.status_code == 200
    rows = {c["name"]: c for c in r.json()["checks"]}
    assert rows["doctor"]["status"] == "warn" and "ps unavailable" in rows["doctor"]["detail"]


def test_diagnostics_never_returns_a_secret(client, monkeypatch):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "dg-super-secret-value")
    monkeypatch.setenv("GEMINI_API_KEY", "gm-super-secret-value")
    from cutmaster_ai import doctor

    monkeypatch.setattr(doctor, "run_checks", lambda: [])
    text = client.get("/cutmaster/diagnostics").text
    assert "super-secret" not in text


# ---------------------------------------------------------------------------
# L9-E-013  capability flag and tightness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("version", "expected"),
    [("21.2.1.7", False), ("21.0.0b.20", False), ("19.1.3.7", True), ("20.3", True), (None, None)],
)
def test_project_info_reports_whether_the_subtitle_track_is_available(
    client, monkeypatch, version, expected
):
    import cutmaster_ai.resolve as resolve_mod

    fake_resolve = MagicMock()
    fake_resolve.GetVersionString.return_value = version
    project = MagicMock()
    project.GetName.return_value = "P"
    project.GetCurrentTimeline.return_value = None
    project.GetTimelineCount.return_value = 0
    monkeypatch.setattr(resolve_mod, "_boilerplate", lambda: (fake_resolve, project, MagicMock()))
    body = client.get("/cutmaster/project-info").json()
    assert body["project_name"] == "P"
    assert body["capabilities"] == {"subtitle_track": expected}


def _tightener_env(monkeypatch):
    import cutmaster_ai.cutmaster.core.pipeline as pipeline_mod
    import cutmaster_ai.resolve as resolve_mod

    monkeypatch.setattr(
        resolve_mod, "_boilerplate", lambda: (MagicMock(), MagicMock(), MagicMock())
    )
    monkeypatch.setattr(pipeline_mod, "_find_timeline_by_name", lambda _p, _n: MagicMock())
    monkeypatch.setattr(
        routes.build,
        "read_items_on_track",
        lambda _tl, track_index=1: [
            {"item_index": 0, "source_name": "t.mov", "start_s": 0.0, "end_s": 4.0}
        ],
    )
    monkeypatch.setattr(routes.build, "resolve_segments", lambda _tl, _segs, **_kw: [])


def test_tightener_accepts_tightness_and_keeps_the_presets_other_defaults(client, monkeypatch):
    from cutmaster_ai.cutmaster.data.presets import get_preset

    run = _make_run()
    _tightener_env(monkeypatch)
    captured = {}
    real_scrub = routes.build.scrub

    def spy(words, params):
        captured["params"] = params
        return real_scrub(words, params)

    monkeypatch.setattr(routes.build, "scrub", spy)
    defaults = get_preset("tightener").scrub_defaults

    # An old-style request (no scrub_params) still builds, with the preset's own defaults.
    r = client.post(
        "/cutmaster/build-plan",
        json={"run_id": run["run_id"], "preset": "tightener", "user_settings": {}},
    )
    assert r.status_code == 200, r.text
    assert captured["params"].dead_air_threshold_s == defaults["dead_air_threshold_s"]

    # The Configure screen's lone `tightness` choice does not reset the rest of the preset.
    r = client.post(
        "/cutmaster/build-plan",
        json={
            "run_id": run["run_id"],
            "preset": "tightener",
            "user_settings": {"scrub_params": {"tightness": "tight"}},
        },
    )
    assert r.status_code == 200, r.text
    assert captured["params"].dead_air_threshold_s == defaults["dead_air_threshold_s"]
    if hasattr(captured["params"], "tightness"):  # L8-E-009 adds the field to ScrubParams
        assert captured["params"].tightness == "tight"

    # A field the client did set still wins.
    r = client.post(
        "/cutmaster/build-plan",
        json={
            "run_id": run["run_id"],
            "preset": "tightener",
            "user_settings": {"scrub_params": {"remove_fillers": False}},
        },
    )
    assert r.status_code == 200
    assert captured["params"].remove_fillers is False
    assert captured["params"].dead_air_threshold_s == defaults["dead_air_threshold_s"]


def test_tightener_build_stores_the_pause_evidence_on_the_plan(client, monkeypatch):
    """plan_tighten's records, unverified and skipped lists reach the plan (L8-E-006, E-009)."""
    run = _make_run()
    run["transcript"] = [
        {"word": "Hello", "start_time": 0.0, "end_time": 0.4, "speaker_id": "S1"},
        {"word": "world.", "start_time": 0.4, "end_time": 1.0, "speaker_id": "S1"},
        {"word": "Second", "start_time": 3.0, "end_time": 3.4, "speaker_id": "S1"},
        {"word": "take.", "start_time": 3.4, "end_time": 3.8, "speaker_id": "S1"},
    ]
    state.save(run)
    _tightener_env(monkeypatch)
    r = client.post(
        "/cutmaster/build-plan",
        json={"run_id": run["run_id"], "preset": "tightener", "user_settings": {}},
    )
    assert r.status_code == 200, r.text
    plan = r.json()
    pauses = [c for c in plan["cut_records"] if c["kind"] == "pause"]
    assert pauses and pauses[0]["span"][0] < 1.1 and pauses[0]["span"][1] > 2.9
    assert {c["evidence"]["stage"] for c in plan["cut_records"]} == {"tighten"}
    stored = state.load(run["run_id"])["plan"]
    assert stored["cut_records"] == plan["cut_records"]
    # A rebuild replaces this stage's records instead of doubling them.
    again = client.post(
        "/cutmaster/build-plan",
        json={"run_id": run["run_id"], "preset": "tightener", "user_settings": {}},
    ).json()
    assert len(again["cut_records"]) == len(plan["cut_records"])


def test_tightener_records_reach_the_run_record_the_report_reads(client, monkeypatch):
    """One path for the tightener's records: ``cuts.set_stage_records`` on the run, saved with
    the plan, so ``GET /plan-report`` (which reads the run) lists the pauses it removed."""
    run = _make_run()
    run["transcript"] = [
        {"word": "Hello", "start_time": 0.0, "end_time": 0.4, "speaker_id": "S1"},
        {"word": "world.", "start_time": 0.4, "end_time": 1.0, "speaker_id": "S1"},
        {"word": "Second", "start_time": 3.0, "end_time": 3.4, "speaker_id": "S1"},
        {"word": "take.", "start_time": 3.4, "end_time": 3.8, "speaker_id": "S1"},
    ]
    state.save(run)
    _tightener_env(monkeypatch)
    plan = _post_build(client, run, preset="tightener")
    stored = state.load(run["run_id"])
    assert stored["cut_records"] == plan["cut_records"]
    assert [r for r in stored["cut_records"] if r["kind"] == "pause"]
    for rec in stored["cut_records"]:
        cuts_mod.CutRecord.from_dict(rec)  # the typed shape ``core/report.py`` reads
    report = client.get(f"/cutmaster/plan-report/{run['run_id']}", params={"format": "json"})
    assert report.status_code == 200, report.text
    changes = report.json()["sections"]["what_changes"]
    assert any(row["kind"] == "pause" for row in changes), changes
