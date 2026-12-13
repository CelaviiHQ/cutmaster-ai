"""Route tests for Phase 4: /presets, /detect-preset, /analyze-themes, /build-plan.

The LLM layer is mocked via monkeypatching the route module imports so we
don't call real Gemini and don't need Resolve.
"""

from unittest.mock import MagicMock

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from _panel_client import make_client  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from cutmaster_ai.cutmaster.analysis.auto_detect import PresetRecommendation  # noqa: E402
from cutmaster_ai.cutmaster.analysis.marker_agent import (  # noqa: E402
    MarkerPlan,
    MarkerSuggestion,
)
from cutmaster_ai.cutmaster.analysis.themes import (  # noqa: E402
    Chapter,
    HookCandidate,
    StoryAnalysis,
)
from cutmaster_ai.cutmaster.core import state  # noqa: E402
from cutmaster_ai.cutmaster.core.director import CutSegment, DirectorPlan  # noqa: E402
from cutmaster_ai.cutmaster.resolve_ops.segments import ResolvedCutSegment  # noqa: E402
from cutmaster_ai.http.routes import cutmaster as routes  # noqa: E402


@pytest.fixture(autouse=True)
def isolated_state(tmp_path, monkeypatch):
    monkeypatch.setattr(state, "RUN_ROOT", tmp_path / "runs")
    monkeypatch.setattr(state, "EXTRACT_ROOT", tmp_path / "audio")
    state._QUEUES.clear()
    yield
    state._QUEUES.clear()


@pytest.fixture
def scrubbed_run():
    """A run record with a scrubbed transcript already populated."""
    run = state.new_run("Timeline 1", preset="auto")
    run["status"] = "done"
    run["scrubbed"] = [
        {"word": "Hello", "start_time": 0.0, "end_time": 0.5, "speaker_id": "S1"},
        {"word": "world.", "start_time": 0.5, "end_time": 0.95, "speaker_id": "S1"},
        {"word": "Look", "start_time": 1.2, "end_time": 1.45, "speaker_id": "S1"},
        {"word": "at", "start_time": 1.45, "end_time": 1.55, "speaker_id": "S1"},
        {"word": "this.", "start_time": 1.55, "end_time": 2.0, "speaker_id": "S1"},
    ]
    state.save(run)
    return run


@pytest.fixture
def client() -> TestClient:
    return make_client()


def test_list_presets(client: TestClient):
    r = client.get("/cutmaster/presets")
    assert r.status_code == 200
    keys = [p["key"] for p in r.json()["presets"]]
    assert {
        "vlog",
        "product_demo",
        "wedding",
        "interview",
        "tutorial",
        "podcast",
        "reaction",
    } <= set(keys)


def test_list_formats(client: TestClient):
    r = client.get("/cutmaster/formats")
    assert r.status_code == 200
    keys = [f["key"] for f in r.json()["formats"]]
    assert keys == ["horizontal", "vertical_short", "square"]
    # Shape check for the Configure screen's length-clamp logic.
    for f in r.json()["formats"]:
        assert "width" in f and "height" in f
        assert "safe_zones" in f


def test_build_plan_accepts_and_persists_v2_10_format_fields(
    client,
    monkeypatch,
    scrubbed_run,
):
    """v2-10 adds `format` / `captions_enabled` / `safe_zones_enabled` to
    UserSettings. The route must accept them, validate `format` as a
    Literal, and round-trip them through persisted state."""
    plan = DirectorPlan(
        hook_index=0,
        selected_clips=[CutSegment(start_s=0.0, end_s=0.95, reason="hook")],
        reasoning="ok",
    )
    monkeypatch.setattr(routes.build, "build_cut_plan", lambda *_a, **_k: plan)
    monkeypatch.setattr(routes.build, "suggest_markers", lambda *_a, **_k: MarkerPlan(markers=[]))

    fake_tl = MagicMock()
    fake_tl.GetSetting.return_value = "24"

    def fake_boilerplate():
        return MagicMock(), MagicMock(), MagicMock()

    import cutmaster_ai.cutmaster.core.pipeline as pipeline_mod
    import cutmaster_ai.resolve as resolve_mod

    monkeypatch.setattr(resolve_mod, "_boilerplate", fake_boilerplate)
    monkeypatch.setattr(pipeline_mod, "_find_timeline_by_name", lambda _p, _n: fake_tl)
    monkeypatch.setattr(routes.build, "resolve_segments", lambda _tl, _segs, **_kw: [])

    r = client.post(
        "/cutmaster/build-plan",
        json={
            "run_id": scrubbed_run["run_id"],
            "preset": "vlog",
            "user_settings": {
                "target_length_s": 60,
                "themes": [],
                "format": "vertical_short",
                "captions_enabled": True,
                "safe_zones_enabled": True,
            },
        },
    )
    assert r.status_code == 200, r.text

    persisted = state.load(scrubbed_run["run_id"])
    saved = persisted["plan"]["user_settings"]
    assert saved["format"] == "vertical_short"
    assert saved["captions_enabled"] is True
    assert saved["safe_zones_enabled"] is True


def test_humanise_validator_warning_low_confidence_hook():
    """When the offending segment IS the hook (matches plan.hook_index),
    the warning gets the hook-specific framing + Configure-jump action."""
    from cutmaster_ai.http.routes.cutmaster.build import _humanise_validator_warning

    raw = (
        "segment[2]: starts on low-confidence word 'This' "
        "(conf 0.56 < 0.60). Move the start to the next "
        "crisply-transcribed word boundary."
    )
    # Director picked segment 2 (0-based) as the hook → hook framing wins.
    out = _humanise_validator_warning(raw, hook_index=2)
    assert out["kind"] == "low_confidence_hook"
    # 1-based segment index for vlogger sanity (raw uses 0-based).
    assert "segment 3" in out["detail"].lower()
    assert "“This”" in out["detail"]
    assert "hook" in out["detail"].lower()
    # No "conf 0.56" or "< 0.60" jargon should leak.
    assert "0.56" not in out["detail"]
    assert "0.60" not in out["detail"]
    assert out["action"]["kind"] == "configure_hook"


def test_humanise_validator_warning_low_confidence_start_not_hook():
    """Non-hook segments with fuzzy boundaries get the neutral
    "A segment starts mid-word" copy + Regenerate action — not the
    misleading "Your hook starts mid-word" + Configure-hook button."""
    from cutmaster_ai.http.routes.cutmaster.build import _humanise_validator_warning

    raw = (
        "segment[8]: starts on low-confidence word 'So' "
        "(conf 0.55 < 0.60). Move the start to the next "
        "crisply-transcribed word boundary."
    )
    # Director picked segment 0 as the hook; segment 8 is a body segment.
    out = _humanise_validator_warning(raw, hook_index=0)
    assert out["kind"] == "low_confidence_start"
    assert "Segment 9" in out["detail"]  # 0-based 8 → 1-based 9
    assert "“So”" in out["detail"]
    # Critical: must NOT call this "your hook" — it isn't.
    assert "hook" not in out["title"].lower()
    assert "hook" not in out["detail"].lower()
    # Action degrades to Regenerate (no segment-specific edit available
    # from Configure for body segments).
    assert out["action"]["kind"] == "regenerate"


def test_humanise_validator_warning_low_confidence_start_no_hook_index():
    """When hook_index is unknown (None), default to the neutral
    non-hook framing rather than guessing — better to undersell than
    mislabel a body segment as the hook."""
    from cutmaster_ai.http.routes.cutmaster.build import _humanise_validator_warning

    raw = "segment[2]: starts on low-confidence word 'This' (conf 0.56 < 0.60)."
    out = _humanise_validator_warning(raw)  # no hook_index supplied
    assert out["kind"] == "low_confidence_start"
    assert out["action"]["kind"] == "regenerate"


def test_humanise_validator_warning_low_coverage():
    from cutmaster_ai.http.routes.cutmaster.build import _humanise_validator_warning

    raw = (
        "per-clip coverage: touched 7/11 units (64%, threshold 70%). "
        "Add segments from clip_index [1, 2, 6, 9]."
    )
    out = _humanise_validator_warning(raw)
    assert out["kind"] == "low_coverage"
    # "4 of your clips were left out" — the count is what matters.
    assert "4" in out["title"]
    assert "left out" in out["title"]
    # No "threshold 70%" or "clip_index [1, 2, 6, 9]" jargon.
    assert "threshold" not in out["detail"].lower()
    assert "clip_index" not in out["detail"]
    assert out["action"]["kind"] == "regenerate"


def test_humanise_validator_warning_unknown_falls_through():
    from cutmaster_ai.http.routes.cutmaster.build import _humanise_validator_warning

    raw = "some validator string the regex doesn't recognise yet"
    out = _humanise_validator_warning(raw)
    assert out["kind"] == "other"
    # Unknown shapes still surface the original string so the editor
    # never sees an empty alert when the validator adds a new check.
    assert raw in out["detail"]
    assert "action" not in out


def test_plan_warnings_dedupes_and_returns_structured_records():
    from cutmaster_ai.http.routes.cutmaster.build import _plan_warnings

    class _Plan:
        pass

    p = _Plan()
    # hook_index=1 (0-based) so segment[1]'s low-confidence-start gets
    # the hook framing — Director marked it as the hook.
    p.hook_index = 1
    object.__setattr__(
        p,
        "_validation_errors",
        [
            "per-clip coverage: touched 7/11 units (64%, threshold 70%).",
            "per-clip coverage: touched 7/11 units (64%, threshold 70%).",  # duplicate
            "segment[1]: starts on low-confidence word 'Yo' (conf 0.5 < 0.6).",
        ],
    )
    out = _plan_warnings(p)
    assert len(out) == 2
    kinds = [w["kind"] for w in out]
    assert kinds == ["low_coverage", "low_confidence_hook"]


def test_build_plan_400_from_validation_does_not_leave_stuck_started_event(
    client,
    scrubbed_run,
):
    """When the editor presses browser-back and rebuilds with stale
    settings, an incompatible preset+mode combo 400s. The build_director
    started emit must not fire before validation, otherwise run.events
    accumulates a stuck `started` with no terminal partner and the
    Building-plan poller renders perpetual "in progress…"."""
    r = client.post(
        "/cutmaster/build-plan",
        json={
            "run_id": scrubbed_run["run_id"],
            "preset": "vlog",
            "user_settings": {
                "target_length_s": 60,
                "themes": [],
                # rough_cut + reorder_allowed=False is an explicit 400
                # in the route — uses the same validation gate that
                # browser-back-with-stale-settings hits in real life.
                "timeline_mode": "rough_cut",
                "reorder_allowed": False,
            },
        },
    )
    assert r.status_code == 400, r.text

    events = state.load(scrubbed_run["run_id"]).get("events", [])
    build_events = [e for e in events if str(e.get("stage", "")).startswith("build_")]
    # Zero build_* events because validation failed before any work
    # could legitimately start. A panel poller seeing this run will
    # render the stage rows as pending, not stuck.
    assert build_events == [], (
        f"validation 400 should emit nothing, got {[e.get('stage') for e in build_events]}"
    )


def test_build_plan_emits_per_stage_progress_events(
    client,
    monkeypatch,
    scrubbed_run,
):
    """The Building-plan UI polls /state/{run_id} for build_director /
    build_marker / build_frames events. The route must emit started +
    complete for each so the panel can render dynamic stage rows
    instead of three perpetually-spinning placeholders."""
    plan = DirectorPlan(
        hook_index=0,
        selected_clips=[CutSegment(start_s=0.0, end_s=0.95, reason="hook")],
        reasoning="ok",
    )
    # Stash retry residue on the plan so the emit's data payload should
    # carry attempts=3 + validation_errors=2 — the editor needs to see
    # when the validator burned its budget instead of converging.
    object.__setattr__(plan, "_attempt_history", [{"attempt": i, "errors": []} for i in (1, 2)])
    object.__setattr__(plan, "_validation_errors", ["err1", "err2"])

    monkeypatch.setattr(routes.build, "build_cut_plan", lambda *_a, **_k: plan)
    monkeypatch.setattr(
        routes.build,
        "suggest_markers",
        lambda *_a, **_k: MarkerPlan(markers=[]),
    )

    fake_tl = MagicMock()
    fake_tl.GetSetting.return_value = "24"

    def fake_boilerplate():
        return MagicMock(), MagicMock(), MagicMock()

    import cutmaster_ai.cutmaster.core.pipeline as pipeline_mod
    import cutmaster_ai.resolve as resolve_mod

    monkeypatch.setattr(resolve_mod, "_boilerplate", fake_boilerplate)
    monkeypatch.setattr(pipeline_mod, "_find_timeline_by_name", lambda _p, _n: fake_tl)
    monkeypatch.setattr(routes.build, "resolve_segments", lambda _tl, _segs, **_kw: [])

    r = client.post(
        "/cutmaster/build-plan",
        json={
            "run_id": scrubbed_run["run_id"],
            "preset": "vlog",
            "user_settings": {"target_length_s": 60, "themes": []},
        },
    )
    assert r.status_code == 200, r.text

    events = state.load(scrubbed_run["run_id"]).get("events", [])
    by_stage: dict[str, list[dict]] = {}
    for e in events:
        stage = e.get("stage", "")
        if stage.startswith("build_"):
            by_stage.setdefault(stage, []).append(e)

    # Each of the three stages emits started + complete (in order).
    for stage in ("build_director", "build_marker", "build_frames"):
        statuses = [e.get("status") for e in by_stage.get(stage, [])]
        assert statuses == ["started", "complete"], (
            f"{stage} should emit started → complete, got {statuses}"
        )

    # Director's complete event surfaces retry telemetry — without it the
    # UI can't distinguish "happy path" from "validator-loop runaway".
    director_complete = by_stage["build_director"][-1]
    data = director_complete.get("data") or {}
    assert data.get("attempts") == 3  # 2 prior history entries + 1 final
    assert data.get("validation_errors") == 2
    # Plus the human-readable message the row renders verbatim.
    assert "3 attempt" in director_complete["message"]
    assert "2 unresolved issue" in director_complete["message"]


def test_build_plan_assembled_mode_uses_assembled_director(
    client,
    monkeypatch,
    scrubbed_run,
):
    """When timeline_mode='assembled', the route should call
    build_assembled_cut_plan (not the v1 Director), feed it items from
    read_items_on_track, and expand the result into normal CutSegments
    before the Marker / resolver run."""
    from cutmaster_ai.cutmaster.core.director import (
        AssembledDirectorPlan,
        AssembledItemSelection,
        WordSpan,
    )

    call_log: dict[str, object] = {}

    def fake_build_assembled(takes, preset, settings, resolved=None):
        call_log["takes"] = takes
        call_log["settings"] = settings
        return AssembledDirectorPlan(
            hook_index=0,
            selections=[
                AssembledItemSelection(
                    item_index=0,
                    kept_word_spans=[WordSpan(a=0, b=1)],
                )
            ],
            reasoning="hook",
        )

    def forbidden_build_cut_plan(*_a, **_k):
        raise AssertionError("v1 Director should not run in assembled mode")

    monkeypatch.setattr(routes.build, "build_assembled_cut_plan", fake_build_assembled)
    monkeypatch.setattr(routes.build, "build_cut_plan", forbidden_build_cut_plan)
    monkeypatch.setattr(routes.build, "suggest_markers", lambda *_a, **_k: MarkerPlan(markers=[]))

    # Stub items on the timeline: one take covering [0, 2) s.
    fake_items = [
        {
            "item_index": 0,
            "source_name": "take1.mov",
            "start_s": 0.0,
            "end_s": 2.0,
        }
    ]
    monkeypatch.setattr(routes.build, "read_items_on_track", lambda _tl, track_index=1: fake_items)

    fake_tl = MagicMock()
    fake_tl.GetSetting.return_value = "24"

    def fake_boilerplate():
        return MagicMock(), MagicMock(), MagicMock()

    import cutmaster_ai.cutmaster.core.pipeline as pipeline_mod
    import cutmaster_ai.resolve as resolve_mod

    monkeypatch.setattr(resolve_mod, "_boilerplate", fake_boilerplate)
    monkeypatch.setattr(pipeline_mod, "_find_timeline_by_name", lambda _p, _n: fake_tl)
    # Resolver receives the expanded segments — stub it to a known value.
    resolved_stub = [
        ResolvedCutSegment(
            start_s=0.0,
            end_s=0.95,
            reason="take 0",
            source_item_id="UID1",
            source_item_name="take1.mov",
            source_in_frame=0,
            source_out_frame=23,
            timeline_start_frame=0,
            timeline_end_frame=23,
            speed=1.0,
            speed_ramped=False,
            warnings=[],
        ),
    ]
    monkeypatch.setattr(routes.build, "resolve_segments", lambda _tl, _segs, **_kw: resolved_stub)

    r = client.post(
        "/cutmaster/build-plan",
        json={
            "run_id": scrubbed_run["run_id"],
            "preset": "vlog",
            "user_settings": {
                "target_length_s": None,
                "themes": [],
                "timeline_mode": "assembled",
                "reorder_allowed": True,
            },
        },
    )
    assert r.status_code == 200, r.text

    # The assembled Director received a take payload shaped from the scrubbed
    # transcript — words falling inside item 0's range are its transcript.
    assert "takes" in call_log
    take = call_log["takes"][0]
    assert take["item_index"] == 0
    assert take["source_name"] == "take1.mov"
    assert len(take["transcript"]) > 0
    # Settings round-trip carries the mode.
    assert call_log["settings"]["timeline_mode"] == "assembled"

    persisted = state.load(scrubbed_run["run_id"])
    saved = persisted["plan"]["user_settings"]
    assert saved["timeline_mode"] == "assembled"
    assert saved["reorder_allowed"] is True
    # The expanded plan was persisted as a normal DirectorPlan shape.
    assert len(persisted["plan"]["director"]["selected_clips"]) == 1


def test_build_plan_assembled_uses_raw_transcript_when_takes_already_scrubbed(
    client,
    monkeypatch,
    scrubbed_run,
):
    """When takes_already_scrubbed=true, build-plan must feed the raw
    transcript (not the scrubbed one) into the assembled Director."""
    from cutmaster_ai.cutmaster.core.director import (
        AssembledDirectorPlan,
        AssembledItemSelection,
        WordSpan,
    )

    # Seed run with a raw transcript that differs from scrubbed.
    run = state.load(scrubbed_run["run_id"])
    run["transcript"] = [
        {"word": "umm", "start_time": 0.0, "end_time": 0.3, "speaker_id": "S1"},
        {"word": "hello", "start_time": 0.3, "end_time": 0.7, "speaker_id": "S1"},
    ]
    state.save(run)

    seen_takes: dict[str, object] = {}

    def fake_build_assembled(takes, preset, settings, resolved=None):
        seen_takes["takes"] = takes
        return AssembledDirectorPlan(
            hook_index=0,
            selections=[
                AssembledItemSelection(
                    item_index=0,
                    kept_word_spans=[WordSpan(a=0, b=0)],
                )
            ],
            reasoning="",
        )

    monkeypatch.setattr(routes.build, "build_assembled_cut_plan", fake_build_assembled)
    monkeypatch.setattr(
        routes.build, "build_cut_plan", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError())
    )
    monkeypatch.setattr(routes.build, "suggest_markers", lambda *_a, **_k: MarkerPlan(markers=[]))
    monkeypatch.setattr(
        routes.build,
        "read_items_on_track",
        lambda _tl, track_index=1: [
            {"item_index": 0, "source_name": "t.mov", "start_s": 0.0, "end_s": 1.0},
        ],
    )
    monkeypatch.setattr(routes.build, "resolve_segments", lambda _tl, _segs, **_kw: [])

    fake_tl = MagicMock()
    fake_tl.GetSetting.return_value = "24"

    import cutmaster_ai.cutmaster.core.pipeline as pipeline_mod
    import cutmaster_ai.resolve as resolve_mod

    monkeypatch.setattr(
        resolve_mod, "_boilerplate", lambda: (MagicMock(), MagicMock(), MagicMock())
    )
    monkeypatch.setattr(pipeline_mod, "_find_timeline_by_name", lambda _p, _n: fake_tl)

    r = client.post(
        "/cutmaster/build-plan",
        json={
            "run_id": scrubbed_run["run_id"],
            "preset": "vlog",
            "user_settings": {
                "timeline_mode": "assembled",
                "takes_already_scrubbed": True,
            },
        },
    )
    assert r.status_code == 200, r.text

    # The take's transcript should include the filler 'umm' (raw) — proof
    # we consumed run["transcript"] not run["scrubbed"].
    take_words = [t["word"] for t in seen_takes["takes"][0]["transcript"]]
    assert "umm" in take_words


def test_build_plan_clip_hunter_stores_candidates_and_skips_director(
    client,
    monkeypatch,
    scrubbed_run,
):
    """When preset='clip_hunter', /build-plan must call the Clip Hunter
    Director (NOT the v1 or assembled Director), persist all candidates
    with their resolved_segments, default selected_index to 0, and skip
    the Marker LLM entirely."""
    from cutmaster_ai.cutmaster.core.director import ClipCandidate, ClipHunterPlan

    def fake_hunter(transcript, preset, settings, target, num, resolved=None):
        return ClipHunterPlan(
            candidates=[
                ClipCandidate(
                    start_s=0.0,
                    end_s=0.95,
                    engagement_score=0.9,
                    quote="Hello world",
                    suggested_caption="Say hi.",
                    reasoning="opener",
                ),
                ClipCandidate(
                    start_s=1.2,
                    end_s=2.0,
                    engagement_score=0.7,
                    quote="Look at this.",
                    suggested_caption="Check it out.",
                    reasoning="pointer",
                ),
            ],
            reasoning="Two punchy lines",
        )

    def forbidden_director(*_a, **_k):
        raise AssertionError("clip_hunter path must NOT call the v1 Director")

    def forbidden_assembled(*_a, **_k):
        raise AssertionError("clip_hunter path must NOT call the assembled Director")

    def forbidden_marker(*_a, **_k):
        raise AssertionError("clip_hunter path must NOT call the Marker agent")

    monkeypatch.setattr(routes.build, "build_clip_hunter_plan", fake_hunter)
    monkeypatch.setattr(routes.build, "build_cut_plan", forbidden_director)
    monkeypatch.setattr(routes.build, "build_assembled_cut_plan", forbidden_assembled)
    monkeypatch.setattr(routes.build, "suggest_markers", forbidden_marker)

    fake_tl = MagicMock()
    fake_tl.GetSetting.return_value = "24"

    import cutmaster_ai.cutmaster.core.pipeline as pipeline_mod
    import cutmaster_ai.resolve as resolve_mod

    monkeypatch.setattr(
        resolve_mod, "_boilerplate", lambda: (MagicMock(), MagicMock(), MagicMock())
    )
    monkeypatch.setattr(pipeline_mod, "_find_timeline_by_name", lambda _p, _n: fake_tl)

    # Distinguish per-candidate resolver output by tagging the source item.
    def fake_resolver(_tl, segs, **_kw):
        # Each call returns a single resolved segment carrying the segment's
        # start_s so the test can assert the mapping.
        return [
            ResolvedCutSegment(
                start_s=float(s.start_s),
                end_s=float(s.end_s),
                reason=s.reason,
                source_item_id=f"UID_{s.start_s}",
                source_item_name="take.mov",
                source_in_frame=0,
                source_out_frame=10,
                timeline_start_frame=0,
                timeline_end_frame=10,
                speed=1.0,
                speed_ramped=False,
                warnings=[],
            )
            for s in segs
        ]

    monkeypatch.setattr(routes.build, "resolve_segments", fake_resolver)

    r = client.post(
        "/cutmaster/build-plan",
        json={
            "run_id": scrubbed_run["run_id"],
            "preset": "clip_hunter",
            # Short-source guard requires source_s >= num * target * 0.6.
            # Fixture scrubbed_run spans ~2s, so target_length_s=1 with 2
            # clips fits (needs ≥1.2s).
            "user_settings": {"target_length_s": 1, "num_clips": 2},
        },
    )
    assert r.status_code == 200, r.text

    persisted = state.load(scrubbed_run["run_id"])
    ch = persisted["plan"]["clip_hunter"]
    assert len(ch["candidates"]) == 2
    assert ch["selected_index"] == 0
    assert ch["target_clip_length_s"] == 1
    assert ch["num_clips"] == 2
    # Each candidate carries its resolved_segments slice (for /execute).
    assert len(ch["candidates"][0]["resolved_segments"]) == 1
    assert len(ch["candidates"][1]["resolved_segments"]) == 1
    # Top-level resolved_segments defaults to candidate 0.
    assert persisted["plan"]["resolved_segments"][0]["source_item_id"] == "UID_0.0"


def test_build_plan_clip_hunter_rejects_sources_past_60min(
    client,
    monkeypatch,
    scrubbed_run,
):
    """Proposal §4.7: Clip Hunter hard-caps source duration at 60 min for v2."""
    run = state.load(scrubbed_run["run_id"])
    run["scrubbed"] = [
        {
            "word": "endless",
            "start_time": 0.0,
            "end_time": 60 * 60 + 1.0,
            "speaker_id": "S1",
        }
    ]
    state.save(run)

    r = client.post(
        "/cutmaster/build-plan",
        json={
            "run_id": scrubbed_run["run_id"],
            "preset": "clip_hunter",
            "user_settings": {"num_clips": 3},
        },
    )
    assert r.status_code == 400
    assert "60 min" in r.text


def test_execute_clip_hunter_swaps_resolved_segments_to_selected_candidate(
    client,
    monkeypatch,
    scrubbed_run,
):
    """POST /execute with candidate_index must swap the plan's
    resolved_segments to that candidate's slice before execute_plan runs,
    and name the new timeline ``<source>_AI_Clip_N``."""
    # Seed a persisted clip_hunter plan by hand (skip the build step).
    run = state.load(scrubbed_run["run_id"])
    cand0_segs = [
        {
            "start_s": 0.0,
            "end_s": 10.0,
            "reason": "hook",
            "source_item_id": "UID_0",
            "source_item_name": "t.mov",
            "source_in_frame": 0,
            "source_out_frame": 240,
            "timeline_start_frame": 0,
            "timeline_end_frame": 240,
            "speed": 1.0,
            "speed_ramped": False,
            "part_index": 0,
            "part_total": 1,
            "warnings": [],
        }
    ]
    cand1_segs = [
        {
            "start_s": 60.0,
            "end_s": 70.0,
            "reason": "second",
            "source_item_id": "UID_1",
            "source_item_name": "t.mov",
            "source_in_frame": 1440,
            "source_out_frame": 1680,
            "timeline_start_frame": 1440,
            "timeline_end_frame": 1680,
            "speed": 1.0,
            "speed_ramped": False,
            "part_index": 0,
            "part_total": 1,
            "warnings": [],
        }
    ]
    run["plan"] = {
        "preset": "clip_hunter",
        "user_settings": {"num_clips": 2, "target_length_s": 10},
        "director": {"hook_index": 0, "selected_clips": [], "reasoning": ""},
        "markers": {"markers": []},
        "resolved_segments": cand0_segs,
        "clip_hunter": {
            "candidates": [
                {
                    "start_s": 0.0,
                    "end_s": 10.0,
                    "quote": "a",
                    "engagement_score": 0.9,
                    "suggested_caption": "",
                    "reasoning": "",
                    "resolved_segments": cand0_segs,
                },
                {
                    "start_s": 60.0,
                    "end_s": 70.0,
                    "quote": "b",
                    "engagement_score": 0.7,
                    "suggested_caption": "",
                    "reasoning": "",
                    "resolved_segments": cand1_segs,
                },
            ],
            "selected_index": 0,
            "target_clip_length_s": 10,
            "num_clips": 2,
            "duration_warning": None,
            "source_duration_s": 120.0,
        },
    }
    state.save(run)

    captured: dict = {}

    def fake_execute_plan(
        run_arg, name_suffix="_AI_Cut", custom_name=None, cancel_check=None, **_kw
    ):
        captured["resolved_segments"] = run_arg["plan"]["resolved_segments"]
        captured["name_suffix"] = name_suffix
        return {
            "new_timeline_name": f"{run_arg['timeline_name']}{name_suffix}",
            "appended": 1,
            "append_errors": [],
            "markers_added": 0,
            "markers_skipped": [],
            "snapshot_path": "/tmp/snap.drp",
            "snapshot_size_kb": 1.0,
        }

    monkeypatch.setattr(routes.execute, "execute_plan", fake_execute_plan)

    # Pick candidate index 1.
    r = client.post(
        "/cutmaster/execute",
        json={"run_id": scrubbed_run["run_id"], "candidate_index": 1},
    )
    assert r.status_code == 200, r.text
    # Execute saw cand1's segments, not cand0's.
    assert captured["resolved_segments"][0]["source_item_id"] == "UID_1"
    assert captured["name_suffix"] == "_AI_Clip_2"


def test_execute_clip_hunter_rejects_out_of_range_candidate(
    client,
    monkeypatch,
    scrubbed_run,
):
    run = state.load(scrubbed_run["run_id"])
    run["plan"] = {
        "preset": "clip_hunter",
        "user_settings": {},
        "director": {"hook_index": 0, "selected_clips": [], "reasoning": ""},
        "markers": {"markers": []},
        "resolved_segments": [],
        "clip_hunter": {
            "candidates": [
                {
                    "start_s": 0.0,
                    "end_s": 10.0,
                    "quote": "",
                    "engagement_score": 0.8,
                    "suggested_caption": "",
                    "reasoning": "",
                    "resolved_segments": [],
                }
            ],
            "selected_index": 0,
            "target_clip_length_s": 10,
            "num_clips": 1,
            "duration_warning": None,
            "source_duration_s": 60.0,
        },
    }
    state.save(run)

    r = client.post(
        "/cutmaster/execute",
        json={"run_id": scrubbed_run["run_id"], "candidate_index": 5},
    )
    assert r.status_code == 400
    assert "out of range" in r.text


def test_build_plan_tightener_skips_director_and_returns_stats(
    client,
    monkeypatch,
    scrubbed_run,
):
    """When preset='tightener', /build-plan must NOT call the Director or
    Marker LLMs and must return a `tightener` summary block with
    kept/original/percent-tighter counts."""
    run = state.load(scrubbed_run["run_id"])
    # Raw transcript with a scrubbable filler and a gap.
    run["transcript"] = [
        {"word": "Hello", "start_time": 0.0, "end_time": 0.4, "speaker_id": "S1"},
        {"word": "um", "start_time": 0.4, "end_time": 0.6, "speaker_id": "S1"},
        {"word": "world.", "start_time": 0.6, "end_time": 1.0, "speaker_id": "S1"},
        {"word": "Second", "start_time": 3.0, "end_time": 3.4, "speaker_id": "S1"},
        {"word": "take.", "start_time": 3.4, "end_time": 3.8, "speaker_id": "S1"},
    ]
    state.save(run)

    def forbidden_director(*_a, **_k):
        raise AssertionError("tightener path must NOT call the Director")

    def forbidden_assembled(*_a, **_k):
        raise AssertionError("tightener path must NOT call the assembled Director")

    def forbidden_marker(*_a, **_k):
        raise AssertionError("tightener path must NOT call the Marker agent")

    monkeypatch.setattr(routes.build, "build_cut_plan", forbidden_director)
    monkeypatch.setattr(routes.build, "build_assembled_cut_plan", forbidden_assembled)
    monkeypatch.setattr(routes.build, "suggest_markers", forbidden_marker)

    fake_items = [
        {
            "item_index": 0,
            "source_name": "take1.mov",
            "start_s": 0.0,
            "end_s": 4.0,
        }
    ]
    monkeypatch.setattr(routes.build, "read_items_on_track", lambda _tl, track_index=1: fake_items)

    fake_tl = MagicMock()
    fake_tl.GetSetting.return_value = "24"

    import cutmaster_ai.cutmaster.core.pipeline as pipeline_mod
    import cutmaster_ai.resolve as resolve_mod

    monkeypatch.setattr(
        resolve_mod, "_boilerplate", lambda: (MagicMock(), MagicMock(), MagicMock())
    )
    monkeypatch.setattr(pipeline_mod, "_find_timeline_by_name", lambda _p, _n: fake_tl)
    monkeypatch.setattr(routes.build, "resolve_segments", lambda _tl, _segs, **_kw: [])

    r = client.post(
        "/cutmaster/build-plan",
        json={
            "run_id": scrubbed_run["run_id"],
            "preset": "tightener",
            "user_settings": {},
        },
    )
    assert r.status_code == 200, r.text

    persisted = state.load(scrubbed_run["run_id"])
    saved = persisted["plan"]["user_settings"]
    # Route must normalise these even if caller omitted them.
    assert saved["timeline_mode"] == "assembled"
    assert saved["reorder_allowed"] is False
    # Tightener stats must land on the plan.
    tight = persisted["plan"]["tightener"]
    assert tight["original_words"] == 5
    # Filler 'um' dropped → kept 4.
    assert tight["kept_words"] == 4


def test_build_plan_tightener_errors_when_raw_transcript_missing(
    client,
    monkeypatch,
    scrubbed_run,
):
    """Tightener reads run['transcript']. If analyze somehow finished
    without populating it (unlikely but possible on legacy runs), the
    route must surface a clean 400 instead of silently falling back."""
    run = state.load(scrubbed_run["run_id"])
    run["transcript"] = []  # wipe it
    state.save(run)

    r = client.post(
        "/cutmaster/build-plan",
        json={
            "run_id": scrubbed_run["run_id"],
            "preset": "tightener",
            "user_settings": {},
        },
    )
    assert r.status_code == 400
    assert "raw transcript" in r.text


def test_build_plan_rejects_unknown_format(client, monkeypatch, scrubbed_run):
    """Pydantic's Literal guard should 422 on an invalid format key."""
    r = client.post(
        "/cutmaster/build-plan",
        json={
            "run_id": scrubbed_run["run_id"],
            "preset": "vlog",
            "user_settings": {
                "target_length_s": 60,
                "themes": [],
                "format": "ultrawide",  # not a valid key
            },
        },
    )
    assert r.status_code == 422


def test_stt_providers_endpoint_lists_both(client: TestClient, monkeypatch):
    """v2-8.1: /cutmaster/stt-providers drives the Preset-screen selector.
    Reports the default + configured state for each backend."""
    monkeypatch.setenv("DEEPGRAM_API_KEY", "dg_xxx")
    monkeypatch.setattr(
        "cutmaster_ai.cutmaster.stt.gemini.is_configured",
        lambda: True,
    )
    r = client.get("/cutmaster/stt-providers")
    assert r.status_code == 200
    body = r.json()
    keys = [p["key"] for p in body["providers"]]
    assert set(keys) == {"gemini", "deepgram"}
    by_key = {p["key"]: p for p in body["providers"]}
    assert by_key["gemini"]["configured"] is True
    assert by_key["deepgram"]["configured"] is True
    assert "default" in body


def test_analyze_accepts_stt_provider(client: TestClient, monkeypatch):
    captured: dict = {}

    async def fake_run_analyze(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(routes.analyze, "run_analyze", fake_run_analyze)
    r = client.post(
        "/cutmaster/analyze",
        json={
            "timeline_name": "T1",
            "stt_provider": "deepgram",
        },
    )
    assert r.status_code == 200
    import time as _time

    for _ in range(10):
        if captured:
            break
        _time.sleep(0.01)
    assert captured.get("stt_provider") == "deepgram"


def test_analyze_rejects_unknown_stt_provider(client: TestClient):
    r = client.post(
        "/cutmaster/analyze",
        json={
            "timeline_name": "T1",
            "stt_provider": "martian",
        },
    )
    assert r.status_code == 422


def test_project_info_returns_timelines_with_current_flag(
    client: TestClient,
    monkeypatch,
):
    """v2-8: /cutmaster/project-info lists every timeline in the open project
    and marks which one is currently active in Resolve. Drives the Preset
    screen's timeline picker."""
    fake_current = MagicMock()
    fake_current.GetName.return_value = "Timeline 2"

    fake_tls = [
        MagicMock(),
        MagicMock(),
        MagicMock(),
    ]
    fake_tls[0].GetName.return_value = "Timeline 1"
    fake_tls[1].GetName.return_value = "Timeline 2"
    fake_tls[2].GetName.return_value = "B-Roll"
    for tl in fake_tls:
        tl.GetItemListInTrack.side_effect = lambda _kind, _idx: []

    fake_project = MagicMock()
    fake_project.GetName.return_value = "Wedding 2026"
    fake_project.GetCurrentTimeline.return_value = fake_current
    fake_project.GetTimelineCount.return_value = 3
    fake_project.GetTimelineByIndex.side_effect = lambda i: fake_tls[i - 1] if 1 <= i <= 3 else None

    import cutmaster_ai.resolve as resolve_mod

    monkeypatch.setattr(
        resolve_mod,
        "_boilerplate",
        lambda: (MagicMock(), fake_project, MagicMock()),
    )

    r = client.get("/cutmaster/project-info")
    assert r.status_code == 200
    body = r.json()
    assert body["project_name"] == "Wedding 2026"
    names = [t["name"] for t in body["timelines"]]
    assert names == ["Timeline 1", "Timeline 2", "B-Roll"]
    is_current = {t["name"]: t["is_current"] for t in body["timelines"]}
    assert is_current == {"Timeline 1": False, "Timeline 2": True, "B-Roll": False}


def test_project_info_503_when_resolve_unreachable(
    client: TestClient,
    monkeypatch,
):
    import cutmaster_ai.resolve as resolve_mod

    def boom():
        raise RuntimeError("Resolve is not running")

    monkeypatch.setattr(resolve_mod, "_boilerplate", boom)
    r = client.get("/cutmaster/project-info")
    assert r.status_code == 503


def test_analyze_accepts_per_clip_stt_flag(client: TestClient, monkeypatch):
    """v2-6: AnalyzeRequest must accept per_clip_stt and forward it to
    run_analyze so the pipeline branches into the per-clip STT path."""
    from cutmaster_ai.cutmaster.core import pipeline as pipeline_mod

    captured: dict = {}

    async def fake_run_analyze(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(routes.analyze, "run_analyze", fake_run_analyze)
    # The analyze route spawns the task via asyncio.create_task; invoking
    # the fake is synchronous enough that we can just await it in the route.
    _ = pipeline_mod

    r = client.post(
        "/cutmaster/analyze",
        json={
            "timeline_name": "T1",
            "preset": "auto",
            "per_clip_stt": True,
        },
    )
    assert r.status_code == 200
    # Let the scheduled task run.
    import time as _time

    for _ in range(10):
        if captured:
            break
        _time.sleep(0.01)
    assert captured.get("per_clip_stt") is True
    assert captured.get("timeline_name") == "T1"


def test_analyze_accepts_expected_speakers(client: TestClient, monkeypatch):
    """v2-6 follow-up: expected_speakers must flow from AnalyzeRequest into
    run_analyze so the pipeline can dispatch to the reconciler."""
    captured: dict = {}

    async def fake_run_analyze(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(routes.analyze, "run_analyze", fake_run_analyze)

    r = client.post(
        "/cutmaster/analyze",
        json={
            "timeline_name": "T1",
            "per_clip_stt": True,
            "expected_speakers": 2,
        },
    )
    assert r.status_code == 200
    import time as _time

    for _ in range(10):
        if captured:
            break
        _time.sleep(0.01)
    assert captured.get("expected_speakers") == 2
    assert captured.get("per_clip_stt") is True


def test_analyze_rejects_expected_speakers_out_of_range(client: TestClient):
    # 0 and 11 both fall outside the ge=1, le=10 constraint.
    for bad in (0, 11, -1):
        r = client.post(
            "/cutmaster/analyze",
            json={
                "timeline_name": "T1",
                "expected_speakers": bad,
            },
        )
        assert r.status_code == 422, f"expected 422 for {bad}, got {r.status_code}"


def test_analyze_per_clip_stt_defaults_to_false(client: TestClient, monkeypatch):
    captured: dict = {}

    async def fake_run_analyze(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(routes.analyze, "run_analyze", fake_run_analyze)

    r = client.post("/cutmaster/analyze", json={"timeline_name": "T1"})
    assert r.status_code == 200
    import time as _time

    for _ in range(10):
        if captured:
            break
        _time.sleep(0.01)
    assert captured.get("per_clip_stt") is False


def test_speakers_endpoint_returns_roster_from_scrubbed(
    client: TestClient,
    scrubbed_run,
):
    """v2-5: /cutmaster/speakers/{run_id} must return unique speaker ids in
    first-appearance order, annotated with per-speaker word counts."""
    # Seed a two-speaker scrubbed transcript.
    run = state.load(scrubbed_run["run_id"])
    run["scrubbed"] = [
        {"word": "hi", "start_time": 0.0, "end_time": 0.2, "speaker_id": "S1"},
        {"word": "yo", "start_time": 0.3, "end_time": 0.5, "speaker_id": "S2"},
        {"word": "again", "start_time": 0.6, "end_time": 0.9, "speaker_id": "S1"},
    ]
    state.save(run)

    r = client.get(f"/cutmaster/speakers/{scrubbed_run['run_id']}")
    assert r.status_code == 200
    body = r.json()
    assert [s["speaker_id"] for s in body["speakers"]] == ["S1", "S2"]
    counts = {s["speaker_id"]: s["word_count"] for s in body["speakers"]}
    assert counts == {"S1": 2, "S2": 1}


def test_speakers_endpoint_404_on_unknown_run(client: TestClient):
    r = client.get("/cutmaster/speakers/000000000000")
    assert r.status_code == 404


def test_build_plan_round_trips_speaker_labels(
    client,
    monkeypatch,
    scrubbed_run,
):
    """v2-5: UserSettings.speaker_labels must persist through /build-plan
    and be reachable on the saved plan's user_settings."""
    plan = DirectorPlan(
        hook_index=0,
        selected_clips=[CutSegment(start_s=0.0, end_s=0.95, reason="hook")],
        reasoning="",
    )
    monkeypatch.setattr(routes.build, "build_cut_plan", lambda *_a, **_k: plan)
    monkeypatch.setattr(routes.build, "suggest_markers", lambda *_a, **_k: MarkerPlan(markers=[]))

    fake_tl = MagicMock()
    fake_tl.GetSetting.return_value = "24"

    import cutmaster_ai.cutmaster.core.pipeline as pipeline_mod
    import cutmaster_ai.resolve as resolve_mod

    monkeypatch.setattr(
        resolve_mod,
        "_boilerplate",
        lambda: (MagicMock(), MagicMock(), MagicMock()),
    )
    monkeypatch.setattr(
        pipeline_mod,
        "_find_timeline_by_name",
        lambda _p, _n: fake_tl,
    )
    monkeypatch.setattr(routes.build, "resolve_segments", lambda _tl, _segs, **_kw: [])

    r = client.post(
        "/cutmaster/build-plan",
        json={
            "run_id": scrubbed_run["run_id"],
            "preset": "interview",
            "user_settings": {
                "speaker_labels": {"S1": "Host", "S2": "Guest"},
            },
        },
    )
    assert r.status_code == 200, r.text

    persisted = state.load(scrubbed_run["run_id"])
    saved = persisted["plan"]["user_settings"]
    assert saved["speaker_labels"] == {"S1": "Host", "S2": "Guest"}


def test_detect_preset(client: TestClient, scrubbed_run, monkeypatch):
    recommendation = PresetRecommendation(
        preset="vlog", confidence=0.85, reasoning="energy + first-person"
    )
    monkeypatch.setattr(routes.auto_detect_mod, "detect_preset", lambda _t, _r=None: recommendation)

    r = client.post("/cutmaster/detect-preset", json={"run_id": scrubbed_run["run_id"]})
    assert r.status_code == 200
    body = r.json()
    assert body["preset"] == "vlog"
    assert body["confidence"] == 0.85


def test_detect_preset_requires_scrubbed(client: TestClient):
    # Create a run without running analyze — scrubbed is empty.
    run = state.new_run("T1")
    state.save(run)
    r = client.post("/cutmaster/detect-preset", json={"run_id": run["run_id"]})
    assert r.status_code == 400


def test_analyze_themes(client: TestClient, scrubbed_run, monkeypatch):
    fake = StoryAnalysis(
        chapters=[Chapter(start_s=0.0, end_s=2.0, title="Intro")],
        hook_candidates=[
            HookCandidate(start_s=0.0, end_s=0.95, text="Hello world.", engagement_score=0.8)
        ],
        theme_candidates=["greeting", "demonstration"],
    )
    monkeypatch.setattr(routes.themes_mod, "analyze_themes", lambda _t, _p: fake)

    r = client.post(
        "/cutmaster/analyze-themes",
        json={"run_id": scrubbed_run["run_id"], "preset": "vlog"},
    )
    assert r.status_code == 200
    body = r.json()
    assert len(body["chapters"]) == 1
    assert body["theme_candidates"] == ["greeting", "demonstration"]


def test_analyze_themes_rejects_unknown_preset(client: TestClient, scrubbed_run):
    r = client.post(
        "/cutmaster/analyze-themes",
        json={"run_id": scrubbed_run["run_id"], "preset": "not_a_preset"},
    )
    assert r.status_code == 400


def test_build_plan(client: TestClient, scrubbed_run, monkeypatch):
    # Mock Director
    director_plan = DirectorPlan(
        hook_index=0,
        selected_clips=[
            CutSegment(start_s=0.0, end_s=0.95, reason="opening"),
            CutSegment(start_s=1.2, end_s=2.0, reason="payoff"),
        ],
        reasoning="hook → payoff",
    )
    monkeypatch.setattr(routes.build, "build_cut_plan", lambda *a, **k: director_plan)

    # Mock Marker
    marker_plan = MarkerPlan(
        markers=[
            MarkerSuggestion(at_s=1.2, name="B-Roll: target", note=""),
        ]
    )
    monkeypatch.setattr(routes.build, "suggest_markers", lambda *a, **k: marker_plan)

    # Mock Resolve + source-frame resolver
    fake_project = MagicMock()
    fake_tl = MagicMock()
    fake_tl.GetName.return_value = "Timeline 1"

    def fake_boilerplate():
        return None, fake_project, None

    # The route imports _boilerplate lazily from ..resolve — patch the source module
    import cutmaster_ai.resolve as resolve_mod

    monkeypatch.setattr(resolve_mod, "_boilerplate", fake_boilerplate)
    monkeypatch.setattr(routes, "_find_timeline_by_name", lambda _p, _n: fake_tl, raising=False)
    # pipeline._find_timeline_by_name is what's actually called
    import cutmaster_ai.cutmaster.core.pipeline as pipeline_mod

    monkeypatch.setattr(pipeline_mod, "_find_timeline_by_name", lambda _p, _n: fake_tl)

    resolved = [
        ResolvedCutSegment(
            start_s=0.0,
            end_s=0.95,
            reason="opening",
            source_item_id="UID1",
            source_item_name="clip.mov",
            source_in_frame=0,
            source_out_frame=23,
            timeline_start_frame=86400,
            timeline_end_frame=86423,
            speed=1.0,
            speed_ramped=False,
            warnings=[],
        ),
        ResolvedCutSegment(
            start_s=1.2,
            end_s=2.0,
            reason="payoff",
            source_item_id="UID1",
            source_item_name="clip.mov",
            source_in_frame=29,
            source_out_frame=48,
            timeline_start_frame=86429,
            timeline_end_frame=86448,
            speed=1.0,
            speed_ramped=False,
            warnings=[],
        ),
    ]
    monkeypatch.setattr(routes.build, "resolve_segments", lambda _tl, _segs, **_kw: resolved)

    r = client.post(
        "/cutmaster/build-plan",
        json={
            "run_id": scrubbed_run["run_id"],
            "preset": "vlog",
            "user_settings": {"target_length_s": 90, "themes": ["greeting"]},
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["preset"] == "vlog"
    assert len(body["director"]["selected_clips"]) == 2
    assert len(body["markers"]["markers"]) == 1
    assert len(body["resolved_segments"]) == 2

    # Plan persists on the run state
    persisted = state.load(scrubbed_run["run_id"])
    assert persisted["plan"]["preset"] == "vlog"


def test_build_plan_accepts_v2_fields_additively(client, monkeypatch, scrubbed_run):
    """v2-0 adds exclude_categories + custom_focus to UserSettings.
    The route must accept them and round-trip them through persisted state
    without requiring any pipeline wiring yet (that lands in v2-1).
    """
    # Minimal mocks — we only assert the new fields are accepted + persisted.
    plan = DirectorPlan(
        hook_index=0,
        selected_clips=[CutSegment(start_s=0.0, end_s=0.95, reason="hook")],
        reasoning="one beat",
    )
    monkeypatch.setattr(routes.build, "build_cut_plan", lambda *_a, **_k: plan)
    monkeypatch.setattr(
        routes.build,
        "suggest_markers",
        lambda *_a, **_k: MarkerPlan(markers=[]),
    )

    fake_tl = MagicMock()
    fake_tl.GetSetting.return_value = "24"

    def fake_boilerplate():
        return MagicMock(), MagicMock(), MagicMock()

    import cutmaster_ai.cutmaster.core.pipeline as pipeline_mod
    import cutmaster_ai.resolve as resolve_mod

    monkeypatch.setattr(resolve_mod, "_boilerplate", fake_boilerplate)
    monkeypatch.setattr(pipeline_mod, "_find_timeline_by_name", lambda _p, _n: fake_tl)
    monkeypatch.setattr(routes.build, "resolve_segments", lambda _tl, _segs, **_kw: [])

    r = client.post(
        "/cutmaster/build-plan",
        json={
            "run_id": scrubbed_run["run_id"],
            "preset": "wedding",
            "user_settings": {
                "target_length_s": 120,
                "themes": [],
                "exclude_categories": ["vendor_mentions", "mc_talking"],
                "custom_focus": "emphasise the vows",
            },
        },
    )
    assert r.status_code == 200, r.text

    persisted = state.load(scrubbed_run["run_id"])
    saved_settings = persisted["plan"]["user_settings"]
    assert saved_settings["exclude_categories"] == ["vendor_mentions", "mc_talking"]
    assert saved_settings["custom_focus"] == "emphasise the vows"


def test_build_plan_omitted_v2_fields_use_safe_defaults(client, monkeypatch, scrubbed_run):
    """v1 clients don't send exclude_categories / custom_focus. Route must
    accept the old payload shape unchanged (defaults fill in)."""
    plan = DirectorPlan(
        hook_index=0,
        selected_clips=[CutSegment(start_s=0.0, end_s=0.95, reason="hook")],
        reasoning="ok",
    )
    monkeypatch.setattr(routes.build, "build_cut_plan", lambda *_a, **_k: plan)
    monkeypatch.setattr(routes.build, "suggest_markers", lambda *_a, **_k: MarkerPlan(markers=[]))

    fake_tl = MagicMock()
    fake_tl.GetSetting.return_value = "24"

    def fake_boilerplate():
        return MagicMock(), MagicMock(), MagicMock()

    import cutmaster_ai.cutmaster.core.pipeline as pipeline_mod
    import cutmaster_ai.resolve as resolve_mod

    monkeypatch.setattr(resolve_mod, "_boilerplate", fake_boilerplate)
    monkeypatch.setattr(pipeline_mod, "_find_timeline_by_name", lambda _p, _n: fake_tl)
    monkeypatch.setattr(routes.build, "resolve_segments", lambda _tl, _segs, **_kw: [])

    r = client.post(
        "/cutmaster/build-plan",
        json={
            "run_id": scrubbed_run["run_id"],
            "preset": "vlog",
            "user_settings": {"target_length_s": 60, "themes": []},
        },
    )
    assert r.status_code == 200, r.text

    persisted = state.load(scrubbed_run["run_id"])
    saved_settings = persisted["plan"]["user_settings"]
    assert saved_settings["exclude_categories"] == []
    assert saved_settings["custom_focus"] is None


# ---------------------------------------------------------------------------
# Phase 4 — three-axis HTTP API plumbing
# ---------------------------------------------------------------------------


def _three_axis_test_env(monkeypatch, scrubbed_run):
    """Stub the Resolve + LLM boundary so /build-plan can run headless.

    Returns a ``captured`` dict the test populates when the route reaches
    the Director call; individual tests assert on ``captured["resolved"]``
    to verify the axes plumbing fired.
    """
    plan = DirectorPlan(
        hook_index=0,
        selected_clips=[CutSegment(start_s=0.0, end_s=0.95, reason="hook")],
        reasoning="ok",
    )
    captured: dict = {}

    def _fake_build_cut(transcript, preset, settings, resolved=None):
        captured["resolved"] = resolved
        captured["preset"] = preset.key if hasattr(preset, "key") else None
        return plan

    monkeypatch.setattr(routes.build, "build_cut_plan", _fake_build_cut)
    monkeypatch.setattr(routes.build, "suggest_markers", lambda *_a, **_k: MarkerPlan(markers=[]))

    fake_tl = MagicMock()
    fake_tl.GetSetting.return_value = "24"

    def fake_boilerplate():
        return MagicMock(), MagicMock(), MagicMock()

    import cutmaster_ai.cutmaster.core.pipeline as pipeline_mod
    import cutmaster_ai.resolve as resolve_mod

    monkeypatch.setattr(resolve_mod, "_boilerplate", fake_boilerplate)
    monkeypatch.setattr(pipeline_mod, "_find_timeline_by_name", lambda _p, _n: fake_tl)
    monkeypatch.setattr(routes.build, "resolve_segments", lambda _tl, _segs, **_kw: [])

    return captured


def test_build_plan_with_content_type_and_cut_intent_resolves_axes(
    client, monkeypatch, scrubbed_run
):
    """New-API callers supplying content_type + cut_intent get a
    ResolvedAxes threaded through to the Director builder and surfaced
    on the persisted plan."""
    captured = _three_axis_test_env(monkeypatch, scrubbed_run)

    r = client.post(
        "/cutmaster/build-plan",
        json={
            "run_id": scrubbed_run["run_id"],
            "preset": "interview",
            "content_type": "interview",
            "user_settings": {
                "target_length_s": 60,
                "themes": [],
                "cut_intent": "peak_highlight",
            },
        },
    )
    assert r.status_code == 200, r.text

    assert captured["resolved"] is not None
    assert captured["resolved"].content_type == "interview"
    assert captured["resolved"].cut_intent == "peak_highlight"
    # Persisted plan carries the resolved_axes dict for the Review UI.
    persisted = state.load(scrubbed_run["run_id"])
    axes = persisted["plan"]["resolved_axes"]
    assert axes["content_type"] == "interview"
    assert axes["cut_intent"] == "peak_highlight"
    assert axes["prompt_builder"] == "_prompt"


def test_build_plan_with_content_type_only_auto_resolves_cut_intent(
    client, monkeypatch, scrubbed_run
):
    """``content_type`` without ``cut_intent`` triggers auto-resolution
    inside ``resolve_axes`` — duration-band heuristic picks the intent.
    ``num_clips=1`` forces the path through the duration heuristic (the
    resolver's ``num_clips > 1`` branch wins otherwise)."""
    captured = _three_axis_test_env(monkeypatch, scrubbed_run)

    r = client.post(
        "/cutmaster/build-plan",
        json={
            "run_id": scrubbed_run["run_id"],
            "preset": "interview",
            "content_type": "interview",
            "user_settings": {"target_length_s": 60, "themes": [], "num_clips": 1},
        },
    )
    assert r.status_code == 200, r.text
    assert captured["resolved"] is not None
    # 2-second transcript → under 45s band → peak_highlight.
    assert captured["resolved"].cut_intent == "peak_highlight"


def test_build_plan_legacy_short_generator_preset_remaps_and_logs(monkeypatch, caplog):
    """Legacy ``preset=short_generator`` on ``BuildPlanRequest`` remaps to
    ``(content_type=auto_detect, cut_intent=assembled_short)`` AND emits
    ``legacy_preset_alias_used`` — Phase 4.3 structured telemetry. Tested
    at the model layer so this doesn't depend on the Short Generator
    validator's ``num_shorts * 3s`` source-length floor."""
    import logging

    from cutmaster_ai.http.routes.cutmaster._models import BuildPlanRequest

    with caplog.at_level(logging.INFO, logger="cutmaster-ai.http.cutmaster.models"):
        req = BuildPlanRequest(run_id="abcdef012345", preset="short_generator")

    assert req.content_type == "auto_detect"
    assert req.user_settings.cut_intent == "assembled_short"

    alias_records = [
        r for r in caplog.records if getattr(r, "event", None) == "legacy_preset_alias_used"
    ]
    assert alias_records, "expected legacy_preset_alias_used log entry"
    rec = alias_records[0]
    assert rec.endpoint == "build_plan"
    assert rec.preset == "short_generator"
    assert rec.mapped_content_type == "auto_detect"
    assert rec.mapped_cut_intent == "assembled_short"


def test_build_plan_legacy_tightener_remaps_timeline_mode_override(monkeypatch, caplog):
    """``tightener`` remapping also forces ``timeline_mode=assembled`` on
    UserSettings — the legacy preset's hard-coded behaviour survives the
    axis split."""
    from cutmaster_ai.http.routes.cutmaster._models import BuildPlanRequest

    req = BuildPlanRequest(run_id="abcdef012345", preset="tightener")
    assert req.content_type == "auto_detect"
    assert req.user_settings.cut_intent == "surgical_tighten"
    assert req.user_settings.timeline_mode == "assembled"


def test_build_plan_legacy_tightener_with_raw_dump_mode_rejected_by_axis_compat(
    client, monkeypatch, scrubbed_run
):
    """Legacy ``preset=tightener`` + ``timeline_mode=raw_dump`` — Phase
    4.5's axis-compat guard returns a 400 citing the surgical-tighten
    requirement. Note: the tightener branch is exempt from the guard
    by design, so this case doesn't actually 400 today (tightener force-
    normalises to assembled). This test documents the new-API path:
    caller explicitly sets ``cut_intent=surgical_tighten`` on a
    non-tightener preset."""
    # New-API shape: cut_intent directly + raw_dump mode.
    r = client.post(
        "/cutmaster/build-plan",
        json={
            "run_id": scrubbed_run["run_id"],
            "preset": "interview",
            "content_type": "interview",
            "user_settings": {
                "target_length_s": 60,
                "themes": [],
                "cut_intent": "surgical_tighten",
                "timeline_mode": "raw_dump",
            },
        },
    )
    assert r.status_code == 400
    assert "surgical tighten" in r.json()["detail"].lower()


def test_build_plan_wedding_narrative_surfaces_preserve_macro_reorder(
    client, monkeypatch, scrubbed_run
):
    """Wedding × Narrative on a raw_dump source → resolver emits
    reorder_mode=preserve_macro, round-tripped on the plan payload."""
    captured = _three_axis_test_env(monkeypatch, scrubbed_run)

    r = client.post(
        "/cutmaster/build-plan",
        json={
            "run_id": scrubbed_run["run_id"],
            "preset": "wedding",
            "content_type": "wedding",
            "user_settings": {
                "target_length_s": 600,
                "themes": [],
                "cut_intent": "narrative",
            },
        },
    )
    assert r.status_code == 200, r.text

    persisted = state.load(scrubbed_run["run_id"])
    assert persisted["plan"]["resolved_axes"]["reorder_mode"] == "preserve_macro"
    assert captured["resolved"].reorder_mode == "preserve_macro"


def test_analyze_themes_legacy_preset_remaps_and_logs(monkeypatch, caplog):
    """The remapper fires on /analyze-themes too — regression test for
    the 4th request boundary (proposal §0 called this out as missed in v1)."""
    import logging

    from cutmaster_ai.http.routes.cutmaster._models import AnalyzeThemesRequest

    with caplog.at_level(logging.INFO, logger="cutmaster-ai.http.cutmaster.models"):
        req = AnalyzeThemesRequest(run_id="abcdef012345", preset="short_generator")

    assert req.content_type == "auto_detect"
    alias_records = [
        r for r in caplog.records if getattr(r, "event", None) == "legacy_preset_alias_used"
    ]
    assert alias_records, "expected legacy_preset_alias_used log entry"
    assert alias_records[0].endpoint == "analyze_themes"
    assert alias_records[0].mapped_cut_intent == "assembled_short"


def test_build_plan_stashes_resolved_axes_via_pipeline_helper(client, monkeypatch, scrubbed_run):
    """The /build-plan route delegates request-level axes persistence to
    ``pipeline.stash_resolved_axes`` so the analyze-side and build-side
    stashes share one source of truth for ``run["resolved_axes"]``."""
    captured = _three_axis_test_env(monkeypatch, scrubbed_run)

    import cutmaster_ai.cutmaster.core.pipeline as pipeline_mod

    real_stash = pipeline_mod.stash_resolved_axes
    stash_calls: list[dict] = []

    def _spy(run, **kwargs):
        stash_calls.append({"run_id": run.get("run_id"), **kwargs})
        return real_stash(run, **kwargs)

    monkeypatch.setattr(routes.build.pipeline, "stash_resolved_axes", _spy)

    r = client.post(
        "/cutmaster/build-plan",
        json={
            "run_id": scrubbed_run["run_id"],
            "preset": "interview",
            "content_type": "interview",
            "user_settings": {
                "target_length_s": 60,
                "themes": [],
                "cut_intent": "peak_highlight",
            },
        },
    )
    assert r.status_code == 200, r.text

    # Helper fired exactly once, with the three-axis primitives derived
    # from the request body (not the already-resolved ResolvedAxes).
    assert len(stash_calls) == 1
    call = stash_calls[0]
    assert call["content_type"] == "interview"
    assert call["cut_intent"] == "peak_highlight"
    assert call["timeline_mode"] == "raw_dump"

    # The run-level stash (written before plan generation) carries the
    # same payload the helper persists — distinct from the plan-level
    # ``run["plan"]["resolved_axes"]`` written after Director runs.
    persisted = state.load(scrubbed_run["run_id"])
    assert persisted["resolved_axes"]["content_type"] == "interview"
    assert persisted["resolved_axes"]["cut_intent"] == "peak_highlight"
    assert persisted["resolved_axes"] == persisted["plan"]["resolved_axes"]

    # The resolved axes threaded into the Director came from the helper
    # output (same object, not a re-computation).
    assert captured["resolved"] is not None
    assert captured["resolved"].content_type == "interview"


def test_build_plan_emits_axis_resolution_decided_log(client, monkeypatch, scrubbed_run, caplog):
    """Phase 6.3 — every build with resolved axes emits a structured
    ``axis_resolution.decided`` entry that downstream telemetry trends."""
    import logging

    _three_axis_test_env(monkeypatch, scrubbed_run)

    with caplog.at_level(logging.INFO, logger="cutmaster-ai.http.cutmaster"):
        r = client.post(
            "/cutmaster/build-plan",
            json={
                "run_id": scrubbed_run["run_id"],
                "preset": "interview",
                "content_type": "interview",
                "user_settings": {
                    "target_length_s": 60,
                    "themes": [],
                    "cut_intent": "peak_highlight",
                },
            },
        )
    assert r.status_code == 200, r.text

    decided = [
        rec for rec in caplog.records if getattr(rec, "event", None) == "axis_resolution.decided"
    ]
    assert len(decided) == 1, "expected exactly one axis_resolution.decided log entry"
    rec = decided[0]
    # Required fields per Phase 6.3 spec.
    assert rec.run_id == scrubbed_run["run_id"]
    assert rec.content_type == "interview"
    assert rec.cut_intent == "peak_highlight"
    assert rec.cut_intent_source == "user"
    assert rec.timeline_mode == "raw_dump"
    assert rec.reorder_mode == "free"  # peak_highlight × any
    assert rec.prompt_builder == "_prompt"
    assert rec.selection_strategy == "peak-hunt"
    assert isinstance(rec.pacing_target_s, float) and rec.pacing_target_s > 0
    assert isinstance(rec.rationale, list) and rec.rationale  # non-empty
    assert rec.unusual is False


def test_build_plan_log_marks_auto_resolved_intent_source(
    client, monkeypatch, scrubbed_run, caplog
):
    """When the caller leaves cut_intent unset, the duration heuristic
    fires and the structured log marks the source as ``"auto"``."""
    import logging

    _three_axis_test_env(monkeypatch, scrubbed_run)

    with caplog.at_level(logging.INFO, logger="cutmaster-ai.http.cutmaster"):
        r = client.post(
            "/cutmaster/build-plan",
            json={
                "run_id": scrubbed_run["run_id"],
                "preset": "interview",
                "content_type": "interview",
                # no cut_intent supplied — auto path. num_clips=1 keeps the
                # duration heuristic in charge (num_clips>1 would force
                # multi_clip and tag source="forced").
                "user_settings": {"target_length_s": 60, "themes": [], "num_clips": 1},
            },
        )
    assert r.status_code == 200, r.text

    decided = [
        rec for rec in caplog.records if getattr(rec, "event", None) == "axis_resolution.decided"
    ]
    assert len(decided) == 1
    assert decided[0].cut_intent_source == "auto"


def test_remap_legacy_preset_table():
    """Unit-level coverage of the remapper — every migration-table row."""
    from cutmaster_ai.http.routes.cutmaster._models import _remap_legacy_preset

    assert _remap_legacy_preset("tightener") == (
        "auto_detect",
        "surgical_tighten",
        {"timeline_mode": "assembled"},
    )
    assert _remap_legacy_preset("clip_hunter") == ("auto_detect", "multi_clip", {})
    assert _remap_legacy_preset("short_generator") == ("auto_detect", "assembled_short", {})
    # Content-type presets pass through as themselves with cut_intent=None.
    assert _remap_legacy_preset("vlog") == ("vlog", None, {})
    assert _remap_legacy_preset("interview") == ("interview", None, {})
    # Unknown / "auto" fall back to auto_detect.
    assert _remap_legacy_preset("auto") == ("auto_detect", None, {})
    assert _remap_legacy_preset("nonexistent") == ("auto_detect", None, {})
