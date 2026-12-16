"""L8-E-032: the analyze cost estimate."""

from __future__ import annotations

import math

import pytest

from cutmaster_ai.cutmaster.analysis import shot_tagger
from cutmaster_ai.cutmaster.analysis.shot_tagger import ShotTag, VideoItemSpec, plan_samples
from cutmaster_ai.cutmaster.core import estimate
from cutmaster_ai.cutmaster.core.estimate import estimate_analysis, estimate_for_run
from cutmaster_ai.intelligence import llm

ALL_ON = {"layer_c_enabled": True, "layer_audio_enabled": True, "stt_provider": "deepgram"}


def never_cached(_sample):
    return False


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    llm.reset_usage()
    monkeypatch.delenv("CUTMASTER_SHOT_TAGGER_MODEL", raising=False)


def specs():
    """Three items: 12 s, 3 s and a 150 s one that needs more than one call."""
    return [
        VideoItemSpec(0, "a", 0.0, 12.0, [("/m/a.mov", 0.0, 12.0)]),
        VideoItemSpec(1, "b", 12.0, 3.0, [("/m/b.mov", 10.0, 13.0)]),
        VideoItemSpec(2, "c", 15.0, 150.0, [("/m/c.mov", 0.0, 150.0)]),
    ]


def layer(est, name):
    return next(row for row in est["layers"] if row["name"] == name)


def test_frame_and_call_counts_are_what_the_sampler_and_the_tagger_would_use():
    items = specs()
    expected_frames = sum(len(plan_samples(s)) for s in items)
    expected_calls = sum(
        math.ceil(len(plan_samples(s)) / shot_tagger.MAX_FRAMES_PER_CALL) for s in items
    )
    assert expected_calls > len(items) - 1  # the 150 s item really is chunked

    est = estimate_analysis({"specs": items}, ALL_ON, cached=never_cached)
    row = layer(est, "shot_tags")
    assert row["frames"] == expected_frames == row["frames_sampled"]
    assert row["calls"] == expected_calls
    assert row["frames_cached"] == 0
    assert est["totals"]["frames"] == expected_frames and est["totals"]["calls"] >= expected_calls


def test_cached_frames_are_not_sent():
    items = specs()
    first_item = {(s.source_path, s.source_ts_s) for s in plan_samples(items[0])}
    est = estimate_analysis(
        {"specs": items},
        {"layer_c_enabled": True, "stt_enabled": False},
        cached=lambda s: (s.source_path, s.source_ts_s) in first_item,
    )
    row = layer(est, "shot_tags")
    assert row["frames_cached"] == len(first_item)
    assert row["frames"] == row["frames_sampled"] - len(first_item)


def test_a_layer_that_is_off_contributes_zero():
    est = estimate_analysis(
        {"specs": specs(), "audio_seconds": 600.0, "boundary_cuts": 12},
        {"layer_c_enabled": False, "stt_enabled": False},
    )
    assert [r["name"] for r in est["layers"]] == [
        "stt",
        "shot_tags",
        "audio_cues",
        "boundary_validation",
    ]
    for row in est["layers"]:
        assert row["enabled"] is False
        assert row["frames"] == row["calls"] == row["input_tokens_est"] == 0
        assert row["audio_seconds"] == 0 and row["est_cost_usd"] == 0
    assert est["totals"]["frames"] == 0 and est["totals"]["est_cost_usd"] == 0
    assert est["totals"]["cost_complete"] is True


def test_audio_cues_have_no_model_cost():
    est = estimate_analysis({}, {"layer_audio_enabled": True, "stt_enabled": False})
    row = layer(est, "audio_cues")
    assert row["enabled"] and row["calls"] == 0 and row["est_cost_usd"] == 0
    assert any("audio cues" in a for a in est["assumptions"])


def test_stt_cost_is_the_published_deepgram_rate():
    est = estimate_analysis({"audio_seconds": 1800.0}, {"stt_provider": "deepgram"})
    row = layer(est, "stt")
    assert row["audio_seconds"] == 1800.0 and row["calls"] == 1
    assert row["est_cost_usd"] == pytest.approx(30 * 0.0043)
    assert row["provider"] == "deepgram" and row["model"] == "nova-3"
    assert any("$0.0043/audio minute (published" in a for a in est["assumptions"])


def test_per_clip_stt_uses_the_clip_seconds_and_counts_a_call_per_clip():
    stats = {"audio_seconds": 1000.0, "audio_clip_seconds": 400.0, "audio_clip_count": 9}
    est = estimate_analysis(stats, {"stt_provider": "deepgram", "per_clip_stt": True})
    row = layer(est, "stt")
    assert row["audio_seconds"] == 400.0 and row["calls"] == 9


def test_stt_provider_without_a_price_leaves_the_cost_out_and_says_so():
    est = estimate_analysis({"audio_seconds": 60.0}, {"stt_provider": "gemini"})
    assert layer(est, "stt")["est_cost_usd"] == pytest.approx(0.0075)
    from cutmaster_ai.cutmaster.stt import registry

    registry.register(
        registry.ProviderSpec("nopriced", "N", lambda: True, lambda *a, **k: None), replace=True
    )
    try:
        est = estimate_analysis({"audio_seconds": 60.0}, {"stt_provider": "nopriced"})
    finally:
        registry.unregister("nopriced")
    assert layer(est, "stt")["est_cost_usd"] is None
    assert est["totals"]["cost_complete"] is False
    assert any("no price known for provider 'nopriced'" in a for a in est["assumptions"])


def test_tokens_use_the_stated_per_frame_figure_until_one_is_measured():
    items = [VideoItemSpec(0, "a", 0.0, 12.0, [("/m/a.mov", 0.0, 12.0)])]
    stats = {"specs": items}
    settings = {"layer_c_enabled": True, "stt_enabled": False}
    est = estimate_analysis(stats, settings, cached=never_cached)
    row = layer(est, "shot_tags")
    prompt = len(shot_tagger._PROMPT) // 4 + 40
    assert (
        row["input_tokens_est"]
        == row["frames"] * estimate.IMAGE_TOKENS_PER_FRAME + row["calls"] * prompt
    )
    assert row["output_tokens_est"] == row["frames"] * estimate.SHOT_TAG_OUTPUT_TOKENS
    assert any(
        f"{estimate.IMAGE_TOKENS_PER_FRAME} input tokens per 640 px frame" in a
        for a in est["assumptions"]
    )

    llm.report_usage("shot_tagger", "gemini", "m", tokens_in=2000, tokens_out=10, images=4)
    measured = estimate_analysis(stats, settings, cached=never_cached)
    assert layer(measured, "shot_tags")["input_tokens_est"] == pytest.approx(
        row["frames"] * 500 + row["calls"] * prompt, abs=1
    )
    assert any("measured in this process" in a for a in measured["assumptions"])
    ignored = estimate_analysis(stats, settings, cached=never_cached, use_observed=False)
    assert layer(ignored, "shot_tags")["input_tokens_est"] == row["input_tokens_est"]


def test_cost_follows_the_models_price_and_an_unknown_model_has_none(monkeypatch):
    items = [VideoItemSpec(0, "a", 0.0, 12.0, [("/m/a.mov", 0.0, 12.0)])]
    settings = {"layer_c_enabled": True, "stt_enabled": False}
    est = estimate_analysis({"specs": items}, settings, cached=never_cached)
    row = layer(est, "shot_tags")
    want = row["input_tokens_est"] / 1e6 * 0.25 + row["output_tokens_est"] / 1e6 * 1.50
    assert row["est_cost_usd"] == pytest.approx(want, abs=1e-6)

    monkeypatch.setenv("CUTMASTER_SHOT_TAGGER_MODEL", "some-future-model")
    est = estimate_analysis({"specs": items}, settings, cached=never_cached)
    assert layer(est, "shot_tags")["est_cost_usd"] is None
    assert est["totals"]["cost_complete"] is False
    assert any("some-future-model" in a for a in est["assumptions"])


def test_item_count_and_duration_stand_in_when_items_were_not_read():
    est = estimate_analysis(
        {"item_count": 4, "duration_s": 40.0},
        {"layer_c_enabled": True, "stt_enabled": False},
    )
    row = layer(est, "shot_tags")
    one = len(plan_samples(estimate._synthetic_specs(4, 40.0)[0]))
    assert row["frames"] == 4 * one and row["calls"] == 4
    assert any("stand in" in a for a in est["assumptions"])


def test_boundary_validation_counts_two_frames_per_cut_per_attempt():
    est = estimate_analysis(
        {"boundary_cuts": 10, "boundary_attempts": 2},
        {"boundary_validation_enabled": True, "stt_enabled": False},
    )
    row = layer(est, "boundary_validation")
    assert row["frames"] == 40 and row["calls"] == 2
    assert row["output_tokens_est"] == 10 * 2 * estimate.BOUNDARY_OUTPUT_TOKENS
    off = estimate_analysis({"boundary_cuts": 10}, {"stt_enabled": False})
    assert layer(off, "boundary_validation")["frames"] == 0


def test_totals_add_up():
    est = estimate_analysis({"specs": specs(), "audio_seconds": 300.0}, ALL_ON, cached=never_cached)
    rows = est["layers"]
    t = est["totals"]
    assert t["frames"] == sum(r["frames"] for r in rows)
    assert t["calls"] == sum(r["calls"] for r in rows)
    assert t["audio_seconds"] == 300.0
    assert t["est_cost_usd"] == pytest.approx(sum(r["est_cost_usd"] for r in rows), abs=1e-5)
    assert est["assumptions"][-1].startswith("token prices as of 2026-12-12")


def test_estimate_is_pure_no_resolve_and_no_model_call(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("must not be called")

    monkeypatch.setattr(llm, "call_structured", boom)
    monkeypatch.setattr(llm, "call_text", boom)
    estimate_analysis({"specs": specs(), "audio_seconds": 30.0}, ALL_ON, cached=never_cached)


# --- estimate_for_run ----------------------------------------------------------------------


def test_estimate_for_run_uses_the_stats_stored_on_the_run():
    run = {
        "timeline_name": "T1",
        "estimate_stats": {"specs": specs(), "audio_seconds": 120.0},
        "analyze_settings": {"layer_c_enabled": True, "stt_provider": "deepgram"},
    }
    est = estimate_for_run(run, cached=never_cached)
    assert layer(est, "shot_tags")["enabled"] and layer(est, "stt")["audio_seconds"] == 120.0


def test_estimate_for_run_reads_the_settings_off_the_run_keys():
    run = {
        "estimate_stats": {"audio_seconds": 60.0},
        "layer_audio_enabled": True,
        "stt_provider": "deepgram",
    }
    est = estimate_for_run(run)
    assert layer(est, "audio_cues")["enabled"] and not layer(est, "shot_tags")["enabled"]


def test_estimate_for_run_reads_the_timeline_once_when_there_are_no_stats(monkeypatch):
    from cutmaster_ai import resolve as resolve_mod
    from cutmaster_ai.cutmaster.core import pipeline as pipeline_mod
    from cutmaster_ai.cutmaster.media import frame_math
    from cutmaster_ai.cutmaster.resolve_ops import track_picker

    class AItem:
        def __init__(self, end, dur):
            self.end, self.dur = end, dur

        def GetEnd(self):
            return self.end

        def GetDuration(self):
            return self.dur

    class Tl:
        def GetItemListInTrack(self, kind, idx):
            assert kind == "audio" and idx == 2
            return [AItem(86400 + 240, 240), AItem(86400 + 960, 240)]

    tl = Tl()
    monkeypatch.setattr(resolve_mod, "_boilerplate", lambda: (None, object(), None))
    monkeypatch.setattr(pipeline_mod, "_find_timeline_by_name", lambda project, name: tl)
    monkeypatch.setattr(
        shot_tagger, "build_video_item_specs", lambda tl_, project=None, **k: specs()
    )
    monkeypatch.setattr(frame_math, "_timeline_fps", lambda tl_: 24.0)
    monkeypatch.setattr(frame_math, "_timeline_start_frame", lambda tl_: 86400)
    monkeypatch.setattr(track_picker, "pick_audio_tracks", lambda tl_: [1])

    est = estimate_for_run(
        {"timeline_name": "T1", "audio_track": 2},
        settings={"stt_provider": "deepgram", "per_clip_stt": False},
    )
    assert layer(est, "stt")["audio_seconds"] == 40.0  # the WAV runs to the end of the last item

    est = estimate_for_run(
        {"timeline_name": "T1", "audio_track": 2},
        settings={"stt_provider": "deepgram", "per_clip_stt": True},
    )
    row = layer(est, "stt")
    assert row["audio_seconds"] == 20.0 and row["calls"] == 2


def test_estimate_for_run_names_a_missing_timeline(monkeypatch):
    from cutmaster_ai import resolve as resolve_mod
    from cutmaster_ai.cutmaster.core import pipeline as pipeline_mod

    monkeypatch.setattr(resolve_mod, "_boilerplate", lambda: (None, object(), None))
    monkeypatch.setattr(pipeline_mod, "_find_timeline_by_name", lambda project, name: None)
    with pytest.raises(ValueError, match="Timeline 'Nope' not found"):
        estimate_for_run({"timeline_name": "Nope"}, settings={})


def test_the_default_cached_check_reads_the_real_tag_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(shot_tagger, "CACHE_ROOT", tmp_path)
    item = VideoItemSpec(0, "a", 0.0, 12.0, [("/m/a.mov", 0.0, 12.0)])
    samples = plan_samples(item)
    shot_tagger._save_cached_tag(samples[0].source_path, samples[0].source_ts_s, ShotTag())
    est = estimate_analysis({"specs": [item]}, {"layer_c_enabled": True, "stt_enabled": False})
    row = layer(est, "shot_tags")
    assert row["frames_cached"] == 1 and row["frames"] == len(samples) - 1
