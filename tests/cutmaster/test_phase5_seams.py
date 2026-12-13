"""Phase 5 integration seams: multi-track analyze, the STT model and language reaching the cache
key, the audio-cue cache meta, the snapper's word list, and the MCP usage sink.

Each test drives the real function across a boundary two Phase 5 agents owned, with Resolve and
the speech-to-text provider faked.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest
from tests.cutmaster.test_analyze_resolve_sections import (  # noqa: F401 (fixture)
    SECTIONS,
    SLOW,
    MediaItem,
    analyze_env,
)

from cutmaster_ai.cutmaster.analysis import audio_cues
from cutmaster_ai.cutmaster.core import cache_sig, cuts, pipeline, state
from cutmaster_ai.cutmaster.core.director import CutSegment
from cutmaster_ai.cutmaster.stt import base as stt_base
from cutmaster_ai.cutmaster.stt import registry
from cutmaster_ai.cutmaster.stt.base import TranscriptResponse, TranscriptWord

# --- multi-track analyze (L8-E-038) -----------------------------------------------------------


def _add_second_dialogue_track(rec_project):
    """A2 beside the fixture's A1, backed by the same media pool item."""
    tl = rec_project.GetTimelineByIndex(1)._inner
    pool = tl.tracks["audio"][0][0]._pool
    tl.tracks["audio"].append([MediaItem("a2", "audio", pool)])
    return tl


def _two_track_stt(monkeypatch):
    """``transcribe_audio`` stand-in: A1 is the host, A2 the guest, on one timeline clock."""
    calls: list[dict] = []

    def fake(path, model=None, provider=None, language=None):
        calls.append(
            {"wav": Path(path).name, "model": model, "provider": provider, "lang": language}
        )
        host = "A1" in Path(path).name
        spoken = (
            [("welcome", 0.1, 0.5), ("back", 0.5, 0.9), ("so", 4.0, 4.2)]
            if host
            else [("thanks", 2.0, 2.4), ("glad", 2.4, 2.8)]
        )
        return TranscriptResponse(
            words=[
                TranscriptWord(word=w, speaker_id="S1", start_time=a, end_time=b)
                for w, a, b in spoken
            ]
        )

    monkeypatch.setattr(stt_base, "transcribe_audio", fake)
    return calls


def test_two_dialogue_tracks_become_one_transcript_in_timeline_time(analyze_env, monkeypatch):  # noqa: F811
    from cutmaster_ai import resolve

    _, project, _ = resolve._boilerplate()
    _add_second_dialogue_track(project)
    stt_calls = _two_track_stt(monkeypatch)
    setup_calls = len(analyze_env.calls)  # the test's own reads above are not the pipeline's

    run = state.new_run("Cut")
    state.save(run)
    asyncio.run(
        pipeline.run_analyze(
            run["run_id"],
            "Cut",
            stt_provider="deepgram",
            audio_tracks=[1, 2],
            layer_audio_enabled=True,
        )
    )
    done = state.load(run["run_id"])
    assert done["status"] == "done", (done.get("error"), [e.get("message") for e in done["events"]])

    # one transcript, merged by timeline time, each word labelled with its track and speaker
    words = done["transcript"]
    assert [w["word"] for w in words] == ["welcome", "back", "thanks", "glad", "so"]
    assert [w["start_time"] for w in words] == sorted(w["start_time"] for w in words)
    assert {w["word"]: (w["track"], w["speaker_id"]) for w in words} == {
        "welcome": (1, "S1"),
        "back": (1, "S1"),
        "so": (1, "S1"),
        "thanks": (2, "S2"),
        "glad": (2, "S2"),
    }
    # times are the provider's, untouched: timeline time, as for one track
    assert words[2]["start_time"] == 2.0 and words[4]["end_time"] == 4.2
    assert done["audio_tracks"] == [1, 2] and done["audio_track"] == 1
    assert [t["track"] for t in done["multitrack"]["tracks"]] == [1, 2]
    assert done["scrubbed"]  # the chain went on to the scrubber

    # the provider got the effective model and language, per track
    assert sorted(c["wav"] for c in stt_calls) == ["track_A1.wav", "track_A2.wav"]
    assert {(c["provider"], c["model"], c["lang"]) for c in stt_calls} == {
        ("deepgram", registry.default_model("deepgram"), registry.default_language("deepgram"))
    }

    # audio cues are measured on one track, so a two-track run says they were not computed
    assert any(u["what"] == "audio cues" and "multi-track" in u["why"] for u in done["unverified"])
    assert "audio_cues" not in {e["stage"] for e in done["events"]}

    # Resolve was touched only from the named sections, and not from under slow work
    sections = SECTIONS | {"_track_name"}  # the track names, read with the track items
    ran = analyze_env.calls[setup_calls:]
    assert ran, "the recording fake saw no Resolve call"
    outside = [(n, f[:6]) for n, f in ran if not sections & set(f)]
    assert outside == [], outside
    assert [(n, f[:6]) for n, f in ran if SLOW & set(f)] == []


def test_a_track_with_nothing_to_read_is_reported_not_dropped(analyze_env, monkeypatch):  # noqa: F811
    from cutmaster_ai import resolve

    _, project, _ = resolve._boilerplate()
    tl = project.GetTimelineByIndex(1)._inner
    tl.tracks["audio"].append([])  # A2 exists and is empty
    _two_track_stt(monkeypatch)

    run = state.new_run("Cut")
    state.save(run)
    asyncio.run(
        pipeline.run_analyze(run["run_id"], "Cut", stt_provider="deepgram", audio_tracks=[1, 2])
    )
    done = state.load(run["run_id"])
    assert done["status"] == "done", done.get("error")
    assert {w["track"] for w in done["transcript"]} == {1}
    assert "2" in done["multitrack"]["left_out"]
    assert any(u["what"] == "audio track A2" for u in done["unverified"])


def test_a_multi_track_failure_halts_the_run_with_a_named_error(analyze_env, monkeypatch):  # noqa: F811
    def refuse(*_a, **_k):
        raise RuntimeError("deepgram said no")

    monkeypatch.setattr(stt_base, "transcribe_audio", refuse)
    run = state.new_run("Cut")
    state.save(run)
    from cutmaster_ai import resolve

    _add_second_dialogue_track(resolve._boilerplate()[1])
    asyncio.run(
        pipeline.run_analyze(run["run_id"], "Cut", stt_provider="deepgram", audio_tracks=[1, 2])
    )
    done = state.load(run["run_id"])
    assert done["status"] == "failed" and done["error"] == "multitrack_stt_failed"


def test_one_listed_track_is_the_same_as_audio_track(analyze_env, monkeypatch):  # noqa: F811
    stt_calls = _two_track_stt(monkeypatch)
    # the fixture's own concat stub answers the single-track path; the multitrack one is unused
    run = state.new_run("Cut")
    state.save(run)
    asyncio.run(
        pipeline.run_analyze(run["run_id"], "Cut", stt_provider="deepgram", audio_tracks=[1])
    )
    done = state.load(run["run_id"])
    assert done["status"] == "done", done.get("error")
    assert "audio_tracks" not in done and "multitrack" not in done
    assert done["audio_track"] == 1
    assert stt_calls == []


# --- the model and language reach the per-clip cache key (L8-E-024) ---------------------------


def test_per_clip_stt_gets_the_effective_model_and_language(analyze_env, monkeypatch):  # noqa: F811
    from cutmaster_ai.cutmaster.stt import per_clip

    seen: dict = {}

    async def fake(specs, **kw):
        seen.update(kw)
        return [{"word": "hi", "start_time": 0.0, "end_time": 0.2, "speaker_id": "S1"}], {
            "cache_hits": 0,
            "cache_misses": 1,
            "dropped": 0,
        }

    monkeypatch.setattr(per_clip, "transcribe_per_clip", fake)
    run = state.new_run("Cut")
    state.save(run)
    asyncio.run(
        pipeline.run_analyze(
            run["run_id"], "Cut", per_clip_stt=True, stt_provider="deepgram", stt_language="de"
        )
    )
    assert seen["provider"] == "deepgram"
    assert seen["language"] == "de"  # the caller's choice wins
    assert seen["model"] == registry.default_model("deepgram")

    seen.clear()
    run = state.new_run("Cut")
    state.save(run)
    asyncio.run(
        pipeline.run_analyze(run["run_id"], "Cut", per_clip_stt=True, stt_provider="deepgram")
    )
    assert seen["language"] == registry.default_language("deepgram")  # named, so the env counts


def test_a_chosen_model_and_language_reach_the_concatenated_call(analyze_env, monkeypatch):  # noqa: F811
    import cutmaster_ai.cutmaster.stt as stt_mod

    seen: list[tuple] = []

    def fake(wav, model=None, provider=None, language=None):
        seen.append((model, provider, language))
        return TranscriptResponse(
            words=[TranscriptWord(word="hi", speaker_id="S1", start_time=0.1, end_time=0.3)]
        )

    monkeypatch.setattr(stt_mod, "transcribe_audio", fake)
    run = state.new_run("Cut")
    state.save(run)
    asyncio.run(
        pipeline.run_analyze(
            run["run_id"], "Cut", stt_provider="deepgram", stt_model="nova-3", stt_language="fr"
        )
    )
    assert seen == [("nova-3", "deepgram", "fr")]


def test_registry_names_each_providers_default_language():
    from cutmaster_ai.cutmaster.stt import deepgram

    assert registry.default_language("deepgram") == deepgram.DEFAULT_LANGUAGE
    assert registry.default_language("gemini") is None  # takes none
    assert registry.default_language("nope") is None


# --- the audio-cue cache carries a signed meta (L8-E-024) -------------------------------------


def test_audio_cue_cache_entry_is_signed_and_a_changed_gate_or_version_is_a_miss(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(audio_cues, "CACHE_ROOT", tmp_path / "cues")
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"RIFF....")
    sig = audio_cues.gate_signature("tight")
    audio_cues._save_cached(wav, [{"w": 1}], {"gate": None}, sig)
    payload = audio_cues._load_payload(wav, sig)
    assert payload is not None
    assert payload["meta"]["gate"] == sig and payload["meta"]["kind"] == "audio_cues"

    # a stored entry made under other gate parameters does not answer (named in the log)
    path = audio_cues._cache_path(wav, sig)
    stored = json.loads(path.read_text())
    stored["meta"] = cache_sig.build_meta(
        "audio_cues", gate="other|gate", **cache_sig.source_parts(wav)
    )
    path.write_text(json.dumps(stored))
    assert cache_sig.miss_reasons(stored["meta"], audio_cues._cache_meta(wav, sig)) == [
        "gate_changed"
    ]
    assert audio_cues._load_payload(wav, sig) is None

    # an entry from before signatures is a miss, and so is a bump of the schema version
    del stored["meta"]
    path.write_text(json.dumps(stored))
    assert audio_cues._load_payload(wav, sig) is None
    audio_cues._save_cached(wav, [{"w": 1}], {}, sig)
    assert audio_cues._load_payload(wav, sig) is not None
    monkeypatch.setattr(cache_sig, "SCHEMA_VERSION", cache_sig.SCHEMA_VERSION + 1)
    assert audio_cues._load_payload(wav, sig) is None


# --- the snapper reads the raw words (L8-E-012) -----------------------------------------------


def _w(word, a, b):
    return {"word": word, "start_time": a, "end_time": b, "speaker_id": "S1"}


def test_snap_never_runs_into_a_filler_the_scrubber_took_out():
    raw = [_w("hello", 1.0, 1.4), _w("um", 1.5, 1.8), _w("there", 2.6, 3.0)]
    scrubbed = [raw[0], raw[2]]
    seg = [CutSegment(start_s=1.0, end_s=1.4)]

    run = {"transcript": raw, "scrubbed": scrubbed}
    offsets = cuts.snap_run_plan(run, seg, 24.0)
    assert offsets[0]["end"]["new_s"] < 1.5  # stays out of the "um"

    # the same plan scored on the scrubbed words alone is free to move into it
    alone = cuts.snap_run_plan({"scrubbed": scrubbed}, seg, 24.0)
    assert alone[0]["end"]["new_s"] >= 1.5


# --- the MCP server counts its own calls (L9-E-009) -------------------------------------------


def test_the_mcp_entry_point_installs_the_sqlite_usage_sink(tmp_path, monkeypatch):
    import cutmaster_ai
    from cutmaster_ai.intelligence import llm
    from cutmaster_ai.migrations.usage import read_usage

    db = tmp_path / "state.db"
    monkeypatch.setenv("CUTMASTER_PANEL_DB", str(db))
    monkeypatch.setattr(sys, "argv", ["cutmaster-ai"])
    ran = []
    monkeypatch.setattr(cutmaster_ai.mcp, "run", lambda *a, **k: ran.append(1))
    llm.set_usage_sink(None)
    try:
        cutmaster_ai.main()
        assert ran == [1]
        llm.report_usage("director", "gemini", "m1", tokens_in=10, tokens_out=2)
        llm.report_usage("stt", "deepgram", "nova-3", units={"est_cost_usd": 0.01})
        totals = read_usage(db_path=str(db))
        assert totals["today"]["calls"] == 2 and totals["today"]["input_tokens"] == 10
    finally:
        llm.set_usage_sink(None)


def test_installing_the_sink_loads_neither_fastapi_nor_numpy():
    """(``uvicorn`` and ``sse_starlette`` come with FastMCP at the base import; not asserted.)"""
    code = (
        "import sys\n"
        "import cutmaster_ai\n"
        "cutmaster_ai._install_usage_sink()\n"
        "bad = [m for m in ('fastapi', 'numpy') if m in sys.modules]\n"
        "print(bad)\n"
    )
    out = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=120
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"


def test_a_database_that_cannot_be_opened_never_stops_the_server(tmp_path, monkeypatch):
    import cutmaster_ai
    from cutmaster_ai.intelligence import llm

    monkeypatch.setenv("CUTMASTER_PANEL_DB", str(tmp_path / "file" / "sub" / "state.db"))
    (tmp_path / "file").write_text("a file where a directory should be")
    llm.set_usage_sink(None)
    try:
        cutmaster_ai._install_usage_sink()
        llm.report_usage("director", "gemini", "m1", tokens_in=1)  # the sink swallows the failure
    finally:
        llm.set_usage_sink(None)


@pytest.fixture(autouse=True)
def _no_leaked_sink():
    yield
    from cutmaster_ai.intelligence import llm

    llm.set_usage_sink(None)
