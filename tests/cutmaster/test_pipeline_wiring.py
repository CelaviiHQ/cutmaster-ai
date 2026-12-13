"""The detectors' outputs reach the run record (L8-E-006 wiring of E-008, E-010, E-014)."""

from __future__ import annotations

import asyncio

from cutmaster_ai.cutmaster.analysis.audio_cues import AudioCueResult
from cutmaster_ai.cutmaster.analysis.scrubber import ScrubParams
from cutmaster_ai.cutmaster.core import pipeline, state
from cutmaster_ai.cutmaster.media.silence_gate import GateResult


def _w(word, start, end, **kw):
    return {"word": word, "start_time": start, "end_time": end, "speaker_id": "S1", **kw}


async def _emit(*a, **k):
    return None


def test_scrub_stage_writes_records_tightness_and_flags(tmp_path, monkeypatch):
    monkeypatch.setattr(state, "RUN_ROOT", tmp_path)
    run = state.new_run("T")
    words = [_w("um", 0.0, 0.2), _w("very", 0.3, 0.5), _w("very", 0.55, 0.8), _w("good", 0.9, 1.2)]
    asyncio.run(pipeline._scrub_stage(words, ScrubParams(tightness="balanced"), run, _emit))
    kinds = [(r["kind"], r["action"]) for r in run["cut_records"]]
    assert kinds == [("filler", "remove"), ("false_start", "flag")]
    assert {r["evidence"]["stage"] for r in run["cut_records"]} == {"scrubber"}
    assert run["tightness"] == "balanced"
    # a second pass replaces, never duplicates
    asyncio.run(pipeline._scrub_stage(words, ScrubParams(), run, _emit))
    assert len(run["cut_records"]) == 2


def test_take_evidence_comes_from_the_raw_words(tmp_path, monkeypatch):
    monkeypatch.setattr(state, "RUN_ROOT", tmp_path)
    run = state.new_run("T")
    line = " ".join(f"word{i}" for i in range(30))  # takes under 20 words are not compared
    raw = []
    for clip_index, fillers in ((0, 3), (1, 0)):
        t = 0.0
        if fillers:
            for _ in range(fillers):
                raw.append(_w("um", t, t + 0.2, clip_index=clip_index))
                t += 0.3
        for token in line.split():
            raw.append(_w(token, t, t + 0.3, clip_index=clip_index))
            t += 0.35
    asyncio.run(pipeline._take_evidence_stage(raw, run))
    (group,) = run["take_evidence"]
    assert sorted(group["clip_indexes"]) == [0, 1]
    assert group["takes"]["0"]["fillers_per_min"] > group["takes"]["1"]["fillers_per_min"]
    assert group["ranking"][0] == 1  # the clean take ranks first, as evidence only


def test_take_evidence_is_empty_without_duplicate_takes_and_failure_is_unverified(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(state, "RUN_ROOT", tmp_path)
    run = state.new_run("T")
    asyncio.run(pipeline._take_evidence_stage([_w("hello", 0, 1, clip_index=0)], run))
    assert run["take_evidence"] == []
    import cutmaster_ai.cutmaster.analysis.take_dedup as dedup

    monkeypatch.setattr(
        dedup, "detect_take_groups", lambda w: (_ for _ in ()).throw(RuntimeError("x"))
    )
    run2 = state.new_run("T")
    asyncio.run(pipeline._take_evidence_stage([], run2))
    assert run2["unverified"][0]["what"] == "take fluency evidence"


def test_audio_cue_evidence_lands_on_the_run_and_unverified_is_kept(tmp_path, monkeypatch):
    import cutmaster_ai.cutmaster.analysis.audio_cues as ac

    monkeypatch.setattr(state, "RUN_ROOT", tmp_path)
    monkeypatch.setattr(state, "EXTRACT_ROOT", tmp_path / "audio")
    run = state.new_run("T")
    run["tightness"] = "generous"
    state.audio_path_for(run["run_id"]).write_bytes(b"x")
    gate = GateResult(-48.0, -60.0, -20.0, True, "", True, 2, 3)
    seen = {}

    def fake(wav, words, *, tightness=None, gate="auto", use_cache=True):
        seen.update(tightness=tightness, gate=gate)
        return AudioCueResult(
            cues=[{"is_silence_tail": False}] * len(words),
            gate=fake.gate,
            silences=[(1.0, 2.5)],
            envelope=[(0.0, -50.0)],
            unverified=[{"what": "silence_gate", "why": "marginal"}],
        )

    fake.gate = gate
    monkeypatch.setattr(ac, "analyze_audio_cues", fake)
    words = [_w("a", 0, 1), _w("b", 1, 2)]
    asyncio.run(pipeline._audio_cues_stage(None, words, run, _emit))
    assert seen == {"tightness": "generous", "gate": "auto"}
    assert run["audio_gate"]["gate_db"] == -48.0 and run["audio_gate"]["marginal"] is True
    assert run["silences"] == [[1.0, 2.5]] and run["envelope"] == [[0.0, -50.0]]
    assert run["unverified"] == [{"what": "silence_gate", "why": "marginal"}]
    assert len(run["audio_cues"]) == 2
