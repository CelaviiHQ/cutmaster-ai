"""D3: Deepgram diarize_model=v2 replaces the deprecated diarize=true; speaker_confidence is kept."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import wave

import httpx
import pytest

from cutmaster_ai.cutmaster.core import cache_sig
from cutmaster_ai.cutmaster.stt import deepgram, per_clip, registry
from cutmaster_ai.cutmaster.stt.base import TranscriptWord


def _wav(path):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 1600)
    return path


def _post_params(monkeypatch, tmp_path, **kwargs):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "dg_xxx")
    seen: dict = {}

    class Ok:
        status_code = 200

        def json(self):
            word = {
                "word": "hi",
                "start": 0.1,
                "end": 0.3,
                "speaker": 1,
                "confidence": 0.9,
                "speaker_confidence": 0.77,
            }
            return {"results": {"channels": [{"alternatives": [{"words": [word]}]}]}}

    def post(url, params=None, **kw):
        seen.update(params)
        return Ok()

    monkeypatch.setattr(httpx, "post", post)
    resp = deepgram.transcribe(_wav(tmp_path / "a.wav"), **kwargs)
    return seen, resp


def test_request_uses_diarize_model_v2_and_never_diarize(monkeypatch, tmp_path):
    monkeypatch.delenv("CUTMASTER_DEEPGRAM_DIARIZE_MODEL", raising=False)
    params, _ = _post_params(monkeypatch, tmp_path)
    assert params["diarize_model"] == "v2"
    assert "diarize" not in params


def test_env_overrides_the_diarize_model(monkeypatch, tmp_path):
    monkeypatch.setenv("CUTMASTER_DEEPGRAM_DIARIZE_MODEL", "latest")
    params, _ = _post_params(monkeypatch, tmp_path)
    assert params["diarize_model"] == "latest"
    monkeypatch.setenv("CUTMASTER_DEEPGRAM_DIARIZE_MODEL", "  ")
    assert deepgram.diarize_model() == "v2"


def test_diarize_false_sends_neither(monkeypatch, tmp_path):
    params, _ = _post_params(monkeypatch, tmp_path, diarize=False)
    assert "diarize" not in params and "diarize_model" not in params


def test_mapping_keeps_speaker_confidence(monkeypatch, tmp_path):
    _, resp = _post_params(monkeypatch, tmp_path)
    w = resp.words[0]
    assert w.speaker_id == "S2"
    assert w.confidence == pytest.approx(0.9)
    assert w.speaker_confidence == pytest.approx(0.77)


def test_word_without_speaker_confidence_maps_to_none():
    payload = {
        "results": {
            "channels": [
                {
                    "alternatives": [
                        {"words": [{"word": "a", "start": 0.0, "end": 0.2, "speaker": 0}]}
                    ]
                }
            ]
        }
    }
    assert deepgram._map_deepgram_words(payload)[0].speaker_confidence is None


def test_old_cached_words_still_load_without_speaker_confidence():
    old = {"word": "x", "speaker_id": "S1", "start_time": 0.0, "end_time": 0.1, "confidence": 0.9}
    assert TranscriptWord(**old).speaker_confidence is None


def _spec(tmp_path):
    return per_clip.ClipAudioSpec(
        item_index=0,
        source_name="a.mov",
        source_path=str(tmp_path / "a.mov"),
        source_in_frame=0,
        source_out_frame=48,
        timeline_offset_s=0.0,
        duration_s=2.0,
        segments=[(str(tmp_path / "a.mov"), 0.0, 2.0)],
    )


def test_per_clip_cache_meta_carries_the_diarize_model(monkeypatch, tmp_path):
    spec = _spec(tmp_path)
    monkeypatch.delenv("CUTMASTER_DEEPGRAM_DIARIZE_MODEL", raising=False)
    v2 = per_clip.cache_meta(spec, "deepgram", "nova-3", "en")
    assert v2["diarize_model"] == "v2"
    monkeypatch.setenv("CUTMASTER_DEEPGRAM_DIARIZE_MODEL", "v1")
    v1 = per_clip.cache_meta(spec, "deepgram", "nova-3", "en")
    assert v1["signature"] != v2["signature"]
    assert cache_sig.miss_reasons(v1, v2) == ["diarize_model_changed"]


def test_gemini_cache_signature_is_unchanged_by_the_diarize_model(tmp_path):
    # a provider with no diarizer leaves the part out, so its existing entries keep hitting
    spec = _spec(tmp_path)
    meta = per_clip.cache_meta(spec, "gemini", "m", None)
    assert "diarize_model" not in meta


def test_a_cache_entry_from_before_the_diarize_model_is_a_legacy_hit(monkeypatch, tmp_path):
    """Nobody pays again for a transcript that was fine: it is served, flagged legacy."""
    monkeypatch.delenv("CUTMASTER_DEEPGRAM_DIARIZE_MODEL", raising=False)
    spec = _spec(tmp_path)
    old_meta = cache_sig.build_meta(
        "per_clip_stt", provider="deepgram", model="nova-3", language="en"
    )
    per_clip.save_cached_words(spec, [{"word": "x"}], tmp_path, old_meta)
    current = per_clip.cache_meta(spec, "deepgram", "nova-3", "en")
    assert per_clip.load_cached_entry(spec, tmp_path, current) == ([{"word": "x"}], True)
    assert per_clip.load_cached_words(spec, tmp_path, current) == [{"word": "x"}]


def test_a_different_stored_diarize_model_is_a_miss_with_the_reason(monkeypatch, tmp_path, caplog):
    monkeypatch.delenv("CUTMASTER_DEEPGRAM_DIARIZE_MODEL", raising=False)
    spec = _spec(tmp_path)
    monkeypatch.setenv("CUTMASTER_DEEPGRAM_DIARIZE_MODEL", "v1")
    per_clip.save_cached_words(
        spec, [{"word": "x"}], tmp_path, per_clip.cache_meta(spec, "deepgram", "nova-3", "en")
    )
    monkeypatch.setenv("CUTMASTER_DEEPGRAM_DIARIZE_MODEL", "v2")
    current = per_clip.cache_meta(spec, "deepgram", "nova-3", "en")
    with caplog.at_level(logging.INFO, logger="cutmaster-ai.cutmaster.cache_sig"):
        assert per_clip.load_cached_entry(spec, tmp_path, current) == (None, False)
    assert "diarize_model_changed" in caplog.text


def test_a_legacy_entry_with_another_difference_is_still_a_miss(monkeypatch, tmp_path):
    monkeypatch.delenv("CUTMASTER_DEEPGRAM_DIARIZE_MODEL", raising=False)
    spec = _spec(tmp_path)
    old_meta = cache_sig.build_meta(
        "per_clip_stt", provider="deepgram", model="nova-2", language="en"
    )
    per_clip.save_cached_words(spec, [{"word": "x"}], tmp_path, old_meta)
    current = per_clip.cache_meta(spec, "deepgram", "nova-3", "en")
    assert per_clip.load_cached_entry(spec, tmp_path, current) == (None, False)


def test_stats_count_legacy_hits_and_refresh_transcribes_again(monkeypatch, tmp_path):
    import asyncio

    monkeypatch.delenv("CUTMASTER_DEEPGRAM_DIARIZE_MODEL", raising=False)
    spec = _spec(tmp_path)
    old_meta = cache_sig.build_meta(
        "per_clip_stt", provider="deepgram", model="nova-3", language="en"
    )
    word = {"word": "x", "speaker_id": "S1", "start_time": 0.0, "end_time": 0.2}
    per_clip.save_cached_words(spec, [word], tmp_path, old_meta)
    calls = []

    def fake(s):
        calls.append(s)
        return [{**word, "speaker_confidence": 0.9}]

    def run(**kw):
        return asyncio.run(
            per_clip.transcribe_per_clip(
                [spec],
                cache_root=tmp_path,
                provider="deepgram",
                model="nova-3",
                language="en",
                transcribe_fn=fake,
                **kw,
            )
        )

    _, stats = run()
    assert stats["cache_hits"] == 1 and stats.get("legacy_cache_hits") == 1 and calls == []
    stitched, stats = run(refresh=True)
    assert calls and stats["cache_misses"] == 1 and "legacy_cache_hits" not in stats
    assert stitched[0]["speaker_confidence"] == 0.9
    _, stats = run()  # the refreshed entry now carries the diarize model: a plain hit
    assert stats["cache_hits"] == 1 and "legacy_cache_hits" not in stats


def test_the_diarize_model_env_is_validated(monkeypatch):
    monkeypatch.setenv("CUTMASTER_DEEPGRAM_DIARIZE_MODEL", "v3")
    with pytest.raises(ValueError, match="v1, v2, latest"):
        deepgram.diarize_model()
    for ok in ("v1", "v2", "latest"):
        monkeypatch.setenv("CUTMASTER_DEEPGRAM_DIARIZE_MODEL", ok)
        assert deepgram.diarize_model() == ok


def test_stitch_passes_speaker_confidence_through(tmp_path):
    words = [
        {
            "word": "a",
            "speaker_id": "S2",
            "start_time": 0.0,
            "end_time": 0.2,
            "confidence": 0.9,
            "speaker_confidence": 0.8,
        },
        {"word": "b", "speaker_id": "S1", "start_time": 0.3, "end_time": 0.5},
    ]
    out = per_clip.stitch_transcripts([_spec(tmp_path)], [words])
    assert out[0]["speaker_confidence"] == 0.8
    assert "speaker_confidence" not in out[1]


def test_chat_cache_path_depends_on_the_diarize_model(monkeypatch, tmp_path):
    from cutmaster_ai.cutmaster.chat import tools

    wav = _wav(tmp_path / "a.wav")
    monkeypatch.delenv("CUTMASTER_DEEPGRAM_DIARIZE_MODEL", raising=False)
    a = tools._stt_cache_path(wav)
    monkeypatch.setenv("CUTMASTER_DEEPGRAM_DIARIZE_MODEL", "v1")
    assert tools._stt_cache_path(wav) != a


def test_the_chat_cache_serves_a_legacy_transcript_and_refresh_buys_it_again(monkeypatch, tmp_path):
    import json as _json

    from cutmaster_ai.cutmaster.chat import tools
    from cutmaster_ai.cutmaster.core import state

    monkeypatch.setattr(state, "RUN_ROOT", tmp_path / "runs")
    monkeypatch.delenv("CUTMASTER_DEEPGRAM_DIARIZE_MODEL", raising=False)
    wav = _wav(tmp_path / "a.wav")
    old = tools._stt_cache_path(wav, legacy=True)
    assert old != tools._stt_cache_path(wav)
    old.parent.mkdir(parents=True)
    legacy_word = {"word": "old", "speaker_id": "S1", "start_time": 0.0, "end_time": 0.2}
    old.write_text(_json.dumps({"words": [legacy_word]}))
    bought = []

    def transcribe(path):
        bought.append(path)
        return [{**legacy_word, "word": "new", "speaker_confidence": 0.9}]

    monkeypatch.setattr(tools, "_transcribe_words", transcribe)
    assert tools._stt_cached(wav)
    hits, legacy = [], []
    assert tools._cached_transcribe(hits, legacy)(wav)[0]["word"] == "old"
    assert hits == [True] and legacy == [True] and bought == []  # a hit: nothing bought
    hits, legacy = [], []
    assert tools._cached_transcribe(hits, legacy, refresh=True)(wav)[0]["word"] == "new"
    assert hits == [False] and legacy == [] and len(bought) == 1
    hits, legacy = [], []  # the refreshed entry is the current key; a plain call now hits it
    assert tools._cached_transcribe(hits, legacy)(wav)[0]["word"] == "new"
    assert hits == [True] and legacy == []


def test_a_pinned_diarize_model_does_not_take_a_legacy_transcript(monkeypatch, tmp_path):
    import json as _json

    from cutmaster_ai.cutmaster.chat import tools
    from cutmaster_ai.cutmaster.core import state

    monkeypatch.setattr(state, "RUN_ROOT", tmp_path / "runs")
    monkeypatch.delenv("CUTMASTER_DEEPGRAM_DIARIZE_MODEL", raising=False)
    wav = _wav(tmp_path / "a.wav")
    old = tools._stt_cache_path(wav, legacy=True)
    old.parent.mkdir(parents=True)
    word = {"word": "old", "speaker_id": "S1", "start_time": 0.0, "end_time": 0.2}
    old.write_text(_json.dumps({"words": [word]}))
    monkeypatch.setattr(tools, "_transcribe_words", lambda p: [{**word, "word": "new"}])
    assert tools._stt_cached(wav)
    monkeypatch.setenv("CUTMASTER_DEEPGRAM_DIARIZE_MODEL", "v1")  # the user asked for v1 by name
    assert not tools._stt_cached(wav)
    hits, legacy = [], []
    assert tools._cached_transcribe(hits, legacy)(wav)[0]["word"] == "new"
    assert hits == [False] and legacy == []

    spec = _spec(tmp_path)
    old_meta = cache_sig.build_meta(
        "per_clip_stt", provider="deepgram", model="nova-3", language="en"
    )
    per_clip.save_cached_words(spec, [{"word": "x"}], tmp_path, old_meta)
    current = per_clip.cache_meta(spec, "deepgram", "nova-3", "en")
    assert per_clip.load_cached_entry(spec, tmp_path, current) == (None, False)
    monkeypatch.delenv("CUTMASTER_DEEPGRAM_DIARIZE_MODEL")
    current = per_clip.cache_meta(spec, "deepgram", "nova-3", "en")
    assert per_clip.load_cached_entry(spec, tmp_path, current) == ([{"word": "x"}], True)


def test_a_bad_diarize_model_is_refused_up_front_even_for_an_estimate(monkeypatch):
    from cutmaster_ai.cutmaster.chat import tools

    monkeypatch.setenv("DEEPGRAM_API_KEY", "k")
    monkeypatch.setenv("CUTMASTER_DEEPGRAM_DIARIZE_MODEL", "v9")
    with pytest.raises(tools.CutRefused, match="must be one of v1, v2, latest") as err:
        tools.prepare_cut(estimate_only=True)
    assert err.value.code == "BAD_DIARIZE_MODEL"


def test_doctor_reports_a_bad_diarize_model_with_the_same_words():
    from tests.test_v7_doctor import Fake

    from cutmaster_ai import doctor

    rows = {
        c.name: c for c in doctor.run_checks(Fake(env={"CUTMASTER_DEEPGRAM_DIARIZE_MODEL": "v9"}))
    }
    row = rows["deepgram diarize model"]
    assert row.status == "warn" and "must be one of v1, v2, latest" in row.detail
    ok = {c.name for c in doctor.run_checks(Fake(env={"CUTMASTER_DEEPGRAM_DIARIZE_MODEL": "v1"}))}
    assert "deepgram diarize model" not in ok


def test_registry_reports_the_diarize_model():
    assert registry.default_diarize_model("deepgram") == "v2"
    assert registry.default_diarize_model("gemini") is None
    assert registry.default_diarize_model("nobody") is None


# --- gated live: costs well under one cent (about 24 s of audio) ----------------------------------

_LINES = (
    (
        "Samantha",
        "S1",
        "Welcome back to the show everyone, today we are building a small workshop.",
    ),
    (
        "Daniel",
        "S2",
        "Thanks for having me, it is great to be here and I have looked forward to it.",
    ),
    ("Samantha", "S1", "Let us start with the basics, what is the first tool you would buy?"),
    (
        "Daniel",
        "S2",
        "Honestly a good workbench, because everything else depends on a solid surface.",
    ),
)


@pytest.mark.skipif(
    os.environ.get("CUTMASTER_LIVE_DEEPGRAM") != "1" or shutil.which("say") is None,
    reason="set CUTMASTER_LIVE_DEEPGRAM=1 (macOS `say` builds the dialogue; Deepgram bills cents)",
)
def test_live_two_voices_get_two_speakers_with_confidence_and_turns_within_0_3_s(tmp_path):
    from cutmaster_ai.cutmaster.analysis.speaker_turns import turns_from_words

    rate, cursor, truth, chunks = 16000, 1.0, [], []
    for voice, speaker, text in _LINES:
        line = tmp_path / f"{speaker}.wav"
        subprocess.run(
            ["say", "-v", voice, "-o", str(line), "--data-format=LEI16@16000", text], check=True
        )
        with wave.open(str(line)) as w:
            pcm = w.readframes(w.getnframes())
        seconds = len(pcm) / 2 / rate
        chunks.append((cursor, pcm))
        truth.append({"speaker": speaker, "start_s": cursor, "end_s": cursor + seconds})
        cursor += seconds + 0.8
    total = bytearray(int((cursor + 1) * rate) * 2)
    for at, pcm in chunks:
        o = int(at * rate) * 2
        total[o : o + len(pcm)] = pcm
    wav = tmp_path / "dialogue.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(total))

    words = deepgram.transcribe(wav).words
    assert {w.speaker_id for w in words} == {"S1", "S2"}
    assert all(w.speaker_confidence is not None for w in words)
    turns = turns_from_words([w.model_dump() for w in words])
    assert [t["speaker"] for t in turns] == [t["speaker"] for t in truth]
    for got, want in zip(turns, truth, strict=True):
        assert abs(got["start_s"] - want["start_s"]) <= 0.3
