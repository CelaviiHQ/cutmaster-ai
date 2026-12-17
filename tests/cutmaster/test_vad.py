"""L8-E-010: voice-activity silence (utils/vad.py) and its wiring into the audio cues.

Offline: the model is replaced by a fake that scores a known layout, so no model is installed or
downloaded. The post-processing, the WAV reading, the method choice, the fallback, the cache and
the padding-bias fix of ``calibrate_gate`` are what is tested here.
"""

from __future__ import annotations

import importlib.util
import math
import random
import sys
import wave

import pytest

from cutmaster_ai.cutmaster.analysis import audio_cues
from cutmaster_ai.cutmaster.analysis.cut_snap import snap_plan_boundaries
from cutmaster_ai.cutmaster.analysis.dead_space import plan_dead_space_markers
from cutmaster_ai.cutmaster.media import tools
from cutmaster_ai.cutmaster.media.silence_gate import (
    DIGITAL_SILENCE_DB,
    GATE_MIN_DB,
    GateResult,
    calibrate_gate,
    spans_below_gate,
)
from cutmaster_ai.utils import vad

RATE = 16000


# ---------------------------------------------------------------------------
# Pure post-processing
# ---------------------------------------------------------------------------


def _track(layout, total_s, window_s=vad.WINDOW_S):
    """Probability per window: 0.9 inside a ``layout`` span, 0.05 outside."""
    n = int(round(total_s / window_s))
    return [0.9 if any(a <= i * window_s < b for a, b in layout) else 0.05 for i in range(n)]


def test_probs_to_spans_finds_the_layout_widened_by_the_pad():
    probs = _track([(1.0, 2.0), (4.0, 5.0)], 6.0)
    spans = vad.probs_to_spans(probs, duration_s=6.0)
    assert len(spans) == 2
    for (a, b), (ea, eb) in zip(spans, [(1.0, 2.0), (4.0, 5.0)], strict=True):
        assert a == pytest.approx(ea - vad.SPEECH_PAD_S, abs=vad.WINDOW_S)
        assert b == pytest.approx(eb + vad.SPEECH_PAD_S, abs=vad.WINDOW_S)


def test_a_short_gap_inside_a_phrase_joins_and_a_click_is_dropped():
    probs = _track([(1.0, 1.6), (1.65, 2.5), (4.0, 4.05)], 6.0)  # 50 ms gap; 50 ms click
    spans = vad.probs_to_spans(probs, duration_s=6.0)
    assert len(spans) == 1
    assert spans[0][0] < 1.0 and spans[0][1] > 2.4


def test_hysteresis_keeps_a_probability_hovering_between_the_thresholds_as_one_span():
    probs = [0.9] + [0.4] * 20 + [0.9] * 10 + [0.05] * 20  # 0.4 is under 0.5 but over 0.35
    spans = vad.probs_to_spans(probs, duration_s=len(probs) * vad.WINDOW_S)
    assert len(spans) == 1


def test_spans_are_clamped_to_the_file_and_merge_when_padding_touches():
    probs = _track([(0.0, 0.5), (0.58, 1.2)], 1.5)  # 80 ms gap > 100 ms? no: joined only if < 0.1
    spans = vad.probs_to_spans(probs, duration_s=1.5)
    assert spans[0][0] == 0.0
    assert all(b <= 1.5 for _, b in spans)
    assert len(spans) == 1  # the gap is under MIN_GAP_S (joined) or closed by the padding


def test_silences_between_is_the_complement_with_a_minimum():
    sil = vad.silences_between([(1.0, 2.0), (2.1, 3.0)], 5.0, min_duration_s=0.3)
    assert sil == [(0.0, 1.0), (3.0, 5.0)]  # the 0.1 s gap is under the minimum
    assert vad.silences_between([], 2.0, min_duration_s=0.3) == [(0.0, 2.0)]
    assert vad.silences_between([(0.0, 2.0)], 2.0) == []


# ---------------------------------------------------------------------------
# Optional dependency
# ---------------------------------------------------------------------------


def test_missing_backend_raises_with_the_install_line(monkeypatch):
    monkeypatch.setitem(sys.modules, "pysilero_vad", None)  # import raises ImportError
    with pytest.raises(vad.VadUnavailable) as e:
        vad.speech_probabilities(b"\x00" * 2048)
    assert "cutmaster-ai[vad]" in e.value.remediation
    assert e.value.code == "VAD_UNAVAILABLE"


def test_status_names_what_is_missing(monkeypatch):
    monkeypatch.undo()  # drop the conftest's pin: ask the real probe
    monkeypatch.setattr("importlib.util.find_spec", lambda name, *a, **k: None)
    assert vad.vad_status() == {
        "available": False,
        "missing": ["pysilero-vad"],
        "model": vad.MODEL_NAME,
    }


# ---------------------------------------------------------------------------
# Synthetic audio: voiced tones for speech, uniform noise for the room
# ---------------------------------------------------------------------------


def _write(path, segments, seed=1):
    """``segments``: ``(seconds, kind, level)``; kind ``speech`` (voiced tones), ``noise`` or ``zero``."""
    rng = random.Random(seed)
    frames = bytearray()
    t = 0
    for seconds, kind, level in segments:
        for i in range(round(seconds * RATE)):
            if kind == "speech":
                x = sum(
                    math.sin(2 * math.pi * f * (t + i) / RATE) / k
                    for k, f in enumerate((180, 360, 540), 1)
                )
                v = level * x * (0.6 + 0.4 * math.sin(2 * math.pi * 4 * (t + i) / RATE))
            elif kind == "noise":
                v = level * rng.uniform(-1, 1)
            else:
                v = 0.0
            frames += int(max(-1, min(1, v)) * 32767).to_bytes(2, "little", signed=True)
        t += round(seconds * RATE)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(bytes(frames))
    return path


def _word(start, end, text="w"):
    return {"word": text, "start_time": start, "end_time": end, "speaker_id": "S1"}


# speech 0-1, room 1-2, speech 2-3, room 3-4, speech 4-5
WORDS = [_word(0.0, 1.0), _word(2.0, 3.0), _word(4.0, 5.0)]
LAYOUT = [(0.0, 1.0), (2.0, 3.0), (4.0, 5.0)]


class FakeModel:
    """Stands in for ``speech_probabilities``: scores ``layout`` from the PCM length alone."""

    def __init__(self, layout=LAYOUT, fail=None):
        self.layout, self.fail, self.calls = layout, fail, 0

    def __call__(self, pcm: bytes):
        self.calls += 1
        if self.fail:
            raise self.fail
        return _track(self.layout, len(pcm) / 2 / RATE)


@pytest.fixture
def fake_vad(monkeypatch):
    """The model is installed and is the fake."""
    model = FakeModel()
    monkeypatch.setattr(
        vad,
        "vad_status",
        lambda: {"available": True, "missing": [], "model": vad.MODEL_NAME},
    )
    monkeypatch.setattr(vad, "speech_probabilities", model)
    return model


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(audio_cues, "CACHE_ROOT", tmp_path / "cache")
    return tmp_path


needs_ffmpeg = pytest.mark.skipif(tools.find_tool("ffmpeg") is None, reason="ffmpeg not installed")


def _room(tmp_path, noise_level, name="room.wav"):
    return _write(
        tmp_path / name,
        [
            (1, "speech", 0.25),
            (1, "noise", noise_level),
            (1, "speech", 0.25),
            (1, "noise", noise_level),
            (1, "speech", 0.25),
        ],
    )


def test_detect_speech_reads_the_wav_and_returns_the_layout(fake_vad, tmp_path):
    wav = _room(tmp_path, 0.01)
    found = vad.detect_speech(wav)
    assert found.duration_s == pytest.approx(5.0)
    assert len(found.spans) == 3
    assert found.spans[1][0] == pytest.approx(2.0 - vad.SPEECH_PAD_S, abs=0.04)
    assert found.to_dict()["model"] == vad.MODEL_NAME
    assert fake_vad.calls == 1


def test_detect_speech_on_an_empty_file_is_empty(fake_vad, tmp_path):
    p = tmp_path / "empty.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
    assert vad.detect_speech(p).spans == []


# ---------------------------------------------------------------------------
# Method choice
# ---------------------------------------------------------------------------


def test_auto_falls_back_to_rms_without_the_extra():
    assert audio_cues.resolve_gate_mode("auto") == "rms"
    assert audio_cues.resolve_gate_mode("rms") == "rms"
    assert audio_cues.resolve_gate_mode("fixed") == "fixed"
    with pytest.raises(vad.VadUnavailable):
        audio_cues.resolve_gate_mode("vad")
    with pytest.raises(ValueError):
        audio_cues.resolve_gate_mode("magic")


def test_auto_picks_the_model_when_it_is_installed(fake_vad):
    assert audio_cues.resolve_gate_mode("auto") == "vad"
    assert audio_cues.resolve_gate_mode("rms") == "rms"  # pinned, never the model


def test_cache_signature_changes_with_the_method(fake_vad):
    assert audio_cues.gate_signature("tight", "auto") != audio_cues.gate_signature("tight", "rms")
    assert audio_cues.gate_signature("tight", "auto") == audio_cues.gate_signature("tight", "vad")


# ---------------------------------------------------------------------------
# analyze_audio_cues with the model (real ffmpeg on synthetic audio)
# ---------------------------------------------------------------------------


@needs_ffmpeg
def test_vad_finds_the_silences_in_a_room_the_rms_gate_refuses(fake_vad, cache):
    # Room tone about as loud as the voice: no credible RMS separation at all.
    wav = _room(cache, 0.25)
    rms = audio_cues.analyze_audio_cues(wav, WORDS, gate="rms", use_cache=False)
    assert rms.method == "rms_gate" and rms.gate is not None and not rms.gate.usable
    assert all("is_silence_tail" not in c for c in rms.cues)

    r = audio_cues.analyze_audio_cues(wav, WORDS, use_cache=False)  # auto
    assert r.method == "vad"
    assert len(r.silences) == 2
    (a1, b1), (a2, b2) = r.silences
    assert a1 == pytest.approx(1.0 + vad.SPEECH_PAD_S, abs=0.05)
    assert b1 == pytest.approx(2.0 - vad.SPEECH_PAD_S, abs=0.05)
    assert a2 == pytest.approx(3.0 + vad.SPEECH_PAD_S, abs=0.05)
    assert [c["is_silence_tail"] for c in r.cues] == [True, True, False]
    assert r.unverified == []
    assert len(r.speech) == 3
    assert r.gate is not None  # the RMS calibration is still reported for the envelope consumers
    assert len(r.envelope) > 40


@needs_ffmpeg
def test_vad_ignores_digital_silence_padding_and_noise_alike(fake_vad, cache):
    wav = _write(
        cache / "padded.wav",
        [
            (1, "speech", 0.25),
            (1, "zero", 0),
            (1, "speech", 0.25),
            (1, "noise", 0.1),
            (1, "speech", 0.25),
            (2, "zero", 0),
        ],
    )
    r = audio_cues.analyze_audio_cues(wav, WORDS, use_cache=False)
    assert r.method == "vad"
    assert len(r.silences) == 3  # the zeros, the noise and the pad are all not-speech
    assert r.silences[-1][1] == pytest.approx(7.0, abs=0.05)


@needs_ffmpeg
def test_a_model_failure_in_auto_falls_back_to_the_rms_gate_and_says_so(fake_vad, cache):
    fake_vad.fail = vad.VadUnavailable("model exploded")
    wav = _room(cache, 0.03)
    r = audio_cues.analyze_audio_cues(wav, WORDS, use_cache=False)
    assert r.method == "rms_gate"
    assert len(r.silences) == 2
    assert [u["what"] for u in r.unverified] == ["silence_method"]
    assert "model exploded" in r.unverified[0]["why"]
    with pytest.raises(vad.VadUnavailable):  # asked for by name, it does not hide a failure
        audio_cues.analyze_audio_cues(wav, WORDS, gate="vad", use_cache=False)


@needs_ffmpeg
def test_a_model_that_hears_little_of_a_transcript_says_so(fake_vad, cache):
    wav = _room(cache, 0.03)
    fake_vad.layout = [(0.0, 0.2)]  # it heard 0.3 s; the transcript has 3 s of words
    r = audio_cues.analyze_audio_cues(wav, WORDS, use_cache=False)
    assert r.method == "vad"
    (note,) = [u for u in r.unverified if u["what"] == "silence_method"]
    assert "quiet" in note["why"] and "%" in note["why"]
    fake_vad.layout = LAYOUT  # a healthy file raises nothing
    ok = audio_cues.analyze_audio_cues(wav, WORDS, use_cache=False)
    assert ok.unverified == []
    # no words, no comparison
    assert audio_cues._speech_vs_words([(0.0, 1.0)], []) is None


def test_the_decode_error_keeps_the_end_of_ffmpegs_message_whole():
    err = "x" * 150 + "\n[wav @ 0x1] bad file /tmp/some/long/path.wav: Invalid data found"
    tail = vad._tail(err)
    assert tail.endswith("Invalid data found") and tail.startswith("[wav @")
    assert vad._tail("short") == "short"


@needs_ffmpeg
def test_without_the_extra_the_result_says_rms_gate(cache):
    r = audio_cues.analyze_audio_cues(_room(cache, 0.03), WORDS, use_cache=False)
    assert r.method == "rms_gate"
    assert r.speech == []


@needs_ffmpeg
def test_cache_keeps_the_method_and_does_not_cross_methods(fake_vad, cache):
    wav = _room(cache, 0.25)
    first = audio_cues.analyze_audio_cues(wav, WORDS)
    assert first.method == "vad" and fake_vad.calls == 1
    again = audio_cues.analyze_audio_cues(wav, WORDS)
    assert again.method == "vad" and again.speech == first.speech and fake_vad.calls == 1
    rms = audio_cues.analyze_audio_cues(wav, WORDS, gate="rms")  # a different cache entry
    assert rms.method == "rms_gate" and rms.silences == []


@needs_ffmpeg
def test_a_fallback_is_not_cached_as_the_model_answer(fake_vad, cache):
    wav = _room(cache, 0.25)  # RMS refuses this room; the model does not
    fake_vad.fail = vad.VadUnavailable("flaky")
    first = audio_cues.analyze_audio_cues(wav, WORDS)  # auto, use_cache=True
    assert first.method == "rms_gate" and first.silences == []
    fake_vad.fail = None  # the model works the second time
    second = audio_cues.analyze_audio_cues(wav, WORDS)
    assert second.method == "vad" and len(second.silences) == 2 and fake_vad.calls == 2
    third = audio_cues.analyze_audio_cues(wav, WORDS)  # now it is cached
    assert third.method == "vad" and fake_vad.calls == 2


@needs_ffmpeg
def test_a_cache_entry_from_before_the_method_field_is_not_served(fake_vad, cache):
    import json

    wav = _room(cache, 0.25)
    sig = audio_cues.gate_signature("tight", "auto")
    audio_cues._save_cached(wav, [{"pause_before_ms": 0}] * 3, {"gate": None}, sig)
    path = audio_cues._cache_path(wav, sig)
    payload = json.loads(path.read_text())
    assert payload["schema"] == audio_cues.CACHE_SCHEMA
    payload["schema"] = 2  # what the version before this one wrote: no method, no speech
    path.write_text(json.dumps(payload))
    r = audio_cues.analyze_audio_cues(wav, WORDS, tightness="tight")
    assert r.method == "vad" and fake_vad.calls == 1  # recomputed, not served
    payload = json.loads(path.read_text())
    del payload["method"], payload["speech"]  # a current-schema entry that lacks them
    path.write_text(json.dumps(payload))
    again = audio_cues.analyze_audio_cues(wav, WORDS, tightness="tight")
    assert again.method == "rms_gate" and again.speech == []  # read back with the defaults


def test_a_silence_tail_may_start_before_the_stt_word_end_under_the_model():
    words = [_word(0.0, 2.0)]
    silences = [(1.75, 3.0)]  # speech ended 250 ms before the STT word end (it absorbs the pause)
    assert audio_cues.derive_cues(words, silences, [])[0]["is_silence_tail"] is False
    lead = audio_cues.derive_cues(words, silences, [], tail_lead_s=audio_cues.VAD_TAIL_LEAD_S)
    assert lead[0]["is_silence_tail"] is True
    late = audio_cues.derive_cues(words, [(2.5, 3.5)], [], tail_lead_s=audio_cues.VAD_TAIL_LEAD_S)
    assert late[0]["is_silence_tail"] is False  # the other side keeps its +-0.1 s


@needs_ffmpeg
def test_tails_follow_the_model_when_stt_word_ends_run_late(fake_vad, cache):
    late_words = [_word(0.0, 1.25), _word(2.0, 3.25), _word(4.0, 5.0)]  # ends 250 ms late
    r = audio_cues.analyze_audio_cues(_room(cache, 0.25), late_words, use_cache=False)
    assert r.method == "vad"
    assert [c["is_silence_tail"] for c in r.cues] == [True, True, False]


@needs_ffmpeg
def test_detect_speech_decodes_stereo_48k_wav(fake_vad, tmp_path):
    src = _room(tmp_path, 0.01, "mono16.wav")
    out = tmp_path / "stereo48.wav"
    r = tools.run(
        tools.ffmpeg("-y", "-i", str(src), "-ar", "48000", "-ac", "2", str(out)), 60, "resample"
    )
    assert r.returncode == 0
    found = vad.detect_speech(out)
    assert found.duration_s == pytest.approx(5.0, abs=0.05)
    assert len(found.spans) == 3  # the fake scores the decoded 16 kHz mono PCM


def test_snap_run_plan_reads_the_runs_silence_method():
    from cutmaster_ai.cutmaster.core import cuts

    def run(method):
        return {
            "transcript": WORDS2,
            "audio_gate": UNUSABLE.to_dict(),
            "silences": [[1.0, 3.0]],
            "silence_method": method,
            "tightness": "tight",
        }

    seg = [{"start_s": 3.05, "end_s": 3.5}]
    plain, by_model = run(None), run("vad")
    cuts.snap_run_plan(plain, seg, 24.0)
    cuts.snap_run_plan(by_model, seg, 24.0)
    assert any("no usable silence gate" in u["why"] for u in plain["unverified"])
    assert not any("silence gate" in u["why"] for u in by_model.get("unverified", []))


def test_snap_with_the_model_and_no_pauses_does_not_blame_the_gate():
    out = snap_plan_boundaries(
        [{"start_s": 3.05, "end_s": 3.5}],
        WORDS2,
        fps=24,
        silences=[],
        gate=UNUSABLE,
        silence_method="vad",
    )
    assert out["unverified"] == []


def test_params_signature_carries_the_backend_version(monkeypatch):
    monkeypatch.setattr(vad.importlib.metadata, "version", lambda name: "3.4.1")
    assert "3.4.1" in vad.params_signature()
    monkeypatch.setattr(vad.importlib.metadata, "version", lambda name: "3.5.0")
    assert "3.5.0" in vad.params_signature()


def test_the_remediation_names_the_extra_and_the_mac_intel_gap():
    text = vad.VadUnavailable.remediation
    assert "cutmaster-ai[vad]" in text and "Intel" in text


# ---------------------------------------------------------------------------
# Consumers that need no usable RMS gate under the model
# ---------------------------------------------------------------------------

UNUSABLE = GateResult(
    None, -40.0, -30.0, False, "room tone and speech are only 10.0 dB apart", False, 2, 4
)
WORDS2 = [
    {"word": "Hello", "start_time": 0.0, "end_time": 1.0},
    {"word": "there", "start_time": 3.0, "end_time": 3.5},
]


def test_dead_space_marks_model_silence_even_when_the_rms_gate_is_unusable():
    refused = plan_dead_space_markers(WORDS2, [(1.0, 3.0)], UNUSABLE, "tight", fps=24)
    assert refused["markers"] == [] and refused["skipped"]
    out = plan_dead_space_markers(
        WORDS2, [(1.0, 3.0)], UNUSABLE, "tight", fps=24, silence_method="vad"
    )
    (m,) = out["markers"]
    assert m["color"] == "Red"
    assert m["at_s"] == round(1.0 + 4 / 24, 3)  # the unusable gate's own guard bands
    assert "no speech" in m["note"]
    assert out["cut_records"][0]["evidence"]["marginal"] is False
    no_gate = plan_dead_space_markers(WORDS2, [(1.0, 3.0)], None, "tight", silence_method="vad")
    assert len(no_gate["markers"]) == 1


def test_cut_snap_uses_model_silences_without_a_usable_gate():
    seg = [{"start_s": 3.05, "end_s": 3.5}]
    spans = [(1.0, 3.0)]
    plain = snap_plan_boundaries(seg, WORDS2, fps=24, silences=spans, gate=UNUSABLE)
    assert any("no usable silence gate" in u["why"] for u in plain["unverified"])
    by_model = snap_plan_boundaries(
        seg, WORDS2, fps=24, silences=spans, gate=UNUSABLE, silence_method="vad"
    )
    assert by_model["unverified"] == []


# ---------------------------------------------------------------------------
# The padding bias of the RMS gate (measured on real speech: gate -52.8 -> -59.9 dB)
# ---------------------------------------------------------------------------


def _speech_envelope(room_db, speech_db, n=200, pause_every=20, pause_len=5):
    out = []
    for i in range(n):
        in_pause = (i % pause_every) >= (pause_every - pause_len)
        out.append((room_db if in_pause else speech_db) + (i % 3) * 0.5)
    return out


def test_digital_silence_padding_does_not_move_the_gate():
    env = _speech_envelope(-55.0, -20.0)
    base = calibrate_gate(env)
    padded = calibrate_gate(env + [-100.0] * 25)  # 11% of the windows are timeline gap
    assert base.usable and padded.usable
    assert padded.gate_db == base.gate_db
    assert padded.trough_db == base.trough_db
    # Before the fix the 3rd percentile fell to -100 and the gate to the -60 dB floor.
    assert padded.gate_db > GATE_MIN_DB + 5


def test_a_gap_in_the_middle_of_the_timeline_is_padding_too():
    env = _speech_envelope(-55.0, -20.0)
    padded = env[:80] + [-100.0] * 15 + env[80:]  # a 1.5 s timeline gap between two items
    assert calibrate_gate(padded).gate_db == calibrate_gate(env).gate_db


def test_a_hard_gated_mic_keeps_its_between_phrase_zeros_as_room_tone():
    """Speech spans 26 dB at 100 ms and the mic is gated to exact zeros between phrases.

    Dropping those zeros moved a simulated gate from -50 to -27 dB and called 47 s of quiet speech
    silent (reviewer simulation); only zero runs touching an end or of 1 s or more are padding.
    """
    rng = random.Random(0)
    env: list[tuple[float, float]] = []
    t = 0.0
    for _ in range(30):
        for _ in range(rng.randint(15, 40)):
            env.append((round(t, 1), rng.uniform(-42, -16)))
            t += 0.1
        for _ in range(rng.randint(4, 9)):  # 0.4 - 0.9 s of exact zero
            env.append((round(t, 1), -100.0))
            t += 0.1
    g = calibrate_gate(env, "tight")
    assert g.usable and g.trough_db == -100.0
    assert g.gate_db == pytest.approx(-50.2, abs=1.0)
    silent = sum(b - a for a, b in spans_below_gate(env, g.gate_db, min_duration_s=0.3))
    zeros = sum(0.1 for _, db in env if db <= DIGITAL_SILENCE_DB)
    assert silent == pytest.approx(zeros, rel=0.05)  # the zeros, not the quiet speech


# ---------------------------------------------------------------------------
# The real model (skipped unless the [vad] extra is installed)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    importlib.util.find_spec("pysilero_vad") is None, reason="pip install 'cutmaster-ai[vad]'"
)
def test_the_real_model_scores_one_probability_per_window_and_calls_silence_not_speech():
    pcm = b"\x00" * (RATE * 2 * 2)  # 2 s of digital silence
    probs = vad.speech_probabilities(pcm)
    assert len(probs) == math.ceil(RATE * 2 / vad.WINDOW_SAMPLES)  # the last one zero-padded
    assert all(0.0 <= p <= 1.0 for p in probs)
    assert max(probs) < 0.5
    assert vad.probs_to_spans(probs) == []
