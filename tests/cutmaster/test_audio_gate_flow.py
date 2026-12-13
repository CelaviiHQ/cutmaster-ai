"""L8-E-010 / E-031 with real ffmpeg on synthetic audio: calibrated gate in the cue stage,
the leaner astats pass, and the cache signature."""

from __future__ import annotations

import math
import random
import wave

import pytest

from cutmaster_ai.cutmaster.analysis import audio_cues
from cutmaster_ai.cutmaster.media import tools

pytestmark = pytest.mark.skipif(tools.find_tool("ffmpeg") is None, reason="ffmpeg not installed")

RATE = 16000


def _write(path, segments, seed=1):
    """``segments``: ``(seconds, kind, level)``; kind ``speech`` (voiced tones) or ``noise``."""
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
            else:
                v = level * rng.uniform(-1, 1)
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


# speech 0-1, room tone 1-2, speech 2-3, room tone 3-4, speech 4-5
WORDS = [_word(0.0, 1.0), _word(2.0, 3.0), _word(4.0, 5.0)]


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(audio_cues, "CACHE_ROOT", tmp_path / "cache")
    return tmp_path


def _room_audio(tmp_path, noise_level):
    return _write(
        tmp_path / "room.wav",
        [
            (1, "speech", 0.25),
            (1, "noise", noise_level),
            (1, "speech", 0.25),
            (1, "noise", noise_level),
            (1, "speech", 0.25),
        ],
    )


def test_calibrated_gate_finds_silence_in_a_noisy_room(cache):
    # Room tone at about -35 dBFS RMS: the fixed -40 dB gate would call it all speech.
    wav = _room_audio(cache, 0.03)
    r = audio_cues.analyze_audio_cues(wav, WORDS, use_cache=False)
    assert r.gate is not None and r.gate.usable
    assert r.gate.gate_db > -40.0
    assert len(r.silences) == 2
    (a1, b1), (a2, b2) = r.silences
    assert a1 == pytest.approx(1.0, abs=0.15) and b1 == pytest.approx(2.0, abs=0.15)
    assert a2 == pytest.approx(3.0, abs=0.15) and b2 == pytest.approx(4.0, abs=0.15)
    assert [c["is_silence_tail"] for c in r.cues] == [True, True, False]
    assert r.unverified == []
    fixed = audio_cues.probe_silences(wav)  # the legacy -40 dB silencedetect
    assert fixed == []  # measured: finds nothing in this room


def test_unusable_gate_leaves_the_silence_flag_unset_and_says_why(cache):
    wav = _write(cache / "flat.wav", [(5, "noise", 0.05)])
    r = audio_cues.analyze_audio_cues(wav, WORDS, use_cache=False)
    assert r.gate is not None and not r.gate.usable
    assert all("is_silence_tail" not in c for c in r.cues)
    assert r.silences == []
    assert [u["what"] for u in r.unverified] == ["silence_gate"]
    assert "not computed" in r.unverified[0]["why"]
    # the pause cues, which need no audio, are still there
    assert r.cues[0]["pause_after_ms"] == 1000


def test_fixed_gate_path_still_uses_silencedetect(cache):
    wav = _write(
        cache / "clean.wav",
        [(1, "speech", 0.25), (1, "noise", 0.0005), (1, "speech", 0.25)],
    )
    r = audio_cues.analyze_audio_cues(wav, WORDS[:2], gate="fixed", use_cache=False)
    assert r.gate is None
    assert len(r.silences) == 1
    assert r.cues[0]["is_silence_tail"] is True


def test_compute_audio_cues_wrapper_returns_the_cue_list(cache):
    wav = _room_audio(cache, 0.03)
    cues = audio_cues.compute_audio_cues(wav, WORDS, use_cache=False)
    assert isinstance(cues, list) and len(cues) == 3


def test_lean_astats_pass_parses_identically_to_the_full_one(cache):
    """E-031: limiting astats/ametadata to one measure must not change a single value."""
    wav = _room_audio(cache, 0.03)
    nsamples = RATE * 100 // 1000
    full = tools.ffmpeg(
        "-i",
        str(wav),
        "-af",
        f"aresample={RATE},asetnsamples=n={nsamples}:p=0,astats=metadata=1:reset=1,"
        "ametadata=mode=print",
        "-f",
        "null",
        "-",
    )
    r = tools.run(full, 60, "full astats")
    old = audio_cues._parse_rms_envelope((r.stdout or "") + "\n" + (r.stderr or ""))
    new = audio_cues.probe_rms_envelope(wav)
    assert len(old) == len(new) > 40
    assert [round(t, 3) for t, _ in old] == [round(t, 3) for t, _ in new]
    assert [round(v, 3) for _, v in old] == [round(v, 3) for _, v in new]


def test_envelope_log_stays_small(cache):
    """The lean pass prints two lines per window, not hundreds of astats keys."""
    wav = _room_audio(cache, 0.03)
    cmd = tools.ffmpeg(
        "-i",
        str(wav),
        "-af",
        "asetnsamples=n=1600:p=0,astats=metadata=1:reset=1:measure_perchannel=none:"
        "measure_overall=RMS_level,ametadata=mode=print:key=lavfi.astats.Overall.RMS_level",
        "-f",
        "null",
        "-",
    )
    r = tools.run(cmd, 60, "lean astats")
    log = (r.stdout or "") + (r.stderr or "")
    assert log.count("RMS_level=") == log.count("pts_time:")
    assert "Min_level" not in log and "DC_offset" not in log


def test_cache_misses_when_the_gate_parameters_change(cache):
    wav = _room_audio(cache, 0.03)
    first = audio_cues.analyze_audio_cues(wav, WORDS, tightness="tight")
    assert audio_cues._load_payload(wav, audio_cues.gate_signature("tight")) is not None
    assert audio_cues._load_payload(wav, audio_cues.gate_signature("generous")) is None
    again = audio_cues.analyze_audio_cues(wav, WORDS, tightness="tight")  # cache hit
    assert again.cues == first.cues
    assert again.gate == first.gate
    assert again.silences == [
        (a, b) for a, b in [(round(a, 3), round(b, 3)) for a, b in first.silences]
    ]
    assert len(again.envelope) == len(first.envelope)
    other = audio_cues.analyze_audio_cues(wav, WORDS, tightness="generous")
    assert other.gate.guard_pre_frames > first.gate.guard_pre_frames


def test_gate_signature_changes_with_every_parameter():
    base = audio_cues.gate_signature("tight")
    assert audio_cues.gate_signature("balanced") != base
    assert audio_cues.gate_signature("tight", "fixed") != base
