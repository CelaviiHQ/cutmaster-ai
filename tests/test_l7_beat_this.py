"""Beat This! beats and downbeats (utils/beat_this.py, beat_this_model.py, model_fetch.py, workflows/beats.py).

Offline: the network is not needed. The postprocessor, the trim, the metre and the dispatcher run on
logit curves the tests draw (no weights); the download runs through a fake opener; the spectrogram
front end is compared with an independent numpy computation and with numbers recorded once from
``torchaudio``. The tests that run the real weights are marked ``real_models`` (set
``CUTMASTER_REAL_MODELS=1`` and download them first: ``cutmaster-ai models fetch beat-this-final0``).
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import os
import shutil
import sys
import types
import urllib.error
import urllib.request

import pytest
from l3_fakes import Clip, Tl, make_world, patch_boilerplate
from test_l7_beats import TL_START, call, clicks, deviations, encode_mp3, grid, write_wav

from cutmaster_ai.errors import InvalidAddress
from cutmaster_ai.utils import beat_this, beats, machine, model_advice, model_fetch, model_register
from cutmaster_ai.workflows import beats as wb

np = pytest.importorskip("numpy")
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
SR = 22050
FPS = 50


@pytest.fixture(autouse=True)
def empty_model_cache(tmp_path, monkeypatch):
    """No weights anywhere: ``auto`` falls back to librosa unless a test says otherwise."""
    monkeypatch.setenv("CUTMASTER_MODEL_CACHE", str(tmp_path / "model-cache"))


# ---------------------------------------------------------------------------
# Logit curves the tests draw
# ---------------------------------------------------------------------------


def curve(n, positions, peak=5.0):
    """Logits with a parabola peaking at each fractional frame in ``positions``; -6 elsewhere."""
    i = np.arange(n)[:, None]
    p = np.asarray(positions, dtype=float)[None, :]
    return (
        np.maximum((peak - 3.0 * (i - p) ** 2).max(axis=1), -6.0) if len(p[0]) else np.full(n, -6.0)
    )


def tone(seconds, amp=0.3):
    t = np.arange(int(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * 220 * t)).astype("float32")


def steady(seconds=20, every=0.5, bars=0, first=0.5):
    """``(audio, beat logits, downbeat logits, beat times)``: a tone, a beat every ``every`` s."""
    y = tone(seconds)
    times = np.arange(first, seconds - 0.5, every)
    n = len(y) // 441 + 1
    down = times[::bars] if bars else []
    return y, curve(n, times * FPS), curve(n, np.asarray(down) * FPS), times


# ---------------------------------------------------------------------------
# Postprocessing
# ---------------------------------------------------------------------------


def test_peaks_are_refined_to_a_fraction_of_a_frame_and_latency_is_subtracted(monkeypatch):
    monkeypatch.setattr(beat_this, "LATENCY_S", 0.0)
    pos = [100.0, 200.3, 300.45]
    out = beat_this.postprocess(curve(600, pos), curve(600, []))
    assert np.allclose(out["beats"] * FPS, pos, atol=1e-6)
    monkeypatch.setattr(beat_this, "LATENCY_S", 0.01)
    shifted = beat_this.postprocess(curve(600, pos), curve(600, []))
    assert np.allclose(out["beats"] - shifted["beats"], 0.01)


def test_a_plateau_and_adjacent_peaks_are_one_beat_and_weak_or_close_peaks_are_not_beats():
    x = np.full(400, -6.0)
    x[100:102] = 4.0  # two equal frames: one beat half a frame between them
    x[200] = -0.5  # under 0.5 probability
    x[300] = 3.0
    x[303] = 5.0  # inside the 7 frame window of a higher peak: not a beat
    out = beat_this.postprocess(x, np.full(400, -6.0))
    frames = np.round((out["beats"] + beat_this.LATENCY_S) * FPS, 2)
    assert list(frames) == [100.5, 303.0]
    assert out["postprocessing"].startswith("peak picking")


def test_a_downbeat_snaps_to_the_nearest_beat_and_two_to_one_beat_count_once():
    beat = curve(500, [100, 150, 200, 250])
    down = curve(500, [151, 249.6, 250.4])  # the last two both belong to the beat at 250
    out = beat_this.postprocess(beat, down)
    assert list(out["down_idx"]) == [1, 3]
    assert out["down_strength"].shape == (2,)


def quiet_ends():
    """30 s: music from 4 s to 24 s, a soft floor 40 dB under it elsewhere, a beat every 0.5 s."""
    n = 30 * SR
    loud = np.zeros(n, dtype="float32")
    loud[int(4 * SR) : int(24 * SR)] = tone(20)
    y = loud + 0.003 * tone(30, 1.0)  # 40 dB under the music, still well over the silence floor
    times = np.arange(0.5, 28.0, 0.5)  # 56 beats; those before 4 s and after 24 s sit in the floor
    return y, times, n // 441 + 1


def test_unsure_beats_in_a_quiet_lead_in_and_tail_are_dropped_but_a_loud_lead_in_is_kept():
    y, times, n = quiet_ends()
    unsure = np.where((times < 4) | (times > 24), 0.5, 5.0)  # logit 0.5: p 0.62
    out = beat_this.postprocess(curve(n, times * FPS, unsure), curve(n, []), y)
    assert out["trimmed"][0] == 7 and out["trimmed"][1] >= 7  # 0.5 to 3.5 s at the start, 24 s on
    assert out["beats"][0] >= 3.9 and out["beats"][-1] <= 24.1
    sure = curve(n, times * FPS)
    full = tone(30)  # loud from the first second: nothing to trim
    kept = beat_this.postprocess(sure, curve(n, []), full)
    assert kept["trimmed"] == (0, 0) and len(kept["beats"]) == len(times)
    short_tail = np.zeros(len(y), dtype="float32")
    short_tail[: int(21 * SR)] = tone(
        21
    )  # three beats (21.5 to 22.5 s) in silence, unsure: dropped
    tail_unsure = np.where(times > 21, 0.5, 5.0)
    tail = beat_this.postprocess(curve(n, times * FPS, tail_unsure), curve(n, []), short_tail)
    assert tail["beats"][-1] <= 21.0 and tail["trimmed"][1] > 0


def test_beats_in_digital_silence_are_dropped_whatever_the_model_is_sure_of():
    n = 30 * SR
    y = np.zeros(n, dtype="float32")
    y[int(10.3 * SR) :] = tone(30 - 10.3)[: n - int(10.3 * SR)]
    y[: int(7 * SR)] += 1e-5 * tone(7, 1.0)  # a hiss no one hears, under -90 dBFS
    times = np.arange(7.3, 29.0, 0.5)  # six sure beats before the music starts
    curves = curve(n // 441 + 1, times * FPS), curve(n // 441 + 1, [])
    out = beat_this.postprocess(*curves, y)
    assert out["beats"][0] >= 10.0 and out["trimmed"][0] == 6
    tail = np.zeros(n, dtype="float32")
    tail[: int(20 * SR)] = tone(20)
    cut = beat_this.postprocess(*curves, tail)
    assert cut["beats"][-1] <= 20.1 and cut["trimmed"][1] > 0
    assert beat_this.postprocess(*curves, np.zeros(n, dtype="float32") + 1e-9)["beats"].size == 0


def test_a_metre_the_model_does_not_give_as_bars_is_inferred_and_reported_as_a_fallback():
    y, beat, _, times = steady(seconds=30)
    # downbeat peaks on every beat (spacing 1) but clearly stronger every third beat
    weak = np.where(np.arange(len(times)) % 3 == 0, 5.0, 0.5)
    down = curve(len(beat), times * FPS, weak)
    r = beat_this.analyse(y, activations_=(beat, down))
    assert r["beats_per_bar"] == 3 and r["bar_starts_s"] == r["beats_s"][::3]
    assert r["downbeat_source"] == "heuristic" and 0 < r["downbeat_confidence"] < 0.5
    assert any("not a bar" in n and "inferred" in n for n in r["notes"])
    flat = curve(len(beat), times * FPS, 5.0)  # every beat equally a downbeat: no metre fits
    none = beat_this.analyse(y, activations_=(beat, flat))
    assert none["bar_starts_s"] == [] and none["downbeat_source"] == "none"
    assert any("pass beats_per_bar" in n for n in none["notes"])
    pinned = beat_this.analyse(y, beats_per_bar=3, activations_=(beat, down))
    assert pinned["downbeat_source"] == "model" and pinned["beats_per_bar"] == 3


def test_a_soft_acoustic_intro_the_model_is_sure_of_is_not_trimmed():
    """The whole-track level rule alone took 28 real beats off a soft intro 30 dB under the rest."""
    y, times, n = quiet_ends()
    sure = beat_this.postprocess(curve(n, times * FPS), curve(n, []), y)  # p 0.993 everywhere
    assert sure["trimmed"] == (0, 0) and len(sure["beats"]) == len(times)
    almost = np.where((times < 4) | (times > 24), 4.0, 5.0)  # p 0.982: under KEEP_STRENGTH
    assert beat_this.postprocess(curve(n, times * FPS, almost), curve(n, []), y)["trimmed"][0] == 7
    assert 0.98 < 1 / (1 + np.exp(-4.0)) < beat_this.KEEP_STRENGTH < 1 / (1 + np.exp(-5.0))


def test_a_short_track_is_not_trimmed():
    y, beat, down, times = steady(seconds=6, every=0.5)
    assert beat_this.postprocess(beat, down, y)["trimmed"] == (0, 0)


# ---------------------------------------------------------------------------
# analyse
# ---------------------------------------------------------------------------


def test_analyse_has_every_key_the_librosa_result_has_and_a_model():
    y, beat, down, _ = steady(bars=4)
    r = beat_this.analyse(y, activations_=(beat, down))
    assert set(beats._empty(4, "x")) <= set(r) and r["model"]["id"] == "beat-this-final0"
    assert (
        r["model"]["licence"] == "MIT"
        and r["model"]["weights_sha256"] == model_register.get_model("beat-this-final0").sha256
    )
    assert abs(r["tempo_bpm"] - 120) < 0.5 and r["steady"] and r["downbeat_source"] == "model"
    assert r["beats_per_bar"] == 4 and r["bar_starts_s"] == r["beats_s"][::4]
    assert r["confidence"] > 0.9 and set(r["confidence_parts"]) == {"regularity", "beat_strength"}


def test_the_metre_comes_from_the_model_and_a_given_one_rebuilds_the_bars():
    y, beat, down, _ = steady(bars=3)
    r = beat_this.analyse(y, activations_=(beat, down))
    assert r["beats_per_bar"] == 3 and r["bar_starts_s"] == r["beats_s"][::3]
    forced = beat_this.analyse(y, beats_per_bar=4, activations_=(beat, down))
    assert forced["beats_per_bar"] == 4 and forced["bar_starts_s"] == forced["beats_s"][::4]
    assert any("hears 3 beats" in n for n in forced["notes"])
    pinned = beat_this.analyse(y, downbeat_at_s=r["beats_s"][1], activations_=(beat, down))
    assert pinned["downbeat_source"] == "user" and pinned["bar_starts_s"][0] == r["beats_s"][1]


def test_a_first_beat_far_from_where_the_audio_starts_and_a_last_beat_far_from_its_end_are_noted():
    y = tone(30)
    times = np.arange(8.0, 12.0, 0.5)  # music from 0 s to 30 s, beats only from 8 s to 11.5 s
    n = len(y) // 441 + 1
    r = beat_this.analyse(y, activations_=(curve(n, times * FPS), curve(n, [])))
    assert any("first beat is at 8.0 s but the audio is active from 0.0 s" in n for n in r["notes"])
    assert any("last beat is at 11.5 s but the audio is active until" in n for n in r["notes"])
    clean, beat, down, _ = steady(seconds=20)
    assert not any(
        "active" in n for n in beat_this.analyse(clean, activations_=(beat, down))["notes"]
    )


def test_the_bar_phase_is_the_one_most_downbeats_share_not_the_first_one():
    y, beat, _, times = steady()
    down = curve(len(beat), np.r_[times[1], times[4::4]] * FPS)  # a stray first downbeat on beat 2
    r = beat_this.analyse(y, beats_per_bar=4, activations_=(beat, down))
    assert r["bar_starts_s"] == r["beats_s"][0::4] and r["downbeat_source"] == "model"


def test_a_tempo_hint_chooses_the_octave_only_and_the_range_folds_the_tempo():
    y, beat, down, _ = steady(every=0.25, bars=4)  # 240 BPM
    folded = beat_this.analyse(y, activations_=(beat, down))
    assert abs(folded["tempo_bpm"] - 120) < 0.5 and any("folded" in n for n in folded["notes"])
    hinted = beat_this.analyse(y, bpm_hint=250, activations_=(beat, down))
    assert abs(hinted["tempo_bpm"] - 240) < 0.5 and any("octave" in n for n in hinted["notes"])
    assert len(hinted["beats_s"]) == len(folded["beats_s"])  # the beats are as heard


def test_bad_arguments_silence_and_no_beats():
    y, beat, down, _ = steady()
    with pytest.raises(InvalidAddress, match="beats_per_bar"):
        beat_this.analyse(y, beats_per_bar=1, activations_=(beat, down))
    with pytest.raises(InvalidAddress, match="bpm_hint"):
        beat_this.analyse(y, bpm_hint=5, activations_=(beat, down))
    with pytest.raises(InvalidAddress, match="22050"):
        beat_this.analyse(y, sr=44100, activations_=(beat, down))
    with pytest.raises(InvalidAddress, match="two seconds"):
        beat_this.analyse(y[:SR], activations_=(beat, down))
    assert beat_this.analyse(np.zeros(3 * SR, dtype="float32"))["notes"] == ["the audio is silent"]
    none = beat_this.analyse(y, activations_=(np.full(len(beat), -6.0), np.full(len(beat), -6.0)))
    assert none["beats_s"] == [] and "fewer than four" in none["notes"][0]


def test_the_dbn_needs_madmom_and_runs_the_package_recipe_on_the_curves(monkeypatch):
    y, beat, down, times = steady(bars=4)
    monkeypatch.setitem(sys.modules, "madmom.features.downbeats", None)  # not importable
    with pytest.raises(beat_this.BeatsUnavailable, match="madmom") as err:
        beat_this.analyse(y, dbn=True, activations_=(beat, down))
    assert "git+https://github.com/CPJKU/madmom" in err.value.remediation
    seen = {}

    class DBN:
        def __init__(self, **kw):
            seen.update(kw)

        def __call__(self, act):
            seen["shape"] = act.shape
            rows = [[t, 1 + i % 4] for i, t in enumerate(np.round(times * FPS) / FPS)]
            return np.array(rows)

    madmom = types.ModuleType("madmom")
    features = types.ModuleType("madmom.features")
    downbeats = types.ModuleType("madmom.features.downbeats")
    downbeats.DBNDownBeatTrackingProcessor = DBN
    monkeypatch.setitem(sys.modules, "madmom", madmom)
    monkeypatch.setitem(sys.modules, "madmom.features", features)
    monkeypatch.setitem(sys.modules, "madmom.features.downbeats", downbeats)
    r = beat_this.analyse(y, dbn=True, activations_=(beat, down))
    assert r["model"]["postprocessing"] == "madmom DBN" and r["downbeat_source"] == "model"
    assert (
        seen["beats_per_bar"] == [3, 4] and seen["fps"] == 50 and seen["transition_lambda"] == 100
    )
    assert seen["shape"] == (len(beat), 2) and r["bar_starts_s"] == r["beats_s"][::4]
    # the DBN's frame times get the same latency as the peak picking
    assert abs(r["beats_s"][0] - (round(times[0] * FPS) / FPS - beat_this.LATENCY_S)) < 1e-4


# ---------------------------------------------------------------------------
# The dispatcher in the tool
# ---------------------------------------------------------------------------


def fake_status(**kw):
    base = {
        "available": False,
        "modules_missing": [],
        "weights_present": False,
        "weights": "~/w",
        "fetch": model_fetch.fetch_command("beat-this-final0"),
        "reason": "the weights are not downloaded (run cutmaster-ai models fetch beat-this-final0)",
    }
    return {**base, **kw}


def test_auto_falls_back_to_librosa_and_says_why_and_a_chosen_model_refuses():
    engine, notes = wb._choose_engine("auto")
    assert engine == "librosa"
    assert "models fetch beat-this-final0" in notes[0] or "not installed" in notes[0]
    assert wb._choose_engine("librosa") == ("librosa", [])
    with pytest.raises(InvalidAddress, match="model must be one of"):
        wb._choose_engine("madmom")


def test_a_chosen_model_without_weights_raises_the_missing_code_with_the_fetch_command(monkeypatch):
    monkeypatch.setattr(beat_this, "status", lambda **kw: fake_status())
    with pytest.raises(beat_this.BeatsModelMissing) as err:
        wb._choose_engine("beat_this")
    assert err.value.code == "BEATS_MODEL_MISSING"
    assert "cutmaster-ai models fetch beat-this-final0" in err.value.remediation
    engine, notes = wb._choose_engine("auto")
    assert engine == "librosa" and "models fetch beat-this-final0" in notes[0]
    monkeypatch.setattr(
        beat_this,
        "status",
        lambda **kw: fake_status(modules_missing=["torch"], reason="torch not installed"),
    )
    with pytest.raises(beat_this.BeatsUnavailable, match="torch") as err2:
        wb._choose_engine("beat_this")
    assert err2.value.code == "BEATS_UNAVAILABLE" and "[beats]" in err2.value.remediation


def test_a_truncated_weights_file_is_called_incomplete_not_missing(monkeypatch):
    monkeypatch.setattr(beat_this, "MODULES", ())
    path = model_fetch.weights_path(model_register.get_model("beat-this-final0"))
    path.parent.mkdir(parents=True)
    path.write_bytes(b"\0" * 1000)
    st = beat_this.status()
    assert not st["available"] and "incomplete or corrupt" in st["reason"]
    assert "models fetch beat-this-final0" in st["reason"] and "1000 of" in st["reason"]
    engine, notes = wb._choose_engine("auto")
    assert engine == "librosa" and "incomplete or corrupt" in notes[0]


def test_the_dbn_model_without_madmom_names_the_git_install(monkeypatch):
    monkeypatch.setattr(
        beat_this, "status", lambda **kw: fake_status(available=True, weights_present=True)
    )
    monkeypatch.setitem(sys.modules, "madmom.features.downbeats", None)
    with pytest.raises(beat_this.BeatsUnavailable, match="madmom") as err:
        wb._choose_engine("beat_this_dbn")
    assert "git+https://github.com/CPJKU/madmom" in err.value.remediation
    assert wb._choose_engine("beat_this") == ("beat_this", [])


def test_a_madmom_that_is_found_but_cannot_be_imported_is_refused_before_decoding(monkeypatch):
    """madmom 0.16.1 from PyPI is on the path on Python 3.12 and fails on ``import``."""
    monkeypatch.setattr(
        beat_this, "status", lambda **kw: fake_status(available=True, weights_present=True)
    )
    real = beat_this.importlib.import_module

    def broken(name, *a):
        if name.startswith("madmom"):
            raise ImportError("cannot import name 'MutableSequence' from 'collections'")
        return real(name, *a)

    monkeypatch.setattr(beat_this.importlib, "import_module", broken)
    with pytest.raises(beat_this.BeatsUnavailable, match="cannot be imported") as err:
        wb._choose_engine("beat_this_dbn")
    assert "git+https://github.com/CPJKU/madmom" in err.value.remediation


def test_auto_does_not_use_a_weights_file_that_is_not_the_pinned_one(monkeypatch):
    monkeypatch.setattr(beat_this, "MODULES", ())
    monkeypatch.setattr(beat_this, "BYTES", 10)
    path = model_fetch.weights_path(model_register.get_model("beat-this-final0"))
    path.parent.mkdir(parents=True)
    path.write_bytes(b"\0" * 10)
    engine, notes = wb._choose_engine("auto")
    assert engine == "librosa" and "not the pinned" in notes[0] and "models fetch" in notes[0]


def machine_of(monkeypatch, cores, cold=0.0, torch_loaded=True):
    monkeypatch.setattr(beats, "_cpu_count", lambda: cores)
    monkeypatch.setattr(beats, "cold_start_s", lambda: cold)
    monkeypatch.setattr(beat_this, "_MODELS", {})
    monkeypatch.setattr(
        beat_this, "sys", types.SimpleNamespace(modules={"torch": 1} if torch_loaded else {})
    )
    monkeypatch.setattr(
        beat_this, "status", lambda **kw: fake_status(available=True, weights_present=True)
    )


def test_the_run_time_guard_scales_with_the_machine_and_counts_start_up(monkeypatch):
    machine_of(monkeypatch, 12)  # the machine the speeds were measured on
    wb._guard_run_time("librosa", 600)
    with pytest.raises(InvalidAddress, match="narrow the window.*model='beat_this'"):
        wb._guard_run_time("librosa", 800)
    wb._guard_run_time("beat_this", 900)
    assert beat_this.x_realtime() == 150
    # a light machine (two cores): a quarter of the speed it was measured at, and torch not yet imported
    machine_of(monkeypatch, 2, torch_loaded=False)
    assert 15 <= beat_this.x_realtime() < 30 and beat_this.load_seconds() == 5.5
    with pytest.raises(InvalidAddress, match="narrow the window") as slow:
        wb._guard_run_time("beat_this", 900)
    assert "on this machine" in str(slow.value) and "model='beat_this'" not in str(slow.value)
    wb._guard_run_time("beat_this", 300)
    machine_of(monkeypatch, 1)  # the floor: never under 15 times realtime
    assert beat_this.x_realtime() == 15
    with pytest.raises(InvalidAddress, match="narrow the window"):
        wb._guard_run_time("beat_this", 700)
    # librosa on a first run: numba compiles for about 25 s, so a long window is refused until then
    machine_of(monkeypatch, 12, cold=25.0)
    with pytest.raises(InvalidAddress, match="numba.*once"):
        wb._guard_run_time("librosa", 300)
    machine_of(monkeypatch, 12, cold=0.0)
    wb._guard_run_time("librosa", 300)
    machine_of(monkeypatch, 3)  # librosa slows down with the machine too
    with pytest.raises(InvalidAddress, match="narrow the window"):
        wb._guard_run_time("librosa", 400)


def test_a_loaded_model_costs_almost_nothing_to_start(monkeypatch):
    monkeypatch.setattr(beat_this, "_MODELS", {"cpu": object()})
    assert beat_this.load_seconds() < 1


def test_the_cold_librosa_start_is_known_from_numba_s_cache_and_this_process(monkeypatch, tmp_path):
    monkeypatch.setattr(beats, "_WARM", False)
    monkeypatch.setattr(beats.importlib.util, "find_spec", lambda name, *a: None)
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path))
    assert beats.cold_start_s() == beats.COLD_COMPILE_S
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "x.nbi").write_bytes(b"")
    assert beats.cold_start_s() == 0.0
    (tmp_path / "sub" / "x.nbi").unlink()
    monkeypatch.setattr(beats, "_WARM", True)
    assert beats.cold_start_s() == 0.0


def test_a_span_over_the_limit_is_refused_before_anything_is_decoded(monkeypatch):
    machine_of(monkeypatch, 12)
    decoded = []
    monkeypatch.setattr(beats, "decode_mono", lambda *a, **k: decoded.append(a))
    monkeypatch.setattr(wb.audio_qc, "probe_media", lambda path: {"duration_seconds": 800.0})
    loc = {"kind": "file", "name": "x", "path": "x", "in_s": 0.0, "out_s": None, "speed": 1.0}
    with pytest.raises(InvalidAddress, match="narrow the window"):
        wb._analyse(
            loc,
            beats_per_bar=None,
            bpm_hint=None,
            min_bpm=70,
            max_bpm=160,
            downbeat_at_s=None,
            model="librosa",
        )
    assert decoded == []


# --- a fake engine through the whole tool ----------------------------------


def fake_engine(monkeypatch):
    """Beat This! replaced by the clicks themselves: a logit peak (sub-frame) at each click."""

    def activations(y, device=None):
        y = np.asarray(y)
        starts = np.flatnonzero((np.abs(y) > 0.1) & (np.arange(len(y)) > 0))
        keep = starts[np.concatenate([[True], np.diff(starts) > SR // 10])]
        n = len(y) // 441 + 1
        pos = keep / 441.0
        return curve(n, pos), curve(n, pos[::4])

    monkeypatch.setattr(beat_this, "require", lambda **k: None)
    monkeypatch.setattr(
        beat_this, "status", lambda **kw: fake_status(available=True, weights_present=True)
    )
    monkeypatch.setattr(beat_this, "activations", activations)


@needs_ffmpeg
def test_the_tool_runs_the_chosen_engine_and_names_the_model(tmp_path, monkeypatch):
    fake_engine(monkeypatch)
    truth = grid(120, 30, start=0.5)
    wav = tmp_path / "m.wav"
    write_wav(wav, clicks(truth, dur=31))
    for model in ("auto", "beat_this"):
        r = call(wb.cutmaster_detect_beats, str(wav), model=model)
        assert r["model"]["id"] == "beat-this-final0" and "library" not in r
        assert r["downbeat_source"] == "model" and r["beats_per_bar"] == 4
        assert np.abs(deviations(r["beats_s"], truth)).max() < 0.012  # 4 ms latency + a window cut
        assert r["bar_count"] == len(r["bar_starts_s"]) > 5


@needs_ffmpeg
def test_beat_this_runs_without_librosa_and_librosa_still_asks_for_it(tmp_path, monkeypatch):
    fake_engine(monkeypatch)
    real = beats.importlib.util.find_spec
    monkeypatch.setattr(
        beats.importlib.util,
        "find_spec",
        lambda name, *a: None if name == "librosa" else real(name, *a),
    )
    wav = tmp_path / "m.wav"
    write_wav(wav, clicks(grid(120, 30, start=0.5), dur=31))
    for model in ("auto", "beat_this"):
        assert call(wb.cutmaster_detect_beats, str(wav), model=model)["beat_count"] > 40
    with pytest.raises(beats.BeatsUnavailable, match="librosa"):
        call(wb.cutmaster_detect_beats, str(wav), model="librosa")


@needs_ffmpeg
def test_the_mp3_encoder_delay_is_applied_to_beat_this_as_to_librosa(tmp_path, monkeypatch):
    fake_engine(monkeypatch)
    out, truth = encode_mp3(tmp_path, "lame", xing=True)
    probe = beats.playback_offset(str(out))
    f = call(wb.cutmaster_detect_beats, str(out), model="beat_this")
    assert f["resolve_offset_s"] == 0.0 and np.abs(deviations(truth, f["beats_s"])).max() < 0.03
    pool = Clip("mp3clip", "lame.mp3", str(out), {"FPS": "24"})
    w = make_world(timelines=[Tl("tl1", "T", start=TL_START, end=TL_START + 3000)], clips=[pool])
    patch_boilerplate(monkeypatch, wb, w)
    c = call(wb.cutmaster_detect_beats, "mp3clip", model="beat_this")
    assert (
        abs(c["resolve_offset_s"] - probe["offset_s"]) < 1e-4
        and c["model"]["id"] == "beat-this-final0"
    )
    assert abs(np.median(deviations(c["beats_s"], truth)) - probe["offset_s"]) < 0.01


def test_a_librosa_result_keeps_the_library_record_beside_the_model():
    fields = wb._model_fields({"model": {"id": "librosa-beats"}})
    assert fields["library"] is beats.LIBRARY and fields["model"]["id"] == "librosa-beats"
    assert "library" not in wb._model_fields({"model": {"id": "beat-this-final0"}})


# ---------------------------------------------------------------------------
# The register and the download
# ---------------------------------------------------------------------------


def test_the_register_row_is_a_pinned_download_and_beat_this_is_the_default():
    row = model_register.get_model("beat-this-final0")
    assert (
        row.downloads and row.url.startswith("https://cloud.cp.jku.at/") and len(row.sha256) == 64
    )
    assert (
        row.licence == "MIT" and row.commercial_use and row.default and row.extra == "beats-model"
    )
    assert [m.id for m in model_register.feature_models("beats")][0] == "beat-this-final0"
    lib = model_register.get_model("librosa-beats")
    assert not lib.downloads and not lib.default and lib.peak_ram_gb == 16.8
    assert "beats-model" in machine.EXTRA_REQUIREMENTS
    spec = dict(
        id="x", feature="beats", label="X", extra=None, licence="MIT", size_gb=0.1, min_ram_gb=1,
        rec_ram_gb=2, devices=("cpu",), min_tier="light",
    )  # fmt: skip
    for bad in ({"url": "http://h/f", "sha256": "a" * 64}, {"url": "https://h/f"}):
        with pytest.raises(ValueError, match="https and come with its sha256"):
            model_register.ModelSpec(**spec, **bad)


def test_advice_says_to_fetch_when_the_extra_is_installed_and_the_file_is_not(tmp_path):
    from test_model_register import profile

    p = profile("mps", 36, extras={"beats-model": True, "beats": True})
    row = next(
        m for m in model_advice.recommend(p, "beats")["models"] if m["id"] == "beat-this-final0"
    )
    assert any("models fetch beat-this-final0" in w for w in row["warnings"])
    path = model_fetch.weights_path(model_register.get_model("beat-this-final0"))
    path.parent.mkdir(parents=True)
    path.write_bytes(b"x")
    row = next(
        m for m in model_advice.recommend(p, "beats")["models"] if m["id"] == "beat-this-final0"
    )
    assert not any("models fetch" in w for w in row["warnings"])


class FakeResponse(io.BytesIO):
    def __init__(self, data, length=True):
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data))} if length else {}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def fake_row(payload=b"weights" * 1000, sha=None, **kw):
    return model_register.ModelSpec(
        id="fake-model", feature="beats", label="Fake", extra=None, licence="MIT", size_gb=0.001,
        min_ram_gb=1, rec_ram_gb=2, devices=("cpu",), min_tier="light",
        url="https://example.org/files/fake.ckpt",
        sha256=sha or hashlib.sha256(payload).hexdigest(), **kw,
    )  # fmt: skip


def test_a_download_with_the_wrong_hash_leaves_nothing_and_the_right_one_is_renamed_in():
    payload = b"weights" * 1000
    row = fake_row(payload)
    dest = model_fetch.weights_path(row)
    assert dest.name == "fake.ckpt" and dest.parent.name == "fake-model"
    seen = []
    with pytest.raises(model_fetch.ModelFetchError, match="SHA-256"):
        model_fetch.fetch_url(
            fake_row(payload, sha="0" * 64), opener=lambda req, timeout: FakeResponse(payload)
        )
    assert not dest.exists() and list(dest.parent.iterdir()) == []
    path, already = model_fetch.fetch_url(
        row,
        lambda done, total: seen.append((done, total)),
        lambda req, timeout: FakeResponse(payload),
    )
    assert path == dest and not already and dest.read_bytes() == payload
    assert [p.name for p in dest.parent.iterdir()] == ["fake.ckpt"]  # no .part left behind
    assert seen[-1] == (len(payload), len(payload))
    again, was_there = model_fetch.fetch_url(
        row, opener=lambda *a, **k: pytest.fail("downloaded again")
    )
    assert was_there and again == dest
    dest.write_bytes(b"corrupt")  # a file with another hash is replaced
    model_fetch.fetch_url(row, opener=lambda req, timeout: FakeResponse(payload, length=False))
    assert dest.read_bytes() == payload


def test_a_network_error_is_a_typed_failure_without_a_partial_file():
    row = fake_row()

    def boom(req, timeout):
        raise OSError("connection reset")

    with pytest.raises(model_fetch.ModelFetchError, match="connection reset"):
        model_fetch.fetch_url(row, opener=boom)
    assert list(model_fetch.weights_path(row).parent.iterdir()) == []


class Streaming:
    """A response that gives ``data`` and then fails (or ends), with a status for Range requests."""

    def __init__(self, data, status=200, fail=False, total=None):
        self.data, self.status, self.fail = data, status, fail
        self.headers = {} if total == -1 else {"Content-Length": str(total or len(data))}
        self.sent = False

    def read(self, n=-1):
        if self.sent:
            if self.fail:
                raise OSError("connection reset")
            return b""
        self.sent = True
        return self.data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_an_interrupted_download_resumes_with_a_range_request_and_is_still_hash_checked():
    payload = bytes(range(256)) * 40
    row = fake_row(payload)
    dest = model_fetch.weights_path(row)
    cut = 4000
    with pytest.raises(model_fetch.ModelFetchError, match="resumes it"):
        model_fetch.fetch_url(row, opener=lambda req, timeout: Streaming(payload[:cut], fail=True))
    part = dest.with_name(dest.name + ".part")
    assert part.stat().st_size == cut and not dest.exists()
    asked = []

    def resume(req, timeout):
        asked.append(req.get_header("Range"))
        return Streaming(payload[cut:], status=206)

    path, _ = model_fetch.fetch_url(row, opener=resume)
    assert asked == [f"bytes={cut}-"] and path.read_bytes() == payload and not part.exists()
    # a server that ignores the range and sends the whole file starts it again
    dest.unlink()
    part.write_bytes(payload[:100])
    model_fetch.fetch_url(row, opener=lambda req, timeout: Streaming(payload))
    assert dest.read_bytes() == payload
    # a resumed file with the wrong bytes fails the hash and the partial file is deleted
    dest.unlink()
    part.write_bytes(b"x" * 100)
    with pytest.raises(model_fetch.ModelFetchError, match="SHA-256"):
        model_fetch.fetch_url(row, opener=lambda req, timeout: Streaming(payload[100:], status=206))
    assert not part.exists() and not dest.exists()


def test_a_body_that_ends_before_its_content_length_is_kept_for_a_resume():
    payload = bytes(range(256)) * 20
    row = fake_row(payload)
    dest = model_fetch.weights_path(row)
    part = dest.with_name(dest.name + ".part")
    cut = 3000
    with pytest.raises(model_fetch.ModelFetchError, match="ended at 3000 of 5120") as err:
        model_fetch.fetch_url(
            row, opener=lambda req, timeout: Streaming(payload[:cut], total=len(payload))
        )
    assert err.value.retryable and part.stat().st_size == cut
    model_fetch.fetch_url(row, opener=lambda req, timeout: Streaming(payload[cut:], status=206))
    assert dest.read_bytes() == payload and not part.exists()


def test_a_range_the_server_cannot_serve_starts_the_file_again():
    payload = b"abc" * 500
    row = fake_row(payload)
    dest = model_fetch.weights_path(row)
    dest.parent.mkdir(parents=True)
    part = dest.with_name(dest.name + ".part")
    part.write_bytes(b"stale")
    calls = []

    def opener(req, timeout):
        calls.append(req.get_header("Range"))
        if req.get_header("Range"):
            raise urllib.error.HTTPError(req.full_url, 416, "Range Not Satisfiable", {}, None)
        return Streaming(payload)

    model_fetch.fetch_url(row, opener=opener)
    assert calls == ["bytes=5-", None] and dest.read_bytes() == payload


def test_a_download_past_one_point_one_times_the_expected_size_is_abandoned():
    row = fake_row(b"x" * 10)  # size_gb 0.001: about 1.1 MB, plus 1 MB of room
    dest = model_fetch.weights_path(row)
    big = b"x" * (3 * 1024 * 1024)
    with pytest.raises(model_fetch.ModelFetchError, match="abandoned") as err:
        model_fetch.fetch_url(row, opener=lambda req, timeout: Streaming(big, total=-1))
    assert err.value.retryable is False and list(dest.parent.iterdir()) == []
    with pytest.raises(model_fetch.ModelFetchError, match="refused"):
        model_fetch.fetch_url(row, opener=lambda req, timeout: Streaming(b"x", total=10**9))
    assert list(dest.parent.iterdir()) == []


def test_redirects_go_only_to_https_at_most_five_and_never_carry_credentials_to_another_host():
    handler = model_fetch._Redirects()
    assert handler.max_redirections == 5
    req = urllib.request.Request(
        "https://a.example/f", None, {"Authorization": "Bearer abc", "Cookie": "k=v"}
    )
    with pytest.raises(model_fetch.ModelFetchError, match="not https"):
        handler.redirect_request(req, None, 302, "Found", {}, "http://a.example/f")
    other = handler.redirect_request(req, None, 302, "Found", {}, "https://b.example/f")
    assert not other.has_header("Authorization") and not other.has_header("Cookie")
    same = handler.redirect_request(req, None, 302, "Found", {}, "https://a.example/g")
    assert same.get_header("Authorization") == "Bearer abc"


def test_the_model_id_and_the_file_name_must_be_plain_names():
    for bad_id in ("../evil", "a/b", "", "x y"):
        with pytest.raises(InvalidAddress, match="plain file name"):
            model_fetch.weights_path(dataclasses.replace(fake_row(), id=bad_id))
    for bad_url in ("https://h/a/..", "https://h/a/%2e%2e", "https://h/a/f%20g"):
        with pytest.raises(InvalidAddress, match="plain file name"):
            model_fetch.weights_path(dataclasses.replace(fake_row(), url=bad_url))
    assert model_fetch.weights_path(fake_row()).name == "fake.ckpt"


def test_errors_carry_no_url_secret_query_or_token():
    row = dataclasses.replace(fake_row(), url="https://user:pw@example.org/f.ckpt?sig=SECRET")

    def boom(req, timeout):
        raise OSError(
            "failed https://user:pw@example.org/f.ckpt?sig=SECRET with hf_abcdefgh1234567890abcdefgh1234567890"
        )

    with pytest.raises(model_fetch.ModelFetchError) as err:
        model_fetch.fetch_url(row, opener=boom)
    text = str(err.value)
    assert (
        "SECRET" not in text
        and "pw@" not in text
        and "hf_abcdefgh1234567890abcdefgh1234567890" not in text
    )
    assert "example.org" in text


def test_the_command_reports_what_was_checked_and_refuses_what_it_cannot_fetch(monkeypatch):
    payload = b"weights" * 1000
    row = fake_row(payload)
    monkeypatch.setattr(model_register, "get_model", lambda i: row if i == row.id else None)
    monkeypatch.setattr(model_fetch, "fetchable", lambda: [row])
    out, err = io.StringIO(), io.StringIO()
    code = model_fetch.main(
        ["fetch", "fake-model"], out, err, opener=lambda req, timeout: FakeResponse(payload)
    )
    assert code == 0
    text = out.getvalue()
    assert row.sha256 in text and "(checked)" in text and "fake-model/fake.ckpt" in text
    assert "downloaded" in text and "example.org" in err.getvalue()
    out = io.StringIO()
    assert model_fetch.main(["fetch", "fake-model", "--json"], out, io.StringIO()) == 0
    body = json.loads(out.getvalue())
    assert body["already_downloaded"] is True and body["verified"] is True
    out, err = io.StringIO(), io.StringIO()
    assert model_fetch.main(["fetch", "nope"], out, err) == 2 and "fake-model" in err.getvalue()
    assert model_fetch.main(["fetch"], io.StringIO(), io.StringIO()) == 2
    assert model_fetch.main([], io.StringIO(), io.StringIO()) == 2
    bad = fake_row(payload, sha="1" * 64)
    monkeypatch.setattr(model_register, "get_model", lambda i: bad)
    err = io.StringIO()
    bad_path = model_fetch.weights_path(bad)
    bad_path.unlink()
    code = model_fetch.main(
        ["fetch", "fake-model"],
        io.StringIO(),
        err,
        opener=lambda req, timeout: FakeResponse(payload),
    )
    assert code == 1 and "MODEL_FETCH_FAILED" in err.getvalue() and not bad_path.exists()


def test_a_row_with_no_weights_to_download_is_refused_and_a_hub_row_uses_the_pinned_revision(
    monkeypatch,
):
    with pytest.raises(InvalidAddress, match="no weights to download"):
        model_fetch.fetch("librosa-beats")
    calls = []

    def snapshot_download(repo, revision=None, cache_dir=None, local_files_only=False, **_unused):
        calls.append((repo, revision, cache_dir, local_files_only))
        if local_files_only:
            raise FileNotFoundError("not cached")
        return "/cache/snap"

    hub = types.ModuleType("huggingface_hub")
    hub.snapshot_download = snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    row = model_register.get_model("owlv2")
    result = model_fetch.fetch("owlv2")
    assert (
        result["revision"] == row.revision and result["pinned"] and not result["already_downloaded"]
    )
    assert (
        calls[-1][:2] == (row.repo, row.revision)
        and calls[-1][2] == os.environ["CUTMASTER_MODEL_CACHE"]
    )
    assert [c[3] for c in calls] == [True, False]  # looked in the cache first
    assert model_fetch.main(["list"], io.StringIO(), io.StringIO()) == 0


def test_the_synthetic_music_does_not_depend_on_what_was_generated_before():
    from _beats_music import piece

    first = piece("waltz")[0]
    piece("four")
    assert np.array_equal(first, piece("waltz")[0])
