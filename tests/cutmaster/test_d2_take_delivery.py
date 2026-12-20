"""D2: delivery evidence for takes (pace, confidence, level, clipping, noise floor).

``score`` and ``ranking`` are unchanged; the new keys are ``delivery``, ``pace_vs_group`` and
``flags``. The audio is synthetic, generated here with the standard library.
"""

from __future__ import annotations

import asyncio
import math
import random
import struct
import wave

import pytest
from tests.cutmaster._chat_fakes import make_digest
from tests.cutmaster.test_take_ranking import LINE, _take

from cutmaster_ai.cutmaster.analysis import take_audio
from cutmaster_ai.cutmaster.analysis.take_ranking import (
    delivery_evidence,
    rank_takes,
    render_take_evidence,
    score_take,
    take_evidence_for_groups,
)
from cutmaster_ai.cutmaster.chat import digest as D
from cutmaster_ai.cutmaster.core import pipeline, state

RATE = 16000


def _write(path, samples):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(b"".join(struct.pack("<h", max(-32768, min(32767, int(v)))) for v in samples))
    return path


def _tone(seconds, dbfs_rms, freq=220.0, start=0.0):
    amp = 32768 * 10 ** (dbfs_rms / 20) * math.sqrt(2)
    return [
        amp * math.sin(2 * math.pi * freq * (start + i / RATE)) for i in range(int(seconds * RATE))
    ]


def _noise(seconds, dbfs_rms, rng):
    sigma = 32768 * 10 ** (dbfs_rms / 20)
    return [rng.gauss(0, sigma) for _ in range(int(seconds * RATE))]


# --- measurements ---------------------------------------------------------------------------


def test_hard_clipped_burst_reads_as_its_length(tmp_path):
    quiet = _tone(2.0, -26)
    burst = [max(-32768, min(32767, v * 8)) for v in _tone(0.12, -3)]  # driven far past the rail
    path = _write(tmp_path / "c.wav", quiet + burst + quiet)
    stats = take_audio.measure_wav(path)
    assert abs(stats["clipped_ms"] - 120) <= 10
    assert stats["peak_dbfs"] >= -0.2


def test_a_clean_take_has_no_clipping_and_a_lone_peak_is_not_clipping(tmp_path):
    samples = _tone(3.0, -20)
    samples[8000] = 32767  # one sample at the rail is a crest, not a flat top
    stats = take_audio.measure_wav(_write(tmp_path / "ok.wav", samples))
    assert stats["clipped_ms"] == 0


def test_noise_floor_and_snr_at_a_known_ratio(tmp_path):
    rng = random.Random(7)
    samples: list[float] = []
    for _ in range(4):  # one second of speech-level tone over noise, one second of noise alone
        loud = _tone(1.0, -20)
        n = _noise(1.0, -50, rng)
        samples += [a + b for a, b in zip(loud, n, strict=True)]
        samples += _noise(1.0, -50, rng)
    stats = take_audio.measure_wav(_write(tmp_path / "n.wav", samples))
    assert stats["noise_floor_dbfs"] == pytest.approx(-50, abs=1)
    assert stats["snr_db"] == pytest.approx(30, abs=1.5)
    assert stats["rms_dbfs"] == pytest.approx(-23, abs=1.5)


def test_a_range_of_a_longer_file_is_measured_on_its_own(tmp_path):
    path = _write(tmp_path / "r.wav", _tone(2.0, -40) + _tone(2.0, -10))
    assert take_audio.measure_wav(path, 0.0, 2.0)["rms_dbfs"] == pytest.approx(-40, abs=1)
    assert take_audio.measure_wav(path, 2.0, 4.0)["rms_dbfs"] == pytest.approx(-10, abs=1)
    with pytest.raises(ValueError):
        take_audio.measure_wav(path, 5.0, 6.0)


def test_unreadable_files_are_reported_not_raised(tmp_path):
    stats, problems = take_audio.measure_ranges({3: (tmp_path / "missing.wav", 0.0, None)})
    assert stats == {} and "clip_index 3" in problems[0]


# --- delivery evidence from words -------------------------------------------------------------


def test_delivery_from_words():
    words = _take(LINE[:20], step=0.3)
    for i, w in enumerate(words):
        w["confidence"] = 0.5 if i < 4 else 0.95
        w["speaker_confidence"] = 0.8
    d = delivery_evidence(words)
    assert d["words"] == 20 and d["low_confidence_words"] == 4
    assert d["mean_confidence"] == pytest.approx((4 * 0.5 + 16 * 0.95) / 20, abs=0.001)
    assert d["mean_speaker_confidence"] == 0.8
    # 20 words over 19 * 0.3 + 0.25 voiced seconds, no pause over 0.5 s
    assert d["wpm"] == pytest.approx(20 / ((19 * 0.3 + 0.25) / 60), abs=0.2)
    assert "peak_dbfs" not in d  # audio not measured: the keys are absent


def test_delivery_without_confidence_is_none_not_zero():
    d = delivery_evidence(_take(LINE[:10]))
    assert d["mean_confidence"] is None and d["mean_speaker_confidence"] is None
    assert d["low_confidence_words"] == 0


def test_pauses_do_not_count_as_voiced_time():
    fast = _take(LINE[:10], step=0.3)
    gap = _take(LINE[:10], step=0.3)
    for w in gap[5:]:
        w["start_time"] += 5.0
        w["end_time"] += 5.0
    assert delivery_evidence(gap)["wpm"] == pytest.approx(delivery_evidence(fast)["wpm"], rel=0.05)


# --- groups: pace, flags, score and ranking unchanged ---------------------------------------


def _group_transcript():
    return [
        *_take(LINE, clip=0, step=0.3),
        *_take(LINE, start=40.0, clip=1, step=0.3),
        *_take(LINE, start=80.0, clip=2, step=0.45),  # a slower read
    ]


def test_score_and_ranking_do_not_depend_on_delivery():
    transcript = _group_transcript()
    transcript[2]["word"] = "um"
    stats = {
        0: {
            "clipped_ms": 300,
            "peak_dbfs": 0.0,
            "snr_db": 5.0,
            "noise_floor_dbfs": -30.0,
        }
    }
    plain = take_evidence_for_groups(transcript, [[0, 1, 2]])
    rich = take_evidence_for_groups(transcript, [[0, 1, 2]], audio_stats_by_clip=stats)
    by_clip = {ci: [w for w in transcript if w["clip_index"] == ci] for ci in (0, 1, 2)}
    for ci in (0, 1, 2):
        before = score_take(by_clip[ci])
        for ev in (plain, rich):
            take = ev[0]["takes"][str(ci)]
            assert {k: v for k, v in take.items() if k in before} == before
    expected = rank_takes({ci: score_take(by_clip[ci]) for ci in (0, 1, 2)})
    assert plain[0]["ranking"] == rich[0]["ranking"] == expected


def test_pace_against_the_group_and_flags():
    stats = {
        0: {
            "peak_dbfs": 0.0,
            "clipped_ms": 120,
            "rms_dbfs": -18.0,
            "noise_floor_dbfs": -50.0,
            "snr_db": 30.0,
        },
        1: {
            "peak_dbfs": -6.0,
            "clipped_ms": 0,
            "snr_db": 30.0,
            "noise_floor_dbfs": -50.0,
        },
    }
    (g,) = take_evidence_for_groups(_group_transcript(), [[0, 1, 2]], audio_stats_by_clip=stats)
    t0, t1, t2 = (g["takes"][k] for k in "012")
    assert t0["pace_vs_group"] == pytest.approx(1.0, abs=0.05)
    assert t2["pace_vs_group"] < 0.8
    assert t1["flags"] == []  # the clean take carries nothing
    assert any("about 120 ms at the rail" in f for f in t0["flags"])
    assert any("slower than the other takes" in f for f in t2["flags"])
    assert not any("clipped" in f for f in t1["flags"] + t2["flags"])  # only the clipped take


def test_digital_silence_has_no_noise_floor_or_snr_and_is_flagged(tmp_path):
    out = take_audio.measure_wav(_write(tmp_path / "s.wav", [0] * RATE * 2))
    assert out["noise_floor_dbfs"] is None and out["snr_db"] is None
    assert out["noise_floor_basis"] == "silent" and out["clipped_ms"] == 0
    stats = {2: out}
    (g,) = take_evidence_for_groups(_group_transcript(), [[0, 1, 2]], audio_stats_by_clip=stats)
    flags = g["takes"]["2"]["flags"]
    assert any(f.startswith("silent") for f in flags) and not any("noisy" in f for f in flags)


def test_noise_and_low_confidence_are_flagged():
    transcript = _group_transcript()
    for w in transcript:
        if w["clip_index"] == 1:
            w["confidence"] = 0.4
    stats = {2: {"snr_db": 9.0, "noise_floor_dbfs": -32.0, "peak_dbfs": -3.0, "clipped_ms": 0}}
    (g,) = take_evidence_for_groups(transcript, [[0, 1, 2]], audio_stats_by_clip=stats)
    assert any("low-confidence" in f for f in g["takes"]["1"]["flags"])
    assert any("noisy" in f for f in g["takes"]["2"]["flags"])


def test_the_director_block_line_carries_the_flags():
    stats = {
        0: {
            "clipped_ms": 90,
            "peak_dbfs": 0.0,
            "snr_db": 40.0,
            "noise_floor_dbfs": -60.0,
        }
    }
    text = render_take_evidence(
        take_evidence_for_groups(_group_transcript(), [[0, 1, 2]], audio_stats_by_clip=stats)
    )
    clip0 = next(line for line in text.splitlines() if "clip_index 0" in line)
    assert "about 90 ms at the rail" in clip0
    assert "clipped" not in next(line for line in text.splitlines() if "clip_index 1" in line)


# --- digest ---------------------------------------------------------------------------------


def test_digest_take_row_carries_flags_last_and_the_legend_says_so():
    transcript = _group_transcript()
    stats = {
        0: {
            "clipped_ms": 120,
            "peak_dbfs": 0.0,
            "snr_db": 30.0,
            "noise_floor_dbfs": -50.0,
        }
    }
    evidence = take_evidence_for_groups(transcript, [[0, 1, 2]], audio_stats_by_clip=stats)
    dg, _ = make_digest(
        words=[{**w, "speaker_id": "S1"} for w in _take(LINE, step=0.3)],
        items=[
            {"index": i, "name": f"t{i}", "start_s": 0.0, "end_s": 30.0, "track": 1}
            for i in (0, 1, 2)
        ],
        take_groups=[[0, 1, 2]],
        take_evidence=evidence,
    )
    page = D.digest_page(dg, 0, 1500)
    cols = page["take_columns"]
    assert cols[-1] == "flags"
    rows = {r[0]: r for r in page["takes"]}
    assert "about 120 ms at the rail" in rows[0][-1] and len(rows[0][-1]) <= D.FLAGS_MAX_CHARS
    assert rows[1][-1] == ""
    view = D.overview(dg)["take_evidence"][0]["takes"]
    assert view["0"]["flags"] and "flags" not in view["1"]


def test_old_digest_rows_without_flags_still_render():
    dg, _ = make_digest()
    for it in dg["items"]:
        it.pop("flags", None)
    assert D.digest_page(dg, 0, 1500)["takes"][0][-1] == ""


# --- pipeline stage -----------------------------------------------------------------------


def _w(word, start, end, clip):
    return {
        "word": word,
        "start_time": start,
        "end_time": end,
        "speaker_id": "S1",
        "clip_index": clip,
    }


def _raw_two_takes():
    line = " ".join(f"word{i}" for i in range(30))
    raw = []
    for clip in (0, 1):
        t = 0.0
        for tok in line.split():
            raw.append(_w(tok, t, t + 0.3, clip))
            t += 0.35
    return raw


def test_pipeline_stage_measures_the_per_clip_wavs_and_flags_the_clipped_take(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(state, "RUN_ROOT", tmp_path)
    monkeypatch.setattr(state, "EXTRACT_ROOT", tmp_path / "extract")
    run = state.new_run("T")
    clip_dir = state.audio_path_for(run["run_id"]).parent / run["run_id"]
    clip_dir.mkdir(parents=True)
    clean = _tone(10.0, -24)
    clipped = (
        clean[:40000] + [max(-32768, min(32767, v * 8)) for v in _tone(0.12, -3)] + clean[40000:]
    )
    _write(clip_dir / "clip_000_aaaaaaaa.wav", clipped)
    _write(clip_dir / "clip_001_bbbbbbbb.wav", clean)
    asyncio.run(pipeline._take_evidence_stage(_raw_two_takes(), run))
    (group,) = run["take_evidence"]
    assert any("clipped" in f for f in group["takes"]["0"]["flags"])
    assert group["takes"]["1"]["delivery"]["clipped_ms"] == 0
    assert not any(u["what"].startswith("take audio") for u in run.get("unverified", []))


def test_pipeline_stage_keeps_word_evidence_when_the_audio_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(state, "RUN_ROOT", tmp_path)
    monkeypatch.setattr(state, "EXTRACT_ROOT", tmp_path / "extract")
    run = state.new_run("T")
    asyncio.run(pipeline._take_evidence_stage(_raw_two_takes(), run))
    (group,) = run["take_evidence"]
    assert (
        group["takes"]["0"]["delivery"]["wpm"]
        and "clipped_ms" not in group["takes"]["0"]["delivery"]
    )
    assert run["unverified"][0]["what"].startswith("take audio evidence")


# --- noise floor from the gaps between words; numpy and the standard library agree ----------------


def _spoken_take(rng, noise_db=-50.0, speech_db=-20.0):
    """Three one-second words with a second of room between them; returns samples and word ranges."""
    samples: list[float] = []
    words = []
    for k in range(3):
        samples += _noise(1.0, noise_db, rng)  # a gap
        loud = _tone(1.0, speech_db)
        samples += [a + b for a, b in zip(loud, _noise(1.0, noise_db, rng), strict=True)]
        words.append((1.0 + 2 * k, 2.0 + 2 * k))
    samples += _noise(1.0, noise_db, rng)
    return samples, words


def test_the_noise_floor_is_read_from_the_gaps_when_the_words_are_known(tmp_path):
    samples, words = _spoken_take(random.Random(3))
    path = _write(tmp_path / "s.wav", samples)
    with_words = take_audio.measure_wav(path, speech=words)
    assert with_words["noise_floor_basis"] == "gaps between words"
    assert with_words["noise_floor_dbfs"] == pytest.approx(-50, abs=1.5)
    assert with_words["snr_db"] == pytest.approx(30, abs=2)
    without = take_audio.measure_wav(path)
    assert without["noise_floor_basis"] == "quietest tenth of the take"


def test_a_take_with_no_room_between_words_falls_back_and_says_so(tmp_path):
    rng = random.Random(5)
    loud = _tone(4.0, -20)
    samples = [a + b for a, b in zip(loud, _noise(4.0, -50, rng), strict=True)]
    stats = take_audio.measure_wav(_write(tmp_path / "t.wav", samples), speech=[(0.0, 4.0)])
    assert stats["noise_floor_basis"] == "quietest tenth of the take"


def test_word_times_are_in_seconds_of_the_wav_not_of_the_measured_range(tmp_path):
    samples, words = _spoken_take(random.Random(3))
    path = _write(tmp_path / "s.wav", samples)
    stats = take_audio.measure_wav(path, 2.0, 8.0, speech=words)  # the second word onward
    assert stats["noise_floor_basis"] == "gaps between words"
    assert stats["noise_floor_dbfs"] == pytest.approx(-50, abs=1.5)


def test_numpy_and_the_standard_library_give_the_same_figures(tmp_path, monkeypatch):
    samples, words = _spoken_take(random.Random(9))
    clip = [max(-32768, min(32767, v * 8)) for v in _tone(0.12, -3)]
    path = _write(tmp_path / "c.wav", samples[:20000] + clip + samples[20000:])
    fast = take_audio.measure_wav(path, speech=words)
    monkeypatch.setattr(take_audio, "_numpy", lambda: None)
    plain = take_audio.measure_wav(path, speech=words)
    assert fast == plain
    assert abs(fast["clipped_ms"] - 120) <= 10


def test_the_clip_flag_is_approximate_and_untimed():
    stats = {0: {"clipped_ms": 120, "peak_dbfs": -0.1, "snr_db": 30.0, "noise_floor_dbfs": -50.0}}
    (g,) = take_evidence_for_groups(_group_transcript(), [[0, 1, 2]], audio_stats_by_clip=stats)
    (flag,) = [f for f in g["takes"]["0"]["flags"] if "clipped" in f]
    assert "may be clipped" in flag and "about 120 ms" in flag and "listen to confirm" in flag
    assert " s)" not in flag and "from " not in flag  # no time is claimed
