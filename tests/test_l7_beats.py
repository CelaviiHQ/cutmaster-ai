"""L7-O-019: beat detection and beat markers (utils/beats.py, workflows/beats.py).

The audio is synthetic (impulse clicks written by the test), so nothing third-party is in the
repository. The DSP tests need librosa (the ``[beats]`` extra) and the tool tests also need ffmpeg;
both skip when missing. Resolve is a fake from ``l3_fakes``.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import wave

import pytest
from l3_fakes import Clip, Item, Tl, make_world, patch_boilerplate, raw

from cutmaster_ai.errors import AddressNotFound, InvalidAddress, WriteNotApplied
from cutmaster_ai.utils import beats
from cutmaster_ai.workflows import beats as wb

np = pytest.importorskip("numpy")
needs_librosa = pytest.mark.skipif(
    not beats.library_status()["available"], reason="needs the [beats] extra (librosa)"
)
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")

SR = 22050


@pytest.fixture(autouse=True)
def _no_beat_this_weights(tmp_path, monkeypatch):
    """These tests are about the librosa engine and the tools around it: an empty model cache keeps
    ``model="auto"`` on librosa whatever weights the developer has downloaded."""
    monkeypatch.setenv("CUTMASTER_MODEL_CACHE", str(tmp_path / "no-weights"))


# ---------------------------------------------------------------------------
# Synthetic music
# ---------------------------------------------------------------------------


def clicks(times, accents=None, dur=None, freq=1000.0):
    """Decaying sine bursts at ``times`` seconds (louder where ``accents`` says so)."""
    y = np.zeros(int((dur or times[-1] + 1.0) * SR) + SR, dtype="float32")
    n = int(0.02 * SR)
    t = np.arange(n) / SR
    for i, at in enumerate(times):
        amp = 1.0 if accents is None else accents[i]
        s = int(round(at * SR))
        y[s : s + n] += (np.sin(2 * np.pi * freq * t) * np.exp(-t * 150) * amp).astype("float32")[
            : len(y) - s
        ]
    return y


def grid(bpm, seconds, start=0.5):
    return np.arange(start, start + seconds, 60.0 / bpm)


def deviations(found, truth):
    found = np.asarray(found)
    return np.array([found[np.argmin(np.abs(found - t))] - t for t in truth])


def write_wav(path, y):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(y, -1, 1) * 32767).astype("<i2").tobytes())


# ---------------------------------------------------------------------------
# The analysis
# ---------------------------------------------------------------------------


@needs_librosa
@pytest.mark.parametrize("bpm", [80, 100, 120, 140])
def test_a_click_track_gives_its_tempo_and_beats(bpm):
    truth = grid(bpm, 30)
    r = beats.analyse(clicks(truth))
    assert abs(r["tempo_bpm"] - bpm) / bpm < 0.005
    # librosa may trim a weak first or last beat; every beat it gives is on a click
    assert len(truth) - 2 <= len(r["beats_s"]) <= len(truth)
    assert np.abs(deviations(truth, r["beats_s"])).max() < 0.015
    assert r["steady"] and r["confidence"] > 0.9


@needs_librosa
def test_a_tempo_change_is_followed_and_reported():
    truth = np.concatenate([grid(100, 15), grid(130, 15, start=0.5 + 15 + 0.6)])
    r = beats.analyse(clicks(truth))
    assert np.mean(np.abs(deviations(r["beats_s"], truth)) < 0.03) > 0.95
    assert not r["steady"]
    bpms = [s["bpm"] for s in r["tempo_segments"]]
    assert abs(bpms[0] - 100) < 3 and abs(bpms[-1] - 130) < 3


@needs_librosa
def test_a_stitched_100_then_130_track_follows_both_tempos():
    """Two 30 s halves (the case an independent tester found tracked at one tempo)."""
    truth = np.concatenate([grid(100, 30, start=0.1), grid(130, 30, start=30.1)])
    r = beats.analyse(clicks(truth, dur=60.0))
    # a beat on the first click can be lost to the file edge; everything after it is on a click
    found = np.asarray(r["beats_s"])
    assert np.mean(np.abs(deviations(truth, found)) < 0.03) == 1.0
    assert len(found) >= len(truth) - 2
    assert not r["steady"]
    bpms = [s["bpm"] for s in r["tempo_segments"]]
    assert abs(bpms[0] - 100) < 2 and abs(bpms[-1] - 130) < 2
    assert any("tempo changes" in n for n in r["notes"])


@needs_librosa
def test_the_last_beat_is_on_the_last_click_near_the_end_of_the_file():
    truth = grid(125, 59.5, start=0.2)  # the last click is 0.28 s before the end
    r = beats.analyse(clicks(truth, dur=60.0)[: 60 * SR])
    assert abs(r["beats_s"][-1] - truth[-1]) < 0.015
    assert len(r["beats_s"]) == len(truth)


@needs_librosa
def test_a_beatless_intro_gets_no_beats_and_the_result_says_so():
    t = np.arange(20 * SR) / SR
    pad = (0.05 * np.sin(2 * np.pi * 220 * t) + 0.03 * np.sin(2 * np.pi * 330 * t)).astype(
        "float32"
    )
    truth = grid(120, 40, start=0.5)
    r = beats.analyse(np.concatenate([pad, clicks(truth)[: 41 * SR]]))
    assert r["beats_s"][0] > 19.5  # the beats start with the clicks, not at 0
    assert any("first beat" in n and "intro" in n for n in r["notes"])
    # confidence stays high however many beats are missing: the notes are the check
    assert r["confidence"] > 0.9


@needs_librosa
def test_a_fast_tempo_is_folded_and_the_double_is_offered_and_a_hint_forces_it():
    truth = grid(170, 30)
    y = clicks(truth)
    folded = beats.analyse(y)
    assert abs(folded["tempo_bpm"] - 85) < 1
    assert abs(folded["tempo_alternatives"]["double"] - 170) < 2
    forced = beats.analyse(y, bpm_hint=170)
    assert abs(forced["tempo_bpm"] - 170) < 2 and len(forced["beats_s"]) >= len(truth) - 2


@needs_librosa
def test_bar_starts_follow_an_accent_and_can_be_pinned():
    truth = grid(110, 40)
    accents = [1.0 if i % 4 == 0 else 0.35 for i in range(len(truth))]
    y = clicks(truth, accents)
    r = beats.analyse(y)
    assert r["downbeat_source"] == "heuristic" and r["downbeat_confidence"] > 0.5
    assert np.abs(deviations(r["bar_starts_s"], truth[::4])).max() < 0.015
    assert len(r["bar_starts_s"]) == len(truth[::4])
    # pinning a different beat as a bar start moves the whole bar grid
    pinned = beats.analyse(y, downbeat_at_s=float(truth[9]))
    assert pinned["downbeat_source"] == "user"
    assert np.abs(deviations(truth[1::4], pinned["bar_starts_s"])).max() < 0.015


@needs_librosa
def test_three_four_time():
    truth = grid(120, 40)
    accents = [1.0 if i % 3 == 0 else 0.35 for i in range(len(truth))]
    r = beats.analyse(clicks(truth, accents), beats_per_bar=3)
    assert np.abs(deviations(r["bar_starts_s"], truth[::3])).max() < 0.015


@needs_librosa
def test_noise_has_low_confidence_and_silence_has_no_beats():
    noise = np.random.default_rng(0).normal(0, 0.1, SR * 20).astype("float32")
    assert beats.analyse(noise)["confidence"] < 0.5
    silent = beats.analyse(np.zeros(SR * 5, dtype="float32"))
    assert silent["beats_s"] == [] and silent["tempo_bpm"] is None


@needs_librosa
def test_bad_arguments_are_refused():
    y = clicks(grid(100, 10))
    with pytest.raises(InvalidAddress, match="beats_per_bar"):
        beats.analyse(y, beats_per_bar=1)
    with pytest.raises(InvalidAddress, match="bpm_hint"):
        beats.analyse(y, bpm_hint=5)
    with pytest.raises(InvalidAddress, match="two seconds"):
        beats.analyse(y[:SR])


def test_the_library_and_its_licence_are_reported():
    assert beats.LIBRARY["name"] == "librosa" and beats.LIBRARY["licence"] == "ISC"
    assert "download" in beats.LIBRARY["models"]


# ---------------------------------------------------------------------------
# Timeline mapping (pure)
# ---------------------------------------------------------------------------


def loc(**kw):
    base = {
        "in_s": 10.0,
        "out_s": 20.0,
        "speed": 1.0,
        "frame_rate": 24.0,
        "item_start_frame": 48,
        "item_end_frame": 48 + 240,
    }
    return {**base, **kw}


def test_frames_respect_the_in_offset_and_the_item_start():
    got = wb.to_timeline_frames([9.5, 10.0, 10.5, 12.0, 19.97, 19.99, 20.0, 25.0], loc())
    assert got == [(10.0, 48), (10.5, 60), (12.0, 96), (19.97, 287)]


def test_frames_respect_the_speed():
    got = wb.to_timeline_frames([10.0, 12.0], loc(speed=2.0, out_s=30.0, item_end_frame=48 + 240))
    assert got == [(10.0, 48), (12.0, 72)]


def test_beats_on_one_frame_keep_the_first():
    got = wb.to_timeline_frames([10.0, 10.01, 10.05], loc(frame_rate=24.0))
    assert [f for _, f in got] == [48, 49]


# ---------------------------------------------------------------------------
# The tools, against a fake Resolve and a real file
# ---------------------------------------------------------------------------

BPM = 120
FIRST = 0.5
IN_S = 10.0  # the item shows the file from about 10 s
TL_START = 86400


class MusicItem(Item):
    """An audio item showing ``seconds`` of the file from ``in_s``, placed ``at`` frames in."""

    def __init__(self, uid, pool, tl_fps, clip_fps, in_s=IN_S, seconds=15, at=48):
        n = round(seconds * tl_fps)
        super().__init__(uid, "music.wav", TL_START + at, TL_START + at + n, pool=pool)
        # Resolve counts an audio item's source frames at the clip's FPS property
        self.in_frame = round(in_s * clip_fps)
        self.track = ("audio", 1)

    def GetSourceStartFrame(self):
        return self.in_frame


def build(tmp_path, monkeypatch, tl_fps="24", clip_fps="24", in_s=IN_S, seconds=15, at=48):
    truth = grid(BPM, 60, start=FIRST)
    accents = [1.0 if i % 4 == 0 else 0.35 for i in range(len(truth))]
    path = tmp_path / "music.wav"
    write_wav(path, clicks(truth, accents, dur=62))
    pool = Clip("clip1", "music.wav", str(path), {"FPS": clip_fps})
    item = MusicItem("item1", pool, float(tl_fps), float(clip_fps), in_s, seconds, at)
    tl = Tl("tl1", "Beats", start=TL_START, end=TL_START + 3000, fps=tl_fps)
    tl.tracks["audio"][0].items = [item]
    w = make_world(timelines=[tl], clips=[pool])
    patch_boilerplate(monkeypatch, wb, w)
    return {
        "world": w,
        "tl": tl,
        "item": item,
        "path": str(path),
        "truth": truth,
        "in_s": item.in_frame / float(clip_fps),
        "tl_fps": float(tl_fps),
        "at": at,
        "seconds": seconds,
    }


@pytest.fixture
def world(tmp_path, monkeypatch):
    return build(tmp_path, monkeypatch)


def call(fn, *a, **k):
    return json.loads(raw(fn)(*a, **k))


def truth_frames(w):
    """Where each click inside the item should be marked: timeline-relative frames."""
    fps, start = w["tl_fps"], w["in_s"]
    return [
        w["at"] + round((t - start) * fps)
        for t in w["truth"]
        if start <= t < start + round(w["seconds"] * fps) / fps
    ]


def within_one_frame(got, want):
    return max(min(abs(g - x) for x in want) for g in got) <= 1


@needs_librosa
@needs_ffmpeg
def test_detect_beats_on_an_item_maps_to_marker_frames_and_returns_frames_only(world):
    r = call(wb.cutmaster_detect_beats, "item1")
    assert abs(r["tempo_bpm"] - BPM) < 1 and r["library"]["licence"] == "ISC"
    assert r["units"] == "frames" and "beats_s" not in r and "bar_starts_s" not in r
    want = truth_frames(world)
    assert abs(len(r["beat_frames"]) - len(want)) <= 1 and within_one_frame(r["beat_frames"], want)
    assert r["item"]["start_frame"] == 48 and abs(r["item"]["source_in_s"] - IN_S) < 0.05
    assert min(r["beat_frames"]) >= 48 and max(r["beat_frames"]) < 48 + 15 * 24
    both = call(wb.cutmaster_detect_beats, "item1", units="both")
    assert all(IN_S - 0.05 <= t < IN_S + 15 for t in both["beats_s"])
    assert len(both["beats_s"]) == len(both["beat_frames"])


@needs_librosa
@needs_ffmpeg
def test_the_output_is_compact_json(world):
    text = raw(wb.cutmaster_detect_beats)("item1")
    assert "\n" not in text and ": " not in text


@needs_librosa
@needs_ffmpeg
@pytest.mark.parametrize(
    "tl_fps, clip_fps",
    [("24", "24"), ("29.97", "24"), ("23.976", "23.976"), ("25", "23.976"), ("30", "29.97")],
)
def test_frames_are_right_for_other_rates(tmp_path, monkeypatch, tl_fps, clip_fps):
    w = build(tmp_path, monkeypatch, tl_fps=tl_fps, clip_fps=clip_fps)
    r = call(wb.cutmaster_detect_beats, "item1")
    assert abs(r["tempo_bpm"] - BPM) < 1
    want = truth_frames(w)
    assert abs(len(r["beat_frames"]) - len(want)) <= 1
    assert within_one_frame(r["beat_frames"], want)


@needs_librosa
@needs_ffmpeg
def test_an_item_with_an_in_point_under_four_seconds_has_no_beat_before_it(tmp_path, monkeypatch):
    w = build(tmp_path, monkeypatch, in_s=1.5, seconds=10)
    r = call(wb.cutmaster_detect_beats, "item1", units="both")
    assert r["beats_s"] and all(1.5 - 0.05 <= t < 11.5 for t in r["beats_s"])
    assert within_one_frame(r["beat_frames"], truth_frames(w))


@needs_librosa
@needs_ffmpeg
def test_detect_beats_on_a_file_and_a_clip(world):
    f = call(wb.cutmaster_detect_beats, world["path"], window_start_s=5, window_end_s=25)
    assert f["source"]["kind"] == "file" and abs(f["tempo_bpm"] - BPM) < 1
    assert f["units"] == "seconds" and "beat_frames" not in f
    assert all(5 <= t < 25 for t in f["beats_s"])
    with pytest.raises(InvalidAddress, match="needs a frame rate"):
        raw(wb.cutmaster_detect_beats)(
            world["path"], window_start_s=5, window_end_s=25, units="frames"
        )
    c = call(wb.cutmaster_detect_beats, "clip1", units="both")
    assert c["source"]["kind"] == "clip" and c["frame_rate"] == 24.0
    assert c["beat_frames"][:2] == [round(t * 24) for t in c["beats_s"][:2]]


@needs_librosa
@needs_ffmpeg
def test_a_window_on_an_item_is_cut_to_what_it_shows_and_an_unknown_source_is_named(world):
    r = call(wb.cutmaster_detect_beats, "item1", window_start_s=12, window_end_s=40, units="both")
    assert all(11.95 <= t < 25 for t in r["beats_s"]) and r["beats_s"][0] < 12.6
    with pytest.raises(InvalidAddress, match="under two seconds"):
        raw(wb.cutmaster_detect_beats)("item1", window_start_s=24, window_end_s=40)
    with pytest.raises(AddressNotFound, match="not a timeline item"):
        raw(wb.cutmaster_detect_beats)("nope")


def test_a_long_span_is_refused_with_the_parameters_to_use(tmp_path, monkeypatch):
    import cutmaster_ai.workflows.beats as mod

    monkeypatch.setattr(mod.audio_qc, "probe_media", lambda path: {"duration_seconds": 7200.0})
    monkeypatch.setattr(mod.beats, "require", lambda: None)
    loc = {"kind": "file", "name": "x", "path": "x", "in_s": 0.0, "out_s": None, "speed": 1.0}
    with pytest.raises(InvalidAddress, match="window_start_s and window_end_s.*from_s and to_s"):
        mod._analyse(
            loc, beats_per_bar=4, bpm_hint=None, min_bpm=70, max_bpm=160, downbeat_at_s=None
        )


@needs_librosa
@needs_ffmpeg
def test_mark_beats_writes_reads_back_and_reports_what_it_skipped(world):
    tl = world["tl"]
    first = call(wb.cutmaster_mark_beats, "item1", downbeat_color="Red", dry_run=True)
    assert first["dry_run"] and tl.markers == {}
    frames = [row[0] for row in first["would_add"]]
    tl.AddMarker(frames[2], "Green", "mine", "", 1)  # a marker the user already has
    r = call(wb.cutmaster_mark_beats, "item1", downbeat_color="Red")
    assert r["verified"] and r["added"] == len(frames) - 1
    assert r["skipped_existing"] == [frames[2]]
    assert tl.markers[frames[2]]["color"] == "Green"  # left alone
    assert {m["color"] for m in tl.markers.values()} == {"Blue", "Red", "Green"}
    sample = tl.markers[frames[0]]
    assert sample["name"] == "Beat 1" and sample["customData"] == "cm-beat"
    assert "BPM" in sample["note"] and sample["duration"] == 1
    assert r["library"]["licence"] == "ISC"
    # the frames are summarised, not listed
    assert "frames" not in r and r["first_frames"] == [f for f in frames if f != frames[2]][:5]
    assert r["last_frame"] == frames[-1]
    # a bar start is heuristic and the result says so
    assert any("heuristic" in n for n in r["notes"])


@needs_librosa
@needs_ffmpeg
def test_mark_beats_every_nth_downbeats_a_range_and_numbering_from_the_music(world):
    tl = world["tl"]
    allb = call(wb.cutmaster_mark_beats, "item1", dry_run=True)
    every = call(wb.cutmaster_mark_beats, "item1", every=4, dry_run=True)
    assert [r[0] for r in every["would_add"]] == [r[0] for r in allb["would_add"]][::4]
    bars = call(wb.cutmaster_mark_beats, "item1", which="downbeats", dry_run=True)
    assert 0 < len(bars["would_add"]) <= len(allb["would_add"]) // 3
    assert all(r[2].startswith("Bar") for r in bars["would_add"])
    ranged = call(wb.cutmaster_mark_beats, "item1", from_s=4.0, to_s=8.0, dry_run=True)
    assert ranged["would_add"] and all(4 * 24 <= r[0] < 8 * 24 for r in ranged["would_add"])
    # beat numbers count from the music, so a later range does not start again at 1
    first_number = int(ranged["would_add"][0][2].split()[1])
    assert first_number > 4
    assert tl.markers == {}
    with pytest.raises(InvalidAddress, match="no beat falls"):
        raw(wb.cutmaster_mark_beats)("item1", from_s=100.0, dry_run=True)


@needs_librosa
@needs_ffmpeg
def test_an_item_over_the_span_limit_is_marked_for_the_range_only(world, monkeypatch):
    monkeypatch.setattr(wb, "MAX_SPAN_S", 8.0)
    with pytest.raises(InvalidAddress, match="from_s and to_s"):
        raw(wb.cutmaster_mark_beats)("item1", dry_run=True)
    r = call(wb.cutmaster_mark_beats, "item1", from_s=4.0, to_s=9.0, dry_run=True)
    frames = [row[0] for row in r["would_add"]]
    assert frames and all(4 * 24 <= f < 9 * 24 for f in frames)
    assert within_one_frame(frames, truth_frames(world))
    assert r["would_add"][0][2] == "Beat 1"  # numbering counts from the analysed part here


@needs_librosa
@needs_ffmpeg
def test_mark_beats_caps_the_markers_in_one_call(world, monkeypatch):
    monkeypatch.setattr(wb, "MAX_MARKERS", 5)
    with pytest.raises(InvalidAddress, match="raise every.*from_s and to_s"):
        raw(wb.cutmaster_mark_beats)("item1", dry_run=True)
    ok = call(wb.cutmaster_mark_beats, "item1", every=8, dry_run=True)
    assert 0 < len(ok["would_add"]) <= 5


@needs_librosa
@needs_ffmpeg
def test_mark_beats_raises_when_a_marker_does_not_land_and_says_how_to_undo(world, monkeypatch):
    tl = world["tl"]
    real = tl.AddMarker
    target = call(wb.cutmaster_mark_beats, "item1", dry_run=True)["would_add"][3][0]

    def flaky(frame, *a, **k):
        return False if frame == target else real(frame, *a, **k)

    monkeypatch.setattr(tl, "AddMarker", flaky)
    with pytest.raises(WriteNotApplied, match=str(target)) as err:
        raw(wb.cutmaster_mark_beats)("item1")
    assert "cm-beat" in str(err.value) and "landed" in str(err.value)


@needs_librosa
@needs_ffmpeg
def test_mark_beats_refuses_when_the_item_moved_or_the_timeline_changed(world, monkeypatch):
    item, tl = world["item"], world["tl"]
    real = wb._analyse

    def moves_item(*a, **k):
        item._start += 24
        item._end += 24
        return real(*a, **k)

    monkeypatch.setattr(wb, "_analyse", moves_item)
    with pytest.raises(InvalidAddress, match="moved or trimmed"):
        raw(wb.cutmaster_mark_beats)("item1")
    item._start -= 24
    item._end -= 24

    def renames(*a, **k):
        tl._uid = "other"
        return real(*a, **k)

    monkeypatch.setattr(wb, "_analyse", renames)
    with pytest.raises(InvalidAddress, match="timeline changed"):
        raw(wb.cutmaster_mark_beats)("item1")
    assert tl.markers == {}


def test_mark_beats_checks_its_arguments_before_anything_else():
    with pytest.raises(InvalidAddress, match="which"):
        raw(wb.cutmaster_mark_beats)("x", which="bars")
    with pytest.raises(InvalidAddress, match="every"):
        raw(wb.cutmaster_mark_beats)("x", every=0)
    with pytest.raises(InvalidAddress, match="Invalid color"):
        raw(wb.cutmaster_mark_beats)("x", color="Mauve")
    with pytest.raises(InvalidAddress, match="to_s"):
        raw(wb.cutmaster_mark_beats)("x", from_s=5, to_s=2)


@needs_librosa
@needs_ffmpeg
def test_mark_beats_needs_a_timeline_item(world):
    with pytest.raises(InvalidAddress, match="timeline item"):
        raw(wb.cutmaster_mark_beats)(world["path"])


def test_frames_past_the_item_end_are_counted_apart_from_same_frame_beats():
    base = {
        "in_s": 10.0,
        "out_s": 20.0,
        "speed": 1.0,
        "frame_rate": 24.0,
        "item_start_frame": 48,
        "item_end_frame": 48 + 240,
    }
    rows, collapsed, edge = wb.place([10.0, 10.01, 19.99, 19.985], base)
    assert [f for _, f in rows] == [48] and collapsed == 1 and edge == 2


# --- the extra is missing --------------------------------------------------


def test_a_missing_extra_is_reported_before_any_audio_is_decoded(monkeypatch, tmp_path):
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, *a: None if name == "librosa" else real(name, *a)
    )
    decoded = []
    monkeypatch.setattr(beats, "decode_mono", lambda *a, **k: decoded.append(a))
    f = tmp_path / "a.wav"
    f.write_bytes(b"x")
    with pytest.raises(beats.BeatsUnavailable, match="librosa") as err:
        raw(wb.cutmaster_detect_beats)(str(f))
    assert "cutmaster-ai[beats]" in err.value.remediation and decoded == []
    with pytest.raises(beats.BeatsUnavailable):
        raw(wb.cutmaster_mark_beats)("item1")
    assert decoded == []


# --- the Resolve call gate -------------------------------------------------


@needs_librosa
@needs_ffmpeg
def test_with_the_gate_on_the_analysis_runs_with_the_gate_released(world, monkeypatch):
    """CUTMASTER_GATE=1: mark_beats releases the gate for decode and analysis; detect holds it only for reads."""
    monkeypatch.setenv("CUTMASTER_GATE", "1")
    from cutmaster_ai import resolve_gate

    seen = {}
    real = wb._analyse

    def watch(*a, **k):
        seen["held_during_analysis"] = resolve_gate._depth > 0 and resolve_gate._owner is not None
        return real(*a, **k)

    monkeypatch.setattr(wb, "_analyse", watch)
    r = call(wb.cutmaster_mark_beats, "item1", dry_run=True)
    assert r["would_add"] and seen["held_during_analysis"] is False
    assert resolve_gate._depth == 0  # and everything is released at the end
    seen.clear()
    r = call(wb.cutmaster_detect_beats, "item1")
    assert r["beat_frames"] and seen["held_during_analysis"] is False
    assert resolve_gate._depth == 0
    # a write under the gate lands and reads back
    w = call(wb.cutmaster_mark_beats, "item1")
    assert w["verified"] and w["added"] > 0 and resolve_gate._depth == 0


# --- MP3 encoder delay ------------------------------------------------------


def encode_mp3(tmp_path, name, xing):
    """A LAME MP3 of a click track (44.1 kHz), with or without the gapless header."""
    truth = grid(120, 30, start=0.5)
    wav = tmp_path / f"{name}.wav"
    write_wav(wav, clicks(truth, dur=31))
    out = tmp_path / f"{name}.mp3"
    args = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(wav), "-ar", "44100"]
    args += ["-c:a", "libmp3lame", "-b:a", "192k", "-write_xing", "1" if xing else "0", str(out)]
    done = subprocess.run(args, capture_output=True)
    if done.returncode != 0:
        pytest.skip("this ffmpeg has no libmp3lame")
    return out, truth


@needs_librosa
@needs_ffmpeg
def test_an_mp3_with_encoder_delay_is_shifted_for_resolve_but_not_for_a_file(tmp_path, monkeypatch):
    out, truth = encode_mp3(tmp_path, "lame", xing=True)
    probe = beats.playback_offset(str(out))
    assert probe["codec"] == "mp3" and 0.045 < probe["offset_s"] < 0.055  # 1105 + 1152 samples
    assert "encoder delay" in probe["note"]
    # a bare file is in ffmpeg's time: on the clicks, with a note saying Resolve plays it later
    f = call(wb.cutmaster_detect_beats, str(out))
    assert f["resolve_offset_s"] == 0.0 and any("ffmpeg's times" in n for n in f["notes"])
    assert np.abs(deviations(truth, f["beats_s"])).max() < 0.02
    # a media pool clip is in Resolve's: later by the offset, reported in the result
    pool = Clip("mp3clip", "lame.mp3", str(out), {"FPS": "24"})
    w = make_world(timelines=[Tl("tl1", "T", start=TL_START, end=TL_START + 3000)], clips=[pool])
    patch_boilerplate(monkeypatch, wb, w)
    c = call(wb.cutmaster_detect_beats, "mp3clip")
    assert abs(c["resolve_offset_s"] - probe["offset_s"]) < 1e-4
    assert any("later than ffmpeg" in n for n in c["notes"])
    shift = np.median(deviations(c["beats_s"], truth))
    assert abs(shift - probe["offset_s"]) < 0.01


@needs_librosa
@needs_ffmpeg
def test_an_mp3_without_the_header_has_no_offset(tmp_path):
    out, _ = encode_mp3(tmp_path, "plain", xing=False)
    assert beats.playback_offset(str(out))["offset_s"] == 0.0


def test_the_tools_are_classified_and_in_a_toolset():
    from cutmaster_ai.safety import classes
    from cutmaster_ai.surface import DOMAIN_MODULES

    assert classes.classify("cutmaster_detect_beats").cls == "read"
    assert classes.classify("cutmaster_mark_beats").cls == "write"
    assert DOMAIN_MODULES["workflows.beats"] == "audio"
