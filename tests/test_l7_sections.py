"""D1: song sections (utils/sections.py, and ``sections`` / ``which="sections"`` in workflows/beats.py).

The song is synthetic, written by the test (``_sections_song.py``), so nothing third-party is in the
repository. The DSP tests need librosa, scipy and scikit-learn (the ``[beats]`` extra) and the tool
tests also need ffmpeg: both skip when missing. Resolve is a fake from ``l3_fakes``. The beat engine is
faked with the song's known bars, so these tests do not depend on a beat model; the gated real-model
test (``CUTMASTER_REAL_MODELS=1``) runs Beat This! end to end.
"""

from __future__ import annotations

import json
import os
import shutil
import wave

import pytest
from _sections_song import BAR, FORM, SR, bar_starts, song
from l3_fakes import Clip, Item, Tl, make_world, patch_boilerplate, raw

from cutmaster_ai.errors import InvalidAddress, WriteNotApplied
from cutmaster_ai.utils import beat_this, beats, model_backend, model_register
from cutmaster_ai.utils import sections as ss
from cutmaster_ai.workflows import beats as wb

np = pytest.importorskip("numpy")
pytest.importorskip("librosa")
pytest.importorskip("sklearn")
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
TL_START = 86400


@pytest.fixture(scope="module")
def music():
    return song(SR)


@pytest.fixture(scope="module")
def found(music):
    y, _ = music
    return ss.segment(y, SR, bar_starts(), [], beats_per_bar=4)


# ---------------------------------------------------------------------------
# The method
# ---------------------------------------------------------------------------


def test_the_form_is_found_exactly_on_the_known_bars(music, found):
    _, truth = music
    secs = found["sections"]
    assert len(secs) == 8 and found["method"] == "ssm" and found["bars_from"] == "bar_starts"
    starts = [s["start_s"] for s in secs]
    assert sum(abs(a - t[1]) < 0.5 for a, t in zip(starts, truth, strict=True)) >= 7
    assert all(abs(a - t[1]) <= BAR for a, t in zip(starts, truth, strict=True))
    # letters equal the true form under renaming: one letter per kind of part, none shared
    mapping: dict[str, str] = {}
    for s, t in zip(secs, truth, strict=True):
        kind = "intro" if t[0] in ("intro", "outro") else t[0]
        assert mapping.setdefault(s["letter"], kind) == kind
    assert len(set(mapping.values())) == len(mapping) == 4
    assert secs[0]["letter"] == "A" and found["role_source"] == "heuristic"
    # contiguous, the first from 0 and the last to the end of the audio
    assert secs[0]["start_s"] == 0.0 and secs[-1]["end_s"] == pytest.approx(106.0)
    assert all(a["end_s"] == b["start_s"] for a, b in zip(secs, secs[1:], strict=False))
    assert all(s["repeat"] == sum(o["letter"] == s["letter"] for o in secs) for s in secs)
    assert all(0.0 <= s["confidence"] <= 1.0 for s in secs)


def test_roles_are_guessed_from_repeats_and_loudness_and_labelled_as_a_guess(found):
    roles = [s["role_guess"] for s in found["sections"]]
    assert roles == ["intro", "verse", "chorus", "verse", "chorus", "bridge", "chorus", "outro"]
    assert any("heuristic" in n for n in found["notes"])


def test_the_result_is_deterministic(music, found):
    y, _ = music
    again = ss.segment(y, SR, bar_starts(), [], beats_per_bar=4)
    assert again == found


def test_every_nth_beat_stands_in_when_there_are_too_few_bar_starts(music):
    y, _ = music
    beats_s = [i * 0.5 for i in range(208)]
    r = ss.segment(y, SR, [0.0, 2.0], beats_s, beats_per_bar=4)
    assert r["bars_from"] == "beats_every_nth" and len(r["sections"]) == 8


def test_under_the_minimum_bars_gives_no_sections_and_a_note(music):
    y, _ = music
    for bars in (6, ss.MIN_BARS - 1):
        r = ss.segment(y[: int(2 * bars * SR)], SR, bar_starts(2 * bars), [], beats_per_bar=4)
        assert r["sections"] == [] and r["k"] == 0 and f"at least {ss.MIN_BARS}" in r["notes"][0]


def test_exactly_the_minimum_bars_is_analysed_and_does_not_crash(music):
    # 8 bars crashed librosa's recurrence step ("width=3 ..."): the minimum is 2 * width + 3
    y, _ = music
    assert ss.MIN_BARS == 2 * ss.WIDTH + 3 == 9
    r = ss.segment(y[: int(2 * ss.MIN_BARS * SR)], SR, bar_starts(2 * ss.MIN_BARS), [])
    assert r["bars"] == ss.MIN_BARS and r["sections"], r["notes"]
    assert r["sections"][0]["start_s"] == 0.0 and r["sections"][-1]["end_s"] == pytest.approx(18.0)


def test_constant_features_and_silence_return_a_note_instead_of_raising(music, monkeypatch):
    y, _ = music
    quiet = ss.segment(np.zeros(60 * SR, "float32"), SR, bar_starts(60))
    assert quiet["sections"] == [] and "silent" in quiet["notes"][0]
    import librosa
    from librosa.util.exceptions import ParameterError

    def refuse(*a, **k):
        raise ParameterError("Cannot estimate bandwidth from an empty graph")

    monkeypatch.setattr(librosa.segment, "recurrence_matrix", refuse)
    r = ss.segment(y, SR, bar_starts())
    assert r["sections"] == [] and "no structure to compare" in r["notes"][0]


def test_silent_bars_at_either_end_are_one_silent_section_left_out_of_the_clustering(music):
    y, _ = music
    tail = y.copy()
    tail[int(60 * SR) :] = 0.0  # 22 silent bars after 30 played ones
    r = ss.segment(tail, SR, bar_starts())
    secs = r["sections"]
    assert secs[-1]["letter"] == "S" and secs[-1]["role_guess"] == "silence"
    assert secs[-1]["start_s"] == pytest.approx(60.0, abs=0.01) and secs[-1]["loudness_db"] < -60
    assert [s["letter"] for s in secs[:-1]].count("S") == 0 and len(secs) >= 3
    assert abs(secs[1]["start_s"] - 8.0) <= 2.0  # the intro/verse change survives the silence
    lead = np.concatenate([np.zeros(int(20 * SR), "float32"), y])
    r = ss.segment(lead, SR, bar_starts(124), [])
    assert r["sections"][0]["letter"] == "S" and r["sections"][0]["end_s"] == pytest.approx(20.0)
    assert r["sections"][0]["start_s"] == 0.0


def test_no_repeated_structure_says_so():
    rng = np.random.default_rng(0)
    r = ss.segment(rng.standard_normal(60 * SR).astype("float32") * 0.1, SR, bar_starts(60))
    assert any("no repeated structure" in n for n in r["notes"]) == all(
        s["repeat"] == 1 for s in r["sections"]
    )
    t = np.arange(60 * SR) / SR  # a sweep never returns to a sound
    sweep = (0.2 * np.sin(2 * np.pi * (110 * 2 ** (t / 20)) * t)).astype("float32")
    got = ss.segment(sweep, SR, bar_starts(60))
    assert all(s["repeat"] == 1 for s in got["sections"])
    assert any("no repeated structure" in n for n in got["notes"])


def test_a_one_bar_blip_joins_its_more_similar_neighbour():
    # 12 bars: A x5, B x1, A x6; the blip's features sit close to A, so it joins the first A run
    mfcc = np.zeros((2, 12))
    mfcc[0, 5] = 0.2
    runs = [[0, 5, 0], [5, 6, 1], [6, 12, 0]]
    assert ss._merge_short(runs, mfcc) == [[0, 12, 0]]
    mfcc = np.zeros((2, 12))
    mfcc[:, 5] = 5.0
    mfcc[:, 6:] = 4.0  # nearer the run after it
    runs = [[0, 5, 0], [5, 6, 1], [6, 12, 2]]
    assert ss._merge_short(runs, mfcc) == [[0, 5, 0], [5, 12, 2]]


def test_roles_are_guessed_again_without_an_intro_in_the_middle_of_a_song():
    def rows():
        return [
            {"letter": "A", "bars": 4, "loudness_db": -35.0},
            {"letter": "B", "bars": 8, "loudness_db": -20.0},
            {"letter": "B", "bars": 8, "loudness_db": -20.0},
            {"letter": "A", "bars": 4, "loudness_db": -35.0},
        ]

    whole = rows()
    ss.guess_roles(whole)
    assert [s["role_guess"] for s in whole] == ["intro", "chorus", "chorus", "outro"]
    cut = rows()  # a window from inside the song: no intro, no outro
    ss.guess_roles(cut, at_start=False, at_end=False)
    assert [s["role_guess"] for s in cut] == ["verse", "chorus", "chorus", "verse"]


def test_the_register_row_is_a_default_with_a_permissive_licence():
    rows = model_register.feature_models("sections")
    assert [m.id for m in rows] == ["ssm-sections"] and rows[0].default
    assert rows[0].licence == "ISC" and rows[0].commercial_use and not rows[0].downloads


# ---------------------------------------------------------------------------
# The tools: a fake beat engine with the song's known bars, a real file and a fake Resolve
# ---------------------------------------------------------------------------


class SongItem(Item):
    """An audio item showing ``seconds`` of the song from ``in_s``, placed ``at`` frames in.

    ``off_by_one`` makes ``GetSourceStartFrame`` read one frame early, the trap that ``GetLeftOffset``
    corrects (the resolver takes the item's first source frame from ``GetLeftOffset``).
    """

    def __init__(
        self, pool, seconds, in_s=0.0, tl_fps=24.0, clip_fps=24.0, at=48, off_by_one=False
    ):
        n = round(seconds * tl_fps)
        super().__init__("item1", "song.wav", TL_START + at, TL_START + at + n, pool=pool)
        self.track = ("audio", 1)
        self.first = round(in_s * clip_fps)
        self.shown = n
        self.off_by_one = off_by_one

    def GetSourceStartFrame(self):
        return self.first - 1 if self.off_by_one else self.first

    def GetLeftOffset(self):
        return self.first

    def GetSourceEndFrame(self):
        return self.GetSourceStartFrame() + self.shown


def _write_wav(path, y):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(y, -1, 1) * 32767).astype("<i2").tobytes())


def build(tmp_path, monkeypatch, music, *, tl_fps="24", clip_fps="24", in_s=0.0, seconds=104, **kw):
    y, _ = music
    path = tmp_path / "song.wav"
    _write_wav(path, y)
    pool = Clip("clip1", "song.wav", str(path), {"FPS": clip_fps})
    item = SongItem(pool, seconds, in_s, float(tl_fps), float(clip_fps), **kw)
    tl = Tl("tl1", "Song", start=TL_START, end=TL_START + 8000, fps=tl_fps)
    tl.tracks["audio"][0].items = [item]
    w = make_world(timelines=[tl], clips=[pool])
    patch_boilerplate(monkeypatch, wb, w)
    decoded = {"start": 0.0}
    real_decode = beats.decode_mono

    def decode(path, start_s=0.0, duration_s=None, sr=SR):
        decoded["start"] = start_s
        return real_decode(path, start_s, duration_s, sr)

    def fake_analyse(samples, **_):
        dur = len(samples) / SR
        bars = [t - decoded["start"] for t in bar_starts(110) if 0 <= t - decoded["start"] < dur]
        beat_s = [t - decoded["start"] + k * 0.5 for t in bar_starts(110) for k in range(4)]
        beat_s = [t for t in beat_s if 0 <= t < dur]
        return {
            "tempo_bpm": 120.0,
            "tempo_alternatives": {"half": 60.0, "double": 240.0},
            "steady": True,
            "tempo_segments": [{"start_s": 0.0, "end_s": dur, "bpm": 120.0, "beats": len(beat_s)}],
            "beats_s": beat_s,
            "beats_per_bar": 4,
            "bar_starts_s": bars,
            "downbeat_source": "model",
            "downbeat_confidence": 1.0,
            "confidence": 1.0,
            "confidence_parts": {"regularity": 1.0, "beat_strength": 1.0},
            "model": beat_this.model_info("fake"),
            "notes": [],
        }

    monkeypatch.setattr(wb.beats, "decode_mono", decode)
    monkeypatch.setattr(wb.beat_this, "analyse", fake_analyse)
    monkeypatch.setattr(wb.beats, "analyse", fake_analyse)
    monkeypatch.setattr(wb, "_require_for", lambda model: ("beat_this", []))
    monkeypatch.setattr(
        wb.beats, "playback_offset", lambda p: {"offset_s": 0.0, "codec": "wav", "note": None}
    )
    return {"tl": tl, "path": str(path), "item": item, "fake": fake_analyse}


@pytest.fixture
def world(tmp_path, monkeypatch, music):
    return build(tmp_path, monkeypatch, music)


def call(fn, *a, **k):
    return json.loads(raw(fn)(*a, **k))


@needs_ffmpeg
def test_detect_beats_with_sections_on_a_file_and_the_default_output_without(world):
    plain = call(wb.cutmaster_detect_beats, world["path"])
    assert "sections" not in plain and "section_method" not in plain
    r = call(wb.cutmaster_detect_beats, world["path"], sections=True)
    secs = r["sections"]
    assert len(secs) == 8 and r["section_method"] == "ssm" and r["role_source"] == "heuristic"
    assert r["section_model"] == {
        "id": "ssm-sections",
        "label": "Self-similarity sections",
        "licence": "ISC",
    }
    assert r["bars_source"] == "beat_this:model" and "bars_from" not in r
    assert "start_frame" not in secs[0]  # a bare file has no frames
    assert abs(secs[2]["start_s"] - 24.0) < 0.5 and secs[0]["start_s"] == 0.0
    assert any("heuristic" in n for n in r["notes"])
    assert {k for k in plain} <= set(r)  # nothing the default result had is gone


@needs_ffmpeg
def test_an_item_gets_timeline_frames_and_the_last_section_ends_at_the_item(world):
    r = call(wb.cutmaster_detect_beats, "item1", sections=True)
    secs = r["sections"]
    assert secs[0]["start_frame"] == 48
    assert secs[2]["start_frame"] == 48 + round(secs[2]["start_s"] * 24)
    assert [s["bars"] for s in secs] == [
        4,
        8,
        8,
        8,
        8,
        4,
        8,
        4,
    ]  # the outro is not recounted: 96 to 104 s is 4 bars
    assert secs[-1]["end_frame"] == 48 + 104 * 24  # the item shows 104 s of a 106 s file
    assert secs[-1]["end_s"] == 104.0
    assert all(a["end_frame"] == b["start_frame"] for a, b in zip(secs, secs[1:], strict=False))


@needs_ffmpeg
def test_a_window_cuts_the_sections_and_no_section_starts_in_the_pad(world):
    r = call(
        wb.cutmaster_detect_beats,
        world["path"],
        window_start_s=20.0,
        window_end_s=60.0,
        sections=True,
    )
    secs = r["sections"]
    assert secs[0]["start_s"] == 20.0 and secs[-1]["end_s"] == 60.0
    assert all(s["start_s"] >= 20.0 and s["end_s"] <= 60.0 for s in secs)
    assert all(a["end_s"] == b["start_s"] for a, b in zip(secs, secs[1:], strict=False))
    assert sum(s["end_s"] - s["start_s"] for s in secs) == pytest.approx(40.0, abs=0.01)


@needs_ffmpeg
def test_the_mp3_offset_moves_sections_exactly_as_it_moves_beats(world, monkeypatch):
    offset = 0.04702
    monkeypatch.setattr(
        wb.beats, "playback_offset", lambda p: {"offset_s": offset, "codec": "mp3", "note": "mp3"}
    )
    bare = call(wb.cutmaster_detect_beats, world["path"], sections=True, units="seconds")
    assert bare["resolve_offset_s"] == 0.0  # a bare file is in ffmpeg's time
    assert bare["sections"][1]["start_s"] == bare["bar_starts_s"][4]
    item = call(wb.cutmaster_detect_beats, "item1", sections=True, units="both")
    assert item["resolve_offset_s"] == offset
    for sec, bar in ((item["sections"][1], 4), (item["sections"][2], 12)):
        assert sec["start_s"] == pytest.approx(item["bar_starts_s"][bar], abs=1e-3)
        assert sec["start_s"] == pytest.approx(2.0 * bar + offset, abs=0.3)
    # the shift is applied once: the same section, bare and on the item, differ by the offset only
    assert item["bar_starts_s"][4] - bare["bar_starts_s"][4] == pytest.approx(offset, abs=1e-3)
    assert item["sections"][1]["start_s"] - bare["sections"][1]["start_s"] == pytest.approx(
        offset, abs=1e-3
    )


@needs_ffmpeg
def test_mark_beats_sections_plans_and_writes_duration_markers_and_reads_them_back(world):
    tl = world["tl"]
    dry = call(wb.cutmaster_mark_beats, "item1", which="sections", dry_run=True)
    assert dry["dry_run"] and tl.markers == {} and dry["section_model"]["licence"] == "ISC"
    plan = dry["would_add"]
    assert len(plan) == 8 and plan[0][0] == 48 and plan[0][3] > 0
    r = call(wb.cutmaster_mark_beats, "item1", which="sections", color="Cyan")
    assert r["added"] == 8 and r["verified"] and r["skipped_existing"] == []
    assert r["section_method"] == "ssm" and r["role_source"] == "heuristic"
    frames = sorted(tl.markers)
    assert frames == [row[0] for row in plan]
    first = tl.markers[frames[0]]
    assert first["customData"] == "cm-section" and first["color"] == "Cyan"
    assert first["name"] == "A · intro? (4 bars)"
    assert "BPM" in first["note"] and "heuristic" in first["note"]
    ends = frames[1:] + [48 + 104 * 24]
    assert [tl.markers[f]["duration"] for f in frames] == [
        e - f for f, e in zip(frames, ends, strict=True)
    ]
    again = call(wb.cutmaster_mark_beats, "item1", which="sections")
    assert again["added"] == 0 and again["skipped_existing"] == frames


@needs_ffmpeg
def test_mark_beats_sections_refuses_every_and_unknown_or_remote_section_models(world):
    with pytest.raises(InvalidAddress, match="every must be 1"):
        raw(wb.cutmaster_mark_beats)("item1", which="sections", every=2)
    with pytest.raises(InvalidAddress, match="section_model"):
        raw(wb.cutmaster_mark_beats)("item1", which="sections", section_model="nope")
    with pytest.raises(model_backend.BackendUnavailable, match="Replicate") as err:
        raw(wb.cutmaster_mark_beats)("item1", which="sections", section_model="allin1")
    assert err.value.code == "BACKEND_UNAVAILABLE" and "MIT" in str(err.value)
    # the one fix it names is one that exists: no `backend` parameter is mentioned
    assert "ssm" in err.value.remediation and "backend=" not in err.value.remediation
    assert "backend=" not in str(err.value)
    with pytest.raises(model_backend.BackendUnavailable):
        raw(wb.cutmaster_detect_beats)(world["path"], sections=True, section_model="allin1")
    assert world["tl"].markers == {}


def test_allin1_is_refused_before_anything_is_read(monkeypatch):
    def boom(*a, **k):  # pragma: no cover - must not run
        raise AssertionError("decoded")

    monkeypatch.setattr(wb.beats, "decode_mono", boom)
    with pytest.raises(model_backend.BackendUnavailable):
        raw(wb.cutmaster_detect_beats)("/nonexistent.wav", sections=True, section_model="allin1")
    assert ss.ALLIN1_REPLICATE.startswith("sakemin/all-in-one-music-structure-analyzer:")


def test_the_sections_cost_is_added_to_the_over_time_guard(monkeypatch):
    monkeypatch.setattr(wb.beat_this, "x_realtime", lambda: 150.0)
    monkeypatch.setattr(wb.beat_this, "load_seconds", lambda: 1.5)
    monkeypatch.setattr(ss, "cold_start_s", lambda: 0.0)
    wb._guard_run_time("beat_this", 600.0)  # 4 s of beats
    wb._guard_run_time("beat_this", 600.0, True)  # plus about 8 s of sections
    monkeypatch.setattr(ss, "x_realtime", lambda: 10.0)
    with pytest.raises(InvalidAddress, match="narrow the window"):
        wb._guard_run_time("beat_this", 600.0, True)
    monkeypatch.setattr(ss, "cold_start_s", lambda: 40.0)  # a first run compiles numba code
    with pytest.raises(InvalidAddress):
        wb._guard_run_time("beat_this", 30.0, True)


def test_the_librosa_engine_does_not_count_the_numba_compile_twice(monkeypatch):
    # every term of the estimate is pinned, so the result does not depend on the machine's cores or on
    # whether an earlier test loaded the beat model or imported torch
    monkeypatch.setattr(wb.beat_this, "x_realtime", lambda: 150.0)
    monkeypatch.setattr(wb.beat_this, "load_seconds", lambda: 1.5)
    monkeypatch.setattr(wb.beats, "machine_scale", lambda floor: 1.0)
    monkeypatch.setattr(wb.beats, "cold_start_s", lambda: 0.0)  # the engine's own compile: none
    monkeypatch.setattr(ss, "x_realtime", lambda: 1000.0)
    monkeypatch.setattr(ss, "cold_start_s", lambda: 30.0)
    # librosa: 400 / 20 + 2 + 0.4 = 22.4 s; a second 30 s compile on top would be 52 s, over the limit
    wb._guard_run_time("librosa", 400.0, True)
    # Beat This! with the same sections compile: 1200 / 150 + 1.5 + 1.2 + 30 = 40.7 s, over the limit
    with pytest.raises(InvalidAddress):
        wb._guard_run_time("beat_this", 1200.0, True)
    monkeypatch.setattr(ss, "cold_start_s", lambda: 0.0)
    wb._guard_run_time("beat_this", 1200.0, True)  # 10.7 s without it


def test_a_sliver_at_a_window_edge_joins_its_neighbour():
    found = {
        "sections": [
            {"letter": "A", "bars": 2, "start_s": 0.0, "end_s": 4.0, "loudness_db": -30.0},
            {"letter": "B", "bars": 4, "start_s": 4.0, "end_s": 12.0, "loudness_db": -20.0},
            {"letter": "A", "bars": 4, "start_s": 12.0, "end_s": 20.0, "loudness_db": -30.0},
        ],
        "k": 2,
        "method": "ssm",
        "bars_from": "bar_starts",
        "role_source": "heuristic",
    }
    found["sections"][1]["bars"] = 99  # stale: a joined section is recounted
    out = wb._place_sections(found, 0.0, 3.5, 19.0, [4.0, 6.0, 8.0, 10.0], "beat_this:model")
    secs = out["sections"]
    assert secs[0]["start_s"] == 3.5 and secs[0]["end_s"] == 12.0 and secs[0]["letter"] == "B"
    assert secs[-1]["end_s"] == 19.0 and out["bars_source"] == "beat_this:model"
    assert [s["repeat"] for s in secs] == [1, 1] and secs[0]["bars"] == 4  # (12 - 3.5) / 2 s a bar
    assert secs[0]["role_guess"] is None  # a window from inside the song has no intro


# ---------------------------------------------------------------------------
# Item mapping: left offset, retime, NTSC rates, ranges, clips
# ---------------------------------------------------------------------------

FPS_NTSC = {"23.976": 24000 / 1001, "29.97": 30000 / 1001, "24": 24.0}


def _assert_frames_follow_the_item(r, *, in_s, speed, at=48, seconds=30):
    fps = r["item"]["frame_rate"]
    secs = r["sections"]
    for sec in secs:
        want = at + round((sec["start_s"] - in_s) / speed * fps)
        assert sec["start_frame"] == want, (sec["start_s"], sec["start_frame"], want)
    assert secs[0]["start_s"] == pytest.approx(in_s, abs=1e-6) and secs[0]["start_frame"] == at
    assert secs[-1]["end_frame"] == r["item"]["end_frame"] == at + round(seconds * fps)
    assert all(a["end_frame"] == b["start_frame"] for a, b in zip(secs, secs[1:], strict=False))
    return secs


@needs_ffmpeg
@pytest.mark.parametrize(
    "tl_fps, clip_fps",
    [("24", "24"), ("23.976", "23.976"), ("29.97", "29.97"), ("29.97", "23.976")],
)
def test_an_item_with_a_left_offset_maps_sections_to_the_right_frames(
    tmp_path, monkeypatch, music, tl_fps, clip_fps
):
    build(tmp_path, monkeypatch, music, tl_fps=tl_fps, clip_fps=clip_fps, in_s=10.0, seconds=30)
    r = call(wb.cutmaster_detect_beats, "item1", sections=True)
    assert r["item"]["frame_rate"] == pytest.approx(FPS_NTSC[tl_fps], abs=2e-3)
    assert r["item"]["source_in_s"] == pytest.approx(10.0, abs=0.05)
    secs = _assert_frames_follow_the_item(r, in_s=r["item"]["source_in_s"], speed=1.0)
    # the song's verse/chorus change at 24 s is a section start, one frame either way
    near = min(secs, key=lambda s: abs(s["start_s"] - 24.0))
    assert abs(near["start_s"] - 24.0) <= 0.5


@needs_ffmpeg
def test_get_left_offset_corrects_a_source_start_frame_that_reads_one_early(
    tmp_path, monkeypatch, music
):
    build(tmp_path, monkeypatch, music, in_s=10.0, seconds=30, off_by_one=True)
    r = call(wb.cutmaster_detect_beats, "item1", sections=True)
    assert r["item"]["source_in_s"] == pytest.approx(10.0, abs=1e-6)  # not 9.958
    _assert_frames_follow_the_item(r, in_s=10.0, speed=1.0)


@needs_ffmpeg
def test_a_retimed_item_maps_sections_with_its_speed(tmp_path, monkeypatch, music):
    import dataclasses

    build(tmp_path, monkeypatch, music, in_s=10.0, seconds=20)

    def double(item, pool, segments):  # 200%: the item plays two source seconds per timeline second
        seg = segments[0]
        return [dataclasses.replace(seg, out_s=seg.in_s + (seg.out_s - seg.in_s) * 2)], 2.0, None

    monkeypatch.setattr(wb.ffmpeg_audio, "apply_item_speed", double)
    r = call(wb.cutmaster_detect_beats, "item1", sections=True)
    assert r["item"]["speed"] == 2.0 and r["item"]["source_out_s"] == pytest.approx(50.0, abs=0.05)
    secs = _assert_frames_follow_the_item(r, in_s=10.0, speed=2.0, seconds=20)
    assert secs[-1]["end_s"] == pytest.approx(50.0, abs=0.05)


@needs_ffmpeg
def test_a_media_pool_clip_gets_frames_from_the_start_of_the_file(world):
    r = call(wb.cutmaster_detect_beats, "clip1", sections=True)
    assert r["frame_rate"] == 24.0 and "item" not in r
    secs = r["sections"]
    assert len(secs) == 8
    assert all(s["start_frame"] == round(s["start_s"] * 24) for s in secs)
    assert all(s["end_frame"] == round(s["end_s"] * 24) for s in secs)


@needs_ffmpeg
def test_a_range_keeps_the_sections_that_overlap_it_and_cuts_them_to_it(world):
    # timeline seconds: the item starts at frame 48 (2 s); 3 s to 32 s is frames 72 to 768
    r = call(
        wb.cutmaster_mark_beats, "item1", which="sections", from_s=3.0, to_s=32.0, dry_run=True
    )
    rows = r["would_add"]
    assert rows[0][0] == 72  # the first section starts at frame 48 and is cut to the range
    assert all(f >= 72 and f + d <= 768 for f, _, _, d in rows)
    assert rows[-1][0] + rows[-1][3] == 768  # the last overlapping section ends at the range
    assert len(rows) >= 3 and rows[0][2].startswith("A · intro?")
    whole = call(wb.cutmaster_mark_beats, "item1", which="sections", dry_run=True)
    assert len(rows) < len(whole["would_add"])
    with pytest.raises(InvalidAddress, match="no section falls inside"):
        raw(wb.cutmaster_mark_beats)("item1", which="sections", from_s=200.0, dry_run=True)


# ---------------------------------------------------------------------------
# Markers: beat markers first, partial failures, a duration Resolve cuts short
# ---------------------------------------------------------------------------


@needs_ffmpeg
def test_sections_written_after_the_beat_markers_start_one_frame_later(world):
    tl = world["tl"]
    bars = call(wb.cutmaster_mark_beats, "item1", which="downbeats", color="Blue")
    assert bars["added"] > 20 and tl.markers[48]["customData"] == "cm-beat"
    dry = call(wb.cutmaster_mark_beats, "item1", which="sections", dry_run=True)
    assert len(dry["moved_one_frame"]) == 8 and dry["skipped_existing"] == []
    r = call(wb.cutmaster_mark_beats, "item1", which="sections", color="Cyan")
    assert r["added"] == 8 and r["verified"] and r["skipped_existing"] == []
    assert any("one frame after" in n for n in r["notes"])
    plain = call(wb.cutmaster_detect_beats, "item1", sections=True)["sections"]
    for (was, now), sec in zip(r["moved_one_frame"], plain, strict=True):
        assert was == sec["start_frame"] and now == was + 1
        got = tl.markers[now]
        assert got["customData"] == "cm-section" and got["color"] == "Cyan"
        assert now + got["duration"] == sec["end_frame"]  # still ends where the section does
        assert tl.markers[was]["customData"] == "cm-beat"  # the beat marker is untouched
    again = call(wb.cutmaster_mark_beats, "item1", which="sections")
    assert again["added"] == 0 and len(again["skipped_existing"]) == 8


@needs_ffmpeg
def test_a_marker_that_is_not_ours_on_a_section_start_is_left_alone(world):
    tl = world["tl"]
    start = call(wb.cutmaster_mark_beats, "item1", which="sections", dry_run=True)["would_add"][2][
        0
    ]
    tl.AddMarker(start, "Green", "mine", "", 1)
    r = call(wb.cutmaster_mark_beats, "item1", which="sections")
    assert r["added"] == 7 and r["skipped_existing"] == [start] and "moved_one_frame" not in r
    assert tl.markers[start]["name"] == "mine"


@needs_ffmpeg
def test_a_partial_write_of_duration_markers_raises_and_says_how_to_undo(world, monkeypatch):
    tl = world["tl"]
    real, calls = tl.AddMarker, []

    def flaky(frame, color, name, note, duration, custom=""):
        calls.append(frame)
        return False if len(calls) == 4 else real(frame, color, name, note, duration, custom)

    monkeypatch.setattr(tl, "AddMarker", flaky)
    with pytest.raises(WriteNotApplied, match="cm-section") as err:
        raw(wb.cutmaster_mark_beats)("item1", which="sections")
    assert "1 of 8" in str(err.value) and "7 landed" in str(err.value)
    assert len(tl.markers) == 7 and {m["customData"] for m in tl.markers.values()} == {"cm-section"}


@needs_ffmpeg
def test_a_duration_that_resolve_shortens_does_not_read_back_as_written(world, monkeypatch):
    tl = world["tl"]
    real = tl.AddMarker

    def clamp(frame, color, name, note, duration, custom=""):
        return real(frame, color, name, note, min(duration, 100), custom)

    monkeypatch.setattr(tl, "AddMarker", clamp)
    with pytest.raises(WriteNotApplied, match="did not read back"):
        raw(wb.cutmaster_mark_beats)("item1", which="sections")


@needs_ffmpeg
def test_downbeat_color_is_ignored_for_sections_and_the_result_says_so(world):
    r = call(wb.cutmaster_mark_beats, "item1", which="sections", downbeat_color="Red", dry_run=True)
    assert any("downbeat_color is ignored" in n for n in r["notes"])


@needs_ffmpeg
def test_the_marker_limit_for_sections_does_not_tell_you_to_raise_every(world, monkeypatch):
    monkeypatch.setattr(wb, "MAX_MARKERS", 3)
    with pytest.raises(InvalidAddress, match="narrow the range") as err:
        raw(wb.cutmaster_mark_beats)("item1", which="sections", dry_run=True)
    assert "every" not in str(err.value)


# ---------------------------------------------------------------------------
# Roles after a window, and bars that are only a heuristic
# ---------------------------------------------------------------------------


@needs_ffmpeg
def test_a_window_from_inside_the_song_gets_no_intro_or_outro(world):
    whole = call(wb.cutmaster_detect_beats, world["path"], sections=True)["sections"]
    assert whole[0]["role_guess"] == "intro" and whole[-1]["role_guess"] == "outro"
    mid = call(
        wb.cutmaster_detect_beats,
        world["path"],
        window_start_s=20.0,
        window_end_s=60.0,
        sections=True,
    )["sections"]
    assert "intro" not in {s["role_guess"] for s in mid}
    assert "outro" not in {s["role_guess"] for s in mid}
    assert all(s["repeat"] == sum(o["letter"] == s["letter"] for o in mid) for s in mid)


@needs_ffmpeg
def test_librosa_bars_carry_a_warning_and_say_whose_they_are(world, monkeypatch):
    monkeypatch.setattr(
        wb, "_require_for", lambda model: ("librosa" if model == "librosa" else "beat_this", [])
    )
    monkeypatch.setattr(wb.beats, "cold_start_s", lambda: 0.0)
    fake = world["fake"]
    monkeypatch.setattr(
        wb.beats, "analyse", lambda *a, **k: {**fake(a[0]), "downbeat_source": "heuristic"}
    )
    r = call(wb.cutmaster_detect_beats, world["path"], sections=True, model="librosa")
    assert r["bars_source"] == "librosa:heuristic"
    assert any("bar phase may be off" in n for n in r["notes"])
    ok = call(
        wb.cutmaster_detect_beats, world["path"], sections=True
    )  # Beat This! bars: no warning
    assert not any("bar phase may be off" in n for n in ok["notes"])


def test_the_tools_keep_their_classes():
    from cutmaster_ai.safety import classes

    assert classes.classify("cutmaster_detect_beats").cls == "read"
    assert classes.classify("cutmaster_mark_beats").cls == "write"


# ---------------------------------------------------------------------------
# Real model: Beat This! bars on the synthetic song (CUTMASTER_REAL_MODELS=1)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    os.environ.get("CUTMASTER_REAL_MODELS") != "1", reason="set CUTMASTER_REAL_MODELS=1"
)
@needs_ffmpeg
def test_real_beat_this_bars_end_to_end(tmp_path, music):
    st = beat_this.status(verify=True)
    if not st["available"]:
        pytest.skip(f"Beat This! is not available: {st['reason']}")
    y, truth = music
    path = tmp_path / "song.wav"
    _write_wav(path, y)
    r = json.loads(raw(wb.cutmaster_detect_beats)(str(path), sections=True, model="beat_this"))
    secs = r["sections"]
    assert r["bars_source"] == "beat_this:model" and len(secs) == len(FORM)
    hits = sum(abs(s["start_s"] - t[1]) <= 0.5 for s, t in zip(secs, truth, strict=True))
    assert hits >= 7, [(s["start_s"], t[1]) for s, t in zip(secs, truth, strict=True)]
