"""L8-R-033: a transcript time is a timeline time.

The extracted audio puts each audio item at its own timeline position (silence in the gaps
and before a late first item), so a tone at timeline time T in the edit is at T in the WAV,
in the concatenated path and in the per-clip path. Everything here runs against real ffmpeg
and WAV sources with clicks at known source times; only Resolve is faked.
"""

from __future__ import annotations

import asyncio
import shutil
import subprocess
from pathlib import Path

import pytest
from tests.cutmaster import _audio_fixtures as audio
from tests.resolve_fakes import FakeTimeline

from cutmaster_ai.cutmaster.core.director import CutSegment
from cutmaster_ai.cutmaster.media import ffmpeg_audio
from cutmaster_ai.cutmaster.resolve_ops.segments import resolve_segments
from cutmaster_ai.cutmaster.stt import per_clip

pytestmark = pytest.mark.skipif(
    not (shutil.which("ffmpeg") or Path("/opt/homebrew/bin/ffmpeg").exists()),
    reason="ffmpeg not installed",
)

FPS = 24.0
TL_START = 86400  # Resolve's default timeline start frame
# ffmpeg's atempo (WSOLA) moves an onset by up to one analysis window (about 50 ms measured at
# 50% on 48 kHz media, 12 ms at 200%): a retimed item is on the clock to about one frame.
RETIME_TOL = 0.06


class Mp:
    """A media pool item for a file."""

    def __init__(self, path, fps=24.0, name="clip"):
        self.path, self.fps, self.name = str(path), fps, name

    def GetName(self):
        return self.name

    def GetUniqueId(self):
        return f"mp-{self.name}"

    def GetClipProperty(self, key=None):
        props = {"File Path": self.path, "FPS": str(self.fps), "Type": "Audio"}
        return props if key is None else props.get(key)


class Item:
    """An audio timeline item: starts ``at`` frames after the timeline start, ``dur`` frames long."""

    def __init__(self, mp, at, dur, src_start=0, speed_pct=None, tl_start=TL_START):
        self.mp, self.start, self.dur, self.src_start = mp, tl_start + at, dur, src_start
        if speed_pct is not None:
            self.GetSpeed = lambda: {"Percentage": speed_pct}

    def GetStart(self):
        return self.start

    def GetEnd(self):
        return self.start + self.dur

    def GetDuration(self):
        return self.dur

    def GetSourceStartFrame(self):
        return self.src_start

    def GetLeftOffset(self):
        return self.src_start

    def GetMediaPoolItem(self):
        return self.mp

    def GetName(self):
        return self.mp.name


def timeline(*tracks, fps="24"):
    tl = FakeTimeline(start=TL_START, end=TL_START + 2000, fps=fps, tracks={"audio": list(tracks)})
    tl.GetTrackName = lambda kind, index: ""
    return tl


@pytest.fixture(autouse=True)
def _no_resolve(monkeypatch):
    monkeypatch.setattr(ffmpeg_audio, "_boilerplate", lambda: (None, object(), None))


@pytest.fixture
def src(tmp_path):
    """A 10 s source with clicks at 1, 3, 6 and 8 s."""
    return Mp(audio.write_wav(tmp_path / "src.wav", 10.0, clicks=[1.0, 3.0, 6.0, 8.0]))


def extract(tl, tmp_path, track=1):
    out = tmp_path / "out.wav"
    info = ffmpeg_audio.extract_timeline_audio(tl, out, track)
    return out, info


def assert_times(got, want, tol=0.003):
    assert len(got) == len(want), (got, want)
    assert got == pytest.approx(want, abs=tol)


# --- the bug: gaps ---------------------------------------------------------------------------


def test_a_gap_between_items_does_not_pull_later_audio_earlier(src, tmp_path):
    """Regression: items played 2 s and 10 s into the timeline with a gap between them; the
    concatenated WAV used to put the second item's clicks at 5 s and 7 s."""
    tl = timeline(
        [
            Item(src, at=48, dur=96, src_start=0),  # timeline 2..6 s plays source 0..4 s
            Item(src, at=240, dur=96, src_start=120),  # timeline 10..14 s plays source 5..9 s
        ]
    )
    out, info = extract(tl, tmp_path)
    assert_times(audio.onsets(out), [3.0, 5.0, 11.0, 13.0])
    assert info["duration_s"] == pytest.approx(14.0, abs=0.001)
    assert info["segments"] == 2
    assert info["silence_s"] == pytest.approx(6.0, abs=0.001)


def test_a_first_item_that_starts_late_is_preceded_by_silence(src, tmp_path):
    """The case the L8 live-verification agent measured: A1 starts 48 frames in."""
    tl = timeline([Item(src, at=48, dur=240, src_start=0)])
    out, info = extract(tl, tmp_path)
    assert_times(audio.onsets(out), [3.0, 5.0, 8.0, 10.0])
    assert audio.onsets(out)[0] == pytest.approx(1.0 + 48 / FPS, abs=0.003)
    assert info["duration_s"] == pytest.approx(12.0, abs=0.001)


def test_items_butted_end_to_end_have_no_padding(src, tmp_path):
    tl = timeline([Item(src, at=0, dur=96, src_start=0), Item(src, at=96, dur=96, src_start=120)])
    out, info = extract(tl, tmp_path)
    assert_times(audio.onsets(out), [1.0, 3.0, 5.0, 7.0])
    assert info["silence_s"] == pytest.approx(0.0, abs=0.001)


def test_a_disabled_item_neither_moves_nor_shifts_its_neighbours(src, tmp_path):
    """Enabled or not, an item is at its own position; the ones after it do not move."""
    off = Item(src, at=0, dur=96, src_start=0)
    off.GetClipEnabled = lambda: False
    tl = timeline([off, Item(src, at=240, dur=96, src_start=120)])
    out, _ = extract(tl, tmp_path)
    assert_times(audio.onsets(out), [1.0, 3.0, 11.0, 13.0])


def test_the_timeline_start_frame_is_not_part_of_the_time(src, tmp_path):
    """A timeline that starts at 01:00:00:00 and one that starts at frame 0 give the same WAV."""
    first = timeline([Item(src, at=48, dur=96, src_start=0, tl_start=0)])
    first.GetStartFrame = lambda: 0
    out, _ = extract(first, tmp_path)
    assert_times(audio.onsets(out), [3.0, 5.0])


def test_an_overlap_keeps_every_remaining_sample_at_its_true_time(src, tmp_path):
    """Two items that overlap by one second: the later one loses its head, nothing moves."""
    tl = timeline(
        [
            Item(src, at=0, dur=96, src_start=0),  # timeline 0..4 s: source 0..4 s (clicks 1, 3)
            Item(src, at=72, dur=96, src_start=120),  # timeline 3..7 s: source 5..9 s (6, 8)
        ]
    )
    out, _ = extract(tl, tmp_path)
    # source 5..9 s plays from timeline 3 s, so its clicks are at 3 + 1 = 4 s and 3 + 3 = 6 s
    assert_times(audio.onsets(out), [1.0, 3.0, 4.0, 6.0])


# --- other tracks, a retime, a different rate ------------------------------------------------


def test_each_track_is_on_the_timeline_clock_and_tracks_do_not_mix(src, tmp_path):
    other = Mp(audio.write_wav(tmp_path / "b.wav", 4.0, clicks=[0.5]), name="b")
    tl = timeline(
        [Item(src, at=48, dur=96, src_start=0)],
        [Item(other, at=120, dur=48, src_start=0)],
    )
    a1, _ = extract(tl, tmp_path, 1)
    assert_times(audio.onsets(a1), [3.0, 5.0])
    a2, info = extract(tl, tmp_path, 2)
    assert_times(audio.onsets(a2), [5.5])  # 120 frames = 5 s, plus 0.5 s into the clip
    assert info["duration_s"] == pytest.approx(7.0, abs=0.001)


def test_a_retimed_item_is_stretched_to_the_length_it_plays(src, tmp_path):
    """200%: 48 timeline frames (2 s) play 4 s of source, so clicks at 1 s and 3 s of source
    land at 0.5 s and 1.5 s into the item."""
    tl = timeline([Item(src, at=48, dur=48, src_start=0, speed_pct=200.0)])
    out, info = extract(tl, tmp_path)
    assert_times(audio.onsets(out), [2.5, 3.5], tol=RETIME_TOL)
    assert info["duration_s"] == pytest.approx(4.0, abs=0.001)


def test_a_slowed_item_covers_half_the_source(src, tmp_path):
    tl = timeline([Item(src, at=0, dur=96, src_start=0, speed_pct=50.0)])  # 4 s plays 2 s of source
    out, info = extract(tl, tmp_path)
    assert_times(audio.onsets(out), [2.0], tol=RETIME_TOL)  # source click at 1 s -> 2 s
    assert info["duration_s"] == pytest.approx(4.0, abs=0.001)


def test_a_freeze_is_left_as_silence_not_shifted(src, tmp_path):
    tl = timeline(
        [
            Item(src, at=0, dur=48, src_start=0, speed_pct=0.0),
            Item(src, at=48, dur=96, src_start=120),
        ]
    )
    out, _ = extract(tl, tmp_path)
    assert_times(audio.onsets(out), [3.0, 5.0])  # source clicks 6 s and 8 s, item at 2 s, in at 5 s


def test_a_source_at_another_frame_rate_on_a_23_976_timeline(tmp_path):
    """30 fps media on a 23.976 timeline: the in-point counts source frames, the placement
    counts timeline frames."""
    mp = Mp(audio.write_wav(tmp_path / "s.wav", 10.0, clicks=[6.0]), fps=30.0)
    tl = timeline([Item(mp, at=48, dur=96, src_start=150)], fps="23.976")  # source in = 5 s
    out, _ = extract(tl, tmp_path)
    assert_times(audio.onsets(out), [48 / 23.976 + (6.0 - 5.0)], tol=0.003)


def test_an_aac_source_keeps_its_time(tmp_path):
    wav = audio.write_wav(tmp_path / "s.wav", 6.0, clicks=[2.0])
    m4a = tmp_path / "s.m4a"
    ffmpeg = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    subprocess.run(
        [ffmpeg, "-nostdin", "-loglevel", "error", "-y", "-i", str(wav), "-c:a", "aac", str(m4a)],
        check=True,
    )
    tl = timeline([Item(Mp(m4a), at=48, dur=144, src_start=0)])
    out, _ = extract(tl, tmp_path)
    assert_times(audio.onsets(out), [4.0], tol=1 / FPS)


def test_an_unplayable_item_raises_rather_than_shifting(src, tmp_path):
    tl = timeline([Item(src, at=0, dur=48, src_start=0, speed_pct=-100.0)])
    with pytest.raises(ValueError, match="unresolvable"):
        extract(tl, tmp_path)


# --- assemble_on_timeline --------------------------------------------------------------------


def test_assemble_pads_a_short_piece_and_cuts_a_long_one(tmp_path):
    short = audio.write_wav(tmp_path / "short.wav", 0.5, clicks=[0.0])
    long = audio.write_wav(tmp_path / "long.wav", 3.0, clicks=[0.0, 1.5])
    out = tmp_path / "o.wav"
    total = ffmpeg_audio.assemble_on_timeline(
        [(short, 16000, 16000), (long, 48000, 32000)], out, 16000, 1
    )
    assert total == 80000  # the long piece is cut to 2 s: ends at 5 s
    assert_times(audio.onsets(out), [1.0, 3.0, 4.5])
    assert audio.duration_s(out) == pytest.approx(5.0)


def test_assemble_rejects_a_wav_in_another_format(tmp_path):
    wav = audio.write_wav(tmp_path / "a.wav", 1.0, rate=8000)
    with pytest.raises(RuntimeError, match="16-bit"):
        ffmpeg_audio.assemble_on_timeline([(wav, 0, 8000)], tmp_path / "o.wav", 16000, 1)


@pytest.mark.parametrize(
    ("speed", "chain"),
    [(2.0, "atempo=2"), (0.25, "atempo=0.5,atempo=0.5"), (150.0, "atempo=100,atempo=1.5")],
)
def test_atempo_chain_stays_inside_ffmpegs_per_stage_range(speed, chain):
    assert ffmpeg_audio.atempo_filter(speed) == chain


# --- the per-clip path -----------------------------------------------------------------------


def _transcribe_clicks(spec):
    """A stand-in for the STT engine: one 'word' at each click, in the clip's own time."""
    return [
        {"word": f"w{i}", "speaker_id": "S1", "start_time": t, "end_time": t + 0.04}
        for i, t in enumerate(audio.onsets(spec.wav_path))
    ]


def _per_clip_words(tl, tmp_path, track=1):
    specs = per_clip.build_clip_audio_specs(tl, track_index=track, project=object())
    specs = per_clip.extract_per_clip_audio(specs, tmp_path / "clips")
    words, _ = asyncio.run(
        per_clip.transcribe_per_clip(
            specs, use_cache=False, cache_root=tmp_path / "cache", transcribe_fn=_transcribe_clicks
        )
    )
    return specs, words


def test_per_clip_offsets_are_timeline_positions(src, tmp_path):
    tl = timeline([Item(src, at=48, dur=96, src_start=0), Item(src, at=240, dur=96, src_start=120)])
    specs, words = _per_clip_words(tl, tmp_path)
    assert [s.timeline_offset_s for s in specs] == [2.0, 10.0]
    assert_times([w["start_time"] for w in words], [3.0, 5.0, 11.0, 13.0])


def test_per_clip_and_concatenated_transcripts_agree(src, tmp_path):
    """Same timeline, both paths: a click has the same time either way."""
    tl = timeline([Item(src, at=48, dur=96, src_start=0), Item(src, at=240, dur=96, src_start=120)])
    _, words = _per_clip_words(tl, tmp_path)
    out, _ = extract(tl, tmp_path)
    assert_times([w["start_time"] for w in words], audio.onsets(out))


def test_per_clip_retimed_item_lands_on_the_timeline_clock(src, tmp_path):
    tl = timeline([Item(src, at=48, dur=48, src_start=0, speed_pct=200.0)])
    specs, words = _per_clip_words(tl, tmp_path)
    assert specs[0].speed == pytest.approx(2.0)
    assert audio.duration_s(specs[0].wav_path) == pytest.approx(2.0, abs=RETIME_TOL)
    assert_times([w["start_time"] for w in words], [2.5, 3.5], tol=RETIME_TOL)


# --- the mappers downstream take the same clock ----------------------------------------------


def test_a_transcript_time_maps_to_the_source_frame_it_was_spoken_at(src, tmp_path):
    """The click the audio carries at timeline time T is the source frame resolve_segments
    returns for a Director segment starting at T: the audio, the transcript and the cut
    agree across a gap."""
    from unittest.mock import MagicMock

    items = [Item(src, at=48, dur=96, src_start=0), Item(src, at=240, dur=96, src_start=120)]
    out, _ = extract(timeline(items), tmp_path)

    video = []
    for it in items:  # the same two edits on V1, with file-relative in-points
        v = MagicMock()
        v.GetStart.return_value, v.GetEnd.return_value = it.GetStart(), it.GetEnd()
        v.GetLeftOffset.return_value = it.src_start
        v.GetSourceStartFrame.return_value = it.src_start
        v.GetName.return_value = "src"
        mp = MagicMock()
        mp.GetUniqueId.return_value = "mp-src"
        mp.GetName.return_value = "src"
        mp.GetClipProperty.side_effect = lambda k: {"FPS": "24"}.get(k)
        v.GetMediaPoolItem.return_value = mp
        v.GetSpeed.return_value = {"Percentage": 100.0}
        video.append(v)
    vtl = MagicMock()
    vtl.GetSetting.side_effect = lambda k: FPS if k == "timelineFrameRate" else None
    vtl.GetStartFrame.return_value = TL_START
    vtl.GetItemListInTrack.return_value = video

    expected_source_s = {3.0: 1.0, 5.0: 3.0, 11.0: 6.0, 13.0: 8.0}
    for t in audio.onsets(out):
        t = round(t, 3)
        [seg] = resolve_segments(vtl, [CutSegment(start_s=t, end_s=t + 0.5, reason="")])
        assert seg.source_in_frame / 24.0 == pytest.approx(expected_source_s[round(t)], abs=0.05)
