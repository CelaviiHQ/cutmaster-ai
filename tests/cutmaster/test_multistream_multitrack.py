"""L8-E-026 (multi-stream sources) and L8-E-038 (several dialogue tracks).

Real ffmpeg and real WAV/MOV sources with clicks at known times; only Resolve is faked and the
speech-to-text engine is a stand-in that reports a word at every click it finds in the audio it
is given. Everything is checked on the timeline clock: ``tests/cutmaster/test_transcript_timing.py``
pins that property for one track and one stream, and it has to survive both.
"""

from __future__ import annotations

import asyncio
import shutil
import subprocess
from pathlib import Path

import pytest
from tests.cutmaster import _audio_fixtures as audio
from tests.resolve_fakes import FakeTimeline

from cutmaster_ai.cutmaster.media import ffmpeg_audio
from cutmaster_ai.cutmaster.stt import multitrack, per_clip

FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
pytestmark = pytest.mark.skipif(not Path(FFMPEG).exists(), reason="ffmpeg not installed")

FPS = 24.0
TL_START = 86400


# --- fakes (as in test_transcript_timing) ---------------------------------------------------


class Mp:
    def __init__(self, path, name="clip", fps=24.0):
        self.path, self.name, self.fps = str(path), name, fps

    def GetName(self):
        return self.name

    def GetUniqueId(self):
        return f"mp-{self.name}"

    def GetClipProperty(self, key=None):
        props = {"File Path": self.path, "FPS": str(self.fps), "Type": "Audio"}
        return props if key is None else props.get(key)


class Item:
    def __init__(self, mp, at, dur, src_start=0, speed_pct=None):
        self.mp, self.start, self.dur, self.src_start = mp, TL_START + at, dur, src_start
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


def timeline(*tracks, names=None):
    tl = FakeTimeline(start=TL_START, end=TL_START + 4000, fps="24", tracks={"audio": list(tracks)})
    labels = names or {}
    tl.GetTrackName = lambda kind, index: labels.get(index, "")
    return tl


@pytest.fixture(autouse=True)
def _no_resolve(monkeypatch):
    monkeypatch.setattr(ffmpeg_audio, "_boilerplate", lambda: (None, object(), None))


def ff(*args):
    subprocess.run([FFMPEG, "-nostdin", "-loglevel", "error", "-y", *map(str, args)], check=True)


def multi_stream(path, *wavs) -> Path:
    """A .mov with one audio stream per WAV (the shape of a multi-channel MXF)."""
    args = []
    for w in wavs:
        args += ["-i", w]
    for i in range(len(wavs)):
        args += ["-map", f"{i}:a"]
    ff(*args, "-c:a", "pcm_s16le", path)
    return Path(path)


def times(path, tol=0.003):
    return audio.onsets(path)


def assert_times(got, want, tol=0.003):
    assert len(got) == len(want), (got, want)
    assert got == pytest.approx(want, abs=tol)


def peak(path) -> int:
    samples, _ = audio.read_samples(path)
    return max((abs(s) for s in samples), default=0)


def extract_range(src, tmp_path, in_s=0.0, out_s=6.0, speed=1.0, name="o.wav"):
    out = tmp_path / name
    ffmpeg_audio.extract_range_wav(src, in_s, out_s, out, 16000, 1, speed)
    return out


# --- E-026: several audio streams in one source ---------------------------------------------


@pytest.fixture
def dead(tmp_path):
    return audio.write_wav(tmp_path / "dead.wav", 6.0)


def test_the_bug_ffmpeg_default_picks_the_dead_stream(tmp_path, dead):
    """The control: with one silent and one live stream ffmpeg's own choice transcribes as silence."""
    live = audio.write_wav(tmp_path / "live.wav", 6.0, clicks=[1.0, 2.5])
    src = multi_stream(tmp_path / "two.mov", dead, live)
    out = tmp_path / "default.wav"
    ff("-i", src, "-vn", "-ac", 1, "-ar", 16000, out)
    assert peak(out) == 0


def test_a_silent_first_stream_does_not_hide_the_live_one(tmp_path, dead):
    live = audio.write_wav(tmp_path / "live.wav", 6.0, clicks=[1.0, 2.5])
    src = multi_stream(tmp_path / "two.mov", dead, live)
    assert ffmpeg_audio.audio_stream_channels(src) == (1, 1)
    out = extract_range(src, tmp_path)
    assert_times(audio.onsets(out), [1.0, 2.5])
    assert peak(out) > 18000  # summed, not averaged down: the live stream keeps its level


def test_every_stream_is_heard_and_the_clicks_stay_on_the_clock(tmp_path):
    a = audio.write_wav(tmp_path / "a.wav", 6.0, clicks=[1.0, 4.0])
    b = audio.write_wav(tmp_path / "b.wav", 6.0, clicks=[2.0, 5.0])
    c = audio.write_wav(tmp_path / "c.wav", 6.0)
    src = multi_stream(tmp_path / "three.mov", a, b, c)
    out = extract_range(src, tmp_path)
    assert_times(audio.onsets(out), [1.0, 2.0, 4.0, 5.0])
    assert audio.duration_s(out) == pytest.approx(6.0, abs=0.01)


def test_a_range_into_a_multi_stream_source_keeps_its_time(tmp_path, dead):
    live = audio.write_wav(tmp_path / "live.wav", 6.0, clicks=[1.0, 2.5, 4.5])
    src = multi_stream(tmp_path / "two.mov", dead, live)
    out = extract_range(src, tmp_path, in_s=2.0, out_s=5.0)
    assert_times(audio.onsets(out), [0.5, 2.5])  # source 2.5 s and 4.5 s, range starts at 2 s


def test_a_stereo_and_a_mono_stream_are_all_summed(tmp_path):
    stereo_dead = tmp_path / "sd.wav"
    ff("-f", "lavfi", "-i", "anullsrc=r=16000:cl=stereo", "-t", 6, stereo_dead)
    live = audio.write_wav(tmp_path / "live.wav", 6.0, clicks=[1.5])
    src = multi_stream(tmp_path / "mixed.mov", stereo_dead, live)
    assert ffmpeg_audio.audio_stream_channels(src) == (2, 1)
    assert_times(audio.onsets(extract_range(src, tmp_path)), [1.5])


def test_a_retimed_multi_stream_item_is_stretched_on_the_clock(tmp_path, dead):
    live = audio.write_wav(tmp_path / "live.wav", 6.0, clicks=[1.0, 3.0])
    src = multi_stream(tmp_path / "two.mov", dead, live)
    out = extract_range(src, tmp_path, in_s=0.0, out_s=4.0, speed=2.0)
    assert_times(audio.onsets(out), [0.5, 1.5], tol=0.06)
    assert audio.duration_s(out) == pytest.approx(2.0, abs=0.06)


def test_a_single_stream_source_is_read_exactly_as_before(tmp_path, monkeypatch):
    wav = audio.write_wav(tmp_path / "one.wav", 6.0, clicks=[1.0])
    seen = []
    real = ffmpeg_audio.tools.run

    def spy(cmd, default_timeout, what):
        seen.append(cmd)
        return real(cmd, default_timeout, what)

    monkeypatch.setattr(ffmpeg_audio.tools, "run", spy)
    out = extract_range(wav, tmp_path)
    assert_times(audio.onsets(out), [1.0])
    [ffmpeg_cmd] = [c for c in seen if "-i" in c and "-ss" in c]
    assert "-filter_complex" not in ffmpeg_cmd and "-map" not in ffmpeg_cmd
    assert "-vn" in ffmpeg_cmd and ffmpeg_cmd[ffmpeg_cmd.index("-ac") + 1] == "1"


def test_a_source_that_cannot_be_probed_falls_back_to_the_default(tmp_path, monkeypatch):
    wav = audio.write_wav(tmp_path / "one.wav", 6.0, clicks=[1.0])
    monkeypatch.setattr(ffmpeg_audio, "audio_stream_channels", lambda src: ())
    assert_times(audio.onsets(extract_range(wav, tmp_path)), [1.0])


def test_the_merge_filter_text():
    assert (
        ffmpeg_audio.merge_streams_filter((1, 1))
        == "[0:a:0][0:a:1]amerge=inputs=2,pan=mono|c0=c0+c1[a]"
    )
    assert (
        ffmpeg_audio.merge_streams_filter((2, 1), "atempo=2")
        == "[0:a:0][0:a:1]amerge=inputs=2,pan=mono|c0=c0+c1+c2,atempo=2[a]"
    )


def test_a_multi_stream_source_in_the_timeline_extract_keeps_timeline_time(tmp_path, dead):
    """The E-026 change must not move a word: item 2 s into the timeline, source clicks at 1 s."""
    live = audio.write_wav(tmp_path / "live.wav", 6.0, clicks=[1.0, 3.0])
    src = Mp(multi_stream(tmp_path / "two.mov", dead, live))
    tl = timeline([Item(src, at=48, dur=96, src_start=0)])
    out = tmp_path / "tl.wav"
    ffmpeg_audio.extract_timeline_audio(tl, out, 1)
    assert_times(audio.onsets(out), [3.0, 5.0])


def test_the_per_clip_path_reads_every_stream_too(tmp_path, dead):
    live = audio.write_wav(tmp_path / "live.wav", 6.0, clicks=[1.0, 3.0])
    src = Mp(multi_stream(tmp_path / "two.mov", dead, live))
    tl = timeline([Item(src, at=48, dur=96, src_start=0)])
    specs = per_clip.build_clip_audio_specs(tl, track_index=1, project=object())
    specs = per_clip.extract_per_clip_audio(specs, tmp_path / "clips")
    assert_times(audio.onsets(Path(specs[0].wav_path)), [1.0, 3.0])


# --- E-038: several dialogue tracks ---------------------------------------------------------


@pytest.fixture
def interview(tmp_path):
    """Host on A1 (source clicks at 1 s and 4 s), guest on A2 (2 s and 5 s)."""
    host = Mp(audio.write_wav(tmp_path / "host.wav", 8.0, clicks=[1.0, 4.0]), name="host")
    guest = Mp(audio.write_wav(tmp_path / "guest.wav", 8.0, clicks=[2.0, 5.0]), name="guest")
    # Both tracks have a clip 1 s into the timeline; the second track's starts 1 s later again.
    tl = timeline(
        [Item(host, at=24, dur=192, src_start=0)],
        [Item(guest, at=24, dur=192, src_start=0)],
        names={1: "Host", 2: "Guest"},
    )
    return tl


def click_words(wav):
    """A stand-in engine: a word at every click in the audio it is handed."""
    return [
        {
            "word": f"w{i}",
            "speaker_id": "S1",
            "start_time": t,
            "end_time": t + 0.04,
            "confidence": 0.9,
        }
        for i, t in enumerate(audio.onsets(wav))
    ]


def test_each_track_is_transcribed_and_merged_by_timeline_time(interview, tmp_path):
    out = multitrack.transcribe_timeline_tracks(
        interview, [1, 2], tmp_path / "w", transcribe_fn=click_words
    )
    words = out["words"]
    assert [round(w["start_time"], 2) for w in words] == [2.0, 3.0, 5.0, 6.0]
    assert [w["track"] for w in words] == [1, 2, 1, 2]
    assert [w["speaker_id"] for w in words] == ["S1", "S2", "S1", "S2"]
    assert [w["track_name"] for w in words] == ["Host", "Guest", "Host", "Guest"]
    assert {w["diarized_speaker"] for w in words} == {"S1"}
    assert [r["track"] for r in out["tracks"]] == [1, 2]
    assert out["mode"] == "separate" and out["per_clip"] is False
    assert out["stats"]["cross_track_duplicates"] == 0


def test_the_times_equal_the_single_track_extract(interview, tmp_path):
    """The merged transcript puts a click where the one-track extract of that track puts it."""
    out = multitrack.transcribe_timeline_tracks(
        interview, [1, 2], tmp_path / "w", transcribe_fn=click_words
    )
    a1 = tmp_path / "a1.wav"
    ffmpeg_audio.extract_timeline_audio(interview, a1, 1)
    a1_onsets = audio.onsets(a1)
    host_words = [w["start_time"] for w in out["words"] if w["track"] == 1]
    assert_times(host_words, a1_onsets)


def test_the_track_wavs_are_kept_when_a_work_dir_is_given(interview, tmp_path):
    out = multitrack.transcribe_timeline_tracks(
        interview, [1, 2], tmp_path / "w", transcribe_fn=click_words
    )
    for row in out["tracks"]:
        assert Path(row["path"]).exists() and row["path"].endswith(f"track_A{row['track']}.wav")


def test_without_a_work_dir_nothing_is_left_behind(interview):
    out = multitrack.transcribe_timeline_tracks(interview, [1, 2], transcribe_fn=click_words)
    assert len(out["words"]) == 4
    assert not Path(out["tracks"][0]["path"]).exists()


def test_default_tracks_are_the_dialogue_labelled_ones(tmp_path):
    a = Mp(audio.write_wav(tmp_path / "a.wav", 4.0, clicks=[1.0]), name="a")
    b = Mp(audio.write_wav(tmp_path / "b.wav", 4.0, clicks=[2.0]), name="b")
    music = Mp(audio.write_wav(tmp_path / "m.wav", 4.0, clicks=[3.0]), name="m")
    tl = timeline(
        [Item(a, at=0, dur=96)],
        [Item(b, at=0, dur=96)],
        [Item(music, at=0, dur=96)],
        names={1: "Dialogue Host", 2: "Dialogue Guest", 3: "Music"},
    )
    out = multitrack.transcribe_timeline_tracks(tl, None, transcribe_fn=click_words)
    assert [r["track"] for r in out["tracks"]] == [1, 2]
    assert [round(w["start_time"], 2) for w in out["words"]] == [1.0, 2.0]


def test_an_empty_track_is_left_out_and_named(interview, tmp_path):
    tl = timeline(interview.GetItemListInTrack("audio", 1), [], names={1: "Host"})
    out = multitrack.transcribe_timeline_tracks(tl, [1, 2], transcribe_fn=click_words)
    assert [r["track"] for r in out["tracks"]] == [1]
    assert "No items on audio track 2" in out["left_out"][2]


def test_all_tracks_empty_is_an_error(tmp_path):
    tl = timeline([], [])
    with pytest.raises(ValueError, match="No audio could be read from track"):
        multitrack.transcribe_timeline_tracks(tl, [1, 2], transcribe_fn=click_words)


def test_speaker_from_diarization_keeps_the_providers_ids(interview, tmp_path):
    def fn(wav):
        return [{**w, "speaker_id": "S2"} for w in click_words(wav)]

    out = multitrack.transcribe_timeline_tracks(
        interview, [1, 2], transcribe_fn=fn, speaker_from="diarization"
    )
    assert {w["speaker_id"] for w in out["words"]} == {"S2"}
    assert {w["track"] for w in out["words"]} == {1, 2}


def test_mix_mode_transcribes_one_wav_with_both_tracks_on_the_clock(interview, tmp_path):
    seen = []

    def fn(wav):
        seen.append(Path(wav))
        return click_words(wav)

    out = multitrack.transcribe_timeline_tracks(
        interview, [1, 2], tmp_path / "w", mode="mix", transcribe_fn=fn
    )
    assert len(seen) == 1 and seen[0].name == "mix.wav"
    assert [round(w["start_time"], 2) for w in out["words"]] == [2.0, 3.0, 5.0, 6.0]
    assert all("track" not in w for w in out["words"])
    assert out["tracks"][0]["name"] == "mix" and out["tracks"][0]["mixed_tracks"] == [1, 2]
    assert audio.duration_s(seen[0]) == pytest.approx(9.0, abs=0.01)  # 1 s in + 8 s of source


def test_the_mixdown_is_equal_power_and_pads_the_shorter_track(tmp_path):
    long = audio.write_wav(tmp_path / "long.wav", 6.0, clicks=[1.0])
    short = audio.write_wav(tmp_path / "short.wav", 2.0, clicks=[0.5])
    info = ffmpeg_audio.mix_wavs([long, short], tmp_path / "mix.wav")
    assert info["duration_s"] == pytest.approx(6.0)
    assert audio.duration_s(Path(info["path"])) == pytest.approx(6.0, abs=0.01)
    assert_times(audio.onsets(Path(info["path"])), [0.5, 1.0])
    assert 0.6 * 20000 < peak(Path(info["path"])) < 0.8 * 20000  # 1/sqrt(2) of the original


def test_mix_with_per_clip_and_unknown_mode_are_refused(interview):
    with pytest.raises(ValueError, match="cannot be combined"):
        multitrack.transcribe_timeline_tracks(interview, [1, 2], mode="mix", per_clip=True)
    with pytest.raises(ValueError, match="mode must be"):
        multitrack.transcribe_timeline_tracks(interview, [1, 2], mode="sideways")


def test_the_per_clip_path_labels_and_numbers_clips_across_tracks(tmp_path):
    host = Mp(audio.write_wav(tmp_path / "host.wav", 8.0, clicks=[1.0, 4.0]), name="host")
    guest = Mp(audio.write_wav(tmp_path / "guest.wav", 8.0, clicks=[2.0]), name="guest")
    tl = timeline(
        [Item(host, at=0, dur=96, src_start=0), Item(host, at=240, dur=96, src_start=96)],
        [Item(guest, at=120, dur=96, src_start=0)],
        names={1: "Host", 2: "Guest"},
    )

    def per_clip_fn(spec):
        return click_words(Path(spec.wav_path))

    out = multitrack.transcribe_timeline_tracks(
        tl,
        [1, 2],
        tmp_path / "w",
        per_clip=True,
        transcribe_fn=per_clip_fn,
        provider="stub",
        project=object(),
    )
    words = out["words"]
    # host clip 1: source 0-4 s at timeline 0 (clicks 1, 4 -> 1.0, 4.0 is past the 4 s clip: dropped by
    # the per-clip range check, so only the 1 s click); clip 2 sits at 10 s with source 4-8 s
    # (click at 4 s -> 10.0); guest at 5 s with its click at 2 s -> 7.0
    assert [round(w["start_time"], 1) for w in words] == [1.0, 7.0, 10.0]
    assert [w["track"] for w in words] == [1, 2, 1]
    assert [w["speaker_id"] for w in words] == ["S1", "S2", "S1"]
    assert [w["clip_index"] for w in words] == [
        0,
        2,
        1,
    ]  # the guest's clip numbered after the host's two
    assert words[1]["clip_metadata"]["track"] == 2
    assert out["per_clip"] is True and [r["clips"] for r in out["tracks"]] == [2, 1]


def test_per_clip_and_concatenated_paths_agree_on_every_time(tmp_path):
    host = Mp(audio.write_wav(tmp_path / "host.wav", 8.0, clicks=[1.0, 3.0]), name="host")
    guest = Mp(audio.write_wav(tmp_path / "guest.wav", 8.0, clicks=[2.0]), name="guest")
    tl = timeline(
        [Item(host, at=48, dur=96, src_start=0)],
        [Item(guest, at=96, dur=96, src_start=0)],
    )
    concat = multitrack.transcribe_timeline_tracks(tl, [1, 2], transcribe_fn=click_words)
    clip = multitrack.transcribe_timeline_tracks(
        tl,
        [1, 2],
        per_clip=True,
        transcribe_fn=lambda spec: click_words(Path(spec.wav_path)),
        provider="stub",
        project=object(),
    )
    assert_times(
        [w["start_time"] for w in clip["words"]], [w["start_time"] for w in concat["words"]]
    )
    assert [w["track"] for w in clip["words"]] == [w["track"] for w in concat["words"]]


def test_per_clip_from_a_running_loop_says_to_await_instead(interview):
    async def call():
        return multitrack.transcribe_timeline_tracks(
            interview,
            [1],
            per_clip=True,
            transcribe_fn=lambda spec: [],
            provider="stub",
            project=object(),
        )

    with pytest.raises(RuntimeError, match="running event loop"):
        asyncio.run(call())


# --- merging, bleed and utterances (no ffmpeg needed) ----------------------------------------


def w(word, start, track, conf=0.9, speaker="S1"):
    return {
        "word": word,
        "start_time": start,
        "end_time": start + 0.2,
        "confidence": conf,
        "track": track,
        "speaker_id": speaker,
        "track_name": f"A{track}",
    }


def test_merge_sorts_by_time_with_the_lower_track_first_on_a_tie():
    merged, stats = multitrack.merge_track_words(
        [[w("b", 2.0, 1), w("d", 5.0, 1)], [w("a", 1.0, 2), w("c", 2.0, 2)]]
    )
    assert [(x["word"], x["track"]) for x in merged] == [("a", 2), ("b", 1), ("c", 2), ("d", 1)]
    assert stats == {"cross_track_duplicates": 0, "bleed_dropped": 0}


def test_bleed_is_counted_and_dropped_only_when_asked():
    host = [w("Hello", 1.00, 1, conf=0.98), w("there", 1.4, 1, conf=0.97)]
    guest_bleed = [w("hello", 1.05, 2, conf=0.55), w("there.", 1.45, 2, conf=0.60)]
    kept, stats = multitrack.merge_track_words([host, guest_bleed])
    assert len(kept) == 4 and stats["cross_track_duplicates"] == 2 and stats["bleed_dropped"] == 0
    dropped, stats = multitrack.merge_track_words([host, guest_bleed], drop_bleed=True)
    assert [(x["word"], x["track"]) for x in dropped] == [("Hello", 1), ("there", 1)]
    assert stats["bleed_dropped"] == 2


def test_a_repeated_word_on_the_same_track_is_not_bleed():
    merged, stats = multitrack.merge_track_words(
        [[w("no", 1.0, 1), w("no", 1.1, 1)]], drop_bleed=True
    )
    assert len(merged) == 2 and stats["cross_track_duplicates"] == 0


def test_the_same_word_far_apart_on_two_tracks_is_not_bleed():
    merged, stats = multitrack.merge_track_words([[w("yes", 1.0, 1)], [w("yes", 1.6, 2)]])
    assert stats["cross_track_duplicates"] == 0 and len(merged) == 2


def test_group_utterances_by_speaker_track_and_pause():
    words = [
        w("one", 0.0, 1, speaker="S1"),
        w("two", 0.3, 1, speaker="S1"),
        w("three", 0.6, 2, speaker="S2"),
        w("four", 0.9, 1, speaker="S1"),
        w("five", 4.0, 1, speaker="S1"),  # a 2.9 s pause
    ]
    utterances = multitrack.group_utterances(words)
    assert [(u["speaker_id"], u["track"], u["text"]) for u in utterances] == [
        ("S1", 1, "one two"),
        ("S2", 2, "three"),
        ("S1", 1, "four"),
        ("S1", 1, "five"),
    ]
    assert utterances[0]["start_s"] == 0.0 and utterances[0]["end_s"] == pytest.approx(0.5)
    assert utterances[0]["word_count"] == 2
