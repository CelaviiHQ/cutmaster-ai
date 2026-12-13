"""L8-R-031: a full ``run_analyze`` with stubbed STT, ffmpeg and ffprobe touches Resolve
only from the functions the docstring names."""

from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace

import pytest
from tests.cutmaster._audio_fixtures import write_silent_wav
from tests.resolve_fakes import FakeClip, FakeItem, FakeProject, FakeTimeline

from cutmaster_ai.cutmaster.core import pipeline, state
from cutmaster_ai.cutmaster.media import ffmpeg_audio, tools

# The "Resolve section" functions named in ``run_analyze``'s docstring (plus the
# helpers they call). A Resolve call whose stack holds none of them is a violation.
SECTIONS = {
    "_find_timeline_by_name",
    "_record_source_identity",
    "_record_estimate",
    "pick_video_track",
    "pick_audio_tracks",
    "_read_vfr_sources",
    "read_audio_sources",
    "build_video_item_specs",
}
# Not Resolve work: a Resolve call from under any of these means the gate would be
# held across slow work.
SLOW = {"transcribe_audio", "detect_vfr", "ffmpeg_run", "_scrub_stage"}


class Recorded:
    """Wraps a Resolve fake; every method call records the names of the functions on the stack."""

    def __init__(self, inner, calls):
        self._inner, self._calls = inner, calls

    def __dir__(self):
        return dir(self._inner)

    def __getattr__(self, name):
        attr = getattr(self._inner, name)
        if not callable(attr):
            return attr

        def call(*args, **kwargs):
            frames, f = [], sys._getframe(1)
            while f is not None:
                frames.append(f.f_code.co_name)
                f = f.f_back
            self._calls.append((name, frames))
            return attr(*args, **kwargs)

        return call


class MediaItem(FakeItem):
    def __init__(self, uid, kind, pool):
        super().__init__(uid, name="sync", start=86400, end=86592, typ=kind)
        self._pool = pool

    def GetDuration(self):
        return 192

    def GetSourceStartFrame(self):
        return 0

    def GetSourceEndFrame(self):
        return 192

    def GetLeftOffset(self):
        return 0


@pytest.fixture
def analyze_env(tmp_path, monkeypatch):
    media = tmp_path / "talk.mp4"
    media.write_bytes(b"x")
    pool = FakeClip(
        "P1",
        "talk.mp4",
        path=str(media),
        props={"FPS": "24", "Type": "Video + Audio", "Frames": "192"},
    )
    tl = FakeTimeline(
        name="Cut",
        start=86400,
        end=86592,
        fps="24",
        tracks={
            "video": [[MediaItem("v1", "video", pool)]],
            "audio": [[MediaItem("a1", "audio", pool)]],
        },
    )
    tl.GetTrackName = lambda kind, index: ""
    tl.GetSetting = lambda key: tl.settings.get(key)
    calls: list = []
    project = Recorded(FakeProject([tl], name="Proj"), calls)
    rec_tl = Recorded(tl, calls)
    project.timelines[0] = rec_tl  # the project hands out the recording timeline

    monkeypatch.setattr("cutmaster_ai.resolve._boilerplate", lambda: (None, project, None))
    monkeypatch.setattr(ffmpeg_audio, "_boilerplate", lambda: (None, project, None))
    monkeypatch.setattr(state, "RUN_ROOT", tmp_path / "runs")
    monkeypatch.setattr(state, "EXTRACT_ROOT", tmp_path / "runs" / "audio")
    (tmp_path / "runs" / "audio").mkdir(parents=True)

    stubs: list[tuple[str, list[str]]] = []

    def stack():
        out, f = [], sys._getframe(2)
        while f is not None:
            out.append(f.f_code.co_name)
            f = f.f_back
        return out

    def ffmpeg_run(cmd, default_timeout, what):
        stubs.append(("ffmpeg", stack()))
        for arg in cmd:
            if str(arg).endswith(".wav"):
                write_silent_wav(arg, 8.0)
        return SimpleNamespace(returncode=0, stderr="", stdout="")

    monkeypatch.setattr(tools, "run", ffmpeg_run)
    monkeypatch.setattr(tools, "require_tool", lambda *names: None)

    import cutmaster_ai.cutmaster.media.vfr as vfr_mod
    import cutmaster_ai.cutmaster.stt as stt_mod

    def detect(path):
        stubs.append(("detect_vfr", stack()))
        return {"is_vfr": False}

    def transcribe(wav, language=None, provider=None):
        stubs.append(("transcribe_audio", stack()))
        from cutmaster_ai.cutmaster.stt.base import TranscriptResponse, TranscriptWord

        words = [
            TranscriptWord(word="hello", speaker_id="S1", start_time=0.1, end_time=0.5),
            TranscriptWord(word="there", speaker_id="S1", start_time=0.5, end_time=0.9),
        ]
        return TranscriptResponse(words=words)

    monkeypatch.setattr(vfr_mod, "detect_vfr", detect)
    monkeypatch.setattr(stt_mod, "transcribe_audio", transcribe)
    return SimpleNamespace(calls=calls, stubs=stubs)


def test_run_analyze_touches_resolve_only_from_the_named_sections(analyze_env, monkeypatch):
    # probe_duration of the stub WAV: the pipeline reads the extract's own duration figure
    run = state.new_run("Cut")
    state.save(run)
    asyncio.run(pipeline.run_analyze(run["run_id"], "Cut", stt_provider="deepgram"))
    done = state.load(run["run_id"])
    assert done["status"] == "done", (done.get("error"), [e.get("message") for e in done["events"]])
    assert len(done["transcript"]) == 2

    # every Resolve call came from a named section
    assert analyze_env.calls, "the recording fake saw no Resolve call at all"
    outside = [(n, f[:6]) for n, f in analyze_env.calls if not SECTIONS & set(f)]
    assert outside == [], outside
    # and none from under slow work
    during_slow = [(n, f[:6]) for n, f in analyze_env.calls if SLOW & set(f)]
    assert during_slow == []
    # the slow steps did run (STT, ffprobe, ffmpeg), each with no Resolve section on its stack
    ran = {name for name, _ in analyze_env.stubs}
    assert {"transcribe_audio", "detect_vfr", "ffmpeg"} <= ran
    for _, frames in analyze_env.stubs:
        assert not SECTIONS & set(frames)
