"""Resolve sections are named and nothing slow runs inside them (L8-R-031), and the
deprecated calling forms are routed through compat (L8-R-032)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from tests.cutmaster._audio_fixtures import write_silent_wav as _write_silent_wav
from tests.resolve_fakes import FakeItem, FakeTimeline

from cutmaster_ai.cutmaster.core import pipeline
from cutmaster_ai.cutmaster.media import ffmpeg_audio, frame_math, tools
from cutmaster_ai.cutmaster.resolve_ops.source_mapper import _item_clip_speed

# --- R-031 ---------------------------------------------------------------------


class Guarded:
    """Wraps an object; every call after ``closed`` is set is a violation."""

    def __init__(self, inner, log):
        self._inner, self._log = inner, log

    def __getattr__(self, name):
        attr = getattr(self._inner, name)
        if not callable(attr):
            return attr

        def call(*a, **kw):
            self._log.append(name)
            if self._log and self._log[0] == "__closed__":
                raise AssertionError(f"Resolve call {name} after the Resolve section ended")
            return attr(*a, **kw)

        return call


class Media:
    def GetClipProperty(self, key=None):
        props = {"File Path": "/m/a.mov", "Type": "Video + Audio"}
        return props if key is None else props.get(key)

    def GetName(self):
        return "a"


class Clip(FakeItem):
    def __init__(self):
        super().__init__("A", name="A", start=0, end=100)
        self._pool = Media()


def test_vfr_check_probes_files_outside_the_resolve_section(monkeypatch):
    log: list[str] = []
    tl = FakeTimeline(start=0, tracks={"video": [[Clip()]], "audio": [[]]})
    tl.GetSetting = lambda k: {"timelineFrameRate": "24"}.get(k)
    guarded = Guarded(tl, log)

    probed = []

    def detect(path):
        log.insert(0, "__closed__")  # from here on any Resolve call is a violation
        probed.append(path)
        return {"is_vfr": False}

    import cutmaster_ai.cutmaster.media.vfr as vfr_mod

    monkeypatch.setattr(vfr_mod, "detect_vfr", detect)
    monkeypatch.setattr(pipeline.state, "save", lambda run: None)

    async def emit(*a, **kw):
        return None

    ok = asyncio.run(pipeline._vfr_check(guarded, {"run_id": "x"}, emit, video_track=1))
    assert ok and probed == [Path("/m/a.mov")]
    assert "GetItemListInTrack" in log  # the read did happen, before the probe


def test_audio_extract_runs_ffmpeg_outside_the_resolve_section(monkeypatch, tmp_path):
    log: list[str] = []
    tl = Guarded(FakeTimeline(start=0, tracks={"video": [[]], "audio": [[]]}), log)
    src = tmp_path / "a.wav"
    src.write_bytes(b"x")

    def read(timeline, track_index):
        timeline.GetItemListInTrack("audio", 1)  # a Resolve read, inside the section
        return 1, [ffmpeg_audio.AudioSegment(src, 0.0, 1.0, 0.0)], []

    monkeypatch.setattr(ffmpeg_audio, "read_audio_sources", read)
    monkeypatch.setattr(tools, "require_tool", lambda *names: None)

    class Done:
        returncode = 0
        stderr = ""

    def run(cmd, default_timeout, what):
        log.insert(0, "__closed__")
        _write_silent_wav(cmd[-1], 1.0)  # the last argument is the output WAV
        return Done()

    monkeypatch.setattr(tools, "run", run)
    out = ffmpeg_audio.extract_timeline_audio(tl, tmp_path / "out.wav", 1)
    assert out["segments"] == 1 and out["duration_s"] == 1.0
    assert log[0] == "__closed__" and "GetItemListInTrack" in log


def test_write_segments_wav_touches_no_resolve_handle(monkeypatch, tmp_path):
    """L7-R-026: the ffmpeg half stands alone, so a caller can release the gate around it."""
    src = tmp_path / "a.wav"
    src.write_bytes(b"x")
    monkeypatch.setattr(tools, "require_tool", lambda *names: None)

    class Done:
        returncode = 0
        stderr = ""

    def run(cmd, default_timeout, what):
        _write_silent_wav(cmd[-1], 1.0)
        return Done()

    monkeypatch.setattr(tools, "run", run)
    monkeypatch.setattr(
        ffmpeg_audio,
        "read_audio_sources",
        lambda *a, **k: pytest.fail("write_segments_wav must not read Resolve"),
    )
    out = ffmpeg_audio.write_segments_wav(
        [ffmpeg_audio.AudioSegment(src, 0.0, 1.0, 0.0)], tmp_path / "out.wav"
    )
    assert out["segments"] == 1 and out["duration_s"] == 1.0
    with pytest.raises(ValueError):
        ffmpeg_audio.write_segments_wav([], Path("-out.wav"))


def test_resolve_sections_are_named_in_the_docstrings():
    from cutmaster_ai.cutmaster.core import execute

    assert "Resolve section" in (execute.execute_plan.__doc__ or "")
    assert "Resolve section" in (pipeline._vfr_check.__doc__ or "")
    assert "Resolve section" in (pipeline._read_vfr_sources.__doc__ or "")
    assert "Resolve section" in (ffmpeg_audio.read_audio_sources.__doc__ or "")
    assert "Resolve sections" in (pipeline.run_analyze.__doc__ or "")


def test_public_signature_of_extract_timeline_audio_is_unchanged():
    import inspect

    params = list(inspect.signature(ffmpeg_audio.extract_timeline_audio).parameters)
    assert params == ["tl", "out_path", "track_index", "sample_rate", "channels"]


# --- R-032: canonical-only and deprecated-only objects give the same answers -------


class SettingsCanonical:
    def GetSettings(self):
        return {"timelineFrameRate": "29.97"}


class SettingsDeprecated:
    def GetSetting(self, key):
        return {"timelineFrameRate": "29.97"}.get(key)


@pytest.mark.parametrize("tl", [SettingsCanonical(), SettingsDeprecated()])
def test_timeline_frame_rate_reads_either_form(tl):
    assert frame_math._timeline_fps(tl) == 29.97


class ClipCanonical:
    def GetClipProperty(self, key=None):
        if key is not None:
            raise TypeError("single-key form not implemented")
        return {"FPS": "30", "File Path": "/m/a.mov"}


class ClipDeprecated:
    def GetClipProperty(self, key=None):
        if key is None:
            return None
        return {"FPS": "30", "File Path": "/m/a.mov"}.get(key)


@pytest.mark.parametrize("mp", [ClipCanonical(), ClipDeprecated()])
def test_clip_property_reads_either_form(mp):
    assert frame_math._source_fps(mp, fallback=24.0) == 30.0
    assert pipeline.compat.get_clip_property(mp, "File Path") == "/m/a.mov"


class SpeedCanonical:
    def GetProperties(self):
        return {"Speed": 2.0}


class SpeedDeprecated:
    def GetProperty(self, key):
        return 2.0 if key == "Speed" else None


@pytest.mark.parametrize("item", [SpeedCanonical(), SpeedDeprecated()])
def test_item_speed_reads_either_form(item):
    assert _item_clip_speed(item, None) == 2.0


class IntSettings:
    def __init__(self, canonical):
        self.canonical = canonical

    def GetSettings(self):
        if not self.canonical:
            raise AttributeError
        return {"timelineResolutionWidth": "1920", "timelineFrameRate": "25"}

    def GetSetting(self, key):
        return {"timelineResolutionWidth": "1920", "timelineFrameRate": "25"}.get(key)


@pytest.mark.parametrize("canonical", [True, False])
def test_pipeline_settings_readers_use_either_form(canonical):
    tl = IntSettings(canonical)
    assert pipeline._read_int_setting(tl, "timelineResolutionWidth") == 1920
    assert pipeline._read_float_setting(tl, "timelineFrameRate") == 25.0


def test_no_deprecated_form_remains_under_cutmaster_except_the_known_ones():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import _static_scan as scan

    found = {
        k: v
        for k, v in scan.SCANNERS["deprecated_conventions"]().items()
        if k.startswith("cutmaster/")
    }
    assert found == {}, found
