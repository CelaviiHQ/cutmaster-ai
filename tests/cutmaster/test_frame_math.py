"""Unit tests for cutmaster.frame_math — no Resolve required."""

import pytest

from cutmaster_ai.cutmaster.media.frame_math import (
    frame_to_seconds,
    seconds_to_frame,
)


class FakeTimeline:
    def __init__(self, fps: float, start_frame: int = 86400) -> None:
        self._fps = fps
        self._start = start_frame

    def GetSetting(self, key: str):
        return self._fps if key == "timelineFrameRate" else None

    def GetStartFrame(self) -> int:
        return self._start


@pytest.mark.parametrize(
    "fps,seconds,expected_frame",
    [
        (24.0, 0.0, 86400),
        (24.0, 1.0, 86424),
        (24.0, 10.0, 86640),
        (23.976, 1.0, 86424),  # banker's rounds 23.976 to 24
        (29.97, 1.001, 86430),  # 29.97 * 1.001 = 30.0000...
        (60.0, 0.5, 86430),
    ],
)
def test_seconds_to_frame(fps, seconds, expected_frame):
    tl = FakeTimeline(fps)
    assert seconds_to_frame(tl, seconds) == expected_frame


def test_start_frame_offset_applied():
    tl = FakeTimeline(24.0, start_frame=0)
    assert seconds_to_frame(tl, 10.0) == 240


def test_frame_to_seconds_roundtrip():
    tl = FakeTimeline(24.0)
    for sec in (0.0, 1.0, 2.5, 10.0):
        assert frame_to_seconds(tl, seconds_to_frame(tl, sec)) == pytest.approx(sec, abs=1 / 48)


def test_bankers_rounding_half_frame():
    tl = FakeTimeline(24.0)
    # 0.5/24 exactly — banker's rounds to even
    # seconds_to_frame(tl, 0.5 / 24) = round(0.5) → 0 (even)
    half_frame_seconds = 0.5 / 24
    result = seconds_to_frame(tl, half_frame_seconds)
    assert result == 86400  # rounded down to even


def test_missing_fps_raises():
    class NoFps:
        def GetSetting(self, _):
            return None

        def GetStartFrame(self):
            return 0

    with pytest.raises(ValueError, match="timelineFrameRate"):
        seconds_to_frame(NoFps(), 1.0)


# --- L8-R-027: unreadable start frame raises, canonical settings read --------


def test_unreadable_start_frame_raises_instead_of_zero():
    from cutmaster_ai.cutmaster.media.frame_math import _timeline_start_frame

    class Bad(FakeTimeline):
        def GetStartFrame(self):
            return None

    with pytest.raises(ValueError, match="start frame"):
        _timeline_start_frame(Bad(24.0))


def test_frame_rate_prefers_get_settings():
    from cutmaster_ai.cutmaster.media.frame_math import _timeline_fps

    class Canonical:
        def GetSettings(self):
            return {"timelineFrameRate": "29.97"}

    assert _timeline_fps(Canonical()) == 29.97


def test_tools_raise_when_there_is_no_current_timeline(monkeypatch):
    """The body raises ``TimelineNotFound``; ``safe_resolve_call`` turns it into the legacy
    ``Error:`` text by default and into an MCP error with ``CUTMASTER_MCP_ERRORS=1``."""
    from fastmcp.exceptions import ToolError

    from cutmaster_ai.cutmaster.media import frame_math

    class Project:
        def GetCurrentTimeline(self):
            return None

    monkeypatch.setattr(frame_math, "_boilerplate", lambda: (None, Project(), None))
    assert frame_math.cutmaster_seconds_to_frame(1.0).startswith("Error: No current timeline")
    monkeypatch.setenv("CUTMASTER_MCP_ERRORS", "1")
    with pytest.raises(ToolError, match="No current timeline"):
        frame_math.cutmaster_seconds_to_frame(1.0)
    with pytest.raises(ToolError, match="No current timeline"):
        frame_math.cutmaster_frame_to_seconds(10)


# --- L8-R-030: pure timecode helpers -----------------------------------------


@pytest.mark.parametrize(
    ("tc", "fps", "drop", "frames"),
    [
        ("01:00:00;00", 29.97, None, 107892),
        ("01:00:00:00", 29.97, None, 108000),
        ("00:01:00;02", 29.97, None, 1800),
        ("00:10:00;00", 29.97, None, 17982),
        ("01:00:00;00", 59.94, None, 215784),
        ("01:00:00:00", 24, None, 86400),
        ("01:00:00;00", 23.976, None, 86400),  # a ';' at a non-drop rate drops nothing
        ("01:00:00.00", 29.97, None, 107892),  # '.' also means drop-frame
        ("01:00:00:00", 29.97, True, 107892),  # explicit flag overrides the separator
        ("01:00:00;00", 29.97, False, 108000),
    ],
)
def test_timecode_to_frames_table(tc, fps, drop, frames):
    from cutmaster_ai.cutmaster.media.frame_math import timecode_to_frames

    assert timecode_to_frames(tc, fps, drop) == frames


@pytest.mark.parametrize("tc", ["00:01:00;00", "00:01:00;01"])
def test_dropped_labels_raise(tc):
    from cutmaster_ai.cutmaster.media.frame_math import timecode_to_frames

    with pytest.raises(ValueError):
        timecode_to_frames(tc, 29.97)


def test_not_a_timecode_raises_value_error():
    from cutmaster_ai.cutmaster.media.frame_math import timecode_to_frames

    with pytest.raises(ValueError):
        timecode_to_frames("nonsense", 24)


@pytest.mark.parametrize(
    ("fps", "drop"), [(29.97, True), (29.97, False), (59.94, True), (24, False)]
)
def test_timecode_round_trips_over_an_hour(fps, drop):
    from cutmaster_ai.cutmaster.media.frame_math import frames_to_timecode, timecode_to_frames

    base = int(round(fps))
    for n in range(0, base * 3600 + 5, 7):  # every 7th frame keeps the run fast
        assert timecode_to_frames(frames_to_timecode(n, fps, drop), fps, drop) == n
    for n in (1799, 1800, 1801, 17981, 17982, base * 3600):  # minute and ten-minute edges
        assert timecode_to_frames(frames_to_timecode(n, fps, drop), fps, drop) == n


def test_frames_to_timecode_labels():
    from cutmaster_ai.cutmaster.media.frame_math import frames_to_timecode

    assert frames_to_timecode(107892, 29.97, True) == "01:00:00;00"
    assert frames_to_timecode(108000, 29.97, False) == "01:00:00:00"
    assert frames_to_timecode(86400, 23.976, True) == "01:00:00:00"
