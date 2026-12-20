"""``source_resolver`` takes an item's first source frame from ``GetLeftOffset`` where it is exact.

``GetSourceStartFrame`` reads back one frame off on some items (ledger: upstream_traps): an item
placed after another one read 239 where ``GetLeftOffset`` was 240, so beat markers and cuts landed a
frame late. The left offset replaces it only at 100 % speed, on a clip at the timeline's rate, and
when the two agree to within 2 frames.
"""

from __future__ import annotations

import pytest

from cutmaster_ai.cutmaster.media import source_resolver as sr

FPS = 24.0
MEDIA = None  # set per test by the fixture


class Clip:
    def __init__(self, fps="24", path=None):
        self.props = {"File Path": path or str(MEDIA), "FPS": fps, "Type": "Audio"}

    def GetClipProperty(self, name=None, *_):
        return dict(self.props) if name is None else self.props.get(name)

    def GetName(self):
        return "a.wav"


class Item:
    def __init__(self, source_start, left, duration=360, shown=None, clip=None, left_raises=False):
        self.source_start, self.left, self.duration = source_start, left, duration
        self.shown = duration if shown is None else shown
        self.clip, self.left_raises = clip or Clip(), left_raises

    def GetMediaPoolItem(self):
        return self.clip

    def GetDuration(self):
        return self.duration

    def GetSourceStartFrame(self):
        return self.source_start

    def GetSourceEndFrame(self):
        return self.source_start + self.shown

    def GetLeftOffset(self):
        if self.left_raises:
            raise RuntimeError("not available")
        return self.left


@pytest.fixture(autouse=True)
def media_file(tmp_path):
    global MEDIA
    MEDIA = tmp_path / "a.wav"
    MEDIA.write_bytes(b"")


def start_s(item):
    (seg,) = sr.resolve_item_to_segments(None, item, outer_fps=FPS)
    return seg.in_s


def test_the_left_offset_corrects_a_source_start_that_reads_one_frame_off():
    assert start_s(Item(239, 240)) == pytest.approx(240 / FPS)
    assert start_s(Item(241, 240)) == pytest.approx(240 / FPS)
    assert start_s(Item(240, 240)) == pytest.approx(240 / FPS)


def test_a_retimed_item_keeps_its_source_start_because_the_two_read_different_domains():
    retimed = Item(239, 120, duration=360, shown=720)  # 360 timeline frames show 720 source frames
    assert start_s(retimed) == pytest.approx(239 / FPS)


def test_a_clip_at_another_rate_keeps_its_source_start():
    other = Item(239, 240, clip=Clip(fps="29.97"))  # GetLeftOffset would count timeline frames
    assert start_s(other) == pytest.approx(239 / 29.97)


def test_a_left_offset_far_from_the_source_start_is_a_different_origin_and_is_not_used():
    assert start_s(Item(86_639, 240)) == pytest.approx(86_639 / FPS)  # a start timecode in it


@pytest.mark.parametrize("left", [None, False])
def test_a_missing_left_offset_keeps_the_source_start(left):
    assert start_s(Item(239, left)) == pytest.approx(239 / FPS)
    assert start_s(Item(239, 0, left_raises=True)) == pytest.approx(239 / FPS)


def test_the_duration_and_file_are_unchanged():
    (seg,) = sr.resolve_item_to_segments(None, Item(239, 240), outer_fps=FPS)
    assert seg.path == MEDIA and seg.out_s - seg.in_s == pytest.approx(360 / FPS)
