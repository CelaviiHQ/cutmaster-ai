"""Transitions are not clips: counts and take lists skip them (L8-R-014)."""

from __future__ import annotations

from tests.resolve_fakes import FakeItem, FakeTimeline

from cutmaster_ai.cutmaster.core.pipeline import _read_source_meta, _read_vfr_sources
from cutmaster_ai.cutmaster.media.source_resolver import count_effective_cuts
from cutmaster_ai.cutmaster.resolve_ops.assembled import read_items_on_track
from cutmaster_ai.cutmaster.resolve_ops.groups import read_items_with_grouping_signals
from cutmaster_ai.cutmaster.resolve_ops.track_items import non_transition_items


class Media:
    def __init__(self, name):
        self.name = name

    def GetName(self):
        return self.name

    def GetClipProperty(self, key=None):
        props = {"Type": "Video + Audio", "File Path": f"/m/{self.name}.mov"}
        return props if key is None else props.get(key)


class Clip(FakeItem):
    def __init__(self, uid, start, end, **kw):
        super().__init__(uid, name=uid, start=start, end=end, **kw)
        self._pool = Media(uid)

    def GetClipColor(self):
        return ""

    def GetFlagList(self):
        return []


def _timeline(items, audio=()):
    tl = FakeTimeline(start=0, tracks={"video": [list(items)], "audio": [list(audio)]})
    tl.GetSetting = lambda key: {"timelineFrameRate": "24"}.get(key)
    return tl


def _dissolve_timeline():
    a = Clip("A", 0, 100)
    dissolve = FakeItem("dx", name="Cross Dissolve", start=88, end=112, pool=False)
    b = Clip("B", 100, 200)
    return _timeline([a, dissolve, b]), (a, dissolve, b)


def test_dissolve_between_two_clips_is_not_counted_as_a_cut():
    tl, (a, dissolve, b) = _dissolve_timeline()
    assert non_transition_items(tl, "video", 1) == [a, b]
    assert count_effective_cuts(object(), tl) == 2


def test_clip_count_is_the_number_of_clips():
    tl, _ = _dissolve_timeline()
    assert _read_source_meta(tl, non_transition_items(tl, "video", 1))["clip_count"] == 2


def test_single_clip_with_a_trailing_fade_is_one_clip():
    """Auto-detect Tier 0 reads clip_count == 1 as a raw capture."""
    clip = Clip("A", 0, 200)
    fade = FakeItem("fx", name="Dip To Color", start=176, end=200, pool=False, typ="transition")
    tl = _timeline([clip, fade])
    assert count_effective_cuts(object(), tl) == 1


def test_generator_keeps_todays_behaviour_it_is_counted():
    clip = Clip("A", 0, 100)
    gen = FakeItem("gx", name="Solid Color", start=100, end=200, pool=False)
    tl = _timeline([clip, gen])
    assert non_transition_items(tl, "video", 1) == [clip, gen]
    assert count_effective_cuts(object(), tl) == 2


def test_audio_cross_fade_with_an_empty_name_is_dropped():
    a = Clip("A", 0, 100)
    fade = FakeItem("fx", name="", start=99, end=101, pool=False)
    b = Clip("B", 100, 200)
    tl = _timeline([], audio=[a, fade, b])
    assert non_transition_items(tl, "audio", 1) == [a, b]


def test_assembled_take_list_has_no_transition_take():
    tl, _ = _dissolve_timeline()
    takes = read_items_on_track(tl, track_index=1)
    assert [t["source_name"] for t in takes] == ["A", "B"]
    assert [t["item_index"] for t in takes] == [0, 1]  # contiguous: no gap where the dissolve was


def test_grouping_read_stays_in_step_with_the_take_list():
    tl, _ = _dissolve_timeline()
    grouped = read_items_with_grouping_signals(tl, track_index=1)
    assert [g["item_index"] for g in grouped] == [
        t["item_index"] for t in read_items_on_track(tl, 1)
    ]


def test_vfr_source_read_ignores_the_transition_and_persists_the_meta(monkeypatch):
    from cutmaster_ai.cutmaster.core import pipeline

    tl, _ = _dissolve_timeline()
    saved = []
    monkeypatch.setattr(pipeline.state, "save", lambda run: saved.append(dict(run)))
    run: dict = {}
    paths = _read_vfr_sources(tl, run, 1)
    assert paths == ["/m/A.mov", "/m/B.mov"]
    assert run["source_meta"]["clip_count"] == 2 and saved
