"""L8-E-005: source-timeline identity and fingerprint."""

from __future__ import annotations

import pytest
from tests.cutmaster._l8_fakes import PlacedItem, Project, Tl, clip
from tests.resolve_fakes import FakeItem

from cutmaster_ai.cutmaster.resolve_ops import timeline_fingerprint as tf
from cutmaster_ai.errors import AmbiguousAddress

START = 86400


def _tl(video, audio=(), **kw):
    tl = Tl(**kw)
    tl.tracks = {"video": [list(video)], "audio": [list(audio)], "subtitle": []}
    return tl


def _cut():
    c1, c2 = clip("M1"), clip("M2")
    return _tl(
        [
            PlacedItem("a", c1, START, START + 48, 0),
            PlacedItem("b", c2, START + 48, START + 96, 10),
        ],
        [PlacedItem("c", c1, START, START + 96, 0, track=("audio", 1))],
    )


def test_fingerprint_is_sixteen_hex_and_order_blind():
    rows = [("video", 1, 0, 48, "M1", 0), ("video", 1, 48, 96, "M2", 10)]
    fp = tf.fingerprint(rows)
    assert len(fp) == 16 and int(fp, 16) >= 0
    assert tf.fingerprint(list(reversed(rows))) == fp


def test_blind_to_markers_grades_names_and_transitions():
    base = tf.source_fingerprint(_cut())
    tl = _cut()
    tl.markers.append((10, "Blue", "m", "n", 1))
    tl.tracks["video"][0][0]._name = "renamed"
    tl.tracks["video"][0][0].color = "Orange"
    assert tf.source_fingerprint(tl) == base
    # a dissolve across the cut is a transition: it is not part of the structure
    fade = FakeItem("x", name="Cross Dissolve", start=START + 40, end=START + 56, pool=False)
    tl.tracks["video"][0].insert(1, fade)
    assert tf.source_fingerprint(tl) == base


def test_start_timecode_change_is_not_a_recut():
    other = _tl(_cut().tracks["video"][0], _cut().tracks["audio"][0], start=3600)
    for track in (other.tracks["video"][0], other.tracks["audio"][0]):
        for item in track:
            item._start -= START - 3600
            item._end -= START - 3600
    assert tf.source_fingerprint(other) == tf.source_fingerprint(_cut())


@pytest.mark.parametrize(
    "edit",
    [
        lambda tl: setattr(tl.tracks["video"][0][0], "_end", START + 40),  # trim
        lambda tl: setattr(tl.tracks["video"][0][1], "_source_in", 11),  # slip
    ],
)
def test_changes_on_trim_and_slip(edit):
    base = tf.source_fingerprint(_cut())
    tl = _cut()
    edit(tl)
    assert tf.source_fingerprint(tl) != base


def test_reorder_by_swapping_positions_changes_it():
    tl = _cut()
    a, b = tl.tracks["video"][0]
    a._start, a._end, b._start, b._end = b._start, b._end, a._start, a._end
    assert tf.source_fingerprint(tl) != tf.source_fingerprint(_cut())


def test_a_non_media_backed_item_has_no_source_in_and_still_hashes():
    gen = FakeItem("g", name="Solid", start=START, end=START + 24, pool=False, typ="generator")
    tl = _tl([gen])
    rows = tf.timeline_rows(tl)
    assert rows == [("video", 1, 0, 24, "", None)]
    assert len(tf.fingerprint(rows)) == 16


# --- finding the timeline -------------------------------------------------------


def test_id_beats_name_and_a_rename_is_followed():
    a, b = Tl(uid="A", name="Cut"), Tl(uid="B", name="Cut")
    p = Project([a, b])
    assert tf.find_timeline(p, "B", "Cut") is b
    b._name = "Other"
    assert tf.find_timeline(p, "B", "Cut") is b


def test_missing_id_falls_back_to_the_name():
    a = Tl(uid="A", name="Cut")
    assert tf.find_timeline(Project([a]), "GONE", "Cut") is a
    assert tf.find_timeline(Project([a]), None, "Nope") is None


def test_ambiguous_name_is_reported_with_ids_not_resolved_to_the_first():
    p = Project([Tl(uid="A", name="Cut"), Tl(uid="B", name="Cut")])
    with pytest.raises(AmbiguousAddress) as exc:
        tf.find_timeline(p, None, "Cut")
    assert exc.value.candidates == ["A", "B"]


def test_the_one_call_lookup_is_used_where_the_build_has_it():
    a, b = Tl(uid="A", name="Cut"), Tl(uid="B", name="Cut")

    class P(Project):
        calls = 0

        def GetTimelineFromUniqueId(self, uid):
            P.calls += 1
            return {"A": a, "B": b}.get(uid)

    assert tf.find_timeline(P([a, b]), "B", "Cut") is b
    assert P.calls == 1
