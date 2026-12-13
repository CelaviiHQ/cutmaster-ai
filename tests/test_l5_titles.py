"""L5 Phase 4: ``cutmaster_place_title_on_track`` (W-001) and text for placed titles (W-002).

Against ``l5_title_fakes``, which models what 21.2.1.7 measured: inserts land on the current
timeline at the playhead and split and ripple V1, generators have no Fusion comp, a nested
placement has none either.  No Resolve.
"""

from __future__ import annotations

import contextlib
import json

import pytest
from l5_title_fakes import START, CompoundPoolItem, Item, Tl, world

from cutmaster_ai.errors import (
    AddressNotFound,
    InvalidAddress,
    InvalidClipInfo,
    ResolveError,
    TimelineSwitchFailed,
    WriteNotApplied,
)
from cutmaster_ai.tools import fusion
from cutmaster_ai.utils import media
from cutmaster_ai.workflows import titles

V1 = [("A", 0, 200), ("B", 200, 400)]


@pytest.fixture
def w(monkeypatch):
    resolve, project, pool, tl = world(video=3, v1_clips=V1)
    for mod in (titles, fusion):
        monkeypatch.setattr(mod, "_boilerplate", lambda: (resolve, project, pool))
    monkeypatch.setattr(fusion, "READBACK_INTERVAL", 0.0)
    return type("W", (), {"resolve": resolve, "project": project, "pool": pool, "tl": tl})


def place(**kw):
    kw.setdefault("title_name", "Title")
    return titles.place_title(**kw)


def v1_rows(tl):
    return [(i.GetName(), i.GetStart(), i.GetEnd()) for i in tl.items_on(1)]


def inner_timelines(project):
    return [t for t in project.timelines if t.GetName().startswith("CM-Title-")]


# ---------------------------------------------------------------------------
# What the fake claims 21.2.1.7 does (so the tests below mean something)
# ---------------------------------------------------------------------------


def test_the_fake_models_the_measured_insert(w):
    """An insert on the target at the playhead splits V1 and ripples it: the reason for the nesting."""
    w.tl.playhead = START + 100
    item = w.tl.InsertFusionTitleIntoTimeline("Title")
    assert item.GetTrackTypeAndIndex() == ["video", 1] and item.GetStart() == START + 100
    assert v1_rows(w.tl) == [
        ("A", START, START + 100),
        ("Title", START + 100, START + 220),
        ("A", START + 220, START + 320),
        ("B", START + 320, START + 520),
    ]
    other = w.pool.CreateEmptyTimeline(
        "other"
    )  # now current: the insert follows it, not the handle
    w.tl.InsertFusionTitleIntoTimeline("Elsewhere")
    assert other.inserted == [("fusion title", "Elsewhere")] and len(v1_rows(w.tl)) == 4


# ---------------------------------------------------------------------------
# W-001
# ---------------------------------------------------------------------------


def test_a_title_on_v2_at_frame_24_for_48_frames(w):
    before = v1_rows(w.tl)
    w.tl.playhead = START + 100  # where a direct insert would have cut V1
    out = place(text="Hello", track_index=2, record_frame=24, duration_frames=48)
    assert out["placed"]["track"] == ["video", 2]
    assert (out["placed"]["start"], out["placed"]["end"]) == (START + 24, START + 72)
    assert out["placed"]["start_relative"] == 24 and out["placed"]["duration"] == 48
    assert v1_rows(w.tl) == before and out["disturbed"] == []  # V1 never touched
    assert w.tl.playhead == START + 100  # nor the user's playhead
    assert w.project.current is w.tl  # the user's timeline is current again
    assert out["route"] == "nested" and out["shared_text"] is True
    (inner,) = inner_timelines(w.project)
    assert out["inner_timeline"]["name"] == inner.GetName()
    assert inner.inserted == [("fusion title", "Title")]  # inserted on the inner, never on T1
    assert w.tl.inserted == []


def test_a_title_at_record_frame_120_for_48_frames(w):
    out = place(track_index=3, record_frame=120, duration_frames=48)
    assert out["placed"]["track"] == ["video", 3]
    assert (out["placed"]["start"], out["placed"]["end"]) == (START + 120, START + 168)
    (row,) = w.tl.items_on(3)
    assert row.GetStart() == START + 120 and row.pool.GetTimeline() is inner_timelines(w.project)[0]


def test_the_append_row_has_video_only_media_and_exclusive_end(w):
    place(track_index=2, record_frame=120, duration_frames=48)
    (row,) = w.pool.append_calls[0]
    assert {k: v for k, v in row.items() if k != "mediaPoolItem"} == {
        "startFrame": 0,
        "endFrame": 48,
        "mediaType": 1,
        "trackIndex": 2,
        "recordFrame": START + 120,
    }


def test_absolute_record_frames_and_the_relative_guard(w):
    out = place(track_index=2, record_frame=START + 10, record_frame_mode="absolute")
    assert out["placed"]["start"] == START + 10
    with pytest.raises(InvalidAddress, match="absolute"):
        place(track_index=3, record_frame=START + 10)  # looks absolute in relative mode


def test_the_text_is_set_in_the_inner_title_and_read_back(w):
    out = place(text="Opening night", track_index=2, record_frame=0, duration_frames=48)
    (inner,) = inner_timelines(w.project)
    comp = inner.items_on(1)[0].GetFusionCompByIndex(1)
    assert comp.FindTool("Template").GetInput("StyledText") == "Opening night"
    assert out["text"] == "Opening night" and "shared by every placement" in out["text_note"]
    assert w.tl.items_on(2)[0].GetFusionCompCount() == 0  # no comp of its own


def test_a_longer_run_than_the_template_extends_the_inner_title(w):
    out = place(track_index=2, record_frame=0, duration_frames=300)
    assert out["placed"]["duration"] == 300
    (inner,) = inner_timelines(w.project)
    assert inner.items_on(1)[0].GetDuration() == 300


def test_a_shorter_run_leaves_the_template_alone(w):
    out = place(track_index=2, record_frame=0, duration_frames=48)
    (inner,) = inner_timelines(w.project)
    assert inner.items_on(1)[0].GetDuration() == 120 and out["placed"]["duration"] == 48


def test_an_extension_resolve_refuses_is_an_error_and_the_inner_timeline_goes(w, monkeypatch):
    monkeypatch.setattr(Item, "SetEnd", lambda self, *a: False)
    with pytest.raises(InvalidClipInfo, match="could not be extended") as err:
        place(track_index=2, record_frame=0, duration_frames=300)
    assert err.value.code == "DURATION_TOO_LONG" and "deleted" in str(err.value)
    assert inner_timelines(w.project) == [] and w.project.current is w.tl
    assert w.tl.items_on(2) == []


def test_overlap_is_refused_before_anything_is_created(w):
    place(track_index=2, record_frame=0, duration_frames=100)
    n = len(w.project.timelines)
    with pytest.raises(InvalidClipInfo) as err:
        place(track_index=2, record_frame=50, duration_frames=100)
    assert err.value.code == "OVERLAP" and len(w.project.timelines) == n
    with pytest.raises(InvalidClipInfo) as err:  # V1 is occupied too
        place(track_index=1, record_frame=50, duration_frames=10)
    assert err.value.code == "OVERLAP"


def test_a_missing_or_locked_track_is_refused_before_anything_is_created(w):
    n = len(w.project.timelines)
    with pytest.raises(InvalidClipInfo) as err:
        place(track_index=4)
    assert err.value.code == "TRACK_INDEX_OUT_OF_RANGE"
    w.tl.SetTrackLock("video", 3, True)
    with pytest.raises(InvalidClipInfo) as err:
        place(track_index=3)
    assert err.value.code == "TRACK_LOCKED" and len(w.project.timelines) == n


def test_a_template_that_will_not_insert_leaves_nothing_behind(w, monkeypatch):
    monkeypatch.setattr(Tl, "InsertFusionTitleIntoTimeline", lambda self, name: None)
    with pytest.raises(WriteNotApplied, match="was not inserted") as err:
        place(title_name="No Such Title")
    assert "deleted" in str(err.value)
    assert inner_timelines(w.project) == [] and w.project.current is w.tl


def test_a_failed_cleanup_is_said_not_hidden(w, monkeypatch):
    monkeypatch.setattr(Tl, "InsertFusionTitleIntoTimeline", lambda self, name: None)
    w.pool.delete_refused = True
    with pytest.raises(WriteNotApplied, match="left in the media pool"):
        place()
    assert len(inner_timelines(w.project)) == 1


def test_a_name_that_makes_no_timeline_is_an_error(w):
    w.pool.create_returns_none = True
    with pytest.raises(WriteNotApplied, match="CreateEmptyTimeline"):
        place()


def test_a_switch_that_returns_true_and_does_nothing_is_caught(w):
    w.project.switch_refused = True
    with pytest.raises(TimelineSwitchFailed):
        place()
    assert w.tl.items_on(2) == [] and w.pool.append_calls == []


def test_the_text_of_a_title_without_a_comp_is_refused(w, monkeypatch):
    def comp_less(self, name):
        return self.new_item(name, self._start, self._start + 120, 1)

    monkeypatch.setattr(Tl, "InsertFusionTitleIntoTimeline", comp_less)
    with pytest.raises(WriteNotApplied, match="no Fusion comp"):
        place(text="x")
    assert inner_timelines(w.project) == []


def test_a_generator_has_no_text_and_no_comp(w):
    out = place(title_name="Solid Color", kind="generator", track_index=2, duration_frames=60)
    (inner,) = inner_timelines(w.project)
    assert inner.inserted == [("fusion generator", "Solid Color")]
    assert inner.items_on(1)[0].GetFusionCompCount() == 0 and out["text"] is None
    with pytest.raises(InvalidAddress, match="text applies to a title"):
        place(title_name="Solid Color", kind="generator", text="x", track_index=3)


def test_an_append_that_does_not_stick_is_an_error_and_the_inner_timeline_goes(w):
    w.pool.append_returns = None
    with pytest.raises(WriteNotApplied, match="nothing was placed") as err:
        place(track_index=2)
    assert "deleted" in str(err.value) and inner_timelines(w.project) == []


def test_an_append_that_moves_existing_items_is_reported_not_hidden(w):
    other = w.pool.CreateEmptyTimeline("later")  # a pool item for something already on V2
    w.project.current = w.tl
    w.tl.new_item("Later", START + 200, START + 260, 2, pool=other.GetMediaPoolItem(), typ="video")
    w.pool.append_ripples = True
    out = place(track_index=2, record_frame=0, duration_frames=48)
    assert [d["track"] for d in out["disturbed"]] == [2]
    assert out["disturbed"][0]["was"] == [START + 200, START + 260]
    assert out["disturbed"][0]["now"] == [START + 248, START + 308]
    assert any("moved or removed" in m for m in out["warnings"])


def test_a_named_timeline_is_switched_to_for_the_append_and_the_user_is_put_back(w):
    other = w.pool.CreateEmptyTimeline("T2")
    for _ in range(2):
        other.AddTrack("video")
    w.project.current = w.tl
    out = place(track_index=2, timeline="T2")
    assert out["placed"]["track"] == ["video", 2] and w.project.current is w.tl
    assert other.items_on(2) and not w.tl.items_on(2)


def test_bad_arguments(w):
    for kw, text in (
        ({"kind": "lower"}, "kind"),
        ({"route": "direct"}, "route"),
        ({"duration_frames": 0}, "duration_frames"),
        ({"track_index": 0}, "track_index"),
        ({"record_frame": -1}, "record_frame"),
        ({"record_frame_mode": "x"}, "record_frame_mode"),
        ({"title_name": ""}, "title_name"),
        ({"share_with": "x", "text": "y"}, "sharing"),
    ):
        with pytest.raises(InvalidAddress, match=text):
            place(**kw)
    assert len(w.project.timelines) == 1


def test_route_nested_and_auto_are_the_same_today(w):
    auto = place(track_index=2, record_frame=0, duration_frames=24, route="auto")
    nested = place(track_index=2, record_frame=24, duration_frames=24, route="nested")
    assert "split and ripple V1" in auto["route_note"] and nested["route_note"] == "nested route"
    assert auto["route"] == nested["route"] == "nested"


def test_the_tool_returns_json_and_errors_as_text(w):
    out = json.loads(
        titles.cutmaster_place_title_on_track(
            title_name="Title", text="Hi", track_index=2, record_frame=0, duration_frames=24
        )
    )
    assert out["placed"]["track"] == ["video", 2]
    assert "overlaps" in titles.cutmaster_place_title_on_track(
        title_name="Title", track_index=2, record_frame=0, duration_frames=24
    )


# --- verify_render ---------------------------------------------------------


class Frames:
    """``captured_frame``: a file per call, the content scripted by the test."""

    def __init__(self, tmp_path, contents):
        self.tmp_path, self.contents, self.calls = tmp_path, list(contents), []

    @contextlib.contextmanager
    def __call__(self, *a, **k):
        self.calls.append(k.get("frame"))
        content = self.contents.pop(0)
        if isinstance(content, Exception):
            raise content
        path = self.tmp_path / f"f{len(self.calls)}.jpg"
        path.write_bytes(content)
        yield {"path": str(path), "route": "export_frame"}


@pytest.fixture
def frames(monkeypatch, tmp_path):
    def install(*contents):
        f = Frames(tmp_path, contents)
        monkeypatch.setattr(media, "captured_frame", f)
        monkeypatch.setattr(
            media,
            "frame_diff",
            lambda a, b: (
                {"psnr": None, "identical": True}
                if open(a, "rb").read() == open(b, "rb").read()  # noqa: SIM115
                else {"psnr": 18.0, "identical": False}
            ),
        )
        monkeypatch.setattr(
            media, "frame_luma", lambda p: {"y_min": 0, "y_avg": 40.0, "y_max": 255}
        )
        return f

    return install


def test_a_title_that_changes_the_frame_has_a_render_proof(w, frames):
    f = frames(b"before", b"after")
    out = place(track_index=2, record_frame=0, duration_frames=48, verify_render=True)
    proof = out["render_proof"]
    assert proof["visible_change"] is True and proof["psnr"] == 18.0
    assert proof["after_luma"]["y_max"] == 255 and proof["frame"] == START + 24
    assert f.calls == [START + 24, START + 24]  # a frame inside the extent, before and after
    assert not any("render nothing" in m for m in out["warnings"])


def test_a_title_that_leaves_the_frame_identical_is_flagged(w, frames):
    frames(b"same", b"same")
    out = place(track_index=2, record_frame=0, duration_frames=48, verify_render=True)
    assert out["render_proof"]["visible_change"] is False
    assert any("may render nothing" in m for m in out["warnings"])


def test_a_frame_that_cannot_be_exported_does_not_undo_the_placement(w, frames):
    frames(b"before", RuntimeError("no frame"))
    out = place(track_index=2, record_frame=0, duration_frames=48, verify_render=True)
    assert out["render_proof"]["visible_change"] == "inconclusive"
    assert "no frame" in out["render_proof"]["error"] and w.tl.items_on(2)
    frames(RuntimeError("no before"))
    out = place(track_index=3, record_frame=0, duration_frames=48, verify_render=True)
    assert out["render_proof"]["visible_change"] == "inconclusive"
    assert any("no frame before the append" in m for m in out["warnings"]) and w.tl.items_on(3)


def test_without_verify_render_no_frame_is_exported(w, frames):
    f = frames()
    out = place(track_index=2, record_frame=0, duration_frames=48)
    assert "render_proof" not in out and f.calls == []


# ---------------------------------------------------------------------------
# W-002: text of a placed title
# ---------------------------------------------------------------------------


def text_of(item_id):
    return json.loads(fusion.cutmaster_get_title_text(timeline_item_id=item_id))


def test_a_nested_placement_reads_and_writes_its_text_in_the_inner_timeline(w):
    out = place(text="First", track_index=2, record_frame=0, duration_frames=48)
    pid = out["placed"]["unique_id"]
    got = text_of(pid)
    assert got["text"] == "First" and got["shared"] is True and got["tool"] == "Template"
    res = json.loads(fusion.cutmaster_set_title_text(text="Second", timeline_item_id=pid))
    assert res["verified"] is True and res["previous"] == "First" and res["shared"] is True
    assert "shared by every placement" in res["note"]
    assert text_of(pid)["text"] == "Second"
    (inner,) = inner_timelines(w.project)
    assert (
        inner.items_on(1)[0].GetFusionCompByIndex(1).FindTool("Template").GetInput("StyledText")
        == "Second"
    )


def test_two_placements_of_one_inner_timeline_show_one_text(w):
    first = place(text="Shared", track_index=2, record_frame=0, duration_frames=48)
    second = place(
        title_name="",
        share_with=first["placed"]["unique_id"],
        track_index=3,
        record_frame=100,
        duration_frames=48,
    )
    assert len(inner_timelines(w.project)) == 1  # no second inner timeline
    assert second["inner_timeline"]["shared_with"] == first["placed"]["unique_id"]
    assert text_of(second["placed"]["unique_id"])["text"] == "Shared"
    fusion.cutmaster_set_title_text(
        text="Changed once", timeline_item_id=first["placed"]["unique_id"]
    )
    assert text_of(second["placed"]["unique_id"])["text"] == "Changed once"
    assert text_of(first["placed"]["unique_id"])["text"] == "Changed once"


def test_placements_of_one_title_may_not_overlap_even_on_another_track(w):
    first = place(text="T", track_index=2, record_frame=0, duration_frames=48)
    with pytest.raises(InvalidClipInfo, match="another placement of the same title") as err:
        place(
            title_name="", share_with=first["placed"]["unique_id"], track_index=3, record_frame=24
        )
    assert err.value.code == "OVERLAP"


def test_sharing_needs_a_nested_placement_and_a_duration_it_can_fill(w):
    first = place(track_index=2, record_frame=0, duration_frames=48)
    with pytest.raises(InvalidClipInfo, match="runs 120 frames") as err:
        place(
            title_name="",
            share_with=first["placed"]["unique_id"],
            track_index=3,
            record_frame=100,
            duration_frames=200,
        )
    assert err.value.code == "DURATION_TOO_LONG"
    clip = w.tl.items_on(1)[0]  # an ordinary clip: its pool item holds no timeline
    clip.pool.GetTimeline = lambda: None
    with pytest.raises(InvalidAddress, match="not a nested-timeline placement"):
        place(title_name="", share_with=clip.GetUniqueId(), track_index=3, record_frame=100)


def test_a_compound_clip_says_its_text_cannot_be_edited(w):
    compound = w.tl.new_item(
        "Compound", START + 500, START + 600, 3, pool=CompoundPoolItem(), typ="video"
    )
    for call in (
        lambda: fusion.cutmaster_get_title_text.__wrapped__(
            timeline_item_id=compound.GetUniqueId()
        ),
        lambda: fusion.cutmaster_set_title_text.__wrapped__(
            text="x", timeline_item_id=compound.GetUniqueId()
        ),
    ):
        with pytest.raises(ResolveError, match="compound clip") as err:
            call()
        assert err.value.code == "TEXT_NOT_REACHABLE"


def test_an_item_with_its_own_comp_is_read_as_before_and_not_called_shared(w):
    w.tl.playhead = START + 400  # past V1: nothing to split
    inserted = w.tl.InsertFusionTitleIntoTimeline("Title")
    got = text_of(inserted.GetUniqueId())
    assert got["text"] == "Hello" and "shared" not in got
    res = json.loads(
        fusion.cutmaster_set_title_text(text="Own", timeline_item_id=inserted.GetUniqueId())
    )
    assert res["verified"] is True and "shared" not in res


def test_an_inner_timeline_with_no_title_is_an_address_error(w):
    out = place(track_index=2, record_frame=0, duration_frames=48)
    (inner,) = inner_timelines(w.project)
    inner.items.clear()
    with pytest.raises(AddressNotFound, match="holds no title"):
        fusion.cutmaster_get_title_text.__wrapped__(timeline_item_id=out["placed"]["unique_id"])
