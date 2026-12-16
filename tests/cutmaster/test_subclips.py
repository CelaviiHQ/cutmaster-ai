"""cutmaster.resolve_ops.subclips: append helper validation, pinning and result shape (L8-R-006/007/029)."""

from __future__ import annotations

import json

import pytest
from tests.cutmaster._l8_fakes import Pool, Project, Tl, clip

from cutmaster_ai.cutmaster.resolve_ops import subclips
from cutmaster_ai.cutmaster.resolve_ops.subclips import append_subclips_with_ranges
from cutmaster_ai.errors import InvalidClipInfo, TimelineSwitchFailed, WriteNotApplied


def _setup(start=86400, video_tracks=1, audio_tracks=2, **kw):
    tl = Tl(
        start=start,
        tracks={
            "video": [[] for _ in range(video_tracks)],
            "audio": [[] for _ in range(audio_tracks)],
        },
        **kw,
    )
    project = Project([tl])
    pool = Pool(project, [clip("UID1", "a.mov"), clip("UID2", "b.mov")])
    return project, pool, tl


def _seg(**over):
    seg = {"source_item_id": "UID1", "start_frame": 100, "end_frame": 200}
    seg.update(over)
    return seg


def test_appends_with_ranges_and_omits_media_type_for_both():
    project, pool, _ = _setup()
    result = append_subclips_with_ranges(project, pool, [_seg()])

    assert result["appended"] == 1
    assert result["requested"] == 1
    assert result["short"] is False
    assert result["errors"] == []
    info = pool.appends[0][1][0]
    assert (info["startFrame"], info["endFrame"], info["trackIndex"]) == (100, 200, 1)
    assert "mediaType" not in info  # 'both' → Resolve appends V + linked A
    assert result["segments"][0]["track_index"] == 1


def test_media_type_video_only_sets_media_type_1():
    project, pool, _ = _setup()
    append_subclips_with_ranges(project, pool, [_seg(media_type="video")])
    assert pool.appends[0][1][0]["mediaType"] == 1


def test_rejects_inverted_range():
    project, pool, _ = _setup()
    result = append_subclips_with_ranges(project, pool, [_seg(start_frame=200, end_frame=100)])
    assert result["appended"] == 0
    assert any("end_frame" in e for e in result["errors"])
    assert pool.appends == []


def test_missing_source_item_logged_as_error():
    project, pool, _ = _setup()
    result = append_subclips_with_ranges(project, pool, [_seg(source_item_id="GHOST")])
    assert result["appended"] == 0
    assert any("not found" in e for e in result["errors"])


def test_no_current_timeline_raises():
    project = Project([])
    with pytest.raises(ValueError, match="No current timeline"):
        append_subclips_with_ranges(project, Pool(project), [])


def test_unresolvable_segment_is_reported_and_the_rest_is_appended():
    project, pool, _ = _setup()
    result = append_subclips_with_ranges(project, pool, [_seg(), _seg(source_item_id="GHOST")])
    assert result["appended"] == 1
    assert len(result["errors"]) == 1
    assert len(pool.appends[0][1]) == 1


# --- L8-R-006: placement validation, whole batch refused --------------------


@pytest.mark.parametrize(
    ("override", "code"),
    [
        ({"track_index": 0}, "INVALID_TRACK_INDEX"),
        ({"track_index": "abc"}, "INVALID_TRACK_INDEX"),
        ({"track_index": 5}, "TRACK_INDEX_OUT_OF_RANGE"),
        ({"media_type": "both", "track_index": 2}, "TRACK_INDEX_OUT_OF_RANGE"),  # 1 video track
        ({"media_type": "subtitle"}, "INVALID_MEDIA_TYPE"),
    ],
)
def test_bad_row_refuses_the_whole_batch(override, code):
    project, pool, _ = _setup()
    with pytest.raises(InvalidClipInfo) as exc:
        append_subclips_with_ranges(project, pool, [_seg(), _seg(**override)])
    assert exc.value.code == code
    assert pool.appends == []  # the good row was not sent either


def test_locked_track_is_named_and_refused():
    project, pool, _ = _setup(locked={("video", 1)})
    with pytest.raises(InvalidClipInfo, match="video track 1 is locked") as exc:
        append_subclips_with_ranges(project, pool, [_seg()])
    assert exc.value.code == "TRACK_LOCKED"
    assert pool.appends == []


def test_digit_string_track_index_is_coerced():
    project, pool, _ = _setup(audio_tracks=3)
    append_subclips_with_ranges(project, pool, [_seg(track_index="2", media_type="audio")])
    row = pool.appends[0][1][0]
    assert row["trackIndex"] == 2 and row["mediaType"] == 2


def test_audio_only_row_for_track_2_on_a_one_video_two_audio_timeline_is_accepted():
    project, pool, _ = _setup(video_tracks=1, audio_tracks=2)
    append_subclips_with_ranges(project, pool, [_seg(track_index=2, media_type="audio")])
    assert pool.appends[0][1][0]["trackIndex"] == 2


def test_falsy_return_raises_and_names_the_builds():
    project, pool, _ = _setup()
    pool.append_return = []
    with pytest.raises(WriteNotApplied, match="20.2.2"):
        append_subclips_with_ranges(project, pool, [_seg()])


def test_short_return_is_reported_not_hidden():
    project, pool, tl = _setup()
    pool.append_return = [object()]
    segs = [_seg(), _seg(source_item_id="UID2", start_frame=0, end_frame=10)]
    result = append_subclips_with_ranges(project, pool, segs)
    assert result["appended"] == 1
    assert result["requested"] == 2
    assert result["short"] is True
    assert "1 item(s) for 2 requested" in result["note"]


# --- L8-R-007: record_frame is timeline-absolute, end is exclusive ----------


@pytest.mark.parametrize("start", [86400, 107892, 108000])
def test_record_frame_is_absolute_and_below_start_is_refused(start):
    project, pool, _ = _setup(start=start)
    result = append_subclips_with_ranges(project, pool, [_seg(record_frame=start)])
    assert pool.appends[0][1][0]["recordFrame"] == start
    assert result["appended"] == 1
    with pytest.raises(InvalidClipInfo) as exc:
        append_subclips_with_ranges(project, pool, [_seg(record_frame=start - 1)])
    assert exc.value.code == "RECORD_FRAME_BEFORE_START"


def test_end_frame_is_exclusive_duration_arithmetic():
    project, pool, _ = _setup(start=107892)
    result = append_subclips_with_ranges(
        project, pool, [_seg(start_frame=10, end_frame=34, record_frame=107892)]
    )
    assert result["segments"][0]["frames"] == 24
    placed = result["items"][0]
    assert placed.GetEnd() - placed.GetStart() == 24


def test_overlapping_record_windows_on_one_track_are_refused():
    project, pool, _ = _setup(start=86400)
    segs = [
        _seg(start_frame=0, end_frame=100, record_frame=86400, media_type="video"),
        _seg(start_frame=0, end_frame=100, record_frame=86450, media_type="video"),
    ]
    with pytest.raises(InvalidClipInfo) as exc:
        append_subclips_with_ranges(project, pool, segs)
    assert exc.value.code == "OVERLAP"


def test_adjacent_record_windows_are_accepted():
    project, pool, _ = _setup(start=86400)
    segs = [
        _seg(start_frame=0, end_frame=100, record_frame=86400, media_type="video"),
        _seg(start_frame=0, end_frame=100, record_frame=86500, media_type="video"),
    ]
    assert append_subclips_with_ranges(project, pool, segs)["appended"] == 2


def test_same_window_on_different_tracks_is_accepted():
    project, pool, _ = _setup(video_tracks=2)
    segs = [
        _seg(record_frame=86400, media_type="video", track_index=1),
        _seg(record_frame=86400, media_type="video", track_index=2),
    ]
    assert append_subclips_with_ranges(project, pool, segs)["appended"] == 2


# --- L8-R-029: explicit timeline, placed items -------------------------------


def test_all_placed_items_come_back():
    project, pool, _ = _setup()
    segs = [
        _seg(),
        _seg(source_item_id="UID2", start_frame=0, end_frame=50),
        _seg(start_frame=5, end_frame=9),
    ]
    result = append_subclips_with_ranges(project, pool, segs)
    assert len(result["items"]) == 3
    assert all(hasattr(i, "GetStart") for i in result["items"])


def test_explicit_non_current_timeline_is_switched_to_and_restored():
    project, pool, tl = _setup()
    other = Tl(uid="other", name="Other")
    project.timelines.append(other)
    append_subclips_with_ranges(project, pool, [_seg()], timeline=other)
    assert pool.appends[0][0] == "other"  # landed on the target, not the current one
    assert project.GetCurrentTimeline() is tl  # and the starting timeline is back


def test_switch_that_does_not_stick_refuses_the_append():
    project, pool, tl = _setup()
    other = Tl(uid="other", name="Other")
    project.timelines.append(other)
    project.switch_refused = True  # SetCurrentTimeline answers True and stays put
    with pytest.raises(TimelineSwitchFailed):
        append_subclips_with_ranges(project, pool, [_seg()], timeline=other)
    assert pool.appends == []


def test_pointer_moved_after_validation_is_put_back_before_the_append(monkeypatch):
    project, pool, tl = _setup()
    other = Tl(uid="other", name="Other")
    project.timelines.append(other)

    real = subclips.validate_clip_infos

    def validate_then_move(*a, **kw):
        out = real(*a, **kw)
        project.current = other  # something moved the pointer after validation
        return out

    monkeypatch.setattr(subclips, "validate_clip_infos", validate_then_move)
    append_subclips_with_ranges(project, pool, [_seg()], timeline=tl)
    assert pool.appends[0][0] == tl.GetUniqueId()  # never written to the wrong timeline


# --- L8-R-008: MCP wrapper ----------------------------------------------------


def test_mcp_wrapper_drops_items_and_passes_the_build(monkeypatch):
    project, pool, _ = _setup()

    class R:
        def GetVersionString(self):
            return "21.2.1.7"

    monkeypatch.setattr(subclips, "_boilerplate", lambda: (R(), project, pool))
    out = json.loads(subclips.cutmaster_append_subclips_with_ranges([_seg()]))
    assert out["appended"] == 1 and "items" not in out
