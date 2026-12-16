"""L0-F-049: clip-info normalise / validate / check_result (table driven, fakes)."""

import pytest
from tests.resolve_fakes import FakeClip, FakeFolder, FakeMediaPool, FakeProject, FakeTimeline

from cutmaster_ai import clipinfo
from cutmaster_ai.errors import InvalidClipInfo, TimelineSwitchFailed, WriteNotApplied


def tl(**kw):
    kw.setdefault("tracks", {"video": [[]], "audio": [[], []], "subtitle": []})
    kw.setdefault("start", 86400)
    return FakeTimeline(**kw)


def clip(**props):
    return FakeClip("c1", "A001.mov", props=props)


def row(**kw):
    return {"mediaPoolItem": clip(), **kw}


def code_of(timeline, rows, **kw):
    with pytest.raises(InvalidClipInfo) as ei:
        clipinfo.validate_clip_infos(timeline, rows, **kw)
    return ei.value


def test_normalize_bare_item_list_and_dicts():
    a, b = object(), object()
    assert clipinfo.normalize_append(a) == [{"mediaPoolItem": a}]
    assert clipinfo.normalize_append([a, {"mediaPoolItem": b, "trackIndex": 2}]) == [
        {"mediaPoolItem": a},
        {"mediaPoolItem": b, "trackIndex": 2},
    ]
    assert clipinfo.normalize_create([a]) == [{"mediaPoolItem": a}]


@pytest.mark.parametrize("bad", [None, [], ()])
def test_normalize_empty_refused(bad):
    with pytest.raises(InvalidClipInfo) as ei:
        clipinfo.normalize_append(bad)
    assert ei.value.code == "EMPTY_BATCH"


def test_normalize_unknown_key_refused_by_name_and_create_keys():
    with pytest.raises(InvalidClipInfo, match="trackIndex") as ei:
        clipinfo.normalize_create([{"mediaPoolItem": object(), "trackIndex": 1}])
    assert ei.value.code == "UNKNOWN_KEY"
    with pytest.raises(InvalidClipInfo, match="bogus"):
        clipinfo.normalize_append([{"mediaPoolItem": object(), "bogus": 1}])
    with pytest.raises(InvalidClipInfo) as ei:
        clipinfo.normalize_append([None])
    assert ei.value.code == "MISSING_MEDIA_POOL_ITEM"


@pytest.mark.parametrize(
    "bad_row,code",
    [
        (row(trackIndex=0), "INVALID_TRACK_INDEX"),
        (row(trackIndex=-1), "INVALID_TRACK_INDEX"),
        (row(trackIndex="x"), "INVALID_TRACK_INDEX"),
        (row(trackIndex=True), "INVALID_TRACK_INDEX"),
        (row(trackIndex=5), "TRACK_INDEX_OUT_OF_RANGE"),
        (row(trackIndex=33), "TRACK_INDEX_OUT_OF_RANGE"),
        (row(trackIndex=2, mediaType=1), "TRACK_INDEX_OUT_OF_RANGE"),  # 1 video track
        (row(trackIndex=2), "TRACK_INDEX_OUT_OF_RANGE"),  # both: video has 1
        (row(mediaType=3), "INVALID_MEDIA_TYPE"),
        (row(mediaType="video"), "INVALID_MEDIA_TYPE"),
        (row(startFrame=10, endFrame=10), "INVALID_RANGE"),
        (row(startFrame=-1), "INVALID_FRAME"),
        (row(startFrame=1.5), "INVALID_FRAME"),
        (row(recordFrame=100), "RECORD_FRAME_BEFORE_START"),
    ],
)
def test_bad_row_classes(bad_row, code):
    err = code_of(tl(), [bad_row])
    assert err.code == code
    assert err.row == 1 and "row 1" in str(err)


def test_one_bad_row_refuses_whole_batch_and_names_row():
    err = code_of(tl(), [row(), row(), row(trackIndex=9)])
    assert err.row == 3 and err.code == "TRACK_INDEX_OUT_OF_RANGE"


def test_digit_string_track_index_is_coerced():
    out = clipinfo.validate_clip_infos(tl(), [row(trackIndex="2", mediaType=2)])
    assert out[0]["trackIndex"] == 2 and out[0]["mediaType"] == 2


def test_audio_only_row_on_second_audio_track_is_valid():
    out = clipinfo.validate_clip_infos(tl(), [row(trackIndex=2, mediaType=2)])
    assert out[0]["trackIndex"] == 2


def test_locked_track_named():
    t = tl(locked={("video", 1)})
    err = code_of(t, [row(trackIndex=1, mediaType=1)])
    assert err.code == "TRACK_LOCKED" and "video track 1" in str(err)


def test_overlap_on_one_track_refused_but_other_track_ok():
    a = row(startFrame=0, endFrame=100, recordFrame=86400, trackIndex=1, mediaType=1)
    b = row(startFrame=0, endFrame=100, recordFrame=86450, trackIndex=1, mediaType=1)
    assert code_of(tl(), [a, b]).code == "OVERLAP"
    c = dict(b, mediaType=2)
    clipinfo.validate_clip_infos(tl(), [a, c])  # different media type: fine
    d = dict(b, recordFrame=86500)  # abutting, end exclusive
    clipinfo.validate_clip_infos(tl(), [a, d])


def test_adjacent_mixed_rate_rows_are_sized_in_timeline_frames_not_an_overlap():
    # 37 frames of a 24 fps clip land as floor(37 * 23.976 / 24) = 36 timeline frames (L8-E-003)
    fast = FakeClip("c24", "A24.mov", props={"FPS": "24"})
    a = {"mediaPoolItem": fast, "startFrame": 0, "endFrame": 37, "recordFrame": 86400}
    b = {"mediaPoolItem": fast, "startFrame": 100, "endFrame": 137, "recordFrame": 86436}
    out = clipinfo.validate_clip_infos(
        tl(fps="23.976"), [{**a, "trackIndex": 1}, {**b, "trackIndex": 1}]
    )
    assert [r["recordFrame"] for r in out] == [86400, 86436]
    c = {**b, "recordFrame": 86435, "trackIndex": 1}
    assert code_of(tl(fps="23.976"), [{**a, "trackIndex": 1}, c]).code == "OVERLAP"


def test_record_frame_at_start_ok():
    clipinfo.validate_clip_infos(tl(), [row(recordFrame=86400)])


def test_subtitle_item_refused_on_21_and_unreadable():
    sub = {"mediaPoolItem": clip(Type="Subtitle")}
    assert code_of(tl(), [sub], build="21.2.1.7").code == "SUBTITLE_REFUSED"
    assert code_of(tl(), [sub], build=None).code == "SUBTITLE_REFUSED"
    clipinfo.validate_clip_infos(tl(), [sub], build="20.3.2.9")  # old build: allowed


def test_ograf_lottie_range_guard_by_extension():
    lottie = {
        "mediaPoolItem": clip(**{"File Path": "/a/b.lottie"}),
        "startFrame": 0,
        "endFrame": 10,
    }
    assert code_of(tl(), [lottie], build="21.1.1.1").code == "RANGE_UNSUPPORTED_ON_BUILD"
    clipinfo.validate_clip_infos(tl(), [lottie], build="21.1.2.1")
    whole = {"mediaPoolItem": clip(**{"File Path": "/a/b.lottie"})}  # no range: fine
    clipinfo.validate_clip_infos(tl(), [whole], build="21.0")


def test_mixed_frame_rate_warns():
    warns = []
    r = {"mediaPoolItem": clip(FPS="29.97")}
    clipinfo.validate_clip_infos(tl(fps="24"), [r], warnings=warns)
    assert warns and "floors" in warns[0]
    warns.clear()
    clipinfo.validate_clip_infos(
        tl(fps="24"), [{"mediaPoolItem": clip(FPS="24.0")}], warnings=warns
    )
    assert warns == []


def test_create_kind_has_no_track_fields_and_checks_current_folder():
    inside = FakeClip("in", "a.mov")
    outside = FakeClip("out", "b.mov")
    root = FakeFolder("Master", [inside])
    pool = FakeMediaPool(root)
    ok = clipinfo.validate_clip_infos(None, [inside], kind="create", media_pool=pool)
    assert ok == [{"mediaPoolItem": inside}]
    w0 = []
    clipinfo.validate_clip_infos(None, [outside], kind="create", media_pool=pool, warnings=w0)
    assert w0 and "not in the current media-pool folder" in w0[0]  # measured not required, 21.2.1.7
    with pytest.raises(InvalidClipInfo) as ei:
        clipinfo.validate_clip_infos(
            None, [{"mediaPoolItem": inside, "trackIndex": 1}], kind="create"
        )
    assert ei.value.code == "UNKNOWN_KEY"
    w = []
    clipinfo.validate_clip_infos(None, [inside], kind="create", warnings=w)
    assert "not checked" in w[0]


class Placed:
    def __init__(self, uid):
        self.uid = uid

    def GetUniqueId(self):
        return self.uid


def test_check_result_falsy_empty_short_and_empty_ids():
    for bad in (None, False, []):
        with pytest.raises(WriteNotApplied):
            clipinfo.check_result(3, bad)
    r = clipinfo.check_result(3, [Placed("a"), Placed("b")])
    assert r == {"requested": 3, "placed": 2, "short": True, "empty_ids": []}
    r = clipinfo.check_result([1, 2], [Placed("a"), Placed("")])
    assert r["short"] is False and r["empty_ids"] == [1]


def test_current_timeline_unchanged():
    a, b = FakeTimeline("a"), FakeTimeline("b")
    p = FakeProject([a, b], current=0)
    assert clipinfo.current_timeline_unchanged(p, "a")
    p.current = b
    with pytest.raises(TimelineSwitchFailed):
        clipinfo.current_timeline_unchanged(p, "a")
