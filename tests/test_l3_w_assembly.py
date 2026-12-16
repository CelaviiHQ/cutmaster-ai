"""L3 Phase 4: the plan build, the snapshot and the plan compare (L3-W-001, L3-W-002).

Fakes: ``l3w_fakes`` models what 21.2.1.7 was measured to do (floored placed length, the earlier
clip winning an overlap, ``CreateEmptyTimeline`` returning None for a used name, a save that can
lose a placement).  The live checks (V3 on the scratch project, V4 on the ad) are pending.
"""

import json
import os

import pytest
from l3w_fakes import (
    TL_START_1H,
    PClip,
    PItem,
    WTl,
    build_world,
    patch_boilerplate,
    raw,
    video_file,
)

from cutmaster_ai.errors import (
    AddressNotFound,
    InvalidAddress,
    InvalidClipInfo,
    TimelineSwitchFailed,
    WriteNotApplied,
)
from cutmaster_ai.tools import timeline_edit as te
from cutmaster_ai.workflows import assembly as asm
from cutmaster_ai.workflows import conform as cf


def call(tool, *a, **k):
    return json.loads(raw(tool)(*a, **k))


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A project with one finished timeline current, an empty pool, three files on disk."""
    prev = WTl("prev", "Finished", start=TL_START_1H, end=TL_START_1H + 500, video=2, audio=2)
    w = build_world(timelines=[prev])
    for mod in (asm, cf, te):
        patch_boilerplate(monkeypatch, mod, w)
    files = {}
    for name in ("a.mov", "b.mov"):
        path, info = video_file(tmp_path, name)
        w[2].disk[path] = info
        files[name] = path
    wav = tmp_path / "vo.wav"
    wav.write_bytes(b"x")
    w[2].disk[str(wav)] = {"frames": 240}
    files["vo.wav"] = str(wav)
    return w, files, tmp_path


def plan_for(files, **extra):
    return {
        "timeline": "Draft 1",
        "video": [
            {"file": files["a.mov"], "track": 1, "in": 0, "out": 48, "rec": 0},
            {"file": files["b.mov"], "track": 1, "in": 24, "out": 96, "rec": 48},
        ],
        "audio": [{"file": files["vo.wav"], "track": 1, "in": 0, "out": 120, "rec": 0}],
        **extra,
    }


def items_of(tl, kind, idx):
    return [(i.GetUniqueId(), i._start, i._end) for i in tl.GetItemListInTrack(kind, idx)]


def tl_named(project, name):
    return next(t for t in project.timelines if t.GetName() == name)


# --------------------------------------------------------------- parse_plan


class TestParsePlan:
    def good(self, **over):
        row = {"file": "/m/a.mov", "track": 1, "in": 0, "out": 10, "rec": 0}
        return {"timeline": "T", "video": [{**row, **over}]}

    def test_a_json_string_is_accepted(self):
        spec = asm.parse_plan(json.dumps(self.good()))
        assert spec["timeline"] == "T" and spec["bin"] == "T" and spec["save"] is True

    @pytest.mark.parametrize(
        ("over", "code"),
        [
            ({"bogus": 1}, "UNKNOWN_KEY"),
            ({"file": "", "id": ""}, "MISSING_MEDIA_POOL_ITEM"),
            ({"id": "x"}, "MISSING_MEDIA_POOL_ITEM"),  # both file and id
            ({"in": 10, "out": 10}, "INVALID_RANGE"),
            ({"track": 0}, "INVALID_FRAME"),
            ({"track": 33}, "TRACK_INDEX_OUT_OF_RANGE"),
            ({"rec": -1}, "INVALID_FRAME"),
            ({"rec": 1.5}, "INVALID_FRAME"),
            ({"media": "audio"}, "INVALID_MEDIA_TYPE"),
        ],
    )
    def test_a_bad_entry_is_refused_by_name(self, over, code):
        with pytest.raises(InvalidClipInfo) as e:
            asm.parse_plan(self.good(**over))
        assert e.value.code == code and "video[0]" in str(e.value)

    def test_the_ad_skill_plan_total_key_is_accepted(self):
        # Live 2026-12-15 (V4): ``ad.py resolve-plan`` writes ``total`` (the cut's frames) beside
        # timeline/bin/video/audio, and the build refused it as an unknown plan key.
        plan = {**self.good(), "bin": "T", "total": 817}
        assert asm.parse_plan(plan)["timeline"] == "T"
        with pytest.raises(InvalidAddress, match="unknown plan key"):
            asm.parse_plan({**self.good(), "totl": 817})

    def test_overlap_on_one_track_names_the_pair(self):
        plan = {
            "timeline": "T",
            "video": [
                {"file": "/m/a.mov", "track": 1, "in": 0, "out": 50, "rec": 0},
                {"file": "/m/b.mov", "track": 1, "in": 0, "out": 50, "rec": 40},
            ],
        }
        with pytest.raises(InvalidClipInfo, match=r"video\[0\] and video\[1\] overlap") as e:
            asm.parse_plan(plan)
        assert e.value.code == "OVERLAP"

    def test_adjacent_entries_and_other_tracks_are_fine(self):
        plan = {
            "timeline": "T",
            "video": [
                {"file": "/m/a", "track": 1, "in": 0, "out": 50, "rec": 0},
                {"file": "/m/b", "track": 1, "in": 0, "out": 50, "rec": 50},
                {"file": "/m/c", "track": 2, "in": 0, "out": 50, "rec": 0},
            ],
        }
        assert len(asm.parse_plan(plan)["entries"]) == 3

    def test_linked_av_takes_the_audio_track_too(self):
        plan = {
            "timeline": "T",
            "video": [{"file": "/m/a", "in": 0, "out": 50, "rec": 0, "media": "both"}],
            "audio": [{"file": "/m/v", "in": 0, "out": 50, "rec": 10}],
        }
        with pytest.raises(InvalidClipInfo, match="audio track 1"):
            asm.parse_plan(plan)

    @pytest.mark.parametrize(
        "bad",
        [
            "{nope",
            [],
            {"video": []},
            {"timeline": "T"},
            {"timeline": "T", "video": [], "audio": [], "x": 1},
            {"timeline": "T", "bin": "a/b", "video": [{}]},
        ],
    )
    def test_a_bad_plan_is_refused(self, bad):
        with pytest.raises(InvalidAddress):
            asm.parse_plan(bad)

    def test_flags_come_from_the_plan_unless_the_call_overrides(self):
        p = self.good()
        assert asm.parse_plan({**p, "save": False, "make_current": True})["save"] is False
        assert asm.parse_plan({**p, "save": False}, save=True)["save"] is True


# --------------------------------------------------------------- the build


class TestBuild:
    def test_builds_the_timeline_and_proves_it(self, env):
        w, files, _ = env
        _, project, pool = w
        r = asm.build_timeline_from_plan(plan_for(files))
        tl = tl_named(project, "Draft 1")
        assert r["asked"] == 3 and r["placed"] == 3 and r["matched"] == 3 and r["mismatches"] == []
        assert r["unique_id"] == tl.GetUniqueId()
        # rec is relative; recordFrame went in absolute (this timeline starts at 0)
        assert items_of(tl, "video", 1) == [("it2", 0, 48), ("it3", 48, 120)]
        assert [(i._start, i._end) for i in tl.GetItemListInTrack("audio", 1)] == [(0, 120)]
        assert tl.GetItemListInTrack("video", 1)[1].GetLeftOffset() == 24
        # one AppendToTimeline, canonical rows
        assert len(pool.append_calls) == 1 and len(pool.append_calls[0]) == 3
        assert all(isinstance(row, dict) for row in pool.append_calls[0])
        assert {row["mediaType"] for row in pool.append_calls[0]} == {1, 2}

    def test_the_caller_keeps_their_timeline_and_bin(self, env):
        w, files, _ = env
        _, project, pool = w
        before_bin = pool.GetCurrentFolder().GetUniqueId()
        asm.build_timeline_from_plan(plan_for(files))
        assert project.GetCurrentTimeline().GetUniqueId() == "prev"
        assert pool.GetCurrentFolder().GetUniqueId() == before_bin

    def test_make_current_keeps_the_new_timeline(self, env):
        w, files, _ = env
        r = asm.build_timeline_from_plan(plan_for(files), make_current=True)
        assert w[1].GetCurrentTimeline().GetName() == "Draft 1" and r["is_current"] is True

    def test_creates_the_bin_imports_into_it_and_files_the_timeline_there(self, env):
        w, files, _ = env
        _, project, pool = w
        r = asm.build_timeline_from_plan(plan_for(files))
        assert r["manifest"]["bin_created"] is True
        bin_ = next(f for f in pool.root.subs if f.GetName() == "Draft 1")
        paths = {c.props["File Path"] for c in bin_.clips if c.props["File Path"]}
        assert paths == set(files.values())
        assert any(c.props["Type"] == "Timeline" for c in bin_.clips)
        # the plain path list is the form that imports on 21.2.1.7
        assert all(isinstance(arg[0], str) for arg in pool.media_import_calls)
        assert r["manifest"]["imported"] == [files["a.mov"], files["b.mov"], files["vo.wav"]]

    def test_finds_clips_already_in_the_pool_by_path_or_id(self, env):
        w, files, _ = env
        _, _, pool = w
        known = PClip(
            "K1", "a.mov", files["a.mov"], {"FPS": "24", "Frames": "240", "Type": "Video"}
        )
        pool.root.clips.append(known)
        plan = plan_for(files)
        plan["video"][1] = {"id": "K1", "track": 1, "in": 0, "out": 24, "rec": 48}
        plan["video"][0] = {"file": files["b.mov"], "track": 1, "in": 0, "out": 48, "rec": 0}
        asm.build_timeline_from_plan(plan)
        imported = [p for call_ in pool.media_import_calls for p in call_]
        assert files["a.mov"] not in imported  # it was already there
        assert pool.append_calls[0][1]["mediaPoolItem"] is known

    def test_an_unknown_id_is_refused_before_a_timeline_exists(self, env):
        w, files, _ = env
        plan = plan_for(files)
        plan["video"][0] = {"id": "ghost", "track": 1, "in": 0, "out": 10, "rec": 0}
        with pytest.raises(AddressNotFound, match="ghost"):
            asm.build_timeline_from_plan(plan)
        assert [t.GetName() for t in w[1].timelines] == ["Finished"]

    def test_a_file_that_does_not_exist_is_named(self, env):
        w, files, tmp = env
        plan = plan_for(files)
        plan["video"][0]["file"] = str(tmp / "gone.mov")
        with pytest.raises(AddressNotFound, match="gone.mov"):
            asm.build_timeline_from_plan(plan)
        assert [t.GetName() for t in w[1].timelines] == ["Finished"]

    def test_an_existing_timeline_name_is_refused_and_nothing_is_made(self, env):
        w, files, _ = env
        plan = plan_for(files, timeline="Finished")
        with pytest.raises(InvalidAddress, match="already exists"):
            asm.build_timeline_from_plan(plan)
        assert w[2].root.subs == [] and w[2].append_calls == []

    def test_a_bin_that_holds_media_is_refused(self, env):
        w, files, _ = env
        _, _, pool = w
        pool.AddSubFolder(pool.root, "Draft 1").clips.append(PClip("z", "z.mov", "/z.mov"))
        with pytest.raises(InvalidAddress, match="already holds media"):
            asm.build_timeline_from_plan(plan_for(files))
        assert pool.append_calls == []

    def test_a_bin_holding_only_a_timeline_pool_item_is_allowed(self, env):
        w, files, _ = env
        _, _, pool = w
        folder = pool.AddSubFolder(pool.root, "Shared")
        folder.clips.append(PClip("t", "Older", "", {"Type": "Timeline"}))
        r = asm.build_timeline_from_plan(plan_for(files, bin="Shared"))
        assert r["manifest"]["bin_created"] is False

    def test_overlapping_entries_never_reach_resolve(self, env):
        w, files, _ = env
        plan = plan_for(files)
        plan["video"][1]["rec"] = 40
        with pytest.raises(InvalidClipInfo, match="overlap"):
            asm.build_timeline_from_plan(plan)
        assert w[2].root.subs == [] and w[2].media_import_calls == []

    def test_a_plan_starting_at_01_00_00_00(self, env):
        w, files, _ = env
        r = asm.build_timeline_from_plan(plan_for(files, start_timecode="01:00:00:00"))
        tl = tl_named(w[1], "Draft 1")
        assert items_of(tl, "video", 1)[0][1:] == (TL_START_1H, TL_START_1H + 48)
        assert r["matched"] == 3
        assert w[2].append_calls[0][0]["recordFrame"] == TL_START_1H

    def test_tracks_are_added_and_audio_tracks_are_named_after_the_file(self, env):
        w, files, _ = env
        plan = plan_for(files)
        plan["video"][1]["track"] = 3
        plan["audio"].append(
            {
                "file": files["vo.wav"],
                "track": 2,
                "in": 0,
                "out": 50,
                "rec": 0,
                "track_name": "VO two",
            }
        )
        asm.build_timeline_from_plan(plan)
        tl = tl_named(w[1], "Draft 1")
        assert tl.GetTrackCount("video") == 3 and tl.GetTrackCount("audio") == 2
        assert tl.GetTrackName("audio", 1) == "vo" and tl.GetTrackName("audio", 2) == "VO two"

    def test_a_long_track_name_is_cut_to_30(self, env):
        w, files, tmp = env
        long = tmp / ("v" * 40 + ".wav")
        long.write_bytes(b"x")
        w[2].disk[str(long)] = {}
        plan = plan_for(files)
        plan["audio"][0]["file"] = str(long)
        asm.build_timeline_from_plan(plan)
        assert tl_named(w[1], "Draft 1").GetTrackName("audio", 1) == "v" * 30

    def test_the_project_is_saved_before_the_readback_and_save_false_skips_it(self, env):
        w, files, _ = env
        asm.build_timeline_from_plan(plan_for(files))
        assert w[0].pm.saves == 1
        asm.build_timeline_from_plan(plan_for(files, timeline="Draft 2"), save=False)
        assert w[0].pm.saves == 1

    def test_a_placement_lost_across_the_save_is_a_mismatch(self, env):
        w, files, _ = env
        res, project, _ = w

        def lose():
            tl = tl_named(project, "Draft 1")
            tl.tracks["video"][0].items.pop()

        res.pm.on_save = lose
        with pytest.raises(WriteNotApplied, match="1 of 3") as e:
            asm.build_timeline_from_plan(plan_for(files))
        assert e.value.code == "PLAN_MISMATCH"
        assert e.value.result["matched"] == 2
        assert e.value.result["mismatches"][0]["plan"] == "video[1]"
        assert e.value.result["mismatches"][0]["problem"] == "not on the timeline"
        # the finished timeline is current again even though the build failed
        assert project.GetCurrentTimeline().GetUniqueId() == "prev"

    def test_a_clip_moved_by_resolve_is_reported_with_what_it_wants_and_got(self, env):
        w, files, _ = env
        res, project, _ = w

        def nudge():
            tl_named(project, "Draft 1").tracks["video"][0].items[0]._end -= 1

        res.pm.on_save = nudge
        with pytest.raises(WriteNotApplied) as e:
            asm.build_timeline_from_plan(plan_for(files))
        row = e.value.result["mismatches"][0]
        assert row["problem"] == "differs: end"
        assert row["want"]["end"] == 48 and row["got"]["end"] == 47

    def test_when_the_switch_does_not_take_nothing_is_appended(self, env):
        w, files, _ = env
        w[1].switch_refused = True
        with pytest.raises(TimelineSwitchFailed) as e:
            asm.build_timeline_from_plan(plan_for(files))
        assert w[2].append_calls == []
        assert "left behind" in str(e.value) and '"unique_id": "tl-Draft 1"' in str(e.value)

    def test_createemptytimeline_returning_none_names_the_causes(self, env):
        w, files, _ = env
        w[2].CreateEmptyTimeline = lambda *a: None
        with pytest.raises(WriteNotApplied, match="empty name, a name already used"):
            asm.build_timeline_from_plan(plan_for(files))
        assert w[2].append_calls == []

    def test_a_short_append_is_an_error(self, env):
        w, files, _ = env
        w[2].append_returns = []
        with pytest.raises(WriteNotApplied):
            asm.build_timeline_from_plan(plan_for(files))

    def test_blank_item_ids_are_reported_not_trusted(self, env):
        w, files, _ = env
        w[2].blank_ids = True
        r = asm.build_timeline_from_plan(plan_for(files))
        assert r["unreadable_ids"] == [0, 1, 2] and r["matched"] == 3

    def test_mixed_rates_use_the_floored_length(self, env):
        w, files, tmp = env
        res, project, pool = w
        project.settings["timelineFrameRate"] = "23.976"
        path, info = video_file(tmp, "c.mov", fps=24.0, frames=300)
        pool.disk[path] = info
        plan = {
            "timeline": "Mixed",
            "video": [
                {"file": path, "track": 1, "in": 0, "out": 144, "rec": 0},
                {"file": path, "track": 1, "in": 0, "out": 24, "rec": 144},
            ],
        }
        r = asm.build_timeline_from_plan(plan)
        tl = tl_named(project, "Mixed")
        assert [(i._start, i._end) for i in tl.GetItemListInTrack("video", 1)] == [
            (0, 143),
            (144, 167),
        ]
        assert r["matched"] == 2
        assert r["gaps"] == [{"track": "video 1", "start": 143, "end": 144, "frames": 1}]
        text = " ".join(r["warnings"])
        assert "144 source frames place 143" in text and "left offset" not in text

    def test_mixed_rate_left_offset_is_in_timeline_frames_floored(self, env):
        # Measured 21.2.1.7: a 24 fps file placed from source frame 10 on a 23.976 timeline reads
        # GetLeftOffset 9 (10 * 23.976 / 24 = 9.99, floored), and the build compares it.
        w, files, tmp = env
        res, project, pool = w
        project.settings["timelineFrameRate"] = "23.976"
        path, info = video_file(tmp, "d.mov", fps=24.0, frames=300)
        pool.disk[path] = info
        plan = {
            "timeline": "MixedLeft",
            "video": [{"file": path, "track": 1, "in": 10, "out": 34, "rec": 0}],
        }
        r = asm.build_timeline_from_plan(plan)
        tl = tl_named(project, "MixedLeft")
        assert tl.GetItemListInTrack("video", 1)[0].GetLeftOffset() == 9
        assert r["matched"] == 1 and r["mismatches"] == []
        assert "left offset" not in " ".join(r["warnings"])

    def test_the_overlap_precheck_uses_the_floored_length(self, env):
        w, files, tmp = env
        _, project, pool = w
        project.settings["timelineFrameRate"] = "24"
        path, info = video_file(tmp, "slow.mov", fps=23.976, frames=300)
        pool.disk[path] = info
        # 23.976 source on a 24 fps timeline: 100 source frames place floor(100*24/23.976) = 100
        # but 1000 place 1001, so a plan spaced by the nominal length overlaps by a frame.
        plan = {
            "timeline": "Slow",
            "video": [
                {"file": path, "track": 1, "in": 0, "out": 1000, "rec": 0},
                {"file": path, "track": 1, "in": 0, "out": 50, "rec": 1000},
            ],
        }
        pool.default_frames = 2000
        pool.disk[path]["frames"] = 2000
        with pytest.raises(InvalidClipInfo, match="overlap") as e:
            asm.build_timeline_from_plan(plan)
        assert e.value.code == "OVERLAP"
        assert pool.append_calls == []
        # the bin and the imported media stay, and the error says so
        assert "left behind" in str(e.value) and '"bin_created": true' in str(e.value)

    def test_linked_av_entry_is_matched_on_any_audio_track(self, env):
        w, files, _ = env
        plan = {
            "timeline": "Both",
            "video": [
                {"file": files["a.mov"], "track": 1, "in": 0, "out": 48, "rec": 0, "media": "both"}
            ],
        }
        r = asm.build_timeline_from_plan(plan)
        tl = tl_named(w[1], "Both")
        assert w[2].append_calls[0][0].get("mediaType") is None
        assert len(tl.GetItemListInTrack("audio", 1)) == 1
        assert r["matched"] == 2 and r["asked"] == 1

    def test_refresh_plays_the_versioned_copy(self, env):
        w, files, _ = env
        _, project, pool = w
        known = PClip(
            "K1", "a.mov", files["a.mov"], {"FPS": "24", "Frames": "240", "Type": "Video"}
        )
        pool.root.clips.append(known)
        plan = plan_for(files)
        r = asm.build_timeline_from_plan(plan, refresh=[files["a.mov"]])
        copy = files["a.mov"].replace("a.mov", "a_v01.mov")
        assert os.path.exists(copy)
        tl = tl_named(project, "Draft 1")
        assert tl.GetItemListInTrack("video", 1)[0].GetMediaPoolItem().props["File Path"] == copy
        assert any("refreshed" in x for x in r["warnings"])
        assert r["matched"] == 3

    def test_the_tool_returns_json_and_forwards_the_flags(self, env):
        w, files, _ = env
        out = call(asm.cutmaster_build_timeline_from_plan, json.dumps(plan_for(files)), save=False)
        assert out["matched"] == 3 and w[0].pm.saves == 0


# --------------------------------------------------------------- snapshot


def media_item(uid, name, start, end, path, *, track=1, kind="video", left=0, **props):
    clip = PClip(f"p-{uid}", name, path, {"Type": "Video", "FPS": "24", **props})
    return PItem(
        uid,
        name,
        start,
        end,
        kind=kind,
        track=(kind, track),
        src_start=left,
        media_len=left + (end - start) + 50,
        pool=clip,
    )


@pytest.fixture
def snap_tl(tmp_path):
    online = tmp_path / "on.mov"
    online.write_bytes(b"x")
    tl = WTl("s", "Snap", start=TL_START_1H, end=TL_START_1H + 500, video=3, audio=1)
    w = build_world(timelines=[tl])
    a = media_item(
        "a",
        "on.mov",
        TL_START_1H,
        TL_START_1H + 100,
        str(online),
        left=48,
        **{"Reel Name": "A001", "Start TC": "01:00:00:00"},
    )
    b = media_item("b", "gone.mov", TL_START_1H + 100, TL_START_1H + 200, "/nope/gone.mov", left=0)
    g = PItem(
        "g", "Solid", TL_START_1H + 200, TL_START_1H + 250, kind="generator", track=("video", 1)
    )
    t = PItem(
        "t",
        "Cross Dissolve",
        TL_START_1H + 90,
        TL_START_1H + 110,
        kind="transition",
        track=("video", 1),
    )
    for it in (a, b, g, t):
        tl.put(it)
    tl.put(media_item("v2", "over.mov", TL_START_1H + 20, TL_START_1H + 60, str(online), track=2))
    return w, tl, str(online)


class TestSnapshot:
    def test_one_pass_over_every_track(self, snap_tl):
        _, tl, online = snap_tl
        snap = asm.snapshot_timeline_data(tl)
        assert snap["timeline_name"] == "Snap" and snap["timeline_fps"] == 24.0
        assert snap["start_frame"] == TL_START_1H
        assert [(t["track_type"], t["index"], t["item_count"]) for t in snap["tracks"]] == [
            ("video", 1, 4),
            ("video", 2, 1),
            ("video", 3, 0),
            ("audio", 1, 0),
        ]
        by_id = {r["item_id"]: r for r in snap["items"]}
        assert by_id["t"]["kind"] == "transition" and by_id["g"]["kind"] == "generator"
        a = by_id["a"]
        assert a["kind"] == "clip" and a["media_state"] == "online" and a["media_path"] == online
        assert (a["start_relative"], a["end_relative"], a["left_offset"]) == (0, 100, 48)
        assert a["reel_name"] == "A001" and a["clip_fps"] == 24.0 and a["opacity"] == 100.0
        assert a["source_start_timecode"] == "01:00:02:00"
        assert by_id["b"]["media_state"] == "missing"
        assert by_id["g"]["media_path"] is None and by_id["g"]["media_state"] is None

    def test_not_captured_names_fields_no_clip_had(self, snap_tl):
        _, tl, _ = snap_tl
        assert "reel_name" not in asm.snapshot_timeline_data(tl)["not_captured"]  # clip "a" has one
        plain = WTl("q", "Q", start=0, end=100, video=1, audio=1)
        plain.put(media_item("x", "x.mov", 0, 50, "/x.mov"))
        missing = asm.snapshot_timeline_data(plain)["not_captured"]
        assert "reel_name" in missing and "source_start_timecode" in missing
        assert "media_path" not in missing and "left_offset" not in missing

    def test_a_snapshot_of_another_timeline_does_not_switch(self, snap_tl, monkeypatch):
        w, _, _ = snap_tl
        res, project, pool = w
        other = WTl("o", "Other", start=0, end=10)
        other.project = project
        project.timelines.append(other)
        project.SetCurrentTimeline(other)
        switched = []
        orig = project.SetCurrentTimeline
        monkeypatch.setattr(project, "SetCurrentTimeline", lambda t: switched.append(t) or orig(t))
        patch_boilerplate(monkeypatch, asm, w)
        out = call(asm.cutmaster_snapshot_timeline, "Snap")
        assert out["timeline_name"] == "Snap" and switched == []
        assert project.GetCurrentTimeline().GetUniqueId() == "o"
        assert all("_item" not in r for r in out["items"])

    def test_the_tool_dumps_json_without_handles(self, snap_tl, monkeypatch):
        w, _, _ = snap_tl
        patch_boilerplate(monkeypatch, asm, w)
        out = call(asm.cutmaster_snapshot_timeline)
        assert out["timeline_id"] == "s" and len(out["items"]) == 5


class TestComparePlan:
    def test_items_nobody_planned_and_transitions_are_not_clips(self, snap_tl, monkeypatch):
        w, tl, online = snap_tl
        patch_boilerplate(monkeypatch, asm, w)
        plan = {
            "timeline": "Snap",
            "video": [{"file": online, "track": 1, "in": 48, "out": 148, "rec": 0}],
        }
        out = call(asm.cutmaster_compare_timeline_to_plan, plan)
        assert out["matched"] == 1 and out["mismatches"] == []
        assert out["transitions"] == 1
        names = {u["name"] for u in out["unplanned"]}
        assert names == {"gone.mov", "Solid", "over.mov"}
        assert len(out["warnings"]) == 1  # the clip is not in the pool in this fixture

    def test_a_moved_clip_and_a_changed_left_offset_are_mismatches(self, snap_tl, monkeypatch):
        w, tl, online = snap_tl
        patch_boilerplate(monkeypatch, asm, w)
        plan = {
            "timeline": "Snap",
            "video": [{"file": online, "track": 1, "in": 40, "out": 140, "rec": 5}],
        }
        out = call(asm.cutmaster_compare_timeline_to_plan, plan)
        row = out["mismatches"][0]
        assert row["problem"] == "differs: start, end, left_offset"
        assert row["got"]["start"] == 0 and row["want"]["start"] == 5

    def test_a_file_outside_the_pool_is_compared_at_its_nominal_length(self, snap_tl, monkeypatch):
        w, _, _ = snap_tl
        patch_boilerplate(monkeypatch, asm, w)
        plan = {"timeline": "Snap", "video": [{"file": "/x/y.mov", "in": 0, "out": 10, "rec": 0}]}
        out = call(asm.cutmaster_compare_timeline_to_plan, plan)
        assert out["mismatches"][0]["problem"] == "not on the timeline"
        assert "nominal length" in out["warnings"][0]

    def test_gaps_and_overlaps_are_per_track(self, snap_tl):
        _, tl, _ = snap_tl
        tl.put(media_item("late", "late.mov", TL_START_1H + 300, TL_START_1H + 320, "/l.mov"))
        tl.put(
            media_item("dup", "dup.mov", TL_START_1H + 310, TL_START_1H + 330, "/d.mov", track=2)
        )
        snap = asm.snapshot_timeline_data(tl)
        gaps, overlaps = asm.track_gaps_and_overlaps(snap)
        assert {"track": "video 1", "start": 250, "end": 300, "frames": 50} in gaps
        assert overlaps == []  # the dissolve is a transition item, not a clip
        tl.tracks["video"][1].items[-1]._start = TL_START_1H + 40  # now overlaps over.mov
        _, overlaps = asm.track_gaps_and_overlaps(asm.snapshot_timeline_data(tl))
        assert overlaps and overlaps[0]["track"] == "video 2"
