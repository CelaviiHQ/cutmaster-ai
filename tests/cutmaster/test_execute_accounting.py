"""execute_plan readback, accounting, source identity and plan approval
(L8-E-002, E-003, E-004, E-005, E-016, E-017) against fake Resolve objects."""

from __future__ import annotations

import pytest
from tests.cutmaster._l8_fakes import PlacedItem, PlacingPool, Project, Tl, clip

from cutmaster_ai.cutmaster.core import execute
from cutmaster_ai.cutmaster.core.execute import (
    ExecuteError,
    PlanChangedSinceReview,
    SourceTimelineChanged,
    check_source_fingerprint,
    execute_plan,
    plan_fingerprint,
)
from cutmaster_ai.cutmaster.resolve_ops.timeline_fingerprint import source_fingerprint


class PM:
    def __init__(self):
        self.saves = 0

    def SaveProject(self):
        self.saves += 1
        return True


class Resolve:
    def __init__(self, pm=None):
        self._pm = pm

    def GetVersionString(self):
        return "21.2.1.7"

    def GetProjectManager(self):
        return self._pm


def _full_piece(uid="UID1", start=0, end=48, src_in=0, src_out=48, tl_start=86400):
    return {
        "source_item_id": uid,
        "source_item_name": uid,
        "source_in_frame": src_in,
        "source_out_frame": src_out,
        "start_s": start / 24,
        "end_s": end / 24,
        "timeline_start_frame": tl_start + start,
        "timeline_end_frame": tl_start + end,
        "speed": 1.0,
        "speed_ramped": False,
        "reason": "",
    }


def _run(pieces=None, settings=None, **extra):
    return {
        "run_id": "abcdef012345",
        "timeline_name": "Src",
        "plan": {
            "resolved_segments": pieces or [_full_piece()],
            "markers": {"markers": []},
            "user_settings": settings or {},
        },
        **extra,
    }


@pytest.fixture
def world(monkeypatch):
    clips = [clip("UID1", Frames="1000"), clip("UID2", Frames="1000")]
    src = Tl(uid="src", name="Src", start=86400)
    # the source V1 carries both clips back to back (as the picks reference them)
    src.tracks["video"] = [
        [
            PlacedItem("s-v1", clips[0], 86400, 86448, source_in=0),
            PlacedItem("s-v2", clips[1], 86448, 86496, source_in=100),
        ]
    ]
    project = Project([src], current=0)
    pool = PlacingPool(project, clips)
    pm = PM()
    monkeypatch.setattr(execute, "_boilerplate", lambda: (Resolve(pm), project, pool))
    monkeypatch.setattr(
        execute,
        "snapshot_project",
        lambda *a, **kw: {"path": "/tmp/x.drp", "size_kb": 1.0, "project": "P", "label": "l"},
    )
    return project, pool, src, pm


def _two_pieces():
    return [
        _full_piece("UID1", 0, 48, 0, 48),
        _full_piece("UID2", 48, 96, 100, 148),
    ]


# --- E-002 -----------------------------------------------------------------------


def test_clean_build_is_verified_with_per_track_counts(world):
    project, pool, src, pm = world
    out = execute_plan(_run(_two_pieces()))
    acc = out["accounting"]
    assert acc["verified"] is True and acc["readback"] is True
    assert acc["tracks"]["video"]["planned"] == acc["tracks"]["video"]["placed"] == 2
    assert acc["tracks"]["audio"]["by_track"]["1"] == {"planned": 2, "placed": 2, "delta": 0}
    assert acc["duration"] == {
        "planned_frames": 96,
        "placed_frames": 96,
        "delta": 0,
        "tolerance_frames": 0,
        "within_tolerance": True,
    }
    assert acc["durable"] is True and pm.saves == 1
    assert acc["source_unchanged"] is True
    assert acc["audio_mirrored"] == 0
    assert out["accounting_full"]["pieces"][1]["placed_start"] == 86448
    assert "placed_starts" not in out["accounting"]


def test_a_dropped_placement_is_reported_not_fatal(world):
    project, pool, src, _ = world
    pool.drop_placements = {1, 3}  # the second piece, video and linked audio, vanish
    out = execute_plan(_run(_two_pieces()))
    acc = out["accounting"]
    assert acc["verified"] is False and acc["readback"] is True
    assert acc["tracks"]["video"]["delta"] == -1
    assert any("PLACED COUNT DISAGREES WITH THE PLAN" in n for n in acc["notes"])
    assert acc["pieces"]["mismatched"] == 1
    assert out["appended"] == 2  # what Resolve returned; the accounting is what it holds
    # the report says so, in the section a human reads
    assert out["report"]["sections"]["verified"] is False
    assert any("PLACED COUNT" in x["why"] for x in out["report"]["sections"]["needs_human"])


def test_zero_v1_items_after_a_good_append_call_is_fatal_and_discarded(world):
    project, pool, src, _ = world
    pool.drop_placements = {0, 1}
    with pytest.raises(ExecuteError, match="nothing was placed"):
        execute_plan(_run())
    assert pool.deleted == [pool.created[0].GetUniqueId()]
    assert project.GetCurrentTimeline() is src


def test_an_unreadable_new_timeline_is_unverified_never_success(world, monkeypatch):
    project, pool, src, _ = world

    def boom(tl):
        raise RuntimeError("scripting hiccup")

    monkeypatch.setattr(execute.placement, "snapshot_timeline", boom)
    out = execute_plan(_run())
    acc = out["accounting"]
    assert acc["verified"] is False and acc["readback"] is False
    assert acc["durable"] == "not_checked"
    whats = [x["what"] for x in out["report"]["sections"]["not_verified"]]
    assert "placement on the new timeline" in whats


def test_durability_false_when_counts_change_on_save(world):
    project, pool, src, pm = world

    def save_and_lose():
        pm.saves += 1
        pool.created[0].tracks["audio"][0].pop()
        return True

    pm.SaveProject = save_and_lose
    out = execute_plan(_run())
    assert out["accounting"]["durable"] is False
    assert out["accounting"]["verified"] is False
    assert "after SaveProject" in out["accounting"]["durable_note"]


def test_untitled_project_is_not_checked_for_durability(world):
    project, pool, src, pm = world
    project.name = "Untitled Project"
    out = execute_plan(_run())
    assert out["accounting"]["durable"] == "not_checked"
    assert pm.saves == 0
    assert out["accounting"]["verified"] is True  # not_checked is not a disagreement


def test_mixed_rate_piece_gets_one_frame_of_tolerance(world):
    project, pool, src, _ = world
    pool.project.timelines[0].settings["timelineFrameRate"] = "24"
    pool.root._clips[0].props["FPS"] = "30"
    piece = _full_piece("UID1", 0, 48, 0, 60)  # 60 source frames at 30 -> 48 on a 24 timeline
    out = execute_plan(_run([piece]))
    assert out["accounting"]["duration"]["tolerance_frames"] == 1
    assert out["accounting"]["duration"]["placed_frames"] == 48
    assert out["accounting"]["verified"] is True


def test_payload_is_compact_and_the_full_diff_is_kept(world):
    project, pool, src, _ = world
    pieces = [_full_piece("UID1", 48 * i, 48 * i + 48, 0, 48) for i in range(30)]
    out = execute_plan(_run(pieces))
    compact = out["accounting"]["pieces"]
    assert compact["count"] == 30 and len(compact["head"]) == 5 and len(compact["tail"]) == 5
    assert len(out["accounting_full"]["pieces"]) == 30


# --- E-005 -----------------------------------------------------------------------


def _analysed(src, **extra):
    return _run(
        _two_pieces(),
        source_timeline_id=src.GetUniqueId(),
        source_fingerprint=source_fingerprint(src),
        **extra,
    )


def test_untouched_source_builds_and_stays_untouched(world):
    project, pool, src, _ = world
    out = execute_plan(_analysed(src))
    assert out["accounting"]["source_unchanged"] is True
    assert out["accounting"]["source_check"] == "unchanged"
    assert out["accounting"]["warnings"] == []


def test_trimmed_source_warns_skips_layers_and_still_builds(world):
    project, pool, src, _ = world
    run = _analysed(src)
    src.tracks["video"][0][0]._end = 86440  # the editor trimmed a clip after analyze
    run["plan"]["user_settings"] = {"preserve_secondary_tracks": True}
    out = execute_plan(run)
    assert "source timeline changed since analysis" in out["accounting"]["warnings"]
    assert out["secondary_layers"]["appended"] == 0
    assert "source timeline changed since analysis" in out["secondary_layers"]["warnings"][0]
    assert out["accounting"]["source_check"] == "changed"
    assert out["appended"] > 0


def test_strict_source_refuses_before_any_mutation(world):
    project, pool, src, _ = world
    run = _analysed(src)
    src.tracks["video"][0][0]._end = 86440
    with pytest.raises(SourceTimelineChanged):
        execute_plan(run, strict_source=True)
    assert pool.created == [] and pool.appends == []


def test_check_source_fingerprint_policies(world):
    project, pool, src, _ = world
    run = _analysed(src)
    assert check_source_fingerprint(run, project) is None
    src.tracks["video"][0][0]._end = 86440
    assert check_source_fingerprint(run, project) == "source timeline changed since analysis"
    with pytest.raises(SourceTimelineChanged):
        check_source_fingerprint(run, project, strict=True)
    # a legacy run has nothing to compare
    assert check_source_fingerprint(_run(), project) is None


def test_source_found_by_id_after_a_rename(world):
    project, pool, src, _ = world
    run = _analysed(src)
    src._name = "Renamed"
    out = execute_plan(run)
    assert out["accounting"]["source_check"] == "unchanged"  # a rename is not a re-cut


def test_two_timelines_with_the_name_and_no_id_is_an_error_not_the_first(world):
    project, pool, src, _ = world
    project.timelines.append(Tl(uid="twin", name="Src"))
    with pytest.raises(ExecuteError, match="matches 2 timelines"):
        execute_plan(_run(_two_pieces()))
    assert pool.created == []


def test_the_recorded_id_picks_between_same_named_timelines(world):
    project, pool, src, _ = world
    twin = Tl(uid="twin", name="Src")
    project.timelines.insert(0, twin)
    out = execute_plan(_analysed(src))
    assert out["accounting"]["source_check"] == "unchanged"


def test_source_changed_during_the_build_is_flagged(world, monkeypatch):
    project, pool, src, _ = world
    real = execute.source_fingerprint
    calls = []

    def drifting(tl):
        calls.append(1)
        return real(tl) if len(calls) < 2 else "0" * 16

    monkeypatch.setattr(execute, "source_fingerprint", drifting)
    out = execute_plan(_run(_two_pieces()))
    assert out["accounting"]["source_unchanged"] is False
    assert out["accounting"]["verified"] is False
    assert "SOURCE TIMELINE CHANGED DURING THE BUILD" in out["accounting"]["notes"]


def test_plan_approval_is_a_hash_check_before_any_resolve_call(world, monkeypatch):
    project, pool, src, _ = world
    run = _run(_two_pieces())
    fp = plan_fingerprint(run["plan"])
    assert len(fp) == 16
    monkeypatch.setattr(execute, "_boilerplate", lambda: pytest.fail("touched Resolve"))
    with pytest.raises(PlanChangedSinceReview):
        execute_plan(run, approved_plan_fingerprint="0" * 16)


def test_approved_plan_builds_and_returns_its_fingerprint(world):
    project, pool, src, _ = world
    run = _run(_two_pieces())
    fp = plan_fingerprint(run["plan"])
    out = execute_plan(run, approved_plan_fingerprint=fp)
    assert out["plan_fingerprint"] == fp and out["executed_at"]
    assert out["source_unchanged"] is True


def test_plan_fingerprint_is_order_blind_ignores_itself_and_sees_the_cut():
    plan = _run(_two_pieces())["plan"]
    base = plan_fingerprint(plan)
    assert plan_fingerprint(dict(reversed(list(plan.items())))) == base
    assert plan_fingerprint({**plan, "plan_fingerprint": base}) == base
    changed = {**plan, "resolved_segments": [_full_piece("UID1", 0, 48, 0, 49)]}
    assert plan_fingerprint(changed) != base


# --- E-016 / E-017 through the executor --------------------------------------------


def test_handles_and_report_come_back_with_the_build(world):
    project, pool, src, _ = world
    out = execute_plan(
        _run([_full_piece("UID1", 0, 48, 0, 48), _full_piece("UID2", 48, 96, 100, 148)])
    )
    handles = out["handles"]
    assert handles["checked"] == 2
    assert [f["index"] for f in handles["findings"]] == [0]  # segment 0 starts at the file head
    sections = out["report"]["sections"]
    assert any("handles of segment 0" in x["what"] for x in sections["needs_human"])
    assert "# Plan report" in out["report"]["markdown"]


# --- E-003 through the executor -------------------------------------------------------


def _with_layer(world):
    project, pool, src, _ = world
    gfx = clip("GFX", Frames="1000")
    pool.root._clips.append(gfx)
    src.tracks["video"].append(
        [PlacedItem("g", gfx, 86400, 86496, source_in=0, track=("video", 2))]
    )
    return pool


def _layer_starts(pool):
    return sorted(
        i.GetStart()
        for t in pool.created[0].tracks["video"][1:]
        for i in t
        if i.GetMediaPoolItem().GetUniqueId() == "GFX"
    )


def test_layers_land_on_their_picks_when_every_piece_is_placed(world):
    pool = _with_layer(world)
    out = execute_plan(_run(_two_pieces(), {"preserve_secondary_tracks": True}))
    assert _layer_starts(pool) == [86400, 86448]
    assert out["secondary_layers"]["appended"] == 2
    assert (
        out["accounting"]["extras"]["count"] == 2 and out["accounting"]["extras"]["mismatched"] == 0
    )
    assert out["accounting"]["verified"] is True


def test_layers_follow_the_readback_when_a_piece_was_dropped(world):
    project, pool, src, _ = world
    pool = _with_layer(world)
    pool.drop_placements = {0}  # Resolve silently drops the first piece; the second slides up
    out = execute_plan(_run(_two_pieces(), {"preserve_secondary_tracks": True}))
    warns = out["secondary_layers"]["warnings"]
    assert any("#0 was not placed" in w for w in warns)
    # only the piece that exists gets its layer, at the frame the readback found it
    assert _layer_starts(pool) == [86400]
    assert out["accounting"]["verified"] is False


# --- E-015 through the executor -------------------------------------------------------


def test_marker_windows_are_validated_before_they_are_placed(world):
    project, pool, src, _ = world
    run = _run(_two_pieces())
    run["plan"]["markers"] = {
        "markers": [
            {"at_s": 1.0, "color": "Cyan", "name": "B-roll", "duration_frames": 200},  # too long
            {"at_s": 3.0, "color": "Blue", "name": "point", "duration_frames": 1},
            {"at_s": 90.0, "color": "Blue", "name": "gone", "duration_frames": 1},  # cut out
        ]
    }
    out = execute_plan(run)
    new = pool.created[0]
    assert out["markers_added"] == 2
    assert [m[2] for m in new.markers] == ["B-roll", "point"]
    assert new.markers[0][4] < 200  # clipped to its piece
    assert [a["name"] for a in out["markers_adjusted"]] == ["B-roll"]
    assert out["markers_adjusted"][0]["from_frames"] == 200
    assert [s["name"] for s in out["markers_skipped"]] == ["gone"]


# --- hooks from the caption and safe-zone work ----------------------------------------


def test_captions_use_the_profile_of_the_format(tmp_path, monkeypatch):
    from cutmaster_ai.cutmaster.media.formats import get_format

    seen = []
    monkeypatch.setattr(
        execute.captions,
        "build_caption_lines",
        lambda words, profile=None: seen.append(profile) or [],
    )
    words = [{"word": "hi", "start_time": 0.0, "end_time": 0.2}]
    execute._write_captions_file(words, str(tmp_path / "x.drp"), get_format("horizontal"))
    execute._write_captions_file(words, str(tmp_path / "x.drp"), get_format("vertical_short"))
    execute._write_captions_file(words, str(tmp_path / "x.drp"))
    assert seen[0] is not seen[1]  # horizontal: broadcast rules, vertical: short-form rules
    assert seen[2] is None  # no format given: the pre-profile behaviour


def test_safe_zones_go_through_the_guide_builder_only_when_enabled(world, monkeypatch):
    calls = []

    def fake(project, media_pool, new_tl, spec, **kw):
        calls.append((new_tl.GetName(), spec.key, kw))
        return {"added": 1, "track": 2, "verified": True}

    monkeypatch.setattr(execute, "drop_safe_zones", fake)
    out = execute_plan(_run(_two_pieces()))
    assert calls == [] and out["safe_zones"] == {"enabled": False}
    out = execute_plan(
        _run(_two_pieces(), {"safe_zones_enabled": True, "format": "vertical_short"})
    )
    assert [(c[1], c[2]) for c in calls] == [("vertical_short", {"build": "21.2.1.7"})]
    assert out["safe_zones"] == {"enabled": True, "added": 1, "track": 2, "verified": True}


def test_the_analyze_estimate_is_recorded_and_never_blocks(monkeypatch):
    from cutmaster_ai.cutmaster.core import estimate, pipeline

    run = {"run_id": "abcdef012345", "timeline_name": "T"}
    monkeypatch.setattr(estimate, "estimate_for_run", lambda run, tl, settings: {"cost_usd": 1.5})
    pipeline._record_estimate(run, object(), {})
    assert run["estimate"] == {"cost_usd": 1.5}
    monkeypatch.setattr(
        estimate, "estimate_for_run", lambda *a: (_ for _ in ()).throw(RuntimeError("no"))
    )
    run2 = {}
    pipeline._record_estimate(run2, object(), {})
    assert "estimate" not in run2
