"""execute_plan repairs (L8-R-001, R-002, R-003, R-005) against fake Resolve objects."""

from __future__ import annotations

import pytest
from tests.cutmaster._l8_fakes import PlacingPool as Pool
from tests.cutmaster._l8_fakes import Project, Tl, clip

from cutmaster_ai.cutmaster.core import execute
from cutmaster_ai.cutmaster.core.execute import ExecuteCancelled, ExecuteError, execute_plan
from cutmaster_ai.cutmaster.core.snapshot import SnapshotUnavailable
from cutmaster_ai.cutmaster.media.formats import get_format
from cutmaster_ai.errors import WriteNotApplied


class Resolve:
    def GetVersionString(self):
        return "21.2.1.7"


def _piece(uid="UID1", start=0, end=48, src_in=0, src_out=48):
    return {
        "source_item_id": uid,
        "source_in_frame": src_in,
        "source_out_frame": src_out,
        "start_s": start / 24,
        "end_s": end / 24,
    }


def _run(pieces=None, settings=None):
    return {
        "run_id": "abcdef012345",
        "timeline_name": "Src",
        "plan": {
            "resolved_segments": pieces or [_piece()],
            "markers": {"markers": []},
            "user_settings": settings or {},
        },
    }


@pytest.fixture
def world(monkeypatch):
    src = Tl(uid="src", name="Src")
    last = Tl(uid="last", name="Last")
    project = Project([src, last], current=0)
    pool = Pool(project, [clip("UID1"), clip("UID2")])
    monkeypatch.setattr(execute, "_boilerplate", lambda: (Resolve(), project, pool))
    monkeypatch.setattr(
        execute,
        "snapshot_project",
        lambda *a, **kw: {"path": "/tmp/x.drp", "size_kb": 1.0, "project": "P", "label": "l"},
    )
    return project, pool, src, last


def test_happy_path_lands_the_cut_on_the_new_timeline(world):
    project, pool, src, _ = world
    out = execute_plan(_run())
    new = pool.created[0]
    assert out["appended"] == 2  # the video item and its linked audio
    assert pool.appends[0][0] == new.GetUniqueId()
    assert project.GetCurrentTimeline() is new  # success: the user lands on the new cut
    assert pool.deleted == []


def test_switch_that_answers_true_and_stays_put_never_appends(world):
    project, pool, src, _ = world
    pool.create_makes_current = False
    project.switch_refused = True
    with pytest.raises(ExecuteError, match="current timeline"):
        execute_plan(_run())
    assert pool.appends == []  # nothing was written to the source timeline
    assert pool.deleted == [pool.created[0].GetUniqueId()]


def _assert_discarded_and_restored(project, pool, src):
    assert pool.deleted == [pool.created[0].GetUniqueId()]  # deleted exactly once
    assert project.GetCurrentTimeline() is src  # Resolve moved to "last"; we put the user back


def test_fps_mismatch_discards_and_restores(world):
    project, pool, src, _ = world
    pool.new_fps = "30"
    with pytest.raises(ExecuteError, match="fps"):
        execute_plan(_run())
    _assert_discarded_and_restored(project, pool, src)


@pytest.mark.parametrize("stage", ["pre-append", "post-append"])
def test_cancel_discards_and_restores(world, stage):
    project, pool, src, _ = world
    calls = {"n": 0}
    # _check_cancel is polled at pre-snapshot, post-snapshot, pre-append, post-append.
    trip = {"pre-append": 3, "post-append": 4}[stage]

    def cancel():
        calls["n"] += 1
        return calls["n"] == trip

    with pytest.raises(ExecuteCancelled):
        execute_plan(_run(), cancel_check=cancel)
    _assert_discarded_and_restored(project, pool, src)


def test_resolve_returning_nothing_discards_and_restores(world):
    project, pool, src, _ = world
    pool.append_return = []
    with pytest.raises(ExecuteError, match="nothing was placed") as exc:
        execute_plan(_run())
    assert isinstance(exc.value.__cause__, WriteNotApplied)
    _assert_discarded_and_restored(project, pool, src)


def test_unknown_source_costs_no_timeline(world):
    project, pool, src, _ = world
    with pytest.raises(ExecuteError, match="segments not placed.*GHOST"):
        execute_plan(_run([_piece(), _piece("GHOST")]))
    assert pool.created == [] and pool.appends == []
    assert project.GetCurrentTimeline() is src


def test_append_errors_roll_the_build_back(world, monkeypatch):
    project, pool, src, _ = world
    monkeypatch.setattr(
        execute,
        "append_subclips_with_ranges",
        lambda *a, **kw: {"appended": 1, "errors": ["segment[1]: source_item_id X not found"]},
    )
    with pytest.raises(ExecuteError, match="segments not placed: segment\\[1\\]"):
        execute_plan(_run([_piece(), _piece("UID2")]))
    _assert_discarded_and_restored(project, pool, src)


def test_unsaved_project_refuses_before_any_mutation(world, monkeypatch):
    project, pool, src, _ = world

    def refuse(*a, **kw):
        raise SnapshotUnavailable("save the project once (File > Save Project As)")

    monkeypatch.setattr(execute, "snapshot_project", refuse)
    with pytest.raises(ExecuteError, match="File > Save Project As"):
        execute_plan(_run())
    assert pool.created == []


def test_restore_failure_is_logged_not_raised(world):
    project, pool, src, _ = world
    pool.new_fps = "30"
    project.switch_refused = True  # restoring the starting timeline cannot stick either
    with pytest.raises(ExecuteError, match="fps"):  # the original error still surfaces
        execute_plan(_run())


# --- R-005 ---------------------------------------------------------------------


def test_format_is_written_in_one_call_and_verified():
    tl = Tl()
    out = execute._apply_format(tl, get_format("vertical_short"))
    assert tl.settings_writes == [
        {
            "useCustomSettings": "1",
            "timelineResolutionWidth": "1080",
            "timelineResolutionHeight": "1920",
        }
    ]
    assert out["verified"] is True
    assert out["readback"] == {"width": "1080", "height": "1920"}
    assert "resolution_warning" not in out


def test_format_that_resolve_ignores_is_reported_unverified():
    tl = Tl()
    tl.ignore_settings_writes = True
    tl.settings.update(timelineResolutionWidth="1920", timelineResolutionHeight="1080")
    out = execute._apply_format(tl, get_format("vertical_short"))
    assert out["verified"] is False
    assert "1920" in out["resolution_warning"]
    assert out["requested"] == {"width": 1080, "height": 1920}


def test_unreadable_resolution_is_no_evidence_not_a_pass():
    tl = Tl()
    tl.ignore_settings_writes = True
    out = execute._apply_format(tl, get_format("square"))
    assert out["verified"] is None


# --- v6 secondary pass ----------------------------------------------------------


def test_secondary_pass_with_a_track_that_will_not_add_is_a_warning(world, monkeypatch):
    project, pool, src, _ = world
    monkeypatch.setattr(
        execute,
        "collect_secondary_track_overlaps",
        lambda *a: (
            [
                {
                    "source_item_id": "UID1",
                    "start_frame": 0,
                    "end_frame": 10,
                    "track_index": 3,
                    "media_type": "video",
                    "record_frame": 86400,
                }
            ],
            [],
        ),
    )
    real_create = pool.CreateEmptyTimeline

    def create(name):
        tl = real_create(name)
        tl.add_track_ok = False
        return tl

    pool.CreateEmptyTimeline = create
    full = {
        **_piece(),
        "source_item_name": "n",
        "timeline_start_frame": 0,
        "timeline_end_frame": 48,
    }
    full.update(speed=1.0, speed_ramped=False, reason="")
    out = execute_plan(_run([full], {"preserve_secondary_tracks": True}))
    assert out["appended"] == 2  # the V1+A1 cut stays
    assert out["secondary_layers"]["appended"] == 0
    assert any("did not add a track" in w for w in out["secondary_layers"]["warnings"])
    assert len(pool.appends) == 1
