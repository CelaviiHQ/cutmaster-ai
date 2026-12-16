"""L8-E-004: dialogue audio that is not linked to the picked video."""

from __future__ import annotations

import pytest
from tests.cutmaster._l8_fakes import PlacedItem, PlacingPool, Project, Tl, clip
from tests.resolve_fakes import FakeItem

from cutmaster_ai.cutmaster.core import execute
from cutmaster_ai.cutmaster.core.execute import execute_plan

START = 86400


class Resolve:
    def GetVersionString(self):
        return "21.2.1.7"


def _piece(uid, src_in, src_out, tl_start, tl_end):
    return {
        "source_item_id": uid,
        "source_item_name": uid,
        "source_in_frame": src_in,
        "source_out_frame": src_out,
        "start_s": (tl_start - START) / 24,
        "end_s": (tl_end - START) / 24,
        "timeline_start_frame": tl_start,
        "timeline_end_frame": tl_end,
        "speed": 1.0,
        "speed_ramped": False,
        "reason": "",
    }


def _world(monkeypatch, *, vid_has_audio, dialogue_media="WAV", audio_track=1, settings=None):
    vid = clip("VID", **({} if vid_has_audio else {"Audio Ch": "0"}), Frames="1000")
    wav = clip("WAV", Frames="5000")
    src = Tl(uid="src", name="Src", start=START)
    src.tracks["video"] = [
        [
            PlacedItem("sv1", vid, START, START + 48, source_in=0),
            PlacedItem("sv2", vid, START + 48, START + 96, source_in=200),
        ]
    ]
    dialogue = wav if dialogue_media == "WAV" else vid
    src.tracks["audio"] = [
        [
            PlacedItem("sa1", dialogue, START, START + 96, source_in=500, track=("audio", 1)),
        ]
    ]
    if audio_track == 2:
        src.tracks["audio"] = [[], src.tracks["audio"][0]]
    project = Project([src])
    pool = PlacingPool(project, [vid, wav])
    monkeypatch.setattr(execute, "_boilerplate", lambda: (Resolve(), project, pool))
    monkeypatch.setattr(
        execute,
        "snapshot_project",
        lambda *a, **kw: {"path": "/tmp/x.drp", "size_kb": 1.0, "project": "P", "label": "l"},
    )
    run = {
        "run_id": "abcdef012345",
        "timeline_name": "Src",
        "audio_track": audio_track,
        "plan": {
            "resolved_segments": [
                _piece("VID", 0, 48, START, START + 48),
                _piece("VID", 200, 248, START + 48, START + 96),
            ],
            "markers": {"markers": []},
            "user_settings": settings or {},
        },
    }
    return run, project, pool, src


def _audio_rows(pool):
    new = pool.created[0]
    return [
        (i + 1, it.GetStart(), it.GetEnd(), it.GetMediaPoolItem().GetUniqueId())
        for i, track in enumerate(new.tracks["audio"])
        for it in track
    ]


def test_dual_system_sound_is_mirrored_one_segment_per_piece(monkeypatch):
    run, project, pool, src = _world(monkeypatch, vid_has_audio=False)
    out = execute_plan(run)
    assert out["accounting"]["audio_mirrored"] == 2  # one audio-only segment per piece
    # the source A1 item spans both pieces, so each piece gets its own window of it
    rows = _audio_rows(pool)
    assert sorted((r[1], r[2], r[3]) for r in rows) == [
        (START, START + 48, "WAV"),
        (START + 48, START + 96, "WAV"),
    ]
    assert {r[0] for r in rows} == {1}  # the picture has no audio of its own: A1 is free
    mirror_rows = pool.appends[1][1]
    assert [(r["startFrame"], r["endFrame"], r["mediaType"]) for r in mirror_rows] == [
        (500, 548, 2),
        (548, 596, 2),
    ]
    assert [r["recordFrame"] for r in mirror_rows] == [START, START + 48]
    assert out["accounting"]["verified"] is True  # the planned audio is accounted for


def test_linked_audio_footage_mirrors_nothing(monkeypatch):
    run, project, pool, src = _world(monkeypatch, vid_has_audio=True, dialogue_media="VID")
    out = execute_plan(run)
    assert out["accounting"]["audio_mirrored"] == 0
    assert len(pool.appends) == 1  # only the main append
    assert out["accounting"]["verified"] is True


def test_camera_scratch_audio_keeps_a1_and_the_dialogue_goes_above(monkeypatch):
    run, project, pool, src = _world(monkeypatch, vid_has_audio=True)  # WAV is the dialogue
    out = execute_plan(run)
    assert out["accounting"]["audio_mirrored"] == 2
    tracks = {r[0] for r in _audio_rows(pool) if r[3] == "WAV"}
    assert tracks == {2}
    assert pool.created[0].GetTrackCount("audio") == 2
    assert out["accounting"]["tracks"]["audio"]["by_track"]["2"]["placed"] == 2


def test_a_dropped_linked_audio_is_mirrored_too(monkeypatch):
    # dialogue is the picture's own audio, but Resolve dropped the linked audio on piece 2
    run, project, pool, src = _world(monkeypatch, vid_has_audio=True, dialogue_media="VID")
    pool.drop_placements = {(1, "audio")}
    out = execute_plan(run)
    assert out["accounting"]["audio_mirrored"] == 1
    assert [r[3] for r in _audio_rows(pool)] == ["VID", "VID"]


def test_secondary_pass_carries_a_dialogue_track_above_a1_so_nothing_is_mirrored(monkeypatch):
    run, project, pool, src = _world(
        monkeypatch,
        vid_has_audio=False,
        audio_track=2,
        settings={"preserve_secondary_tracks": True},
    )
    out = execute_plan(run)
    assert out["accounting"]["audio_mirrored"] == 0
    assert out["secondary_layers"]["appended"] >= 1  # the v6 pass has it


def test_secondary_on_reserves_the_source_tracks_for_the_layers(monkeypatch):
    run, project, pool, src = _world(
        monkeypatch, vid_has_audio=False, settings={"preserve_secondary_tracks": True}
    )
    src.tracks["audio"].append(
        [PlacedItem("music", clip("MUS"), START, START + 96, 0, track=("audio", 2))]
    )
    out = execute_plan(run)
    # A2 is the music's track on the new timeline; the dialogue must not sit there
    assert out["accounting"]["audio_mirrored"] == 2
    wav_tracks = {r[0] for r in _audio_rows(pool) if r[3] == "WAV"}
    assert wav_tracks == {3}


def test_a_run_that_did_not_record_the_dialogue_track_is_left_alone(monkeypatch):
    run, project, pool, src = _world(monkeypatch, vid_has_audio=False)
    del run["audio_track"]
    out = execute_plan(run)
    assert out["accounting"]["audio_mirrored"] == 0 and len(pool.appends) == 1


def test_an_audio_cross_fade_on_the_dialogue_track_is_not_dialogue(monkeypatch):
    run, project, pool, src = _world(monkeypatch, vid_has_audio=False)
    fade = FakeItem("xf", name="", start=START + 40, end=START + 56, pool=False)
    src.tracks["audio"][0].append(fade)
    out = execute_plan(run)  # would raise on a None media pool item if it were a candidate
    assert out["accounting"]["audio_mirrored"] == 2
    assert not any("no media pool item" in w for w in out["accounting"]["warnings"])


def test_unplaced_pieces_are_not_mirrored(monkeypatch):
    run, project, pool, src = _world(monkeypatch, vid_has_audio=False)
    pool.drop_placements = {1}  # second piece's picture is dropped; no linked audio exists
    out = execute_plan(run)
    assert out["accounting"]["verified"] is False
    rows = _audio_rows(pool)
    assert [(r[1], r[2]) for r in rows] == [(START, START + 48)]  # only the placed piece's window


@pytest.mark.parametrize("speed", [2.0])
def test_a_speed_changed_dialogue_item_is_skipped_with_a_warning(monkeypatch, speed):
    run, project, pool, src = _world(monkeypatch, vid_has_audio=False)
    src.tracks["audio"][0][0].GetSpeed = lambda: {"Percentage": 200.0}
    out = execute_plan(run)
    assert out["accounting"]["audio_mirrored"] == 0
    assert any("speed-changed" in w for w in out["accounting"]["warnings"])
