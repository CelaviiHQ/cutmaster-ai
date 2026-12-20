"""D4: ``cutmaster_speaker_switch``: speaker turns to a new flat timeline, or switch markers.

The planner is pure and tested on synthetic turns; the Resolve side runs against small fakes
(a stack of angles, a media pool, a project) with ``AppendToTimeline`` replaced by a recorder.
No media of anyone's is used: the level suggestion reads WAVs generated here.
"""

from __future__ import annotations

import json
import math
import shutil
import struct
import wave
from unittest.mock import MagicMock

import pytest

from cutmaster_ai.cutmaster.analysis import speaker_turns as ST
from cutmaster_ai.cutmaster.core import state
from cutmaster_ai.errors import InvalidAddress
from cutmaster_ai.utils import model_backend
from cutmaster_ai.workflows import speaker_switch as ss

T = lambda a, b, s: {"start_s": a, "end_s": b, "speaker": s}  # noqa: E731

# --- the planner ------------------------------------------------------------------------------


def _plan(turns, **kw):
    kw.setdefault("total_s", 30.0)
    return ST.plan_switches(turns, {"S1": 1, "S2": 2}, **kw)


def _tiles(shots, total):
    assert shots[0]["start_s"] == 0.0 and shots[-1]["end_s"] == total
    for a, b in zip(shots, shots[1:], strict=False):
        assert a["end_s"] == b["start_s"]


def test_alternation_cuts_lead_before_the_new_speaker_on_the_right_tracks():
    shots = _plan([T(0.5, 10, "S1"), T(10.5, 20, "S2"), T(20.5, 29, "S1")], wide=3)
    assert [(s["track"], s["speaker"]) for s in shots] == [
        (3, None),
        (1, "S1"),
        (2, "S2"),
        (1, "S1"),
        (3, None),
    ]
    assert shots[2]["start_s"] == pytest.approx(10.3)  # 0.2 s before S2's first word
    assert shots[3]["start_s"] == pytest.approx(20.3)
    _tiles(shots, 30.0)


def test_the_cut_never_goes_before_the_previous_turn_ended():
    shots = _plan([T(0, 10, "S1"), T(10.1, 20, "S2")], wide=3)
    assert shots[1]["end_s"] == pytest.approx(10.0)  # lead would be 9.9: clamped to the turn end


def test_an_interjection_is_held_on_the_current_angle():
    shots = _plan([T(0, 8, "S1"), T(8.2, 8.9, "S2"), T(9.0, 20, "S1")])
    assert [(s["track"]) for s in shots] == [1]
    assert "interjection held" in shots[0]["reason"]


def test_overlap_goes_to_the_wide_for_the_overlap_only():
    shots = _plan([T(0, 10, "S1"), T(8, 20, "S2")], wide=3, total_s=22.0)
    over = [s for s in shots if s["reason"] == "overlap"]
    assert len(over) == 1 and over[0]["track"] == 3
    assert (over[0]["start_s"], over[0]["end_s"]) == (8.0, 10.0)
    assert [s["track"] for s in shots if s["speaker"]] == [1, 2]


def test_overlap_without_a_wide_holds_the_current_angle():
    shots = _plan([T(0, 10, "S1"), T(8, 20, "S2")], total_s=22.0)
    assert [(s["track"], round(s["start_s"], 1)) for s in shots] == [(1, 0.0), (2, 10.0)]


def test_a_long_silence_goes_to_the_wide_and_a_short_one_does_not():
    long_gap = _plan([T(0, 6, "S1"), T(12, 18, "S2")], wide=3, total_s=20.0)
    assert any(s["reason"] == "silence" and s["track"] == 3 for s in long_gap)
    short_gap = _plan([T(0, 6, "S1"), T(8, 18, "S2")], wide=3, total_s=20.0)
    assert not any(s["reason"] == "silence" for s in short_gap)


def test_first_and_last_min_shot_are_wide_when_given_and_held_when_not():
    turns = [T(0.5, 12, "S1"), T(12.5, 27, "S2")]
    shots = _plan(turns, wide=3, min_shot_s=2.0)
    assert (shots[0]["track"], shots[0]["end_s"]) == (3, 2.0)
    assert (shots[-1]["track"], shots[-1]["start_s"]) == (3, 28.0)
    held = _plan(turns)
    assert (held[0]["track"], held[-1]["track"]) == (1, 2)
    _tiles(held, 30.0)


def test_a_shot_under_min_shot_joins_its_longer_neighbour():
    # S2 speaks 1.8 s (over the interjection limit, under the min shot of 3 s)
    shots = _plan(
        [T(0, 10, "S1"), T(10.5, 12.3, "S2"), T(12.5, 25, "S1")],
        min_shot_s=3.0,
        interject_s=1.0,
    )
    assert all(s["end_s"] - s["start_s"] >= 3.0 - 1e-6 for s in shots)
    assert [s["track"] for s in shots] == [1]
    _tiles(shots, 30.0)


def test_a_speaker_without_an_angle_holds():
    shots = ST.plan_switches(
        [T(0, 8, "S1"), T(8.5, 16, "S3"), T(16.5, 25, "S2")], {"S1": 1, "S2": 2}, total_s=26.0
    )
    assert [s["track"] for s in shots] == [1, 2]
    assert "S3 has no angle" in shots[0]["reason"]


def test_turns_merge_inside_a_gap_and_a_doubtful_word_takes_its_neighbours_speaker():
    def w(t, sp, conf=None):
        row = {"word": "x", "speaker_id": sp, "start_time": t, "end_time": t + 0.25}
        if conf is not None:
            row["speaker_confidence"] = conf
        return row

    words = [w(0, "S1"), w(0.5, "S1"), w(1.0, "S2", 0.3), w(1.5, "S1"), w(5.0, "S2"), w(5.5, "S2")]
    turns = ST.turns_from_words(words)
    assert [(t["speaker"], round(t["start_s"], 1)) for t in turns] == [("S1", 0.0), ("S2", 5.0)]
    assert turns[0]["end_s"] == pytest.approx(1.75)


def test_without_confidence_a_one_word_label_flip_is_a_turn():
    words = [
        {"word": "x", "speaker_id": s, "start_time": t, "end_time": t + 0.2}
        for t, s in ((0, "S1"), (0.3, "S2"), (0.6, "S1"))
    ]
    assert [t["speaker"] for t in ST.turns_from_words(words)] == ["S1", "S2", "S1"]


@pytest.mark.parametrize("fps", [23.976, 24.0, 29.97, 25.0])
def test_quantised_shots_tile_the_frames_with_no_gap_or_overlap(fps):
    total = int(round(30.0 * fps))
    shots = _plan(
        [T(0.5, 10, "S1"), T(10.5, 20, "S2"), T(20.5, 29, "S1")], wide=3, total_s=total / fps
    )
    q = ST.quantise_shots(shots, fps, total)
    assert q[0]["start_frame"] == 0 and q[-1]["end_frame"] == total
    for a, b in zip(q, q[1:], strict=False):
        assert a["end_frame"] == b["start_frame"]
    assert all(s["end_frame"] > s["start_frame"] for s in q)


def test_suggest_angles_picks_the_nearest_camera_and_doubts_a_tie():
    sug = ST.suggest_angles({"S1": {1: -16.0, 2: -28.0}, "S2": {1: -30.0, 2: -19.0}})
    assert sug["angles"] == {"S1": 1, "S2": 2} and sug["doubtful"] == []
    assert sug["margins_db"]["S1"] > 10
    tie = ST.suggest_angles({"S1": {1: -16.0, 2: -16.5}, "S2": {1: -16.2, 2: -16.4}})
    assert set(tie["doubtful"]) == {"S1", "S2"}


def test_a_hotter_camera_does_not_win_everyone():
    """Camera 1 has 10 dB more gain: it reads louder for both speakers, which says nothing about distance."""
    raw = {
        "S1": {1: -10.0, 2: -26.0},  # S1 is nearer camera 1 (6 dB over the gain-matched camera 2)
        "S2": {1: -12.0, 2: -17.0},  # S2 is nearer camera 2, but camera 1's gain still outshouts it
    }
    # the raw argmax would put both on camera 1
    assert {s: max(by, key=by.get) for s, by in raw.items()} == {"S1": 1, "S2": 1}
    sug = ST.suggest_angles(raw)
    assert sug["angles"] == {"S1": 1, "S2": 2}
    assert sug["levels_normalised_db"]["S2"][2] > sug["levels_normalised_db"]["S2"][1]


def test_each_camera_goes_to_one_speaker_only():
    sug = ST.suggest_angles({"S1": {1: -10.0, 2: -30.0}, "S2": {1: -12.0, 2: -30.0}})
    assert sorted(sug["angles"].values()) == [1, 2]
    assert sug["doubtful"]  # the cameras heard them alike: say so


# --- the stack, with fakes --------------------------------------------------------------------

FPS = 24
START = 86400
TOTAL = 720  # 30 s


class Clip:
    def __init__(self, uid, name, path="", fps="24"):
        self.uid, self.name = uid, name
        self.props = {"File Path": path, "FPS": fps}

    def GetUniqueId(self):  # noqa: N802
        return self.uid

    def GetName(self):  # noqa: N802
        return self.name

    def GetClipProperty(self, name=None, *_):  # noqa: N802
        return dict(self.props) if name is None else self.props.get(name)


class Item:
    def __init__(self, start, end, clip, left=0):
        self.start, self.end, self.clip, self.left = start, end, clip, left

    def GetStart(self):  # noqa: N802
        return self.start

    def GetEnd(self):  # noqa: N802
        return self.end

    def GetLeftOffset(self):  # noqa: N802
        return self.left

    GetSourceStartFrame = GetLeftOffset

    def GetMediaPoolItem(self):  # noqa: N802
        return self.clip

    def GetName(self):  # noqa: N802
        return self.clip.name

    def GetUniqueId(self):  # noqa: N802
        return f"item-{self.start}-{self.clip.uid}"

    def GetSpeed(self):  # noqa: N802
        return {"Percentage": 100.0}

    def GetProperty(self, *_):  # noqa: N802
        return None


class Timeline:
    def __init__(self, uid, name, items=None, fps="24", start=START, end=None):
        self.uid, self.name, self.start = uid, name, start
        self.tracks = items or {"video": [[]], "audio": [[]]}
        self.fps = fps
        self.end = end if end is not None else start + TOTAL
        self.markers: dict = {}

    def GetUniqueId(self):  # noqa: N802
        return self.uid

    def GetName(self):  # noqa: N802
        return self.name

    def GetStartFrame(self):  # noqa: N802
        return self.start

    def GetEndFrame(self):  # noqa: N802
        return self.end

    def GetSettings(self):  # noqa: N802
        return {"timelineFrameRate": self.fps}

    def GetTrackCount(self, kind):  # noqa: N802
        return len(self.tracks[kind])

    def GetItemListInTrack(self, kind, index):  # noqa: N802
        return list(self.tracks[kind][index - 1]) if index <= len(self.tracks[kind]) else []

    def GetMarkers(self):  # noqa: N802
        return dict(self.markers)

    def AddMarker(self, frame, color, name, note, duration, custom):  # noqa: N802
        if frame in self.markers:
            return False
        self.markers[frame] = {
            "color": color,
            "name": name,
            "note": note,
            "duration": duration,
            "customData": custom,
        }
        return True


class Folder:
    def __init__(self, name, uid=None):
        self.name, self.uid = name, uid or f"folder-{name}"
        self.subs: list[Folder] = []
        self.clips: list[Clip] = []

    def GetName(self):  # noqa: N802
        return self.name

    def GetUniqueId(self):  # noqa: N802
        return self.uid

    def GetSubFolderList(self):  # noqa: N802
        return list(self.subs)

    def GetClipList(self):  # noqa: N802
        return list(self.clips)


class Pool:
    def __init__(self, project):
        self.root = Folder("Master")
        self.current = self.root
        self.project = project
        self.created: list[str] = []
        self.created_in: list[str] = []

    def GetRootFolder(self):  # noqa: N802
        return self.root

    def GetCurrentFolder(self):  # noqa: N802
        return self.current

    def SetCurrentFolder(self, folder):  # noqa: N802
        self.current = folder
        return True

    def AddSubFolder(self, parent, name):  # noqa: N802
        sub = Folder(name)
        parent.subs.append(sub)
        self.current = sub  # Resolve makes a new bin current (measured on 21.2.1.7)
        return sub

    def CreateEmptyTimeline(self, name):  # noqa: N802
        tl = Timeline(f"tl-new-{len(self.project.timelines)}", name)
        self.project.timelines.append(tl)
        self.project.current = tl
        self.created.append(name)
        self.created_in.append(self.current.name)
        return tl

    def DeleteTimelines(self, timelines):  # noqa: N802
        for t in timelines:
            self.project.timelines.remove(t)
        return True


class Project:
    def __init__(self, timelines):
        self.timelines = list(timelines)
        self.current = self.timelines[0]

    def GetName(self):  # noqa: N802
        return "Proj"

    def GetTimelineCount(self):  # noqa: N802
        return len(self.timelines)

    def GetTimelineByIndex(self, i):  # noqa: N802
        return self.timelines[i - 1]

    def GetCurrentTimeline(self):  # noqa: N802
        return self.current

    def SetCurrentTimeline(self, tl):  # noqa: N802
        self.current = tl
        return True


def _words(turns):
    out = []
    for t in turns:
        x = t["start_s"]
        while x + 0.25 < t["end_s"]:
            out.append(
                {
                    "word": "w",
                    "speaker_id": t["speaker"],
                    "start_time": round(x, 3),
                    "end_time": round(x + 0.25, 3),
                    "speaker_confidence": 0.9,
                }
            )
            x += 0.3
    return out


TURNS = [T(0.5, 10, "S1"), T(10.5, 20, "S2"), T(20.5, 29, "S1")]


class World:
    """A stack: V1 camera A in two items (the second with another source offset), V2 camera B,
    V3 the wide, A1 the programme audio; plus the pool, the project and a recording of appends."""

    def __init__(self, tmp_path, monkeypatch, *, v2_from=0, wide_from=0, words=None):
        monkeypatch.setattr(state, "RUN_ROOT", tmp_path / "runs")
        monkeypatch.setattr(state, "EXTRACT_ROOT", tmp_path / "audio")
        self.cam_a, self.cam_b = Clip("ca", "camA.mov"), Clip("cb", "camB.mov")
        self.wide, self.dlg = Clip("cw", "wide.mov"), Clip("cd", "dialogue.wav")
        s = START
        self.stack = Timeline(
            "tl-stack",
            "Stack",
            {
                "video": [
                    [Item(s, s + 300, self.cam_a, 0), Item(s + 300, s + TOTAL, self.cam_a, 5000)],
                    [Item(s + v2_from, s + TOTAL, self.cam_b, 100 + v2_from)],
                    [Item(s + wide_from, s + TOTAL, self.wide, wide_from)],
                ],
                "audio": [[Item(s, s + TOTAL, self.dlg, 0)]],
            },
        )
        self.project = Project([self.stack])
        self.pool = Pool(self.project)
        user_bin = Folder("My footage")
        self.pool.root.subs.append(user_bin)
        self.pool.current = user_bin
        self.user_bin = user_bin
        self.pool.root.clips = [self.cam_a, self.cam_b, self.wide, self.dlg]
        self.calls = {"append": [], "snapshot": 0}
        monkeypatch.setattr(ss, "_boilerplate", lambda: (self._resolve(), self.project, self.pool))
        monkeypatch.setattr(ss, "snapshot_project", self._snapshot)
        monkeypatch.setattr(ss, "append_subclips_with_ranges", self._append)
        monkeypatch.setattr(ss, "source_fingerprint", self._fingerprint)
        run = state.new_run("Stack", "interview")
        run["transcript"] = words if words is not None else _words(TURNS)
        run["source_timeline_id"] = "tl-stack"
        run["source_fingerprint"] = self._fingerprint(self.stack)
        run["chat"] = {"digest": {"duration_s": TOTAL / FPS}}
        state.save(run)
        self.run_id = run["run_id"]

    def reprepare(self):
        """The stack was edited by the test: the run is as if prepared on it as it now is."""
        run = state.load(self.run_id)
        run["source_fingerprint"] = self._fingerprint(self.stack)
        state.save(run)

    def _resolve(self):
        return type("R", (), {"GetVersionString": lambda self: "21.2.1.7"})()

    def _snapshot(self, resolve, project, label=""):
        self.calls["snapshot"] += 1
        return {"path": f"/snap/{label}.drp", "size_kb": 1.0}

    def _fingerprint(self, tl):
        return json.dumps(
            [[(i.start, i.end, i.left) for i in track] for track in tl.tracks["video"]]
        )

    def _append(self, project, pool, segments, *, timeline, build=None):
        self.calls["append"].append([dict(s) for s in segments])
        clips = {c.uid: c for c in pool.root.clips}
        items = []
        for seg in segments:
            kind = "video" if seg["media_type"] == "video" else "audio"
            tracks = timeline.tracks[kind]
            while len(tracks) < seg["track_index"]:
                tracks.append([])
            start = seg["record_frame"]
            item = Item(
                start,
                start + seg["end_frame"] - seg["start_frame"],
                clips[seg["source_item_id"]],
                seg["start_frame"],
            )
            tracks[seg["track_index"] - 1].append(item)
            items.append(item)
        return {
            "appended": len(items),
            "requested": len(items),
            "short": False,
            "segments": [],
            "errors": [],
            "warnings": [],
            "items": items,
        }


@pytest.fixture
def world(tmp_path, monkeypatch):
    return World(tmp_path, monkeypatch)


def _call(world, **kw):
    kw.setdefault("timeline", "Stack")
    kw.setdefault("run_id", world.run_id)
    kw.setdefault("angles", {"S1": 1, "S2": 2})
    kw.setdefault("wide_track", 3)
    return ss.speaker_switch(**kw)


def test_the_build_is_a_new_timeline_with_video_on_v1_and_one_audio_range(world):
    out = _call(world)
    assert out["timeline"]["name"] == "Stack - speaker cut 1"
    assert out["timeline"]["bin"] == "Master/Cuts"
    assert world.pool.created_in == ["Cuts"]  # filed in the Cuts bin
    assert world.pool.current is world.user_bin  # the user's bin put back
    assert world.calls["snapshot"] == 1
    (segments,) = world.calls["append"]
    video = [s for s in segments if s["media_type"] == "video"]
    audio = [s for s in segments if s["media_type"] == "audio"]
    assert {s["track_index"] for s in video} == {1} and len(audio) == 1
    assert (audio[0]["start_frame"], audio[0]["end_frame"], audio[0]["track_index"]) == (
        0,
        TOTAL,
        1,
    )
    assert audio[0]["source_item_id"] == "cd"
    # no gap and no overlap on V1, from the first to the last frame
    video.sort(key=lambda s: s["record_frame"])
    new_start = world.project.timelines[-1].start
    cursor = new_start
    for s in video:
        assert s["record_frame"] == cursor
        cursor += s["end_frame"] - s["start_frame"]
    assert cursor == new_start + TOTAL
    assert out["readback"] == {
        "planned": 6,
        "placed": 6,
        "matched": 6,
        "mismatches": [],
        "unplanned": 0,
    }
    assert out["source_unchanged"] is True


def test_source_ranges_follow_each_items_own_offset(world):
    out = _call(world)
    (segments,) = world.calls["append"]
    new_start = world.project.timelines[-1].start
    by_rec = {s["record_frame"] - new_start: s for s in segments if s["media_type"] == "video"}
    # the wide opens: frames 0..48 of the wide camera (source offset 0)
    assert (by_rec[0]["source_item_id"], by_rec[0]["start_frame"]) == ("cw", 0)
    # S1's first shot sits in camera A's first item: source = timeline frame
    s1 = by_rec[48]
    assert (s1["source_item_id"], s1["start_frame"]) == ("ca", 48)
    # S2's shot is on camera B, source offset 100
    s2 = next(s for rec, s in by_rec.items() if s["source_item_id"] == "cb" and rec > 200)
    assert s2["start_frame"] == 100 + (s2["record_frame"] - new_start)
    # S1's second shot is in camera A's second item (source offset 5000, item starts at 300)
    s1b = next(s for rec, s in by_rec.items() if s["source_item_id"] == "ca" and rec > 300)
    assert s1b["start_frame"] == 5000 + (s1b["record_frame"] - new_start - 300)
    assert out["shots_count"] == 5


def test_a_shot_crossing_two_items_is_split_with_the_second_items_offset(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, words=_words([T(0.5, 20, "S1"), T(20.5, 29, "S2")]))
    _call(w, wide_track=None)
    (segments,) = w.calls["append"]
    cam_a = sorted(
        (s for s in segments if s["source_item_id"] == "ca"), key=lambda s: s["record_frame"]
    )
    assert len(cam_a) == 2  # one shot, two items
    assert cam_a[0]["end_frame"] == 300 and cam_a[1]["start_frame"] == 5000


def test_dry_run_writes_nothing_and_says_what_it_would_place(world):
    out = _call(world, dry_run=True)
    assert out["dry_run"] is True and out["pieces"] == {"video": 5, "audio": 1}
    assert world.calls["append"] == [] and world.calls["snapshot"] == 0
    assert world.pool.created == [] and len(world.project.timelines) == 1


def test_the_stack_is_not_edited_in_timeline_mode(world):
    before = world._fingerprint(world.stack)
    markers_before = dict(world.stack.markers)
    _call(world)
    assert world._fingerprint(world.stack) == before and world.stack.markers == markers_before


def test_markers_land_on_the_stack_with_colours_and_custom_data(world):
    out = _call(world, output="markers")
    assert out["added"] == 5 and out["verified"] is True
    marks = world.stack.markers
    assert sorted(marks) == [0, 48, 247, 487, 672]
    assert {m["customData"] for m in marks.values()} == {ss.MARKER_TAG}
    assert marks[48]["color"] == "Blue" and marks[48]["name"] == "→ V1 · S1"
    assert marks[247]["color"] == "Green" and marks[247]["name"] == "→ V2 · S2"
    assert marks[0]["color"] == "Yellow" and marks[0]["name"] == "→ V3 · wide"
    assert world.calls["append"] == [] and world.pool.created == []
    again = _call(world, output="markers")  # a second call leaves the frames alone
    assert again["added"] == 0 and len(again["skipped_existing"]) == 5


def test_markers_dry_run_writes_none(world):
    out = _call(world, output="markers", dry_run=True)
    assert out["dry_run"] is True and world.stack.markers == {}


def test_a_gap_on_a_mapped_track_is_refused_naming_the_track_and_time(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, v2_from=360)  # camera B only from 15 s
    with pytest.raises(ss.SwitchRefused) as err:
        _call(w)
    assert err.value.code == "ANGLE_GAP"
    assert "V2" in str(err.value) and "10.29 s" in str(err.value)
    assert w.calls["append"] == [] and w.pool.created == [] and w.calls["snapshot"] == 0


def test_a_build_that_fails_is_deleted_and_the_user_put_back(world, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("AppendToTimeline fell over")

    monkeypatch.setattr(ss, "append_subclips_with_ranges", boom)
    with pytest.raises(RuntimeError):
        _call(world)
    assert len(world.project.timelines) == 1 and world.project.current is world.stack
    assert world.pool.current is world.user_bin


def test_refusals_say_what_to_do(world, monkeypatch):
    with pytest.raises(ss.SwitchRefused) as nolabels:
        _call(world, run_id="")
    assert nolabels.value.code == "NO_SPEAKER_LABELS"
    assert "cutmaster_cut_prepare" in nolabels.value.remediation
    with pytest.raises(ss.SwitchRefused) as one:
        w_words = _words([T(0, 20, "S1")])
        run = state.load(world.run_id)
        run["transcript"] = w_words
        state.save(run)
        _call(world)
    assert one.value.code == "ONE_SPEAKER"
    run["transcript"] = _words(TURNS)
    state.save(run)
    with pytest.raises(ss.SwitchRefused) as unknown:
        _call(world, angles={"S1": 1, "Host": 2})
    assert unknown.value.code == "UNKNOWN_SPEAKER" and "S1, S2" in str(unknown.value)
    with pytest.raises(ss.SwitchRefused) as wide:
        _call(world, angles={"S1": 1, "S2": 3}, wide_track=3)
    assert wide.value.code == "WIDE_IS_AN_ANGLE"
    with pytest.raises(ss.SwitchRefused) as empty:
        _call(world, angles={"S1": 1, "S2": 5})
    assert empty.value.code == "EMPTY_ANGLE_TRACK"
    with pytest.raises(ss.SwitchRefused) as noaudio:
        _call(world, audio_track=4)
    assert noaudio.value.code == "NO_PROGRAMME_AUDIO"


def test_speaker_labels_match_without_regard_to_case(world):
    out = _call(world, angles={"s1": 1, "S2": 2})
    assert out["angles"] == {"S1": 1, "S2": 2}


def test_parameter_checks_and_the_remote_backend():
    with pytest.raises(InvalidAddress):
        ss._check_params(
            output="edl", model="transcript", min_shot_s=2, audio_track=1, wide_track=None
        )
    with pytest.raises(InvalidAddress):
        ss._check_params(output="timeline", model="x", min_shot_s=2, audio_track=1, wide_track=None)
    with pytest.raises(InvalidAddress):
        ss._check_params(
            output="timeline", model="transcript", min_shot_s=0, audio_track=1, wide_track=None
        )
    with pytest.raises(model_backend.BackendUnavailable):
        model_backend.require_backend("replicate")  # what the tool calls first
    reply = ss.cutmaster_speaker_switch(backend="replicate")
    assert "not available yet" in reply and "local" in reply


# --- the source-range maths on a 23.976 timeline ----------------------------------------------


def _mp(uid, fps="24"):
    m = MagicMock()
    m.GetUniqueId.return_value = uid
    m.GetName.return_value = uid
    m.GetClipProperty.side_effect = lambda k=None, *a: {"FPS": fps}.get(k) if k else {"FPS": fps}
    return m


def _item(start, end, mp, left):
    it = MagicMock()
    it.GetStart.return_value, it.GetEnd.return_value = start, end
    it.GetLeftOffset.return_value = it.GetSourceStartFrame.return_value = left
    it.GetMediaPoolItem.return_value = mp
    it.GetSpeed.return_value = {"Percentage": 100.0}
    it.GetName.return_value = mp.GetUniqueId.return_value
    return it


def test_source_ranges_on_a_23_976_timeline_have_no_gap_and_floor_like_resolve():
    fps = 23.976
    tl = MagicMock()
    tl.GetSettings.return_value = {"timelineFrameRate": fps}
    tl.GetStartFrame.return_value = START
    tl.GetItemListInTrack.side_effect = lambda kind, n: [
        _item(START, START + 500, _mp("cam", "24"), 1000),
        _item(START + 500, START + 900, _mp("cam2", "24"), 7),
    ]
    shots = ST.quantise_shots(
        [
            {"start_s": 0.0, "end_s": 12.0, "track": 1, "speaker": "S1", "reason": ""},
            {"start_s": 12.0, "end_s": 30.0, "track": 1, "speaker": "S2", "reason": ""},
        ],
        fps,
        int(round(30 * fps)),
    )
    # tracks 1 for both: they would fuse; use two tracks so there are two shots
    shots[0]["track"], shots = 1, shots
    pieces, _ = ss._video_pieces(ss._StackView(tl), shots, fps, START)
    assert sum(p["frames"] for p in pieces) == shots[-1]["end_frame"]
    pieces.sort(key=lambda p: p["offset"])
    for a, b in zip(pieces, pieces[1:], strict=False):
        assert a["offset"] + a["frames"] == b["offset"]
    # at 24 fps media on a 23.976 timeline the source range is sized so the floored duration fits
    p = pieces[0]
    assert p["start_frame"] == 1000 and p["end_frame"] - p["start_frame"] >= p["frames"]


# --- suggesting the mapping from each camera's own audio ---------------------------------------


def _tone_wav(path, seconds_by_freq, rate=16000):
    """Mono WAV: tone bursts ``{(start, end): (freq, amplitude)}`` over silence, 30 s long."""
    n = 30 * rate
    data = [0.0] * n
    for (a, b), (freq, amp) in seconds_by_freq.items():
        for i in range(int(a * rate), int(b * rate)):
            data[i] += amp * math.sin(2 * math.pi * freq * i / rate)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"".join(struct.pack("<h", int(max(-32768, min(32767, v)))) for v in data))


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is needed to decode the cameras")
def test_the_suggestion_picks_the_camera_that_hears_each_speaker_louder(
    world, tmp_path
):  # each camera hears both voices, its own speaker 12 dB louder
    loud, quiet = 8000.0, 8000.0 / 4  # 12 dB apart
    s1 = {(0.5, 10): (220.0, 1.0), (20.5, 29): (220.0, 1.0)}
    s2 = {(10.5, 20): (330.0, 1.0)}

    def cam(path, near_first):
        spec = {}
        for window, (f, _) in s1.items():
            spec[window] = (f, loud if near_first else quiet)
        for window, (f, _) in s2.items():
            spec[window] = (f, quiet if near_first else loud)
        _tone_wav(path, spec)
        return str(path)

    s = START
    world.stack.tracks["video"][0] = [
        Item(s, s + TOTAL, world.cam_a, 0)
    ]  # in sync: source = timeline
    world.stack.tracks["video"][1] = [Item(s, s + TOTAL, world.cam_b, 0)]
    world.reprepare()
    world.cam_a.props["File Path"] = cam(tmp_path / "a.wav", True)
    world.cam_b.props["File Path"] = cam(tmp_path / "b.wav", False)
    world.wide.props["File Path"] = cam(tmp_path / "w.wav", True)
    out = _call(world, angles=None, wide_track=3)
    assert out["dry_run"] is True and out["suggested_angles"] == {"S1": 1, "S2": 2}
    assert out["margins_db"]["S1"] == pytest.approx(12.0, abs=2.0)
    assert out["doubtful"] == [] and "confirm by looking" in out["next"]
    assert world.calls["append"] == [] and world.stack.markers == {}


def test_a_suggestion_needs_a_stack(world):
    world.stack.tracks["video"] = [world.stack.tracks["video"][0]]
    world.reprepare()
    with pytest.raises(ss.SwitchRefused) as err:
        _call(world, angles=None, wide_track=None)
    assert err.value.code == "NOT_A_STACK"


# --- the run must belong to the stack ----------------------------------------------------------


def _rerun(world, **changes):
    run = state.load(world.run_id)
    run.update(changes)
    state.save(run)


@pytest.mark.parametrize(
    "changes, why",
    [
        ({"source_timeline_id": "tl-other", "timeline_name": "Other"}, "another timeline"),
        ({"source_fingerprint": "something-else"}, "changed since it was prepared"),
        ({"chat": {"digest": {"duration_s": 45.0}}}, "45.00 s of timeline"),
    ],
)
def test_a_run_from_another_timeline_is_refused_unless_overridden(world, changes, why):
    _rerun(world, **changes)
    with pytest.raises(ss.SwitchRefused) as err:
        _call(world)
    assert err.value.code == "RUN_TIMELINE_MISMATCH" and why in str(err.value)
    assert "ignore_run_mismatch" in err.value.remediation
    assert world.calls["append"] == [] and world.pool.created == []
    out = _call(world, ignore_run_mismatch=True, dry_run=True)
    assert any(why in n for n in out["notes"])


def test_words_past_the_end_of_the_stack_are_counted(world):
    late = _words([T(40, 44, "S1")])
    run = state.load(world.run_id)
    run["transcript"] = [*run["transcript"], *late]
    state.save(run)
    with pytest.raises(ss.SwitchRefused, match="words fall after the end"):
        _call(world)
    out = _call(world, ignore_run_mismatch=True, dry_run=True)
    assert out["words_outside_stack"] == len(late)


# --- snapshot, warning, wide gap, parameters -----------------------------------------------------


def test_markers_take_a_snapshot_first_and_a_dry_run_does_not(world):
    out = _call(world, output="markers")
    assert world.calls["snapshot"] == 1 and out["snapshot_path"].endswith(".drp")
    world.calls["snapshot"] = 0
    _call(world, output="markers", dry_run=True)
    assert world.calls["snapshot"] == 0


def test_a_stack_that_moved_during_the_build_is_a_top_level_warning(world, monkeypatch):
    run = state.load(world.run_id)
    run.pop("source_fingerprint")  # the run check is not what this is about
    state.save(run)
    prints = iter(["before", "after"])
    monkeypatch.setattr(ss, "source_fingerprint", lambda tl: next(prints))
    out = _call(world)
    assert out["source_unchanged"] is False
    assert (
        "CHANGED WHILE THE CUT WAS BUILT" in out["warning"] and out["warnings"][0] == out["warning"]
    )


def test_the_new_timeline_is_left_current(world):
    out = _call(world)
    assert world.project.current.GetName() == out["timeline"]["name"]


def test_a_gap_in_the_wide_on_the_opening_holds_the_speaker_instead(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, wide_from=200)  # the wide only exists from 8.3 s
    out = _call(w, wide_track=3)
    assert any("the wide has no media there" in x for x in out["warnings"])
    assert out["shots"][0][2] == 1 and "unavailable: held" in out["shots"][0][4]
    (segments,) = w.calls["append"]
    assert not any(
        s["source_item_id"] == "cw" and s["record_frame"] - START < 200 for s in segments
    )


def test_markers_over_a_wide_gap_hold_the_speaker_and_warn(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch, wide_from=200)
    out = _call(w, output="markers", wide_track=3)
    assert any("the wide has no media there" in x for x in out["warnings"])
    assert out["shots"][0][2] == 1
    assert w.stack.markers[0]["name"] == "→ V1 · S1"


def test_a_markers_rerun_that_adds_nothing_takes_no_snapshot(world):
    _call(world, output="markers")
    world.calls["snapshot"] = 0
    again = _call(world, output="markers")
    assert again["added"] == 0 and again["snapshot_path"] is None
    assert len(again["skipped_existing"]) == 5 and world.calls["snapshot"] == 0


def test_a_gap_in_the_wide_in_the_middle_is_still_refused(tmp_path, monkeypatch):
    w = World(
        tmp_path,
        monkeypatch,
        wide_from=0,
        words=_words([T(0.5, 8, "S1"), T(8.5, 11, "S2"), T(18, 25, "S1")]),
    )
    w.stack.tracks["video"][2] = [
        Item(START, START + 100, w.wide, 0),
        Item(START + 500, START + TOTAL, w.wide, 500),
    ]
    w.reprepare()
    with pytest.raises(ss.SwitchRefused) as err:
        _call(w, wide_track=3)
    assert err.value.code == "ANGLE_GAP" and "V3" in str(err.value)


def test_min_shot_s_must_be_finite():
    for bad in (float("inf"), float("nan"), -1, 0):
        with pytest.raises(InvalidAddress):
            ss._check_params(
                output="timeline",
                model="transcript",
                min_shot_s=bad,
                audio_track=1,
                wide_track=None,
            )


# --- the planner: fast exchanges, overlaps, doubtful labels -----------------------------------------


def _exchange():
    return [T(1 + i * 1.6, 1 + i * 1.6 + 1.5, "S1" if i % 2 == 0 else "S2") for i in range(10)]


def test_a_rapid_exchange_goes_to_the_wide_and_says_so():
    shots = _plan(_exchange(), wide=3, total_s=20.0)
    assert [s["track"] for s in shots] == [3]
    assert "rapid exchange S1/S2" in shots[0]["reason"]


def test_a_rapid_exchange_without_a_wide_alternates_no_faster_than_min_shot():
    shots = _plan(_exchange(), total_s=20.0)
    assert {s["track"] for s in shots} == {1, 2}  # not one speaker for the whole exchange
    assert all(s["end_s"] - s["start_s"] >= 2.0 - 1e-6 for s in shots)
    assert any("rapid exchange" in s["reason"] for s in shots)
    _tiles(shots, 20.0)


def test_reported_overlaps_go_to_the_wide_and_short_ones_do_not():
    turns = [T(0, 10, "S1"), T(10.2, 20, "S2")]  # exclusive turns: no overlap in them
    shots = _plan(turns, wide=3, total_s=22.0, overlaps=[(5.0, 7.5), (15.0, 15.2)])
    over = [s for s in shots if s["reason"] == "overlap"]
    assert [(s["start_s"], s["end_s"]) for s in over] == [(5.0, 7.5)]  # 0.2 s is under overlap_s
    assert [s["track"] for s in shots].count(1) == 2  # S1 before and after the cross-talk
    _tiles(shots, 22.0)
    assert not any(
        s["reason"] == "overlap" for s in _plan(turns, total_s=22.0, overlaps=[(5.0, 7.5)])
    )


def test_overlaps_from_words_finds_only_what_the_word_timings_show():
    def w(a, b, s):
        return {"word": "x", "speaker_id": s, "start_time": a, "end_time": b}

    words = [w(0, 1, "S1"), w(0.5, 1.5, "S2"), w(2, 3, "S1"), w(3, 4, "S2")]
    assert ST.overlaps_from_words(words) == [(0.5, 1.0)]
    assert ST.overlaps_from_words([w(0, 1, "S1"), w(2, 3, "S2")]) == []


def test_a_doubtful_word_changes_speaker_only_when_both_original_neighbours_agree():
    def w(t, sp, conf=None):
        row = {"word": "x", "speaker_id": sp, "start_time": t, "end_time": t + 0.2}
        if conf is not None:
            row["speaker_confidence"] = conf
        return row

    # S1 S2? S1: both neighbours agree -> one turn
    one = ST.turns_from_words([w(0, "S1"), w(0.3, "S2", 0.2), w(0.6, "S1")])
    assert [t["speaker"] for t in one] == ["S1"]
    # a run of doubtful words: the label must not spread from a relabelled neighbour
    run = ST.turns_from_words([w(0, "S1"), w(0.3, "S2", 0.2), w(0.6, "S2", 0.2), w(0.9, "S1")])
    assert [t["speaker"] for t in run] == ["S1", "S2", "S1"]
    # a doubtful word at a real change keeps its own label
    edge = ST.turns_from_words([w(0, "S1"), w(0.3, "S1"), w(0.6, "S2", 0.2), w(0.9, "S2")])
    assert [t["speaker"] for t in edge] == ["S1", "S2"]


def _mixed_exchange():
    t, turns = 1.0, []
    for i, d in enumerate(
        [1.0, 1.8, 1.1, 1.5, 1.9, 1.2]
    ):  # some under the 1.2 s interjection limit
        turns.append(T(t, t + d, "S1" if i % 2 == 0 else "S2"))
        t += d + 0.2
    return turns


def test_turns_of_one_to_two_seconds_in_an_exchange_are_not_swallowed_as_interjections():
    shots = _plan(_mixed_exchange(), wide=3, total_s=14.0)
    assert shots[0]["track"] == 3 and "rapid exchange" in shots[0]["reason"]
    assert "interjection" not in " ".join(s["reason"] for s in shots)
    _tiles(shots, 14.0)


def test_without_a_wide_the_exchange_really_alternates_at_min_shot():
    shots = _plan(_mixed_exchange(), total_s=14.0)
    assert {s["track"] for s in shots} == {1, 2}  # not one speaker for the whole exchange
    assert [s["track"] for s in shots][:3] == [1, 2, 1]
    assert all(s["end_s"] - s["start_s"] >= 2.0 - 1e-6 for s in shots)
    assert any("rapid exchange S1/S2" in s["reason"] for s in shots)


def test_a_lone_short_turn_between_long_ones_is_still_an_interjection():
    shots = _plan([T(0, 8, "S1"), T(8.2, 9.0, "S2"), T(9.2, 16, "S1")], total_s=17.0)
    assert [s["track"] for s in shots] == [1] and "interjection held" in shots[0]["reason"]


def test_the_reason_says_when_a_short_shot_was_merged():
    shots = _plan(
        [T(0, 10, "S1"), T(10.5, 12.3, "S2"), T(12.5, 25, "S1")], min_shot_s=3.0, interject_s=1.0
    )
    assert [s["track"] for s in shots] == [1]
    assert "merged a 2.0 s S2 shot (under min_shot_s 3)" in shots[0]["reason"]
