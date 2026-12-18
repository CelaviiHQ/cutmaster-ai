"""Cutaway proposals for a built chat cut: the pure mapping and the tool with Resolve and the index faked."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from tests.cutmaster._chat_fakes import FPS, make_words
from tests.resolve_fakes import FakeProject, FakeTimeline

from cutmaster_ai.cutmaster.chat import broll, tools
from cutmaster_ai.errors import InvalidAddress

WORDS = make_words()


def piece(start_s, end_s, rec_start, rec_end):
    return {"start_s": start_s, "end_s": end_s, "rec_start": rec_start, "rec_end": rec_end}


# Two pieces appended in order: source 3.0..6.0 s then 0.0..2.0 s (a cold open swapped in).
PIECES = [piece(3.0, 6.0, 0, 72), piece(0.0, 2.0, 72, 120)]


def test_pieces_join_the_build_with_the_items_read_from_the_timeline():
    resolved = [
        {"start_s": 3.0, "end_s": 6.0, "source_in_frame": 90, "source_out_frame": 180},  # 30 fps
        {"start_s": 0.0, "end_s": 2.0, "source_in_frame": 0, "source_out_frame": 48},
    ]
    # Resolve placed 72 and 48 frames on the 24 fps timeline, not 90 and 48 (the assembly trap).
    got = broll.pieces_from(resolved, [(0, 72), (72, 120)])
    assert got == PIECES
    with pytest.raises(ValueError, match="V1 holds 1"):
        broll.pieces_from(resolved, [(0, 72)])


def test_mixed_rate_piece_maps_by_time_inside_the_placed_item():
    # 30 fps source piece 3 s long placed as 72 frames at 24 fps: 1 s in is frame 24, not 30.
    plays = broll.placements(PIECES, 4.0, 5.0, FPS)
    assert plays == [{"record_frame": 24, "duration_frames": 24, "note": None}]


def test_placements_follow_the_append_order_not_the_source_order():
    plays = broll.placements(PIECES, 0.5, 1.5, FPS)
    assert plays[0]["record_frame"] == 72 + 12 and plays[0]["duration_frames"] == 24


def test_a_start_half_a_frame_before_the_piece_snaps_to_its_edge():
    # resolve_segments rounds a piece start up to half a frame later than the word.
    pieces = [piece(10.04, 20.0, 0, 239)]
    plays = broll.placements(pieces, 10.03, 12.0, FPS)
    assert plays and plays[0]["record_frame"] == 0
    assert broll.placements(pieces, 9.9, 12.0, FPS) == []  # more than a frame before: not kept


def test_a_stretch_across_a_dropped_filler_spans_the_adjacent_pieces():
    # 0..5 s and 5.4..10 s kept, the filler at 5.0..5.4 dropped; appended back to back.
    pieces = [piece(0.0, 5.0, 0, 120), piece(5.4, 10.0, 120, 230)]
    plays = broll.placements(pieces, 4.0, 7.0, FPS)
    assert len(plays) == 1
    p = plays[0]
    assert p["record_frame"] == 96 and p["duration_frames"] == (120 + round(1.6 / 4.6 * 110)) - 96
    assert "drops a stretch inside" in p["note"]


def test_a_stretch_past_the_kept_material_is_cut_there_and_says_so():
    plays = broll.placements(PIECES, 5.0, 9.0, FPS)
    assert plays[0]["record_frame"] == 48 and plays[0]["duration_frames"] == 24
    assert "stops there" in plays[0]["note"]
    assert broll.placements(PIECES, 2.5, 2.9, FPS) == []


def test_a_repeated_passage_lists_every_place_it_plays():
    # allow_reuse: the same source 0..2 s plays as the cold open and again later.
    pieces = [piece(0.0, 2.0, 0, 48), piece(3.0, 6.0, 48, 120), piece(0.0, 2.0, 120, 168)]
    plays = broll.placements(pieces, 0.5, 1.5, FPS)
    assert [p["record_frame"] for p in plays] == [12, 132]
    rows = broll.request_rows([{"words": [0, 2], "query": "a shop"}], WORDS, pieces, FPS)
    assert rows[0]["record_frame"] == 0 and len(rows[0]["also_plays_at"]) == 1


def test_request_rows_validate_shape_and_carry_the_text():
    rows = broll.request_rows(
        [
            {"words": [0, 3], "query": "a shop front"},
            {"words": [3, 0], "query": "x"},
            {"query": "no words"},
            "junk",
        ],
        WORDS,
        [piece(0.0, 60.0, 0, 1440)],
        FPS,
    )
    assert rows[0]["text"].startswith("So tell me about") and rows[0]["record_frame"] == 0
    assert rows[0]["duration_frames"] == round(
        (WORDS[3]["end_time"] - WORDS[0]["start_time"]) * FPS
    )
    assert (
        "within" in rows[1]["error"]
        and "within" in rows[2]["error"]
        and "request" in rows[3]["error"]
    )


def test_candidates_are_scaled_to_the_clips_rate_and_fit_inside_it():
    facts = {"c30": {"fps": 30.0, "frames": 300}, "short": {"fps": 24.0, "frames": 30}}
    hit = {"unique_id": "c30", "frame": 100, "frame_time": 3.33, "score": 0.02, "cosine": 0.1}
    [c] = broll.candidate_rows([hit], duration_frames=48, tl_fps=24.0, clip_facts=facts)
    assert (c["start_frame"], c["end_frame"], c["clip_fps"], c["score"]) == (100, 160, 30.0, 0.02)
    # Near the end of the clip: shifted back so the range fits.
    [c] = broll.candidate_rows([{**hit, "frame": 280}], 48, 24.0, facts)
    assert (c["start_frame"], c["end_frame"]) == (240, 300) and "shifted" in c["note"]
    # Shorter than the stretch: flagged, the whole clip offered.
    [c] = broll.candidate_rows([{"unique_id": "short", "frame": 10}], 48, 24.0, facts)
    assert (c["start_frame"], c["end_frame"]) == (0, 30) and c["note"].startswith("too_short")
    # No facts and no frame: fall back to frame_time at the timeline rate, unscaled.
    [c] = broll.candidate_rows([{"unique_id": "x", "frame_time": 2.0}], 10, 24.0, None)
    assert (c["start_frame"], c["end_frame"]) == (48, 58)


def test_proposal_searches_only_the_placeable_rows():
    asked = []

    def search(q, n):
        asked.append((q, n))
        return {"matches": [{"unique_id": "c1", "frame": 10}], "unindexed": 2}

    rows = [
        {"query": "a", "record_frame": 5, "duration_frames": 20},
        {"query": "b", "record_frame": None, "duration_frames": 0, "note": "not in the cut"},
        {"error": "bad"},
    ]
    out = broll.proposal(rows, search, 3, {"name": "t", "id": "tid", "fps": FPS})
    assert asked == [("a", 3)] and out["placeable"] == 1 and out["track_index"] == 2
    assert out["requests"][0]["candidates"][0]["end_frame"] == 30
    assert out["requests"][0]["unindexed"] == 2 and "also_plays_at" in out["place_with"]


# --- the tool, with the run store, Resolve and the index faked ----------------------------


class Item:
    def __init__(self, start, end):
        self._s, self._e = start, end

    def GetStart(self):
        return self._s

    def GetEnd(self):
        return self._e


@pytest.fixture
def built(tmp_path, monkeypatch):
    from cutmaster_ai.cutmaster.core import state

    monkeypatch.setattr(state, "RUN_ROOT", tmp_path / "runs")
    run = state.new_run("Interview", "interview")
    run["transcript"] = [dict(w) for w in WORDS]
    run["chat"] = {
        "digest": {
            "timeline": {"name": "Interview", "id": "tl-src", "fps": FPS, "start_frame": 86400}
        },
        "builds": [
            {"plan_id": "p1", "at": "now", "timeline": "Interview v1", "timeline_id": "tl-new"}
        ],
    }
    run["plan"] = {
        "resolved_segments": [
            {"start_s": 0.0, "end_s": 60.0, "source_in_frame": 0, "source_out_frame": 1440}
        ]
    }
    state.save(run)
    new_tl = FakeTimeline(uid="tl-new", name="Interview v1", start=86400)
    new_tl.tracks["video"] = [[Item(86400, 86400 + 1440)]]
    project = FakeProject([FakeTimeline(uid="tl-src", name="Interview"), new_tl], current=0)
    w = SimpleNamespace(run_id=run["run_id"], project=project, tl=new_tl, searches=[])

    class Clip:
        def __init__(self, uid, name, path):
            self.uid, self.name, self.path = uid, name, path

        def GetName(self):
            return self.name

        def GetUniqueId(self):
            return self.uid

    class MP:
        def GetRootFolder(self):
            return "root"

    from cutmaster_ai import compat
    from cutmaster_ai.tools import media_pool
    from cutmaster_ai.utils import visual_index as vi

    clips = [Clip("c9", "broll.mov", "/m/broll.mov"), Clip("aud", "music.wav", "/m/music.wav")]
    monkeypatch.setattr(tools, "_boilerplate", lambda: (None, project, MP()))
    monkeypatch.setattr(media_pool, "_resolve_bin", lambda mp, b, f, allow_root: "folder:" + b)
    monkeypatch.setattr(media_pool, "_bin_path", lambda mp, folder: "Master/Job")
    monkeypatch.setattr(
        media_pool, "_walk_with_prefix", lambda folder, prefix: [(prefix, c) for c in clips]
    )
    monkeypatch.setattr(
        compat,
        "get_clip_property",
        lambda c: (
            {"Type": "Video", "FPS": "30", "Frames": "300", "File Path": c.path}
            if c.uid == "c9"
            else {"Type": "Audio", "File Path": c.path}
        ),
    )
    monkeypatch.setattr(vi, "active_model", lambda: "siglip-test")
    monkeypatch.setattr(
        vi,
        "lookup",
        lambda path, model: SimpleNamespace(path=path) if path.endswith("broll.mov") else None,
    )
    monkeypatch.setattr(vi, "get_embedder", lambda model: "embedder")

    def search_entries(query, entries, embedder):
        w.searches.append(query)
        return [
            {
                "path": e.path,
                "score": 0.03,
                "cosine": 0.2,
                "frame_time": 4.0,
                "frame": 120,
                "frame_path": "/x.jpg",
                "caption": None,
            }
            for e in entries
        ]

    monkeypatch.setattr(vi, "search_entries", search_entries)
    return w


def test_tool_reads_the_built_timeline_gathers_once_and_ranks_per_request(built):
    out = json.loads(
        tools.cutmaster_cut_broll(
            built.run_id,
            [
                {"words": [9, 20], "query": "a tiny shop on a corner"},
                {"words": [30, 40], "query": "a red door"},
            ],
            bin_path="Master/Job",
            limit=20,
        )
    )
    assert out["timeline"] == {"name": "Interview v1", "id": "tl-new", "fps": FPS, "plan_id": "p1"}
    assert out["model"] == "siglip-test" and out["indexed"] == 1 and out["placeable"] == 2
    assert built.searches == ["a tiny shop on a corner", "a red door"]  # one rank per request
    row = out["requests"][0]
    assert row["record_frame"] == round(WORDS[9]["start_time"] * FPS)
    cand = row["candidates"][0]
    # 30 fps clip on a 24 fps timeline: the stretch needs 1.25x its frames of the clip.
    assert cand["end_frame"] - cand["start_frame"] == -(-row["duration_frames"] * 30 // 24)
    assert cand["clip_fps"] == 30.0 and cand["score"] == 0.03 and row["unindexed"] == 0


def test_tool_refuses_an_edited_or_missing_built_timeline(built):
    built.tl.tracks["video"] = [[Item(86400, 86500), Item(86500, 86600)]]
    with pytest.raises(tools.CutRefused) as exc:
        tools.broll_proposals(built.run_id, [{"words": [0, 1], "query": "x"}])
    assert exc.value.code == "TIMELINE_CHANGED" and "V1 holds 2" in str(exc.value)
    built.project.timelines = [t for t in built.project.timelines if t.GetUniqueId() != "tl-new"]
    with pytest.raises(tools.CutRefused) as exc:
        tools.broll_proposals(built.run_id, [{"words": [0, 1], "query": "x"}])
    assert exc.value.code == "TIMELINE_CHANGED"


def test_tool_refuses_a_trimmed_item_even_when_the_count_matches(built):
    from cutmaster_ai.cutmaster.core import state

    run = state.load(built.run_id)
    run["chat"]["builds"][-1]["placed"] = [[0, 1440]]
    state.save(run)
    built.tl.tracks["video"] = [[Item(86400, 86400 + 1428)]]  # the end trimmed by 12 frames
    with pytest.raises(tools.CutRefused) as exc:
        tools.broll_proposals(built.run_id, [{"words": [0, 1], "query": "x"}])
    assert exc.value.code == "TIMELINE_CHANGED" and "[0, 1428]" in str(exc.value)
    built.tl.tracks["video"] = [[Item(86400, 86400 + 1440)]]
    assert tools.broll_proposals(built.run_id, [{"words": [0, 1], "query": "x"}])["placeable"] == 1


def test_tool_refuses_without_a_build_and_bad_requests(built):
    from cutmaster_ai.cutmaster.core import state

    with pytest.raises(InvalidAddress, match="requests"):
        tools.broll_proposals(built.run_id, [])
    with pytest.raises(InvalidAddress, match="JSON"):
        tools.broll_proposals(built.run_id, "{not json")
    run = state.load(built.run_id)
    run["chat"]["builds"] = []
    state.save(run)
    with pytest.raises(tools.CutRefused) as exc:
        tools.broll_proposals(built.run_id, [{"words": [0, 1], "query": "x"}])
    assert exc.value.code == "NOT_BUILT"


def test_the_tool_is_registered_read_only():
    from cutmaster_ai.safety.classes import classify

    assert classify("cutmaster_cut_broll").cls == "read"
