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


# --- #5: gate release, description and shot, reused clips, mixed indexes -------------------


def test_the_gate_is_let_go_while_the_index_ranks_and_held_for_the_timeline_reads(
    built, monkeypatch, tmp_path
):
    from cutmaster_ai import resolve_gate
    from cutmaster_ai.utils import visual_index as vi

    monkeypatch.setenv("CUTMASTER_GATE", "1")  # the tool's own hold is on, as in the server
    monkeypatch.setenv("CUTMASTER_GATE_LOCK", str(tmp_path / "gate.lock"))
    depths = {"v1": [], "embedder": [], "search": []}
    real_items, real_search, real_embedder = (
        tools._placed_video_items,
        vi.search_entries,
        vi.get_embedder,
    )
    monkeypatch.setattr(
        tools,
        "_placed_video_items",
        lambda tl: (depths["v1"].append(resolve_gate._depth), real_items(tl))[1],
    )
    monkeypatch.setattr(
        vi,
        "get_embedder",
        lambda m: (depths["embedder"].append(resolve_gate._depth), real_embedder(m))[1],
    )
    monkeypatch.setattr(
        vi,
        "search_entries",
        lambda q, e, emb: (depths["search"].append(resolve_gate._depth), real_search(q, e, emb))[1],
    )
    after = []
    with resolve_gate.hold("caller"):  # a caller that already holds it: depth 1 before the tool
        out = json.loads(
            tools.cutmaster_cut_broll(
                built.run_id,
                [
                    {"words": [9, 20], "query": "a tiny shop"},
                    {"words": [30, 40], "query": "a door"},
                ],
                bin_path="Master/Job",
            )
        )
        after.append(resolve_gate._depth)
    assert out["placeable"] == 2
    assert depths["embedder"] == [0] and depths["search"] == [0, 0]  # model work: gate open
    assert len(depths["v1"]) == 2 and all(d >= 2 for d in depths["v1"])  # the two V1 reads: held
    assert after == [1] and resolve_gate._depth == 0  # taken again afterwards, then given back


def test_v1_is_read_again_after_the_gate_comes_back(built, monkeypatch):
    from cutmaster_ai.utils import visual_index as vi

    real_search = vi.search_entries

    def edit_v1_meanwhile(query, entries, embedder):
        built.tl.tracks["video"] = [[Item(86400, 86400 + 1400)]]  # someone trimmed V1 while ranking
        return real_search(query, entries, embedder)

    monkeypatch.setattr(vi, "search_entries", edit_v1_meanwhile)
    with pytest.raises(tools.CutRefused) as exc:
        tools.broll_proposals(built.run_id, [{"words": [9, 20], "query": "a shop"}])
    assert exc.value.code == "TIMELINE_CHANGED" and "while the pictures were being ranked" in str(
        exc.value
    )


def test_a_search_with_another_model_cannot_close_the_embedder_a_proposal_is_using(monkeypatch):
    from cutmaster_ai.utils import visual_index as vi

    closed = []

    class Emb:
        def __init__(self, name):
            self.name = name

        def close(self):
            closed.append(self.name)

    monkeypatch.setattr(vi, "pick_device", lambda r="auto": "cpu")
    monkeypatch.setattr(vi, "load_embedder", lambda model, dev, local_only=False, **k: Emb(model))
    vi.release()
    with vi.borrow_embedder("base") as mine:
        other = vi.get_embedder("large")  # a content search with a different model, meanwhile
        assert other is not mine and closed == []  # the borrowed one is still open
        again = vi.get_embedder("large")
        assert again is other
    assert closed == ["base"]  # closed once its last borrower let go
    vi.release()
    assert closed == ["base", "large"]


def test_the_timeline_check_still_refuses_before_any_model_work(built, monkeypatch):
    from cutmaster_ai.utils import visual_index as vi

    monkeypatch.setattr(
        vi, "get_embedder", lambda m: (_ for _ in ()).throw(AssertionError("loaded"))
    )
    built.tl.tracks["video"] = [[Item(86400, 86500), Item(86500, 86600)]]
    with pytest.raises(tools.CutRefused) as exc:
        tools.broll_proposals(built.run_id, [{"words": [0, 1], "query": "x"}])
    assert exc.value.code == "TIMELINE_CHANGED"


def test_candidates_carry_the_clips_description_and_shot_only_when_there_are_some():
    shot = {"start": 2.0, "end": 6.0, "description": "a close shot of a till"}
    with_both = {"unique_id": "a", "frame_time": 3.0, "description": "A shop", "shot": shot}
    plain = {"unique_id": "b", "frame_time": 1.0, "caption": "a door"}
    rows = broll.candidate_rows([with_both, plain], 24, FPS)
    assert rows[0]["description"] == "A shop" and rows[0]["shot"] == shot
    assert "description" not in rows[1] and "shot" not in rows[1] and rows[1]["caption"] == "a door"
    assert (
        "start_frame inside" in broll.proposal([], lambda q, n: {}, 3, {"fps": FPS})["place_with"]
    )


def test_a_clip_that_tops_two_stretches_is_flagged_in_both(built):
    out = json.loads(
        tools.cutmaster_cut_broll(
            built.run_id,
            [{"words": [9, 20], "query": "a shop"}, {"words": [30, 40], "query": "a door"}],
            bin_path="Master/Job",
        )
    )
    # one clip in the pool, so it tops both stretches
    assert [r["candidates"][0]["reused_in"] for r in out["requests"]] == [[0, 1], [0, 1]]


def test_reused_in_is_set_only_for_a_clip_top_ranked_twice():
    def row(k, *ids):
        return {"request": k, "candidates": [{"unique_id": u} for u in ids]}

    rows = [row(0, "a", "b"), row(1, "a"), row(2, "c", "a"), {"request": 3, "error": "bad"}]
    broll.mark_reused(rows)
    assert rows[0]["candidates"][0]["reused_in"] == [0, 1]
    assert rows[1]["candidates"][0]["reused_in"] == [0, 1]
    assert rows[2]["candidates"][1]["reused_in"] == [0, 1]  # also listed lower for another stretch
    assert (
        "reused_in" not in rows[0]["candidates"][1] and "reused_in" not in rows[2]["candidates"][0]
    )
    single = [row(0, "a"), row(1, "b")]
    broll.mark_reused(single)
    assert all("reused_in" not in c for r in single for c in r["candidates"])


def test_the_tool_carries_description_shot_and_the_other_models(built, monkeypatch):
    from cutmaster_ai.utils import visual_index as vi

    shot = {"start": 3.0, "end": 5.0, "description": "the till"}
    plain = vi.search_entries

    def described(query, entries, embedder):
        return [
            {**h, "description": "A shop counter", "shot": shot}
            for h in plain(query, entries, embedder)
        ]

    monkeypatch.setattr(vi, "search_entries", described)
    monkeypatch.setattr(
        vi, "indexed_elsewhere", lambda paths, model: {"google/siglip2-base-patch16-224": 2}
    )
    out = tools.broll_proposals(built.run_id, [{"words": [9, 20], "query": "a shop"}], limit=1)
    cand = out["requests"][0]["candidates"][0]
    assert cand["description"] == "A shop counter" and cand["shot"] == shot
    assert out["indexed_other_models"] == {"google/siglip2-base-patch16-224": 2}
    assert "cutmaster_index_clips" in out["note"] and out["score_kind"] == "cosine"
    assert out["indexed"] == 1


# --- tester fixes ---------------------------------------------------------------------------


class PoolClip:
    def __init__(self, uid, name):
        self.uid, self.name = uid, name

    def GetName(self):
        return self.name

    def GetUniqueId(self):
        return self.uid


def test_one_file_in_two_bins_is_two_candidates_not_the_same_one_twice(built, monkeypatch):
    from cutmaster_ai import compat
    from cutmaster_ai.tools import media_pool

    pair = [
        ("Master/Job", PoolClip("c9", "broll.mov")),
        ("Master/Other", PoolClip("c10", "broll copy.mov")),
    ]
    monkeypatch.setattr(media_pool, "_walk_with_prefix", lambda folder, prefix: pair)
    monkeypatch.setattr(
        compat,
        "get_clip_property",
        lambda c: {"Type": "Video", "FPS": "30", "Frames": "300", "File Path": "/m/broll.mov"},
    )
    out = tools.broll_proposals(
        built.run_id,
        [{"words": [9, 20], "query": "a shop"}, {"words": [30, 40], "query": "a door"}],
        limit=5,
    )
    for row in out["requests"]:
        ids = [c["unique_id"] for c in row["candidates"]]
        assert ids == ["c9", "c10"] and [c["bin_path"] for c in row["candidates"]] == [
            "Master/Job",
            "Master/Other",
        ]


def test_a_changed_item_count_says_what_changed(built):
    from cutmaster_ai.cutmaster.core import state

    run = state.load(built.run_id)
    run["chat"]["builds"][-1]["placed"] = [[0, 1440]]
    state.save(run)
    built.tl.tracks["video"] = [[Item(86400, 86400 + 1440), Item(86400 + 1440, 86400 + 1500)]]
    with pytest.raises(tools.CutRefused) as exc:
        tools.broll_proposals(built.run_id, [{"words": [0, 1], "query": "x"}])
    text = str(exc.value)
    assert exc.value.code == "TIMELINE_CHANGED"
    assert "2 item(s) now against 1 placed by the build (added: 1)" in text


def test_a_timeline_deleted_while_ranking_is_reported_as_gone(built, monkeypatch):
    from cutmaster_ai.utils import visual_index as vi

    real = vi.search_entries

    def delete_meanwhile(query, entries, embedder):
        built.project.timelines = [
            t for t in built.project.timelines if t.GetUniqueId() != "tl-new"
        ]
        return real(query, entries, embedder)

    monkeypatch.setattr(vi, "search_entries", delete_meanwhile)
    with pytest.raises(tools.CutRefused) as exc:
        tools.broll_proposals(built.run_id, [{"words": [9, 20], "query": "a shop"}])
    assert exc.value.code == "TIMELINE_CHANGED" and "is gone" in str(exc.value)


def test_offline_clips_are_counted_apart_and_a_search_result_flags_a_recovered_index(
    built, monkeypatch
):
    from cutmaster_ai.utils import visual_index as vi

    out = tools.broll_proposals(built.run_id, [{"words": [9, 20], "query": "a shop"}], limit=1)
    assert out["offline"] == 0 and "index_recovered" not in out
    monkeypatch.setattr(
        vi,
        "recovery_fields",
        lambda model: {"index_recovered": True, "index_note": "active.json was damaged"},
    )
    out = tools.broll_proposals(built.run_id, [{"words": [9, 20], "query": "a shop"}], limit=1)
    assert out["index_recovered"] is True and out["index_note"] == "active.json was damaged"
    # nothing indexed and the only video clip's file is not on disk: no advice to index it
    monkeypatch.setattr(vi, "lookup", lambda path, model: None)
    with pytest.raises(Exception) as exc:  # AddressNotFound
        tools.broll_proposals(built.run_id, [{"words": [9, 20], "query": "a shop"}])
    assert "offline" in str(exc.value) and "cutmaster_index_clips" not in str(exc.value)
