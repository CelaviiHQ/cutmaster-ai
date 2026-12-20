"""The chat cut tools (L8-E-033 to 035) with Resolve, Deepgram and ffmpeg replaced by fakes."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.cutmaster._chat_fakes import item, make_words
from tests.resolve_fakes import FakeProject, FakeTimeline

from cutmaster_ai.cutmaster.chat import tools
from cutmaster_ai.cutmaster.core import state
from cutmaster_ai.cutmaster.core.execute import ExecuteError
from cutmaster_ai.errors import (
    AddressNotFound,
    ConfirmationRequired,
    InvalidAddress,
    WriteNotApplied,
)

WORDS = make_words()
FACTS = {"name": "Interview", "id": "tl-src", "fps": 24.0, "start_frame": 86400}


class Seg:
    """What ``segments.resolve_segments`` returns per piece, as far as the build reads it."""

    def __init__(self, s, e, reason):
        self.start_s, self.end_s, self.reason = s, e, reason

    def model_dump(self):
        return {
            "start_s": self.start_s,
            "end_s": self.end_s,
            "reason": self.reason,
            "source_item_id": "mp1",
            "source_in_frame": round(self.start_s * 24),
            "source_out_frame": round(self.end_s * 24),
        }


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setattr(state, "RUN_ROOT", tmp_path / "runs")
    monkeypatch.setattr(state, "EXTRACT_ROOT", tmp_path / "audio")
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key")
    w = type("W", (), {})()
    w.calls = {"transcribe": 0, "extract": 0}
    w.fingerprint = "fp-live-0001"
    w.items = [item(1, 0.0, 40.0)]
    w.vfr = []
    w.src = FakeTimeline(uid="tl-src", name="Interview", start=86400)
    w.project = FakeProject([w.src], current=0)
    monkeypatch.setattr(tools, "_boilerplate", lambda: (object(), w.project, object()))
    monkeypatch.setattr(tools.source, "timeline_facts", lambda tl: dict(FACTS))
    monkeypatch.setattr(
        tools.source, "read_video_items", lambda tl, v, fps, start: [dict(i) for i in w.items]
    )
    monkeypatch.setattr(tools.source, "read_markers", lambda tl, fps: [[3.0, "Blue", "existing"]])
    monkeypatch.setattr(tools.source, "timeline_fingerprint", lambda tl: w.fingerprint)
    monkeypatch.setattr(tools, "_pick_tracks", lambda tl, v, a: (v or 1, a or 1))

    class Audio:
        start_s, placed_s = 0.0, 70.0

    monkeypatch.setattr(tools, "read_audio_sources", lambda tl, a: (a, [Audio()], []))

    def write_wav(segments, out, sr, ch):
        w.calls["extract"] += 1
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"RIFF-fake-audio")
        return {"duration_s": 70.0, "path": str(out)}

    monkeypatch.setattr(tools, "write_segments_wav", write_wav)

    def transcribe(wav):
        w.calls["transcribe"] += 1
        return [dict(x) for x in WORDS]

    monkeypatch.setattr(tools, "_transcribe_words", transcribe)
    monkeypatch.setattr(
        tools,
        "analyze_audio_cues",
        lambda wav, words, tightness=None: SimpleNamespace(
            cues=[{"is_silence_tail": False}] * len(words), unverified=[]
        ),
    )
    monkeypatch.setattr(tools, "detect_vfr", lambda p: {"path": str(p), "is_vfr": str(p) in w.vfr})
    return w


def prepared(world, **kw):
    return tools.prepare_cut(preset="interview", **kw)


def good_plan(out, **kw):
    plan = {
        "fingerprint": out["overview"]["source_fingerprint"],
        "segments": [{"words": [9, 49], "reason": "the story"}],
    }
    plan.update(kw)
    return plan


# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------


def test_prepare_returns_overview_first_page_cost_and_stores_the_run(world):
    out = prepared(world)
    assert len(out["run_id"]) == 12
    ov = out["overview"]
    assert ov["words"] == len(WORDS) and ov["source_fingerprint"] == world.fingerprint
    assert ov["stt"]["provider"] == "deepgram" and ov["preset"]["key"] == "interview"
    assert out["page"]["range"][0] == 0 and out["page"]["utterances"] and out["page"]["candidates"]
    assert out["cost"]["est_cost_usd"] > 0 and out["cost"]["audio_s"] == 70.0
    run = state.load(out["run_id"])
    assert run["status"] == "done" and run["source_timeline_id"] == "tl-src"
    assert run["transcript"][0]["word"] == "So" and run["chat"]["digest"]["video_track"] == 1
    assert world.calls == {"transcribe": 1, "extract": 1}


def test_second_prepare_of_the_same_audio_is_free(world):
    prepared(world)
    again = prepared(world)
    assert world.calls["transcribe"] == 1  # served from the cache
    assert again["cost"]["est_cost_usd"] == 0.0 and again["overview"]["stt"]["cached"] is True


def test_cost_over_the_ceiling_is_refused_before_any_money_is_spent(world):
    with pytest.raises(ConfirmationRequired, match="max_cost_usd"):
        tools.prepare_cut(max_cost_usd=0.0001)
    assert world.calls["transcribe"] == 0
    assert tools.prepare_cut(max_cost_usd=5.0)["run_id"]


@pytest.mark.parametrize("estimate", [None, float("nan"), float("inf")])
def test_an_unusable_estimate_does_not_slip_under_the_ceiling(world, monkeypatch, estimate):
    real = tools.estimate_transcription
    monkeypatch.setattr(
        tools, "estimate_transcription", lambda *a, **k: {**real(*a, **k), "est_cost_usd": estimate}
    )
    with pytest.raises(ConfirmationRequired, match="Do not change max_cost_usd yourself"):
        tools.prepare_cut(max_cost_usd=1.0)
    assert world.calls["transcribe"] == 0


def test_a_nan_ceiling_is_refused(world):
    with pytest.raises(ConfirmationRequired, match="no usable price or cap"):
        tools.prepare_cut(max_cost_usd=float("nan"))
    assert world.calls["transcribe"] == 0


def test_estimate_only_prices_and_stops_without_a_run_or_ffmpeg(world):
    out = tools.prepare_cut(estimate_only=True)
    assert out["estimate_only"] and out["cost"]["audio_s"] == 70.0 and "run_id" not in out
    assert world.calls == {"transcribe": 0, "extract": 0}
    assert state.list_runs() == []


def test_without_a_deepgram_key_it_says_what_to_set(world, monkeypatch):
    monkeypatch.delenv("DEEPGRAM_API_KEY")
    with pytest.raises(tools.CutRefused) as exc:
        tools.prepare_cut()
    assert exc.value.code == "STT_NOT_CONFIGURED" and "DEEPGRAM_API_KEY" in exc.value.remediation


def test_variable_frame_rate_sources_are_refused(world):
    world.vfr = ["/media/clip1.mov"]
    with pytest.raises(tools.CutRefused) as exc:
        tools.prepare_cut()
    assert exc.value.code == "VFR_SOURCE" and "constant frame rate" in exc.value.remediation


def test_unprobeable_sources_are_reported_not_assumed_fine(world, monkeypatch):
    def boom(p):
        raise FileNotFoundError("ffprobe")

    monkeypatch.setattr(tools, "detect_vfr", boom)
    out = tools.prepare_cut()
    assert any(u["what"] == "constant frame rate" for u in out["overview"]["unverified"])


def test_unknown_preset_and_empty_track_are_refused(world):
    with pytest.raises(Exception, match="unknown preset"):
        tools.prepare_cut(preset="cinema")
    world.items = []
    with pytest.raises(tools.CutRefused) as exc:
        tools.prepare_cut()
    assert exc.value.code == "NO_SOURCE_TRACK"


def test_missing_audio_cues_do_not_stop_prepare(world, monkeypatch):
    def boom(wav, words, tightness=None):
        raise RuntimeError("no ffmpeg")

    monkeypatch.setattr(tools, "analyze_audio_cues", boom)
    out = tools.prepare_cut(preset="interview")
    assert any("silence under each pause" in u["what"] for u in out["overview"]["unverified"])


# ---------------------------------------------------------------------------
# digest, validate, review tools
# ---------------------------------------------------------------------------


def test_digest_tool_pages_skims_and_gives_words(world):
    out = prepared(world)
    rid = out["run_id"]
    page = json.loads(tools.cutmaster_cut_digest(rid, start_word=0, max_words=50))
    assert page["next_start_word"] is not None
    nxt = json.loads(
        tools.cutmaster_cut_digest(rid, start_word=page["next_start_word"], max_words=50)
    )
    assert nxt["range"][0] == page["range"][1] + 1
    words = json.loads(tools.cutmaster_cut_digest(rid, start_word=9, max_words=3, detail="words"))
    assert words["words"][0][:2] == [9, "Well"] and len(words["words"]) == 3
    with pytest.raises(AddressNotFound, match="no prepared cut run"):
        tools._load("0123456789ab")
    with pytest.raises(AddressNotFound):
        tools._load("../../etc/passwd")  # not a run id: never reaches the file system
    assert "Error" in tools.cutmaster_cut_digest(
        "0123456789ab"
    )  # the legacy text until MCP errors are the default


def test_validate_tool_returns_rows_a_plan_id_and_the_schema_for_an_empty_plan(world):
    out = prepared(world)
    res = json.loads(tools.cutmaster_cut_validate_plan(out["run_id"], good_plan(out)))
    assert res["ok"] and res["plan_id"] and res["plan"]["segments"][0][0] == "s1"
    assert res["plan"]["segment_columns"][:3] == ["id", "start_s", "end_s"]
    empty = json.loads(tools.cutmaster_cut_validate_plan(out["run_id"], {}))
    assert (
        not empty["ok"]
        and empty["plan_schema"]["$id"].startswith("cutmaster.cut_plan")
        and empty["example"]["fingerprint"] == world.fingerprint
    )


def test_review_tool_writes_a_page_and_can_return_it_inline(world):
    out = prepared(world)
    r = json.loads(tools.cutmaster_cut_review(out["run_id"], good_plan(out)))
    assert r["ok"] and r["path"].endswith(".html") and "html" not in r
    assert Path(r["path"]).read_text(encoding="utf-8").startswith("<!doctype html>")
    inline = json.loads(tools.cutmaster_cut_review(out["run_id"], good_plan(out), inline=True))
    assert inline["html"].startswith("<!doctype html>")
    md = json.loads(tools.cutmaster_cut_review(out["run_id"], good_plan(out), format="markdown"))
    assert md["markdown"].startswith("## Cut review") and md["built"] is False
    with pytest.raises(InvalidAddress, match="html"):
        tools.review_cut(out["run_id"], good_plan(out), "pdf")


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------


@pytest.fixture
def builder(world, monkeypatch):
    b = type("B", (), {})()
    b.world = world
    b.executed = []
    b.review_calls = []
    monkeypatch.setattr(
        tools,
        "resolve_segments",
        lambda tl, segs, video_track=None: [Seg(s.start_s, s.end_s, s.reason) for s in segs],
    )

    def fake_execute(run, name_suffix="_AI_Cut", custom_name=None, cancel_check=None, **kw):
        b.exec_kwargs = kw
        b.executed.append((run, custom_name))
        name = custom_name or "Interview_AI_Cut"
        world.project.timelines.append(FakeTimeline(uid="tl-new", name=name, start=86400))
        return {
            "new_timeline_name": name,
            "appended": len(run["plan"]["resolved_segments"]),
            "append_errors": [],
            "markers_added": len(run["plan"]["markers"]["markers"]),
            "markers_skipped": [],
            "snapshot_path": "/snap/x.drp",
            "snapshot_size_kb": 1.0,
            "format": {"format": "horizontal"},
            "captions": {"enabled": False},
        }

    monkeypatch.setattr(tools, "execute_plan", fake_execute)

    from cutmaster_ai.intelligence import vision

    def review(track=1, max_cuts=8, timeline="", **kw):
        b.review_calls.append((timeline, max_cuts))
        return ["IMAGE", json.dumps({"cuts": [{"cut": 1}], "next_first_cut": 2})]

    monkeypatch.setattr(vision, "cutmaster_review_cuts", review)
    return b


def approve(world, **plan_kw):
    out = prepared(world)
    plan = good_plan(out, **plan_kw)
    res = json.loads(tools.cutmaster_cut_validate_plan(out["run_id"], plan))
    return out["run_id"], plan, res["plan_id"]


def test_build_runs_execute_plan_with_the_run_shape_it_reads(builder):
    rid, plan, pid = approve(
        builder.world,
        name="Tight cut",
        format="vertical_short",
        captions=True,
        markers=[{"at_s": 5.0, "name": "B-roll", "color": "Cyan"}],
    )
    out = tools.build_cut(rid, plan, pid)
    run, custom = builder.executed[0]
    assert custom == "Tight cut" and run["timeline_name"] == "Interview" and run["run_id"] == rid
    assert run["plan"]["user_settings"] == {
        "format": "vertical_short",
        "captions_enabled": True,
        "takes_already_scrubbed": True,
        "preserve_secondary_tracks": False,
    }
    assert builder.exec_kwargs == {"strict_source": True}
    assert run["plan"]["markers"]["markers"][0]["name"] == "B-roll"
    piece = run["plan"]["resolved_segments"][0]
    assert piece["source_item_id"] == "mp1" and piece["start_s"] < piece["end_s"]
    assert run["transcript"][0]["word"] == "So" and run["plan"]["chat_plan_id"] == pid
    assert (
        run["source_timeline_id"] == "tl-src"
        and run["source_fingerprint"] == builder.world.fingerprint
    )
    assert run["cut_records"] == [] or run["cut_records"][0]["action"] == "remove"
    res = out["result"]
    assert (
        res["built"]
        and res["timeline"] == {"name": "Tight cut", "id": "tl-new", "bin": None}
        and res["pieces_placed"] == 1
    )
    assert res["source_unchanged"] is True and res["snapshot_path"] == "/snap/x.drp"
    assert res["report"]["summary"]["note"].startswith("the source timeline is not modified")


def test_build_returns_the_cut_sheet_and_where_to_continue(builder):
    rid, plan, pid = approve(builder.world)
    out = tools.build_cut(rid, plan, pid, max_cuts=5)
    assert out["images"][0] == "IMAGE" and builder.review_calls == [("tl-new", 5)]
    assert (
        out["result"]["review"]["next_first_cut"] == 2
        and out["result"]["review"]["cuts_shown"] == 1
    )
    wrapped = tools.cutmaster_cut_build(rid, plan, pid, review_cuts=False)
    assert len(wrapped) == 1 and json.loads(wrapped[0])["review"] == {"requested": False}


def test_a_failing_cut_sheet_does_not_undo_the_build(builder, monkeypatch):
    from cutmaster_ai.intelligence import vision

    def boom(**kw):
        raise RuntimeError("no frames")

    monkeypatch.setattr(vision, "cutmaster_review_cuts", boom)
    rid, plan, pid = approve(builder.world)
    out = tools.build_cut(rid, plan, pid)
    assert (
        out["result"]["built"]
        and out["images"] == []
        and "no frames" in out["result"]["review"]["error"]
    )


def test_build_records_itself_on_the_run_for_the_panel_and_the_review(builder):
    rid, plan, pid = approve(builder.world)
    tools.build_cut(rid, plan, pid)
    run = state.load(rid)
    assert (
        run["plan"]["resolved_segments"]
        and run["execute"]["chat_report"]["summary"]["lift_count"] >= 0
    )
    assert run["chat"]["builds"][0]["plan_id"] == pid and run["cut_records"] is not None
    after = json.loads(tools.cutmaster_cut_review(rid, plan, format="markdown"))
    assert after["built"] is True


def test_review_lists_every_build_of_the_run_as_history(builder):
    rid, plan, pid = approve(builder.world)
    before = json.loads(tools.cutmaster_cut_review(rid, plan, format="markdown"))
    assert before["history"] == []
    tools.build_cut(rid, plan, pid)
    after = json.loads(tools.cutmaster_cut_review(rid, plan, format="markdown"))
    assert [h["plan_id"] for h in after["history"]] == [pid]
    assert set(after["history"][0]) == {"plan_id", "at", "timeline", "timeline_id"}


def test_build_records_the_placed_items_and_files_the_timeline_in_the_cuts_bin(
    builder, monkeypatch
):
    class Folder:
        def __init__(self, name, subs=()):
            self._name, self.subs = name, list(subs)

        def GetName(self):
            return self._name

        def GetSubFolderList(self):
            return list(self.subs)

        def GetUniqueId(self):
            return "f-" + self._name

    class Pool:
        def __init__(self):
            self.root = Folder("Master", [Folder("Footage")])
            self.current = self.root
            self.set = []

        def GetRootFolder(self):
            return self.root

        def GetCurrentFolder(self):
            return self.current

        def SetCurrentFolder(self, f):
            self.set.append(f.GetName())
            self.current = f
            return True

        def AddSubFolder(self, parent, name):
            f = Folder(name)
            parent.subs.append(f)
            self.current = f  # measured on 21.2.1.7: a new bin becomes current
            return f

    class Item:
        def __init__(self, s, e):
            self.s, self.e = s, e

        def GetStart(self):
            return self.s

        def GetEnd(self):
            return self.e

    pool = Pool()
    monkeypatch.setattr(tools, "_boilerplate", lambda: (object(), builder.world.project, pool))
    inner = tools.execute_plan

    def fake_execute(run, custom_name=None, **kw):
        out = inner(run, custom_name=custom_name, **kw)
        builder.world.project.timelines[-1].tracks["video"] = [
            [Item(86400, 86500), Item(86500, 86620)]
        ]
        return out

    monkeypatch.setattr(tools, "execute_plan", fake_execute)
    rid, plan, pid = approve(builder.world)
    out = tools.build_cut(rid, plan, pid)["result"]
    assert out["timeline"]["bin"] == "Master/Cuts"
    assert pool.set == ["Cuts", "Master"]  # current for the build, the user's bin put back
    assert pool.current is pool.root  # even though making the Cuts bin moved the current bin
    assert [s.GetName() for s in pool.root.subs] == ["Footage", "Cuts"]
    rec = state.load(rid)["chat"]["builds"][-1]
    assert rec["placed"] == [[0, 100], [100, 220]] and rec["bin"] == "Master/Cuts"
    rid2, plan2, pid2 = approve(builder.world, name="Second")
    tools.build_cut(rid2, plan2, pid2)
    assert [s.GetName() for s in pool.root.subs] == ["Footage", "Cuts"]  # reused, not added


def test_build_needs_the_plan_the_user_approved(builder):
    rid, plan, pid = approve(builder.world)
    plan["segments"][0]["words"] = [9, 40]
    with pytest.raises(tools.CutRefused) as exc:
        tools.build_cut(rid, plan, pid)
    assert exc.value.code == "PLAN_CHANGED_SINCE_REVIEW" and builder.executed == []
    with pytest.raises(tools.CutRefused):
        tools.build_cut(rid, plan, "")


def test_build_refuses_an_invalid_plan_with_its_errors(builder):
    rid, plan, pid = approve(builder.world)
    bad = {**plan, "fingerprint": "stale"}
    with pytest.raises(tools.CutRefused) as exc:
        tools.build_cut(rid, bad, pid)
    assert exc.value.code == "PLAN_INVALID" and exc.value.issues[0]["code"] == "STALE_PLAN"
    assert builder.executed == []


def test_build_refuses_when_the_timeline_was_recut_since_the_analysis(builder):
    rid, plan, pid = approve(builder.world)
    builder.world.fingerprint = "fp-after-an-edit"
    with pytest.raises(tools.CutRefused) as exc:
        tools.build_cut(rid, plan, pid)
    assert exc.value.code == "SOURCE_TIMELINE_CHANGED" and "prepare" in exc.value.remediation
    assert builder.executed == []


def test_build_finds_the_source_by_id_even_when_its_name_is_shared(builder):
    rid, plan, pid = approve(builder.world)
    builder.world.project.timelines.insert(0, FakeTimeline(uid="tl-twin", name="Interview"))
    out = tools.build_cut(rid, plan, pid, review_cuts=False)
    assert out["result"]["built"]  # execute_plan finds the source by id as well (L8-E-005)


def test_build_refuses_when_the_timeline_is_gone_or_only_a_name_is_left(builder):
    rid, plan, pid = approve(builder.world)
    builder.world.src._uid = "re-created"  # the id no longer resolves
    builder.world.project.timelines.append(FakeTimeline(uid="tl-twin", name="Interview"))
    with pytest.raises(tools.CutRefused) as exc:
        tools.build_cut(rid, plan, pid)
    assert exc.value.code == "AMBIGUOUS_SOURCE"
    builder.world.project.timelines[:] = []
    with pytest.raises(tools.CutRefused) as gone:
        tools.build_cut(rid, plan, pid)
    assert gone.value.code == "SOURCE_TIMELINE_CHANGED"
    assert builder.executed == []


def test_a_failed_execute_is_a_typed_error_not_a_half_report(builder, monkeypatch):
    def fail(run, **kw):
        raise ExecuteError("segments not placed: x")

    monkeypatch.setattr(tools, "execute_plan", fail)
    rid, plan, pid = approve(builder.world)
    with pytest.raises(WriteNotApplied) as exc:
        tools.build_cut(rid, plan, pid)
    assert exc.value.code == "BUILD_FAILED" and "rolled back" in str(exc.value)
    assert state.load(rid).get("execute") is None


def test_source_unchanged_is_false_when_the_source_moved_during_the_build(builder, monkeypatch):
    rid, plan, pid = approve(builder.world)
    real = builder.executed

    def exec_and_touch(run, **kw):
        builder.world.fingerprint = "someone-edited"
        return {
            "new_timeline_name": "X",
            "appended": 1,
            "append_errors": [],
            "markers_added": 0,
            "markers_skipped": [],
            "snapshot_path": "/s",
            "format": {},
            "captions": {},
        }

    monkeypatch.setattr(tools, "execute_plan", exec_and_touch)
    out = tools.build_cut(rid, plan, pid, review_cuts=False)
    assert out["result"]["source_unchanged"] is False and real == []


# ---------------------------------------------------------------------------
# registration
# ---------------------------------------------------------------------------


def test_the_tools_are_registered_with_classes_and_a_first_paragraph():
    import asyncio

    from cutmaster_ai.config import mcp
    from cutmaster_ai.safety import classes

    names = {t.name: t for t in asyncio.run(mcp.list_tools())}
    expected = {
        "cutmaster_cut_prepare": ("write", True),
        "cutmaster_cut_digest": ("read", False),
        "cutmaster_cut_validate_plan": ("read", False),
        "cutmaster_cut_review": ("read", False),
        "cutmaster_cut_build": ("write", False),
    }
    for name, (cls, open_world) in expected.items():
        assert name in names, name
        c = classes.classify(name)
        assert (c.cls, c.open_world) == (cls, open_world)
        assert (
            names[name].description.split("\n\n")[0].endswith(".") or "." in names[name].description
        )


def test_the_run_the_build_composes_is_accepted_by_the_real_execute_plan(builder, monkeypatch):
    """Capture the run dict the tool hands over, then run the real ``execute_plan`` on it."""
    from tests.cutmaster._l8_fakes import PlacingPool, Project, Tl, clip

    from cutmaster_ai.cutmaster.core import execute
    from cutmaster_ai.cutmaster.resolve_ops.timeline_fingerprint import source_fingerprint

    rid, plan, pid = approve(
        builder.world,
        markers=[{"at_s": 8.0, "name": "B-roll", "color": "Cyan", "duration_frames": 12}],
        segments=[{"words": [0, 8]}, {"words": [19, 41]}],
        format="vertical_short",
    )
    tools.build_cut(rid, plan, pid, review_cuts=False)
    run = builder.executed[0][0]

    class Resolve:
        def GetVersionString(self):
            return "21.2.1.7"

    src = Tl(uid="tl-src", name="Interview")
    project = Project([src], current=0)
    pool = PlacingPool(project, [clip("mp1")])
    run["source_fingerprint"] = source_fingerprint(src)  # what the live fake timeline hashes to
    monkeypatch.setattr(execute, "_boilerplate", lambda: (Resolve(), project, pool))
    monkeypatch.setattr(
        execute,
        "snapshot_project",
        lambda *a, **kw: {"path": "/tmp/x.drp", "size_kb": 1.0, "project": "P", "label": "l"},
    )
    out = execute.execute_plan(run, custom_name="Chat cut", strict_source=True)
    new = pool.created[0]
    assert out["new_timeline_name"] == "Chat cut" and not out["append_errors"]
    assert out["markers_added"] == 1 and new.markers[0][1] == "Cyan"
    assert out["format"]["format"] == "vertical_short"
    assert out["source_unchanged"] is True and out["accounting"]["verified"] is not False
    assert out["report"][
        "markdown"
    ]  # the executor's own report reads the records and unverified list


# ---------------------------------------------------------------------------
# several dialogue tracks, evidence from the detectors
# ---------------------------------------------------------------------------


def test_two_dialogue_tracks_are_transcribed_separately_and_merged(world, monkeypatch):
    host = [{**w, "track": 1, "track_name": "A1", "speaker_id": "S1"} for w in WORDS[:9]]
    guest = [{**w, "track": 2, "track_name": "A2", "speaker_id": "S2"} for w in WORDS[9:]]
    seen = {}

    def fake_tracks(tl, tracks, work_dir, **kw):
        seen.update(tracks=tracks, mode=kw["mode"], provider=kw["provider"])
        words = sorted([*host, *guest], key=lambda w: w["start_time"])
        return {"words": words, "left_out": {3: "no audio items"}}

    monkeypatch.setattr(tools, "transcribe_timeline_tracks", fake_tracks)
    out = tools.prepare_cut(preset="interview", audio_tracks=[2, 1])
    assert seen == {
        "tracks": [2, 1],
        "mode": "separate",
        "provider": "deepgram",
    }  # the order given is the speaker order
    assert out["cost"]["tracks"] == 2 and out["overview"]["stt"]["tracks"] == [2, 1]
    assert set(out["overview"]["speakers"]) == {"S1", "S2"}
    whats = [u["what"] for u in out["overview"]["unverified"]]
    assert "audio track A3" in whats and "silence under each pause" in whats
    assert world.calls["extract"] == 0  # the single-track path did not run


def test_a_dear_multitrack_transcription_is_refused_before_any_call(world, monkeypatch):
    monkeypatch.setattr(tools, "transcribe_timeline_tracks", lambda *a, **k: pytest.fail("bought"))
    with pytest.raises(ConfirmationRequired):
        tools.prepare_cut(audio_tracks=[1, 2], max_cost_usd=0.0001)


def test_one_listed_track_is_the_single_track_path(world):
    out = tools.prepare_cut(audio_tracks=[2])
    assert out["overview"]["stt"]["tracks"] == [2] and world.calls["extract"] == 1


def test_take_fluency_evidence_comes_with_the_overview_and_the_run(world):
    world.items = [item(1, 0.0, 12.0), item(2, 12.0, 40.0)]
    first = [dict(w) for w in WORDS]
    out = tools.prepare_cut(preset="interview")
    assert "take_evidence" in out["overview"]
    run = state.load(out["run_id"])
    assert run["take_evidence"] == run["chat"]["digest"]["take_evidence"] and first
    assert run["unverified"] == run["chat"]["digest"]["unverified"]


def test_takes_get_captions_from_the_local_index_and_the_gap_is_reported(world, monkeypatch):
    """The take rows say what each clip shows when cutmaster_index_clips captioned it; otherwise
    the overview says to look at a contact sheet instead of guessing."""
    from cutmaster_ai.utils import visual_index as vi

    world.items = [item(1, 0.0, 12.0), item(2, 12.0, 40.0)]
    monkeypatch.setattr(vi, "active_model", lambda: "google/siglip2-base-patch16-224")
    monkeypatch.setattr(
        vi,
        "captions_for",
        lambda path, model=None: (
            ["a red door", "a red door", "people on a street"] if path.endswith("clip1.mov") else []
        ),
    )
    out = tools.prepare_cut(preset="interview")
    takes = {t[0]: t for t in out["page"]["takes"]}
    cap = out["page"]["take_columns"].index("caption")
    assert takes[1][cap] == "a red door | people on a street" and takes[2][cap] == ""
    gap = [u for u in out["overview"]["unverified"] if u["what"] == "what each take shows"]
    assert gap and "1 of 2" in gap[0]["why"]


def test_long_captions_are_cut_at_a_word_boundary_with_an_ellipsis(world, monkeypatch):
    from cutmaster_ai.utils import visual_index as vi

    monkeypatch.setattr(vi, "active_model", lambda: "m")
    monkeypatch.setattr(
        vi,
        "captions_for",
        lambda path, model=None: [f"sentence number {i} about a shop" for i in range(40)],
    )
    out = tools.prepare_cut(preset="interview")
    cap = out["page"]["takes"][0][out["page"]["take_columns"].index("caption")]
    assert len(cap) <= tools.CAPTION_CHARS and cap.endswith("…")
    body = cap[:-1]
    assert not body.endswith((" ", "|")) and body.split(" ")[-1].strip("|")  # a whole word
    assert tools._trim_words("short", 300) == "short"


def test_without_an_index_prepare_still_works_and_rows_have_no_caption(world, monkeypatch):
    from cutmaster_ai.utils import visual_index as vi

    monkeypatch.setattr(vi, "active_model", lambda: None)
    out = tools.prepare_cut(preset="interview")
    assert out["page"]["takes"][0][-1] == ""
    assert not [u for u in out["overview"]["unverified"] if u["what"] == "what each take shows"]


def test_the_overview_and_the_run_say_which_method_found_the_silences(world, monkeypatch):
    """L8-E-010: the tighten skill tells the user which method ran, so the chat run must carry it."""
    monkeypatch.setattr(
        tools,
        "analyze_audio_cues",
        lambda wav, words, tightness=None: SimpleNamespace(
            cues=[{"is_silence_tail": False}] * len(words), unverified=[], method="vad"
        ),
    )
    out = tools.prepare_cut(preset="interview")
    assert out["overview"]["silence_method"] == "vad"
    assert state.load(out["run_id"])["silence_method"] == "vad"


def test_prepare_wrapper_forwards_audio_tracks(monkeypatch):
    """Live 2026-12-15 (L8-E-038): the MCP wrapper dropped ``audio_tracks``, so a two-track
    prepare transcribed A1 only and said ``tracks: [1]``."""
    seen: dict = {}

    def fake(*args, **kwargs):
        seen["args"] = args
        return {"ok": True}

    monkeypatch.setattr(tools, "prepare_cut", fake)
    tools.cutmaster_cut_prepare(timeline="T", audio_tracks=[1, 2])
    assert seen["args"][-1] == [1, 2]
    assert len(seen["args"]) == 9
