"""L7 Phase 2 repairs in vision, color assist, timeline critique and transcription.

No Resolve and no Gemini: the frame export, the model client and the timelines are fakes.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
from unittest.mock import MagicMock

import pytest
from resolve_fakes import FakeItem, FakeProject, FakeTimeline

from cutmaster_ai.errors import AmbiguousAddress, InvalidAddress
from cutmaster_ai.intelligence import color_assist, llm, timeline_critique, transcription, vision

# ---------------------------------------------------------------------------
# Shared fakes
# ---------------------------------------------------------------------------


def _client(text="described"):
    client = MagicMock()
    resp = MagicMock()
    resp.text = text
    resp.parsed = None
    client.models.generate_content.return_value = resp
    return client


@pytest.fixture
def gemini(monkeypatch):
    client = _client()
    monkeypatch.setattr(llm, "get_gemini_client", lambda: client)
    return client


class _Frames:
    """Stands in for ``captured_frame``: yields a real file and records the exit."""

    def __init__(self, tmp_path):
        self.tmp_path = tmp_path
        self.exited = 0
        self.entered = 0

    @contextlib.contextmanager
    def __call__(self, *a, **k):
        self.entered += 1
        path = self.tmp_path / "frame.jpg"
        path.write_bytes(b"\xff\xd8jpeg")
        try:
            yield {"path": str(path), "timecode": "01:00:00:05", "timeline": "T1"}
        finally:
            self.exited += 1
            path.unlink()


@pytest.fixture
def frames(monkeypatch, tmp_path):
    f = _Frames(tmp_path)
    monkeypatch.setattr(vision, "captured_frame", f)
    return f


# ---------------------------------------------------------------------------
# Vision (R-008, R-009, R-010)
# ---------------------------------------------------------------------------


def test_analyze_frame_uses_the_vision_agent_and_discloses(gemini, frames, monkeypatch):
    monkeypatch.setenv("CUTMASTER_VISION_MODEL", "vis-model")
    out = json.loads(vision.cutmaster_analyze_frame("what is this"))
    assert out["analysis"] == "described" and out["timecode"] == "01:00:00:05"
    assert out["data_sent"] == {
        "destination": "Google Gemini API",
        "images": 1,
        "model": "vis-model",
    }
    call = gemini.models.generate_content.call_args.kwargs
    assert call["model"] == "vis-model" and call["contents"][0] == "what is this"
    assert frames.exited == 1


def test_a_failing_model_call_still_cleans_the_frame_up(gemini, frames):
    gemini.models.generate_content.side_effect = RuntimeError("quota")
    with pytest.raises(RuntimeError):
        vision._analyze_frame("p")
    assert frames.entered == 1 and frames.exited == 1


def test_missing_key_points_at_the_key_free_tools_before_touching_resolve(monkeypatch, frames):
    monkeypatch.setattr(llm, "get_gemini_client", lambda: None)
    # auto with no key falls back to the offline describer when its extra is installed
    monkeypatch.setattr(
        vision.describe, "status", lambda: {"available": False, "missing": ["torch"]}
    )
    text = vision.cutmaster_describe_shot()
    assert "GEMINI_API_KEY" in text
    assert "cutmaster_capture_frame" in text and "cutmaster_contact_sheet" in text
    assert frames.entered == 0


def test_compare_frames_sends_two_images_with_the_reference_mime(gemini, frames, tmp_path):
    ref = tmp_path / "ref.png"
    ref.write_bytes(b"\x89PNG....")
    out = json.loads(vision.cutmaster_compare_frames(str(ref)))
    assert out["data_sent"]["images"] == 2 and out["comparison"] == "described"
    assert len(gemini.models.generate_content.call_args.kwargs["contents"]) == 3


def test_reference_loader_accepts_images_and_reports_the_mime(tmp_path):
    for name, mime in (
        ("a.jpg", "image/jpeg"),
        ("b.PNG", "image/png"),
        ("c.tif", "image/tiff"),
        ("d.webp", "image/webp"),
    ):
        p = tmp_path / name
        p.write_bytes(b"data")
        assert vision._load_reference(str(p)) == (b"data", mime)


def test_reference_loader_refuses_other_files(tmp_path):
    text = tmp_path / "notes.txt"
    text.write_text("secret")
    with pytest.raises(ValueError, match="not an image"):
        vision._load_reference(str(text))

    # A directory and a symlink to a directory are not regular files.
    with pytest.raises(ValueError, match="regular file"):
        vision._load_reference(str(tmp_path))
    link = tmp_path / "ssh.png"
    link.symlink_to(tmp_path)
    with pytest.raises(ValueError, match="regular file"):
        vision._load_reference(str(link))

    # A .png name that is a link to a non-image: the extension of the real file decides.
    sneaky = tmp_path / "sneaky.png"
    sneaky.symlink_to(text)
    with pytest.raises(ValueError, match="not an image"):
        vision._load_reference(str(sneaky))

    with pytest.raises(ValueError, match="not found"):
        vision._load_reference(str(tmp_path / "missing.jpg"))


def test_reference_loader_enforces_the_size_cap(tmp_path, monkeypatch):
    big = tmp_path / "big.jpg"
    big.write_bytes(b"x" * 100)
    monkeypatch.setattr(vision, "_MAX_REFERENCE_BYTES", 50)
    with pytest.raises(ValueError, match="limit"):
        vision._load_reference(str(big))


def test_tool_docstrings_disclose_what_leaves_the_machine():
    for fn in (
        vision.cutmaster_analyze_frame,
        vision.cutmaster_ocr_frame,
        vision.cutmaster_describe_shot,
    ):
        assert "Sends 1 frame to the Google Gemini API" in fn.__doc__
    assert "Sends 2 images" in vision.cutmaster_compare_frames.__doc__
    assert "sends nothing off this machine" in vision.cutmaster_frame_info.__doc__
    assert "Sends 1 frame" in color_assist.cutmaster_color_assist.__doc__
    assert "Sends 2 images" in color_assist.cutmaster_match_to_reference.__doc__
    for fn in (
        timeline_critique.cutmaster_timeline_critique,
        timeline_critique.cutmaster_suggest_markers,
    ):
        assert "Sends clip names" in fn.__doc__
    assert "Sends contact sheets" in timeline_critique.cutmaster_visual_continuity_check.__doc__


# ---------------------------------------------------------------------------
# Colour assist (R-013, R-014, R-015)
# ---------------------------------------------------------------------------


class CdlItem(FakeItem):
    """A clip with a node graph, SetCDL and (optionally) GetCDL."""

    def __init__(self, uid, nodes=1, with_get_cdl=True, refuse=False, **kw):
        super().__init__(uid, **kw)
        self.nodes, self.refuse = nodes, refuse
        self.set_calls = []
        self.stored = None
        if with_get_cdl:
            self.GetCDL = self._get_cdl

    def GetNodeGraph(self):
        return MagicMock(GetNumNodes=lambda: self.nodes)

    def SetCDL(self, payload):
        self.set_calls.append(payload)
        if self.refuse:
            return False
        self.stored = payload
        return True

    def _get_cdl(self, node_index):
        return dict(self.stored or {}, NodeIndex=node_index)


class CdlTimeline(FakeTimeline):
    def __init__(self, items, under_playhead):
        super().__init__(tracks={"video": [items], "audio": [[]], "subtitle": []})
        self.under_playhead = under_playhead

    def GetCurrentVideoItem(self):
        return self.under_playhead


GOOD = color_assist.CDLAdvice(
    slope=[1.05, 1.0, 0.95],
    offset=[0.01, 0.0, -0.02],
    power=[1.0, 1.0, 1.05],
    saturation=1.1,
    reasoning="Slightly blue.",
    node_advice="",
)


@pytest.fixture
def grade(monkeypatch, tmp_path):
    """Patches the frame export, the model and the project; returns a builder."""
    monkeypatch.setattr(llm, "get_gemini_client", lambda: object())
    seen = {"frame": {"timecode": "01:00:00:05", "timeline_id": "tl1", "frame": 5}}
    monkeypatch.setattr(color_assist, "_current_frame_jpeg", lambda: (b"jpg", seen["frame"]))

    def fake_structured(agent, prompt, schema, **kw):
        seen.update(agent=agent, prompt=prompt, images=kw.get("images"), validate=kw["validate"])
        return seen.setdefault("advice", GOOD)

    monkeypatch.setattr(llm, "call_structured", fake_structured)
    # Without L4's helper the local fallback runs; force it so the test means the same later.
    monkeypatch.setitem(sys.modules, "cutmaster_ai.tools.color", None)
    # The deterministic pass has its own tests (test_v7_l7_workflows.py); here it is off.
    monkeypatch.setattr(
        color_assist, "_deterministic_plan", lambda f, r: (None, "unavailable (test)")
    )
    ref = tmp_path / "ref.png"
    ref.write_bytes(b"png")

    def install(tl):
        monkeypatch.setattr(color_assist, "_boilerplate", lambda: (None, FakeProject([tl]), None))

    seen["install"], seen["ref"] = install, str(ref)
    return seen


def _three_clips(under=2, **kw):
    clips = [CdlItem(f"c{i}", name=f"clip{i}", **kw) for i in (1, 2, 3)]
    return clips, CdlTimeline(clips, clips[under - 1] if under else None)


def test_apply_goes_to_the_clip_under_the_playhead_not_item_zero(grade):
    clips, tl = _three_clips(under=3)
    grade["install"](tl)
    out = json.loads(color_assist.cutmaster_color_assist(apply=True))
    assert out["applied"] is True and out["target_item"] == {"id": "c3", "name": "clip3"}
    assert clips[2].set_calls and not clips[0].set_calls and not clips[1].set_calls
    payload = clips[2].set_calls[0]
    assert payload["NodeIndex"] == "1" and payload["Slope"] == "1.05 1 0.95"
    assert payload["Saturation"] == "1.1"
    assert out["verified"] is True  # GetCDL read the values back
    assert out["data_sent"]["images"] == 1 and out["data_sent"]["model"] == llm.model_for(
        "color_assist"
    )


def test_a_gap_under_the_playhead_applies_nothing_and_spends_no_model_call(grade):
    clips, tl = _three_clips(under=0)
    grade["install"](tl)
    text = color_assist.cutmaster_color_assist(apply=True)
    assert text.startswith("Error:") and "playhead" in text
    assert "agent" not in grade  # call_structured never ran
    assert not any(c.set_calls for c in clips)


def test_without_apply_nothing_is_written_and_no_playhead_is_needed(grade):
    clips, tl = _three_clips(under=0)
    grade["install"](tl)
    out = json.loads(color_assist.cutmaster_color_assist())
    assert out["applied"] is False and "target_item" not in out
    assert not any(c.set_calls for c in clips)


def test_explicit_track_and_item_indexes_are_kept(grade):
    clips, tl = _three_clips(under=3)
    grade["install"](tl)
    out = json.loads(color_assist.cutmaster_color_assist(apply=True, track_index=1, item_index=1))
    assert out["target_item"]["id"] == "c1" and clips[0].set_calls


def test_node_beyond_the_graph_is_refused_before_the_model_call(grade):
    # Measured on 21.2.1.7: the live helper raised after the call, so the answer was lost.
    clips, tl = _three_clips(under=1)
    grade["install"](tl)
    text = color_assist.cutmaster_color_assist(apply=True, node="9")
    assert text.startswith("Error:") and "1 node" in text
    assert "agent" not in grade and not clips[0].set_calls


def test_a_refusal_from_the_l4_helper_keeps_the_model_answer(grade, monkeypatch):
    clips, tl = _three_clips(under=1)
    grade["install"](tl)
    fake = type(sys)("cutmaster_ai.tools.color")

    def refuse(*a):
        raise InvalidAddress("node_index 2 is outside 1..1")

    fake.set_cdl_checked = refuse
    monkeypatch.setitem(sys.modules, "cutmaster_ai.tools.color", fake)
    out = json.loads(color_assist.cutmaster_color_assist(apply=True))
    assert out["applied"] is False and "outside 1..1" in out["apply_error"]
    assert out["cdl_parsed"]["Slope"] == "1.05 1 0.95"


def test_a_frame_from_another_timeline_is_not_graded_onto_the_target(grade):
    clips, tl = _three_clips(under=2)
    grade["install"](tl)
    grade["frame"] = {"timecode": "01:00:00:05", "timeline_id": "other", "frame": 5}
    text = color_assist.cutmaster_color_assist(apply=True)
    assert text.startswith("Error:") and "changed while the frame was exported" in text
    assert "agent" not in grade and not any(c.set_calls for c in clips)


def test_a_frame_off_the_target_clip_is_not_graded_onto_it(grade):
    clips, tl = _three_clips(under=2)
    grade["install"](tl)
    grade["frame"] = {"timecode": "01:00:00:50", "timeline_id": "tl1", "frame": 50}
    text = color_assist.cutmaster_match_to_reference(grade["ref"], apply=True)
    assert text.startswith("Error:") and "changed while the frame was exported" in text
    assert "agent" not in grade and not any(c.set_calls for c in clips)


def test_a_refused_set_cdl_says_so_in_match_to_reference(grade):
    clips, tl = _three_clips(under=1, refuse=True)
    grade["install"](tl)
    out = json.loads(color_assist.cutmaster_match_to_reference(grade["ref"], apply=True))
    assert out["applied"] is False and "refused" in out["apply_error"]
    assert out["data_sent"]["images"] == 2


def test_no_get_cdl_before_21_2_is_stated(grade):
    clips, tl = _three_clips(under=1, with_get_cdl=False)
    grade["install"](tl)
    out = json.loads(color_assist.cutmaster_color_assist(apply=True))
    assert out["applied"] is True and out["verified"] is None
    assert "no GetCDL before 21.2" in out["readback"]


def test_l4_helper_is_used_when_it_exists(grade, monkeypatch):
    clips, tl = _three_clips(under=1, nodes=2)
    grade["install"](tl)
    calls = []
    fake = type(sys)("cutmaster_ai.tools.color")
    fake.set_cdl_checked = lambda *a: calls.append(a) or {"applied": True, "verified": True}
    monkeypatch.setitem(sys.modules, "cutmaster_ai.tools.color", fake)
    out = json.loads(color_assist.cutmaster_color_assist(apply=True, node="2"))
    assert out["applied"] is True and calls[0][1] == 2
    assert calls[0][2:] == (GOOD.slope, GOOD.offset, GOOD.power, GOOD.saturation)
    assert not clips[0].set_calls  # the plain function, not SetCDL, did the write


def _advice(**kw):
    base = GOOD.model_dump()
    base.update(kw)
    return color_assist.CDLAdvice(**base)


def test_cdl_validator_rejects_values_beyond_the_hard_limits():
    assert color_assist._validate_cdl(GOOD) == []
    assert color_assist._validate_cdl(_advice(slope=[3.0, 1.0, 1.0]))
    assert color_assist._validate_cdl(_advice(offset=[0.5, 0, 0]))
    assert color_assist._validate_cdl(_advice(saturation=float("nan")))
    assert color_assist._validate_cdl(_advice(power=[1.0, 1.0]))  # two numbers


def test_values_between_the_prompt_range_and_the_hard_limit_warn_but_pass():
    wide = _advice(slope=[1.4, 1.0, 1.0])
    assert color_assist._validate_cdl(wide) == []
    assert any("slope R=1.4" in w for w in color_assist._range_notes(wide))
    assert color_assist._range_notes(GOOD) == []


def test_validator_makes_call_structured_ask_again(monkeypatch):
    client = MagicMock()
    bad, good = _advice(slope=[9.0, 1.0, 1.0]), GOOD
    client.models.generate_content.side_effect = [
        MagicMock(parsed=bad, text=""),
        MagicMock(parsed=good, text=""),
    ]
    monkeypatch.setattr(llm, "get_gemini_client", lambda: client)
    got = llm.call_structured(
        "color_assist", "p", color_assist.CDLAdvice, validate=color_assist._validate_cdl
    )
    assert got.slope == good.slope and client.models.generate_content.call_count == 2
    assert "slope R=9.0" in client.models.generate_content.call_args_list[1].kwargs["contents"][0]


# ---------------------------------------------------------------------------
# Timeline critique (R-018 .. R-022)
# ---------------------------------------------------------------------------


class CritItem(FakeItem):
    def GetDuration(self):
        return self._end - self._start


class CritTimeline(FakeTimeline):
    def __init__(self, uid="tl1", name="T1", start=86400, clips=(), markers=None):
        v1 = list(clips)
        super().__init__(
            uid=uid, name=name, start=start, end=start + 1000, tracks={"video": [v1], "audio": [[]]}
        )
        self.markers = markers or {}

    def GetTrackName(self, t, i):
        return f"{t}{i}"

    def GetMarkers(self):
        return self.markers

    def GetStartTimecode(self):
        return "01:00:00:00"


def _crit_timeline():
    s = 86400
    clips = [
        CritItem("a", "A", s, s + 100),
        CritItem("t", "", s + 90, s + 110, pool=False, typ="transition"),
        CritItem("b", "B", s + 100, s + 300),
    ]
    return CritTimeline(clips=clips, markers={120: {"color": "Blue", "name": "m"}})


def test_structure_is_timeline_relative_with_transitions_set_apart(monkeypatch):
    tl = _crit_timeline()
    monkeypatch.setattr(timeline_critique, "_boilerplate", lambda: (None, FakeProject([tl]), None))
    s = timeline_critique._get_timeline_structure()
    assert (s["start_frame"], s["end_frame"]) == (0, 1000)
    v1 = s["tracks"]["video"][0]
    assert [(c["name"], c["start"], c["end"]) for c in v1["clips"]] == [
        ("A", 0, 100),
        ("B", 100, 300),
    ]
    assert [t["start"] for t in v1["transitions"]] == [90]
    assert v1["clips"][0]["unique_id"] == "a" and v1["clips"][0]["kind"] == "clip"
    assert s["markers"][0]["frame"] == 120  # GetMarkers is already relative
    assert s["fps"] == "24" and "relative" in s["frame_space"]
    assert timeline_critique._clip_total(s) == 2


def test_structure_addresses_a_named_timeline_without_switching(monkeypatch):
    first, second = _crit_timeline(), CritTimeline(uid="tl2", name="Other", start=0)
    project = FakeProject([first, second])
    monkeypatch.setattr(timeline_critique, "_boilerplate", lambda: (None, project, None))
    assert timeline_critique._get_timeline_structure("Other")["name"] == "Other"
    assert timeline_critique._get_timeline_structure("tl2")["name"] == "Other"
    assert project.GetCurrentTimeline() is first


@pytest.fixture
def critique(monkeypatch, gemini):
    tl = _crit_timeline()
    monkeypatch.setattr(timeline_critique, "_boilerplate", lambda: (None, FakeProject([tl]), None))
    return gemini


def test_timeline_critique_counts_clips_not_transitions(critique):
    critique.models.generate_content.return_value.text = "tighten the middle"
    out = json.loads(timeline_critique.cutmaster_timeline_critique(focus="pacing"))
    assert out["total_clips"] == 2 and out["critique"] == "tighten the middle"
    assert out["data_sent"]["images"] == 0 and out["data_sent"]["model"] == llm.model_for(
        "critique"
    )
    assert (
        "relative to the timeline start"
        in critique.models.generate_content.call_args.kwargs["contents"][0]
    )


def _suggestions(*rows):
    return timeline_critique.MarkerSuggestions(
        markers=[
            timeline_critique.MarkerSuggestion(frame=f, color=c, name=n, note="")
            for f, c, n in rows
        ]
    )


def test_suggest_markers_keeps_valid_ones_and_lists_the_rest(critique, monkeypatch):
    seen = {}

    def fake(agent, prompt, schema, **kw):
        seen["validate"], seen["prompt"], seen["best_effort"] = (
            kw["validate"],
            prompt,
            kw["accept_best_effort"],
        )
        return _suggestions(
            (120, "yellow", "ok"),
            (120, "Red", "dup"),
            (5000, "Red", "late"),
            (-1, "Red", "early"),
            (40, "Chartreuse", "colour"),
            (10, "Green", "fine"),
        )

    monkeypatch.setattr(llm, "call_structured", fake)
    out = json.loads(timeline_critique.cutmaster_suggest_markers())
    assert [(m["frame"], m["color"]) for m in out["suggested_markers"]] == [
        (120, "Yellow"),
        (10, "Green"),
    ]
    assert {r["name"]: r["reason"] for r in out["rejected"]} == {
        "dup": "frame 120 is already used by another marker",
        "late": "frame 5000 is outside 0..999",
        "early": "frame -1 is outside 0..999",
        "colour": "color 'Chartreuse' is not a marker color",
    }
    assert seen["best_effort"] is True and "0 to 999" in seen["prompt"]
    assert len(seen["validate"](_suggestions((5000, "Red", "x"), (1, "Blue", "y")))) == 1
    assert out["frame_space"].startswith("frames are relative")


def test_suggest_markers_answer_that_is_not_json_is_an_error_not_an_empty_list(critique):
    critique.models.generate_content.return_value.text = "not json at all"
    critique.models.generate_content.return_value.parsed = None
    text = timeline_critique.cutmaster_suggest_markers()
    assert text.startswith("Error:")


# ---------------------------------------------------------------------------
# Transcription (R-024, R-025)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("seconds", "srt"),
    [
        (0, "00:00:00,000"),
        (1.5, "00:00:01,500"),
        (1.9996, "00:00:02,000"),
        (59.9999, "00:01:00,000"),
        (3599.9996, "01:00:00,000"),
        (3661.0004, "01:01:01,000"),
        (-3, "00:00:00,000"),
    ],
)
def test_srt_timestamps_carry_instead_of_printing_1000(seconds, srt):
    assert transcription._fmt_ts(seconds) == srt
    assert transcription._fmt_ts(seconds, vtt=True) == srt.replace(",", ".")


def test_find_timeline_by_id_when_two_share_a_name():
    a, b = FakeTimeline(uid="id-a", name="Cut"), FakeTimeline(uid="id-b", name="Cut")
    project = FakeProject([a, b], current=0)
    assert transcription._find_timeline(project, "", "id-b") is b
    assert transcription._find_timeline(project, "Cut", "id-a") is a  # the id wins
    assert transcription._find_timeline(project) is a
    with pytest.raises(AmbiguousAddress) as err:
        transcription._find_timeline(project, "Cut")
    assert set(err.value.candidates) == {"id-a", "id-b"}
    assert project.GetCurrentTimeline() is a  # never switched


def test_find_timeline_with_nothing_current():
    from cutmaster_ai.errors import TimelineNotFound

    with pytest.raises(TimelineNotFound):
        transcription._find_timeline(FakeProject([]))


def test_transcription_holds_the_gate_only_for_the_resolve_read(monkeypatch, tmp_path):
    from cutmaster_ai import resolve_gate

    events = []

    @contextlib.contextmanager
    def released():
        events.append("release")
        yield
        events.append("reacquire")

    tl = FakeTimeline(uid="x", name="One")
    monkeypatch.setattr(resolve_gate, "released", released)
    monkeypatch.setattr(transcription, "_boilerplate", lambda: (None, FakeProject([tl]), None))
    monkeypatch.setattr(transcription, "_resolve_safe_dir", lambda p: p)
    monkeypatch.setattr(
        transcription,
        "read_audio_sources",
        lambda tl, track_index=None: events.append("read") or (1, ["seg"], []),
    )
    monkeypatch.setattr(
        transcription,
        "write_segments_wav",
        lambda segments, dest: events.append("ffmpeg") or {"duration_s": 3.0},
    )
    word = MagicMock()
    word.model_dump.return_value = {"word": "hi", "start_time": 0.0, "end_time": 0.5}
    monkeypatch.setattr(
        transcription,
        "transcribe_audio",
        lambda path, provider: events.append("stt") or MagicMock(words=[word]),
    )
    out = json.loads(
        transcription.cutmaster_transcribe_timeline(
            output_dir=str(tmp_path), output_format="srt", provider="gemini"
        )
    )
    assert events == ["read", "release", "ffmpeg", "stt", "reacquire"]
    assert os.path.isfile(out["path"])
    with open(out["path"], encoding="utf-8") as fh:
        assert "00:00:00,000 --> 00:00:00,500" in fh.read()
