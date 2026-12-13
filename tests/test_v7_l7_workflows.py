"""L7 Phase 4 (workflows and QC): frame evidence, rhythm, continuity, verify-after-apply, match pass.

No Resolve and no Gemini: the timelines, the frame export and the model client are fakes; the
frame helpers run on real ffmpeg (skipped when it is missing).
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
from unittest.mock import MagicMock

import pytest
from resolve_fakes import FakeItem, FakeProject
from test_v7_l7_intelligence import CdlItem, CdlTimeline, CritItem, CritTimeline
from test_v7_l7_media import ExportTimeline, FakeResolve, StillProject
from test_v7_l7_sheets import _thumbs

from cutmaster_ai.intelligence import color_assist, llm, timeline_critique, vision
from cutmaster_ai.utils import media

needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") or os.path.exists("/opt/homebrew/bin/ffmpeg")),
    reason="ffmpeg not installed",
)

START = 86400


@pytest.fixture(autouse=True)
def private_home(monkeypatch, tmp_path_factory):
    monkeypatch.setenv("HOME", str(tmp_path_factory.mktemp("home")))
    llm.reset_usage()


# ---------------------------------------------------------------------------
# W-002 frame_luma and frame_diff (real ffmpeg)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def pictures(tmp_path_factory):
    d = tmp_path_factory.mktemp("pictures")
    out = {}
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=64x48",
         "-frames:v", "1", str(d / "black.png")],
        check=True,
    )  # fmt: skip
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=white:s=64x48",
         "-frames:v", "1", str(d / "white.png")],
        check=True,
    )  # fmt: skip
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=64x48",
         "-frames:v", "1", str(d / "test.png")],
        check=True,
    )  # fmt: skip
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=128x96",
         "-frames:v", "1", str(d / "big.png")],
        check=True,
    )  # fmt: skip
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=64x48",
         "-frames:v", "1", str(d / "black.jpg")],
        check=True,
    )  # fmt: skip
    for name in ("black", "white", "test", "big"):
        out[name] = str(d / f"{name}.png")
    out["black.jpg"] = str(d / "black.jpg")
    return out


@needs_ffmpeg
def test_frame_luma_reads_black_as_zero_and_white_as_255(pictures):
    black = media.frame_luma(pictures["black"])
    assert (black["y_min"], black["y_max"], black["y_avg"]) == (0, 0, 0.0)
    assert media.frame_luma(pictures["white"])["y_max"] == 255
    mixed = media.frame_luma(pictures["test"])
    assert mixed["y_min"] < 20 and mixed["y_max"] > 200 and 50 < mixed["y_avg"] < 200


@needs_ffmpeg
def test_frame_luma_on_a_jpeg_black_is_still_zero(pictures):
    assert media.frame_luma(pictures["black.jpg"])["y_max"] <= 2  # a jpeg may carry a rounding step


@needs_ffmpeg
def test_frame_diff_identical_and_different(pictures):
    same = media.frame_diff(pictures["black"], pictures["black"])
    assert same == {"psnr": None, "identical": True}
    other = media.frame_diff(pictures["black"], pictures["test"])
    assert other["identical"] is False and isinstance(other["psnr"], float)
    assert media.frame_diff(pictures["black"], pictures["white"])["psnr"] < other["psnr"] + 10


@needs_ffmpeg
def test_frame_diff_of_different_sizes_is_an_error_not_a_number(pictures):
    with pytest.raises(media.FrameExportError):
        media.frame_diff(pictures["test"], pictures["big"])


def test_frame_helpers_refuse_a_missing_or_option_like_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        media.frame_luma(str(tmp_path / "nope.png"))
    with pytest.raises(ValueError):
        media.frame_luma("-i")
    with pytest.raises(ValueError):
        media.frame_diff("-a", "-b")


def test_frame_helpers_parse_ffmpeg_text_and_refuse_garbage(monkeypatch, tmp_path):
    f = tmp_path / "x.png"
    f.write_bytes(b"x")

    class Res:
        def __init__(self, stdout="", stderr=""):
            self.stdout, self.stderr = stdout, stderr

    stats = "\n".join(
        f"lavfi.signalstats.Y{k}={v}"
        for k, v in (("MIN", 3), ("LOW", 4), ("AVG", 7.25), ("HIGH", 9), ("MAX", 11), ("DIF", 0))
    )
    monkeypatch.setattr(media, "_ffmpeg_capture", lambda args, what: Res(stdout=stats))
    assert media.frame_luma(str(f)) == {"y_min": 3, "y_avg": 7.25, "y_max": 11}
    monkeypatch.setattr(media, "_ffmpeg_capture", lambda args, what: Res(stdout="nothing"))
    with pytest.raises(media.FrameExportError, match="luma"):
        media.frame_luma(str(f))
    monkeypatch.setattr(
        media, "_ffmpeg_capture", lambda args, what: Res(stderr="PSNR y:1 average:42.5 min:1")
    )
    assert media.frame_diff(str(f), str(f)) == {"psnr": 42.5, "identical": False}
    monkeypatch.setattr(media, "_ffmpeg_capture", lambda args, what: Res(stderr="no stats"))
    with pytest.raises(media.FrameExportError, match="PSNR"):
        media.frame_diff(str(f), str(f))


def test_route_still_skips_timeline_export_frame(monkeypatch, tmp_path):
    """The second opinion on a suspect frame (W-003): route B only, and a bad route is refused."""
    tl = ExportTimeline()
    project = StillProject(tl)
    monkeypatch.setattr(media, "_boilerplate", lambda: (FakeResolve(), project, None))
    monkeypatch.setattr(media, "_FILE_WAIT_S", 0.2)
    monkeypatch.setattr(media, "resolve_safe_dir_ex", lambda p: (str(tmp_path), None))
    monkeypatch.setattr(media, "_probe_size", lambda p: (None, None))
    auto = media.export_current_frame(str(tmp_path))
    assert auto["route"] == media.ROUTE_EXPORT_FRAME and len(tl.calls) == 1
    still = media.export_current_frame(str(tmp_path), route="still")
    assert (
        still["route"] == media.ROUTE_STILL and len(tl.calls) == 1
    )  # ExportFrame not called again
    assert "route B" in still["native_error"] and len(project.paths) == 1
    with pytest.raises(ValueError, match="route"):
        media.export_current_frame(str(tmp_path), route="gallery")


# ---------------------------------------------------------------------------
# W-005 rhythm findings
# ---------------------------------------------------------------------------


def _structure(durations, markers=(), fps="24"):
    clips, cursor = [], 0
    for i, d in enumerate(durations):
        clips.append({"name": f"c{i}", "start": cursor, "end": cursor + d, "kind": "clip"})
        cursor += d
    return {
        "fps": fps,
        "tracks": {"video": [{"index": 1, "clips": clips, "transitions": []}]},
        "markers": [{"frame": f} for f in markers],
    }


def test_six_equal_clips_are_a_monotony_run():
    out = timeline_critique._rhythm_findings(_structure([48] * 6))
    assert out["abstained"] is False and out["shots"] == 6
    (run,) = out["monotony"]
    assert run["shots"] == 6 and run["mean_seconds"] == 2.0 and run["start_frame"] == 0
    assert out["unmotivated_breaks"] == [] and out["cuts_per_minute"] == 30.0


def test_uneven_clips_are_not_monotonous():
    out = timeline_critique._rhythm_findings(_structure([24, 96, 30, 120, 40, 90, 24]))
    assert out["monotony"] == []


def test_a_long_shot_with_no_marker_is_an_unmotivated_break_and_with_one_it_is_not():
    durations = [
        48,
        48,
        48,
        48,
        48,
        120,
        48,
    ]  # the sixth shot starts at frame 240 and runs 2.5x the norm
    bare = timeline_critique._rhythm_findings(_structure(durations))
    (brk,) = bare["unmotivated_breaks"]
    assert brk["frame"] == 240 and brk["ratio"] == 2.5 and brk["local_norm_seconds"] == 2.0
    near = timeline_critique._rhythm_findings(_structure(durations, markers=[240 + 24]))  # 1 s away
    assert near["unmotivated_breaks"] == [] and len(near["motivated_breaks"]) == 1
    far = timeline_critique._rhythm_findings(_structure(durations, markers=[240 + 72]))  # 3 s away
    assert len(far["unmotivated_breaks"]) == 1


def test_a_shorter_shot_is_not_a_break_and_five_clips_abstain():
    out = timeline_critique._rhythm_findings(_structure([48, 48, 48, 48, 12, 48]))
    assert out["unmotivated_breaks"] == [] and out["motivated_breaks"] == []
    five = timeline_critique._rhythm_findings(_structure([48] * 5))
    assert five["abstained"] is True and "5 clip" in five["reason"]
    assert "monotony" not in five


def test_rhythm_reads_v1_and_ignores_other_tracks():
    s = _structure([48] * 6)
    s["tracks"]["video"].append({"index": 2, "clips": [{"name": "t", "start": 0, "end": 5}]})
    assert timeline_critique._rhythm_findings(s)["shots"] == 6


def test_an_unreadable_frame_rate_abstains():
    out = timeline_critique._rhythm_findings(_structure([48] * 6, fps=None))
    assert out["abstained"] is True and "frame rate" in out["reason"]


def test_the_critique_prompt_carries_the_measurement_and_the_result_returns_it(monkeypatch):
    clips = [CritItem(f"i{n}", f"C{n}", START + n * 48, START + (n + 1) * 48) for n in range(6)]
    tl = CritTimeline(clips=clips)
    monkeypatch.setattr(timeline_critique, "_boilerplate", lambda: (None, FakeProject([tl]), None))
    monkeypatch.setattr(llm, "get_gemini_client", lambda: object())
    seen = {}
    monkeypatch.setattr(
        llm, "call_text", lambda agent, prompt, **k: seen.setdefault("prompt", prompt) and "fine"
    )
    out = json.loads(timeline_critique.cutmaster_timeline_critique())
    assert "Measured, not judged" in seen["prompt"] and "monotony" in seen["prompt"]
    assert out["rhythm"]["monotony"][0]["shots"] == 6


def test_the_critique_prompt_says_when_rhythm_was_not_measured(monkeypatch):
    tl = CritTimeline(clips=[CritItem("a", "A", START, START + 100)])
    monkeypatch.setattr(timeline_critique, "_boilerplate", lambda: (None, FakeProject([tl]), None))
    monkeypatch.setattr(llm, "get_gemini_client", lambda: object())
    seen = {}
    monkeypatch.setattr(
        llm, "call_text", lambda agent, prompt, **k: seen.setdefault("prompt", prompt) and "fine"
    )
    out = json.loads(timeline_critique.cutmaster_timeline_critique())
    assert out["rhythm"]["abstained"] is True
    assert "Rhythm was not measured" in seen["prompt"]


# ---------------------------------------------------------------------------
# W-001 visual continuity
# ---------------------------------------------------------------------------


class _Pool:
    def __init__(self, uid):
        self.uid = uid

    def GetUniqueId(self):
        return self.uid


def _edit(n_clips=10, clip=48, same_media=()):
    """``n_clips`` clips on V1 that meet; the named (0-based) clips share one media pool item."""
    items = [
        FakeItem(f"id{i}", f"S{i}", START + i * clip, START + (i + 1) * clip)
        for i in range(n_clips)
    ]
    for i, item in enumerate(items):
        item._pool = _Pool(f"media-{same_media[0] if i in same_media else i}")
    tl = ExportTimeline()
    tl.tracks = {"video": [items], "audio": [[]], "subtitle": []}
    tl.settings.update(timelineResolutionWidth="1920", timelineResolutionHeight="1080")
    for item in items:  # describe_track_items reads durations
        item.GetDuration = lambda item=item: item._end - item._start
    _thumbs(tl, columns=2)
    return tl, items


class Model:
    """A Gemini client that answers every cut it is asked about; ``flag`` maps cut -> concern."""

    def __init__(self, flag=None, wrong=False):
        self.flag, self.wrong, self.prompts, self.images = flag or {}, wrong, [], []
        self.models = MagicMock()
        self.models.generate_content.side_effect = self._answer

    def _answer(self, model, contents, config):
        prompt = contents[0]
        self.prompts.append(prompt)
        self.images.append(len(contents) - 1)
        a, b = (int(x) for x in re.search(r"cuts (\d+) to (\d+)", prompt).groups())
        cuts = [
            {
                "cut_index": n + (100 if self.wrong else 0),
                "concern": self.flag.get(n, "none"),
                "evidence": "the hat is gone" if n in self.flag else "",
                "confidence": 0.8,
            }
            for n in range(a, b + 1)
        ]
        return MagicMock(text=json.dumps({"cuts": cuts}), parsed=None, usage_metadata=None)


@pytest.fixture
def continuity(monkeypatch, tmp_path):
    state = {}

    def install(tl, model):
        project = FakeProject([tl])
        monkeypatch.setattr(timeline_critique, "_boilerplate", lambda: (None, project, None))
        monkeypatch.setattr(vision, "_boilerplate", lambda: (None, project, None))
        monkeypatch.setattr(media, "_boilerplate", lambda: (None, project, None))
        monkeypatch.setattr(llm, "get_gemini_client", lambda: model)
        state["model"] = model

    monkeypatch.setattr(media, "_FILE_WAIT_S", 0.2)
    monkeypatch.setattr(media, "resolve_safe_dir_ex", lambda p: (str(tmp_path), None))
    monkeypatch.setattr(media, "_probe_size", lambda p: (1568, 900))
    return install


def test_ten_cuts_are_two_grids_and_two_model_calls(continuity):
    tl, _ = _edit(11)  # 10 cuts
    model = Model(flag={3: "continuity"})
    continuity(tl, model)
    out = json.loads(timeline_critique.cutmaster_visual_continuity_check())
    assert out["cut_count"] == 10 and len(out["cuts"]) == 10 and len(out["grids"]) == 2
    assert [g["cuts"] for g in out["grids"]] == [[1, 8], [9, 10]]
    assert out["usage"]["calls"] == 2 and out["usage"]["images"] == 2
    assert model.models.generate_content.call_count == 2 and model.images == [1, 1]
    assert [f["cut"] for f in out["findings"]] == [3]
    assert out["findings"][0]["concern"] == "continuity" and out["findings"][0]["evidence"]
    assert (
        out["findings"][0]["outgoing"]["name"] == "S2"
        and out["findings"][0]["incoming"]["name"] == "S3"
    )
    assert out["data_sent"]["images"] == 2 and out["data_sent"]["model"] == llm.model_for(
        "continuity"
    )
    assert out["not_reviewed"] == 0


def test_the_native_grid_is_labelled_per_cut_and_the_prompt_names_the_labels(continuity):
    tl, _ = _edit(4)
    continuity(tl, Model())
    json.loads(timeline_critique.cutmaster_visual_continuity_check())
    items, _opts = tl.thumb_calls[0]
    assert [i["frameOffset"] for i in items] == [47, 48, 95, 96, 143, 144]
    assert items[0]["label"].startswith("c1 out ") and items[1]["label"].startswith("c1 in ")


def test_the_prompt_describes_the_layout_for_both_routes():
    chunk = [{"cut": 5}, {"cut": 6}]
    native = timeline_critique._continuity_prompt(chunk, 5, {"labelled": True})
    assert "cuts 5 to 6" in native and '"c<N> out' in native
    tiled = timeline_critique._continuity_prompt(chunk, 5, {"labelled": False})
    assert "Row 1 is cut 5" in tiled and "left frame" in tiled
    for prompt in (native, tiled):
        assert "do not suggest edits" in prompt


def test_max_cuts_limits_the_review_and_says_how_many_remain(continuity):
    tl, _ = _edit(11)
    model = Model()
    continuity(tl, model)
    out = json.loads(timeline_critique.cutmaster_visual_continuity_check(max_cuts=3))
    assert len(out["cuts"]) == 3 and out["not_reviewed"] == 7 and out["cut_count"] == 10
    assert model.models.generate_content.call_count == 1


def test_dry_run_counts_the_work_and_touches_neither_frames_nor_model(continuity, monkeypatch):
    tl, _ = _edit(11)
    model = Model()
    continuity(tl, model)
    monkeypatch.setattr(llm, "get_gemini_client", lambda: None)  # a dry run needs no key
    out = json.loads(timeline_critique.cutmaster_visual_continuity_check(dry_run=True))
    assert out["dry_run"] is True and out["grids"] == 2 and out["images"] == 2
    assert out["frames"] == 20 and out["model"] == llm.model_for("continuity")
    assert [c["cut"] for c in out["cuts"]] == list(range(1, 11))
    assert not getattr(tl, "thumb_calls", [])  # no sheet was exported
    assert model.models.generate_content.call_count == 0


def test_without_a_key_a_real_run_is_refused_before_resolve_is_touched(continuity, monkeypatch):
    tl, _ = _edit(4)
    continuity(tl, Model())
    monkeypatch.setattr(llm, "get_gemini_client", lambda: None)
    text = timeline_critique.cutmaster_visual_continuity_check()
    assert "GEMINI_API_KEY" in text and not text.lstrip().startswith("{")


def test_arithmetic_findings_never_reach_the_model(continuity):
    tl, items = _edit(8, same_media=(1, 2))
    items[5]._end = items[5]._start + 8  # 8 frames: a short clip
    for item in items[6:]:  # keep the later clips meeting
        item._start += -40
        item._end += -40
    model = Model()
    continuity(tl, model)
    out = json.loads(timeline_critique.cutmaster_visual_continuity_check())
    det = out["deterministic"]
    assert [r["incoming"]["name"] for r in det["same_clip_back_to_back"]] == ["S2"]
    assert [c["name"] for c in det["short_clips"]] == ["S5"] and det["short_clips"][0][
        "frames"
    ] == 8
    assert "naming" in det["not_checked"]
    sent = " ".join(model.prompts)
    assert not any(name in sent for name in ("S2", "S5", "same_clip", "short_clips"))


def test_unusual_durations_need_five_clips_and_are_relative_to_the_median(continuity):
    tl, items = _edit(6)
    items[3]._end = items[3]._start + 48 * 6  # six times the median
    for later in items[4:]:
        later._start += 48 * 5
        later._end += 48 * 5
    continuity(tl, Model())
    out = json.loads(timeline_critique.cutmaster_visual_continuity_check(dry_run=True))
    assert [u["name"] for u in out["deterministic"]["unusual_durations"]] == ["S3"]
    few, _ = _edit(4)
    items4 = few.tracks["video"][0]
    items4[1]._end = items4[1]._start + 48 * 9
    continuity(few, Model())
    out = json.loads(timeline_critique.cutmaster_visual_continuity_check(dry_run=True))
    assert out["deterministic"]["unusual_durations"] == []


def test_a_model_that_answers_for_the_wrong_cuts_leaves_them_unanswered_with_a_warning(continuity):
    tl, _ = _edit(4)
    continuity(tl, Model(wrong=True))
    out = json.loads(timeline_critique.cutmaster_visual_continuity_check())
    assert {c["concern"] for c in out["cuts"]} == {"unanswered"} and out["findings"] == []
    assert out["warnings"] and "exactly one entry" in out["warnings"][0]


def test_a_track_with_no_cut_says_so_without_a_model_call(continuity):
    tl, _ = _edit(1)
    model = Model()
    continuity(tl, model)
    out = json.loads(timeline_critique.cutmaster_visual_continuity_check())
    assert out["cuts"] == [] and "no clips meet" in out["note"]
    assert model.models.generate_content.call_count == 0


def test_bad_arguments(continuity):
    tl, _ = _edit(3)
    continuity(tl, Model())
    for kw in ({"max_cuts": 0}, {"max_cuts": 65}, {"track": 0}):
        assert timeline_critique.cutmaster_visual_continuity_check(**kw).startswith("Error:")


def test_the_continuity_agent_has_its_own_model_slug(monkeypatch):
    assert llm.model_for("continuity") == "gemini-3.1-flash-lite"
    monkeypatch.setenv("CUTMASTER_CONTINUITY_MODEL", "other")
    assert llm.model_for("continuity") == "other"


# ---------------------------------------------------------------------------
# W-003 verify after apply
# ---------------------------------------------------------------------------


def _read(path) -> bytes:
    with open(path, "rb") as fh:
        return fh.read()


IDENTITY = {"Slope": "1 1 1", "Offset": "0 0 0", "Power": "1 1 1", "Saturation": "1"}


class Capture:
    """Stands in for ``media.captured_frame``: one file per route, scripted by the test."""

    def __init__(self, tmp_path, by_route):
        self.tmp_path, self.by_route, self.calls = tmp_path, by_route, []

    @contextlib.contextmanager
    def __call__(self, *a, route="auto", **k):
        self.calls.append((route, k.get("frame")))
        content = self.by_route[route]
        if isinstance(content, Exception):
            raise content
        path = self.tmp_path / f"after-{route}.jpg"
        path.write_bytes(content)
        try:
            yield {"path": str(path), "route": "export_frame" if route == "auto" else "still"}
        finally:
            path.unlink()


@pytest.fixture
def verify(monkeypatch, tmp_path):
    """Frame export, model and project faked; ``frame_diff`` is byte equality (the test's own)."""
    monkeypatch.setattr(llm, "get_gemini_client", lambda: object())
    frame = {"timecode": "01:00:00:05", "timeline_id": "tl1", "frame": 5}
    monkeypatch.setattr(color_assist, "_current_frame_jpeg", lambda: (b"BEFORE", frame))
    state = {"advice": color_assist.CDLAdvice(**{**_dump(), "reasoning": "x"})}
    monkeypatch.setattr(
        llm,
        "call_structured",
        lambda agent, prompt, schema, **kw: state.setdefault("prompt", prompt) and state["advice"],
    )
    monkeypatch.setitem(sys.modules, "cutmaster_ai.tools.color", None)  # the local apply path
    monkeypatch.setattr(
        color_assist, "_deterministic_plan", lambda f, r: (None, "unavailable (test)")
    )
    monkeypatch.setattr(color_assist, "_on_build_21_2_1", lambda: False)
    monkeypatch.setattr(
        color_assist,
        "_assess_frame",
        lambda after, before: {
            "grade_flags": [],
            "recommend_revert": False,
        },
    )

    def fake_diff(a, b):
        same = _read(a) == _read(b)
        return {"psnr": None if same else 20.0, "identical": same}

    monkeypatch.setattr(media, "frame_diff", fake_diff)

    def install(by_route, item=None):
        cap = Capture(tmp_path, by_route)
        monkeypatch.setattr(media, "captured_frame", cap)
        item = item or CdlItem("c1", name="clip1")
        tl = CdlTimeline([item], item)
        monkeypatch.setattr(color_assist, "_boilerplate", lambda: (None, FakeProject([tl]), None))
        state["capture"], state["item"] = cap, item
        return item

    state["install"] = install
    return state


def _dump():
    return {
        "slope": [1.05, 1.0, 0.95],
        "offset": [0.01, 0.0, -0.02],
        "power": [1.0, 1.0, 1.05],
        "saturation": 1.1,
        "reasoning": "",
        "node_advice": "",
    }


def _advice(**kw):
    return color_assist.CDLAdvice(**{**_dump(), **kw})


def _set_stored(item, payload):
    item.stored = dict(payload)


def test_a_visible_change_reports_true_with_previous_and_readback_cdl(verify):
    item = verify["install"]({"auto": b"AFTER"})
    _set_stored(item, IDENTITY)
    out = json.loads(color_assist.cutmaster_color_assist(apply=True))
    v = out["verification"]
    assert v["visible_change"] is True and v["frames"]["auto"]["identical"] is False
    assert v["previous_cdl"] == {
        "slope": [1.0] * 3, "offset": [0.0] * 3, "power": [1.0] * 3, "saturation": 1.0,
    }  # fmt: skip
    assert v["readback_cdl"]["slope"] == [1.05, 1.0, 0.95] and v["recommend_revert"] is False
    assert verify["capture"].calls == [("auto", 5)]  # the same frame the model saw


def test_an_identical_frame_after_a_real_change_is_inconclusive_and_names_the_two_causes(verify):
    item = verify["install"]({"auto": b"BEFORE"})
    _set_stored(item, IDENTITY)
    v = json.loads(color_assist.cutmaster_color_assist(apply=True))["verification"]
    assert v["visible_change"] == "inconclusive"
    assert "#437" in v["inconclusive_reason"] and "stale" in v["inconclusive_reason"]


def test_an_identical_frame_after_a_no_op_write_is_false(verify):
    verify["advice"] = _advice(slope=[1, 1, 1], offset=[0, 0, 0], power=[1, 1, 1], saturation=1.0)
    item = verify["install"]({"auto": b"BEFORE"})
    _set_stored(item, IDENTITY)
    v = json.loads(color_assist.cutmaster_color_assist(apply=True))["verification"]
    assert v["visible_change"] is False and "inconclusive_reason" not in v


def test_without_get_cdl_there_is_no_previous_cdl_and_that_is_stated(verify):
    item = verify["install"]({"auto": b"AFTER"}, CdlItem("c1", name="c", with_get_cdl=False))
    v = json.loads(color_assist.cutmaster_color_assist(apply=True))["verification"]
    assert v["previous_cdl"] == "unavailable" and v["readback_cdl"] == "unavailable"
    assert "21.2" in v["previous_cdl_note"] and v["visible_change"] is True
    assert item.set_calls  # the write still happened


def test_a_frame_that_cannot_be_exported_is_inconclusive_and_the_write_stands(verify):
    item = verify["install"]({"auto": RuntimeError("no frame")})
    out = json.loads(color_assist.cutmaster_color_assist(apply=True))
    assert out["applied"] is True and item.set_calls
    v = out["verification"]
    assert v["visible_change"] == "inconclusive" and "no frame" in v["inconclusive_reason"]
    assert v["grade_flags"].startswith("unavailable")


def test_on_21_2_1_both_routes_are_taken_and_a_disagreement_is_reported(verify, monkeypatch):
    monkeypatch.setattr(color_assist, "_on_build_21_2_1", lambda: True)
    item = verify["install"]({"auto": b"BEFORE", "still": b"AFTER"})
    _set_stored(item, IDENTITY)
    v = json.loads(color_assist.cutmaster_color_assist(apply=True))["verification"]
    assert [c[0] for c in verify["capture"].calls] == ["auto", "still"]
    assert v["frames"]["auto"]["identical"] is True and v["frames"]["still"]["identical"] is False
    assert v["visible_change"] == "inconclusive"
    assert v["routes_differ"] == {"auto": "inconclusive", "still": True}


def test_on_21_2_1_agreeing_routes_report_no_disagreement(verify, monkeypatch):
    monkeypatch.setattr(color_assist, "_on_build_21_2_1", lambda: True)
    item = verify["install"]({"auto": b"AFTER", "still": b"AFTER"})
    _set_stored(item, IDENTITY)
    v = json.loads(color_assist.cutmaster_color_assist(apply=True))["verification"]
    assert v["visible_change"] is True and "routes_differ" not in v


def test_a_severe_flag_recommends_a_revert_and_never_reverts(verify, monkeypatch):
    monkeypatch.setattr(
        color_assist,
        "_assess_frame",
        lambda after, before: {
            "grade_flags": [{"id": "clipped", "detail": "9% at white", "remedy": "soften"}],
            "recommend_revert": True,
        },
    )
    item = verify["install"]({"auto": b"AFTER"})
    _set_stored(item, IDENTITY)
    out = json.loads(color_assist.cutmaster_color_assist(apply=True))
    v = out["verification"]
    assert v["recommend_revert"] is True and v["grade_flags"][0]["remedy"] == "soften"
    assert "previous_cdl" in v["undo"] and len(item.set_calls) == 1  # one write: nothing reverted


def test_nothing_is_verified_when_nothing_was_applied(verify):
    item = verify["install"]({"auto": b"AFTER"}, CdlItem("c1", name="c", refuse=True))
    out = json.loads(color_assist.cutmaster_color_assist(apply=True))
    assert out["applied"] is False and "verification" not in out
    assert verify["capture"].calls == [] and item.set_calls


def test_without_apply_no_frame_is_exported_again(verify):
    verify["install"]({"auto": b"AFTER"})
    out = json.loads(color_assist.cutmaster_color_assist())
    assert "verification" not in out and verify["capture"].calls == []


def test_match_to_reference_is_verified_too(verify, tmp_path):
    item = verify["install"]({"auto": b"AFTER"})
    _set_stored(item, IDENTITY)
    ref = tmp_path / "ref.png"
    ref.write_bytes(b"png")
    out = json.loads(color_assist.cutmaster_match_to_reference(str(ref), apply=True))
    assert out["applied"] is True and out["verification"]["visible_change"] is True


def test_the_assessment_is_l4s_assess_grade_on_after_against_before(monkeypatch):
    from cutmaster_ai.workflows import grade_qc

    calls = []

    def fake(**kw):
        calls.append(kw)
        return {
            "acceptable": False,
            "flags": [
                {"id": "milky", "detail": "d", "remedy": "r"},
                {"id": "noisy", "detail": "d", "remedy": "r"},
            ],
        }

    monkeypatch.setattr(grade_qc, "assess_grade", fake)
    out = color_assist._assess_frame("after.jpg", "before.jpg")
    assert calls == [{"graded_path": "after.jpg", "source_path": "before.jpg"}]
    assert [f["id"] for f in out["grade_flags"]] == ["milky", "noisy"]
    assert out["recommend_revert"] is True  # milky is severe, noisy alone is not
    fake2 = lambda **kw: {"flags": [{"id": "noisy"}]}  # noqa: E731
    monkeypatch.setattr(grade_qc, "assess_grade", fake2)
    assert color_assist._assess_frame("a", "b")["recommend_revert"] is False


def test_a_missing_qc_extra_is_stated_not_raised(monkeypatch):
    from cutmaster_ai.utils.image_qc import ImageQcError
    from cutmaster_ai.workflows import grade_qc

    def boom(**kw):
        raise ImageQcError("numpy is not installed; pip install 'cutmaster-ai[qc]'")

    monkeypatch.setattr(grade_qc, "assess_grade", boom)
    out = color_assist._assess_frame("a", "b")
    assert out["grade_flags"].startswith("unavailable") and "numpy" in out["grade_flags"]
    assert out["recommend_revert"] is False


# ---------------------------------------------------------------------------
# W-004 deterministic first pass in match_to_reference
# ---------------------------------------------------------------------------

PLAN = {
    "slope": [1.1, 1.0, 0.9],
    "offset": [0.02, 0.0, -0.01],
    "power": [1.0, 1.0, 1.0],
    "saturation": 1.0,
    "confidence": {"band": "high"},
    "scope": "END POINTS ONLY",
    "status": "unverified",
}


@pytest.fixture
def match(verify, monkeypatch, tmp_path):
    monkeypatch.setattr(color_assist, "_deterministic_plan", lambda f, r: (dict(PLAN), "used"))
    ref = tmp_path / "ref.png"
    ref.write_bytes(b"png")
    verify["ref"] = str(ref)
    return verify


def test_the_plan_is_composed_with_the_residual_into_one_cdl(match):
    match["advice"] = _advice(
        slope=[1.05, 1.0, 1.0], offset=[0.01, 0.0, 0.0], power=[1.0, 1.0, 1.1], saturation=1.2
    )
    item = match["install"]({"auto": b"AFTER"})
    _set_stored(item, IDENTITY)
    out = json.loads(color_assist.cutmaster_match_to_reference(match["ref"], apply=True))
    assert out["deterministic_pass"] == "used" and out["plan"]["status"] == "unverified"
    assert out["residual"]["Slope"] == "1.05 1 1"
    # slope = plan * residual; offset = plan_offset * residual_slope + residual_offset
    assert out["cdl_parsed"]["Slope"] == "1.155 1 0.9"
    assert out["cdl_parsed"]["Offset"] == "0.031 0 -0.01"
    assert out["cdl_parsed"]["Power"] == "1 1 1.1" and out["cdl_parsed"]["Saturation"] == "1.2"
    assert item.set_calls[0]["Slope"] == "1.155 1 0.9"  # the combined CDL is what is written
    assert out["applied"] is True and out["verification"]["visible_change"] is True


def test_the_prompt_asks_for_the_residual_only(match):
    match["install"]({"auto": b"AFTER"})
    color_assist.cutmaster_match_to_reference(match["ref"])
    prompt = match["prompt"]
    assert "RESIDUAL" in prompt and "slope 1.1 1 0.9" in prompt and "identity" in prompt
    assert "Do not repeat it" in prompt


def test_without_a_plan_the_single_model_call_is_unchanged(verify, monkeypatch, tmp_path):
    monkeypatch.setattr(
        color_assist,
        "_deterministic_plan",
        lambda f, r: (None, "unavailable (install the qc extra)"),
    )
    ref = tmp_path / "ref.png"
    ref.write_bytes(b"png")
    verify["install"]({"auto": b"AFTER"})
    out = json.loads(color_assist.cutmaster_match_to_reference(str(ref)))
    assert out["deterministic_pass"] == "unavailable (install the qc extra)"
    assert "plan" not in out and "residual" not in out
    assert "RESIDUAL" not in verify["prompt"]
    assert out["cdl_parsed"]["Slope"] == "1.05 1 0.95"


def test_a_combined_cdl_outside_the_safe_range_is_reported_and_not_written(match):
    match["advice"] = _advice(slope=[1.6, 1.0, 1.0])  # 1.1 * 1.6 = 1.76 > 1.6
    item = match["install"]({"auto": b"AFTER"})
    out = json.loads(color_assist.cutmaster_match_to_reference(match["ref"], apply=True))
    assert out["applied"] is False and "outside the safe ranges" in out["apply_error"]
    assert any("combined CDL" in w for w in out["cdl_warnings"])
    assert not item.set_calls and "verification" not in out


def test_the_planner_is_asked_for_the_current_frame_against_the_reference(monkeypatch, tmp_path):
    from cutmaster_ai.workflows import grade_qc

    seen = {}

    def planner(reference_path, frames=None, **kw):
        seen["ref"], seen["frames"] = reference_path, frames
        seen["bytes"] = _read(frames[0]["image_path"])
        return {
            "plans": [{"cdl_model": dict(PLAN), "confidence": {"band": "medium"}, "scope": "s"}]
        }

    monkeypatch.setattr(grade_qc, "plan_reference_match_from_frames", planner)
    plan, status = color_assist._deterministic_plan(b"FRAME", "/some/ref.png")
    assert status == "used" and plan["slope"] == [1.1, 1.0, 0.9] and plan["scope"] == "s"
    assert seen["ref"] == "/some/ref.png" and seen["bytes"] == b"FRAME"
    assert seen["frames"][0]["name"] == "current frame"


@pytest.mark.parametrize(
    ("found", "expect"),
    [
        ({"plans": [], "unmatched": [{"reason": "frame did not decode"}]}, "frame did not decode"),
        ({"plans": [], "unmatched": []}, "nothing was matched"),
        (
            {
                "plans": [
                    {"cdl_model": dict(PLAN), "confidence": {"band": "low", "reason": "far apart"}}
                ]
            },
            "skipped (low confidence: far apart)",
        ),
        ({"plans": [{"cdl_model": {"slope": [1]}, "confidence": {}}]}, "no CDL"),
    ],
)
def test_the_deterministic_pass_steps_aside_and_says_why(monkeypatch, found, expect):
    from cutmaster_ai.workflows import grade_qc

    monkeypatch.setattr(grade_qc, "plan_reference_match_from_frames", lambda *a, **k: found)
    plan, status = color_assist._deterministic_plan(b"F", "/r.png")
    assert plan is None and expect in status


def test_a_planner_that_raises_never_fails_the_match(monkeypatch):
    from cutmaster_ai.utils.image_qc import ImageQcError
    from cutmaster_ai.workflows import grade_qc

    def boom(*a, **k):
        raise ImageQcError("numpy is not installed")

    monkeypatch.setattr(grade_qc, "plan_reference_match_from_frames", boom)
    plan, status = color_assist._deterministic_plan(b"F", "/r.png")
    assert plan is None and status.startswith("unavailable") and "numpy" in status


def test_compose_is_exact_for_a_power_one_plan():
    residual = _advice(slope=[0.9, 1.0, 1.1], offset=[0.0, 0.05, -0.02], saturation=0.9)
    out = color_assist._compose(PLAN, residual)
    assert out.slope == pytest.approx([0.99, 1.0, 0.99])
    # offset = plan_offset * residual_slope + residual_offset, per channel
    assert out.offset[0] == pytest.approx(0.02 * 0.9 + 0.0)
    assert out.offset[1] == pytest.approx(0.0 * 1.0 + 0.05)
    assert out.offset[2] == pytest.approx(-0.01 * 1.1 - 0.02)
    assert out.power == residual.power and out.saturation == pytest.approx(0.9)
