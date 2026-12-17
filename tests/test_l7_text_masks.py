# ruff: noqa: F811 - the matting tests' fixtures are imported by name and used as arguments
"""L7-O-014: masks from words, offline.

No torch and no weights: the detector and SAM are replaced by fakes. The prompt-frame decode, the
overlay, the matte writer and the job run against real ffmpeg and PIL on synthetic video.
"""

from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path

import pytest
from test_l7_matting import (  # noqa: F401 - fixtures used by name
    FakeSam,
    fake_sam,
    make_video,
    out_root,
    sam_calls,
    shot,
    wait_for,
)

from cutmaster_ai.errors import InvalidAddress
from cutmaster_ai.utils import detect, jobs
from cutmaster_ai.workflows import matting

pytestmark = pytest.mark.skipif(
    subprocess.run(["which", "ffmpeg"], capture_output=True).returncode != 0,
    reason="needs ffmpeg and ffprobe",
)

D = detect.Detection


class FakeDetector:
    """Stands in for ``detect.Detector``: scripted boxes per label, filtered by the floor asked."""

    instances: list = []
    script: dict = {}

    def __init__(self, name, device, fail_on=()):
        self.name, self.device, self.fail_on, self.calls = name, device, fail_on, []
        FakeDetector.instances.append(self)

    def detect(self, frame, queries, floor):
        if self.device in self.fail_on:
            raise RuntimeError(f"{self.device} op not supported")
        self.calls.append({"shape": frame.shape, "queries": list(queries), "floor": floor})
        return sorted(
            (
                D(q, score, tuple(box))
                for q in queries
                for score, box in FakeDetector.script.get(q, [])
                if score >= floor
            ),
            key=lambda d: -d.score,
        )

    def close(self):
        pass


@pytest.fixture
def fake_detector(monkeypatch):
    FakeDetector.instances, FakeDetector.script = [], {}
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")  # nothing in the offline suite may download weights
    monkeypatch.setattr(detect, "load_detector", lambda name, device: FakeDetector(name, device))
    monkeypatch.setattr(
        detect, "pick_device", lambda request="auto": "cpu" if request == "auto" else request
    )
    return FakeDetector


@pytest.fixture
def seg_shot(shot, out_root, fake_detector):
    shot.out = out_root / "mattes"
    return shot


def run_text(shot, objects, **kw):
    return matting.segment_object(
        **{"source": "item-plate", "objects": objects, "output_dir": str(shot.out), **kw}
    )


PHONE = {"name": "phone", "text": "a phone"}
HAND = {"name": "hand", "text": "a hand"}


# ---------------------------------------------------------------------------
# Choosing a detector and boxes
# ---------------------------------------------------------------------------


def test_detector_names_map_to_models_and_each_has_its_own_cut():
    owl = detect.detector_info("owlv2")
    assert owl["model"] == "google/owlv2-base-patch16-ensemble" and owl["licence"] == "Apache-2.0"
    assert detect.detector_info("")["name"] == "owlv2"
    gd = detect.detector_info("grounding-dino-tiny")
    assert gd["model"] == "IDEA-Research/grounding-dino-tiny" and gd["min_score"] > owl["min_score"]
    assert detect.licence_note(owl) is None
    custom = detect.detector_info("someone/owlv2-finetune")
    assert custom["family"] == "owlv2" and "model card" in custom["licence"]
    assert "check its licence" in detect.licence_note(custom)
    for bad in ("yolo", "someone/resnet", "-x/owlv2"):
        with pytest.raises(InvalidAddress, match="detector must be"):
            detect.detector_info(bad)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"matches": "some"}, "matches"),
        ({"min_score": 1.5}, "min_score"),
        ({"min_score": "high"}, "min_score"),
        ({"detector": "yolo"}, "detector"),
    ],
)
def test_bad_options_are_refused(kwargs, message):
    with pytest.raises(InvalidAddress, match=message):
        detect.check_options(**{"detector": "owlv2", "min_score": 0.0, "matches": "best", **kwargs})


def test_nms_collapses_overlapping_boxes_of_one_label_only():
    dets = [
        D("a hand", 0.9, (0, 0, 100, 100)),
        D("a hand", 0.5, (5, 5, 100, 100)),  # the same hand again
        D("a hand", 0.4, (300, 0, 400, 100)),  # a second hand
        D("a phone", 0.8, (0, 0, 100, 100)),  # another label on the same pixels stays
    ]
    kept = detect.nms(dets)
    assert [(d.label, d.score) for d in kept] == [
        ("a hand", 0.9),
        ("a phone", 0.8),
        ("a hand", 0.4),
    ]


def test_select_splits_matches_from_near_misses():
    dets = [
        D("a dog", 0.30, (0, 0, 9, 9)),
        D("a dog", 0.12, (50, 50, 60, 60)),
        D("a cat", 0.9, (0, 0, 9, 9)),
    ]
    ok, below = detect.select(dets, "a dog", 0.25)
    assert [d.score for d in ok] == [0.30] and [d.score for d in below] == [0.12]


# ---------------------------------------------------------------------------
# Text objects through the tool
# ---------------------------------------------------------------------------


def test_text_objects_become_sam_box_prompts_and_the_overlay_is_saved(seg_shot, fake_detector):
    fake_detector.script = {
        "a phone": [(0.78, (40, 20, 90, 70))],
        "a hand": [(0.31, (20, 40, 100, 90)), (0.06, (0, 0, 10, 10))],  # 2nd is under the cut
    }
    started = run_text(seg_shot, [PHONE, HAND], output="gray")
    assert started["detector"]["name"] == "owlv2" and started["detector"]["licence"] == "Apache-2.0"
    assert started["detector"]["min_score"] == 0.10
    snap = wait_for(started["job_id"])
    assert snap["state"] == "done", snap.get("error")
    res = snap["result"]
    assert [m["object"] for m in res["mattes"]] == ["phone", "hand"]
    boxes = {tuple(c["box"]) for c in sam_calls()}
    assert boxes == {(40.0, 20.0, 90.0, 70.0), (20.0, 40.0, 100.0, 90.0)}
    assert all(c["points"] == [] for c in sam_calls())  # a detector box carries no point
    by = {d["object"]: d for d in res["detections"]}
    assert by["phone"]["status"] == "matched" and by["phone"]["used"][0]["score"] == 0.78
    assert by["phone"]["used"][0]["box"] == [40.0, 20.0, 90.0, 70.0]
    assert by["phone"]["prompt_frame"] == 0 and by["phone"]["near_misses"] == []
    overlay = by["phone"]["overlay"]
    assert overlay == by["hand"]["overlay"] and overlay.endswith("-detect-f0.png")
    assert Path(overlay).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert res["detector"]["model"].endswith("owlv2-base-patch16-ensemble")
    assert res["detector"]["device"] == "cpu" and res["seconds"]["detect"] >= 0
    # the hand scored 0.31, above OWLv2's low line of 0.20: nothing to warn about
    assert res["warnings"] == []


def test_the_detector_sees_the_prompt_frame_not_the_first_frame(seg_shot, fake_detector):
    fake_detector.script = {"a phone": [(0.8, (40, 20, 90, 70))]}
    objects = [{**PHONE, "frame": 6}]
    res = wait_for(run_text(seg_shot, objects, first_frame=2, last_frame=8)["job_id"])["result"]
    assert res["detections"][0]["prompt_frame"] == 6
    assert res["detections"][0]["overlay"].endswith("-detect-f6.png")
    assert sam_calls()[0]["ref"] == 4  # frame 6 of the item, 4 into the range that starts at 2
    assert fake_detector.instances[0].calls[0]["queries"] == ["a phone"]


def test_no_match_skips_that_object_and_says_how_close_it_came(seg_shot, fake_detector):
    fake_detector.script = {"a phone": [(0.78, (40, 20, 90, 70))], "a dog": [(0.06, (1, 1, 9, 9))]}
    res = wait_for(run_text(seg_shot, [PHONE, {"name": "dog", "text": "a dog"}])["job_id"])[
        "result"
    ]
    assert [m["object"] for m in res["mattes"]] == ["phone"]
    dog = next(d for d in res["detections"] if d["object"] == "dog")
    assert dog["status"] == "no_match" and dog["used"] == []
    assert dog["near_misses"][0]["score"] == 0.06
    warning = next(w for w in res["warnings"] if w.startswith("dog:"))
    assert "no match" in warning and "0.06" in warning and "min_score" in warning


def test_when_nothing_matches_no_sam_pass_runs_and_the_job_still_reports(seg_shot, fake_detector):
    res = wait_for(run_text(seg_shot, [HAND])["job_id"])["result"]
    assert res["mattes"] == [] and res["debug_sheet"] is None
    assert res["detections"][0]["status"] == "no_match"
    assert Path(res["detections"][0]["overlay"]).is_file()
    assert any("nothing was segmented" in w for w in res["warnings"])
    assert FakeSam.instances == []  # SAM never loaded


def test_several_matches_use_the_best_and_list_the_rest(seg_shot, fake_detector):
    fake_detector.script = {"a hand": [(0.55, (10, 40, 60, 90)), (0.30, (70, 40, 120, 90))]}
    res = wait_for(run_text(seg_shot, [HAND])["job_id"])["result"]
    hand = res["detections"][0]
    assert hand["status"] == "multiple" and hand["used"][0]["score"] == 0.55
    assert [a["score"] for a in hand["also_found"]] == [0.3]
    assert [m["object"] for m in res["mattes"]] == ["hand"]
    assert sam_calls()[0]["box"] == (10.0, 40.0, 60.0, 90.0)
    assert any("2 boxes match" in w and "0.30" in w for w in res["warnings"])


def test_matches_all_makes_one_matte_per_box(seg_shot, fake_detector):
    fake_detector.script = {"a hand": [(0.55, (10, 40, 60, 90)), (0.30, (70, 40, 120, 90))]}
    res = wait_for(run_text(seg_shot, [HAND], matches="all")["job_id"])["result"]
    assert [m["object"] for m in res["mattes"]] == ["hand-1", "hand-2"]
    assert [u["object"] for u in res["detections"][0]["used"]] == ["hand-1", "hand-2"]
    assert res["detections"][0]["also_found"] == []
    assert not any("boxes match" in w for w in res["warnings"])


def test_a_low_score_is_reported_not_hidden(seg_shot, fake_detector):
    fake_detector.script = {"a hand": [(0.14, (10, 40, 60, 90))]}
    res = wait_for(run_text(seg_shot, [HAND])["job_id"])["result"]
    assert [m["object"] for m in res["mattes"]] == ["hand"]  # above the 0.10 cut, so it is used
    assert any("0.14" in w and "low" in w for w in res["warnings"])


def test_min_score_and_detector_choice_change_the_cut(seg_shot, fake_detector):
    fake_detector.script = {"a hand": [(0.30, (10, 40, 60, 90))]}
    res = wait_for(run_text(seg_shot, [HAND], min_score=0.5)["job_id"])["result"]
    assert res["detections"][0]["status"] == "no_match" and res["detector"]["min_score"] == 0.5
    res = wait_for(run_text(seg_shot, [HAND], detector="grounding-dino-tiny")["job_id"])["result"]
    assert res["detector"]["name"] == "grounding-dino-tiny" and res["detector"]["min_score"] == 0.4
    assert res["detections"][0]["status"] == "no_match"  # 0.30 is under Grounding DINO's 0.40


def test_text_and_box_objects_mix_and_points_refine_a_text_box(seg_shot, fake_detector):
    fake_detector.script = {"a hand": [(0.55, (10, 40, 60, 90))]}
    objects = [
        {"name": "phone", "box": [30, 20, 90, 70], "points": [[60, 45]]},
        {**HAND, "points": [[30, 60], [50, 50, 0]]},
    ]
    res = wait_for(run_text(seg_shot, objects)["job_id"])["result"]
    assert [m["object"] for m in res["mattes"]] == ["phone", "hand"]
    hand_call = next(c for c in sam_calls() if c["box"] == (10.0, 40.0, 60.0, 90.0))
    assert hand_call["points"] == [[30.0, 60.0], [50.0, 50.0]] and hand_call["labels"] == [1, 0]
    assert [d["object"] for d in res["detections"]] == ["hand"]  # only text objects are detected


def test_a_box_only_run_never_loads_the_detector(seg_shot, fake_detector):
    objects = [{"name": "phone", "box": [30, 20, 90, 70], "points": [[60, 45]]}]
    started = run_text(seg_shot, objects)
    assert "detector" not in started
    res = wait_for(started["job_id"])["result"]
    assert "detections" not in res and fake_detector.instances == []


def test_boxes_are_scaled_to_the_files_pixels(tmp_path, fake_detector):
    path = make_video(tmp_path / "big.mp4", frames=3, size="256x192")
    fake_detector.script = {"a phone": [(0.8, (10, 20, 60, 70))]}  # in the 128x96 detector frame
    out = detect.locate(
        path,
        [{"name": "phone", "text": "a phone", "file_frame": 1}],
        max_dimension=128,
        out_dir=str(tmp_path / "o"),
    )
    assert fake_detector.instances[0].calls[0]["shape"][:2] == (96, 128)
    assert out.per_object["phone"]["matches"][0].box == (20.0, 40.0, 120.0, 140.0)
    assert Path(out.overlays[1]).is_file()


def test_a_failure_on_mps_is_repeated_on_cpu_and_a_cpu_failure_is_not_hidden(
    tmp_path, monkeypatch, fake_detector
):
    path = make_video(tmp_path / "v.mp4", frames=3)
    item = [{"name": "p", "text": "a phone", "file_frame": 0}]
    fake_detector.script = {"a phone": [(0.8, (10, 20, 60, 70))]}
    monkeypatch.setattr(detect, "pick_device", lambda request="auto": "mps")
    monkeypatch.setattr(detect, "load_detector", lambda n, d: FakeDetector(n, d, fail_on=("mps",)))
    out = detect.locate(path, item)
    assert out.device == "cpu" and "mps failed" in out.notes[0]
    monkeypatch.setattr(detect, "pick_device", lambda request="auto": "cpu")
    monkeypatch.setattr(detect, "load_detector", lambda n, d: FakeDetector(n, d, fail_on=("cpu",)))
    with pytest.raises(RuntimeError, match="cpu op"):
        detect.locate(path, item)


def test_a_range_past_the_end_is_refused_before_the_detector_loads(tmp_path, fake_detector):
    path = make_video(tmp_path / "v.mp4", frames=3)
    with pytest.raises(InvalidAddress, match="only"):
        detect.locate(path, [{"name": "p", "text": "a phone", "file_frame": 7}])
    assert fake_detector.instances == []


@pytest.mark.parametrize(
    "objects, kwargs, message",
    [
        ([{"name": "p", "text": "a phone", "box": [1, 1, 9, 9]}], {}, "not both"),
        ([{"name": "p", "text": "  "}], {}, "short phrase"),
        ([{"name": "p", "text": 5}], {}, "short phrase"),
        ([{"name": "p", "text": "x" * 201}], {}, "short phrase"),
        ([PHONE, {"name": "phone", "text": "a hand"}], {}, "unique"),
        ([PHONE], {"detector": "yolo"}, "detector"),
        ([PHONE], {"matches": "two"}, "matches"),
        ([PHONE], {"min_score": 2}, "min_score"),
        ([{"name": "p", "txt": "a phone"}], {}, "unknown key"),
    ],
)
def test_bad_text_calls_are_refused_before_a_job_starts(seg_shot, objects, kwargs, message):
    before = len(jobs.list_jobs())
    with pytest.raises(InvalidAddress, match=message):
        run_text(seg_shot, objects, **kwargs)
    assert len(jobs.list_jobs()) == before and FakeDetector.instances == []


def test_the_tool_description_teaches_text_prompts():
    import cutmaster_ai  # noqa: F401
    from cutmaster_ai.config import mcp

    tool = {t.name: t for t in asyncio.run(mcp.list_tools())}["cutmaster_segment_object"]
    text = tool.description
    assert "Masks from words" in text and "OWLv2" in text and "overlay" in text
    assert {"detector", "min_score", "matches"} <= set(tool.parameters["properties"])


# ---------------------------------------------------------------------------
# Review fixes: names, points, boxes, pins, and the detector's own arithmetic
# ---------------------------------------------------------------------------


def test_matches_all_names_that_clash_with_a_user_name_are_refused_before_the_detector(
    seg_shot, fake_detector
):
    objects = [HAND, {"name": "hand-1", "box": [1, 1, 9, 9]}]
    with pytest.raises(InvalidAddress, match=r"hand-1.*clashes"):
        run_text(seg_shot, objects, matches="all")
    assert fake_detector.instances == []
    run_text(seg_shot, objects, matches="best")  # the same names are fine when no split happens


def test_a_clash_found_only_after_the_split_is_named_before_sam_runs(seg_shot, fake_detector):
    # two text objects whose splits collide: "a" -> a-1, a-2 and a literal "a-2" text object
    fake_detector.script = {"a hand": [(0.55, (10, 40, 60, 90)), (0.30, (70, 40, 120, 90))]}
    with pytest.raises(matting.InvalidAddress, match=r"\['hand-1'\]"):
        matting._check_names(["hand-1", "hand-2", "hand-1"])


def test_with_matches_all_each_point_goes_only_with_the_box_that_holds_it(seg_shot, fake_detector):
    fake_detector.script = {"a hand": [(0.55, (10, 40, 60, 90)), (0.30, (70, 40, 120, 90))]}
    hand = {**HAND, "points": [[30, 60], [100, 60, 0], [5, 5]]}  # in box 1, in box 2, in neither
    res = wait_for(run_text(seg_shot, [hand], matches="all")["job_id"])["result"]
    by_box = {c["box"]: c for c in sam_calls()}
    assert by_box[(10.0, 40.0, 60.0, 90.0)]["points"] == [[30.0, 60.0]]
    assert by_box[(70.0, 40.0, 120.0, 90.0)]["points"] == [[100.0, 60.0]]
    assert by_box[(70.0, 40.0, 120.0, 90.0)]["labels"] == [0]
    assert any("1 point(s) fall inside none" in w for w in res["warnings"])


def test_a_zero_area_box_is_not_a_match():
    dets = [
        D("a hand", 0.9, (5, 5, 5, 40)),
        D("a hand", 0.8, (5, 5, 5.4, 40)),
        D("a hand", 0.3, (1, 1, 9, 9)),
    ]
    ok, below = detect.select(dets, "a hand", 0.1)
    assert [d.score for d in ok] == [0.3] and below == []


def test_two_objects_with_one_phrase_are_warned_about(seg_shot, fake_detector):
    fake_detector.script = {"a hand": [(0.55, (10, 40, 60, 90))]}
    objects = [{"name": "left", "text": "a hand"}, {"name": "right", "text": "a hand"}]
    res = wait_for(run_text(seg_shot, objects)["job_id"])["result"]
    assert sum("use the phrase 'a hand'" in w for w in res["warnings"]) == 2
    assert [m["object"] for m in res["mattes"]] == ["left", "right"]


def test_named_detectors_are_pinned_to_a_revision_and_a_custom_id_is_not():
    for name in ("owlv2", "grounding-dino-tiny", "grounding-dino-base"):
        assert len(detect.detector_info(name)["revision"]) == 40
    assert detect.detector_info("someone/owlv2-finetune")["revision"] is None


class _Inputs(dict):
    input_ids = "ids"

    def to(self, _device):
        return self


class _Torch:
    @staticmethod
    def inference_mode():
        import contextlib

        return contextlib.nullcontext()


class _Processor:
    def __init__(self, box):
        self.box, self.target = box, None

    def __call__(self, **kwargs):
        return _Inputs(kwargs)

    def post_process_grounded_object_detection(self, out, *a, target_sizes=None, **kw):
        import numpy as np

        self.target = target_sizes
        return [
            {
                "text_labels": ["a phone"],
                "scores": np.array([0.9]),
                "boxes": np.array([self.box], dtype=np.float32),
            }
        ]


def make_detector(family, box):
    det = object.__new__(detect.Detector)
    det.torch, det.device, det.model = _Torch(), "cpu", lambda **kw: None
    det.info = {"family": family}
    det.processor = _Processor(box)
    return det


def test_owlv2_boxes_are_read_in_the_padded_square_and_clipped_to_the_frame():
    np = pytest.importorskip("numpy")
    pytest.importorskip("PIL")
    det = make_detector("owlv2", (5, 2, 40, 28))  # a 30 x 20 frame is padded to 30 x 30
    (found,) = det.detect(np.zeros((20, 30, 3), np.uint8), ["a phone"], 0.1)
    assert det.processor.target == [(30, 30)]  # the longer side, both ways
    assert found.box == (5.0, 2.0, 30.0, 20.0)  # past the frame in the padding: clipped


def test_grounding_dino_is_given_height_then_width():
    np = pytest.importorskip("numpy")
    pytest.importorskip("PIL")
    det = make_detector("grounding-dino", (5, 2, 25, 18))
    (found,) = det.detect(np.zeros((20, 30, 3), np.uint8), ["a phone"], 0.1)
    assert det.processor.target == [(20, 30)] and found.box == (5.0, 2.0, 25.0, 18.0)


def test_names_that_differ_only_by_case_are_refused_before_a_job_starts(seg_shot, fake_detector):
    before = len(jobs.list_jobs())
    with pytest.raises(InvalidAddress, match="ignoring case"):
        run_text(seg_shot, [{"name": "Cup", "text": "a cup"}, {"name": "cup", "text": "a cup"}])
    with pytest.raises(InvalidAddress, match=r"hand-1.*clashes"):
        run_text(seg_shot, [HAND, {"name": "HAND-1", "box": [1, 1, 9, 9]}], matches="all")
    assert len(jobs.list_jobs()) == before and fake_detector.instances == []
    with pytest.raises(matting.InvalidAddress, match="Cup"):
        matting._check_names(["Cup", "cup"])
