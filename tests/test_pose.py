# ruff: noqa: F811 - the matting tests' fixtures are imported by name and used as arguments
"""Rotomation slice 1: 2D body pose (``cutmaster_track_body``, ``cutmaster_attach_joint``), offline.

No torch model, no weights: the person detector and tracker and the ViTPose estimator are replaced by
fakes that return scripted boxes and keypoints. Decoding, the overlay writer, the contact sheet and
the job run against real ffmpeg and PIL on synthetic video; Fusion is a fake comp. The real models run
in the last tests, behind ``CUTMASTER_REAL_MODELS=1``.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import time
import tomllib
from pathlib import Path

import numpy as np
import pytest
from test_l7_matting import (  # noqa: F401 - fixtures used by name
    SourceClip,
    decode_gray,
    fake_sam,
    make_video,
    out_root,
    shot,
    wait_for,
)

from cutmaster_ai.errors import InvalidAddress, WriteNotApplied
from cutmaster_ai.utils import (
    jobs,
    machine,
    matte,
    model_register,
    pose,
    pose_draw,
    reframe,
)
from cutmaster_ai.workflows import body_track

ROOT = Path(__file__).resolve().parent.parent

needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs ffmpeg and ffprobe"
)


# ---------------------------------------------------------------------------
# Names and overlay specs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, index",
    [
        ("right_wrist", 10),
        ("right wrist", 10),
        ("Right-Wrist", 10),
        ("r_wrist", 10),
        ("left hand", 9),
        ("nose", 0),
        ("head", 0),
        ("left_ankle", 15),
        ("foot_right", 16),
        ("tail", None),
    ],
)
def test_joint_names_are_read_loosely(name, index):
    if index is None:
        with pytest.raises(InvalidAddress, match="unknown joint"):
            pose.joint_index(name)
    else:
        assert pose.joint_index(name) == index


def test_a_joint_without_a_side_is_refused_not_guessed():
    with pytest.raises(InvalidAddress):
        pose.joint_index("wrist")


def test_overlay_specs():
    assert pose_draw.parse_overlay("skeleton")["style"] == "skeleton"
    assert pose_draw.parse_overlay("")["style"] == "skeleton"
    assert pose_draw.parse_overlay("none")["joints"] == []
    glow = pose_draw.parse_overlay("glow:right_wrist,left wrist")
    assert glow["style"] == "glow" and glow["joints"] == [10, 9]
    assert pose_draw.parse_overlay("trail:nose")["names"] == ["nose"]
    for bad in ("glow", "sparkle:nose", "skeleton:nose", "trail:elbow"):
        with pytest.raises(InvalidAddress):
            pose_draw.parse_overlay(bad)


def test_register_and_loader_agree_on_the_pinned_models():
    rows = {m.id: m for m in model_register.feature_models("pose")}
    assert set(rows) == set(pose.MODELS)
    for mid, (repo, revision, _plus) in pose.MODELS.items():
        assert rows[mid].repo == repo and rows[mid].revision == revision, mid
        assert rows[mid].licence == "Apache-2.0" and rows[mid].commercial_use
    assert rows[pose.DEFAULT_MODEL].default and sum(m.default for m in rows.values()) == 1
    assert pose.model_id_of("auto") == "vitpose-base"
    with pytest.raises(InvalidAddress):
        pose.model_id_of("vitpose-huge")


def test_the_body_extra_is_installable_and_its_floors_match_pyproject():
    with open(ROOT / "pyproject.toml", "rb") as fh:
        extras = tomllib.load(fh)["project"]["optional-dependencies"]
    assert "cutmaster-ai[reframe]" in extras["body"]
    reqs = {dist: floor for _m, dist, floor in machine.EXTRA_REQUIREMENTS["body"]}
    assert reqs["transformers"] == "4.56" and reqs["torch"] == "2.4"
    assert "body" in machine._TORCH_EXTRAS


def test_the_tools_are_registered_classed_and_given_to_the_vfx_agent():
    from cutmaster_ai import config
    from cutmaster_ai.safety import classes

    tools = {t for t in _tool_names(config.mcp)}
    assert {"cutmaster_track_body", "cutmaster_attach_joint"} <= tools
    for name in ("track_body", "attach_joint"):
        assert classes.classify(name).cls == "write", name
    text = (ROOT / "scripts" / "gen_agent_tools.py").read_text()
    assert text.count('"track_body"') >= 2 and text.count('"attach_joint"') >= 2


def _tool_names(mcp):
    import asyncio

    async def go():
        return [t.name for t in await mcp.list_tools()]

    return asyncio.run(go())


# ---------------------------------------------------------------------------
# Smoothing and numbers
# ---------------------------------------------------------------------------


def _track(n=30, noise=2.0, seed=1, hide=None):
    rng = np.random.default_rng(seed)
    tr = pose.BodyTrack(1, 0, 1)
    for f in range(n):
        base = np.stack([[100 + 4 * f + 10 * j, 50 + 6 * j] for j in range(17)]).astype(float)
        tr.frames.append(f)
        tr.xy_raw.append(base + rng.normal(0, noise, base.shape))
        sc = np.full(17, 0.9)
        if hide and f in hide:
            sc[10] = 0.05
            tr.xy_raw[-1][10] = [999, 999]  # a wild guess on a joint the model does not see
        tr.score.append(sc)
    return tr


def test_smoothing_reduces_jitter_and_fills_every_frame():
    tr = _track(noise=3.0)
    tr.frames = list(range(0, 60, 2))  # analysed every second frame
    tr.xy_raw, tr.score = tr.xy_raw[:30], tr.score[:30]
    out = pose.smooth_tracks([tr], 24.0, step=2)
    assert tr.span == (0, 58) and tr.xy.shape == (59, 17, 2) and tr.conf.shape == (59, 17)
    assert out["after"] < out["before"]
    assert tr.conf[1, 3] == pytest.approx(0.9)  # an in-between frame carries the interpolated score


def test_a_hidden_joint_is_interpolated_not_trusted():
    tr = _track(noise=0.0, hide={10, 11, 12})
    pose.smooth_tracks([tr], 24.0)
    assert float(tr.xy[11, 10, 0]) < 400  # not the 999 guess
    # the gap is bridged between the seen frames at 9 and 13 (x = 100 + 4 f + 100)
    assert float(tr.xy[11, 10, 0]) == pytest.approx(100 + 4 * 11 + 100, abs=6)
    assert tr.conf[11, 10] < pose.MIN_SCORE  # and it is still known to be a guess


def test_a_gap_is_not_filled_with_an_invented_pose():
    tr = _track(n=11, noise=0.0)
    tail = _track(n=11, noise=0.0)
    tr.frames = list(range(11)) + list(range(30, 41))  # the person is lost on 11..29
    tr.xy_raw, tr.score = tr.xy_raw + tail.xy_raw, tr.score + tail.score
    pose.smooth_tracks([tr], 24.0)
    assert tr.span == (0, 40) and tr.gaps == [[11, 29]]
    assert float(tr.conf[11:30].max()) == 0.0 and float(tr.conf[:11].min()) > 0.8
    assert list(tr.observed[:11]) == [True] * 11 and not tr.observed[11:30].any()
    assert tr.observed[30:].all()
    # drawing: nothing on the gap frames, a skeleton on the others
    frames = list(pose_draw.overlay_frames([tr], 256, 192, 41, pose_draw.parse_overlay("skeleton")))
    drawn = [bool((f[..., 3] > 0).any()) for f in frames]
    assert drawn[:11] == [True] * 11 and drawn[11:30] == [False] * 19 and drawn[30:] == [True] * 11


def test_every_other_frame_spacing_is_interpolated_but_a_longer_one_is_a_gap():
    tr = _track(n=6, noise=0.0)
    tr.frames = [0, 2, 4, 10, 12, 14]  # steps of 2, then a jump of 6
    pose.smooth_tracks([tr], 24.0, step=2)
    assert tr.gaps == [[5, 9]]
    assert tr.conf[1, 3] == pytest.approx(0.9)  # between analysed frames 2 apart: interpolated
    assert tr.conf[7, 3] == 0.0


def test_smoothing_does_not_lag_the_motion():
    tr = pose.BodyTrack(1, 0, 1)
    for f in range(60):
        pts = np.zeros((17, 2))
        pts[:, 0] = 100 + 6.0 * f  # a steady walk: a lagging filter would trail it
        tr.frames.append(f)
        tr.xy_raw.append(pts)
        tr.score.append(np.full(17, 0.9))
        tr.boxes.append([0, 0, 100, 400])
    pose.smooth_tracks([tr], 24.0)
    mid = slice(10, 50)
    err = tr.xy[mid, 0, 0] - (100 + 6.0 * np.arange(60)[mid])
    assert abs(float(err.mean())) < 0.5  # a forward-only filter sits several frames behind


def test_smoothing_is_the_same_at_any_resolution():
    def run(scale):
        rng = np.random.default_rng(3)
        tr = pose.BodyTrack(1, 0, 1)
        for f in range(40):
            pts = np.zeros((17, 2))
            pts[:, 0] = (100 + 3.0 * f + rng.normal(0, 2, 17)) * scale
            pts[:, 1] = (50 + rng.normal(0, 2, 17)) * scale
            tr.frames.append(f)
            tr.xy_raw.append(pts)
            tr.score.append(np.full(17, 0.9))
            tr.boxes.append([0, 0, 100 * scale, 400 * scale])
        pose.smooth_tracks([tr], 24.0)
        return np.asarray(tr.xy) / scale

    assert np.abs(run(1.0) - run(4.0)).max() < 1e-6  # the same shot at 4K moves the same way


def test_joint_visibility_reports_the_hidden_spans_and_a_never_seen_joint():
    conf = [0.9, 0.9, 0.1, 0.0, 0.0, 0.9, 0.2]
    vis = pose.joint_visibility(conf, 10)
    assert vis["hidden_frames"] == 4 and vis["hidden_spans"] == [[12, 14], [16, 16]]
    assert not vis["never_seen"]
    assert pose.joint_visibility([0.1, 0.0], 0)["never_seen"]


def test_a_jump_of_a_body_length_in_one_frame_is_flagged_as_an_id_swap():
    tr = _track(n=12, noise=0.0)
    for f in range(6, 12):  # from frame 6 the track follows someone 500 px away
        tr.xy_raw[f] = tr.xy_raw[f] + [500, 0]
    tr.boxes = [[0, 0, 100, 400]] * 12
    swaps = pose.suspect_id_swaps(tr)
    assert [s["frame"] for s in swaps] == [6] and swaps[0]["jump_torsos"] > 0.5
    calm = _track(n=12, noise=0.0)
    calm.boxes = [[0, 0, 100, 400]] * 12
    assert pose.suspect_id_swaps(calm) == []


def test_joint_series_and_gesture_peaks():
    tr = _track(n=80, noise=0.0)
    for f in range(40, 80):  # the right wrist whips at frame 50
        tr.xy_raw[f][10] += [0, 0]
    tr.xy_raw[50][10] += [150, 0]
    tr.xy_raw[51][10] += [150, 0]
    pose.smooth_tracks([tr], 24.0, min_cutoff=50.0, beta=0.0)  # near-passthrough
    series = pose.joint_series(tr, "right_wrist")
    assert series[0][0] == 0 and len(series) == 80
    peaks = pose.gesture_peaks(tr, 24.0)
    assert peaks and abs(peaks[0]["frame"] - 50) <= 2


# ---------------------------------------------------------------------------
# Drawing and the overlay writer
# ---------------------------------------------------------------------------


def _smoothed(width=128, height=96, n=6):
    tr = pose.BodyTrack(1, 0, 1)
    for f in range(n):
        tr.frames.append(f)
        pts = np.stack([[20 + 3 * f + 4 * (j % 5), 10 + 8 * (j // 5)] for j in range(17)]).astype(
            float
        )
        tr.xy_raw.append(pts)
        tr.score.append(np.full(17, 0.9))
    pose.smooth_tracks([tr], 24.0, min_cutoff=100.0, beta=0.0)
    return tr


def test_skeleton_overlay_is_transparent_except_on_the_body():
    tr = _smoothed()
    frames = list(pose_draw.overlay_frames([tr], 128, 96, 6, pose_draw.parse_overlay("skeleton")))
    assert len(frames) == 6 and frames[0].shape == (96, 128, 4) and frames[0].dtype == np.uint8
    alpha = frames[0][..., 3]
    assert 0 < (alpha > 0).mean() < 0.25
    x, y = (int(round(v)) for v in tr.xy[0, 5])  # a joint is opaque
    assert alpha[y, x] > 200 and frames[0][0, 0, 3] == 0


def test_glow_follows_only_the_named_joint_and_trail_adds_a_tail():
    tr = _smoothed(n=8)
    glow = list(
        pose_draw.overlay_frames([tr], 128, 96, 8, pose_draw.parse_overlay("glow:right_wrist"))
    )
    trail = list(
        pose_draw.overlay_frames([tr], 128, 96, 8, pose_draw.parse_overlay("trail:right_wrist"))
    )
    wx, wy = (int(round(v)) for v in tr.xy[7, 10])
    assert glow[7][wy, wx, 3] > 200
    far = tr.xy[7, 0]  # the nose has no glow
    assert glow[7][int(far[1]), int(far[0]), 3] < 60
    assert (trail[7][..., 3] > 0).sum() > (
        glow[7][..., 3] > 0
    ).sum()  # the trail covers more pixels


def test_a_track_is_drawn_only_on_the_frames_it_spans():
    tr = _smoothed(n=4)
    tr.span = (2, 5)  # as if it started on frame 2
    frames = list(pose_draw.overlay_frames([tr], 128, 96, 6, pose_draw.parse_overlay("skeleton")))
    assert [bool((f[..., 3] > 0).any()) for f in frames] == [False, False, True, True, True, True]


@needs_ffmpeg
def test_rgba_writer_keeps_colour_alpha_count_rate_and_timecode(out_root):
    tr = _smoothed()
    frames = pose_draw.overlay_frames([tr], 128, 96, 6, pose_draw.parse_overlay("skeleton"))
    res = matte.write_rgba(
        frames, out_root / "o.mov", fps=23.976, start_timecode="01:00:10:05", expected_frames=6
    )
    assert res["frames"] == 6 and res["fps_exact"] == "24000/1001" and res["alpha"] is True
    assert res["readback"] == {
        "frames": 6,
        "r_frame_rate": "24000/1001",
        "timecode": "01:00:10:05",
        "verified": True,
    }
    assert (res["width"], res["height"]) == (128, 96) and res["format"] == "rgba"
    alpha = decode_gray(res["path"], "alpha")
    assert alpha.shape == (6, 96, 128) and alpha[0].max() > 200 and alpha[0, 0, 0] == 0
    assert sorted(p.name for p in out_root.iterdir()) == ["o.mov"]  # no scratch left behind
    again = matte.write_rgba(
        pose_draw.overlay_frames([tr], 128, 96, 6, pose_draw.parse_overlay("skeleton")),
        out_root / "o.mov",
        fps=23.976,
    )
    assert again["path"].endswith("o-r2.mov")  # never overwrites: Resolve caches decodes


@needs_ffmpeg
@pytest.mark.parametrize(
    "frames, kwargs",
    [
        ([], {}),
        ([np.zeros((8, 8, 3), np.uint8)], {}),
        ([np.zeros((8, 8, 4), np.float32)], {}),
        ([np.zeros((8, 8, 4), np.uint8), np.zeros((8, 6, 4), np.uint8)], {}),
        ([np.zeros((8, 8, 4), np.uint8)], {"expected_frames": 2}),
    ],
)
def test_rgba_writer_refuses_bad_input_and_leaves_nothing(out_root, frames, kwargs):
    with pytest.raises(InvalidAddress):
        matte.write_rgba(frames, out_root / "bad.mov", fps=24, **kwargs)
    assert list(out_root.iterdir()) == []


def test_contact_sheet_numbers_the_people(tmp_path):
    tr = _smoothed()
    thumbs = {f: np.full((96, 128, 3), 40, np.uint8) for f in (0, 3, 5)}
    out = pose_draw.contact_sheet(
        thumbs, [tr], (1.0, 1.0), str(tmp_path / "s" / "sheet.jpg"), cell_w=128
    )
    assert [c["frame"] for c in out["cells"]] == [0, 3, 5]
    assert all(c["tracks"] == [1] for c in out["cells"])
    from PIL import Image

    assert Image.open(out["path"]).size == (128 * 3, 96)


# ---------------------------------------------------------------------------
# The job, with a scripted detector, tracker and pose model
# ---------------------------------------------------------------------------


class FakeDetector:
    """One person box on every frame, a second one on the first ``second_until`` frames."""

    def __init__(self, second_until=0):
        self.calls, self.second_until = 0, second_until

    def detect(self, rgb, class_id, threshold=0.5):
        self.calls += 1
        boxes = [(20.0, 10.0, 60.0, 90.0, 0.9)]
        if self.calls <= self.second_until:
            boxes.append((70.0, 10.0, 110.0, 90.0, 0.9))
        return boxes


class FakeTracker:
    resets = 0

    def reset(self):
        FakeTracker.resets += 1

    def update(self, dets):
        return [(i + 1, list(d[:4])) for i, d in enumerate(dets)]


class FakeModels:
    def __init__(self, second_until=0):
        self.detector, self.faces, self.tracker = FakeDetector(second_until), None, FakeTracker()
        self.detector_id, self.device = "rfdetr-nano", "cpu"


class FakePose:
    """Joint j sits at a fixed place inside the box, so the wrist's x is known."""

    instances: list = []

    def __init__(self, model, device):
        self.model, self.device, self.calls, self.closed = model, device, 0, False
        self.widths, self.lock_held = [], []
        FakePose.instances.append(self)

    def estimate(self, rgb, boxes):
        from cutmaster_ai.utils import model_lock

        self.calls += 1
        self.widths.append(rgb.shape[1])
        self.lock_held.append(model_lock.RUN_LOCK.locked())
        out = []
        for x0, y0, x1, y1 in boxes:
            w, h = x1 - x0, y1 - y0
            xy = np.array(
                [[x0 + (j % 4 + 0.5) / 4 * w, y0 + (j // 4 + 0.5) / 5 * h] for j in range(17)]
            )
            out.append((xy, np.full(17, 0.9)))
        return out

    def close(self):
        self.closed = True


def job_spec(tmp_path, video, **over):
    info = reframe_info(video)
    spec = {
        "path": video,
        "file_first": 0,
        "first": 0,
        "count": info["frames"],
        "fps": info["fps"],
        "info": info,
        "step": 1,
        "model": "vitpose-base",
        "detector": "rfdetr-nano",
        "device": "cpu",
        "overlay": pose_draw.parse_overlay("skeleton"),
        "people": None,
        "out_dir": str(tmp_path / "run"),
        "stem": "plate_0-9",
        "start_tc": "01:00:00:00",
        "source_id": "item-plate",
        "source_kind": "item",
        "pixel_aspect": 1.0,
        "warnings": [],
        "load_models": lambda detector, device: FakeModels(over.pop("second_until", 0)),
        "load_pose": FakePose,
        "find_cuts": lambda path, first, last: [],
    }
    spec.update(over)
    return spec


def load_pose(json_path):
    """A pose JSON header and the arrays of its ``.npz``."""
    data = json.loads(Path(json_path).read_text())
    with np.load(Path(json_path).parent / data["arrays"], allow_pickle=False) as z:
        return data, {k: z[k] for k in z.files}


def reframe_info(video):
    from cutmaster_ai.utils import sam

    return sam.probe_video(video)


@pytest.fixture
def out_dirs(out_root):
    FakeTracker.resets = 0
    FakePose.instances = []
    return out_root


@needs_ffmpeg
def test_the_job_writes_pose_overlay_sheet_and_numbers(tmp_path, out_dirs):
    video = make_video(tmp_path / "plate.mp4", frames=10)
    res = body_track._track_job(job_spec(tmp_path, video))
    assert [t["track"] for t in res["tracks"]] == [1] and res["tracks"][0]["analysed_frames"] == 10
    data, arrays = load_pose(res["tracks"][0]["pose_json"])
    assert data["joints"][10] == "right_wrist" and data["source"]["width"] == 128
    assert data["first"] == 0 and data["last"] == 9 and len(arrays["xy"]) == 10
    assert data["source"]["kind"] == "item" and data["source"]["file_first"] == 0
    wx, wy = arrays["xy"][4][10]  # joint 10: column 2, row 2 of the box 20..60 x 10..90
    assert wx == pytest.approx(20 + 2.5 / 4 * 40, abs=1.0) and wy == pytest.approx(
        10 + 2.5 / 5 * 80, abs=1.0
    )
    assert arrays["observed"].all() and float(arrays["score"].min()) > 0.8
    assert res["tracks"][0]["coverage"] == 1.0 and res["tracks"][0]["warm_up_frames"] == 0
    ov = res["overlay"]
    assert ov["frames"] == 10 and ov["alpha"] and ov["readback"]["timecode"] == "01:00:00:00"
    assert ov["place_with"] == {
        "tool": "cutmaster_place_matte",
        "matte_clip": ov["path"],
        "source": "item-plate",
        "first_frame": 0,
    }
    assert res["place_with"] == ov["place_with"]
    assert os.path.getsize(res["contact_sheet"]["path"]) > 1000
    q = res["quality"]
    assert (
        q["tracks"] == 1
        and q["mean_score"] == pytest.approx(0.9)
        and q["frames_without_person"] == 0
    )
    assert res["licence"]["pose"] == "Apache-2.0" and "Apache-2.0" in res["licence_note"]
    assert json.loads(Path(res["pose_index"]).read_text())["tracks"][0]["track"] == 1


@needs_ffmpeg
def test_a_shot_cut_splits_the_tracks_and_resets_the_tracker(tmp_path, out_dirs):
    video = make_video(tmp_path / "plate.mp4", frames=10)
    res = body_track._track_job(job_spec(tmp_path, video, find_cuts=lambda p, a, b: [5]))
    assert res["shot_cuts"] == 1 and FakeTracker.resets >= 2  # once at the start, once at the cut
    assert [(t["track"], t["shot"]) for t in res["tracks"]] == [(1, 0), (2, 1)]
    assert [(t["first_frame"], t["last_frame"]) for t in res["tracks"]] == [(0, 4), (5, 9)]


@needs_ffmpeg
def test_a_one_or_two_frame_track_is_dropped_and_the_numbers_close_up(tmp_path, out_dirs):
    video = make_video(tmp_path / "plate.mp4", frames=10)
    res = body_track._track_job(job_spec(tmp_path, video, second_until=2))
    assert [t["track"] for t in res["tracks"]] == [1]
    assert any("dropped 1 track" in w for w in res["warnings"])


@needs_ffmpeg
def test_people_keeps_the_numbers_asked_for_and_says_when_one_is_missing(tmp_path, out_dirs):
    video = make_video(tmp_path / "plate.mp4", frames=10)
    res = body_track._track_job(
        job_spec(tmp_path, video, find_cuts=lambda p, a, b: [5], people=[2, 7])
    )
    assert [t["track"] for t in res["tracks"]] == [2]
    assert any("[7]" in w for w in res["warnings"])


@needs_ffmpeg
def test_overlay_none_writes_no_clip_and_glow_names_the_file(tmp_path, out_dirs):
    video = make_video(tmp_path / "plate.mp4", frames=6)
    none = body_track._track_job(
        job_spec(
            tmp_path, video, overlay=pose_draw.parse_overlay("none"), out_dir=str(tmp_path / "n")
        )
    )
    assert none["overlay"] is None and none["place_with"] is None and none["tracks"]
    glow = body_track._track_job(
        job_spec(
            tmp_path,
            video,
            overlay=pose_draw.parse_overlay("glow:right_wrist"),
            out_dir=str(tmp_path / "g"),
        )
    )
    assert "glow-right_wrist" in glow["overlay"]["path"] and glow["overlay"]["joints"] == [
        "right_wrist"
    ]


@needs_ffmpeg
def test_nobody_in_the_shot_is_reported_not_written(tmp_path, out_dirs):
    video = make_video(tmp_path / "plate.mp4", frames=6)

    class Empty(FakeModels):
        def __init__(self):
            super().__init__()
            self.detector.detect = lambda rgb, cid, threshold=0.5: []

    res = body_track._track_job(job_spec(tmp_path, video, load_models=lambda d, dev: Empty()))
    assert res["tracks"] == [] and res["overlay"] is None and res["contact_sheet"] is None
    assert any("no person" in w for w in res["warnings"])


@needs_ffmpeg
def test_a_failing_gpu_is_retried_on_the_cpu_and_says_so(tmp_path, out_dirs):
    video = make_video(tmp_path / "plate.mp4", frames=6)
    seen = []

    def load(detector, device):
        seen.append(device)
        if device == "mps":
            raise RuntimeError("op not supported on mps")
        return FakeModels()

    res = body_track._track_job(job_spec(tmp_path, video, device="mps", load_models=load))
    assert seen == ["mps", "cpu"] and res["model"]["device"] == "cpu"
    assert any("mps failed" in w for w in res["warnings"])


@needs_ffmpeg
@needs_ffmpeg
def test_every_other_frame_analysis_interpolates_the_rest(tmp_path, out_dirs):
    video = make_video(tmp_path / "plate.mp4", frames=10)
    res = body_track._track_job(job_spec(tmp_path, video, step=2))
    data, arrays = load_pose(res["tracks"][0]["pose_json"])
    assert res["analysed_frames"] == 5 and len(arrays["xy"]) == data["last"] - data["first"] + 1
    assert (
        res["overlay"]["frames"] == 10 and arrays["score"].min() > 0.8
    )  # no gap: only interpolation
    assert not arrays["observed"].all() and arrays["observed"][0]


@needs_ffmpeg
def test_the_job_holds_the_model_lock_while_it_runs_and_closes_the_model(tmp_path, out_dirs):
    from cutmaster_ai.utils import model_lock

    video = make_video(tmp_path / "plate.mp4", frames=6)
    res = body_track._track_job(job_spec(tmp_path, video))
    est = FakePose.instances[-1]
    assert est.closed and est.lock_held and all(est.lock_held)  # every estimate ran under the lock
    assert not model_lock.RUN_LOCK.locked() and res["waited_for_another_model"] == 0.0
    # a failure while running still closes the model and releases the lock
    FakePose.instances = []

    class Broken(FakePose):
        def estimate(self, rgb, boxes):
            raise RuntimeError("out of memory")

    with pytest.raises(RuntimeError, match="out of memory"):
        body_track._track_job(
            job_spec(tmp_path, video, load_pose=Broken, out_dir=str(tmp_path / "b"))
        )
    assert FakePose.instances[-1].closed and not model_lock.RUN_LOCK.locked()


@needs_ffmpeg
def test_a_second_run_waits_for_the_first_and_reports_the_wait(tmp_path, out_dirs):
    import threading

    from cutmaster_ai.utils import model_lock

    video = make_video(tmp_path / "plate.mp4", frames=4)
    out = {}
    model_lock.RUN_LOCK.acquire()  # another model job holds the GPU

    def run():
        out["res"] = body_track._track_job(job_spec(tmp_path, video))

    t = threading.Thread(target=run)
    t.start()
    time.sleep(0.4)
    assert "res" not in out  # waiting its turn
    model_lock.RUN_LOCK.release()
    t.join(30)
    assert out["res"]["waited_for_another_model"] >= 0.3
    assert (
        out["res"]["seconds"]["total"] < out["res"]["seconds"]["total"] + 0.4
    )  # the wait is not in it


@needs_ffmpeg
def test_pose_is_run_on_a_higher_resolution_decode_than_the_detector_sees(tmp_path, out_dirs):
    video = make_video(tmp_path / "big.mp4", frames=6, size="1280x720")
    res = body_track._track_job(job_spec(tmp_path, video))
    est = FakePose.instances[-1]
    assert set(est.widths) == {1280}  # the crops are read from the full-size frame, not the 960 one
    assert res["quality"]["pose_decode"] == [1280, 720]
    data, arrays = load_pose(res["tracks"][0]["pose_json"])
    # the keypoints come back in source pixels whichever frame they were found on
    assert float(arrays["xy"][:, :, 0].min()) >= 0 and float(arrays["xy"][:, :, 0].max()) <= 1280


@needs_ffmpeg
def test_a_small_clip_uses_one_decode(tmp_path, out_dirs):
    video = make_video(tmp_path / "plate.mp4", frames=4)
    res = body_track._track_job(job_spec(tmp_path, video))
    assert set(FakePose.instances[-1].widths) == {128} and res["quality"]["pose_decode"] == [
        128,
        96,
    ]


@needs_ffmpeg
def test_gaps_and_id_swaps_and_warm_up_are_reported_per_track(tmp_path, out_dirs):
    video = make_video(tmp_path / "plate.mp4", frames=12)

    class Flicker(FakeDetector):
        def detect(self, rgb, class_id, threshold=0.5):
            self.calls += 1
            if self.calls <= 2 or 6 <= self.calls <= 8:  # nobody on frames 0, 1, 5, 6, 7
                return []
            if self.calls == 11:  # the box jumps across the frame
                return [(80.0, 10.0, 120.0, 90.0, 0.9)]
            return [(20.0, 10.0, 60.0, 90.0, 0.9)]

    class Models(FakeModels):
        def __init__(self):
            super().__init__()
            self.detector = Flicker()

    res = body_track._track_job(job_spec(tmp_path, video, load_models=lambda d, dev: Models()))
    t = res["tracks"][0]
    assert t["warm_up_frames"] == 2 and t["gaps"] == [[5, 7]] and t["coverage"] < 1.0
    assert t["suspected_id_swaps"] and t["suspected_id_swaps"][0]["frame"] == 10
    text = " ".join(res["warnings"])
    assert "first 2 frame" in text and "lost on frames 5 to 7" in text and "swapped ids" in text
    data, arrays = load_pose(t["pose_json"])
    assert float(arrays["score"][5 - data["first"] : 8 - data["first"]].max()) == 0.0
    assert not arrays["observed"][5 - data["first"] : 8 - data["first"]].any()


@needs_ffmpeg
def test_a_pool_clip_run_has_no_place_with_and_says_why(tmp_path, out_dirs):
    video = make_video(tmp_path / "plate.mp4", frames=6)
    res = body_track._track_job(job_spec(tmp_path, video, source_kind="clip", source_id="clip-1"))
    assert (
        res["overlay"]["path"]
        and res["overlay"]["place_with"] is None
        and res["place_with"] is None
    )
    assert any("media pool clip" in w for w in res["warnings"])
    data, _ = load_pose(res["tracks"][0]["pose_json"])
    assert data["source"]["kind"] == "clip" and data["source"]["id"] == "clip-1"


@needs_ffmpeg
def test_the_overlay_is_rec709_tagged_and_its_colours_survive(tmp_path, out_dirs):
    import subprocess

    video = make_video(tmp_path / "plate.mp4", frames=4)
    res = body_track._track_job(job_spec(tmp_path, video))
    tags = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=color_space,color_primaries,color_transfer,color_range", "-of", "json",
         res["overlay"]["path"]],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    stream = json.loads(tags)["streams"][0]
    assert stream == {
        "color_range": "tv",
        "color_space": "bt709",
        "color_transfer": "bt709",
        "color_primaries": "bt709",
    }


@needs_ffmpeg
def test_a_colour_written_by_write_rgba_comes_back_as_drawn_not_shifted(out_root):
    import subprocess

    pink = np.zeros((16, 16, 4), np.uint8)
    pink[..., :3], pink[..., 3] = pose_draw.PALETTE[0], 255  # (255, 64, 129)
    res = matte.write_rgba([pink, pink], out_root / "pink.mov", fps=24)
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", res["path"], "-vf",
         "scale=in_color_matrix=bt709:in_range=tv,format=rgb24", "-frames:v", "1", "-f", "rawvideo", "-"],
        capture_output=True, check=True,
    ).stdout  # fmt: skip
    got = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(int)
    assert (
        np.abs(got - np.array(pose_draw.PALETTE[0])).max() <= 3
    )  # a BT.601 encode gave 255,86,129


# ---------------------------------------------------------------------------
# cutmaster_track_body: refusals before Resolve is read, then a real start
# ---------------------------------------------------------------------------


class Boom(AssertionError):
    pass


def test_bad_arguments_are_refused_before_resolve_is_read(monkeypatch):
    def no_resolve(*a, **k):
        raise Boom("Resolve was read before the arguments were checked")

    monkeypatch.setattr(body_track, "_source_range", no_resolve)
    monkeypatch.setattr(body_track.pose, "pose_status", lambda: {"available": True, "missing": []})
    monkeypatch.setattr(body_track, "_pose_cached", lambda m: True)
    monkeypatch.setattr(body_track.reframe, "models_ready", lambda d: [])
    base = {"source": "item", "_job_extras": None}
    for bad, match in [
        ({"overlay": "glow"}, "needs the joints"),
        ({"overlay": "sparkle"}, "overlay must be"),
        ({"people": "text:the man in red"}, "SAM 3"),
        ({"people": "0"}, "track numbers"),
        ({"people": "one"}, "track numbers"),
        ({"model": "vitpose-huge"}, "model must be"),
        ({"analysis_fps": -1}, "analysis_fps"),
        ({"first_frame": 1.5}, "whole number"),
        ({"detector": "yolo"}, "detector must be"),
        ({"device": "tpu"}, "device must be"),
        ({"backend": "bogus"}, "backend must be"),
    ]:
        with pytest.raises(InvalidAddress, match=match):
            body_track.track_body(**{**base, **bad})
    from cutmaster_ai.utils.model_backend import BackendUnavailable

    with pytest.raises(BackendUnavailable):
        body_track.track_body(source="item", backend="replicate")


def test_missing_weights_say_which_fetch_commands_to_run(monkeypatch):
    monkeypatch.setattr(
        body_track, "_source_range", lambda *a: ({}, 0, 4, 5, "01:00:00:00")
    )  # the range check runs first
    monkeypatch.setattr(body_track.pose, "pose_status", lambda: {"available": True, "missing": []})
    monkeypatch.setattr(body_track, "_pose_cached", lambda m: False)
    monkeypatch.setattr(
        body_track.reframe, "models_ready", lambda d: ["cutmaster-ai models fetch yunet"]
    )
    monkeypatch.setattr(body_track.reframe, "pick_device", lambda d="auto": "cpu")
    with pytest.raises(pose.PoseUnavailable) as err:
        body_track.track_body(source="item")
    text = str(err.value)
    assert "cutmaster-ai models fetch vitpose-base" in text and "models fetch yunet" in text
    assert "never downloads" in text


def test_a_missing_extra_names_what_is_missing(monkeypatch):
    monkeypatch.setattr(
        body_track, "_source_range", lambda *a: ({}, 0, 4, 5, "01:00:00:00")
    )  # the range check runs first
    monkeypatch.setattr(
        body_track.pose, "pose_status", lambda: {"available": False, "missing": ["rfdetr"]}
    )
    with pytest.raises(pose.PoseUnavailable, match="rfdetr"):
        body_track.track_body(source="item")


@needs_ffmpeg
def test_track_body_starts_a_job_and_the_range_maps_to_the_file(shot, tmp_path):
    extras = {
        "load_models": lambda d, dev: FakeModels(),
        "load_pose": FakePose,
        "find_cuts": lambda p, a, b: [],
    }
    started = body_track.track_body(
        source="item-plate",
        first_frame=2,
        last_frame=7,
        overlay="glow:right_wrist",
        device="cpu",
        _job_extras=extras,
    )
    assert started["state"] == "running" and started["range"]["frames"] == 6
    assert started["licence"]["pose"] == "Apache-2.0" and started["estimate_s"] > 0
    assert started["overlay"] == "glow:right_wrist" and started["model"] == "vitpose-base"
    done = wait_for(started["job_id"])
    assert done["state"] == "done", done.get("error")
    res = done["result"]
    assert res["overlay"]["frames"] == 6
    assert res["overlay"]["place_with"]["first_frame"] == 2
    assert res["overlay"]["place_with"]["source"] == started["source"]["id"]
    assert (
        res["overlay"]["start_timecode"] == "00:00:00:02"
    )  # the clip's own timecode plus the offset
    jobs.clear_jobs()


def _fakes():
    return {
        "load_models": lambda d, dev: FakeModels(),
        "load_pose": FakePose,
        "find_cuts": lambda p, a, b: [],
    }


def test_a_range_over_the_cap_is_refused_with_the_way_to_split_it(shot, monkeypatch):
    monkeypatch.setattr(body_track, "MAX_FRAMES", 5)
    with pytest.raises(InvalidAddress, match="over the 5 one run takes"):
        body_track.track_body(source="item-plate", device="cpu", _job_extras=_fakes())
    started = body_track.track_body(
        source="item-plate", last_frame=4, device="cpu", _job_extras=_fakes()
    )
    assert started["max_frames"] == 5 and wait_for(started["job_id"])["state"] == "done"


def test_the_overlays_disk_size_is_checked_before_the_job_starts(shot, monkeypatch):
    monkeypatch.setattr(body_track, "_free_bytes", lambda folder: 1000)
    with pytest.raises(InvalidAddress, match="free some space"):
        body_track.track_body(source="item-plate", device="cpu", _job_extras=_fakes())
    ok = body_track.track_body(
        source="item-plate", overlay="none", device="cpu", _job_extras=_fakes()
    )
    assert ok["overlay_gb_estimate"] == 0 and wait_for(ok["job_id"])["state"] == "done"


def test_every_run_gets_its_own_folder(shot):
    a = body_track.track_body(source="item-plate", device="cpu", _job_extras=_fakes())
    b = body_track.track_body(source="item-plate", device="cpu", _job_extras=_fakes())
    assert a["output_dir"] != b["output_dir"]
    assert wait_for(a["job_id"])["state"] == wait_for(b["job_id"])["state"] == "done"


def test_non_square_pixels_and_an_item_transform_are_warned_about_at_the_start(shot, monkeypatch):
    monkeypatch.setattr(body_track, "_pixel_aspect", lambda path: 1.333)
    shot.item.GetProperties = lambda: {"ZoomX": 1.3, "Pan": 25.0}
    started = body_track.track_body(source="item-plate", device="cpu", _job_extras=_fakes())
    text = " ".join(started["warnings"])
    assert "non-square pixels (1.333)" in text and "ZoomX=1.3" in text and "Pan=25" in text
    done = wait_for(started["job_id"])
    assert "non-square pixels" in " ".join(done["result"]["warnings"])  # carried into the result


def test_a_pool_clip_source_gets_no_place_with(shot):
    started = body_track.track_body(source="clip-plate", device="cpu", _job_extras=_fakes())
    assert started["source"]["kind"] == "clip"
    res = wait_for(started["job_id"])["result"]
    assert res["place_with"] is None and res["overlay"]["place_with"] is None
    data, _ = load_pose(res["tracks"][0]["pose_json"])
    assert data["source"]["kind"] == "clip" and data["source"]["id"] == started["source"]["id"]
    assert data["source"]["file_first"] == 0


def test_a_cached_model_needs_every_file_the_loader_reads(monkeypatch):
    import huggingface_hub

    present = {"config.json", "preprocessor_config.json", "model.safetensors"}
    monkeypatch.setattr(
        huggingface_hub,
        "try_to_load_from_cache",
        lambda repo, name, **k: f"/cache/{name}" if name in present else None,
    )
    assert body_track._pose_cached("vitpose-base") is True
    present.discard("model.safetensors")  # a half-downloaded snapshot is not cached
    assert body_track._pose_cached("vitpose-base") is False
    present.update({"model.safetensors"})
    present.discard("preprocessor_config.json")
    assert body_track._pose_cached("vitpose-base") is False


# --- short ranges: a pre-roll warms the tracker up


class WarmTracker(FakeTracker):
    """ByteTrack confirms a person only after a few frames, and again after every reset."""

    def __init__(self, need=3):
        self.need, self.seen = need, 0

    def reset(self):
        super().reset()
        self.seen = 0

    def update(self, dets):
        self.seen += 1
        return [] if self.seen < self.need else super().update(dets)


def warm_models():
    models = FakeModels()
    models.tracker = WarmTracker()
    return models


def warm_spec(tmp_path, video, **over):
    return job_spec(tmp_path, video, load_models=lambda d, dev: warm_models(), **over)


@needs_ffmpeg
def test_a_three_frame_range_is_tracked_from_a_pre_roll_not_dropped(tmp_path, out_dirs):
    video = make_video(tmp_path / "plate.mp4", frames=30)
    res = body_track._track_job(warm_spec(tmp_path, video, first=10, count=3))
    t = res["tracks"][0]
    assert t["first_frame"] == 10 and t["last_frame"] == 12 and t["warm_up_frames"] == 0
    assert res["analysed_frames"] == 3 and t["analysed_frames"] == 3  # the warm-up is not counted
    data, arrays = load_pose(t["pose_json"])
    assert len(arrays["xy"]) == 3 and data["first"] == 0 and data["range"]["first_frame"] == 10
    assert FakePose.instances[0].calls == 3  # nothing before the range is posed
    assert not any("dropped" in w or "tracker needs" in w for w in res["warnings"])
    assert res["overlay"]["frames"] == 3


@needs_ffmpeg
def test_without_frames_before_the_range_a_short_range_says_why_and_the_minimum(tmp_path, out_dirs):
    video = make_video(tmp_path / "plate.mp4", frames=30)
    res = body_track._track_job(warm_spec(tmp_path, video, first=10, count=3, preroll=0))
    assert res["tracks"] == [] and res["contact_sheet"] is None
    text = " ".join(res["warnings"])
    assert "dropped 1 track" in text and "flicker" not in text
    assert "range is too short" in text and f"at least {body_track.MIN_RANGE_FRAMES}" in text
    assert "contact_sheet" not in res["next"] and "no person was tracked" in res["next"]


@needs_ffmpeg
def test_a_range_at_the_start_of_the_file_has_no_pre_roll_and_reports_the_warm_up(
    tmp_path, out_dirs
):
    video = make_video(tmp_path / "plate.mp4", frames=30)
    res = body_track._track_job(warm_spec(tmp_path, video, first=0, count=8))
    t = res["tracks"][0]
    assert t["warm_up_frames"] == 2 and t["first_frame"] == 2
    text = " ".join(res["warnings"])
    assert "first 2 frame(s) of the range" in text and "no frames before the range" in text


def _spec(first, count, step=1, **over):
    return {
        "path": "x.mp4",
        "file_first": 0,
        "first": first,
        "count": count,
        "step": step,
        "find_cuts": lambda p, a, b: [],
        **over,
    }


def test_the_pre_roll_stops_at_the_file_start_and_at_the_ranges_shot():
    notes: list[str] = []
    assert body_track._find_cuts(_spec(10, 5), notes) == ([], 6)  # PREROLL_FRAMES
    assert body_track._find_cuts(_spec(2, 5), notes) == ([], 2)  # only two frames exist
    assert body_track._find_cuts(_spec(0, 5), notes) == ([], 0)
    assert body_track._find_cuts(_spec(11, 5, step=2), notes) == ([], 10)  # a whole number of steps
    cut = lambda at: lambda p, a, b: [c for c in at if a < c <= b]  # noqa: E731
    assert body_track._find_cuts(_spec(10, 5, find_cuts=cut([8])), notes) == (
        [],
        2,
    )  # shot began at 8
    assert body_track._find_cuts(_spec(10, 5, find_cuts=cut([10])), notes) == (
        [],
        0,
    )  # at the start
    assert body_track._find_cuts(_spec(10, 5, find_cuts=cut([8, 12])), notes) == ([12], 2)
    assert notes == []


@needs_ffmpeg
def test_a_pre_roll_ends_at_a_cut_so_the_tracker_never_sees_the_shot_before(tmp_path, out_dirs):
    video = make_video(tmp_path / "plate.mp4", frames=30)
    spec = warm_spec(tmp_path, video, first=10, count=6, find_cuts=lambda p, a, b: [9])
    res = body_track._track_job(spec)
    t = res["tracks"][0]
    # the shot began at frame 9: one pre-roll frame, so the tracker confirms two frames into the range
    assert t["first_frame"] == 11 and t["warm_up_frames"] == 1
    assert FakeTracker.resets == 1  # the pre-roll is one shot, there is no cut inside the range


@needs_ffmpeg
def test_a_track_that_starts_with_a_later_shot_gets_no_warm_up_warning(tmp_path, out_dirs):
    video = make_video(tmp_path / "plate.mp4", frames=12)
    res = body_track._track_job(job_spec(tmp_path, video, find_cuts=lambda p, a, b: [6]))
    assert [(t["shot"], t["first_frame"], t["warm_up_frames"]) for t in res["tracks"]] == [
        (0, 0, 0),
        (1, 6, 0),
    ]
    assert not any("tracker needs" in w for w in res["warnings"])
    # a tracker that needs three frames after the cut does, and counts them from the cut
    res = body_track._track_job(warm_spec(tmp_path, video, find_cuts=lambda p, a, b: [6]))
    later = res["tracks"][1]
    assert later["first_frame"] == 8 and later["warm_up_frames"] == 2
    assert any("first 2 frame(s) of its shot" in w for w in res["warnings"])


@needs_ffmpeg
def test_hi_res_pose_decode_stays_in_step_with_the_pre_roll(tmp_path, out_dirs):
    video = make_video(tmp_path / "plate.mp4", frames=30)
    spec = warm_spec(tmp_path, video, first=10, count=3, pose_decode_max=64)
    res = body_track._track_job(spec)
    assert res["tracks"][0]["analysed_frames"] == 3
    assert not any("pose decode" in w for w in res["warnings"])
    assert FakePose.instances[0].widths == [64, 64, 64]


# --- progress: stages, and 100 % only at the end


@needs_ffmpeg
@pytest.mark.parametrize("style", ["skeleton", "none"])
def test_progress_names_its_stages_and_does_not_finish_early(
    tmp_path, out_dirs, monkeypatch, style
):
    seen = []
    monkeypatch.setattr(
        body_track.jobs,
        "report_progress",
        lambda done, total, stage=None: seen.append((done, total, stage)),
    )
    video = make_video(tmp_path / "plate.mp4", frames=12)
    spec = job_spec(tmp_path, video, overlay=pose_draw.parse_overlay(style))
    body_track._track_job(spec)
    stages = [st for _, _, st in seen]
    order = [
        "loading the models",
        "finding people and joints",
        "smoothing the joints",
        *(["drawing the overlay"] if style != "none" else []),
        "making the contact sheet",
        "writing the pose index",
    ]
    firsts = [stages.index(name) for name in order]
    assert firsts == sorted(firsts)  # in this order
    dones = [d for d, _, _ in seen]
    assert dones == sorted(dones) and max(dones) < seen[0][1]  # never backwards, never at total
    analysis = [d for d, _, st in seen if st == "finding people and joints"]
    after = [d for d, _, st in seen if st in ("making the contact sheet", "writing the pose index")]
    # on the last analysed frame the overlay and the rest are still to come
    units = seen[0][1]
    assert max(analysis) <= (0.88 if style == "none" else 0.63) * units <= min(after)
    if style != "none":
        assert min(after) >= 0.9 * units  # a third of the work is after the analysis


@needs_ffmpeg
def test_the_warm_up_is_a_stage_of_its_own(tmp_path, out_dirs, monkeypatch):
    seen = []
    monkeypatch.setattr(
        body_track.jobs, "report_progress", lambda done, total, stage=None: seen.append(stage)
    )
    video = make_video(tmp_path / "plate.mp4", frames=30)
    body_track._track_job(warm_spec(tmp_path, video, first=10, count=3))
    assert seen.count("warming the tracker up") == 6


# --- the refusals' wording


def test_a_missing_extra_and_missing_weights_name_the_models_that_were_picked(monkeypatch):
    monkeypatch.setattr(
        body_track, "_source_range", lambda *a: ({}, 0, 4, 5, "01:00:00:00")
    )  # the range check runs first
    monkeypatch.setattr(
        body_track.pose, "pose_status", lambda: {"available": False, "missing": ["torch"]}
    )
    with pytest.raises(pose.PoseUnavailable) as err:
        body_track.track_body(source="item", model="vitpose-plus-small", detector="rfdetr-nano")
    fix = err.value.remediation
    assert "pip install 'cutmaster-ai[body]'" in fix
    assert "models fetch vitpose-plus-small rfdetr-nano yunet" in fix and "vitpose-base" not in fix
    monkeypatch.setattr(body_track.pose, "pose_status", lambda: {"available": True, "missing": []})
    monkeypatch.setattr(body_track, "_pose_cached", lambda m: False)
    monkeypatch.setattr(body_track.reframe, "models_ready", lambda d: [])
    monkeypatch.setattr(body_track.reframe, "pick_device", lambda d="auto": "cpu")
    with pytest.raises(pose.PoseUnavailable) as err:
        body_track.track_body(source="item", model="vitpose-plus-base")
    fix = err.value.remediation
    assert fix.startswith("Run once: cutmaster-ai models fetch vitpose-plus-base")
    assert "pip install" not in fix  # the package is there; only the weights are missing


# ---------------------------------------------------------------------------
# cutmaster_attach_joint with a fake comp
# ---------------------------------------------------------------------------


class FakeLink:
    """What ``input.GetConnectedOutput()`` returns: an output whose ``GetTool()`` is the owner."""

    def __init__(self, owner):
        self.owner = owner

    def GetTool(self):
        return self.owner


class FakeInput:
    """A Point input: the tool driving it (``owner``) and an expression, as Fusion keeps them."""

    def __init__(self, data_type="Point"):
        self.data_type, self.owner, self.expression = data_type, None, ""

    def GetConnectedOutput(self):
        return FakeLink(self.owner) if self.owner is not None else None

    def ConnectTo(self, other):
        assert other is None
        self.owner = None

    def GetExpression(self):
        return self.expression


class FakeSpline:
    """A BezierSpline. A new one holds a stray key at 0; ``SetKeyFrames(keys, True)`` drops the first
    key it is given (both measured on 21.2.1.7)."""

    reg_id = "BezierSpline"

    def __init__(self, comp, stray=True, name="EllCenterXYPath1X"):
        self.keys: dict[float, float] = {0.0: 0.0} if stray else {}
        self.deleted, self.set_calls, self.name, self.comp = False, [], name, comp
        comp.made.append(self)

    def GetAttrs(self):
        return {"TOOLS_RegID": self.reg_id, "TOOLS_Name": self.name}

    def GetOutputList(self):
        """One output; what it feeds is the XYPaths in the comp that still use this spline."""
        spline = self

        class Out:
            def GetConnectedInputs(self):
                users = [
                    t
                    for t in spline.comp.made
                    if isinstance(t, FakeXYPath)
                    and not t.deleted
                    and spline in (t["X"].owner, t["Y"].owner)
                ]
                return {i: u for i, u in enumerate(users, 1)}

        return {1: Out()}

    def SetKeyFrames(self, keys, replace=False):
        self.set_calls.append(replace)
        items = sorted(keys.items())
        if replace:
            self.keys.clear()
            items = items[1:]
        for frame, value in items:
            self.keys[float(frame)] = value[1]

    def GetKeyFrames(self):
        return {"__flags": 256, **{f: {1: v} for f, v in self.keys.items()}}

    def DeleteKeyFrames(self, frame):
        self.keys.pop(float(frame), None)

    def Delete(self):
        self.deleted = True


class FakeXYPath:
    """An XYPath modifier: X and Y are inputs that a spline connects to."""

    def __init__(self, comp):
        self.inputs = {"X": FakeInput("Number"), "Y": FakeInput("Number")}
        self.deleted = False
        comp.made.append(self)

    reg_id = "XYPath"

    def GetAttrs(self):
        return {"TOOLS_RegID": self.reg_id}

    def __getitem__(self, axis):
        return self.inputs[axis]

    def __setitem__(self, axis, spline):
        self.inputs[axis].owner = spline

    def Delete(self):
        self.deleted = True


class FakePolyPath:
    reg_id = "PolyPath"

    def __init__(self, comp):
        self.frames: list[float] = []
        self.deleted = False
        comp.made.append(self)

    def GetAttrs(self):
        return {"TOOLS_RegID": self.reg_id}

    def GetKeyFrames(self):
        return {"__flags": 256, **{i + 1: f for i, f in enumerate(sorted(self.frames))}}

    def Delete(self):
        self.deleted = True


class FakeOtherModifier(FakePolyPath):
    reg_id = "Expression"


class FakeTool:
    """The tool the joint drives (``Ell``). ``keys`` is what its Center holds, whichever path it is."""

    def __init__(self, comp, fail_after=None):
        self.comp = comp
        self.inp = FakeInput()
        self.fail_after, self.sets = fail_after, 0
        self.polypath: dict[float, tuple[float, float]] = {}
        self.renders_default = False  # the comp.XYPath() pitfall: only frame 0 follows the path

    @property
    def keys(self) -> dict[float, tuple[float, float]]:
        owner = self.inp.owner
        if isinstance(owner, FakeXYPath):
            sx, sy = owner["X"].owner, owner["Y"].owner
            if sx is None or sy is None:
                return {}
            return {f: (v, sy.keys[f]) for f, v in sx.keys.items() if f in sy.keys}
        if isinstance(owner, FakePolyPath):
            return dict(self.polypath)
        return {}

    def SetInput(self, name, value, frame):
        if value is None:  # a keyed write of None deletes the key (what Fusion does)
            self.polypath.pop(float(frame), None)
            return
        self.sets += 1
        if self.fail_after is not None and self.sets > self.fail_after:
            raise RuntimeError("Fusion stopped answering")
        self.polypath[float(frame)] = (value[1], value[2])
        if isinstance(self.inp.owner, FakePolyPath):
            self.inp.owner.frames = sorted(self.polypath)

    def GetInput(self, name, frame):
        keys = self.keys
        if (
            self.renders_default
            and isinstance(self.inp.owner, FakeXYPath)
            and float(frame) != min(keys)
        ):
            return {1: 0.5, 2: 0.5, 3: 0.0}
        x, y = keys[float(frame)]
        return {1: x, 2: y, 3: 0.0}


class FakeMediaIn:
    def __init__(self, width=128, height=96):
        self.attrs = {
            "TOOLS_RegID": "MediaIn",
            "TOOLI_ImageWidth": width,
            "TOOLI_ImageHeight": height,
        }

    def GetAttrs(self):
        return self.attrs


class FakeComp:
    def __init__(self, media_in=None):
        self.media_in = media_in
        self.undo = []
        self.made: list = []  # every spline and modifier the code made, deleted or not
        self.splines_fail = False
        self.item = None

    def BezierSpline(self):
        return None if self.splines_fail else FakeSpline(self)

    def StartUndo(self, name):
        self.undo.append(("start", name))

    def EndUndo(self, keep):
        self.undo.append(("end", keep))

    def GetToolList(self):
        tools = [] if self.media_in is None else [self.media_in]
        tools += [t for t in self.made if not t.deleted]
        return {i: t for i, t in enumerate(tools, 1)}

    def GetAttrs(self):
        """Comp time is the file frame plus GlobalStart, which reads minus the in-point the comp was
        made at; RenderStart is the comp time of the item's first frame (both measured)."""
        if self.item is None:
            return {}
        return {
            "COMPN_GlobalStart": -float(self.item.origin),
            "COMPN_RenderStart": float(self.item.left - self.item.origin),
        }

    def live(self):
        """The splines and modifiers still in the comp."""
        return [t for t in self.made if not t.deleted]


class FakePool:
    def __init__(self, uid, path):
        self.uid, self.path = uid, path

    def GetUniqueId(self):
        return self.uid

    def GetClipProperty(self, name=None):
        props = {"File Path": self.path}
        return props if name is None else props.get(name)


class FakeItem:
    def __init__(
        self,
        uid="item-1",
        pool_id="clip-1",
        path="/media/plate.mp4",
        left=0,
        duration=200,
        props=None,
    ):
        self.uid, self.left, self.duration = uid, left, duration
        self.origin = left  # the in-point the comp's time is anchored to (when it was made)
        self.pool = FakePool(pool_id, path)
        self.props = props or {}

    def GetUniqueId(self):
        return self.uid

    def GetName(self):
        return "plate.mp4"

    def GetMediaPoolItem(self):
        return self.pool

    def GetDuration(self):
        return self.duration

    def GetSourceStartFrame(self):
        return self.left

    def GetSourceEndFrame(self):
        return self.left + self.duration

    def GetLeftOffset(self):
        return self.left

    def GetStart(self):
        return 86400

    def GetProperties(self):
        return {"ZoomX": 1.0, "Pan": 0.0, "Tilt": 0.0, **self.props}


@pytest.fixture
def fake_fusion(monkeypatch):
    comp = FakeComp(FakeMediaIn())
    tool = FakeTool(comp)
    item = FakeItem()
    state = {"xypath_refused": False}
    monkeypatch.setattr(body_track, "_boilerplate", lambda: (None, object(), None))
    comp.item = item
    monkeypatch.setattr(body_track.fu, "comp_target", lambda *a, **k: (item, comp))
    monkeypatch.setattr(body_track.fu, "find_tool", lambda c, name: tool)
    monkeypatch.setattr(body_track.fa, "_input_obj", lambda t, n: t.inp)
    real_attrs = body_track.fu.attrs_of
    monkeypatch.setattr(
        body_track.fu,
        "attrs_of",
        lambda obj: (
            {"INPS_DataType": obj.data_type} if isinstance(obj, FakeInput) else real_attrs(obj)
        ),
    )

    def attach_modifier(c, t, name, modifier):
        assert modifier == "XYPath"  # made by AddModifier, not comp.XYPath() (it would not render)
        if state["xypath_refused"]:
            raise WriteNotApplied("AddModifier('Center', 'XYPath') did not connect")
        t.inp.owner = FakeXYPath(c)
        return {"modifier": "XYPath"}

    def key_input(c, t, name, frame, value):
        t.inp.owner = FakePolyPath(c)
        t.polypath.clear()
        t.SetInput(name, {1: value[0], 2: value[1]}, frame)
        return {"keys": [frame], "modifier": "PolyPath"}

    monkeypatch.setattr(body_track.fa, "_attach", attach_modifier)
    monkeypatch.setattr(body_track.fa, "key_input", key_input)

    def give(kind, frames, value=(0.1, 0.1)):
        """Leave a path of ``kind`` ('xypath', 'polypath' or 'other') holding keys at ``frames``."""
        if kind == "xypath":
            owner = FakeXYPath(comp)
            for axis, v in zip("XY", value, strict=True):
                spline = FakeSpline(comp, stray=False)
                spline.keys = {float(f): v for f in frames}
                owner[axis] = spline
        else:
            owner = (FakePolyPath if kind == "polypath" else FakeOtherModifier)(comp)
            owner.frames = [float(f) for f in frames]
            tool.polypath = {float(f): value for f in frames}
        tool.inp.owner = owner
        return owner

    def reset():
        for t in comp.made:
            t.deleted = True
        tool.inp.owner = None
        tool.polypath.clear()

    return type(
        "F",
        (),
        {
            "tool": tool,
            "comp": comp,
            "state": state,
            "item": item,
            "give": staticmethod(give),
            "reset": staticmethod(reset),
        },
    )


def write_pose_file(
    tmp_path,
    n=10,
    first=3,
    width=128,
    height=96,
    range_first=2,
    kind="item",
    source_id="item-1",
    file_first=0,
    path="/media/plate.mp4",
    score=None,
):
    """A track on range offsets ``first .. first + n - 1``; the right wrist moves 1 px a frame."""
    xy = np.array([[[10.0 + f + j, 20.0 + 2 * f] for j in range(17)] for f in range(n)], np.float32)
    score = np.full((n, 17), 0.9, np.float32) if score is None else np.asarray(score, np.float32)
    np.savez_compressed(tmp_path / "track.npz", xy=xy, score=score, observed=np.ones(n, bool))
    data = {
        "kind": "cutmaster-body-pose",
        "version": 2,
        "track": 1,
        "arrays": "track.npz",
        "source": {
            "width": width,
            "height": height,
            "fps": 24.0,
            "kind": kind,
            "id": source_id,
            "file_first": file_first,
            "path": path,
            "pixel_aspect": 1.0,
        },
        "range": {"first_frame": range_first, "frames": n + first},
        "joints": list(pose.JOINTS),
        "first": first,
        "last": first + n - 1,
        "min_score": 0.3,
    }
    out = tmp_path / "track.json"
    out.write_text(json.dumps(data))
    index = tmp_path / "run-pose.json"
    index.write_text(
        json.dumps(
            {"kind": "cutmaster-body-pose-index", "tracks": [{"track": 1, "pose_json": str(out)}]}
        )
    )
    return str(out), str(index)


def attach(**over):
    call = dict(
        track=1, joint="right wrist", timeline_item_id="i", tool_name="Ell", check_frames=False
    )
    call.update(over)
    return body_track.attach_joint(**call)


def test_attach_joint_keys_the_joint_normalised_and_reads_it_back(fake_fusion, tmp_path, out_root):
    path, index = write_pose_file(tmp_path)
    res = attach(pose_file=index)
    assert res["verified"] is True and res["frames"]["keys_written"] == 10
    assert (
        res["frames"]["first"] == 5 and res["frames"]["last"] == 14
    )  # range_first + first .. + last
    x, y = fake_fusion.tool.keys[5.0]
    assert x == pytest.approx((10.0 + 0 + 10) / 128) and y == pytest.approx(1 - 20.0 / 96)
    assert res["readback"]["keys_in_range"] == 10 and res["readback"]["max_error"] < 1e-6
    assert res["readback"]["other_keys"] == [] and len(res["readback"]["sampled"]) >= 3
    assert res["source"] == {"kind": "item", "shift_frames": 0} and res["replaced_keys"] == 0
    assert res["route"] == "xypath" and res["modifier"] == "XYPath"
    assert res["replaced_modifier"] is None and res["readback"]["x_and_y_keys_match"] is True
    assert res["hidden"] == {"hidden_frames": 0, "hidden_spans": [], "skipped": False}
    assert fake_fusion.comp.undo == [("start", "CutMaster attach joint"), ("end", True)]


def test_attach_joint_offset_every_n_and_range(fake_fusion, tmp_path, out_root):
    path, _ = write_pose_file(tmp_path)
    res = attach(
        pose_file=path,
        joint="nose",
        every_n_frames=4,
        first_frame=6,
        last_frame=13,
        offset_px=[0, -10],
    )
    assert sorted(fake_fusion.tool.keys) == [6.0, 10.0, 13.0]  # every 4th, and the last always
    x, y = fake_fusion.tool.keys[6.0]
    assert y == pytest.approx(1 - (20.0 + 2 * (6 - 5) - 10) / 96) and res["verified"]


def test_attach_joint_refuses_what_it_cannot_do_before_writing(fake_fusion, tmp_path, out_root):
    path, index = write_pose_file(tmp_path)
    call = dict(pose_file=index, joint="nose")
    with pytest.raises(InvalidAddress, match="track 2 is not in"):
        attach(**call, track=2)
    with pytest.raises(InvalidAddress, match="nothing in"):
        attach(**call, first_frame=100, last_frame=110)
    with pytest.raises(InvalidAddress, match="unknown joint"):
        attach(pose_file=index, joint="tail")
    with pytest.raises(InvalidAddress, match="every_n_frames"):
        attach(**call, every_n_frames=0)
    with pytest.raises(InvalidAddress, match="not a file"):
        attach(pose_file=str(tmp_path / "nope.json"), joint="nose")
    fake_fusion.tool.inp.data_type = "Number"
    with pytest.raises(InvalidAddress, match="Point input"):
        attach(**call)
    assert fake_fusion.tool.keys == {} and fake_fusion.comp.undo == []


def test_an_old_pose_file_is_refused_with_the_way_forward(fake_fusion, tmp_path, out_root):
    path, _ = write_pose_file(tmp_path)
    data = json.loads(Path(path).read_text())
    data["version"] = 1
    Path(path).write_text(json.dumps(data))
    with pytest.raises(InvalidAddress, match="run cutmaster_track_body again"):
        attach(pose_file=path)


# --- B1: a pose is keyed only onto the picture it was made from


def test_a_pose_from_another_timeline_item_is_refused(fake_fusion, tmp_path, out_root):
    path, _ = write_pose_file(tmp_path, source_id="some-other-item")
    with pytest.raises(InvalidAddress, match="timeline item some-other-item"):
        attach(pose_file=path)
    assert fake_fusion.tool.keys == {}


def test_a_pose_from_another_pool_clip_or_file_is_refused(fake_fusion, tmp_path, out_root):
    path, _ = write_pose_file(tmp_path, kind="clip", source_id="a-different-clip")
    with pytest.raises(InvalidAddress, match="media pool clip a-different-clip"):
        attach(pose_file=path)
    path, _ = write_pose_file(tmp_path, kind="clip", source_id="clip-1", path="/media/other.mp4")
    with pytest.raises(InvalidAddress, match="other.mp4"):
        attach(pose_file=path)
    assert fake_fusion.tool.keys == {}


def test_a_pose_from_a_pool_clip_is_keyed_by_the_items_left_offset(fake_fusion, tmp_path, out_root):
    fake_fusion.item.left = fake_fusion.item.origin = 10  # the item starts 10 frames into the clip
    path, _ = write_pose_file(tmp_path, kind="clip", source_id="clip-1", range_first=20, first=3)
    res = attach(pose_file=path)
    # clip frame 23 is item frame 13; a pose made from the clip is not keyed at 23
    assert res["frames"]["first"] == 13 and res["frames"]["last"] == 22
    assert res["source"]["shift_frames"] == -10 and sorted(fake_fusion.tool.keys)[0] == 13.0


def test_a_retrimmed_item_shifts_the_keys_to_the_same_picture(fake_fusion, tmp_path, out_root):
    fake_fusion.item.left = (
        38  # was 40 when the pose was made: the item now starts 2 frames earlier
    )
    path, _ = write_pose_file(tmp_path, file_first=40, range_first=2, first=3)
    res = attach(pose_file=path)
    assert res["frames"]["first"] == 7 and res["source"]["shift_frames"] == 2
    assert any("re-trimmed" in w for w in res["warnings"])


def test_a_pose_that_the_trim_pushes_off_the_item_is_clipped_and_says_so(
    fake_fusion, tmp_path, out_root
):
    fake_fusion.item.left = (
        45  # trimmed 5 frames in: the first 5 pose frames are no longer on the item
    )
    path, _ = write_pose_file(tmp_path, file_first=40, range_first=2, first=3, n=10)
    fake_fusion.item.left = 48  # 8 frames in: pose frames at item frames -3..-1 are before the item
    res = attach(pose_file=path)
    assert res["frames"]["first"] == 0 and res["frames"]["last"] == 6
    assert any("3 of the track's frames lie outside the item" in w for w in res["warnings"])


def test_a_retimed_item_is_refused(fake_fusion, tmp_path, out_root):
    path, _ = write_pose_file(tmp_path)
    fake_fusion.item.GetSourceEndFrame = lambda: 300  # 200 timeline frames show 300 source frames
    with pytest.raises(InvalidAddress, match="retimed"):
        attach(pose_file=path)


# --- S3, S4, S6, N1: how many keys, over what, and what a failure leaves


def test_too_many_keys_are_refused_with_the_way_to_thin_them(
    fake_fusion, tmp_path, out_root, monkeypatch
):
    monkeypatch.setattr(body_track, "MAX_KEYS", 6)
    path, _ = write_pose_file(tmp_path, n=10)
    with pytest.raises(InvalidAddress, match="every_n_frames=3") as err:
        attach(pose_file=path)
    assert "over the 6 one call writes" in str(err.value)
    assert fake_fusion.tool.keys == {} and fake_fusion.comp.made == []
    assert attach(pose_file=path, every_n_frames=3)["frames"]["keys_written"] == 4


def test_the_path_is_one_xypath_with_a_spline_per_axis_and_no_stray_keys(
    fake_fusion, tmp_path, out_root
):
    path, _ = write_pose_file(tmp_path)
    res = attach(pose_file=path)
    xy, sx, sy = fake_fusion.comp.live()
    assert isinstance(xy, FakeXYPath) and xy["X"].owner is sx and xy["Y"].owner is sy
    # the spline's own key at frame 0 (a new spline has one) is gone, and the keys went in with
    # replace=False (True drops the first key)
    assert sorted(sx.keys) == sorted(sy.keys) == [float(f) for f in range(5, 15)]
    assert sx.set_calls == [False] and sy.set_calls == [False]
    assert res["readback"]["other_keys"] == [] and res["readback"]["keys_on_input"] == 10


def test_an_xypath_that_does_not_render_the_keys_falls_back_to_a_polypath_and_cleans_up(
    fake_fusion, tmp_path, out_root
):
    path, _ = write_pose_file(tmp_path)
    fake_fusion.tool.renders_default = True  # the path reads back as the default after frame 0
    res = attach(pose_file=path)
    fake_fusion.tool.renders_default = False
    assert res["route"] == "polypath" and res["modifier"] == "PolyPath" and res["verified"] is True
    assert any("XYPath route failed" in w and "as a PolyPath" in w for w in res["warnings"])
    # the XYPath and both splines it made are gone; only the PolyPath is in the comp
    assert [type(t).__name__ for t in fake_fusion.comp.live()] == ["FakePolyPath"]
    assert res["readback"]["keys_in_range"] == 10


def test_every_way_the_xypath_route_can_fail_falls_back(fake_fusion, tmp_path, out_root):
    path, _ = write_pose_file(tmp_path)
    fake_fusion.state["xypath_refused"] = True  # AddModifier did not connect
    assert attach(pose_file=path)["route"] == "polypath"
    fake_fusion.reset()
    fake_fusion.state["xypath_refused"] = False
    fake_fusion.comp.splines_fail = True  # comp.BezierSpline() gave nothing
    res = attach(pose_file=path, replace=True)
    assert res["route"] == "polypath" and res["verified"] is True
    assert [type(t).__name__ for t in fake_fusion.comp.live()] == ["FakePolyPath"]


def test_the_polypath_fallback_takes_fewer_keys_and_leaves_nothing_when_it_refuses(
    fake_fusion, tmp_path, out_root, monkeypatch
):
    monkeypatch.setattr(body_track, "MAX_KEYS_POLYPATH", 6)
    fake_fusion.state["xypath_refused"] = True
    path, _ = write_pose_file(tmp_path, n=10)
    with pytest.raises(WriteNotApplied, match="fallback takes at most 6 keys.*every_n_frames=3"):
        attach(pose_file=path)
    assert fake_fusion.tool.keys == {} and fake_fusion.comp.live() == []
    assert attach(pose_file=path, every_n_frames=3)["route"] == "polypath"


def test_any_existing_path_needs_replace_and_replace_removes_all_of_it(
    fake_fusion, tmp_path, out_root
):
    path, _ = write_pose_file(tmp_path)
    old = fake_fusion.give("xypath", (0, 7, 9, 40))
    old_tools = [old, old["X"].owner, old["Y"].owner]
    with pytest.raises(InvalidAddress, match="already has a XYPath with 4 key.*replace=True"):
        attach(pose_file=path)
    assert sorted(fake_fusion.tool.keys) == [0.0, 7.0, 9.0, 40.0] and fake_fusion.comp.undo == []
    res = attach(pose_file=path, replace=True)
    assert res["replaced_keys"] == 4 and res["replaced_modifier"] == "XYPath" and res["verified"]
    # the old XYPath and its splines are deleted, not left to pile up, and its keys are gone
    assert all(t.deleted for t in old_tools)
    assert sorted(fake_fusion.tool.keys) == [float(f) for f in range(5, 15)]
    assert res["readback"]["other_keys"] == []


def test_a_polypath_is_replaced_by_an_xypath_and_counted(fake_fusion, tmp_path, out_root):
    path, _ = write_pose_file(tmp_path)
    old = fake_fusion.give("polypath", (0, 7, 9))
    with pytest.raises(InvalidAddress, match="already has a PolyPath with 3 key"):
        attach(pose_file=path)
    res = attach(pose_file=path, replace=True)
    assert old.deleted and res["replaced_keys"] == 3 and res["replaced_modifier"] == "PolyPath"
    assert res["route"] == "xypath"


def test_an_input_driven_by_something_else_or_an_expression_is_refused(
    fake_fusion, tmp_path, out_root
):
    path, _ = write_pose_file(tmp_path)
    other = fake_fusion.give("other", (0, 1))
    for replace in (False, True):  # replace=True does not remove a modifier this tool did not make
        with pytest.raises(InvalidAddress, match="driven by Expression"):
            attach(pose_file=path, replace=replace)
    assert fake_fusion.comp.undo == []
    fake_fusion.reset()
    fake_fusion.tool.inp.expression = "time"
    with pytest.raises(InvalidAddress, match="has an expression"):
        attach(pose_file=path, replace=True)
    assert fake_fusion.comp.undo == [] and fake_fusion.comp.made == [other]


def test_a_joint_that_is_never_seen_is_refused_and_a_hidden_one_is_reported(
    fake_fusion, tmp_path, out_root
):
    score = np.full((10, 17), 0.9)
    score[:, 10] = 0.05  # the right wrist is never seen
    path, _ = write_pose_file(tmp_path, score=score)
    with pytest.raises(InvalidAddress, match="never seen"):
        attach(pose_file=path)
    score = np.full((10, 17), 0.9)
    score[2:5, 10] = 0.0  # lost on pose frames 2..4 (item frames 7..9)
    score[8, 10] = 0.1
    path, _ = write_pose_file(tmp_path, score=score)
    res = attach(pose_file=path)
    assert res["hidden"]["hidden_frames"] == 4 and res["hidden"]["hidden_spans"] == [
        [7, 9],
        [13, 13],
    ]
    assert (
        any("interpolated guesses" in w for w in res["warnings"])
        and res["frames"]["keys_written"] == 10
    )
    fake_fusion.reset()
    skipped = attach(pose_file=path, skip_hidden=True)
    assert skipped["frames"]["keys_written"] == 6 and skipped["hidden"]["skipped"] is True
    assert sorted(fake_fusion.tool.keys) == [5.0, 6.0, 10.0, 11.0, 12.0, 14.0]


def test_a_write_that_fails_part_way_says_how_far_and_how_to_undo(fake_fusion, tmp_path, out_root):
    fake_fusion.state["xypath_refused"] = True  # so it is the one-key-at-a-time route that fails
    fake_fusion.tool.fail_after = 4
    path, _ = write_pose_file(tmp_path)
    with pytest.raises(WriteNotApplied) as err:
        attach(pose_file=path)
    text = str(err.value)
    assert (
        "keys_written_before_failure=4" in text and "Edit > Undo" in text and "replace=True" in text
    )
    assert fake_fusion.comp.undo[-1] == ("end", True)  # the undo group is closed, so Undo works


def test_a_failed_xypath_leaves_the_comp_as_it_was(fake_fusion, tmp_path, out_root):
    fake_fusion.state["xypath_refused"] = True
    fake_fusion.tool.fail_after = 0  # and the fallback fails at once
    path, _ = write_pose_file(tmp_path)
    with pytest.raises(WriteNotApplied):
        attach(pose_file=path)
    assert fake_fusion.comp.live() == [fake_fusion.tool.inp.owner]  # at most the PolyPath


def test_a_track_that_covers_part_of_the_range_asked_for_says_so(fake_fusion, tmp_path, out_root):
    path, _ = write_pose_file(tmp_path)  # pose on item frames 5..14
    res = attach(pose_file=path, first_frame=0, last_frame=30)
    assert res["frames"]["first"] == 5 and res["frames"]["last"] == 14
    assert any("covers item frames 5 to 14 of the 0..30" in w for w in res["warnings"])


def test_the_comp_and_the_item_are_checked_and_warned_about(fake_fusion, tmp_path, out_root):
    path, _ = write_pose_file(tmp_path)
    fake_fusion.item.props = {"ZoomX": 1.5, "Pan": 10.0}
    fake_fusion.comp.media_in = FakeMediaIn(96, 128)  # a portrait comp image for a landscape pose
    res = attach(pose_file=path)
    assert any("has a transform" in w and "ZoomX=1.5" in w for w in res["warnings"])
    assert any("comp image is 96x128" in w for w in res["warnings"])
    assert res["item_transform"]["ZoomX"] == 1.5
    fake_fusion.comp.media_in = None  # no MediaIn at all: that is said, not skipped
    res = attach(pose_file=path, replace=True)
    assert any("no MediaIn tool" in w for w in res["warnings"])


# --- the frame check


def _install_capture(monkeypatch, scale=1, shift=0.0, follow=None):
    """Export fake frames with a red dot where the effect is. By default it sits where the pose says
    (``shift`` moves it); with ``follow=fake_fusion`` it sits where Fusion would draw it: at the keyed
    value of the comp time item frame ``f`` shows, which is ``f + left offset - origin``."""
    import contextlib

    from PIL import Image, ImageDraw

    tl = type(
        "Tl",
        (),
        {"GetSettings": lambda s: {"timelineResolutionWidth": 128, "timelineResolutionHeight": 96}},
    )()
    proj = type("P", (), {"GetCurrentTimeline": lambda s: tl})()
    monkeypatch.setattr(body_track, "_boilerplate", lambda: (None, proj, None))

    def capture(frames, **k):
        rows = []
        for fr in frames:
            f = fr - 86400
            x, y = (10.0 + (f - 5) + 10 + shift) * scale, (20.0 + 2 * (f - 5)) * scale
            if follow is not None:
                keys = follow.tool.keys
                t = f + follow.item.left - follow.item.origin
                nearest = min(keys, key=lambda k: abs(k - t))  # a spline holds its end values
                kx, ky = keys[nearest]
                x, y = kx * 128 * scale, (1 - ky) * 96 * scale
            im = Image.new("RGB", (128 * scale, 96 * scale), (30, 30, 30))
            ImageDraw.Draw(im).ellipse(
                [x - 4 * scale, y - 4 * scale, x + 4 * scale, y + 4 * scale], fill=(255, 0, 0)
            )
            p = Path(k["output_dir"]) / f"f{fr}.png"
            im.save(p)
            rows.append({"frame": fr, "path": str(p)})
        return rows

    monkeypatch.setattr(
        body_track.media,
        "captured_frames",
        contextlib.contextmanager(lambda frames, **k: (yield capture(frames, **k))),
    )


def test_the_frame_check_finds_the_effect_in_the_exported_frame(
    fake_fusion, tmp_path, out_root, monkeypatch
):
    _install_capture(monkeypatch)
    path, _ = write_pose_file(tmp_path)
    call = dict(
        pose_file=path,
        joint="right_wrist",
        probe_colour=[255, 0, 0],
        output_dir=str(out_root),
        check_frames=True,
    )
    res = attach(**call)
    check = res["frame_check"]
    assert check["within_12px"] is True and len(check["checks"]) == 3
    assert all(c["distance_px"] <= 2 for c in check["checks"])
    assert Path(check["checks"][0]["marked"]).is_file()
    # the effect is not on the joint: the check must say so
    _install_capture(monkeypatch, shift=40)
    fake_fusion.reset()
    assert attach(**call)["frame_check"]["within_12px"] is False
    # without a probe colour there is no verdict, only marked images to look at
    fake_fusion.reset()
    nocolour = attach(**{**call, "probe_colour": None})
    assert nocolour["frame_check"]["within_12px"] is None
    assert "open each marked image" in nocolour["frame_check"]["how"]


def test_the_frame_check_scales_by_the_exported_picture_not_the_timeline(
    fake_fusion, tmp_path, out_root, monkeypatch
):
    _install_capture(monkeypatch, scale=2)  # the export is 256x192 on a 128x96 timeline
    path, _ = write_pose_file(tmp_path)
    res = attach(
        pose_file=path,
        joint="right_wrist",
        probe_colour=[255, 0, 0],
        output_dir=str(out_root),
        check_frames=True,
    )
    check = res["frame_check"]
    assert check["within_12px"] is True and all(c["distance_px"] <= 3 for c in check["checks"])
    assert check["checks"][0]["expected_px"][0] == pytest.approx(2 * (10.0 + 10), abs=1.5)


def test_a_joint_at_the_frame_edge_is_not_judged(fake_fusion, tmp_path, out_root, monkeypatch):
    _install_capture(monkeypatch)
    path, _ = write_pose_file(tmp_path)
    arrays = np.load(tmp_path / "track.npz")
    xy = arrays["xy"].copy()
    xy[:, 10, 1] = 95.0  # the right wrist is on the bottom edge on every frame
    np.savez_compressed(
        tmp_path / "track.npz", xy=xy, score=arrays["score"], observed=arrays["observed"]
    )
    res = attach(
        pose_file=path,
        joint="right_wrist",
        probe_colour=[255, 0, 0],
        output_dir=str(out_root),
        check_frames=True,
    )
    checks = res["frame_check"]["checks"]
    assert all("edge" in c and "found_px" not in c for c in checks)
    assert res["frame_check"]["within_12px"] is None and res["verified"] is True


# --- a head-trimmed item: the comp's time is anchored to the in-point it was made at


def _trimmed(fake_fusion, *, origin=30, left=36):
    """An item first placed at file frame ``origin`` and since trimmed to start at ``left``."""
    fake_fusion.item.origin, fake_fusion.item.left = origin, left


def test_keys_go_at_the_comp_time_the_frame_shows_not_at_the_item_frame(
    fake_fusion, tmp_path, out_root
):
    _trimmed(fake_fusion)  # item frame f shows comp time f + 6 (measured: 6, -5 and 0 live)
    path, _ = write_pose_file(tmp_path, file_first=36, range_first=0, first=0)
    res = attach(pose_file=path)
    assert res["source"]["shift_frames"] == 0 and res["frames"]["first"] == 0
    assert res["frames"]["comp_time_shift"] == 6 and res["verified"] is True
    assert sorted(fake_fusion.tool.keys) == [float(t) for t in range(6, 16)]
    # the key at comp time 6 is the pose of item frame 0, the picture Fusion shows at item frame 0
    x, y = fake_fusion.tool.keys[6.0]
    assert x == pytest.approx((10.0 + 10) / 128) and y == pytest.approx(1 - 20.0 / 96)
    assert [s["frame"] for s in res["readback"]["sampled"]][0] == 0  # reported as item frames


def test_a_trim_before_the_origin_and_a_comp_made_after_the_trim(fake_fusion, tmp_path, out_root):
    path, _ = write_pose_file(tmp_path, file_first=25, range_first=0, first=0)
    _trimmed(fake_fusion, origin=30, left=25)  # trimmed earlier than it was placed: shift -5
    assert attach(pose_file=path)["frames"]["comp_time_shift"] == -5
    assert min(fake_fusion.tool.keys) == -5.0
    fake_fusion.reset()
    _trimmed(fake_fusion, origin=25, left=25)  # a comp made after the trim has its origin there
    assert attach(pose_file=path)["frames"]["comp_time_shift"] == 0


def test_a_retrim_after_tracking_still_lands_on_the_same_picture(fake_fusion, tmp_path, out_root):
    # tracked when the item started at file frame 36 (pose frame 0 = file frame 36), trimmed since to
    # 40: the picture of file frame 40 is item frame 0 now and comp time 40 - 30 = 10
    _trimmed(fake_fusion, origin=30, left=40)
    path, _ = write_pose_file(tmp_path, file_first=36, range_first=0, first=0)
    res = attach(pose_file=path)
    assert res["source"]["shift_frames"] == -4 and res["frames"]["first"] == 0
    assert res["frames"]["comp_time_shift"] == 10
    # file frame 36 + 4 = 40 is the pose's 5th sample; the first key (comp time 10) is that sample
    x, _y = fake_fusion.tool.keys[10.0]
    assert x == pytest.approx((10.0 + 4 + 10) / 128)


def test_the_frame_check_passes_on_a_trimmed_item_and_fails_the_old_placement(
    fake_fusion, tmp_path, out_root, monkeypatch
):
    _trimmed(fake_fusion, origin=30, left=40)
    path, _ = write_pose_file(tmp_path, file_first=40, range_first=2, first=3)
    call = dict(
        pose_file=path,
        joint="right_wrist",
        probe_colour=[255, 0, 0],
        output_dir=str(out_root),
        check_frames=True,
    )
    _install_capture(monkeypatch, follow=fake_fusion)
    res = attach(**call)
    assert res["frame_check"]["within_12px"] is True and res["verified"] is True
    # keys at the item's frame numbers (what the tool used to do) put the effect on the wrong picture
    fake_fusion.reset()
    monkeypatch.setattr(body_track, "_comp_time_shift", lambda comp, item: (0, []))
    bad = attach(**call)
    assert bad["frame_check"]["within_12px"] is False
    assert bad["verified"] is False  # the keys read back as written, but the picture disagrees
    assert any("not where the joint is" in w for w in bad["warnings"])


def test_verified_is_never_true_while_the_frame_check_says_the_effect_is_elsewhere(
    fake_fusion, tmp_path, out_root, monkeypatch
):
    _install_capture(monkeypatch, shift=40)  # the effect is 40 px from the joint
    path, _ = write_pose_file(tmp_path)
    res = attach(
        pose_file=path,
        joint="right_wrist",
        probe_colour=[255, 0, 0],
        output_dir=str(out_root),
        check_frames=True,
    )
    assert res["frame_check"]["within_12px"] is False and res["verified"] is False
    assert res["readback"]["max_error"] < 1e-6  # the keys themselves are as written


def test_a_comp_time_that_cannot_be_read_or_that_disagrees_is_not_verified(
    fake_fusion, tmp_path, out_root
):
    path, _ = write_pose_file(tmp_path)
    fake_fusion.comp.item = None  # no COMPN_ attributes at all
    res = attach(pose_file=path)
    assert res["verified"] is False and res["frames"]["comp_time_shift"] == 0
    assert any("COMPN_GlobalStart) could not be read" in w for w in res["warnings"])
    fake_fusion.reset()
    _trimmed(fake_fusion)
    path, _ = write_pose_file(tmp_path, file_first=36)
    fake_fusion.comp.item = fake_fusion.item
    fake_fusion.comp.GetAttrs = lambda: {"COMPN_GlobalStart": -30.0, "COMPN_RenderStart": 0.0}
    res = attach(pose_file=path)  # left 36 + GlobalStart -30 = 6, but RenderStart says 0
    assert res["verified"] is False and any("anchors disagree" in w for w in res["warnings"])


# --- S5: orphan splines an Undo left behind


def test_replace_sweeps_xypath_splines_that_connect_to_nothing(fake_fusion, tmp_path, out_root):
    path, _ = write_pose_file(tmp_path)
    comp = fake_fusion.comp
    fake_fusion.give("xypath", (0, 5))
    left_over = [
        FakeSpline(comp, stray=False, name="EllCenterXYPath1X"),  # what Undo leaves
        FakeSpline(comp, stray=False, name="XYPath1Y1"),
    ]
    mine = FakeSpline(comp, stray=False, name="MySmoothing")  # not an XYPath spline
    res = attach(pose_file=path, replace=True)
    assert sorted(res["orphan_splines_removed"]) == ["EllCenterXYPath1X", "XYPath1Y1"]
    assert all(t.deleted for t in left_over) and not mine.deleted
    # the splines of the path just written have the same kind of name and are connected: kept
    live = [t.name for t in comp.live() if isinstance(t, FakeSpline)]
    assert sorted(live) == ["EllCenterXYPath1X", "EllCenterXYPath1X", "MySmoothing"]
    assert res["verified"] is True


def test_a_first_attach_does_not_sweep(fake_fusion, tmp_path, out_root):
    path, _ = write_pose_file(tmp_path)
    stray = FakeSpline(fake_fusion.comp, stray=False, name="XYPath3X")
    res = attach(pose_file=path)
    assert res["orphan_splines_removed"] == [] and not stray.deleted


# --- the argument messages


def test_a_reversed_range_has_its_own_message(fake_fusion, tmp_path, out_root, monkeypatch):
    path, _ = write_pose_file(tmp_path)
    with pytest.raises(InvalidAddress, match="last_frame 10 is before first_frame 30"):
        attach(pose_file=path, first_frame=30, last_frame=10)
    with pytest.raises(InvalidAddress, match="last_frame 5 is before first_frame 9"):
        body_track.track_body(source="item", first_frame=9, last_frame=5)


# ---------------------------------------------------------------------------
# The real models (gated: CUTMASTER_REAL_MODELS=1 and the weights cached; never downloads)
# ---------------------------------------------------------------------------


def _real_clip():
    media = os.environ.get("CUTMASTER_TEST_MEDIA")
    if not media or not Path(media).is_file():
        pytest.skip("CUTMASTER_TEST_MEDIA must name a clip with a person (not in the repo)")
    return media


def _real_weights():
    pytest.importorskip("torch")
    if not body_track._pose_cached("vitpose-base") or reframe.models_ready("rfdetr-nano"):
        pytest.skip(
            "weights are not downloaded: cutmaster-ai models fetch vitpose-base rfdetr-nano yunet"
        )


@pytest.mark.real_models
@needs_ffmpeg
def test_real_vitpose_finds_the_body_with_no_network(tmp_path, monkeypatch, out_root):
    _real_weights()
    media = _real_clip()

    device = reframe.pick_device("auto")
    # load everything first (loading may read the cache); only inference must stay offline
    models = reframe.load_models("rfdetr-nano", device)
    estimator = pose.PoseEstimator("vitpose-base", device)

    def no_net(*a, **k):
        raise RuntimeError("a network call was made during pose estimation")

    import huggingface_hub
    import huggingface_hub.file_download as fd

    for target, name in (
        (socket.socket, "connect"),
        (socket, "getaddrinfo"),
        (huggingface_hub, "hf_hub_download"),
        (huggingface_hub, "snapshot_download"),
        (fd, "http_get"),
        (fd, "get_hf_file_metadata"),
    ):
        if hasattr(target, name):
            monkeypatch.setattr(target, name, no_net)
    from cutmaster_ai.utils import sam

    info = sam.probe_video(media)
    first = int(os.environ.get("CUTMASTER_TEST_FIRST_FRAME", "0"))
    res = body_track._track_job(
        {
            "path": media,
            "file_first": 0,
            "first": first,
            "count": 24,
            "fps": info["fps"],
            "info": info,
            "step": 1,
            "model": "vitpose-base",
            "detector": "rfdetr-nano",
            "device": device,
            "load_models": lambda d, dev: models,
            "load_pose": lambda m, dev: estimator,
            "overlay": pose_draw.parse_overlay("skeleton"),
            "people": None,
            "out_dir": str(tmp_path / "real"),
            "stem": "real",
            "source_kind": "item",
            "pixel_aspect": 1.0,
            "start_tc": "01:00:00:00",
            "source_id": "x",
            "warnings": [],
            "find_cuts": lambda p, a, b: [],
        }
    )
    assert res["tracks"], res["warnings"]
    assert res["quality"]["mean_score"] > 0.35 and res["overlay"]["readback"]["verified"]
    assert res["model"]["device"] == device
    _, arrays = load_pose(res["tracks"][0]["pose_json"])
    nose, wrist = arrays["xy"][0][0], arrays["xy"][0][10]
    assert 0 <= nose[0] <= info["width"] and 0 <= nose[1] <= info["height"]
    assert np.isfinite(wrist).all() and res["seconds"]["pose_per_person"] < 1.0


@pytest.mark.real_models
def test_real_every_pinned_model_loads_and_returns_17_keypoints():
    _real_weights()
    box = [[40.0, 20.0, 200.0, 260.0]]
    rgb = np.random.default_rng(0).integers(0, 255, (300, 300, 3), dtype=np.uint8)
    for model_id in pose.MODELS:
        if not body_track._pose_cached(model_id):
            continue
        est = pose.PoseEstimator(model_id, "cpu")
        ((xy, score),) = est.estimate(rgb, box)
        assert xy.shape == (17, 2) and score.shape == (17,), model_id
        est.close()
