# ruff: noqa: F811 - the matting tests' fixtures are imported by name and used as arguments
"""L7-O-008: cutmaster_estimate_depth, offline.

No torch and no weights: the depth predictor is replaced by a fake. The frame decoding, the matte
writer and the job run against real ffmpeg and ffprobe on synthetic video; placement runs against
the title-test fakes the matting tests use.
"""

from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path

import numpy as np
import pytest
from l5_title_fakes import START
from test_l7_matting import (  # noqa: F401 - fixtures used by name
    decode_gray,
    fake_sam,
    make_video,
    out_root,
    shot,
    v_items,
    wait_for,
)

from cutmaster_ai.errors import InvalidAddress
from cutmaster_ai.utils import depth, jobs, matte
from cutmaster_ai.workflows import matting

pytestmark = pytest.mark.skipif(
    subprocess.run(["which", "ffmpeg"], capture_output=True).returncode != 0,
    reason="needs ffmpeg and ffprobe",
)


class FakeDepth:
    """Stands in for Predictor: a left-to-right ramp, nearer (larger) on the right, 2x per frame."""

    instances: list = []

    def __init__(self, model, device, fail_on=()):
        self.device, self.fail_on, self.seen = device, fail_on, 0
        FakeDepth.instances.append(self)

    def predict(self, frames):
        if self.device in self.fail_on:
            raise RuntimeError(f"{self.device} op not supported")
        h, w = frames[0].shape[:2]
        ramp = np.tile(np.linspace(0.0, 10.0, w, dtype=np.float32), (h, 1))
        self.seen += len(frames)
        return [ramp * (1.0 + 0.05 * i) for i in range(len(frames))]

    def close(self):
        pass


@pytest.fixture
def fake_depth(monkeypatch):
    FakeDepth.instances = []
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")  # nothing in the offline suite may download weights
    monkeypatch.setattr(depth, "load_predictor", lambda model, device: FakeDepth(model, device))
    monkeypatch.setattr(
        depth, "pick_device", lambda request="auto": "cpu" if request == "auto" else request
    )
    monkeypatch.setattr(depth, "depth_status", lambda: {"available": True, "missing": []})
    return FakeDepth


# ---------------------------------------------------------------------------
# Model choice
# ---------------------------------------------------------------------------


def test_every_size_is_offered_and_its_licence_is_named():
    assert depth.model_id("small") == "depth-anything/Depth-Anything-V2-Small-hf"
    assert depth.model_id("") == "depth-anything/Depth-Anything-V2-Small-hf"
    assert depth.licence_of(depth.model_id("small")) == "Apache-2.0"
    assert depth.licence_note(depth.model_id("small")) is None
    for size in ("base", "large"):
        name = depth.model_id(size)
        assert depth.licence_of(name) == "CC-BY-NC-4.0"
        assert "non-commercial" in depth.licence_note(name)
    custom = "someone/depth-model"
    assert depth.model_id(custom) == custom
    assert "model card" in depth.licence_of(custom)
    assert "check its licence" in depth.licence_note(custom)
    with pytest.raises(InvalidAddress, match="Hugging Face id"):
        depth.model_id("video-small")


def test_without_the_extra_the_error_names_it(seg_shot, monkeypatch):
    monkeypatch.setattr(depth, "depth_status", lambda: {"available": False, "missing": ["torch"]})
    before = len(jobs.list_jobs())
    with pytest.raises(depth.DepthUnavailable, match="torch") as err:
        matting.estimate_depth(source="item-plate")
    assert "cutmaster-ai[depth]" in err.value.remediation
    assert len(jobs.list_jobs()) == before


def test_pick_device_without_torch_raises_the_depth_error(monkeypatch):
    def no_torch(request="auto"):
        raise depth.sam.SamUnavailable("torch is not installed")

    monkeypatch.setattr(depth.sam, "pick_device", no_torch)
    with pytest.raises(depth.DepthUnavailable) as err:
        depth.pick_device("auto")
    assert "cutmaster-ai[depth]" in err.value.remediation


# ---------------------------------------------------------------------------
# One range for the clip
# ---------------------------------------------------------------------------


def test_one_range_for_every_frame_not_one_per_frame():
    wide = np.linspace(0.0, 10.0, 1000, dtype=np.float32).reshape(10, 100)
    narrow = wide * 0.5  # the same scene seen with half the model's scale on this frame
    low, high = depth.clip_range([wide, narrow])
    a = depth.normalise(wide, low, high)
    b = depth.normalise(narrow, low, high)
    assert a.max() > 0.95 and 0.45 < b.max() < 0.6  # per-frame stretching would make both 1.0
    assert a.min() >= 0.0 and a.max() <= 1.0 and a.dtype == np.float32


def test_range_ignores_outliers_with_percentiles():
    frame = np.linspace(0.0, 10.0, 10000, dtype=np.float32).reshape(100, 100)
    frame[0, 0] = 1e6
    low, high = depth.clip_range([frame])
    assert high < 11.0 and low < 1.0


def test_near_is_white_by_default_and_invert_flips_it():
    d = np.array([[0.0, 5.0, 10.0]], np.float32)
    assert depth.normalise(d, 0.0, 10.0).tolist() == [[0.0, 0.5, 1.0]]
    assert depth.normalise(d, 0.0, 10.0, invert=True).tolist() == [[1.0, 0.5, 0.0]]


def test_a_flat_range_gives_a_black_frame_not_a_division_by_zero():
    flat = np.full((4, 4), 3.0, np.float32)
    low, high = depth.clip_range([flat])
    assert depth.normalise(flat, low, high).max() == 0.0


def test_frame_change_is_zero_for_a_still_scene():
    frame = np.linspace(0.0, 10.0, 100, dtype=np.float32).reshape(10, 10)
    assert depth.frame_change([frame, frame, frame], 0.0, 10.0) == 0.0
    assert 0.05 < depth.frame_change([frame, frame + 1.0], 0.0, 10.0) < 0.15


# ---------------------------------------------------------------------------
# estimate_video without torch
# ---------------------------------------------------------------------------


def test_estimate_video_decodes_the_range_and_returns_one_frame_each(tmp_path, fake_depth):
    path = make_video(tmp_path / "v.mp4", frames=8)
    est = depth.estimate_video(path, 2, 5, max_dimension=64)
    assert len(est.raw) == 5 and est.size == (64, 48) and est.source_size == (128, 96)
    assert est.device == "cpu" and est.model == "depth-anything/Depth-Anything-V2-Small-hf"
    assert fake_depth.instances[0].seen == 5


def test_estimate_video_falls_back_to_cpu_when_mps_fails(tmp_path, monkeypatch):
    path = make_video(tmp_path / "v.mp4", frames=4)
    monkeypatch.setattr(depth, "pick_device", lambda request="auto": "mps")
    monkeypatch.setattr(
        depth, "load_predictor", lambda model, device: FakeDepth(model, device, fail_on=("mps",))
    )
    est = depth.estimate_video(path, 0, 4)
    assert est.device == "cpu" and "mps failed" in est.notes[0]


def test_a_failure_on_cpu_is_not_hidden(tmp_path, monkeypatch):
    path = make_video(tmp_path / "v.mp4", frames=4)
    monkeypatch.setattr(depth, "pick_device", lambda request="auto": "cpu")
    monkeypatch.setattr(
        depth, "load_predictor", lambda model, device: FakeDepth(model, device, fail_on=("cpu",))
    )
    with pytest.raises(RuntimeError, match="cpu op"):
        depth.estimate_video(path, 0, 4)


def test_a_range_past_the_end_is_refused_before_the_model_loads(tmp_path, fake_depth):
    path = make_video(tmp_path / "v.mp4", frames=4)
    with pytest.raises(InvalidAddress, match="only"):
        depth.estimate_video(path, 2, 5)
    assert fake_depth.instances == []


# ---------------------------------------------------------------------------
# 16-bit through the matte writer
# ---------------------------------------------------------------------------


def levels(path):
    """Distinct luma levels of the first frame of a clip, read as 16-bit gray through ffmpeg."""
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-frames:v", "1", "-vf", "format=gray16le"]
        + ["-f", "rawvideo", "-"],
        capture_output=True,
        check=True,
    ).stdout
    return len(set(np.frombuffer(raw, "<u2").tolist()))


def test_sixteen_bit_gray_holds_more_than_256_levels(out_root):
    ramp = np.tile(np.linspace(0.0, 1.0, 1024, dtype=np.float32), (16, 1))
    eight = matte.write_matte([ramp, ramp], out_root / "e.mov", fps=24, fmt="gray")
    sixteen = matte.write_matte([ramp, ramp], out_root / "s.mov", fps=24, fmt="gray", bits=16)
    assert levels(eight["path"]) <= 256 and levels(sixteen["path"]) > 600
    assert sixteen["bits"] == 16 and sixteen["verified"] is True


def test_sixteen_bit_accepts_uint8_uint16_and_float(out_root):
    frames = [
        np.zeros((4, 8), np.uint8),
        np.full((4, 8), 65535, np.uint16),
        np.full((4, 8), 0.5, np.float32),
    ]
    res = matte.write_matte(frames, out_root / "m.mov", fps=24, fmt="gray", bits=16)
    got = decode_gray(res["path"])
    assert got.shape == (3, 4, 8) and got[0].max() <= 17 and got[1].min() >= 235
    assert 120 <= got[2].mean() <= 136


def test_bits_other_than_8_or_16_is_refused(out_root):
    with pytest.raises(InvalidAddress, match="bits"):
        matte.write_matte([np.zeros((4, 4), np.uint8)], out_root / "b.mov", fps=24, bits=12)
    assert not (out_root / "b.mov").exists()


# ---------------------------------------------------------------------------
# The tool
# ---------------------------------------------------------------------------


@pytest.fixture
def seg_shot(shot, out_root):  # noqa: F811
    shot.out = out_root / "depth"
    return shot


def run_depth(shot, **kw):
    return matting.estimate_depth(
        **{"source": "item-plate", "output_dir": str(shot.out), "invert": False, **kw}
    )


def test_estimate_depth_returns_a_job_then_a_depth_clip(seg_shot, fake_depth):
    started = run_depth(seg_shot)
    assert started["state"] == "running" and started["near"] == "white"
    assert started["licence"] == "Apache-2.0" and started["output"] == "gray"
    assert started["range"] == {"first_frame": 0, "last_frame": 9, "frames": 10, "fps": 24.0}
    snap = wait_for(started["job_id"])
    assert snap["state"] == "done", snap.get("error")
    res = snap["result"]
    clip = res["depth"]
    got = decode_gray(clip["path"])
    assert got.shape == (10, 96, 128) and clip["frames"] == 10  # the file's size, the range's count
    assert clip["start_timecode"] == "00:00:00:00" and clip["bits"] == 16
    assert got[0, 48, 120] > got[0, 48, 5] + 150  # near (the right of the ramp) is white
    assert res["preview"]["path"].endswith("-depth-preview.png")
    assert Path(res["preview"]["path"]).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert res["model"].endswith("Depth-Anything-V2-Small-hf") and res["device"] == "cpu"
    assert res["place_with"] == {
        "tool": "cutmaster_place_matte",
        "matte_clip": clip["path"],
        "source": "item-plate",
        "first_frame": 0,
    }
    assert clip["range"]["scope"] == "one range for every frame of the clip"
    assert res["warnings"] == [] and 0.0 <= clip["mean_frame_change"] < 0.2


def test_invert_makes_near_black(seg_shot, fake_depth):
    started = run_depth(seg_shot, invert=True)
    assert started["near"] == "black"
    got = decode_gray(wait_for(started["job_id"])["result"]["depth"]["path"])
    assert got[0, 48, 5] > got[0, 48, 120] + 150


def test_prores4444_output_carries_depth_in_alpha(seg_shot, fake_depth):
    res = wait_for(run_depth(seg_shot, output="prores4444")["job_id"])["result"]
    assert res["depth"]["format"] == "prores4444"
    alpha = decode_gray(res["depth"]["path"], "alpha")
    assert alpha[0, 48, 120] > alpha[0, 48, 5] + 150


def test_a_sub_range_keeps_timecode_and_frame_count(seg_shot, fake_depth):
    seg_shot.clip.props["Start TC"] = "01:00:00:00"
    seg_shot.item.src_start, seg_shot.item.src_end = 86400 + 3, 86400 + 13
    started = run_depth(seg_shot, first_frame=2, last_frame=5)
    assert started["start_timecode"] == "01:00:00:05" and started["range"]["frames"] == 4
    res = wait_for(started["job_id"])["result"]
    assert res["depth"]["frames"] == 4 and res["depth"]["start_timecode"] == "01:00:00:05"
    assert fake_depth.instances[0].seen == 4


def test_a_flat_picture_is_warned_about(seg_shot, fake_depth, monkeypatch):
    monkeypatch.setattr(
        FakeDepth,
        "predict",
        lambda self, frames: [np.full(frames[0].shape[:2], 2.0, np.float32)] * 10,
    )
    res = wait_for(run_depth(seg_shot)["job_id"])["result"]
    assert "no depth range" in " ".join(res["warnings"])
    assert decode_gray(res["depth"]["path"]).max() <= 20


@pytest.mark.parametrize(
    "kwargs, error, message",
    [
        ({"output": "mp4"}, InvalidAddress, "output"),
        ({"model": "huge"}, InvalidAddress, "Hugging Face id"),
        ({"first_frame": 5, "last_frame": 3}, InvalidAddress, "outside"),
        ({"last_frame": 10}, InvalidAddress, "outside"),
        ({"first_frame": 1.5}, InvalidAddress, "whole number"),
    ],
)
def test_bad_calls_are_refused_before_a_job_starts(seg_shot, fake_depth, kwargs, error, message):
    before = len(jobs.list_jobs())
    with pytest.raises(error, match=message):
        run_depth(seg_shot, **kwargs)
    assert len(jobs.list_jobs()) == before and fake_depth.instances == []


def test_the_depth_clip_goes_through_place_matte_unchanged(seg_shot, fake_depth):
    res = wait_for(run_depth(seg_shot)["job_id"])["result"]
    placed = matting.place_matte(
        matte_clip=res["place_with"]["matte_clip"],
        source=res["place_with"]["source"],
        first_frame=res["place_with"]["first_frame"],
    )
    assert placed["placed"]["track"] == ["video", 2]
    assert placed["aligned_to_source"]["delta_frames"] == 0 and placed["matte_clip"]["frames"] == 10
    assert v_items(seg_shot.tl, 2) == [("matte-1", START + 20, START + 30)]
    assert v_items(seg_shot.tl, 1) == [("plate.mp4", START + 20, START + 30)]


def test_the_tool_is_registered_with_its_safety_class_and_names_the_zero_dependency_route():
    import cutmaster_ai  # noqa: F401
    from cutmaster_ai.config import mcp
    from cutmaster_ai.safety import classes

    tools = {t.name: t for t in asyncio.run(mcp.list_tools())}
    tool = tools["cutmaster_estimate_depth"]
    assert classes.class_of("cutmaster_estimate_depth") == classes.WRITE
    text = tool.description
    assert "Depth Map" in text and "Magic Mask" in text and "zero-dependency" in text
    assert "cutmaster-ai[depth]" in text
