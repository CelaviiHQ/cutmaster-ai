"""L7-O-005, O-006, O-009: the matte writer, SAM segmentation and matte placement.

No torch and no weights: the SAM predictor is replaced by a fake that returns a box-shaped mask.
The matte writer and the frame decoding run against real ffmpeg and ffprobe, on synthetic frames.
Placement runs against the title-test fakes (a timeline that models what 21.2.1.7 measured).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time

import numpy as np
import pytest
from l5_title_fakes import START, Item, Media, world

from cutmaster_ai.errors import (
    AddressNotFound,
    InvalidAddress,
    InvalidClipInfo,
    WriteNotApplied,
)
from cutmaster_ai.utils import jobs, matte, sam
from cutmaster_ai.workflows import matting

pytestmark = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs ffmpeg and ffprobe"
)


def decode_gray(path, plane="gray"):
    """The clip's frames as a (n, h, w) uint8 array through ffmpeg (alpha plane when asked)."""
    vf = "alphaextract,format=gray" if plane == "alpha" else "format=gray"
    info = json.loads(
        subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )["streams"][0]
    raw = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-vf",
            vf,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    w, h = info["width"], info["height"]
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w)


def synthetic_masks(n=6, h=48, w=64):
    frames = []
    for i in range(n):
        m = np.zeros((h, w), np.float32)
        m[10:30, 5 + 3 * i : 30 + 3 * i] = 1.0
        m[:, 2] = 0.5  # a soft column: the writer must keep partial values
        frames.append(m)
    return frames


@pytest.fixture
def out_root(tmp_path, monkeypatch):
    monkeypatch.setenv("CUTMASTER_OUTPUT_DIR", str(tmp_path))
    return tmp_path


# ---------------------------------------------------------------------------
# L7-O-005: matte.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", matte.FORMATS)
def test_matte_has_the_requested_frame_count_fps_and_timecode(out_root, fmt):
    masks = synthetic_masks()
    res = matte.write_matte(
        masks,
        out_root / f"m-{fmt}.mov",
        fps=24,
        fmt=fmt,
        start_timecode="01:00:10:05",
        expected_frames=len(masks),
    )
    assert res["frames"] == 6 and res["fps_exact"] == "24/1"
    assert res["start_timecode"] == "01:00:10:05" and res["verified"] is True
    assert res["readback"] == {
        "frames": 6,
        "r_frame_rate": "24/1",
        "timecode": "01:00:10:05",
        "verified": True,
    }
    assert res["duration_s"] == 0.25 and res["alpha"] is (fmt == "prores4444")


def test_alpha_matte_carries_the_soft_mask_in_alpha(out_root):
    masks = synthetic_masks()
    res = matte.write_matte(masks, out_root / "a.mov", fps=24, fmt="prores4444")
    got = decode_gray(res["path"], "alpha")
    want = np.stack([(m * 255 + 0.5).astype(np.uint8) for m in masks])
    assert got.shape == want.shape
    assert np.abs(got.astype(int) - want.astype(int)).max() <= 2  # 10-bit quantisation only
    assert (got[:, 20, 2] > 100).all() and (got[:, 20, 2] < 160).all()  # the 0.5 column stayed soft


def test_gray_matte_is_luma_white_for_in(out_root):
    masks = synthetic_masks()
    res = matte.write_matte(masks, out_root / "g.mov", fps=24, fmt="gray")
    got = decode_gray(res["path"])
    want = np.stack([(m * 255 + 0.5).astype(np.uint8) for m in masks])
    assert np.abs(got.astype(int) - want.astype(int)).max() <= 3
    assert res["pix_fmt"] == "yuv422p10le"


def test_ntsc_rate_is_exact_and_drop_frame_timecode_is_kept(out_root):
    res = matte.write_matte(
        synthetic_masks(), out_root / "n.mov", fps=29.97, fmt="gray", start_timecode="01:00:00;02"
    )
    assert res["fps_exact"] == "30000/1001"
    assert res["readback"]["timecode"] == "01:00:00;02"


def test_a_taken_name_gets_a_revision_suffix(out_root):
    first = matte.write_matte(synthetic_masks(2), out_root / "x.mov", fps=24, fmt="gray")
    second = matte.write_matte(synthetic_masks(2), out_root / "x.mov", fps=24, fmt="gray")
    third = matte.write_matte(synthetic_masks(2), out_root / "x.mov", fps=24, fmt="gray")
    assert [p.split("/")[-1] for p in (first["path"], second["path"], third["path"])] == [
        "x.mov",
        "x-r2.mov",
        "x-r3.mov",
    ]


def test_no_scratch_files_are_left_beside_the_clip(out_root):
    matte.write_matte(synthetic_masks(2), out_root / "clean" / "c.mov", fps=24, fmt="gray")
    assert sorted(p.name for p in (out_root / "clean").iterdir()) == ["c.mov"]


@pytest.mark.parametrize(
    "kwargs, frames",
    [
        ({"fmt": "mp4"}, synthetic_masks(2)),
        ({"fps": 0}, synthetic_masks(2)),
        ({"expected_frames": 5}, synthetic_masks(2)),
        ({}, []),
        ({}, [np.zeros((4, 4), np.uint8), np.zeros((4, 6), np.uint8)]),
        ({}, [np.zeros((4, 4, 3), np.uint8)]),
    ],
)
def test_bad_input_is_refused_and_nothing_is_written(out_root, kwargs, frames):
    kwargs = {"fps": 24, "fmt": "gray", **kwargs}
    with pytest.raises(InvalidAddress):
        matte.write_matte(frames, out_root / "bad.mov", **kwargs)
    assert not (out_root / "bad.mov").exists()
    assert [p for p in out_root.iterdir() if p.name != "bad.mov"] == []


def test_the_output_must_be_a_mov(out_root):
    with pytest.raises(InvalidAddress):
        matte.write_matte(synthetic_masks(2), out_root / "m.mp4", fps=24)


# ---------------------------------------------------------------------------
# L7-O-006: sam.py without torch
# ---------------------------------------------------------------------------


def make_video(path, frames=10, size="128x96", rate=24):
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=s={size}:r={rate}:d={frames / rate}",
            "-frames:v",
            str(frames),
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )
    return str(path)


class FakeSam:
    """Stands in for Predictor: a box mask around the first positive point, the same on every frame."""

    instances: list = []

    def __init__(self, model, device, fail_on=()):
        self.device, self.calls, self.fail_on = device, [], fail_on
        FakeSam.instances.append(self)

    def segment(self, frames, ref, points, labels, box):
        if self.device in self.fail_on:
            raise RuntimeError(f"{self.device} op not supported")
        self.calls.append(
            {"n": len(frames), "ref": ref, "points": points, "labels": labels, "box": box}
        )
        h, w = frames[0].shape[:2]
        x, y = points[0] if points else ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        m = np.zeros((h, w), np.float32)
        m[max(0, int(y) - 8) : int(y) + 8, max(0, int(x) - 8) : int(x) + 8] = 1.0
        return {i: m.copy() for i in range(len(frames))}

    def close(self):
        pass


@pytest.fixture
def fake_sam(monkeypatch):
    FakeSam.instances = []
    monkeypatch.setattr(sam, "load_predictor", lambda model, device: FakeSam(model, device))
    monkeypatch.setattr(
        sam, "pick_device", lambda request="auto": "cpu" if request == "auto" else request
    )
    monkeypatch.setattr(sam, "sam_status", lambda: {"available": True, "missing": []})
    return FakeSam


def test_model_names_map_to_checkpoints_and_unknown_ones_are_refused():
    assert sam.model_id("small") == "facebook/sam2.1-hiera-small"
    assert sam.model_id("large") == "facebook/sam2.1-hiera-large"
    assert sam.model_id("someone/custom-sam") == "someone/custom-sam"
    with pytest.raises(InvalidAddress):
        sam.model_id("huge")


def test_upscale_mask_keeps_range_and_shape():
    m = np.zeros((4, 4), np.float32)
    m[1:3, 1:3] = 1.0
    up = sam.upscale_mask(m, 16, 12)
    assert up.shape == (12, 16) and up.dtype == np.float32
    assert up.min() >= 0.0 and up.max() <= 1.0 and up[6, 8] == 1.0 and up[0, 0] == 0.0


def test_decode_range_returns_the_asked_frames_scaled(tmp_path):
    path = make_video(tmp_path / "v.mp4", frames=12)
    info = sam.probe_video(path)
    assert (info["width"], info["height"], info["fps"], info["frames"]) == (128, 96, 24.0, 12)
    frames = sam.decode_range(path, 3, 4, info, max_dimension=64)
    assert len(frames) == 4 and frames[0].shape == (48, 64, 3)
    # frame 3 of the file, not 2 or 4: compare with an exact select
    exact = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            path,
            "-vf",
            "select=eq(n\\,3),scale=64:48:flags=bicubic",
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    assert (
        np.abs(frames[0].astype(int) - np.frombuffer(exact, np.uint8).reshape(48, 64, 3)).max() <= 1
    )


def test_decode_range_past_the_end_is_refused(tmp_path):
    path = make_video(tmp_path / "v.mp4", frames=6)
    with pytest.raises(InvalidAddress, match="only"):
        sam.decode_range(path, 4, 5, sam.probe_video(path), 0)


def test_segment_video_scales_prompts_and_runs_one_session_per_object(tmp_path, fake_sam):
    path = make_video(tmp_path / "v.mp4", frames=8)
    objects = [
        sam.ObjectPrompt("phone", 2, [(64, 48, 1)], (32, 24, 96, 72)),
        sam.ObjectPrompt("thumb", 4, [(80, 60, 1), (60, 40, 0)]),
    ]
    seg = sam.segment_video(path, 0, 8, objects, max_dimension=64)
    assert seg.size == (64, 48) and seg.source_size == (128, 96) and seg.device == "cpu"
    calls = fake_sam.instances[0].calls
    assert calls[0]["points"] == [[32.0, 24.0]] and calls[0]["box"] == (16.0, 12.0, 48.0, 36.0)
    assert calls[1]["labels"] == [1, 0] and calls[1]["ref"] == 4 and calls[1]["box"] is None
    assert set(seg.masks) == {"phone", "thumb"} and len(seg.masks["phone"]) == 8
    assert set(seg.seconds) == {"phone", "thumb"}


def test_segment_video_falls_back_to_cpu_when_mps_fails(tmp_path, monkeypatch):
    path = make_video(tmp_path / "v.mp4", frames=4)
    monkeypatch.setattr(sam, "pick_device", lambda request="auto": "mps")
    monkeypatch.setattr(
        sam, "load_predictor", lambda model, device: FakeSam(model, device, fail_on=("mps",))
    )
    seg = sam.segment_video(path, 0, 4, [sam.ObjectPrompt("a", 0, [(64, 48, 1)])])
    assert seg.device == "cpu" and "mps failed" in seg.notes[0]


def test_a_failure_on_cpu_is_not_hidden(tmp_path, monkeypatch):
    path = make_video(tmp_path / "v.mp4", frames=4)
    monkeypatch.setattr(sam, "pick_device", lambda request="auto": "cpu")
    monkeypatch.setattr(
        sam, "load_predictor", lambda model, device: FakeSam(model, device, fail_on=("cpu",))
    )
    with pytest.raises(RuntimeError, match="cpu op"):
        sam.segment_video(path, 0, 4, [sam.ObjectPrompt("a", 0, [(64, 48, 1)])])


@pytest.mark.parametrize(
    "obj, message",
    [
        (sam.ObjectPrompt("a", 0), "box or at least one point"),
        (sam.ObjectPrompt("a", 0, [(10, 10, 0)]), "positive point"),
        (sam.ObjectPrompt("a", 9, [(10, 10, 1)]), "prompt frame"),
        (sam.ObjectPrompt("a", 0, [(500, 10, 1)]), "outside"),
        (sam.ObjectPrompt("a", 0, [(10, 10, 2)]), "label"),
        (sam.ObjectPrompt("a", 0, box=(50, 10, 20, 40)), "box"),
    ],
)
def test_bad_prompts_are_refused_before_the_model_loads(tmp_path, fake_sam, obj, message):
    path = make_video(tmp_path / "v.mp4", frames=4)
    with pytest.raises(InvalidAddress, match=message):
        sam.segment_video(path, 0, 4, [obj])
    assert fake_sam.instances == []


def test_duplicate_object_names_are_refused(tmp_path, fake_sam):
    path = make_video(tmp_path / "v.mp4", frames=4)
    with pytest.raises(InvalidAddress, match="unique"):
        sam.segment_video(
            path,
            0,
            4,
            [sam.ObjectPrompt("a", 0, [(5, 5, 1)]), sam.ObjectPrompt("a", 1, [(6, 6, 1)])],
        )


def test_without_torch_the_error_names_the_extra():
    if sam.sam_status()["available"]:
        pytest.skip("torch is installed here")
    with pytest.raises(sam.SamUnavailable) as err:
        sam.pick_device("auto")
    assert "cutmaster-ai[sam]" in err.value.remediation


def test_debug_sheet_is_a_png_with_a_legend(tmp_path, fake_sam):
    path = make_video(tmp_path / "v.mp4", frames=8)
    seg = sam.segment_video(path, 0, 8, [sam.ObjectPrompt("a", 0, [(64, 48, 1)])], max_dimension=64)
    sheet = sam.debug_sheet(seg, str(tmp_path / "sheet.png"), tiles=4, cols=2)
    data = (tmp_path / "sheet.png").read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert [c["frame"] for c in sheet["legend"]] == [0, 2, 4, 7] and "a" in sheet["colours"]


# ---------------------------------------------------------------------------
# L7-O-006: the tool, against a fake project
# ---------------------------------------------------------------------------


class SourceClip(Media):
    """A media pool clip backed by a real file."""

    def __init__(self, uid, path, *, fps=24.0, frames=10, start_tc="00:00:00:00"):
        super().__init__(uid)
        self.props = {
            "Type": "Video",
            "File Path": path,
            "FPS": str(fps),
            "Frames": str(frames),
            "Start TC": start_tc,
        }

    def GetClipProperty(self, name=None):
        return dict(self.props) if name is None else self.props.get(name)


class SrcItem(Item):
    def __init__(self, *a, src_start=0, src_end=None, **kw):
        super().__init__(*a, **kw)
        self.src_start = src_start
        self.src_end = src_start + (self._end - self._start) if src_end is None else src_end

    left_offset = None  # set it to make GetLeftOffset differ from GetSourceStartFrame

    def GetLeftOffset(self):
        if self.left_offset is not None:
            return self.left_offset
        return self.src_start - (86400 if self.src_start >= 86400 else 0)  # frames into the clip

    def GetSourceStartFrame(self):
        return self.src_start

    def GetSourceEndFrame(self):
        return self.src_end


class Folder:
    def __init__(self, clips=()):
        self.clips = list(clips)

    def GetName(self):
        return "Master"

    def GetClipList(self):
        return list(self.clips)

    def GetSubFolderList(self):
        return []


class MatteClip(Media):
    def __init__(self, uid, path, *, frames, fps=24.0):
        super().__init__(uid)
        self.props = {
            "Type": "Video",
            "File Path": path,
            "FPS": str(fps),
            "Frames": str(frames),
            "Alpha mode": "Straight",
        }

    def GetClipProperty(self, name=None):
        return dict(self.props) if name is None else self.props.get(name)


@pytest.fixture
def shot(tmp_path, monkeypatch, fake_sam, out_root):
    """A 10-frame source video, a timeline with it on V1 from START+20, and a pool that knows it."""
    video = make_video(tmp_path / "plate.mp4", frames=10)
    resolve, project, pool, tl = world(video=2)
    clip = SourceClip("clip-plate", video)
    item = SrcItem(tl, "item-plate", "plate.mp4", START + 20, START + 30, 1, pool=clip, src_start=0)
    tl.items.append(item)
    folder = Folder([clip])
    pool.GetRootFolder = lambda: folder
    monkeypatch.setattr(matting, "_boilerplate", lambda: (resolve, project, pool))
    imported = []

    def fake_import(mp, paths, target=None, sequences=None):
        rows = []
        for p in paths:
            mc = MatteClip(f"matte-{len(folder.clips)}", p, frames=imported_frames.get(p, 10))
            folder.clips.append(mc)
            rows.append({"name": mc.GetName(), "unique_id": mc.GetUniqueId()})
            imported.append(p)
        return {"requested": len(paths), "imported": len(rows), "missing": [], "items": rows}

    imported_frames: dict = {}
    monkeypatch.setattr(matting, "checked_import", fake_import)
    return type(
        "S",
        (),
        {
            "resolve": resolve,
            "project": project,
            "pool": pool,
            "tl": tl,
            "item": item,
            "clip": clip,
            "video": video,
            "folder": folder,
            "imported": imported,
            "imported_frames": imported_frames,
        },
    )


def wait_for(job_id, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        snap = jobs.job_status(job_id)
        if snap["state"] != "running":
            return snap
        time.sleep(0.05)
    raise AssertionError("job did not finish")


OBJECTS = [
    {"name": "phone", "box": [30, 20, 90, 70], "points": [[60, 45]], "frame": 4},
    {"name": "thumb", "points": [[100, 80], [60, 45, 0]]},
]


def run_segment(shot, **kw):
    kw = {"source": "item-plate", "objects": OBJECTS, "output_dir": str(shot.out), **kw}
    return matting.segment_object(**kw)


@pytest.fixture
def seg_shot(shot, out_root):
    shot.out = out_root / "mattes"
    return shot


def test_segment_object_returns_a_job_then_one_matte_per_object(seg_shot):
    started = run_segment(seg_shot, output="gray")
    assert started["state"] == "running" and started["objects"] == ["phone", "thumb"]
    assert started["range"] == {"first_frame": 0, "last_frame": 9, "frames": 10, "fps": 24.0}
    snap = wait_for(started["job_id"])
    assert snap["state"] == "done", snap.get("error")
    result = snap["result"]
    assert [m["object"] for m in result["mattes"]] == ["phone", "thumb"]
    for m in result["mattes"]:
        got = decode_gray(m["path"])
        assert got.shape == (10, 96, 128)  # the file's own size, same frame count
        assert m["frames"] == 10 and m["start_timecode"] == "00:00:00:00"
    assert (decode_gray(result["mattes"][0]["path"])[0].max()) > 200  # the box-shaped mask is in
    assert result["device"] == "cpu" and result["debug_sheet"]["path"].endswith("-debug.png")
    assert result["place_with"] == {
        "tool": "cutmaster_place_matte",
        "source": "item-plate",
        "first_frame": 0,
    }
    assert result["seconds"]["total"] >= 0 and result["warnings"] == []


def test_prompt_frames_are_offsets_in_the_item_not_in_the_range(seg_shot):
    snap = wait_for(run_segment(seg_shot, first_frame=2, last_frame=7)["job_id"])
    assert snap["state"] == "done", snap.get("error")
    assert snap["result"]["frames"] == 6
    calls = sam_calls()
    assert calls[0]["ref"] == 2 and calls[0]["n"] == 6  # object frame 4 minus first_frame 2
    assert calls[1]["ref"] == 0  # the default prompt frame is first_frame


def sam_calls():
    return [c for inst in FakeSam.instances for c in inst.calls]


def test_matte_timecode_follows_the_clips_start_timecode(seg_shot):
    seg_shot.clip.props["Start TC"] = "01:00:00:00"
    seg_shot.item.src_start = 86400 + 3  # source frames are timecode frames on Resolve
    seg_shot.item.src_end = 86400 + 13
    started = run_segment(seg_shot, first_frame=2, last_frame=5)
    assert started["start_timecode"] == "01:00:00:05"
    snap = wait_for(started["job_id"])
    assert snap["state"] == "done", snap.get("error")
    assert snap["result"]["mattes"][0]["start_timecode"] == "01:00:00:05"
    assert sam_calls()[0]["n"] == 4  # file frames 5..8, so the decode started in the right place


def test_the_source_start_comes_from_the_left_offset_not_get_source_start_frame(seg_shot):
    # GetSourceStartFrame reads one frame off (and here is timecode-based); GetLeftOffset is exact
    seg_shot.clip.props["Start TC"] = "01:00:00:00"
    seg_shot.item.src_start, seg_shot.item.src_end = 86400 + 4, 86400 + 14
    seg_shot.item.left_offset = 3
    started = run_segment(seg_shot, first_frame=2, last_frame=5)
    assert started["start_timecode"] == "01:00:00:05"  # clip TC + 3 into the clip + 2
    wait_for(started["job_id"])
    assert sam_calls()[0]["n"] == 4
    # a clip that starts at 00:00:00:00 and reports a 0-based GetSourceStartFrame is not shifted
    seg_shot.clip.props["Start TC"] = "00:00:00:00"
    seg_shot.item.src_start, seg_shot.item.src_end, seg_shot.item.left_offset = 5, 15, 5
    assert run_segment(seg_shot)["start_timecode"] == "00:00:00:05"


def test_an_item_with_no_left_offset_is_refused_not_read_as_frame_zero(seg_shot):
    seg_shot.item.GetLeftOffset = lambda: None
    before = len(jobs.list_jobs())
    with pytest.raises(InvalidAddress, match="no left offset"):
        run_segment(seg_shot)
    assert len(jobs.list_jobs()) == before
    seg_shot.item.GetLeftOffset = lambda: 2.0000001  # a float from Resolve is rounded, not floored
    assert run_segment(seg_shot)["start_timecode"] == "00:00:00:02"


def test_a_media_pool_clip_is_addressed_by_its_own_frames(seg_shot):
    started = run_segment(seg_shot, source="clip-plate", last_frame=4)
    assert started["source"]["kind"] == "clip" and started["range"]["frames"] == 5
    assert wait_for(started["job_id"])["state"] == "done"


def test_an_empty_mask_and_an_oversized_one_are_warned_about(seg_shot, monkeypatch):
    def segment(self, frames, ref, points, labels, box):
        h, w = frames[0].shape[:2]
        full = np.ones((h, w), np.float32) if points[0][0] > 90 else np.zeros((h, w), np.float32)
        return {i: full.copy() for i in range(len(frames))}

    monkeypatch.setattr(FakeSam, "segment", segment)
    snap = wait_for(
        run_segment(
            seg_shot,
            objects=[
                {"name": "gone", "points": [[10, 10]]},
                {"name": "everything", "points": [[100, 10]]},
            ],
        )["job_id"]
    )
    warnings = " ".join(snap["result"]["warnings"])
    assert "gone: no mask on 10 frame(s)" in warnings and "everything:" in warnings
    assert snap["result"]["mattes"][0]["coverage"]["empty_frames"] == 10


@pytest.mark.parametrize(
    "kwargs, error, message",
    [
        ({"output": "mp4"}, InvalidAddress, "output"),
        ({"objects": []}, InvalidAddress, "non-empty"),
        ({"model": "huge"}, InvalidAddress, "model"),
        ({"first_frame": 5, "last_frame": 3}, InvalidAddress, "outside"),
        ({"last_frame": 10}, InvalidAddress, "outside"),
        ({"objects": [{"name": "../x", "points": [[1, 1]]}]}, InvalidAddress, "unsafe"),
        (
            {"objects": [{"name": "a", "points": [[1, 1]], "colour": "red"}]},
            InvalidAddress,
            "unknown key",
        ),
        ({"objects": [{"name": "a", "points": [[1, 1]], "frame": 12}]}, InvalidAddress, "outside"),
        ({"source": "nothing"}, AddressNotFound, "neither"),
    ],
)
def test_bad_calls_are_refused_before_a_job_starts(seg_shot, kwargs, error, message):
    before = len(jobs.list_jobs())
    with pytest.raises(error, match=message):
        run_segment(seg_shot, **kwargs)
    assert len(jobs.list_jobs()) == before


def test_a_retimed_item_and_a_rate_mismatch_are_refused(seg_shot):
    seg_shot.item.src_end = seg_shot.item.src_start + 20
    with pytest.raises(InvalidAddress, match="retimed"):
        run_segment(seg_shot)
    seg_shot.item.src_end = seg_shot.item.src_start + 10
    seg_shot.clip.props["FPS"] = "30.0"
    with pytest.raises(InvalidAddress, match="fps"):
        run_segment(seg_shot)


def test_a_missing_file_is_refused(seg_shot):
    seg_shot.clip.props["File Path"] = "/nowhere/plate.mp4"
    with pytest.raises(InvalidAddress, match="not on disk"):
        run_segment(seg_shot)


def test_without_the_extra_nothing_starts(seg_shot, monkeypatch):
    monkeypatch.setattr(sam, "sam_status", lambda: {"available": False, "missing": ["torch"]})
    with pytest.raises(sam.SamUnavailable, match="torch"):
        run_segment(seg_shot)


# ---------------------------------------------------------------------------
# L7-O-009: cutmaster_place_matte
# ---------------------------------------------------------------------------


@pytest.fixture
def placed(seg_shot, out_root):
    """A real 10-frame gray matte for the item, written by the same writer the tool uses."""
    res = matte.write_matte(synthetic_masks(10), out_root / "phone.mov", fps=24, fmt="prores4444")
    seg_shot.matte = res["path"]
    return seg_shot


def v_items(tl, track):
    return [(i.GetName(), i.GetStart(), i.GetEnd()) for i in tl.items_on(track)]


def test_the_matte_lands_on_the_track_above_on_the_same_frames(placed):
    res = matting.place_matte(matte_clip=placed.matte, source="item-plate")
    assert res["placed"]["track"] == ["video", 2]
    assert (res["placed"]["start"], res["placed"]["end"], res["placed"]["duration"]) == (
        START + 20,
        START + 30,
        10,
    )
    assert res["aligned_to_source"]["delta_frames"] == 0 and res["track_added"] is False
    assert (
        res["matte_clip"]["imported_now"] is True and res["matte_clip"]["alpha_mode"] == "Straight"
    )
    assert v_items(placed.tl, 2) == [("matte-1", START + 20, START + 30)]
    assert v_items(placed.tl, 1) == [("plate.mp4", START + 20, START + 30)]  # V1 untouched
    assert placed.tl.items_on(2)[0].pool.GetClipProperty("File Path") == placed.matte
    row = placed.project.pool.append_calls[0][0]
    assert row["mediaType"] == 1 and row["recordFrame"] == START + 20 and row["trackIndex"] == 2


def test_an_offset_matte_starts_that_many_frames_into_the_item(placed):
    placed.imported_frames[placed.matte] = 4
    res = matting.place_matte(matte_clip=placed.matte, source="item-plate", first_frame=3)
    assert (res["placed"]["start"], res["placed"]["duration"]) == (START + 23, 4)
    assert res["aligned_to_source"] == {
        "source_item": "item-plate",
        "source_track": 1,
        "source_start": START + 20,
        "offset": 3,
        "delta_frames": 0,
    }


def test_a_track_is_added_when_none_exists_above(placed):
    placed.tl.video.pop()  # one video track only
    res = matting.place_matte(matte_clip=placed.matte, source="item-plate")
    assert res["track_added"] is True and res["placed"]["track"] == ["video", 2]
    assert placed.tl.GetTrackCount("video") == 2


def test_a_clip_already_in_the_pool_is_reused_not_imported_again(placed):
    first = matting.place_matte(matte_clip=placed.matte, source="item-plate")
    placed.tl.items.remove(placed.tl.items_on(2)[0])
    again = matting.place_matte(matte_clip=first["matte_clip"]["unique_id"], source="item-plate")
    assert again["matte_clip"]["imported_now"] is False and len(placed.imported) == 1


def test_an_occupied_span_is_refused_and_nothing_is_appended(placed):
    placed.tl.new_item("other", START + 25, START + 40, 2, pool=Media("media-other"))
    with pytest.raises(InvalidClipInfo, match="overlaps"):
        matting.place_matte(matte_clip=placed.matte, source="item-plate")
    assert placed.pool.append_calls == []


def test_a_matte_longer_than_the_item_is_refused(placed):
    placed.imported_frames[placed.matte] = 12
    with pytest.raises(InvalidClipInfo, match="past the end"):
        matting.place_matte(matte_clip=placed.matte, source="item-plate")


def test_a_matte_at_another_rate_is_refused(placed):
    placed.tl.fps = 30
    with pytest.raises(InvalidClipInfo, match="fps"):
        matting.place_matte(matte_clip=placed.matte, source="item-plate")


def test_a_placement_that_did_not_stick_raises(placed):
    placed.pool.append_returns = []
    with pytest.raises(WriteNotApplied):
        matting.place_matte(matte_clip=placed.matte, source="item-plate")


def test_the_current_timeline_is_put_back(placed):
    other = placed.pool.CreateEmptyTimeline("other")  # makes "other" current, as Resolve does
    assert placed.project.current is other
    matting.place_matte(
        matte_clip=placed.matte, source="item-plate", timeline=placed.tl.GetUniqueId()
    )
    assert placed.project.current is other
    assert len(placed.tl.items_on(2)) == 1


def test_the_tools_are_registered_with_their_safety_class():
    import asyncio

    import cutmaster_ai  # noqa: F401
    from cutmaster_ai.config import mcp
    from cutmaster_ai.safety import classes

    names = {t.name for t in asyncio.run(mcp.list_tools())}
    assert {"cutmaster_segment_object", "cutmaster_place_matte"} <= names
    assert classes.class_of("cutmaster_segment_object") == classes.WRITE
    assert classes.class_of("cutmaster_place_matte") == classes.WRITE
