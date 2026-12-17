# ruff: noqa: F811 - the matting tests' fixtures are imported by name and used as arguments
"""L7-O-015: cutmaster_cutout_subject, offline.

No onnxruntime and no weights: the BiRefNet predictor is replaced by a fake. The frame decoding, the
matte writer and the job run against real ffmpeg and ffprobe on synthetic video; placement runs
against the title-test fakes the matting tests use.
"""

from __future__ import annotations

import asyncio
import re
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
from cutmaster_ai.utils import birefnet, jobs
from cutmaster_ai.workflows import matting

pytestmark = pytest.mark.skipif(
    subprocess.run(["which", "ffmpeg"], capture_output=True).returncode != 0,
    reason="needs ffmpeg and ffprobe",
)


class FakeBiRefNet:
    """Stands in for Predictor: a soft-edged box on the left half, 8 px wider on every frame."""

    instances: list = []
    mode = "box"

    def __init__(self, model):
        self.model, self.seen, self.closed, self.batches = model, 0, False, []
        FakeBiRefNet.instances.append(self)

    device = "cpu"

    def predict(self, frames):
        self.seen += len(frames)
        self.batches.append(len(frames))
        out = []
        for i, _ in enumerate(frames):
            m = np.zeros((64, 64), np.uint8)
            if FakeBiRefNet.mode == "box":
                m[16:48, 8 : 32 + i] = 255
                m[16:48, 32 + i : 36 + i] = 128  # a soft edge
            elif FakeBiRefNet.mode == "full":
                m[:] = 255
            elif FakeBiRefNet.mode == "semi":  # the whole subject is half transparent
                m[16:48, 8:40] = 128
            elif FakeBiRefNet.mode == "jump":  # the subject hops from side to side
                m[16:48, 8:24] = 255
                if i % 2:
                    m[:] = 0
                    m[16:48, 40:56] = 255
            out.append(m)
        return out

    def close(self):
        self.closed = True


@pytest.fixture
def fake_cutout(monkeypatch):
    FakeBiRefNet.instances, FakeBiRefNet.mode = [], "box"
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")  # nothing in the offline suite may download weights
    monkeypatch.setattr(birefnet, "load_predictor", lambda model: FakeBiRefNet(model))
    monkeypatch.setattr(birefnet, "cutout_status", lambda: {"available": True, "missing": []})
    return FakeBiRefNet


@pytest.fixture
def seg_shot(shot, out_root):
    shot.out = out_root / "cutout"
    return shot


def run_cutout(shot, **kw):
    return matting.cutout_subject(**{"source": "item-plate", "output_dir": str(shot.out), **kw})


# ---------------------------------------------------------------------------
# Model choice
# ---------------------------------------------------------------------------


def test_models_are_pinned_onnx_exports_with_a_known_licence():
    for name in ("birefnet", "lite"):
        info = birefnet.model_info(name)
        assert info["licence"] == "MIT" and birefnet.licence_note(name) is None
        assert re.fullmatch(r"[0-9a-f]{40}", info["revision"]), "the revision is pinned"
        assert info["repo"].startswith("onnx-community/") and info["file"].endswith(".onnx")
    assert birefnet.model_info("")["name"] == "birefnet"
    custom = birefnet.model_info("someone/birefnet-onnx")
    assert custom["revision"] is None and "model card" in custom["licence"]
    assert "check its licence" in birefnet.licence_note("someone/birefnet-onnx")
    with pytest.raises(InvalidAddress, match="Hugging Face id"):
        birefnet.model_info("huge")


def test_the_route_runs_no_remote_code():
    src = Path(birefnet.__file__).read_text()
    assert not re.search(r"trust_remote_code\s*=\s*True", src)


def test_without_the_extra_the_error_names_it(seg_shot, monkeypatch):
    monkeypatch.setattr(
        birefnet, "cutout_status", lambda: {"available": False, "missing": ["onnxruntime"]}
    )
    before = len(jobs.list_jobs())
    with pytest.raises(birefnet.CutoutUnavailable, match="onnxruntime") as err:
        matting.cutout_subject(source="item-plate")
    assert "cutmaster-ai[cutout]" in err.value.remediation
    assert len(jobs.list_jobs()) == before


@pytest.fixture(autouse=True)
def never_download(monkeypatch):
    """The suite must not be able to fetch weights, whatever HF_HUB_OFFLINE was at import time."""
    huggingface_hub = pytest.importorskip("huggingface_hub")

    def refuse(*args, **kwargs):
        raise AssertionError("the offline suite tried to download a model")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", refuse)


def test_offline_with_no_cached_weights_the_real_predictor_says_so(monkeypatch):
    pytest.importorskip("onnxruntime")
    huggingface_hub = pytest.importorskip("huggingface_hub")
    asked = []

    def offline(repo, filename, **kwargs):
        asked.append((repo, filename, kwargs.get("revision")))
        raise OSError("offline: nothing in the cache")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", offline)
    with pytest.raises(birefnet.CutoutUnavailable, match="could not load"):
        birefnet.Predictor("birefnet")
    assert asked == [
        ("onnx-community/BiRefNet-ONNX", "onnx/model.onnx", birefnet.MODELS["birefnet"]["revision"])
    ]


def test_the_session_runs_without_the_arena_pattern_planning_or_graph_rewrites():
    ort = pytest.importorskip("onnxruntime")
    opts = birefnet._session_options(ort)
    assert opts.enable_cpu_mem_arena is False and opts.enable_mem_pattern is False
    assert opts.graph_optimization_level == ort.GraphOptimizationLevel.ORT_DISABLE_ALL


# ---------------------------------------------------------------------------
# The numbers
# ---------------------------------------------------------------------------


def stats(masks):
    st = birefnet.Stats(len(masks))
    for i, m in enumerate(masks):
        st.add(i, None, m)
    return st


def test_coverage_counts_empty_and_full_frames():
    empty, full = np.zeros((10, 10), np.uint8), np.full((10, 10), 255, np.uint8)
    half = np.zeros((10, 10), np.uint8)
    half[:, :5] = 255
    assert stats([empty, half, full]).coverage() == {
        "min": 0.0,
        "max": 1.0,
        "mean": 0.5,
        "empty_frames": 1,
        "full_frames": 1,
    }


def test_a_still_matte_has_no_flicker_and_a_moving_edge_has_some():
    m = np.zeros((20, 20), np.uint8)
    m[:, :10] = 255
    assert stats([m, m, m]).frame_change() == 0.0
    assert stats([m, m, m]).edge_stats()["edge_change"] == 0.0
    moved = np.zeros((20, 20), np.uint8)
    moved[:, :12] = 255
    both = stats([m, moved])
    assert 0.05 < both.frame_change() < 0.15  # two columns of twenty
    edge = both.edge_stats()["edge_change"]
    assert 0.1 < edge < 0.5 and edge > both.frame_change()  # the edge, not the frame


def test_soft_share_tells_a_hard_cutout_from_a_soft_one():
    hard = np.zeros((20, 20), np.uint8)
    hard[:, :10] = 255
    soft = hard.copy()
    soft[:, 10:14] = 100
    assert stats([hard]).edge_stats()["soft_share"] == 0.0
    assert 0.3 < stats([soft]).edge_stats()["soft_share"] < 0.7


def test_stats_keep_only_the_preview_tiles_not_the_clip(tmp_path):
    st = birefnet.Stats(30, tiles=4)
    frame = np.zeros((48, 64, 3), np.uint8)
    mask = np.full((64, 64), 255, np.uint8)
    for i in range(30):
        st.add(i, frame, mask)
    assert sorted(st._tiles) == st.picks and len(st.picks) == 4
    sheet = st.preview(str(tmp_path / "p.png"))
    assert [c["frame"] for c in sheet["legend"]] == st.picks
    assert Path(sheet["path"]).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


# ---------------------------------------------------------------------------
# CutoutRun without onnxruntime
# ---------------------------------------------------------------------------


def test_the_run_streams_in_chunks_and_returns_one_matte_per_frame(
    tmp_path, fake_cutout, monkeypatch
):
    monkeypatch.setattr(birefnet, "CHUNK", 4)
    path = make_video(tmp_path / "v.mp4", frames=8)
    run = birefnet.CutoutRun(path, 2, 5, max_dimension=64)
    assert fake_cutout.instances == []  # nothing loads until the frames are asked for
    mattes = list(run.iter_matte_frames(128, 96))
    assert len(mattes) == 5 and mattes[0].shape == (96, 128) and mattes[0].dtype == np.float32
    assert run.size == (64, 48) and run.source_size == (128, 96) and run.mask_size == (64, 64)
    assert run.device == "cpu" and run.info["repo"] == "onnx-community/BiRefNet-ONNX"
    assert len(run.info["revision"]) == 40
    assert fake_cutout.instances[0].batches == [4, 1] and fake_cutout.instances[0].closed
    assert len(run.stats.area) == 5 and run.model_seconds >= 0


def test_a_range_past_the_end_is_refused_before_the_model_loads(tmp_path, fake_cutout):
    path = make_video(tmp_path / "v.mp4", frames=4)
    with pytest.raises(InvalidAddress, match="only"):
        birefnet.CutoutRun(path, 2, 5)
    assert fake_cutout.instances == []


def test_a_long_range_is_refused_with_an_estimate_unless_the_cap_is_raised():
    with pytest.raises(
        InvalidAddress, match=r"2880 frames would take about 216 minutes.*max_frames=0"
    ):
        birefnet.check_frame_cap("birefnet", 2880, birefnet.MAX_FRAMES)
    birefnet.check_frame_cap("birefnet", 2880, 0)  # 0 = no cap, on purpose
    birefnet.check_frame_cap("birefnet", 240, birefnet.MAX_FRAMES)
    assert birefnet.estimate("lite", 100)["seconds"] == 240
    for bad in (-1, 1.5, True, "240"):
        with pytest.raises(InvalidAddress, match="max_frames"):
            birefnet.check_frame_cap("birefnet", 10, bad)


def test_a_model_that_returns_the_wrong_count_is_refused(tmp_path, fake_cutout, monkeypatch):
    path = make_video(tmp_path / "v.mp4", frames=4)
    monkeypatch.setattr(FakeBiRefNet, "predict", lambda self, frames: [np.zeros((8, 8), np.uint8)])
    with pytest.raises(Exception, match="returned 1 matte"):
        list(birefnet.CutoutRun(path, 0, 4).iter_matte_frames(128, 96))
    assert fake_cutout.instances[0].closed  # the model is released on failure


def test_one_cutout_runs_at_a_time(tmp_path, fake_cutout):
    path = make_video(tmp_path / "v.mp4", frames=4)
    first = birefnet.CutoutRun(path, 0, 4).iter_matte_frames(128, 96)
    next(first)  # holds the run lock
    assert birefnet._RUN_LOCK.locked()
    first.close()
    assert not birefnet._RUN_LOCK.locked()


# ---------------------------------------------------------------------------
# The predictor's arithmetic, with a tiny deterministic stand-in for the session
# ---------------------------------------------------------------------------


class FakeSession:
    def __init__(self, logit):
        self.logit, self.fed = logit, []

    def run(self, _names, feed):
        (x,) = feed.values()
        self.fed.append(x)
        return [np.full((1, 1, 8, 8), self.logit, np.float32)]


def make_predictor(session, logits=True):
    pred = object.__new__(birefnet.Predictor)
    pred.session, pred.input_name, pred.size, pred.logits = session, "input_image", (8, 8), logits
    return pred


def test_the_model_sees_imagenet_normalised_nchw_input_and_a_sigmoid_makes_the_matte():
    pytest.importorskip("PIL")
    session = FakeSession(0.0)
    frame = np.zeros((20, 30, 3), np.uint8)
    frame[..., 0], frame[..., 1], frame[..., 2] = 255, 0, 51  # one flat colour
    (mask,) = make_predictor(session).predict([frame])
    (x,) = session.fed
    assert x.shape == (1, 3, 8, 8) and x.dtype == np.float32  # resized to the model's size, NCHW
    expect = (np.array([1.0, 0.0, 0.2]) - birefnet._MEAN) / birefnet._STD
    assert np.allclose(x[0, :, 0, 0], expect, atol=1e-4)
    assert (
        mask.shape == (8, 8) and mask.dtype == np.uint8 and set(mask.ravel()) == {128}
    )  # sigmoid(0)


def test_logits_or_probabilities_is_decided_once_not_per_frame():
    pytest.importorskip("PIL")
    frame = np.zeros((8, 8, 3), np.uint8)
    # an unknown export whose first frame looks like probabilities stays probabilities, even
    # when a later frame happens to hold a value outside 0..1 (which would flip a per-frame guess)
    pred = make_predictor(FakeSession(0.25), logits=None)
    (first,) = pred.predict([frame])
    assert pred.logits is False and first.max() == 64  # 0.25 * 255, no sigmoid
    pred.session = FakeSession(-4.0)
    (second,) = pred.predict([frame])
    assert second.max() == 0  # clipped, not sigmoided to 4.6 %
    pred = make_predictor(FakeSession(-4.0), logits=None)
    pred.predict([frame])
    assert pred.logits is True


# ---------------------------------------------------------------------------
# The tool
# ---------------------------------------------------------------------------


def test_cutout_returns_a_job_then_a_matte_clip(seg_shot, fake_cutout):
    started = run_cutout(seg_shot)
    assert started["state"] == "running" and started["licence"] == "MIT"
    assert started["output"] == "prores4444" and len(started["revision"]) == 40
    assert started["range"] == {"first_frame": 0, "last_frame": 9, "frames": 10, "fps": 24.0}
    snap = wait_for(started["job_id"])
    assert snap["state"] == "done", snap.get("error")
    res = snap["result"]
    clip = res["matte"]
    alpha = decode_gray(clip["path"], "alpha")
    assert (
        alpha.shape == (10, 96, 128) and clip["frames"] == 10
    )  # the file's size, the range's count
    assert clip["start_timecode"] == "00:00:00:00" and clip["format"] == "prores4444"
    assert alpha[0, 48, 20] > 240 and alpha[0, 48, 120] < 15  # the box is in, the right is out
    assert res["preview"]["path"].endswith("-cutout-preview.png")
    assert Path(res["preview"]["path"]).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert res["model"] == "onnx-community/BiRefNet-ONNX" and res["licence"] == "MIT"
    assert res["device"] == "cpu" and res["runtime"] == "onnxruntime"
    assert res["place_with"] == {
        "tool": "cutmaster_place_matte",
        "matte_clip": clip["path"],
        "source": "item-plate",
        "first_frame": 0,
    }
    assert 0.0 < clip["mean_frame_change"] < 0.05 and clip["edge_change"] > 0.0
    assert clip["soft_share"] > 0.0 and clip["coverage"]["empty_frames"] == 0
    assert res["warnings"] == [] and res["seconds"]["model_per_frame"] >= 0


def test_the_start_response_estimates_the_time_and_a_raised_cap_runs(seg_shot, fake_cutout):
    started = run_cutout(seg_shot, max_frames=0)
    assert started["estimate"] == {
        "seconds_per_frame": 4.5,
        "seconds": 45,
        "basis": "measured on an Apple M4 Pro CPU; other machines differ",
    }
    assert wait_for(started["job_id"])["state"] == "done"


def test_gray_output_and_a_sub_range_keep_timecode_and_frame_count(seg_shot, fake_cutout):
    seg_shot.clip.props["Start TC"] = "01:00:00:00"
    seg_shot.item.src_start, seg_shot.item.src_end = 86400 + 3, 86400 + 13
    started = run_cutout(seg_shot, first_frame=2, last_frame=5, output="gray")
    assert started["start_timecode"] == "01:00:00:05" and started["range"]["frames"] == 4
    res = wait_for(started["job_id"])["result"]
    assert res["matte"]["frames"] == 4 and res["matte"]["start_timecode"] == "01:00:00:05"
    assert res["matte"]["format"] == "gray"
    assert decode_gray(res["matte"]["path"])[0, 48, 20] > 200
    assert fake_cutout.instances[0].seen == 4


def test_an_empty_matte_and_a_whole_frame_matte_are_warned_about(seg_shot, fake_cutout):
    fake_cutout.mode = "empty"
    res = wait_for(run_cutout(seg_shot)["job_id"])["result"]
    assert "no subject found on 10 frame(s)" in " ".join(res["warnings"])
    assert "cutmaster_segment_object" in " ".join(res["warnings"])
    fake_cutout.mode = "full"
    res = wait_for(run_cutout(seg_shot)["job_id"])["result"]
    assert "covers over 90%" in " ".join(res["warnings"])


def test_an_unknown_licence_is_named_in_the_result(seg_shot, fake_cutout):
    started = run_cutout(seg_shot, model="someone/birefnet-onnx")
    assert "check its licence" in started["licence_note"] and started["licence"].startswith(
        "unknown"
    )
    res = wait_for(started["job_id"])["result"]
    assert res["licence_note"] == started["licence_note"]


@pytest.mark.parametrize(
    "kwargs, error, message",
    [
        ({"output": "mp4"}, InvalidAddress, "output"),
        ({"model": "huge"}, InvalidAddress, "Hugging Face id"),
        ({"first_frame": 5, "last_frame": 3}, InvalidAddress, "outside"),
        ({"last_frame": 10}, InvalidAddress, "outside"),
        ({"first_frame": 1.5}, InvalidAddress, "whole number"),
        ({"max_frames": 5}, InvalidAddress, r"10 frames would take about 1 minutes.*max_frames=0"),
        ({"max_frames": -1}, InvalidAddress, "max_frames"),
    ],
)
def test_bad_calls_are_refused_before_a_job_starts(seg_shot, fake_cutout, kwargs, error, message):
    before = len(jobs.list_jobs())
    with pytest.raises(error, match=message):
        run_cutout(seg_shot, **kwargs)
    assert len(jobs.list_jobs()) == before and fake_cutout.instances == []


def test_the_cutout_goes_through_place_matte_unchanged(seg_shot, fake_cutout):
    res = wait_for(run_cutout(seg_shot)["job_id"])["result"]
    placed = matting.place_matte(
        matte_clip=res["place_with"]["matte_clip"],
        source=res["place_with"]["source"],
        first_frame=res["place_with"]["first_frame"],
    )
    assert placed["placed"]["track"] == ["video", 2]
    assert placed["aligned_to_source"]["delta_frames"] == 0 and placed["matte_clip"]["frames"] == 10
    assert v_items(seg_shot.tl, 2) == [("matte-1", START + 20, START + 30)]
    assert v_items(seg_shot.tl, 1) == [("plate.mp4", START + 20, START + 30)]


def test_the_tool_is_registered_with_its_safety_class_and_says_why_it_skips_remote_code():
    import cutmaster_ai  # noqa: F401
    from cutmaster_ai.config import mcp
    from cutmaster_ai.safety import classes

    tools = {t.name: t for t in asyncio.run(mcp.list_tools())}
    tool = tools["cutmaster_cutout_subject"]
    assert classes.class_of("cutmaster_cutout_subject") == classes.WRITE
    text = tool.description
    assert "trust_remote_code" in text and "ONNX" in text and "pinned" in text
    assert "cutmaster-ai[cutout]" in text and "cutmaster_segment_object" in text


def test_the_start_response_states_the_peak_memory_and_warns_on_a_small_machine(
    seg_shot, fake_cutout, monkeypatch
):
    monkeypatch.setattr(birefnet, "_machine_gb", lambda: 16.0)
    mem = run_cutout(seg_shot, max_frames=0)["memory"]
    assert mem["peak_gb"] == 13 and mem["machine_gb"] == 16.0
    assert "13 GB" in mem["warning"] and "16 GB" in mem["warning"]
    assert birefnet.memory("lite")["peak_gb"] == 11
    monkeypatch.setattr(birefnet, "_machine_gb", lambda: 36.0)
    assert birefnet.memory("birefnet")["warning"] is None
    monkeypatch.setattr(birefnet, "_machine_gb", lambda: None)  # the system will not say
    assert birefnet.memory("birefnet")["warning"] is None


def test_a_half_transparent_subject_and_a_jumping_edge_are_warned_about(seg_shot, fake_cutout):
    fake_cutout.mode = "semi"
    res = wait_for(run_cutout(seg_shot)["job_id"])["result"]
    assert any("semi-transparent" in w and "lite" in w for w in res["warnings"])
    assert res["matte"]["soft_area"] > birefnet.SOFT_AREA_WARN
    fake_cutout.mode = "jump"
    res = wait_for(run_cutout(seg_shot)["job_id"])["result"]
    assert any(
        "from frame to frame" in w and "cutmaster_segment_object" in w for w in res["warnings"]
    )
    fake_cutout.mode = "box"
    res = wait_for(run_cutout(seg_shot)["job_id"])["result"]
    assert res["warnings"] == [] and res["matte"]["soft_area"] < birefnet.SOFT_AREA_WARN


def test_a_queued_cutout_reports_its_wait_apart_from_its_own_time(seg_shot, fake_cutout):
    import threading

    birefnet._RUN_LOCK.acquire()
    threading.Timer(0.6, birefnet._RUN_LOCK.release).start()
    res = wait_for(run_cutout(seg_shot)["job_id"])["result"]
    assert res["seconds"]["waited_for_another_cutout"] >= 0.5
    assert res["seconds"]["total"] < res["seconds"]["waited_for_another_cutout"] + 5
    assert res["seconds"]["total"] + res["seconds"]["waited_for_another_cutout"] >= 0.6
