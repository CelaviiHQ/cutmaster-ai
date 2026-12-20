# ruff: noqa: F811 - the matting tests' fixtures are imported by name and used as arguments
"""#7: SAM 3 as a choice beside SAM 2.1, offline.

No torch model and no weights: the SAM 3 predictor is replaced by a fake that returns scripted
tracks. Decoding, the matte writer, the debug sheet and the job run against real ffmpeg and PIL on
synthetic video. The real model runs in the last test, behind ``CUTMASTER_REAL_MODELS=1``.
"""

from __future__ import annotations

import dataclasses
import os
import shutil
import socket
import tomllib
import weakref
from pathlib import Path

import numpy as np
import pytest
from test_l7_matting import (  # noqa: F401 - fixtures used by name
    FakeSam,
    decode_gray,
    fake_sam,
    make_video,
    out_root,
    seg_shot,
    shot,
    wait_for,
)

from cutmaster_ai.errors import InvalidAddress, ResolveError
from cutmaster_ai.utils import (
    jobs,
    machine,
    model_advice,
    model_backend,
    model_fetch,
    model_register,
    sam,
    sam3,
)
from cutmaster_ai.workflows import matting

ROOT = Path(__file__).resolve().parent.parent

needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs ffmpeg and ffprobe"
)


# ---------------------------------------------------------------------------
# A scripted SAM 3
# ---------------------------------------------------------------------------


def logit_box(y0, y1, x0, x1, size=24):
    m = np.full((size, size), -8.0, np.float16)
    m[y0:y1, x0:x1] = 8.0
    return m


class FakeSam3:
    """Stands in for ``Sam3Predictor``: two people over 10 frames; the second is absent on 0..3."""

    # Calls are logged on the class and instances are held only by weak reference, so a test can see
    # whether a failed attempt's model was really released before the next one loaded.
    refs: list = []
    loads: list = []  # (device, dtype) of each load
    text_calls: list = []
    prompt_calls: list = []
    absent_until = 4
    postprocess = "cutmaster-stand-in"

    def __init__(self, device, dtype):
        self.device, self.dtype = device, dtype
        FakeSam3.refs.append(weakref.ref(self))
        FakeSam3.loads.append((device, dtype))

    def segment_text(self, frames, phrases, progress=None):
        FakeSam3.text_calls.append((len(frames), list(phrases)))
        a, b = sam3.Track(7, phrases[0]), sam3.Track(9, phrases[0])
        for i in range(len(frames)):
            a.see(i, logit_box(2, 10, 2, 8), 0.9, (10, 10, 40, 60))
            if i >= FakeSam3.absent_until:
                b.see(i, logit_box(12, 20, 14, 22), 0.5, (70, 50, 100, 90))
        guard = getattr(self, "guard", None)
        if guard:  # the real predictor calls it after every frame with the instances seen so far
            guard(2)
        return {7: a, 9: b}

    def segment_prompts(self, frames, ref, points, labels, box):
        FakeSam3.prompt_calls.append({"ref": ref, "points": points, "box": box})
        h, w = frames[0].shape[:2]
        m = np.zeros((h, w), np.float32)
        m[10:30, 10:30] = 1.0
        return {i: m.copy() for i in range(len(frames))}

    def close(self):
        pass


@pytest.fixture
def fake_sam3(monkeypatch):
    FakeSam3.refs, FakeSam3.loads, FakeSam3.text_calls = [], [], []
    FakeSam3.prompt_calls, FakeSam3.absent_until = [], 4
    monkeypatch.setattr(sam3, "load_predictor", lambda device, dtype: FakeSam3(device, dtype))
    monkeypatch.setattr(
        sam3,
        "sam3_status",
        lambda: {"available": True, "missing": [], "cached": True, "gated": True},
    )
    monkeypatch.setattr(sam3, "machine_profile", lambda: profile("mps", 48))
    return FakeSam3


def profile(device="mps", ram=48, **kw):
    base = {
        "ram_total_gb": ram,
        "ram_available_gb": ram / 2,
        "device": device,
        "tier": machine.tier_of(device, ram),
        "extras": {},
        "extras_unavailable": {},
        "disk_free_gb": 500,
    }
    fields = {f.name for f in dataclasses.fields(machine.MachineProfile)}
    base = {k: v for k, v in base.items() if k in fields}
    required = {
        f.name: ""
        for f in dataclasses.fields(machine.MachineProfile)
        if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
    }
    return machine.MachineProfile(**{**required, **base, **kw})


PEOPLE = [{"name": "people", "text": "person"}]


def run_sam3(shot, **kw):
    kw = {
        "source": "item-plate",
        "objects": PEOPLE,
        "model": "sam3",
        "matches": "all",
        "output": "gray",
        "output_dir": str(shot.out),
        **kw,
    }
    return matting.segment_object(**kw)


# ---------------------------------------------------------------------------
# The run: names, ids, absence, licence
# ---------------------------------------------------------------------------


@needs_ffmpeg
def test_matches_all_writes_one_matte_per_id_in_first_appearance_order(seg_shot, fake_sam3):
    started = run_sam3(seg_shot)
    assert started["model"] == "facebook/sam3" and started["licence"] == "SAM License"
    snap = wait_for(started["job_id"])
    assert snap["state"] == "done", snap.get("error")
    result = snap["result"]
    # id 7 is there from frame 0, id 9 from frame 4: that is the naming order
    assert [m["object"] for m in result["mattes"]] == ["people-1", "people-2"]
    first, second = result["mattes"]
    assert (first["object_id"], second["object_id"]) == (7, 9)
    assert first["coverage"]["empty_frames"] == 0 and second["coverage"]["empty_frames"] == 4
    assert decode_gray(second["path"]).shape == (10, 96, 128)
    assert decode_gray(second["path"])[:4].max() == 0  # zero matte where the person was absent
    assert decode_gray(second["path"])[5].max() > 200
    absent = " ".join(result["warnings"])
    assert "people-2: absent on 4 frame(s) (left or hidden), which SAM 3 reports" in absent
    assert "move the point" not in absent
    assert result["objects_found"] == {"people": 2}
    assert result["debug_sheet"]["path"].endswith("-debug.png")


@needs_ffmpeg
def test_matches_best_keeps_the_most_visible_id_and_lists_the_other(seg_shot, fake_sam3):
    result = wait_for(run_sam3(seg_shot, matches="best")["job_id"])["result"]
    assert [m["object"] for m in result["mattes"]] == ["people"] and result["mattes"][0][
        "object_id"
    ] == 7
    det = result["detections"][0]
    assert det["status"] == "found" and [r["object_id"] for r in det["used"]] == [7]
    assert [r["object_id"] for r in det["also_found"]] == [9]
    assert det["also_found"][0]["first_frame"] == 4 and det["also_found"][0]["frames"] == 6
    assert any("tracked 2 instances" in w for w in result["warnings"])


@needs_ffmpeg
def test_result_carries_licence_revision_postprocess_and_dtype(seg_shot, fake_sam3):
    result = wait_for(run_sam3(seg_shot)["job_id"])["result"]
    assert result["licence"] == "SAM License" and "SAM License" in result["licence_note"]
    assert "commercial use is allowed" in result["licence_note"]
    assert result["revision"] == sam3.REVISION == "3c879f39826c281e95690f02c7821c4de09afae7"
    assert result["postprocess"] == "cutmaster-stand-in" and result["model"] == "facebook/sam3"
    assert (
        result["dtype"] == "fp32" and result["device"] == "cpu"
    )  # the test machine has no mps here


@needs_ffmpeg
def test_soft_masks_come_from_logits_through_a_sigmoid(seg_shot, fake_sam3):
    result = wait_for(run_sam3(seg_shot, matches="best")["job_id"])["result"]
    got = decode_gray(result["mattes"][0]["path"])[0]
    assert got.max() >= 250 and got.min() == 0
    assert int((got[1:-1, 1:-1] % 255 != 0).sum()) > 0  # a soft edge, not a binary cut


@needs_ffmpeg
def test_box_and_point_objects_run_on_the_tracker_in_the_same_job(seg_shot, fake_sam3):
    objects = [*PEOPLE, {"name": "phone", "box": [30, 20, 90, 70], "points": [[60, 45]]}]
    snap = wait_for(run_sam3(seg_shot, objects=objects, matches="best")["job_id"])
    assert snap["state"] == "done", snap.get("error")
    assert fake_sam3.text_calls == [(10, ["person"])] and len(fake_sam3.prompt_calls) == 1
    assert [m["object"] for m in snap["result"]["mattes"]] == ["people", "phone"]


@needs_ffmpeg
def test_no_instance_found_warns_and_writes_nothing(seg_shot, monkeypatch, fake_sam3):
    monkeypatch.setattr(FakeSam3, "segment_text", lambda self, frames, phrases, progress=None: {})
    result = wait_for(run_sam3(seg_shot)["job_id"])["result"]
    assert result["mattes"] == [] and result["debug_sheet"] is None
    assert any("found no 'person'" in w for w in result["warnings"])
    assert result["licence"] == "SAM License"


@needs_ffmpeg
def test_bf16_failure_repeats_in_fp32_and_says_so(seg_shot, fake_sam3, monkeypatch):
    monkeypatch.setattr(sam, "pick_device", lambda request="auto": "mps")
    real = FakeSam3.segment_text

    def segment_text(self, frames, phrases, progress=None):
        if self.dtype == "bf16":
            raise RuntimeError("bf16 is not supported by this op")
        return real(self, frames, phrases, progress)

    monkeypatch.setattr(FakeSam3, "segment_text", segment_text)
    result = wait_for(run_sam3(seg_shot)["job_id"])["result"]
    assert result["dtype"] == "fp32" and result["device"] == "mps"
    assert any("mps bf16 failed" in w and "repeated more safely" in w for w in result["warnings"])
    assert fake_sam3.loads == [("mps", "bf16"), ("mps", "fp32")]


@needs_ffmpeg
def test_default_dtype_is_bf16_on_gpus_and_fp32_on_cpu():
    assert sam3.default_dtype("mps") == "bf16" and sam3.default_dtype("cuda") == "bf16"
    assert sam3.default_dtype("cpu") == "fp32"
    assert sam3._attempts("mps") == [("mps", "bf16"), ("mps", "fp32"), ("cpu", "fp32")]
    assert sam3._attempts("cpu") == [("cpu", "fp32")]


# ---------------------------------------------------------------------------
# Options and refusals, before any job starts
# ---------------------------------------------------------------------------


def test_a_detector_with_sam3_is_ignored_with_a_warning_and_never_runs(
    seg_shot, fake_sam3, monkeypatch
):
    from cutmaster_ai.utils import detect

    def boom(*a, **k):
        raise AssertionError("the detector must not run with sam3")

    monkeypatch.setattr(detect, "locate", boom)
    monkeypatch.setattr(detect, "check_options", boom)
    started = run_sam3(seg_shot, detector="grounding-dino-tiny")
    assert any("detector and min_score are not used with sam3" in w for w in started["warnings"])
    assert "detector" not in started
    assert wait_for(started["job_id"])["state"] == "done"


def test_the_start_response_says_what_sam3_is_and_how_long_it_takes(
    seg_shot, fake_sam3, monkeypatch
):
    import threading

    def no_torch(request="auto"):
        if threading.current_thread() is threading.main_thread():  # the request thread
            raise AssertionError("torch was imported on the request thread")
        return "cpu"

    monkeypatch.setattr(
        sam, "pick_device", no_torch
    )  # it imports torch; the start must not call it
    started = run_sam3(seg_shot)
    assert started["licence_note"] and started["revision"] == sam3.REVISION
    # eight instances are assumed for a phrase ("person" is not one person); one and a crowd bracket it
    assert started["assumed_instances"] == 8
    assert started["estimate_s"] == round(10 * (2.8 + 0.3 * 8), 1)
    low, high = started["estimate_range_s"]
    assert low == round(10 * (2.8 + 0.3), 1) and high == round(10 * (2.8 + 0.3 * 25), 1)
    assert low < started["estimate_s"] < high
    assert "models fetch sam3" in started["note"] and "never touches Resolve" in started["note"]
    assert wait_for(started["job_id"])["state"] == "done"  # never leave a job to outlive its fakes


def test_two_objects_with_the_same_text_are_refused(seg_shot, fake_sam3):
    objects = [{"name": "a", "text": "Person"}, {"name": "b", "text": "person"}]
    with pytest.raises(InvalidAddress, match="same text"):
        run_sam3(seg_shot, objects=objects)


def test_sam31_is_refused_with_the_cuda_wording(seg_shot, fake_sam3):
    with pytest.raises(InvalidAddress, match="no transformers loader"):
        run_sam3(seg_shot, model="sam3.1")


def test_a_remote_backend_is_refused_before_resolve_is_read(seg_shot, fake_sam3, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("Resolve was read before the backend check")

    monkeypatch.setattr(matting, "_source_range", boom)
    with pytest.raises(model_backend.BackendUnavailable):
        run_sam3(seg_shot, backend="replicate")
    with pytest.raises(InvalidAddress, match="backend"):
        run_sam3(seg_shot, backend="bogus")


def test_the_default_backend_is_local_and_other_models_take_the_param_too(seg_shot, fake_sam):
    started = matting.segment_object(
        source="item-plate",
        objects=[{"name": "phone", "points": [[10, 10]]}],
        output_dir=str(seg_shot.out),
        backend="local",
    )
    assert started["model"] == "facebook/sam2.1-hiera-small"
    assert "licence" not in started  # nothing changes for anyone who does not pass model="sam3"


def test_a_light_machine_is_refused_and_a_standard_one_is_warned(monkeypatch):
    monkeypatch.setattr(
        sam3,
        "sam3_status",
        lambda: {"available": True, "missing": [], "cached": True, "gated": True},
    )
    with pytest.raises(InvalidAddress, match=r"SAM 3.*8 GB.*under the 16 GB"):
        sam3.preflight(profile("mps", 8))
    warnings = sam3.preflight(profile("mps", 16))
    assert len(warnings) == 1 and "allowed with a warning" in warnings[0]
    assert sam3.preflight(profile("mps", 48)) == []


def test_without_the_extra_nothing_starts(monkeypatch):
    monkeypatch.setattr(
        sam3,
        "sam3_status",
        lambda: {"available": False, "missing": ["scipy"], "cached": False, "gated": True},
    )
    with pytest.raises(sam3.Sam3Unavailable, match="scipy") as err:
        sam3.preflight(profile("mps", 48))
    assert "cutmaster-ai[sam3]" in err.value.remediation


# ---------------------------------------------------------------------------
# Gated weights and the token
# ---------------------------------------------------------------------------

TOKEN = "hf_AbCdEfGhIjKlMnOpQrStUvWxYz0123"


def test_uncached_weights_refuse_with_the_exact_steps(monkeypatch):
    monkeypatch.setattr(
        sam3,
        "sam3_status",
        lambda: {"available": True, "missing": [], "cached": False, "gated": True},
    )
    with pytest.raises(sam3.Sam3Gated) as err:
        sam3.preflight(profile("mps", 48))
    text = f"{err.value} {err.value.remediation}"
    assert err.value.code == "SAM3_GATED" and err.value.category == "not_applied"
    for must in (
        "https://huggingface.co/facebook/sam3",
        "hf auth login",
        "cutmaster-ai models fetch sam3",
        "3.4 GB",
    ):
        assert must in text, must


class GatedRepoError(Exception):  # the name huggingface_hub.errors.GatedRepoError has
    pass


@needs_ffmpeg
def test_a_gate_error_from_the_loader_is_mapped_and_the_token_is_scrubbed(
    seg_shot, fake_sam3, monkeypatch
):
    def load(device, dtype):
        raise GatedRepoError(f"401 Client Error. Authorization: Bearer {TOKEN} facebook/sam3")

    monkeypatch.setattr(sam3, "load_predictor", load)
    snap = wait_for(run_sam3(seg_shot)["job_id"])
    assert snap["state"] == "failed"
    blob = repr(snap)
    assert "SAM3_GATED" in blob or "gated" in blob.lower()
    assert "hf auth login" in blob and TOKEN not in blob and "AbCdEf" not in blob


def test_scrub_secrets_removes_tokens_and_bearer_values():
    text = f"failed: Bearer {TOKEN} and token={TOKEN}"
    out = model_fetch.scrub_secrets(text)
    assert TOKEN not in out and "AbCdEf" not in out and "hf_[removed]" in out
    assert model_fetch.scrub_secrets("nothing here") == "nothing here"


@needs_ffmpeg
def test_an_error_text_with_a_token_is_scrubbed_from_the_job(seg_shot, fake_sam3, monkeypatch):
    def load(device, dtype):
        raise RuntimeError(f"weird failure with {TOKEN} inside")

    monkeypatch.setattr(sam3, "load_predictor", load)
    snap = wait_for(run_sam3(seg_shot)["job_id"])
    assert snap["state"] == "failed" and TOKEN not in repr(snap)


def test_is_gate_error_recognises_what_the_hub_raises():
    assert model_fetch.is_gate_error(GatedRepoError("x"))
    assert model_fetch.is_gate_error(OSError("403 Forbidden: gated repo"))
    assert model_fetch.is_gate_error(type("RepositoryNotFoundError", (Exception,), {})("x"))
    assert not model_fetch.is_gate_error(OSError("disk full"))
    assert not model_fetch.is_gate_error(ValueError("401"))


def test_models_fetch_of_a_gated_model_without_login_says_what_to_do(monkeypatch, capsys):
    import io
    import sys
    import types

    def refuse(*a, **k):
        raise GatedRepoError(f"401: Cannot access gated repo, token {TOKEN}")

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.snapshot_download = refuse
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    out, err = io.StringIO(), io.StringIO()
    code = model_fetch.main(["fetch", "sam3"], out=out, err=err)
    text = err.getvalue()
    assert code == 1 and "hf auth login" in text and "https://huggingface.co/facebook/sam3" in text
    assert TOKEN not in text + out.getvalue()


def test_fetch_skips_metas_own_checkpoint(monkeypatch):
    import sys
    import types

    seen = []

    def snapshot_download(repo, **kw):
        seen.append(kw)
        return "/cache/snap"

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.snapshot_download = snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    result = model_fetch.fetch("sam3")
    assert seen[-1]["ignore_patterns"] == ["sam3.pt"] and seen[-1]["revision"] == sam3.REVISION
    assert result["revision"] == sam3.REVISION and result["pinned"] is True


# ---------------------------------------------------------------------------
# The cv-utils stand-in
# ---------------------------------------------------------------------------


def test_nms_keeps_the_best_of_each_overlapping_group():
    torch = pytest.importorskip("torch")
    ious = torch.tensor([[1.0, 0.9, 0.0], [0.9, 1.0, 0.1], [0.0, 0.1, 1.0]])
    probs = torch.tensor([0.5, 0.8, 0.6])
    kept = sam3._CvUtils.generic_nms(ious, probs, 0.5, use_iou_matrix=True)
    assert kept.dtype == torch.long and sorted(kept.tolist()) == [1, 2]
    again = sam3._CvUtils.generic_nms(ious, probs, 0.95)
    assert sorted(again.tolist()) == [0, 1, 2]


def test_connected_components_label_blobs_and_count_their_pixels():
    torch = pytest.importorskip("torch")
    pytest.importorskip("scipy")
    mask = torch.zeros(1, 1, 4, 4, dtype=torch.uint8)
    mask[0, 0, 0, 0:2] = 1  # a blob of two pixels
    mask[0, 0, 2:4, 3] = 1  # a blob of two pixels, apart
    mask[0, 0, 3, 0] = 1  # a single pixel
    labels, counts = sam3._CvUtils.cc_2d(mask, get_counts=True)
    assert labels.shape == mask.shape and labels.dtype == torch.int32
    assert counts.dtype == torch.int32
    assert sorted(set(labels.flatten().tolist())) == [0, 1, 2, 3]
    assert counts[0, 0, 0, 0].item() == 2 and counts[0, 0, 3, 3].item() == 2
    assert counts[0, 0, 3, 0].item() == 1 and counts[0, 0, 1, 1].item() == 0
    diagonal = torch.zeros(1, 1, 2, 2, dtype=torch.uint8)
    diagonal[0, 0, 0, 0] = diagonal[0, 0, 1, 1] = 1
    assert sam3._CvUtils.cc_2d(diagonal)[1][0, 0, 0, 0].item() == 2  # 8-connected, as skimage


def test_the_stand_in_is_installed_over_the_hub_kernel_and_get_kernel_refuses():
    pytest.importorskip("torch")
    module = pytest.importorskip("transformers.models.sam3_video.modeling_sam3_video")
    saved = module.cv_utils_kernel, getattr(module, "get_kernel", None)
    try:
        module.cv_utils_kernel = (
            None  # "not attempted yet": the state before the first forward pass
        )
        assert sam3.install_cv_utils_stand_in() is True
        assert isinstance(module.cv_utils_kernel, sam3._CvUtils)
        module._load_cv_utils_kernel_once()  # returns at once: never reaches get_kernel
        assert isinstance(module.cv_utils_kernel, sam3._CvUtils)
        with pytest.raises(RuntimeError, match="does not download kernels"):
            module.get_kernel("kernels-community/cv-utils", version=1)
    finally:
        module.cv_utils_kernel = saved[0]
        if saved[1] is not None:
            module.get_kernel = saved[1]


def test_the_predictor_installs_the_stand_in_before_it_loads_any_model():
    import ast

    tree = ast.parse((ROOT / "src/cutmaster_ai/utils/sam3.py").read_text())
    init = next(
        n
        for c in ast.walk(tree)
        if isinstance(c, ast.ClassDef) and c.name == "Sam3Predictor"
        for n in c.body
        if isinstance(n, ast.FunctionDef) and n.name == "__init__"
    )
    calls = [
        (n.lineno, n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", ""))
        for n in ast.walk(init)
        if isinstance(n, ast.Call)
    ]
    stand_in = next(line for line, name in calls if name == "install_cv_utils_stand_in")
    assert all(stand_in < line for line, name in calls if name == "from_pretrained")


def test_every_load_is_pinned_local_safetensors_with_no_remote_code():
    import ast

    tree = ast.parse((ROOT / "src/cutmaster_ai/utils/sam3.py").read_text())
    loads = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "from_pretrained"
    ]
    assert len(loads) == 4  # processor and model, for the text model and for the tracker
    for call in loads:
        assert not any(k.arg == "trust_remote_code" for k in call.keywords)
        assert any(
            k.arg is None for k in call.keywords
        )  # **self._kwargs: revision, local_files_only
    models = [c for c in loads if "Model" in ast.unparse(c.func)]
    assert len(models) == 2
    assert all(any(k.arg == "use_safetensors" for k in c.keywords) for c in models)
    for c in models:  # no Hub kernel is ever loaded for the model's own layers either
        kernels = [k for k in c.keywords if k.arg == "use_kernels"]
        assert kernels and ast.unparse(kernels[0].value) == "False"
    source = (ROOT / "src/cutmaster_ai/utils/sam3.py").read_text()
    assert '"revision": REVISION, "local_files_only": True' in source
    assert "trust_remote_code=True" not in source


# ---------------------------------------------------------------------------
# Register, extras, pins
# ---------------------------------------------------------------------------


def test_register_row_is_a_choice_never_a_pick():
    row = model_register.get_model("sam3")
    assert row.feature == "segment" and row.extra == "sam3" and row.gated is True
    assert row.commercial_use is True and row.choice_only is True  # allowed, but only ever chosen
    assert row.default is False and row.tier_default == ()
    with pytest.raises(ValueError, match="choice_only"):
        dataclasses.replace(row, default=True)
    assert row.licence == sam3.LICENCE and row.repo == sam3.MODEL_ID
    assert row.revision == sam3.REVISION and row.ignore_patterns == ("sam3.pt",)
    assert row.min_tier == "standard" and row.speed["mps"].value == 2.5
    for ram, device in ((8, "cpu"), (16, "mps"), (32, "mps"), (64, "mps"), (24, "cuda")):
        rec = model_advice.recommend(profile(device, ram, gpu_memory_gb=ram), "segment")
        assert rec["use"] != "sam3", (ram, device)
        assert any(m["id"] == "sam3" for m in rec["models"])
    rows = {m["id"]: m for m in model_advice.recommend(profile("mps", 8), "segment")["models"]}
    assert rows["sam3"]["verdict"] == "avoid" and rows["sam3"]["gated"] is True
    rows = {m["id"]: m for m in model_advice.recommend(profile("mps", 16), "segment")["models"]}
    assert rows["sam3"]["verdict"] == "warn"
    rows = {m["id"]: m for m in model_advice.recommend(profile("mps", 48), "segment")["models"]}
    assert rows["sam3"]["verdict"] == "ok" and rows["sam3"]["gated"] is True
    assert rows["sam2.1-small"]["gated"] is False


def test_the_licence_warning_does_not_call_the_sam_licence_non_commercial():
    spec = model_register.get_model("sam3")
    warnings = model_advice._warnings(profile("mps", 48), spec)
    text = " ".join(warnings)
    assert "SAM License" in text and "commercial use is allowed" in text
    assert "not for commercial work" not in text


def test_extra_requirements_match_pyproject_and_sam3_needs_torch():
    with open(ROOT / "pyproject.toml", "rb") as fh:
        extras = tomllib.load(fh)["project"]["optional-dependencies"]
    declared = {line.split(">=")[0].lower(): line for line in extras["sam3"]}
    assert "cutmaster-ai[sam]" in extras["sam3"]
    assert declared["transformers"] == "transformers>=5.0" and declared["scipy"] == "scipy>=1.11"
    reqs = {dist: floor for _m, dist, floor in machine.EXTRA_REQUIREMENTS["sam3"]}
    assert reqs["transformers"] == "5.0" and reqs["scipy"] == "1.11"
    assert "sam3" in machine._TORCH_EXTRAS


def test_sam3_status_looks_only_for_modules_the_extra_lists(monkeypatch):
    looked = []
    import importlib.util as iu

    monkeypatch.setattr(iu, "find_spec", lambda name, *a: looked.append(name))
    sam3.sam3_status()
    assert set(looked) <= set(machine.EXTRA_MODULES["sam3"])


def test_status_reports_cached_without_the_network(monkeypatch):
    def no_net(*a, **k):
        raise AssertionError("sam3_status touched the network")

    monkeypatch.setattr(socket.socket, "connect", no_net)
    status = sam3.sam3_status()
    assert set(status) == {"available", "missing", "cached", "gated"}


def test_sam21_revisions_are_pinned_and_match_the_register():
    segment = {
        m.repo: m for m in model_register.feature_models("segment") if m.repo != sam3.MODEL_ID
    }
    assert set(sam.REVISIONS) == set(sam.SIZES.values()) == set(segment)
    for repo, revision in sam.REVISIONS.items():
        assert len(revision) == 40 and segment[repo].revision == revision
    assert sam.model_id("sam3") == "facebook/sam3" and sam.is_sam3("sam3")
    assert not sam.is_sam3("small") and not sam.is_sam3("large")


def test_sam21_loader_passes_the_pinned_revision(monkeypatch):
    pytest.importorskip("torch")
    import transformers

    seen = []

    class Stub:
        @classmethod
        def from_pretrained(cls, name, **kw):
            seen.append((name, kw))
            return cls()

        def to(self, *a, **k):
            return self

    monkeypatch.setattr(transformers, "Sam2VideoModel", Stub)
    monkeypatch.setattr(transformers, "Sam2VideoProcessor", Stub)
    sam.Predictor("small", "cpu")
    assert [kw["revision"] for _n, kw in seen] == [sam.REVISIONS["facebook/sam2.1-hiera-small"]] * 2
    seen.clear()
    sam.Predictor("someone/custom-sam", "cpu")  # a custom id has no pin to pass
    assert all("revision" not in kw for _n, kw in seen)


def test_the_cached_sam21_snapshot_is_the_pinned_one():
    """Pinning must not make anybody download again: the snapshot already on disk is the pin."""
    hub = pytest.importorskip("huggingface_hub")
    cached = hub.try_to_load_from_cache(
        "facebook/sam2.1-hiera-small",
        "config.json",
        revision=sam.REVISIONS["facebook/sam2.1-hiera-small"],
    )
    snapshots = Path(
        os.path.expanduser(
            "~/.cache/huggingface/hub/models--facebook--sam2.1-hiera-small/snapshots"
        )
    )
    if not snapshots.is_dir():
        pytest.skip("SAM 2.1 small is not cached on this machine")
    assert isinstance(cached, str), "the cached snapshot is not the pinned revision"


# ---------------------------------------------------------------------------
# Debug sheet labels
# ---------------------------------------------------------------------------


@needs_ffmpeg
def test_debug_sheet_labels_each_id_in_its_tint(tmp_path):
    h, w = 96, 128
    mask = np.zeros((h, w), np.float32)
    mask[20:60, 30:70] = 1.0
    frames = [np.full((h, w, 3), 40, np.uint8) for _ in range(2)]
    seg = sam.Segmentation(
        masks={"people-3": [mask, mask]},
        frames=frames,
        size=(w, h),
        source_size=(w, h),
        device="cpu",
        model="facebook/sam3",
        seconds={},
        notes=[],
    )
    plain = sam.debug_sheet(seg, str(tmp_path / "a.png"), tiles=2, cols=2, tile_width=128)
    labelled = sam.debug_sheet(
        seg,
        str(tmp_path / "b.png"),
        tiles=2,
        cols=2,
        tile_width=128,
        labels={"people-3": "people-3 #7"},
    )
    assert plain["path"] != labelled["path"] and Path(labelled["path"]).stat().st_size > 0
    assert Path(plain["path"]).read_bytes() != Path(labelled["path"]).read_bytes()


# ---------------------------------------------------------------------------
# Review fixes: release between attempts, retry rules, lazy masks, caps, locks
# ---------------------------------------------------------------------------


@needs_ffmpeg
def test_a_failed_bf16_attempt_is_released_before_the_fp32_one_loads(
    seg_shot, fake_sam3, monkeypatch
):
    monkeypatch.setattr(sam, "pick_device", lambda request="auto": "mps")
    alive = []

    def load(device, dtype):
        alive.append([ref() is not None for ref in FakeSam3.refs])  # the earlier models still held
        return FakeSam3(device, dtype)

    monkeypatch.setattr(sam3, "load_predictor", load)
    released = []
    monkeypatch.setattr(sam3, "_release", lambda device: released.append(device))
    real = FakeSam3.segment_text

    def segment_text(self, frames, phrases, progress=None):
        if self.dtype == "bf16":
            raise RuntimeError("bf16 is not supported by this op")
        return real(self, frames, phrases, progress)

    monkeypatch.setattr(FakeSam3, "segment_text", segment_text)
    result = wait_for(run_sam3(seg_shot)["job_id"])["result"]
    assert result["dtype"] == "fp32"
    assert alive == [[], [False]]  # nothing of the bf16 model was alive when the fp32 one loaded
    assert released == ["mps"]  # and the device cache was emptied between the two


def test_retries_are_for_dtype_and_memory_errors_only(monkeypatch):
    frames = [np.zeros((8, 8, 3), np.uint8)] * 3
    monkeypatch.setattr(sam, "pick_device", lambda request="auto": "mps")
    monkeypatch.setattr(sam, "probe_video", lambda path: {"width": 8, "height": 8, "fps": 24.0})
    monkeypatch.setattr(sam, "decode_range", lambda *a, **k: frames)
    monkeypatch.setattr(sam3, "_release", lambda device: None)

    def run(error):
        loaded = []

        class Failing(FakeSam3):
            def segment_text(self, frames, phrases, progress=None):
                loaded.append((self.device, self.dtype))
                raise error

        monkeypatch.setattr(sam3, "load_predictor", lambda d, t: Failing(d, t))
        with pytest.raises(Exception) as info:  # noqa: PT011 - the type is what is being tested
            sam3.segment_video_sam3("x.mp4", 0, 3, [("p", "person")], [], progress=None)
        assert isinstance(info.value, type(error) | ResolveError)
        return loaded, info

    loaded, _ = run(TypeError("a bug"))
    assert loaded == [("mps", "bf16")]  # a bug is not retried
    loaded, _ = run(sam3.Sam3Unavailable("scipy"))
    assert loaded == [("mps", "bf16")]  # nor is a typed refusal
    loaded, info = run(RuntimeError("MPS backend out of memory"))
    assert loaded == [
        ("mps", "bf16"),
        ("cpu", "fp32"),
    ]  # out of memory skips fp32 on the same device
    assert "out of memory" in str(info.value)
    loaded, _ = run(NotImplementedError("op not implemented for bf16"))
    assert loaded == [("mps", "bf16"), ("mps", "fp32"), ("cpu", "fp32")]


def test_a_to_device_failure_is_not_mapped_to_an_install_problem(monkeypatch):
    pytest.importorskip("torch")
    import transformers

    class Model:
        @classmethod
        def from_pretrained(cls, *a, **k):
            return cls()

        def to(self, *a, **k):
            raise RuntimeError("bf16 is not supported on this device")

    class Processor:
        @classmethod
        def from_pretrained(cls, *a, **k):
            return cls()

    monkeypatch.setattr(transformers, "Sam3VideoModel", Model)
    monkeypatch.setattr(transformers, "Sam3VideoProcessor", Processor)
    predictor = sam3.Sam3Predictor("cpu", "fp32")
    with pytest.raises(RuntimeError, match="bf16 is not supported"):  # reaches the retry loop
        predictor._ensure_text()

    class Broken(Model):
        @classmethod
        def from_pretrained(cls, *a, **k):
            raise OSError("no such file in the cache")

    monkeypatch.setattr(transformers, "Sam3VideoModel", Broken)
    with pytest.raises(sam3.Sam3Unavailable, match="could not load SAM 3"):
        sam3.Sam3Predictor("cpu", "fp32")._ensure_text()


def test_the_tracker_frees_the_text_model_first(monkeypatch):
    pytest.importorskip("torch")
    events = []
    predictor = sam3.Sam3Predictor("cpu", "fp32")
    predictor.model, predictor.processor = object(), object()
    monkeypatch.setattr(sam3, "_release", lambda device: events.append("released"))
    import transformers

    class Tracker:
        @classmethod
        def from_pretrained(cls, *a, **k):
            events.append(("loaded", predictor.model))  # the text model must be gone by now
            return cls()

        def to(self, *a, **k):
            return self

        def eval(self):
            return self

    monkeypatch.setattr(transformers, "Sam3TrackerVideoModel", Tracker)
    monkeypatch.setattr(transformers, "Sam3TrackerVideoProcessor", Tracker)
    predictor._ensure_tracker()
    assert events[0] == "released" and events[1] == ("loaded", None)


@needs_ffmpeg
def test_matches_all_keeps_low_res_logits_not_full_size_masks(seg_shot, fake_sam3):
    result = wait_for(run_sam3(seg_shot)["job_id"])["result"]
    assert [m["object"] for m in result["mattes"]] == ["people-1", "people-2"]
    seen = {}
    real = sam3.LazyMasks.at

    def at(self, i, width, height):
        seen[(width, height)] = seen.get((width, height), 0) + 1
        return real(self, i, width, height)

    sam3.LazyMasks.at, saved = at, real
    try:
        run = sam3.segment_video_sam3(
            seg_shot.video, 0, 10, [("people", "person")], [], matches="all", progress=None
        )
        masks = run.segmentation.masks["people-1"]
        assert isinstance(masks, sam3.LazyMasks) and len(masks) == 10
        assert next(iter(run.tracks.values())).logits[0].dtype == np.float16
        assert len(list(sam.iter_matte_frames(run.segmentation, "people-1", 128, 96))) == 10
        assert seen.get((128, 96)) == 10  # written straight at the matte's size
        assert masks[0].shape == run.segmentation.size[::-1] and masks[0].dtype == np.float32
        assert len(masks.areas()) == 10 and max(masks.areas()) > 0
    finally:
        sam3.LazyMasks.at = saved


def test_lazy_masks_are_zero_where_the_instance_is_absent():
    logits = {2: logit_box(2, 10, 2, 10)}
    masks = sam3.LazyMasks(logits, 4, (48, 48))
    assert masks[0].max() == 0 and masks[3].max() == 0 and masks[2].max() > 0.99
    assert masks.areas() == [0.0, 0.0, pytest.approx((8 * 8) / (24 * 24)), 0.0]
    with pytest.raises(IndexError):
        masks[4]


def test_instances_of_one_phrase_do_not_both_keep_an_overlap():
    a, b = sam3.Track(1, "person"), sam3.Track(2, "person")
    other = sam3.Track(3, "car")
    a.see(0, logit_box(0, 12, 0, 12), 0.9, (0, 0, 1, 1))
    b.see(0, logit_box(6, 18, 6, 18), 0.8, (0, 0, 1, 1))
    b.logits[0][6:12, 6:12] = 3.0  # in the overlap b is the weaker claim (a is 8.0)
    other.see(0, logit_box(0, 12, 0, 12), 0.9, (0, 0, 1, 1))
    sam3._apply_non_overlap({1: a, 2: b, 3: other})
    both = (a.logits[0] > 0) & (b.logits[0] > 0)
    assert not both.any()
    assert (a.logits[0][6:12, 6:12] > 0).all() and (b.logits[0][6:12, 6:12] < 0).all()
    assert (b.logits[0][12:18, 12:18] > 0).all()  # outside the overlap b keeps its pixels
    assert (other.logits[0][0:12, 0:12] > 0).all()  # another phrase is never touched


@needs_ffmpeg
def test_two_matte_overlap_is_removed_in_the_result(seg_shot, fake_sam3, monkeypatch):
    def segment_text(self, frames, phrases, progress=None):
        a, b = sam3.Track(7, phrases[0]), sam3.Track(9, phrases[0])
        for i in range(len(frames)):
            a.see(i, logit_box(2, 14, 2, 14), 0.9, (10, 10, 40, 60))
            b.see(i, logit_box(8, 20, 8, 20), 0.6, (70, 50, 100, 90))
        return {7: a, 9: b}

    monkeypatch.setattr(FakeSam3, "segment_text", segment_text)
    run = sam3.segment_video_sam3(
        seg_shot.video, 0, 10, [("people", "person")], [], matches="all", progress=None
    )
    first, second = run.segmentation.masks["people-1"][0], run.segmentation.masks["people-2"][0]
    assert not ((first > 0.5) & (second > 0.5)).any()


def test_the_time_estimate_follows_the_instances_found_not_the_phrases():
    # what the tester measured on an M4 Pro: 25 people over 120 frames took 1163 s, 8 over 60 took 333 s
    assert sam3.estimate_seconds(120, 25, "mps") == pytest.approx(1163, rel=0.12)
    assert sam3.estimate_seconds(60, 8, "mps") == pytest.approx(333, rel=0.12)
    one = sam3.estimate_seconds(120, 1, "mps")
    assert one < sam3.estimate_seconds(120, 8, "mps") < sam3.estimate_seconds(120, 25, "mps")
    assert 3 <= sam3.estimate_seconds(120, 25, "mps") / sam3.estimate_seconds(120, 1, "mps") < 5
    assert sam3.estimate_seconds(120, 25, "cpu") is None  # only the Apple GPU was measured


def test_the_memory_estimate_matches_every_measured_peak_and_errs_high():
    measured = [(2, 24, 3.23), (10, 30, 5.07), (9, 60, 7.1), (8, 60, 7.66), (25, 120, 16.64)]
    for instances, frames, peak in measured:
        got = sam3.estimate_gpu_gb(instances, frames)
        assert peak - 0.2 <= got <= peak + 1.6, (instances, frames, peak, got)
    # it grows with the range as well as with the crowd
    assert sam3.estimate_gpu_gb(8, 120) > sam3.estimate_gpu_gb(8, 60) > sam3.estimate_gpu_gb(8, 24)
    assert sam3.estimate_gpu_gb(25, 60) > sam3.estimate_gpu_gb(8, 60)


def test_a_16_gb_machine_plans_on_40_percent_and_a_long_crowd_is_refused():
    small, big = profile("mps", 16), profile("mps", 48)
    assert sam3.gpu_budget_gb(small) == 6.4 and sam3.gpu_budget_gb(big) == 19.2
    assert sam3.estimate_gpu_gb(25, 120) > sam3.gpu_budget_gb(small)  # the 16.6 GB case: too much
    assert (
        sam3.max_frames(1, small) == 57 and sam3.max_frames(1, big) == 120
    )  # 120 = longest measured
    assert sam3.max_frames(8, small) < sam3.max_frames(1, small)
    assert sam3.max_instances(120, big) >= 25 and sam3.max_instances(120, small) == 0
    assert sam3.estimate_gpu_gb(8, sam3.max_frames(8, small)) <= sam3.gpu_budget_gb(small)
    sam3.check_frame_cap(57, small)
    with pytest.raises(InvalidAddress, match=r"58 frames is over the 57-frame limit.*16 GB"):
        sam3.check_frame_cap(58, small)
    sam3.check_frame_cap(120, big)
    with pytest.raises(InvalidAddress, match="121 frames is over the 120-frame limit"):
        sam3.check_frame_cap(121, big)


def test_cuda_plans_on_video_memory():
    card = profile("cuda", 64, gpu_memory_gb=24)
    assert sam3.gpu_budget_gb(card) == 19.2


def test_more_instances_than_the_range_can_hold_stop_the_run():
    small = profile("mps", 16)
    sam3.check_instances(5, 30, small)
    with pytest.raises(InvalidAddress, match=r"tracking 40 instances over 30 frames.*stopped"):
        sam3.check_instances(40, 30, small)


@needs_ffmpeg
def test_the_run_is_stopped_from_inside_when_the_crowd_is_too_big(seg_shot, fake_sam3, monkeypatch):
    monkeypatch.setattr(sam3, "max_instances", lambda frames, profile=None: 1)
    snap = wait_for(run_sam3(seg_shot)["job_id"])
    assert snap["state"] == "failed"
    assert "tracking 2 instances over 10 frames" in repr(snap)
    assert fake_sam3.loads == [("cpu", "fp32")]  # a typed stop is not retried on another device


@needs_ffmpeg
def test_the_start_response_gives_memory_figures_that_follow_the_range(seg_shot, fake_sam3):
    started = run_sam3(seg_shot)
    wait_for(started["job_id"])
    mem = started["memory_gb"]
    assert mem["peak_one_instance"] < mem["peak_typical"] < mem["peak_crowd"]
    assert mem["peak_typical"] == sam3.estimate_gpu_gb(8, 10) and mem["budget"] == 19.2
    assert mem["most_instances_for_this_range"] == sam3.max_instances(10)
    assert "gpu_peak" not in mem  # the old constant is gone
    assert started["warnings"] == []  # 8 instances over 10 frames fit a 48 GB machine


@needs_ffmpeg
def test_a_range_that_may_not_fit_is_warned_about_at_the_start(seg_shot, fake_sam3, monkeypatch):
    monkeypatch.setattr(sam3, "machine_profile", lambda: profile("mps", 16))
    started = run_sam3(seg_shot)
    wait_for(started["job_id"])
    assert started["memory_gb"]["budget"] == 6.4
    monkeypatch.setattr(sam3, "estimate_gpu_gb", lambda instances, frames: 9.0)
    again = run_sam3(seg_shot)
    wait_for(again["job_id"])
    assert any("needs about 9 GB" in w and "plans on 6.4 GB" in w for w in again["warnings"])


def test_the_register_row_carries_the_measured_peak():
    row = model_register.get_model("sam3")
    assert row.peak_ram_gb == 16.6
    assert "25 over 120" in row.note and "0.092 GB per frame" in row.note


def test_the_cap_is_checked_before_a_job_starts(seg_shot, fake_sam3, monkeypatch):
    monkeypatch.setattr(sam3, "machine_profile", lambda: profile("mps", 16))
    monkeypatch.setattr(sam3, "max_frames", lambda instances, profile=None: 5)
    before = len(jobs.list_jobs())
    with pytest.raises(InvalidAddress, match="5-frame limit"):
        run_sam3(seg_shot)
    assert len(jobs.list_jobs()) == before


@needs_ffmpeg
def test_a_second_run_waits_for_the_first_and_says_how_long(seg_shot, fake_sam3):
    import threading
    import time

    holder = threading.Event()
    sam3.RUN_LOCK.acquire()
    threading.Timer(0.3, lambda: (sam3.RUN_LOCK.release(), holder.set())).start()
    run = sam3.segment_video_sam3(
        seg_shot.video, 0, 10, [("people", "person")], [], matches="best", progress=None
    )
    assert holder.wait(5) and run.wait_seconds >= 0.2
    result = wait_for(run_sam3(seg_shot)["job_id"])["result"]
    assert result["waited_for_another_model"] < 0.2
    time.sleep(0)
    from cutmaster_ai.utils import model_lock

    assert sam3.RUN_LOCK is model_lock.RUN_LOCK  # the one lock a cutout can share


@needs_ffmpeg
def test_text_points_are_warned_about_not_dropped_silently(seg_shot, fake_sam3):
    objects = [{"name": "people", "text": "person", "points": [[60, 45]]}]
    started = run_sam3(seg_shot, objects=objects)
    assert any("points on a text object are not used with sam3" in w for w in started["warnings"])
    assert wait_for(started["job_id"])["state"] == "done"


@needs_ffmpeg
def test_row_frames_are_offsets_in_the_item_and_the_postprocess_is_reported(
    seg_shot, fake_sam3, monkeypatch
):
    result = wait_for(run_sam3(seg_shot, first_frame=2, last_frame=9)["job_id"])["result"]
    rows = result["detections"][0]["used"]
    assert [(r["first_frame"], r["last_frame"]) for r in rows] == [(2, 9), (6, 9)]
    assert result["mattes"][0]["first_frame"] == 2 and result["postprocess"] == "cutmaster-stand-in"
    monkeypatch.setattr(FakeSam3, "postprocess", "none (transformers skips NMS)")
    result = wait_for(run_sam3(seg_shot)["job_id"])["result"]
    assert result["postprocess"].startswith("none")
    assert any("stand-in could not be installed" in w for w in result["warnings"])


@needs_ffmpeg
def test_the_decode_note_appears_only_when_the_size_really_changed(tmp_path, fake_sam3):
    fake_sam3.absent_until = 0
    small = make_video(tmp_path / "small.mp4", frames=4, size="128x96")
    run = sam3.segment_video_sam3(small, 0, 2, [("p", "person")], [], progress=None)
    assert run.segmentation.notes == []  # nothing was decoded differently from what was asked
    for max_dimension in (0, 4000):
        run = sam3.segment_video_sam3(
            small, 0, 2, [("p", "person")], [], max_dimension=max_dimension, progress=None
        )
        assert run.segmentation.notes == []
    big = make_video(tmp_path / "big.mp4", frames=3, size="1280x720")
    run = sam3.segment_video_sam3(big, 0, 2, [("p", "person")], [], max_dimension=0, progress=None)
    assert (
        run.segmentation.size == (1008, 568) and "decoded at 1008x568" in run.segmentation.notes[0]
    )


def test_expected_device_needs_no_torch_and_follows_the_machine():
    assert sam3.expected_device("auto", profile("mps", 48)) == "mps"
    assert sam3.expected_device("auto", profile("cpu", 48)) == "cpu"
    assert sam3.expected_device("cuda", profile("mps", 48)) == "cuda"


@needs_ffmpeg
def test_a_queued_run_reports_the_waiting_stage_while_it_waits(seg_shot, fake_sam3):
    import threading

    stages = []
    sam3.RUN_LOCK.acquire()  # a cutout (or another SAM 3 run) holds the model
    threading.Timer(0.3, sam3.RUN_LOCK.release).start()
    sam3.segment_video_sam3(
        seg_shot.video,
        0,
        10,
        [("people", "person")],
        [],
        progress=lambda done, total, stage=None: stages.append((done, total, stage)),
    )
    assert stages[0] == (0, 10, "waiting for another model to finish")
    assert stages[1] == (0, 10, "loading the model")
    # without a wait the first thing said is that it is loading
    stages.clear()
    sam3.segment_video_sam3(
        seg_shot.video,
        0,
        10,
        [("people", "person")],
        [],
        progress=lambda done, total, stage=None: stages.append((done, total, stage)),
    )
    assert stages[0] == (0, 10, "loading the model")
    assert not sam3.RUN_LOCK.locked()


@needs_ffmpeg
def test_a_queued_job_shows_the_stage_in_its_status_while_a_cutout_runs(seg_shot, fake_sam3):
    import threading
    import time

    sam3.RUN_LOCK.acquire()
    started = run_sam3(seg_shot)
    deadline = time.time() + 5
    stage = None
    while time.time() < deadline and stage is None:
        progress = jobs.job_status(started["job_id"]).get("progress") or {}
        stage = progress.get("stage")
        time.sleep(0.02)
    assert stage == "waiting for another model to finish"
    threading.Timer(0.1, sam3.RUN_LOCK.release).start()
    snap = wait_for(started["job_id"])
    assert snap["state"] == "done" and snap["result"]["waited_for_another_model"] >= 0.05


@needs_ffmpeg
def test_cutout_and_sam3_name_the_wait_the_same_way(seg_shot, monkeypatch):
    from test_l7_birefnet import fake_cutout, run_cutout  # noqa: F401 - the cutout job's fakes

    monkeypatch.setattr(sam3, "load_predictor", lambda d, t: FakeSam3(d, t))
    res = wait_for(run_cutout(seg_shot)["job_id"])["result"]
    assert res["waited_for_another_model"] == 0.0
    assert res["seconds"]["waited_for_another_cutout"] == 0.0  # the old name, kept for one release


def test_the_cutout_result_has_the_wait_under_the_shared_name(seg_shot):
    source = (ROOT / "src/cutmaster_ai/workflows/matting.py").read_text()
    assert source.count('"waited_for_another_model": round(run.wait_seconds, 2)') == 2
    assert source.count("waited_for_another_cutout") == 1  # only the alias


# ---------------------------------------------------------------------------
# Debug-sheet tints, doctor and the models list
# ---------------------------------------------------------------------------


def test_twenty_five_instances_get_twenty_five_distinct_tints():
    import itertools

    tints = [sam.overlay_colour(k) for k in range(25)]
    assert len(set(tints)) == 25 and tints[:5] == list(sam._OVERLAY_COLOURS)
    assert all(0 <= c <= 255 for t in tints for c in t)
    nearest = min(
        sum((a - b) ** 2 for a, b in zip(x, y, strict=True)) ** 0.5
        for x, y in itertools.combinations(tints, 2)
    )
    assert nearest >= 60  # five tints repeating made ids 6 to 25 look like ids 1 to 5


@needs_ffmpeg
def test_the_debug_sheet_tints_every_instance_differently(tmp_path):
    h, w = 40, 400
    frames = [np.full((h, w, 3), 30, np.uint8)]
    masks = {}
    for k in range(25):  # 25 side-by-side stripes, one per instance
        m = np.zeros((h, w), np.float32)
        m[:, k * 16 : k * 16 + 12] = 1.0
        masks[f"p-{k}"] = [m]
    seg = sam.Segmentation(masks, frames, (w, h), (w, h), "cpu", "facebook/sam3", {}, [])
    sheet = sam.debug_sheet(seg, str(tmp_path / "s.png"), tiles=1, cols=1, tile_width=w)
    assert len({tuple(c) for c in sheet["colours"].values()}) == 25


def test_doctor_lists_sam3_with_its_gate_and_whether_it_is_downloaded(monkeypatch):
    from cutmaster_ai import doctor

    prof = profile("mps", 48, extras={"sam3": True})
    monkeypatch.setattr(model_fetch, "is_downloaded", lambda spec: spec.id == "sam3")
    report = model_advice.models_report(prof)
    row = next(c for c in report["choices"] if c["id"] == "sam3")
    assert row["gated"] is True and row["downloaded"] is True and row["choice_only"] is True
    assert row["installed"] is True and row["verdict"] == "ok" and row["licence"] == "SAM License"
    text = doctor.format_machine({"machine": prof.to_dict(), "models": report})
    line = next(x for x in text.splitlines() if "sam3" in x and "->" in x)
    assert "gated" in line and "hf auth login" in line and "weights downloaded" in line
    assert "not downloaded" not in line
    monkeypatch.setattr(model_fetch, "is_downloaded", lambda spec: False)
    text = doctor.format_machine(
        {"machine": prof.to_dict(), "models": model_advice.models_report(prof)}
    )
    assert "weights not downloaded" in text and "download: cutmaster-ai models fetch sam3" in text
    assert "segment -> sam2.1-small" in text  # the pick is still SAM 2.1, never SAM 3


def test_models_list_shows_gated_and_downloaded(monkeypatch):
    import io

    monkeypatch.setattr(model_fetch, "is_downloaded", lambda spec: spec.id == "sam3")
    out = io.StringIO()
    assert model_fetch.main(["list"], out=out, err=io.StringIO()) == 0
    line = next(x for x in out.getvalue().splitlines() if x.strip().startswith("sam3"))
    assert "gated" in line and "downloaded" in line and "not downloaded" not in line
    plain = next(x for x in out.getvalue().splitlines() if x.strip().startswith("sam2.1-small"))
    assert "gated" not in plain and "not downloaded" in plain


def test_is_downloaded_follows_the_required_files(monkeypatch):
    spec = model_register.get_model("sam3")
    monkeypatch.setattr(model_fetch, "missing_files", lambda s: [])
    assert model_fetch.is_downloaded(spec) is True
    monkeypatch.setattr(model_fetch, "missing_files", lambda s: ["model.safetensors"])
    assert model_fetch.is_downloaded(spec) is False


# ---------------------------------------------------------------------------
# Download completeness, scrubbing, wording
# ---------------------------------------------------------------------------


def _fake_hub(monkeypatch, present: set, calls: list):
    import sys
    import types

    hub = types.ModuleType("huggingface_hub")

    def snapshot_download(repo, **kw):
        calls.append(kw)
        return "/cache/snap"

    def try_to_load_from_cache(repo, name, **kw):
        return f"/cache/snap/{name}" if name in present else None

    hub.snapshot_download = snapshot_download
    hub.try_to_load_from_cache = try_to_load_from_cache
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)


def test_an_interrupted_fetch_is_not_taken_for_a_complete_one(monkeypatch):
    spec = model_register.get_model("sam3")
    every = set(spec.required_files)
    calls: list = []
    _fake_hub(monkeypatch, every - {"model.safetensors"}, calls)
    assert model_fetch.missing_files(spec) == ["model.safetensors"]
    assert sam3._cached() is False  # the same list decides the tool's own check
    result = model_fetch.fetch("sam3")
    assert result["already_downloaded"] is False
    assert [bool(c.get("local_files_only")) for c in calls] == [True, False]  # it downloaded
    calls.clear()
    _fake_hub(monkeypatch, every, calls)
    assert model_fetch.missing_files(spec) == [] and sam3._cached() is True
    assert model_fetch.fetch("sam3")["already_downloaded"] is True
    assert [bool(c.get("local_files_only")) for c in calls] == [True]  # nothing downloaded


def test_fetch_does_not_say_verified_for_a_hugging_face_model(monkeypatch):
    import io

    calls: list = []
    _fake_hub(monkeypatch, set(model_register.get_model("sam3").required_files), calls)
    out, err = io.StringIO(), io.StringIO()
    assert model_fetch.main(["fetch", "sam3"], out=out, err=err) == 0
    assert "already downloaded" in out.getvalue() and "verified" not in out.getvalue()


def test_the_scrub_matches_token_shaped_strings_only():
    token = "hf_" + "A1b2C3d4E5" * 3 + "xy"
    assert "hf_[removed]" in model_fetch.scrub_secrets(f"token {token} failed")
    text = "huggingface_hub.hf_hub_download and hf_transfer and hf_xet failed"
    assert model_fetch.scrub_secrets(text) == text  # names that start with hf_ stay readable


def test_the_hub_floor_is_raised_for_the_extra():
    reqs = {dist: floor for _m, dist, floor in machine.EXTRA_REQUIREMENTS["sam3"]}
    assert reqs["huggingface-hub"] == "2.4"
    with open(ROOT / "pyproject.toml", "rb") as fh:
        extras = tomllib.load(fh)["project"]["optional-dependencies"]
    assert "huggingface-hub>=2.4" in extras["sam3"]


# ---------------------------------------------------------------------------
# Debug sheet labels
# ---------------------------------------------------------------------------


@needs_ffmpeg
def test_debug_sheet_labels_each_id_in_its_tint(tmp_path):
    h, w = 96, 128
    mask = np.zeros((h, w), np.float32)
    mask[20:60, 30:70] = 1.0
    frames = [np.full((h, w, 3), 40, np.uint8) for _ in range(2)]
    seg = sam.Segmentation(
        masks={"people-3": [mask, mask]},
        frames=frames,
        size=(w, h),
        source_size=(w, h),
        device="cpu",
        model="facebook/sam3",
        seconds={},
        notes=[],
    )
    plain = sam.debug_sheet(seg, str(tmp_path / "a.png"), tiles=2, cols=2, tile_width=128)
    labelled = sam.debug_sheet(
        seg,
        str(tmp_path / "b.png"),
        tiles=2,
        cols=2,
        tile_width=128,
        labels={"people-3": "people-3 #7"},
    )
    assert plain["path"] != labelled["path"] and Path(labelled["path"]).stat().st_size > 0
    assert Path(plain["path"]).read_bytes() != Path(labelled["path"]).read_bytes()


# ---------------------------------------------------------------------------
# The real model (gated: CUTMASTER_REAL_MODELS=1 and the weights cached; never downloads)
# ---------------------------------------------------------------------------

real = pytest.mark.skipif(
    os.environ.get("CUTMASTER_REAL_MODELS") != "1", reason="set CUTMASTER_REAL_MODELS=1"
)


@real
@needs_ffmpeg
def test_real_sam3_tracks_people_with_no_network_and_no_kernel_download(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    media = os.environ.get("CUTMASTER_TEST_MEDIA")
    if not media or not Path(media).is_file():
        pytest.skip(
            "CUTMASTER_TEST_MEDIA must name a clip with two or more people (not in the repo)"
        )
    if not sam3.sam3_status()["cached"]:
        pytest.skip("the SAM 3 weights are not cached; run `cutmaster-ai models fetch sam3`")

    attempts: list[str] = []  # every network or Hub call tried, even one that something swallows

    def blocked(name):
        def refuse(*a, **k):
            attempts.append(name)
            raise RuntimeError(f"a network call ({name}) was made during SAM 3 inference")

        return refuse

    import huggingface_hub
    import huggingface_hub.file_download as fd
    import transformers.integrations.hub_kernels as hk
    import transformers.models.sam3_video.modeling_sam3_video as video

    for target, name in (
        (socket.socket, "connect"),
        (socket, "getaddrinfo"),
        (hk, "get_kernel"),
        (video, "get_kernel"),  # the name modeling_sam3_video imported
        (huggingface_hub, "hf_hub_download"),
        (huggingface_hub, "snapshot_download"),
        (fd, "http_get"),
        (fd, "get_hf_file_metadata"),
    ):
        if hasattr(target, name):
            monkeypatch.setattr(target, name, blocked(name))
    monkeypatch.setattr(sam3, "_no_hub_kernel", blocked("stand-in refused get_kernel"))
    run = sam3.segment_video_sam3(
        media,
        int(os.environ.get("CUTMASTER_TEST_FIRST_FRAME", "0")),
        30,
        [("people", "person")],
        [],
        matches="all",
    )
    seg = run.segmentation
    assert attempts == []  # not one call was attempted, whatever caught it
    assert isinstance(video.cv_utils_kernel, sam3._CvUtils)  # ran on the stand-in
    assert run.postprocess == "cutmaster-stand-in"
    assert not any("failed" in n for n in seg.notes), seg.notes  # no retry hid a fault
    assert len(run.tracks) >= 2 and run.dtype == (
        "bf16" if seg.device in ("mps", "cuda") else "fp32"
    )
    for name, masks in seg.masks.items():
        track = run.tracks[name]
        present = [i for i in track.logits if (masks[i] > 0.5).any()]
        assert len(present) >= 0.8 * len(track.logits), name
    if sam.pick_device("auto") == "mps":
        assert seg.device == "mps"


@real
@needs_ffmpeg
def test_real_sam3_box_object_runs_on_the_tracker_after_the_text_model_is_freed(monkeypatch):
    pytest.importorskip("torch")
    media = os.environ.get("CUTMASTER_TEST_MEDIA")
    if not media or not Path(media).is_file():
        pytest.skip("CUTMASTER_TEST_MEDIA must name a clip (not in the repo)")
    if not sam3.sam3_status()["cached"]:
        pytest.skip("the SAM 3 weights are not cached")
    first = int(os.environ.get("CUTMASTER_TEST_FIRST_FRAME", "0"))
    info = sam.probe_video(media)
    box = ObjectBox = sam.ObjectPrompt(
        "thing", 0, [(info["width"] * 0.5, info["height"] * 0.5, 1)], None
    )
    run = sam3.segment_video_sam3(
        media, first, 6, [("people", "person")], [ObjectBox], matches="best", max_dimension=720
    )
    assert box.name in run.segmentation.masks and len(run.segmentation.masks["thing"]) == 6
    assert run.segmentation.masks["thing"][0].shape == run.segmentation.size[::-1]
    assert not any("failed" in n for n in run.segmentation.notes), run.segmentation.notes
