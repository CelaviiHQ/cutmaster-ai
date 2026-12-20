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


def _mac(ram, device="mps", **kw):
    """A machine (an Apple silicon Mac unless ``os`` says otherwise)."""
    from cutmaster_ai.utils.machine import MachineProfile

    kw.setdefault("os", "macos")
    kw.setdefault("arch", "arm64" if kw["os"] == "macos" else "x86_64")
    kw.setdefault("chip", "Apple M4 Pro" if kw["os"] == "macos" else "Test CPU")
    return MachineProfile(device=device, ram_total_gb=ram, **kw)


class FakeBiRefNet:
    """Stands in for Predictor: a soft-edged box on the left half, 8 px wider on every frame."""

    instances: list = []
    mode = "box"

    def __init__(self, model, device="auto"):
        self.model, self.seen, self.closed, self.batches = model, 0, False, []
        self.notes: list[str] = []
        self.info = birefnet.model_info(model)
        FakeBiRefNet.instances.append(self)

    device, dtype, runtime = "mps", "float16", "torch"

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
    monkeypatch.setattr(
        birefnet,
        "load_predictor",
        lambda model, device="auto", profile=None: FakeBiRefNet(model, device),
    )
    # an Apple silicon Mac with both routes installed, whatever machine the suite runs on
    monkeypatch.setattr(birefnet, "_have", lambda module: True)
    monkeypatch.setattr(birefnet, "_profile", lambda: _mac(48))
    monkeypatch.setattr(birefnet, "weights_downloaded", lambda route: True)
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


def test_models_are_pinned_with_a_known_licence_and_a_register_row():
    for name in ("lite", "birefnet", "lite-onnx", "birefnet-onnx"):
        info = birefnet.model_info(name)
        assert info["licence"] == "MIT" and birefnet.licence_note(name) is None
        assert re.fullmatch(r"[0-9a-f]{40}", info["revision"]), "the revision is pinned"
        if info["runtime"] == "torch":
            assert info["repo"].startswith("ZhengPeng7/") and info["file"] == "model.safetensors"
            assert re.fullmatch(r"[0-9a-f]{64}", info["sha256"]), (
                "the weights are pinned by SHA-256"
            )
        else:
            assert info["repo"].startswith("onnx-community/") and info["file"].endswith(".onnx")
    assert birefnet.model_info("")["name"] == birefnet.model_info("auto")["name"] == "lite"
    assert birefnet.model_info("birefnet")["backbone"] == "swin_v1_l"
    custom = birefnet.model_info("someone/birefnet-onnx")
    assert custom["revision"] is None and custom["id"] is None and "model card" in custom["licence"]
    assert "check its licence" in birefnet.licence_note("someone/birefnet-onnx")
    with pytest.raises(InvalidAddress, match="Hugging Face id"):
        birefnet.model_info("huge")
    with pytest.raises(InvalidAddress, match="string"):
        birefnet.model_info(5)


def test_no_code_from_a_model_repository_is_loaded():
    for path in (Path(birefnet.__file__), Path(birefnet.__file__).with_name("birefnet_model.py")):
        src = path.read_text()
        assert not re.search(r"trust_remote_code\s*=\s*True", src)
        assert "from_pretrained" not in src.replace("``from_pretrained``", "")
        assert not re.search(r"^\s*(import|from)\s+(transformers|timm|kornia|einops)\b", src, re.M)


def test_without_the_extra_the_error_names_it(seg_shot, monkeypatch):
    monkeypatch.setattr(
        birefnet,
        "cutout_status",
        lambda: {
            "available": False,
            "routes": {"torch": False, "onnx": False},
            "missing": ["onnxruntime", "torch"],
            "routes_missing": {"torch": ["torch"], "onnx": ["onnxruntime"]},
        },
    )
    before = len(jobs.list_jobs())
    with pytest.raises(birefnet.CutoutUnavailable, match="onnxruntime") as err:
        matting.cutout_subject(source="item-plate")
    assert "cutmaster-ai[cutout]" in err.value.remediation
    assert len(jobs.list_jobs()) == before


@pytest.fixture(autouse=True)
def never_download(monkeypatch, request):
    """A tool call never touches the network: ``hf_hub_download`` may only be asked to look at the cache
    (``local_files_only=True``); an attempt to download fails the test at its end."""
    if "real_models" in request.keywords:  # the gated tests fetch the real weights on purpose
        yield
        return
    huggingface_hub = pytest.importorskip("huggingface_hub")
    tried = []

    def cache_only(*args, **kwargs):
        if kwargs.get("local_files_only") is not True:
            tried.append((args, kwargs))
        raise FileNotFoundError("not in the cache (the offline suite has none)")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", cache_only)
    yield
    assert not tried, f"the offline suite tried to download a model: {tried}"


def test_a_missing_model_is_refused_with_the_fetch_command_of_the_route_that_was_chosen(
    machine_with,
):
    """No weights in the cache: each route names its own ``models fetch`` id; nothing is downloaded,
    and the default route does not fall back to a twin that is not downloaded either."""
    pytest.importorskip("onnxruntime")
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    pytest.importorskip("safetensors")
    machine_with("mps")
    for model, device, fetch_id, runtime in (
        ("auto", "auto", "birefnet-lite", "torch"),
        ("lite", "auto", "birefnet-lite", "torch"),
        ("birefnet", "auto", "birefnet", "torch"),
        ("lite-onnx", "auto", "birefnet-lite-onnx", "onnxruntime"),
        ("birefnet-onnx", "auto", "birefnet-onnx", "onnxruntime"),
        ("auto", "cpu", "birefnet-lite-onnx", "onnxruntime"),
    ):
        with pytest.raises(birefnet.CutoutNotDownloaded) as err:
            birefnet.load_predictor(model, device)
        text = str(err.value)
        assert f"`cutmaster-ai models fetch {fetch_id}`" in text, (model, device, text)
        assert "a run never downloads" in text and "first use downloads" not in text
        assert fetch_id in err.value.remediation and err.value.code == "CUTOUT_UNAVAILABLE"
        route = birefnet.pick_route(model, device)
        assert route.runtime == runtime


def test_a_hugging_face_id_that_is_not_cached_is_refused_without_a_register_command(machine_with):
    pytest.importorskip("onnxruntime")
    machine_with("mps")
    with pytest.raises(
        birefnet.CutoutNotDownloaded, match=r"someone/x-onnx.*hf download someone/x-onnx"
    ):
        birefnet.load_predictor("someone/x-onnx")


def test_the_weights_are_looked_up_in_the_cache_only(monkeypatch):
    pytest.importorskip("onnxruntime")
    huggingface_hub = pytest.importorskip("huggingface_hub")
    asked = []

    def cache_only(repo, filename, **kwargs):
        asked.append((repo, filename, kwargs.get("revision"), kwargs.get("local_files_only")))
        raise FileNotFoundError("not in the cache")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", cache_only)
    with pytest.raises(birefnet.CutoutNotDownloaded):
        birefnet.Predictor("birefnet")  # a torch name takes its ONNX twin
    assert asked == [
        (
            "onnx-community/BiRefNet-ONNX",
            "onnx/model.onnx",
            birefnet.MODELS["birefnet-onnx"]["revision"],
            True,
        )
    ]


def test_the_cache_check_reads_the_disk_and_follows_the_register(
    monkeypatch, tmp_path, machine_with
):
    from cutmaster_ai.utils import model_fetch

    machine_with("mps")
    monkeypatch.setenv("CUTMASTER_MODEL_CACHE", str(tmp_path / "empty"))
    assert birefnet.weights_downloaded(birefnet.pick_route("auto")) is False
    assert birefnet.weights_downloaded(birefnet.pick_route("someone/x-onnx")) is False
    monkeypatch.setattr(model_fetch, "is_downloaded", lambda spec: True)
    assert birefnet.weights_downloaded(birefnet.pick_route("auto")) is True
    birefnet.require_weights(birefnet.pick_route("auto"))  # present: no refusal


def test_a_start_is_refused_before_a_job_when_the_weights_are_missing(
    seg_shot, fake_cutout, monkeypatch
):
    monkeypatch.setattr(birefnet, "weights_downloaded", lambda route: False)
    before = len(jobs.list_jobs())
    with pytest.raises(birefnet.CutoutNotDownloaded, match="models fetch birefnet-lite`"):
        run_cutout(seg_shot)
    with pytest.raises(birefnet.CutoutNotDownloaded, match="models fetch birefnet`"):
        run_cutout(seg_shot, model="birefnet")
    assert len(jobs.list_jobs()) == before and fake_cutout.instances == []
    # a machine whose cache cannot be read is not refused (None = cannot tell)
    monkeypatch.setattr(birefnet, "weights_downloaded", lambda route: None)
    assert wait_for(run_cutout(seg_shot)["job_id"])["state"] == "done"


def test_the_register_rows_fetch_only_the_files_the_loader_reads():
    from cutmaster_ai.utils import model_fetch, model_register

    for model_id in ("birefnet-lite", "birefnet"):
        row = model_register.get_model(model_id)
        assert row.required_files == ("model.safetensors",) and "*.py" in row.ignore_patterns
    for model_id in ("birefnet-lite-onnx", "birefnet-onnx"):
        row = model_register.get_model(model_id)
        assert row.required_files == ("onnx/model.onnx",)
        assert "onnx/model_fp16.onnx" in row.ignore_patterns
    assert model_fetch.fetch_command("birefnet-lite") == "cutmaster-ai models fetch birefnet-lite"
    fetchable = model_fetch.fetchable()
    assert all(model_register.get_model(m["id"]) in fetchable for m in birefnet.MODELS.values())


def test_the_session_runs_without_the_arena_pattern_planning_or_graph_rewrites():
    ort = pytest.importorskip("onnxruntime")
    opts = birefnet._session_options(ort)
    assert opts.enable_cpu_mem_arena is False and opts.enable_mem_pattern is False
    assert opts.graph_optimization_level == ort.GraphOptimizationLevel.ORT_DISABLE_ALL


# ---------------------------------------------------------------------------
# The route
# ---------------------------------------------------------------------------


@pytest.fixture
def machine_with(monkeypatch):
    """Fake what is installed and what accelerator the machine has: ``machine_with(device, *missing)``."""

    def make(device, *missing):
        monkeypatch.setattr(birefnet, "_have", lambda module: module not in missing)
        monkeypatch.setattr(
            birefnet,
            "_profile",
            lambda: _mac(48, device=device, gpu_memory_gb=24 if device == "cuda" else None),
        )

    return make


@pytest.mark.parametrize(
    "device, missing, model, asked, expect",
    [
        # the GPU routes: PyTorch in half precision
        ("mps", (), "auto", "auto", ("lite", "torch", "mps", "float16")),
        ("mps", (), "birefnet", "auto", ("birefnet", "torch", "mps", "float16")),
        ("cuda", (), "lite", "auto", ("lite", "torch", "cuda", "float16")),
        ("mps", (), "", "mps", ("lite", "torch", "mps", "float16")),
        # the CPU: ONNX when it is there (twice as fast as torch on the CPU), else torch fp32
        ("cpu", (), "auto", "auto", ("lite-onnx", "onnxruntime", "cpu", "float32")),
        ("cpu", (), "birefnet", "auto", ("birefnet-onnx", "onnxruntime", "cpu", "float32")),
        ("cpu", ("onnxruntime",), "auto", "auto", ("lite", "torch", "cpu", "float32")),
        # device="cpu" forces the CPU even on a GPU machine
        ("mps", (), "auto", "cpu", ("lite-onnx", "onnxruntime", "cpu", "float32")),
        ("mps", ("onnxruntime",), "birefnet", "cpu", ("birefnet", "torch", "cpu", "float32")),
        # ONNX names and a Hub id always take the ONNX route
        ("mps", (), "lite-onnx", "auto", ("lite-onnx", "onnxruntime", "cpu", "float32")),
        ("mps", (), "birefnet-onnx", "cpu", ("birefnet-onnx", "onnxruntime", "cpu", "float32")),
        ("mps", (), "someone/x-onnx", "auto", ("someone/x-onnx", "onnxruntime", "cpu", "float32")),
        # torch missing on a GPU machine: ONNX on the CPU, with a note
        ("mps", ("torch",), "auto", "auto", ("lite-onnx", "onnxruntime", "cpu", "float32")),
    ],
)
def test_pick_route(machine_with, device, missing, model, asked, expect):
    machine_with(device, *missing)
    route = birefnet.pick_route(model, asked)
    assert (route.key, route.runtime, route.device, route.dtype) == expect
    assert route.gpu is (route.runtime == "torch" and route.device != "cpu")
    assert route.cap_key == ("torch-gpu" if route.gpu else "cpu")


def test_a_gpu_route_that_lost_torch_says_so_and_a_named_gpu_is_not_given_up(machine_with):
    machine_with("mps", "torch")
    route = birefnet.pick_route("auto")
    assert route.runtime == "onnxruntime" and "PyTorch route is not installed" in route.notes[0]
    assert "10.4 GB" in route.notes[0]
    with pytest.raises(birefnet.CutoutUnavailable, match="device='mps'.*torch"):
        birefnet.pick_route("auto", "mps")
    machine_with("cpu", "onnxruntime")
    assert "twice as slow" in birefnet.pick_route("auto").notes[0]


def test_pick_route_refuses_what_cannot_run(machine_with):
    machine_with("mps")
    with pytest.raises(InvalidAddress, match="device must be one of"):
        birefnet.pick_route("auto", "tpu")
    with pytest.raises(InvalidAddress, match="ONNX Runtime on the CPU only"):
        birefnet.pick_route("birefnet-onnx", "cuda")
    with pytest.raises(InvalidAddress, match="asked for.*accelerator is 'mps'"):
        birefnet.pick_route("auto", "cuda")  # an NVIDIA card on an Apple silicon Mac
    machine_with("mps", "torch", "onnxruntime")
    with pytest.raises(birefnet.CutoutUnavailable, match="torch"):
        birefnet.pick_route("auto")
    machine_with("cpu", "onnxruntime")
    with pytest.raises(birefnet.CutoutUnavailable, match="onnxruntime"):
        birefnet.pick_route("lite-onnx")


def test_status_reports_the_two_routes_apart(machine_with):
    machine_with("mps")
    assert birefnet.cutout_status() == {
        "available": True,
        "routes": {"torch": True, "onnx": True},
        "missing": [],
        "routes_missing": {"torch": [], "onnx": []},
    }
    machine_with("mps", "torch", "safetensors")
    status = birefnet.cutout_status()
    assert status["available"] and status["routes"] == {"torch": False, "onnx": True}
    assert status["routes_missing"]["torch"] == ["torch", "safetensors"] and status["missing"] == []
    machine_with("mps", "torch", "onnxruntime")
    status = birefnet.cutout_status()
    assert not status["available"] and status["missing"] == ["onnxruntime", "torch"]


def test_the_status_function_only_looks_up_the_modules_it_names():
    looked = []
    import importlib.util as iu

    real = iu.find_spec
    try:
        iu.find_spec = lambda name, *a: looked.append(name)
        birefnet.cutout_status()
    finally:
        iu.find_spec = real
    assert set(looked) == set(birefnet.TORCH_ROUTE_MODULES) | {"onnxruntime"}


@pytest.mark.parametrize(
    "device, ram, vram",
    [
        ("mps", 8, None),
        ("mps", 16, None),
        ("mps", 64, None),
        ("cpu", 16, None),
        ("cpu", 32, None),
        ("cuda", 32, 24),
        ("cuda", 16, 10),
        ("cuda", 64, 6),
        ("cuda", 32, 4),
        ("cuda", 32, 2),  # a card too small for the model: the CPU route, as the doctor says
        ("cuda", 8, 1),
    ],
)
def test_the_route_is_the_model_the_doctor_recommends(machine_with, monkeypatch, device, ram, vram):
    from cutmaster_ai.utils import model_advice

    machine_with(device)
    box = _mac(ram, device=device, gpu_memory_gb=vram, os="linux" if device != "mps" else "macos")
    box.gpu_name = "NVIDIA Test" if vram else None
    route = birefnet.pick_route("auto", profile=box)
    rec = model_advice.recommend(box, "cutout")
    if rec["use"] is None:  # nothing fits: the doctor says avoid, the run still has a route
        assert rec["verdict"] == "avoid"
        return
    assert rec["use"] == birefnet.model_info(route.key)["id"], (device, ram, vram, rec["use"])
    assert (route.runtime == "torch") == (rec["use"] in ("birefnet-lite", "birefnet"))


def test_a_machine_nothing_fits_still_gets_a_route_and_the_doctor_says_avoid(machine_with):
    from cutmaster_ai.utils import model_advice

    machine_with("cpu")
    tiny = _mac(8, device="cpu", os="linux")
    assert birefnet.pick_route("auto", profile=tiny).key == "lite-onnx"
    rec = model_advice.recommend(tiny, "cutout")
    assert rec["use"] is None and rec["verdict"] == "avoid"  # and memory() warns when it is run


def test_a_small_card_is_left_for_the_cpu_unless_it_is_named(machine_with):
    machine_with("cuda")
    small = _mac(32, device="cuda", gpu_memory_gb=2, os="linux")
    assert birefnet.pick_route("auto", profile=small).key == "lite-onnx"
    named = birefnet.pick_route("auto", "cuda", profile=small)
    assert (named.key, named.runtime, named.device) == ("lite", "torch", "cuda")
    assert birefnet.pick_route(
        "birefnet", profile=_mac(32, device="cuda", gpu_memory_gb=4)
    ).key == ("birefnet-onnx")  # the full model needs 6 GB of video memory, the lite one 4


def test_the_torch_cpu_route_quotes_its_own_peak_and_warns_from_it(machine_with):
    machine_with("cpu", "onnxruntime")
    route = birefnet.pick_route("auto")
    assert (route.runtime, route.device) == ("torch", "cpu")
    box = _mac(8, device="cpu", os="linux")
    mem = birefnet.memory("auto", profile=box)
    assert mem["peak_gb"] == 5.9 and "5.9 GB" in mem["warning"] and "8 GB" in mem["warning"]
    assert birefnet.memory("birefnet", profile=_mac(32, device="cpu"))["peak_gb"] == 9.0
    assert birefnet.memory("auto", profile=_mac(16, device="cpu"))["warning"] is None
    assert birefnet.estimate("auto", 10, profile=box)["seconds_per_frame"] == 5.25


@pytest.mark.parametrize(
    "device, ram, vram",
    [
        ("mps", 8, None),
        ("mps", 16, None),
        ("cpu", 8, None),
        ("cpu", 11, None),
        ("cpu", 16, None),
        ("cuda", 32, 24),
        ("cuda", 32, 2),
        ("cuda", 8, 1),
    ],
)
def test_the_run_refuses_where_the_doctor_says_none_and_only_there(machine_with, device, ram, vram):
    from cutmaster_ai.utils import model_advice

    machine_with(device)
    box = _mac(ram, device=device, gpu_memory_gb=vram, os="linux" if device != "mps" else "macos")
    rec = model_advice.recommend(box, "cutout")
    route = birefnet.pick_route("auto", profile=box)
    if rec["use"] is None:
        with pytest.raises(
            birefnet.CutoutUnavailable, match=rf"{vram or ram} GB.*cutmaster_segment_object"
        ):
            birefnet.refuse_if_unfit(route, box)
    else:
        birefnet.refuse_if_unfit(route, box)  # comfortable, or allowed with a warning


def test_a_cpu_only_8gb_machine_is_refused_with_the_reason_at_start(
    seg_shot, fake_cutout, monkeypatch
):
    monkeypatch.setattr(birefnet, "_profile", lambda: _mac(8, device="cpu", os="linux"))
    before = len(jobs.list_jobs())
    with pytest.raises(birefnet.CutoutUnavailable) as err:
        run_cutout(seg_shot)
    text = str(err.value)
    assert "BiRefNet lite (ONNX) peaks at about 10.4 GB" in text and "8 GB" in text
    assert "cutmaster_segment_object" in text and "memory" in err.value.remediation
    assert len(jobs.list_jobs()) == before and fake_cutout.instances == []
    # the same machine with 16 GB runs; so does an 8 GB Mac, through the GPU, with a warning
    monkeypatch.setattr(birefnet, "_profile", lambda: _mac(16, device="cpu", os="linux"))
    assert wait_for(run_cutout(seg_shot)["job_id"])["state"] == "done"
    monkeypatch.setattr(birefnet, "_profile", lambda: _mac(8))
    started = run_cutout(seg_shot)
    assert started["memory"]["warning"] and wait_for(started["job_id"])["state"] == "done"
    # a machine that will not say how much memory it has is not judged; the torch CPU fallback is not either
    monkeypatch.setattr(birefnet, "_profile", lambda: _mac(0, device="cpu", os="linux"))
    assert wait_for(run_cutout(seg_shot)["job_id"])["state"] == "done"
    torch_cpu = birefnet.Route("lite", "torch", "cpu", "float32")
    birefnet.refuse_if_unfit(torch_cpu, _mac(4, device="cpu", os="linux"))


def test_the_licence_notices_of_the_vendored_code_are_in_full():
    root = Path(birefnet.__file__).parents[3]
    for path in (
        Path(birefnet.__file__).with_name("birefnet_model.py"),
        root / "docs/THIRD_PARTY.md",
    ):
        text = path.read_text()
        for copyright_line in (
            "Copyright (c) 2024 ZhengPeng",
            "Copyright (c) Microsoft Corporation",
        ):
            assert copyright_line in text, (path.name, copyright_line)
        assert text.count("Permission is hereby granted, free of charge") >= 2
        assert text.count("THE SOFTWARE IS PROVIDED") >= 2 and "IN NO EVENT SHALL THE" in text


# ---------------------------------------------------------------------------
# The matte writer streams (shared with the SAM and depth tools)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["prores4444", "gray"])
@pytest.mark.parametrize("bits", [8, 16])
def test_the_writer_streams_frames_to_ffmpeg_with_no_raw_file_on_disk(out_root, fmt, bits):
    from cutmaster_ai.utils import matte

    seen = []

    def frames():
        for i in range(6):
            if i == 3:  # mid-stream: the scratch folder exists, and holds no raw file
                work = [p for p in out_root.iterdir() if p.name.startswith(".matte-")]
                seen.append([f.name for w in work for f in w.iterdir()])
            yield np.full((48, 64), i / 6, np.float32)

    res = matte.write_matte(frames(), out_root / f"s-{fmt}-{bits}.mov", fps=24, fmt=fmt, bits=bits)
    assert res["frames"] == 6 and res["verified"] and (res["width"], res["height"]) == (64, 48)
    assert seen and all("matte.gray" not in names for names in seen)
    assert sorted(p.name for p in out_root.iterdir()) == [f"s-{fmt}-{bits}.mov"]
    alpha = decode_gray(res["path"], "alpha" if fmt == "prores4444" else "gray")
    assert alpha.shape == (6, 48, 64) and alpha[0].max() < 8 and alpha[5].min() > 200


def test_a_producer_that_fails_mid_stream_stops_the_encoder_and_leaves_nothing(out_root):
    from cutmaster_ai.utils import matte

    def frames():
        for _ in range(3):
            yield np.zeros((48, 64), np.uint8)
        raise InvalidAddress("the cutout fell back to the cpu: simulated")

    with pytest.raises(InvalidAddress, match="simulated"):
        matte.write_matte(frames(), out_root / "failed.mov", fps=24)
    assert list(out_root.iterdir()) == []
    ps = subprocess.run(["ps", "-Ao", "command"], capture_output=True, text=True).stdout
    assert str(out_root) not in ps  # no ffmpeg of this test is still running


def test_a_frame_of_another_size_mid_stream_is_refused_and_cleaned_up(out_root):
    from cutmaster_ai.utils import matte

    frames = [np.zeros((48, 64), np.uint8)] * 2 + [np.zeros((40, 64), np.uint8)]
    with pytest.raises(InvalidAddress, match="every matte frame must be one size"):
        matte.write_matte(frames, out_root / "odd.mov", fps=24)
    assert list(out_root.iterdir()) == []


# ---------------------------------------------------------------------------
# The torch predictor: load-time probe, mid-run fallback, no network
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_torch_model(monkeypatch, tmp_path):
    """TorchPredictor over a stand-in network: no weights, no download, the probe and the GPU faked.

    ``Tiny.onnx_on`` says whether onnxruntime counts as installed (``Predictor`` is a stand-in that
    records what it was asked for); ``Tiny.fail_off_cpu`` makes the network raise off the CPU after
    ``Tiny.fail_after`` frames, ``Tiny.nan_off_cpu`` makes it return NaN there.
    """
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    pytest.importorskip("safetensors")
    import weakref

    from cutmaster_ai.utils import birefnet_model

    huggingface_hub = pytest.importorskip("huggingface_hub")
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"not read")
    asked = []

    def fake_download(repo, filename, **kwargs):
        asked.append((repo, filename, kwargs.get("revision")))
        return str(weights)

    class Tiny(torch.nn.Module):
        where = "cpu"
        fail_off_cpu = False
        nan_off_cpu = False
        fail_after = 0
        calls = 0
        cpu_calls = 0
        onnx_on = False
        refs: list = []
        alive_when_cpu_built: list = []
        onnx_built: list = []
        cache_emptied: list = []

        def forward(self, x):
            Tiny.calls += 1
            if self.where == "cpu":
                Tiny.cpu_calls += 1
            off = self.where != "cpu" and Tiny.calls > Tiny.fail_after
            if off and Tiny.fail_off_cpu:
                raise RuntimeError("MPS backend out of memory")
            if off and Tiny.nan_off_cpu:
                return torch.full((x.shape[0], 1, 8, 8), float("nan"))
            return torch.zeros(x.shape[0], 1, 8, 8)  # logit 0: a sigmoid of 0.5

    class OnnxStandIn:
        runtime, device, dtype = "onnxruntime", "cpu", "float32"

        def __init__(self, key):
            self.info, self.notes, self.closed = birefnet.model_info(key), [], False
            Tiny.onnx_built.append(key)

        def predict(self, frames):
            return [np.full((8, 8), 77, np.uint8) for _ in frames]

        def close(self):
            self.closed = True

    def fake_load(model, state, device, dtype):
        if str(device) == "cpu":  # the first model, if any, must be gone before a CPU copy is built
            Tiny.alive_when_cpu_built.append(
                [r() is not None for r in Tiny.refs if r() is not model]
            )
        Tiny.refs.append(weakref.ref(model))
        model.where = str(device)
        return model

    Tiny.refs, Tiny.alive_when_cpu_built, Tiny.onnx_built, Tiny.cache_emptied = [], [], [], []
    Tiny.where, Tiny.fail_off_cpu, Tiny.nan_off_cpu, Tiny.fail_after, Tiny.calls = (
        "cpu",
        False,
        False,
        0,
        0,
    )
    Tiny.cpu_calls = 0
    Tiny.onnx_on = False
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    monkeypatch.setattr(birefnet, "_verify_sha256", lambda path, expected: None)
    monkeypatch.setattr("safetensors.torch.load_file", lambda path: {})
    monkeypatch.setattr(birefnet_model, "build", lambda backbone: Tiny())
    monkeypatch.setattr(birefnet_model, "load_weights", fake_load)
    monkeypatch.setattr(birefnet_model, "deform_conv_probe", lambda device, dtype: None)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: Tiny.cache_emptied.append("mps"))
    monkeypatch.setattr(birefnet, "_profile", lambda: _mac(48))
    monkeypatch.setattr(birefnet, "_onnx_available", lambda: Tiny.onnx_on)
    monkeypatch.setattr(birefnet, "Predictor", OnnxStandIn)
    # the stand-in "mps" is a CPU tensor: moving to it must not fail on a Mac-less runner
    real_to = torch.Tensor.to
    monkeypatch.setattr(
        torch.Tensor,
        "to",
        lambda self, *a, **kw: real_to(self, **{k: v for k, v in kw.items() if k != "device"}),
    )
    Tiny.asked, Tiny.module = asked, birefnet_model
    return Tiny


def test_the_torch_predictor_downloads_the_pinned_revision_and_runs_the_device(fake_torch_model):
    pred = birefnet.TorchPredictor("lite", "auto")
    assert fake_torch_model.asked == [
        ("ZhengPeng7/BiRefNet_lite", "model.safetensors", birefnet.MODELS["lite"]["revision"])
    ]
    assert (pred.device, pred.dtype, pred.runtime, pred.notes) == ("mps", "float16", "torch", [])
    (mask,) = pred.predict([np.zeros((20, 30, 3), np.uint8)])
    assert mask.shape == (8, 8) and mask.dtype == np.uint8 and set(mask.ravel()) == {128}
    pred.close()
    assert pred.model is None and fake_torch_model.cache_emptied == ["mps"]


def test_a_device_without_the_deformable_kernel_runs_on_the_cpu_with_a_note(
    fake_torch_model, monkeypatch
):
    def no_kernel(device, dtype):
        raise NotImplementedError("deform_conv2d is not implemented for the MPS device")

    monkeypatch.setattr(fake_torch_model.module, "deform_conv_probe", no_kernel)
    pred = birefnet.TorchPredictor("lite", "auto")  # no onnxruntime here: PyTorch on the CPU
    assert (pred.device, pred.dtype, pred.runtime) == ("cpu", "float32", "torch")
    assert (
        "no deformable convolution for mps" in pred.notes[0]
        and "NotImplementedError" in pred.notes[0]
    )
    assert pred.model.where == "cpu"
    # with onnxruntime installed the CPU run is the ONNX twin, and info says so
    fake_torch_model.onnx_on = True
    pred = birefnet.TorchPredictor("lite", "auto")
    assert (pred.device, pred.dtype, pred.runtime) == ("cpu", "float32", "onnxruntime")
    assert pred.model is None and pred.info["name"] == "lite-onnx"
    assert fake_torch_model.onnx_built == ["lite-onnx"]
    assert set(pred.predict([np.zeros((8, 8, 3), np.uint8)])[0].ravel()) == {77}
    pred.close()
    assert pred._fallback.closed


def test_a_device_torch_cannot_use_falls_back_when_auto_and_raises_when_named(
    fake_torch_model, monkeypatch
):
    import torch

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    pred = birefnet.TorchPredictor("lite", "auto")
    assert pred.device == "cpu" and "mps is not available" in pred.notes[0]
    with pytest.raises(birefnet.CutoutUnavailable, match="cannot use it"):
        birefnet.TorchPredictor("lite", "mps")


def test_a_failure_on_the_device_mid_range_is_repeated_on_the_cpu_and_noted(fake_torch_model):
    pred = birefnet.TorchPredictor("lite", "auto")
    assert pred.device == "mps"
    fake_torch_model.fail_off_cpu = True
    masks = pred.predict([np.zeros((8, 8, 3), np.uint8)] * 2)
    assert len(masks) == 2 and pred.device == "cpu" and pred.dtype == "float32"
    assert pred.runtime == "torch" and pred.model.where == "cpu"
    assert "mps failed on a frame" in pred.notes[0] and "rest of the range" in pred.notes[0]
    assert "through PyTorch" in pred.notes[0]
    assert len(pred.predict([np.zeros((8, 8, 3), np.uint8)])) == 1  # stays on the CPU
    assert len(pred.notes) == 1
    # the accelerator's memory was released at the fallback, and the failed model was gone before
    # the CPU copy was built (the exception's traceback must not keep it alive)
    assert fake_torch_model.cache_emptied == ["mps"]
    assert fake_torch_model.alive_when_cpu_built == [[False]]
    pred.close()
    assert fake_torch_model.cache_emptied == ["mps", "mps"]  # close empties the accelerator again


def test_a_failure_mid_range_prefers_the_onnx_twin_when_it_is_installed(fake_torch_model):
    fake_torch_model.onnx_on = True
    pred = birefnet.TorchPredictor("lite", "auto")
    fake_torch_model.fail_off_cpu = True
    masks = pred.predict([np.zeros((8, 8, 3), np.uint8)] * 2)
    assert [set(m.ravel()) for m in masks] == [{77}, {77}]
    assert (pred.device, pred.dtype, pred.runtime) == ("cpu", "float32", "onnxruntime")
    assert pred.info["name"] == "lite-onnx" and "through ONNX Runtime" in pred.notes[0]
    assert fake_torch_model.onnx_built == ["lite-onnx"] and pred.model is None
    assert fake_torch_model.cache_emptied == ["mps"]
    assert set(pred.predict([np.zeros((8, 8, 3), np.uint8)])[0].ravel()) == {77}  # stays there
    assert fake_torch_model.onnx_built == ["lite-onnx"]  # built once


def test_output_that_is_not_finite_counts_as_a_failure_of_the_device(fake_torch_model):
    pred = birefnet.TorchPredictor("lite", "auto")
    fake_torch_model.nan_off_cpu = True
    masks = pred.predict([np.zeros((8, 8, 3), np.uint8)])
    assert pred.device == "cpu" and set(masks[0].ravel()) == {128}  # a real matte, not NaN
    assert "NaN or infinite" in pred.notes[0]
    fake_torch_model.nan_off_cpu = False
    cpu = birefnet.TorchPredictor("lite", "cpu")
    cpu.model.forward = lambda x: __import__("torch").full((1, 1, 8, 8), float("inf"))
    with pytest.raises(RuntimeError, match="NaN or infinite"):  # nowhere left to fall back to
        cpu.predict([np.zeros((8, 8, 3), np.uint8)])


def test_a_failure_on_the_cpu_is_not_hidden(fake_torch_model):
    pred = birefnet.TorchPredictor("lite", "cpu")
    pred.model.forward = lambda x: (_ for _ in ()).throw(RuntimeError("really broken"))
    with pytest.raises(RuntimeError, match="really broken"):
        pred.predict([np.zeros((8, 8, 3), np.uint8)])


def test_a_weights_file_that_is_not_the_pinned_one_is_refused(tmp_path):
    path = tmp_path / "model.safetensors"
    path.write_bytes(b"tampered")
    with pytest.raises(birefnet.CutoutUnavailable, match="does not match the pinned SHA-256"):
        birefnet._verify_sha256(str(path), birefnet.MODELS["lite"]["sha256"])
    import hashlib

    birefnet._verify_sha256(
        str(path), hashlib.sha256(b"tampered").hexdigest()
    )  # the right one passes


def test_an_unnamed_model_whose_weights_fail_runs_on_onnx_but_a_named_one_does_not(
    machine_with, monkeypatch
):
    machine_with("mps")

    def broken(model, device="auto", **kwargs):
        raise birefnet.CutoutUnavailable("the weights file is damaged")

    class OnnxStandIn:
        notes: list = []

        def __init__(self, key):
            self.key, self.notes, self.info = key, [], birefnet.model_info(key)

    monkeypatch.setattr(birefnet, "TorchPredictor", broken)
    monkeypatch.setattr(birefnet, "Predictor", OnnxStandIn)
    pred = birefnet.load_predictor("auto")
    assert pred.key == "lite-onnx" and "weights file is damaged" in pred.notes[0]
    # what the result reports is the model that ran: the ONNX export, not the torch weights
    assert (
        pred.info["repo"] == "onnx-community/BiRefNet_lite-ONNX"
        and pred.info["id"] == "birefnet-lite-onnx"
    )
    with pytest.raises(birefnet.CutoutUnavailable, match="damaged"):
        birefnet.load_predictor("lite")
    with pytest.raises(birefnet.CutoutUnavailable, match="damaged"):
        birefnet.load_predictor("auto", "mps")


def test_the_result_names_the_model_that_ran_after_a_fallback(tmp_path, fake_cutout, monkeypatch):
    path = make_video(tmp_path / "v.mp4", frames=4)

    class Fallen(FakeBiRefNet):
        device, dtype, runtime = "cpu", "float32", "onnxruntime"

        def __init__(self, model, device="auto"):
            super().__init__(model, device)
            self.info = birefnet.model_info("lite-onnx")

    monkeypatch.setattr(
        birefnet, "load_predictor", lambda model, device="auto", profile=None: Fallen(model, device)
    )
    run = birefnet.CutoutRun(path, 0, 4, max_dimension=64)
    assert run.info["repo"] == "ZhengPeng7/BiRefNet_lite"  # what was planned
    list(run.iter_matte_frames(128, 96))
    assert run.info["repo"] == "onnx-community/BiRefNet_lite-ONNX" and run.runtime == "onnxruntime"


def test_a_run_that_fell_back_to_the_cpu_is_refused_when_the_range_is_over_the_cpu_cap(
    tmp_path, fake_cutout, monkeypatch
):
    path = make_video(tmp_path / "v.mp4", frames=6)
    monkeypatch.setitem(birefnet.MAX_FRAMES_BY_RUNTIME, "cpu", 4)

    class Fallen(FakeBiRefNet):
        device, dtype = "cpu", "float32"

        def __init__(self, model, device="auto"):
            super().__init__(model, device)
            self.notes.append(
                "mps is not available to this PyTorch build, so the cutout runs on the CPU"
            )

    monkeypatch.setattr(
        birefnet, "load_predictor", lambda model, device="auto", profile=None: Fallen(model, device)
    )
    run = birefnet.CutoutRun(path, 0, 6, max_dimension=64)  # auto cap: a GPU route's 2400
    with pytest.raises(InvalidAddress, match=r"fell back to the CPU.*over the 4-frame cap"):
        list(run.iter_matte_frames(128, 96))
    # a cap the caller chose is theirs: the same range runs
    run = birefnet.CutoutRun(path, 0, 6, max_dimension=64, max_frames=6)
    assert len(list(run.iter_matte_frames(128, 96))) == 6 and run.device == "cpu"
    assert "runs on the CPU" in run.notes[0]


@pytest.mark.parametrize("onnx_on", [False, True])
def test_a_gpu_failure_after_the_first_chunk_is_refused_when_the_rest_is_over_the_cpu_cap(
    tmp_path, fake_torch_model, monkeypatch, onnx_on
):
    """The real predictor over the stand-in network: the device fails on the second chunk of 16 frames."""
    fake_torch_model.onnx_on = onnx_on
    fake_torch_model.fail_off_cpu, fake_torch_model.fail_after = True, 4  # the first chunk is fine
    monkeypatch.setattr(birefnet, "CHUNK", 4)
    monkeypatch.setitem(birefnet.MAX_FRAMES_BY_RUNTIME, "cpu", 4)
    monkeypatch.setattr(birefnet, "_have", lambda module: True)
    path = make_video(tmp_path / "v.mp4", frames=16)

    def build(model, device="auto", profile=None):
        return birefnet.TorchPredictor("lite", device, wanted="mps")

    monkeypatch.setattr(birefnet, "load_predictor", build)
    run = birefnet.CutoutRun(path, 0, 16, max_dimension=64, profile=_mac(48))
    with pytest.raises(InvalidAddress) as err:
        list(run.iter_matte_frames(64, 48))
    text = str(err.value)
    # the failed chunk starts at frame 4: the message names that frame, and counts the frames from it
    assert "fell back to the CPU at file frame 4" in text
    assert "the 12 frames from there on are over the 4-frame cap" in text
    assert "first_frame 4 on has the rest" in text and "max_frames=0" in text
    # and it was refused BEFORE anything ran on the CPU: no CPU forward, no ONNX twin loaded
    assert fake_torch_model.cpu_calls == 0 and fake_torch_model.onnx_built == []
    assert run.model_seconds >= 0 and len(run.stats.area) == 4  # only the first, good chunk was cut
    assert fake_torch_model.cache_emptied  # the accelerator's memory went back
    # 8 frames: what is left (4) fits under the cap, so the same failure is only noted
    fake_torch_model.calls = 0
    run = birefnet.CutoutRun(path, 0, 8, max_dimension=64, profile=_mac(48))
    assert len(list(run.iter_matte_frames(64, 48))) == 8
    assert run.device == "cpu" and any("rest of the range" in n for n in run.notes)
    # and an explicit cap is the caller's: no refusal
    fake_torch_model.calls = 0
    run = birefnet.CutoutRun(path, 0, 16, max_dimension=64, max_frames=16, profile=_mac(48))
    assert len(list(run.iter_matte_frames(64, 48))) == 16


def test_progress_says_waiting_loading_cutting_out_then_encoding(
    tmp_path, fake_cutout, monkeypatch
):
    monkeypatch.setattr(birefnet, "CHUNK", 4)
    path = make_video(tmp_path / "v.mp4", frames=8)
    seen = []
    run = birefnet.CutoutRun(path, 0, 8, max_dimension=64, progress=lambda *a: seen.append(a))
    list(run.iter_matte_frames(128, 96))
    assert seen == [
        (0, 8, "waiting for another model to finish"),
        (0, 8, "loading the model"),
        (4, 8, "cutting out"),
        (8, 8, "cutting out"),
        (8, 8, "encoding"),
    ]


def test_progress_reaches_the_job_status(seg_shot, fake_cutout):
    res = wait_for(run_cutout(seg_shot)["job_id"])
    assert res["state"] == "done" and res["progress"] == {
        "done": 10,
        "total": 10,
        "stage": "encoding",
    }


# ---------------------------------------------------------------------------
# The vendored network
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backbone", ["swin_v1_t", "swin_v1_l"])
def test_the_vendored_network_has_exactly_the_published_weights_keys_and_shapes(backbone):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    import json

    from cutmaster_ai.utils import birefnet_model

    stored = json.loads(
        (Path(__file__).parent / "fixtures" / "birefnet_state_shapes.json").read_text()
    )[backbone]
    model = birefnet_model.build(backbone)  # the meta device: no memory, no network, no weights
    assert {p.device.type for p in model.parameters()} == {"meta"}
    mine = {key: list(value.shape) for key, value in model.state_dict().items()}
    assert mine == stored  # the same keys, the same shapes: strict loading cannot miss or add one
    assert torch  # imported for the skip


def test_the_vendored_network_loads_a_state_dict_strictly_and_casts_floats_only():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from cutmaster_ai.utils import birefnet_model

    model = birefnet_model.build("swin_v1_t")
    state = {
        key: (torch.zeros(value.shape, dtype=value.dtype, device="cpu"))
        for key, value in model.state_dict().items()
    }
    loaded = birefnet_model.load_weights(model, dict(state), "cpu", torch.float16)
    sd = loaded.state_dict()
    assert sd["bb.patch_embed.proj.weight"].dtype == torch.float16
    assert sd["bb.layers.0.blocks.0.attn.relative_position_index"].dtype == torch.int64
    assert not loaded.training
    missing = dict(state)
    missing.pop("bb.norm3.weight")
    with pytest.raises(RuntimeError, match="Missing key"):
        birefnet_model.load_weights(
            birefnet_model.build("swin_v1_t"), missing, "cpu", torch.float32
        )
    with pytest.raises(ValueError, match="backbone"):
        birefnet_model.build("resnet50")


def test_the_vendored_network_runs_a_forward_pass_at_any_size_and_the_probe_runs_on_the_cpu():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from cutmaster_ai.utils import birefnet_model

    birefnet_model.deform_conv_probe("cpu", torch.float32)
    model = birefnet_model.build("swin_v1_t")
    state = {k: torch.zeros(v.shape, dtype=v.dtype) for k, v in model.state_dict().items()}
    for key in state:  # a neutral network: unit variances, so nothing is divided by zero
        if (
            key.endswith("running_var")
            or key.endswith("norm.weight")
            or ".norm" in key
            and key.endswith("weight")
        ):
            state[key] = torch.ones_like(state[key])
    net = birefnet_model.load_weights(model, state, "cpu", torch.float32)
    with torch.inference_mode():
        out = net(torch.zeros(1, 3, 128, 192))
    assert tuple(out.shape) == (1, 1, 128, 192)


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
    assert run.device == "mps" and run.dtype == "float16" and run.runtime == "torch"
    assert run.info["repo"] == "ZhengPeng7/BiRefNet_lite" and len(run.info["revision"]) == 40
    assert fake_cutout.instances[0].batches == [4, 1] and fake_cutout.instances[0].closed
    assert len(run.stats.area) == 5 and run.model_seconds >= 0


def test_a_range_past_the_end_is_refused_before_the_model_loads(tmp_path, fake_cutout):
    path = make_video(tmp_path / "v.mp4", frames=4)
    with pytest.raises(InvalidAddress, match="only"):
        birefnet.CutoutRun(path, 2, 5)
    assert fake_cutout.instances == []


def test_a_long_range_is_refused_with_an_estimate_unless_the_cap_is_raised(fake_cutout):
    # a GPU route: 2400 frames by default; at 0.25 s a frame (with the pipeline) the 2401st is 10 minutes
    birefnet.check_frame_cap("auto", 2400, birefnet.DEFAULT_MAX_FRAMES)
    with pytest.raises(
        InvalidAddress,
        match=r"2401 frames would take about 10 minutes at about 0.25 s.*cap is 2400.*max_frames=0",
    ):
        birefnet.check_frame_cap("auto", 2401, -1)
    with pytest.raises(InvalidAddress, match=r"cap is 2400"):
        birefnet.check_frame_cap("birefnet", 2401, -1)
    birefnet.check_frame_cap("auto", 100000, 0)  # 0 = no cap, on purpose
    birefnet.check_frame_cap("auto", 3000, 3000)  # a number is that cap
    with pytest.raises(InvalidAddress, match="cap is 100"):
        birefnet.check_frame_cap("auto", 101, 100)
    # the CPU route: 240 frames, and the estimate comes from the ONNX speed
    with pytest.raises(
        InvalidAddress, match=r"241 frames would take about 9 minutes at about 2.35 s"
    ):
        birefnet.check_frame_cap("auto", 241, -1, "cpu")
    birefnet.check_frame_cap("auto", 240, -1, "cpu")
    assert birefnet.estimate("lite", 100, "cpu")["seconds"] == 235  # 2.3 s plus 0.05 of pipeline
    assert birefnet.estimate("lite", 100)["seconds"] == 25  # 0.2 s plus 0.05
    for bad in (-2, 1.5, True, "240"):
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
    assert started["model"] == "ZhengPeng7/BiRefNet_lite" and started["model_id"] == "birefnet-lite"
    assert (started["runtime"], started["device"], started["dtype"]) == ("torch", "mps", "float16")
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
    assert res["model"] == "ZhengPeng7/BiRefNet_lite" and res["licence"] == "MIT"
    assert res["model_id"] == "birefnet-lite" and res["revision"] == started["revision"]
    assert (res["runtime"], res["device"], res["dtype"]) == ("torch", "mps", "float16")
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
        "seconds_per_frame": 0.25,
        "seconds": 2,
        "basis": "measured on an Apple M4 Pro (mps), the model's 0.2 s plus about 0.05 s of "
        "decoding, statistics and encoding; other machines differ",
    }
    assert wait_for(started["job_id"])["state"] == "done"


def test_the_full_model_and_the_cpu_route_are_named_in_the_start_response(seg_shot, fake_cutout):
    full = run_cutout(seg_shot, model="birefnet")
    assert full["model_id"] == "birefnet" and full["estimate"]["seconds_per_frame"] == 0.65
    assert full["memory"]["peak_gb"] == 6.5
    cpu = run_cutout(
        seg_shot, device="cpu"
    )  # forced to the CPU: ONNX Runtime, twice as fast as torch
    assert (cpu["runtime"], cpu["device"], cpu["dtype"]) == ("onnxruntime", "cpu", "float32")
    assert cpu["model_id"] == "birefnet-lite-onnx" and cpu["estimate"]["seconds_per_frame"] == 2.35
    assert cpu["memory"]["peak_gb"] == 10.4
    onnx = run_cutout(seg_shot, model="birefnet-onnx")
    assert onnx["model"] == "onnx-community/BiRefNet-ONNX" and onnx["device"] == "cpu"
    for job in (full, cpu, onnx):
        assert wait_for(job["job_id"])["state"] == "done"


def test_a_cutout_that_fell_back_to_the_cpu_says_so_in_its_result(
    seg_shot, fake_cutout, monkeypatch
):
    original = FakeBiRefNet.predict

    def cpu_after_load(self, frames):
        self.device, self.dtype = "cpu", "float32"
        if not self.notes:
            self.notes.append(
                "the mps failed on a frame (RuntimeError: x), so the rest ran on the CPU"
            )
        return original(self, frames)

    monkeypatch.setattr(FakeBiRefNet, "predict", cpu_after_load)
    res = wait_for(run_cutout(seg_shot)["job_id"])["result"]
    assert res["device"] == "cpu" and res["dtype"] == "float32"
    assert any("rest ran on the CPU" in w for w in res["warnings"])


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
        (
            {"max_frames": 5},
            InvalidAddress,
            r"10 frames would take about 1 minute at.*max_frames=0",
        ),
        ({"max_frames": -2}, InvalidAddress, "max_frames"),
        ({"device": "tpu"}, InvalidAddress, "device must be one of"),
        ({"model": "lite-onnx", "device": "mps"}, InvalidAddress, "ONNX Runtime on the CPU only"),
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
    assert (
        "trust_remote_code" in text and "ONNX" in text and "pinned" in text and "vendored" in text
    )
    assert {"device", "max_frames", "model"} <= set(tool.parameters["properties"])
    assert tool.parameters["properties"]["max_frames"]["default"] == -1
    assert tool.parameters["properties"]["model"]["default"] == "auto"
    assert "cutmaster-ai[cutout]" in text and "cutmaster_segment_object" in text


def test_the_start_response_states_the_peak_memory_and_warns_from_the_register_verdict(
    seg_shot, fake_cutout, monkeypatch
):
    # lite on a 16 GB Apple silicon Mac fits comfortably (4.2 GB peak, 16 GB recommended): no warning
    monkeypatch.setattr(birefnet, "_profile", lambda: _mac(16))
    mem = run_cutout(seg_shot, max_frames=0)["memory"]
    assert mem["peak_gb"] == 4.2 and mem["machine_gb"] == 16 and mem["warning"] is None
    # the full model wants 24 GB for comfort
    full = birefnet.memory("birefnet")
    assert full["peak_gb"] == 6.5 and "6.5 GB" in full["warning"] and "16 GB" in full["warning"]
    # on 8 GB lite is allowed with a warning that names both numbers
    monkeypatch.setattr(birefnet, "_profile", lambda: _mac(8))
    small = birefnet.memory("lite")
    assert "4.2 GB" in small["warning"] and "8 GB" in small["warning"]
    assert "cutmaster_segment_object" in small["warning"]
    # the CPU route is ONNX, and its much larger peak is what is judged
    cpu = birefnet.memory("lite", "cpu")
    assert cpu["peak_gb"] == 10.4 and "refuse" not in cpu["warning"] and "8 GB" in cpu["warning"]
    monkeypatch.setattr(birefnet, "_profile", lambda: _mac(36))
    assert birefnet.memory("birefnet")["warning"] is None
    monkeypatch.setattr(birefnet, "_profile", lambda: _mac(0))  # the system will not say
    assert birefnet.memory("birefnet")["machine_gb"] is None
    assert not hasattr(birefnet, "MIN_RAM_GB") and not hasattr(birefnet, "_machine_gb")


def test_a_half_transparent_subject_and_a_jumping_matte_are_warned_about(seg_shot, fake_cutout):
    fake_cutout.mode = "semi"
    res = wait_for(run_cutout(seg_shot)["job_id"])["result"]
    assert any("semi-transparent" in w and "lite" in w for w in res["warnings"])
    assert res["matte"]["soft_area"] > birefnet.SOFT_AREA_WARN
    fake_cutout.mode = "jump"
    res = wait_for(run_cutout(seg_shot)["job_id"])["result"]
    assert any(
        "changes almost completely between neighbouring frames" in w
        and "cutmaster_segment_object" in w
        for w in res["warnings"]
    )
    assert res["matte"]["jump_frames"] == 9 and res["matte"]["min_overlap"] < 0.5
    fake_cutout.mode = "box"
    res = wait_for(run_cutout(seg_shot)["job_id"])["result"]
    assert res["warnings"] == [] and res["matte"]["soft_area"] < birefnet.SOFT_AREA_WARN
    assert res["matte"]["jump_frames"] == 0 and res["matte"]["min_overlap"] > 0.7


def _soft_box(left, width=40, top=20, bottom=80, size=(100, 100), soft=3):
    """A subject: a box with a soft edge (a ramp of ``soft`` pixels), as a uint8 matte."""
    m = np.zeros(size, np.float32)
    m[top:bottom, left : left + width] = 1.0
    for k in range(soft):
        a = (k + 1) / (soft + 1)
        m[top:bottom, max(0, left - soft + k)] = np.maximum(
            m[top:bottom, max(0, left - soft + k)], a
        )
        m[top:bottom, left + width + k] = np.maximum(m[top:bottom, left + width + k], 1 - a)
    return (m * 255).astype(np.uint8)


def test_a_subject_that_moves_is_not_a_flicker_whatever_its_edge_change(tmp_path):
    """The edge band changes a lot when a subject moves (that is what motion is), so the edge number
    alone is not an alarm: real clips (fast dancer, portrait, busy hair) read 0.2 to 0.45 on it with
    no flicker at all. What matters is how much of the subject survives from one frame to the next."""
    walk = stats([_soft_box(10 + 3 * i) for i in range(14)])  # 3 px a frame across a 40 px subject
    e = walk.edge_stats()
    assert e["edge_change"] > 0.10  # the old threshold fired here
    assert e["min_overlap"] > 0.8 and e["jump_frames"] == 0 and walk.quality_warnings() == []
    still = stats([_soft_box(30)] * 6)
    assert still.edge_stats()["min_overlap"] == 1.0 and still.quality_warnings() == []


def test_a_subject_that_pops_in_and_out_is_warned_about_with_its_first_frame():
    gone = np.zeros((100, 100), np.uint8)
    pops = stats([_soft_box(30), _soft_box(30), gone, _soft_box(30), _soft_box(30), gone])
    e = pops.edge_stats()
    assert e["jump_frames"] == 3 and e["min_overlap"] == 0.0  # out at 2, back at 3, out at 5
    (warning,) = [w for w in pops.quality_warnings() if "neighbouring frames" in w]
    assert (
        "on 3 frame(s), the first at range frame 2" in warning and "A cut in the range" in warning
    )
    # part of the subject dropped on one frame (an arm gone): half the subject, still a jump
    half = _soft_box(30, width=40).copy()
    half[:, 50:] = 0
    drop = stats([_soft_box(30), half, _soft_box(30)])
    assert drop.edge_stats()["jump_frames"] == 0  # keeping 0.5 of it is not yet a jump
    quarter = _soft_box(30).copy()
    quarter[:, 40:] = 0
    assert stats([_soft_box(30), quarter, _soft_box(30)]).edge_stats()["jump_frames"] == 2
    # nothing in either frame is a still, not a division by zero
    assert stats([gone, gone]).edge_stats()["min_overlap"] == 1.0


def test_a_queued_cutout_reports_its_wait_apart_from_its_own_time(seg_shot, fake_cutout):
    import threading

    birefnet._RUN_LOCK.acquire()
    threading.Timer(0.6, birefnet._RUN_LOCK.release).start()
    res = wait_for(run_cutout(seg_shot)["job_id"])["result"]
    assert res["seconds"]["waited_for_another_cutout"] >= 0.5
    assert res["seconds"]["total"] < res["seconds"]["waited_for_another_cutout"] + 5
    assert res["seconds"]["total"] + res["seconds"]["waited_for_another_cutout"] >= 0.6


# ---------------------------------------------------------------------------
# The real weights (CUTMASTER_REAL_MODELS=1): downloads both safetensors files (0.62 GB) and the
# ONNX exports at their pinned revisions
# ---------------------------------------------------------------------------


def _portrait():
    """A public-domain portrait (NASA, Sally Ride, 1984, from Wikimedia Commons), else a synthetic one."""
    import io
    import urllib.request

    from PIL import Image, ImageDraw

    url = "https://commons.wikimedia.org/wiki/Special:FilePath/Sally_Ride_(1984).jpg?width=1280"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "cutmaster-ai-tests/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:  # noqa: S310 - a fixed https URL
            img = Image.open(io.BytesIO(resp.read())).convert("RGB")
    except Exception:  # noqa: BLE001 - offline: a head and shoulders on a plain wall
        img = Image.new("RGB", (1280, 720), (90, 120, 150))
        draw = ImageDraw.Draw(img)
        draw.ellipse((480, 120, 800, 480), fill=(220, 180, 150))
        draw.rectangle((380, 440, 900, 720), fill=(40, 40, 90))
    return np.asarray(img.resize((1280, 720)))


@pytest.mark.real_models
@pytest.mark.parametrize("model", ["lite", "birefnet"])
def test_the_real_torch_mask_matches_the_onnx_mask(model):
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    pytest.importorskip("onnxruntime")
    frame = _portrait()
    torch_pred = birefnet.TorchPredictor(model, "cpu")  # the CPU in fp32: the same on every machine
    (a,) = torch_pred.predict([frame])
    torch_pred.close()
    onnx_pred = birefnet.Predictor(model)
    (b,) = onnx_pred.predict([frame])
    ina, inb = a >= 128, b >= 128
    iou = (ina & inb).sum() / max(1, (ina | inb).sum())
    assert ina.mean() > 0.02 and iou >= 0.99, (model, iou)


@pytest.mark.real_models
@pytest.mark.parametrize("model, per_frame, gpu_gb", [("lite", 0.4, 5.0), ("birefnet", 1.0, 7.0)])
def test_the_real_gpu_route_is_fast_and_small_on_apple_silicon(model, per_frame, gpu_gb):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    if not torch.backends.mps.is_available():
        pytest.skip("needs an Apple silicon GPU")
    import time

    frame = _portrait()
    pred = birefnet.TorchPredictor(model, "mps")
    assert (pred.device, pred.dtype, pred.notes) == ("mps", "float16", [])
    pred.predict([frame])  # the first frame builds the graph
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        pred.predict([frame])
        times.append(time.perf_counter() - t0)
    # the best of five: another process on the GPU makes the median meaningless
    assert min(times) < per_frame, times
    assert torch.mps.driver_allocated_memory() / 1e9 < gpu_gb
    pred.close()


@pytest.mark.real_models
@pytest.mark.parametrize("model", ["lite", "birefnet"])
def test_the_real_fp16_gpu_mask_is_finite_and_matches_fp32_on_the_cpu(model):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    if not torch.backends.mps.is_available():
        pytest.skip("needs an Apple silicon GPU")
    frame = _portrait()
    gpu = birefnet.TorchPredictor(model, "mps")
    assert (gpu.device, gpu.dtype, gpu.notes) == ("mps", "float16", [])
    x = torch.from_numpy(birefnet._preprocess(frame, (1024, 1024))).to("mps", torch.float16)
    with torch.inference_mode():
        assert bool(torch.isfinite(gpu.model(x).float()).all())
    (gpu_mask,) = gpu.predict([frame])
    gpu.close()
    cpu = birefnet.TorchPredictor(model, "cpu")
    (cpu_mask,) = cpu.predict([frame])
    cpu.close()
    ina, inb = gpu_mask >= 128, cpu_mask >= 128
    assert ina.mean() > 0.02 and (ina & inb).sum() / (ina | inb).sum() >= 0.99
