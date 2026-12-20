"""Machine tiers, the model register, recommendations, the backend contract and doctor's sections.

Offline and fast: machines are faked (no torch, no downloads); the real machine is only read for
the timing and shape check.
"""

from __future__ import annotations

import dataclasses
import json
import time
import tomllib
from pathlib import Path

import pytest

from cutmaster_ai import doctor
from cutmaster_ai.errors import ConfirmationRequired, InvalidAddress
from cutmaster_ai.tools import project as _project
from cutmaster_ai.utils import (
    beats,
    birefnet,
    depth,
    detect,
    machine,
    model_advice,
    model_backend,
    model_register,
    omnishotcut,
    sam,
    transnet,
    vad,
    visual_index,
)
from cutmaster_ai.utils.machine import MachineProfile

ROOT = Path(__file__).resolve().parent.parent


def profile(device="cpu", ram=16.0, vram=None, **kw) -> MachineProfile:
    """A fake machine. ``extras`` defaults to nothing installed."""
    kw.setdefault("os", "macos" if device == "mps" else "linux")
    kw.setdefault("arch", "arm64" if device == "mps" else "x86_64")
    kw.setdefault("chip", "")
    return MachineProfile(
        device=device,
        ram_total_gb=ram,
        gpu_memory_gb=vram,
        gpu_name="NVIDIA Test" if vram else None,
        **kw,
    )


# The six machines the tiers are specified against.
INTEL_8 = profile("cpu", 8, os="macos", chip="Intel(R) Core(TM) i5")
M1_16 = profile("mps", 16, chip="Apple M1", apple_generation=1)
M3PRO_36 = profile("mps", 36, chip="Apple M3 Pro", apple_generation=3)
MMAX_64 = profile("mps", 64, chip="Apple M2 Max", apple_generation=2)
CUDA_24 = profile("cuda", 32, vram=24)
LINUX_CPU = profile("cpu", 32)


# --- tiers ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fake, tier",
    [
        (INTEL_8, "light"),
        (M1_16, "standard"),
        (M3PRO_36, "heavy"),
        (MMAX_64, "heavy"),
        (CUDA_24, "heavy"),
        (LINUX_CPU, "standard"),  # no accelerator: never heavy, however much RAM
    ],
)
def test_tier_of_the_reference_machines(fake, tier):
    assert fake.tier == tier


def test_unified_memory_counts_but_system_ram_does_not_on_cuda():
    assert M1_16.model_memory_gb == 16
    big_ram_small_card = profile("cuda", 128, vram=6)
    assert big_ram_small_card.model_memory_gb == 6 and big_ram_small_card.tier == "light"
    assert profile("cuda", 16, vram=10).tier == "standard"  # an RTX 3080 10 GB


@pytest.mark.parametrize("device", sorted(machine.TIER_FROM_GB))
def test_thresholds_are_the_boundaries(device):
    standard, heavy = machine.TIER_FROM_GB[device]
    assert machine.tier_of(device, standard - 0.1) == "light"
    assert machine.tier_of(device, standard) == "standard"
    if heavy is None:
        assert machine.tier_of(device, 10_000) == "standard"
    else:
        assert machine.tier_of(device, heavy - 0.1) == "standard"
        assert machine.tier_of(device, heavy) == "heavy"


# --- detection -----------------------------------------------------------------------------

VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               1000.
Pages active:                             5000.
Pages inactive:                           2000.
Pages speculative:                         500.
Pages purgeable:                           500.
"""


class FakeProbes(machine.Probes):
    def __init__(
        self,
        system="Darwin",
        mach="arm64",
        files=None,
        cmds=None,
        env=None,
        modules=(),
        versions=None,
        prefix="/venv",
        win_mem=None,
        torch_cuda=None,
    ):
        self._system, self._mach = system, mach
        self.versions, self.kw_prefix, self.win_mem = versions or {}, prefix, win_mem
        self.torch_cuda = torch_cuda
        self.files, self.cmds, self.env, self.modules = files or {}, cmds or {}, env or {}, modules

    def system(self):
        return self._system

    def machine(self):
        return self._mach

    def environ(self):
        return self.env

    def cpu_count(self):
        return 12

    def run(self, cmd, timeout=3):
        return self.cmds.get(" ".join(cmd))

    def read_text(self, path):
        return self.files.get(path)

    def disk_free_bytes(self, path):
        return 100 * 1024**3

    def find_spec(self, module):
        return module in self.modules

    def version(self, dist):
        return self.versions.get(dist)

    def prefix(self):
        return self.kw_prefix

    def windows_memory(self):
        return self.win_mem

    def torch_has_cuda(self):
        return self.torch_cuda


def test_detect_apple_silicon():
    probes = FakeProbes(
        cmds={
            "sysctl -n hw.memsize": str(36 * 1024**3),
            "sysctl -n machdep.cpu.brand_string": "Apple M3 Pro\n",
            "sysctl -n sysctl.proc_translated": "0\n",
            "vm_stat": VM_STAT,
        },
        env={"CUTMASTER_MODEL_CACHE": "/models"},
        modules={"numpy", "librosa", "soundfile"},
    )
    p = machine.detect_profile(probes)
    assert (p.os, p.arch, p.chip, p.device, p.apple_generation) == (
        "macos",
        "arm64",
        "Apple M3 Pro",
        "mps",
        3,
    )
    assert p.ram_total_gb == 36 and p.tier == "heavy" and p.cache_dir == "/models"
    assert p.ram_available_gb == round(4000 * 16384 / 1024**3, 1)
    assert p.disk_free_gb == 100
    assert p.extras["beats"] is True and p.extras["sam"] is False


def test_detect_rosetta_is_cpu_with_a_note():
    probes = FakeProbes(
        mach="x86_64",
        cmds={
            "sysctl -n hw.memsize": str(16 * 1024**3),
            "sysctl -n machdep.cpu.brand_string": "Apple M1\n",
            "sysctl -n sysctl.proc_translated": "1\n",
        },
    )
    p = machine.detect_profile(probes)
    assert p.device == "cpu" and any("Rosetta" in n for n in p.notes)


def test_detect_linux_cuda_picks_the_largest_card():
    probes = FakeProbes(
        system="Linux",
        mach="x86_64",
        files={
            "/proc/meminfo": "MemTotal:       65536000 kB\nMemAvailable:   32768000 kB\n",
            "/proc/cpuinfo": "model name\t: AMD Ryzen 9\n",
        },
        cmds={
            "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits": (
                "NVIDIA GeForce RTX 3080, 10240\nNVIDIA GeForce RTX 4090, 24576\n"
            )
        },
    )
    p = machine.detect_profile(probes)
    assert (p.os, p.device, p.gpu_name, p.gpu_memory_gb) == (
        "linux",
        "cuda",
        "NVIDIA GeForce RTX 4090",
        24.0,
    )
    assert p.chip == "AMD Ryzen 9" and p.ram_total_gb == 64 and p.ram_reported_gb == 62.5
    assert p.tier == "heavy"


def test_detect_linux_without_a_gpu_is_cpu():
    probes = FakeProbes(
        system="Linux",
        mach="aarch64",
        files={"/proc/meminfo": "MemTotal:  8000000 kB\nMemAvailable:  4000000 kB\n"},
    )
    p = machine.detect_profile(probes)
    assert p.device == "cpu" and p.arch == "arm64" and p.tier == "light"


def test_model_cache_dir_order():
    assert machine.model_cache_dir({"CUTMASTER_MODEL_CACHE": "/a", "HF_HUB_CACHE": "/b"}) == "/a"
    assert machine.model_cache_dir({"HF_HUB_CACHE": "/b"}) == "/b"
    assert machine.model_cache_dir({"HF_HOME": "/h"}) == "/h/hub"


def test_real_machine_is_read_quickly_and_without_importing_torch(monkeypatch):
    import sys

    monkeypatch.setattr(machine, "_nvidia", lambda p: None)  # nvidia-smi can be slow on a CI box
    had_torch = "torch" in sys.modules
    start = time.perf_counter()
    p = machine.detect_profile()
    assert time.perf_counter() - start < 10
    assert (
        p.tier in machine.TIERS
        and p.ram_total_gb > 0
        and set(p.extras) == set(machine.EXTRA_MODULES)
    )
    assert ("torch" in sys.modules) == had_torch
    json.dumps(p.to_dict())


# --- register consistency --------------------------------------------------------------------


def _by(feature):
    return {m.id: m for m in model_register.feature_models(feature)}


def test_register_rows_are_well_formed():
    ids = [m.id for m in model_register.MODELS]
    assert len(ids) == len(set(ids))
    fields = {f.name for f in dataclasses.fields(model_register.ModelSpec)}
    for m in model_register.MODELS:
        assert m.feature in model_register.FEATURES
        assert 0 < m.min_ram_gb <= m.rec_ram_gb and m.size_gb >= 0
        assert set(m.estimated) <= fields and m.min_tier in machine.TIERS
        assert set(m.devices) <= {"mps", "cuda", "cpu"} and set(m.speed) <= set(m.devices)
        assert all(s.basis in ("measured", "estimate") for s in m.speed.values())
        assert m.commercial_use == (
            m.licence in {"Apache-2.0", "MIT", "BSD-3-Clause", "ISC", "SAM License"}
        )
    for feature in model_register.FEATURES:
        defaults = sum(m.default for m in model_register.feature_models(feature))
        # a feature whose default is not a local model (diarize: the Deepgram transcript) has none
        assert defaults == (0 if feature in model_register.NO_LOCAL_DEFAULT else 1), feature


def test_extras_exist_in_pyproject_and_cover_the_modules():
    with open(ROOT / "pyproject.toml", "rb") as fh:
        extras = tomllib.load(fh)["project"]["optional-dependencies"]
    used = {m.extra for m in model_register.MODELS if m.extra}
    assert used <= set(extras) and set(machine.EXTRA_MODULES) == used


def test_extra_modules_include_what_each_status_function_looks_for(monkeypatch):
    looked: list[str] = []
    import importlib.util as iu

    monkeypatch.setattr(iu, "find_spec", lambda name, *a: looked.append(name))
    calls = [
        ("sam", sam.sam_status),
        ("depth", depth.depth_status),
        ("search", visual_index.status),
        ("cutout", birefnet.cutout_status),
        ("shots", transnet.transnet_status),
        ("shots", omnishotcut.omnishotcut_status),
        ("vad", vad.vad_status),
        ("beats", beats.library_status),
    ]
    for extra, fn in calls:
        looked.clear()
        fn()
        known = set(machine.EXTRA_MODULES[extra])
        if (
            extra == "cutout"
        ):  # cutout_status also looks for the PyTorch route (the cutout-torch extra)
            known |= set(machine.EXTRA_MODULES["cutout-torch"])
        assert set(looked) <= known, (extra, looked)


def test_register_matches_sam_depth_detect():
    segment = {
        k: m for k, m in _by("segment").items() if k != "sam3"
    }  # SAM 3: tests/test_l7_sam3.py
    assert {m.repo for m in segment.values()} == set(sam.SIZES.values())
    assert [m.repo for m in segment.values() if m.default] == [sam.SIZES[sam.DEFAULT_MODEL]]
    assert all(m.licence == "Apache-2.0" for m in segment.values())
    assert {m.repo: m.revision for m in segment.values()} == sam.REVISIONS  # every size is pinned

    for m in _by("depth").values():
        assert m.repo in depth.SIZES.values() and m.licence == depth.LICENCES[m.repo]
    assert {m.repo for m in _by("depth").values()} == set(depth.SIZES.values())
    assert [m.repo for m in _by("depth").values() if m.default] == [
        depth.SIZES[depth.DEFAULT_MODEL]
    ]

    detectors = _by("detect_text")
    assert set(detectors) == set(detect.DETECTORS)
    for name, info in detect.DETECTORS.items():
        row = detectors[name]
        assert (row.repo, row.revision, row.licence) == (
            info["model"],
            info["revision"],
            info["licence"],
        )
    assert detectors[detect.DEFAULT_DETECTOR].default


def test_register_matches_birefnet():
    rows = _by("cutout")
    assert set(rows) == {info["id"] for info in birefnet.MODELS.values()}
    for name, info in birefnet.MODELS.items():
        row = rows[info["id"]]
        assert (row.repo, row.revision, row.licence) == (
            info["repo"],
            info["revision"],
            info["licence"],
        )
        assert row.peak_ram_gb == birefnet._peak(info, row.devices[0]), name
        # a register speed is the measured one; PyTorch on the CPU is a fallback, not a row device
        for device, speed in row.speed.items():
            assert speed.value == info["seconds_per_frame"][device], (name, device)
        assert row.devices == (("mps", "cuda") if info["runtime"] == "torch" else ("cpu",)), name
    # lite is the default on every tier (decision D4), through PyTorch on the GPU
    assert [r.id for r in rows.values() if r.default] == ["birefnet-lite"]
    assert birefnet.MODELS["lite"]["id"] == "birefnet-lite" and birefnet.DEFAULT_MODEL == "auto"
    assert birefnet.model_info("auto")["name"] == "lite"


def test_register_matches_visual_index():
    embed, captions = _by("clip_search"), _by("captions")
    assert {m.repo for m in embed.values()} == set(visual_index.EMBED_SIZES.values())
    assert {m.repo for m in captions.values()} == set(visual_index.CAPTION_SIZES.values())
    for m in embed.values():
        assert m.licence == visual_index.EMBED_LICENCES[m.repo]
        assert m.revision == visual_index.EMBED_REVISIONS[m.repo]  # a pin on every embedder
    for m in captions.values():
        assert m.revision == visual_index.CAPTION_REVISIONS[m.repo]
    assert set(visual_index.EMBED_FAMILIES) == set(visual_index.EMBED_SIZES.values())
    assert set(visual_index.EMBED_DIMS) == set(visual_index.EMBED_SIZES.values())
    assert set(visual_index.DUPLICATE_THRESHOLDS) == set(visual_index.EMBED_SIZES.values())
    for m in captions.values():
        assert m.licence == visual_index.CAPTION_LICENCES[m.repo]
    assert [m.repo for m in embed.values() if m.default] == [
        visual_index.EMBED_SIZES[visual_index.DEFAULT_MODEL]
    ]
    assert [m.repo for m in captions.values() if m.default] == [
        visual_index.CAPTION_SIZES[visual_index.DEFAULT_CAPTION_MODEL]
    ]


def test_register_matches_non_neural_and_transnet():
    assert _by("beats")["librosa-beats"].licence == beats.LIBRARY["licence"]
    # transnet.py and vad.py keep their licences in prose (and docs/THIRD_PARTY.md), not constants.
    third_party = (ROOT / "docs" / "THIRD_PARTY.md").read_text()
    for heading, model_id, feature in (
        ("## TransNetV2", "transnetv2", "shot_cuts"),
        ("## Silero VAD", "silero-vad", "speech_vad"),
    ):
        section = third_party.split(heading, 1)[1].split("\n## ", 1)[0]
        assert f"Licence: {_by(feature)[model_id].licence}" in section, heading
    speed = _by("shot_cuts")["transnetv2"].speed["cpu"].value
    assert f"{speed:g} against" in transnet.__doc__
    assert (
        "cuda" in _by("shot_cuts")["transnetv2"].devices
        and "mps" not in _by("shot_cuts")["transnetv2"].devices
    )


# --- recommendations ---------------------------------------------------------------------------


def test_cutout_on_16gb_runs_comfortably_through_lite_on_the_gpu():
    rec = model_advice.recommend(M1_16, "cutout")
    assert rec["use"] == "birefnet-lite" and rec["verdict"] == "ok"
    row = next(m for m in rec["models"] if m["id"] == "birefnet-lite")
    assert row["device"] == "mps" and "fits" in row["reason"]
    assert rec["remote"]["better"] is False
    full = next(m for m in rec["models"] if m["id"] == "birefnet")
    assert full["verdict"] == "warn" and "6.5 GB" in full["reason"]  # the full model, 16 < 24 GB


def test_cutout_on_8gb_is_allowed_with_a_warning_and_the_reason_says_why():
    rec = model_advice.recommend(profile("mps", 8, chip="Apple M1"), "cutout")
    assert rec["use"] == "birefnet-lite" and rec["verdict"] == "warn"
    row = next(m for m in rec["models"] if m["id"] == "birefnet-lite")
    assert (
        "4.2 GB" in row["reason"]
        and "8 GB" in row["reason"]
        and "allowed with a warning" in row["reason"]
    )
    assert rec["remote"]["better"] is True
    # the ONNX routes would need 12 GB and more: refused on 8 GB
    onnx = [m for m in rec["models"] if m["id"].endswith("onnx")]
    assert len(onnx) == 2 and all(m["verdict"] == "avoid" and "8 GB" in m["reason"] for m in onnx)


def test_cutout_on_an_intel_mac_is_the_onnx_route_and_the_torch_rows_say_why_not():
    intel = profile(
        "cpu",
        16,
        os="macos",
        chip="Intel(R) Core(TM) i7",
        extras_unavailable={"cutout-torch": "PyTorch publishes no macOS Intel build"},
    )
    rec = model_advice.recommend(intel, "cutout")
    assert rec["use"] == "birefnet-lite-onnx" and rec["verdict"] == "ok"
    rows = {m["id"]: m for m in rec["models"]}
    assert rows["birefnet-lite"]["verdict"] == rows["birefnet"]["verdict"] == "avoid"
    assert "no macOS Intel build" in rows["birefnet-lite"]["reason"]
    assert rows["birefnet-lite-onnx"]["extra"] == "cutout"
    assert model_register.get_model("birefnet-lite").extra == "cutout-torch"
    on_8gb = profile("cpu", 8, os="macos", extras_unavailable=intel.extras_unavailable)
    assert model_advice.recommend(on_8gb, "cutout")["verdict"] == "avoid"  # ONNX needs 12 GB


@pytest.mark.parametrize("fake", [M3PRO_36, MMAX_64, CUDA_24])
def test_big_machines_run_every_default_comfortably(fake):
    for feature in model_register.FEATURES:
        if feature in model_register.NO_LOCAL_DEFAULT:
            assert model_advice.recommend(fake, feature)["use"] is None
            continue
        rec = model_advice.recommend(fake, feature)
        rows = model_register.feature_models(feature)
        default = next(m for m in rows if m.default)
        tiered = [m for m in rows if fake.tier in m.tier_default]  # a stronger tier's own default
        expected = tiered[0] if tiered else default
        assert rec["use"] == expected.id and rec["verdict"] == "ok", (fake.tier, feature)
        assert rec["remote"]["better"] is False


def test_tier_default_gives_stronger_machines_the_bigger_model():
    light = profile("cpu", 8)
    assert model_advice.recommend(light, "clip_search")["use"] == "siglip2-base"
    assert model_advice.recommend(M1_16, "clip_search")["use"] == "embeddinggemma-2"
    assert model_advice.recommend(M3PRO_36, "clip_search")["use"] == "embeddinggemma-2"
    assert model_advice.recommend(CUDA_24, "clip_search")["use"] == "embeddinggemma-2"
    rows = {m["id"]: m for m in model_advice.recommend(M1_16, "clip_search")["models"]}
    assert rows["embeddinggemma-2"]["tier_default"] and not rows["siglip2-base"]["tier_default"]


def test_a_tier_default_only_wins_when_it_runs_comfortably_and_is_free_to_use(monkeypatch):
    # Uncomfortable (a 16 GB machine under the model's recommended 16 GB is fine, 12 GB is not):
    # the usual rule decides and the light model stays the pick.
    tight = profile("mps", 12, chip="Apple M2", apple_generation=2)
    assert model_advice.recommend(tight, "clip_search")["use"] == "siglip2-base"
    # A non-commercial tier default is never the pick.
    rows = tuple(
        dataclasses.replace(m, licence="CC-BY-NC-4.0") if m.id == "embeddinggemma-2" else m
        for m in model_register.MODELS
    )
    monkeypatch.setattr(model_register, "MODELS", rows)
    assert model_advice.recommend(M1_16, "clip_search")["use"] == "siglip2-base"


def test_tier_default_must_name_real_tiers():
    row = model_register.get_model("embeddinggemma-2")
    assert row.tier_default == ("standard", "heavy")
    with pytest.raises(ValueError, match="tier_default"):
        dataclasses.replace(row, tier_default=("huge",))
    assert all(m.tier_default == () for m in model_register.MODELS if m.feature == "segment")


def test_non_commercial_model_is_never_the_pick_but_is_listed():
    rec = model_advice.recommend(MMAX_64, "depth")
    assert rec["use"] == "depth-anything-v2-small"
    base = next(m for m in rec["models"] if m["id"] == "depth-anything-v2-base")
    assert base["verdict"] == "ok" and base["commercial_use"] is False
    assert any("not for commercial" in w for w in base["warnings"])


def test_light_machine_gets_the_light_models_and_a_tier_warning_for_the_rest():
    light = profile("cpu", 8)
    assert model_advice.recommend(light, "beats")["verdict"] == "ok"
    assert model_advice.recommend(light, "speech_vad")["verdict"] == "ok"
    assert model_advice.recommend(light, "clip_search")["use"] == "siglip2-base"
    sam_rec = model_advice.recommend(light, "segment")
    assert sam_rec["verdict"] == "warn" and sam_rec["remote"]["better"]


def test_a_device_the_model_lacks_falls_back_to_cpu_or_is_avoided():
    on_mac = model_advice.recommend(M3PRO_36, "shot_cuts")
    assert on_mac["models"][0]["device"] == "mps"  # OmniShotCut, the default, runs on mps
    assert on_mac["models"][0]["speed"]["unit"] == "frames/s"
    on_linux = model_advice.recommend(LINUX_CPU, "shot_cuts")
    assert on_linux["models"][0]["device"] == "cpu"
    gpu_only = dataclasses.replace(model_register.get_model("transnetv2"), devices=("cuda",))
    assert model_advice.verdict_for(M3PRO_36, gpu_only)["verdict"] == "avoid"


def test_live_conditions_warn_without_changing_the_verdict():
    tight = profile("mps", 36, ram_available_gb=2.0, disk_free_gb=1.0)
    rec = model_advice.recommend(tight, "clip_search")
    assert rec["verdict"] == "ok"
    warnings = rec["models"][0]["warnings"]
    assert any("free right now" in w for w in warnings) and any(
        "model cache" in w for w in warnings
    )


def test_unknown_feature_is_a_key_error():
    with pytest.raises(KeyError):
        model_advice.recommend(M1_16, "teleport")


def test_report_sorts_features_and_names_the_install_commands():
    report = model_advice.models_report(
        profile("mps", 8, extras={"sam": True, "cutout": False, "beats": False, "search": True})
    )
    comfortable = {r["feature"] for r in report["comfortable"]}
    assert {"beats", "speech_vad", "clip_search"} <= comfortable
    assert {r["feature"] for r in report["with_warnings"]} >= {"cutout"}
    assert report["install"]["comfortable"].startswith("pip install 'cutmaster-ai[")
    assert (
        "beats" in report["install"]["comfortable"]
        and "sam" not in report["install"]["comfortable"]
    )
    assert "cutout" in report["install"]["with_warnings"]
    assert report["extras_installed"] == ["sam", "search"]
    none = model_advice.models_report(
        profile("cpu", 32, extras={e: True for e in machine.EXTRA_MODULES})
    )
    assert none["install"] == {"kind": "pip", "comfortable": None, "with_warnings": None}


# --- backend contract ------------------------------------------------------------------------------


def test_only_local_runs():
    assert model_backend.require_backend() == "local"
    assert model_backend.require_backend(" Local ") == "local"
    for name in ("runpod", "replicate"):
        with pytest.raises(model_backend.BackendUnavailable) as err:
            model_backend.require_backend(name)
        assert "not available yet" in str(err.value) and err.value.code == "BACKEND_UNAVAILABLE"
    with pytest.raises(InvalidAddress):
        model_backend.require_backend("aws")


def test_remote_plan_reports_cost_upload_and_cap():
    plan = model_backend.RemotePlan(
        backend="replicate",
        model="sam2.1-large",
        estimated_cost_usd=0.40,
        max_cost_usd=1.0,
        upload=(
            model_backend.Upload(
                "frames 0-90 as JPEG", 5_000_000, "Replicate", "deleted when the run ends"
            ),
        ),
    )
    plan.ensure_within_cap()
    assert plan.to_dict()["upload_bytes"] == 5_000_000
    over = dataclasses.replace(plan, max_cost_usd=0.10)
    with pytest.raises(ConfirmationRequired) as err:
        over.ensure_within_cap()
    assert "ask the user" in err.value.remediation and "$0.40" in err.value.remediation


def test_a_remote_backend_fits_the_job_contract():
    """A backend that meets the contract runs as an ordinary job and reports cost and progress."""
    from cutmaster_ai.utils import jobs

    class Fake:
        name = "replicate"

        def configured(self):
            return True

        def plan(self, model, params, max_cost_usd):
            return model_backend.RemotePlan(self.name, model, 0.30, max_cost_usd)

        def run(self, plan, params):
            plan.ensure_within_cap()
            for done in range(1, 4):
                jobs.report_progress(done, 3)
            return {"files": ["a.mov"], "backend": self.name, "cost_usd": 0.25}

    backend: model_backend.RemoteBackend = Fake()
    plan = backend.plan("sam2.1-large", {}, max_cost_usd=1.0)
    jobs.clear_jobs()
    job_id = jobs.start_job("sam-remote", backend.run, plan, {})
    for _ in range(200):
        status = jobs.job_status(job_id)
        if status["state"] != "running":
            break
        time.sleep(0.01)
    assert status["state"] == "done" and status["progress"] == {"done": 3, "total": 3}
    assert status["result"]["backend"] == "replicate"
    assert 0 <= status["result"]["cost_usd"] <= plan.max_cost_usd
    # a run over the cap fails inside the job, with the cap's error
    dear = model_backend.RemotePlan("replicate", "sam2.1-large", 5.0, 1.0)
    failed = jobs.job_status(jobs.start_job("sam-dear", backend.run, dear, {}))
    for _ in range(200):
        failed = jobs.job_status(failed["id"])
        if failed["state"] != "running":
            break
        time.sleep(0.01)
    assert failed["state"] == "failed" and "max_cost_usd" in failed["error"]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.01, None, "1.0", True])
def test_remote_plan_refuses_unusable_costs(bad):
    with pytest.raises(InvalidAddress):
        model_backend.RemotePlan("replicate", "m", bad, 1.0)
    with pytest.raises(InvalidAddress):
        model_backend.RemotePlan("replicate", "m", 0.1, bad)


def test_backend_status_reports_booleans_only():
    status = model_backend.backend_status()
    assert status["local"] == {"runs": True, "configured": True}
    assert status["runpod"] == {"runs": False, "configured": False}
    assert all(isinstance(v, bool) for row in status.values() for v in row.values())


# --- doctor and the MCP side ------------------------------------------------------------------------


def test_doctor_prints_machine_and_models_sections(monkeypatch, capsys):
    monkeypatch.setattr(doctor, "run_checks", lambda: [doctor.Check("a", "ok", "x")])
    fake = profile(
        "mps",
        8,
        chip="Apple M1",
        extras={"sam": True},
        ram_available_gb=6.5,
        disk_free_gb=80.0,
        cache_dir="/models",
    )
    monkeypatch.setattr(machine, "detect_profile", lambda *a: fake)
    assert doctor.main([]) == 0
    out = capsys.readouterr().out
    assert "\nMachine\n" in out and "tier: light (8 GB of model memory)" in out
    assert "device: mps (Apple GPU, shares the 8 GB of unified memory)" in out
    assert (
        "memory: 8 GB total, 6.5 GB free now" in out and "80 GB free where models are cached" in out
    )
    assert "\nModels\n" in out and "extras installed: sam;" in out
    assert "runs comfortably:" in out and "runs with a warning:" in out
    assert (
        "cutout -> birefnet-lite (about 0.2 s/frame, measured on Apple M4 Pro): BiRefNet lite peaks at about 4.2 GB"
        in out
    )
    assert out.count("remote runs (coming later)") == 1 and "remote run would" not in out
    assert "install: pip install 'cutmaster-ai[" in out


def test_doctor_json_carries_machine_and_models(monkeypatch, capsys):
    monkeypatch.setattr(doctor, "run_checks", lambda: [doctor.Check("a", "ok", "x")])
    monkeypatch.setattr(machine, "detect_profile", lambda *a: CUDA_24)
    assert doctor.main(["--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["machine"]["tier"] == "heavy" and data["machine"]["device"] == "cuda"
    assert data["models"]["tier"] == "heavy" and data["models"]["comfortable"]


def test_doctor_survives_an_unreadable_machine(monkeypatch, capsys):
    def boom(*a):
        raise RuntimeError("sysctl exploded")

    monkeypatch.setattr(doctor, "run_checks", lambda: [doctor.Check("a", "ok", "x")])
    monkeypatch.setattr(machine, "detect_profile", boom)
    assert doctor.main([]) == 0
    assert "could not be read: RuntimeError: sysctl exploded" in capsys.readouterr().out


def test_doctor_resource_and_runtime_status_carry_the_machine(monkeypatch):
    from cutmaster_ai import resources

    monkeypatch.setattr(doctor, "run_checks", lambda: [doctor.Check("a", "ok", "x")])
    monkeypatch.setattr(machine, "detect_profile", lambda *a: M1_16)
    data = json.loads(resources.resource_doctor())
    assert data["machine"]["tier"] == "standard" and "models" in data and data["ok"] is True

    monkeypatch.setattr(_project, "get_resolve", lambda: None)
    _project._machine_cache.clear()
    status = json.loads(_project.cutmaster_runtime_status())
    _project._machine_cache.clear()
    assert status["connected"] is False
    assert status["machine"] == {
        "tier": "standard",
        "device": "mps",
        "chip": "Apple M1",
        "ram_gb": 16.0,
        "gpu_memory_gb": None,
        "with_warnings": [],
        "not_recommended": [],
        "warnings": [],
    }


# --- review fixes: nominal memory, paths, versions, platforms -----------------------------------


@pytest.mark.parametrize(
    "reported, nominal",
    [(15.5, 16), (7.6, 8), (31.3, 32), (62.5, 64), (36.0, 36), (10.0, 10), (14.0, 14.0), (0, 0)],
)
def test_reported_memory_is_taken_as_the_installed_size(reported, nominal):
    assert machine.nominal_gb(reported) == nominal


def _linux(mem_kb, **kw):
    return FakeProbes(
        system="Linux",
        mach="x86_64",
        files={"/proc/meminfo": f"MemTotal: {mem_kb} kB\nMemAvailable: {mem_kb // 2} kB\n"},
        **kw,
    )


def test_a_16gb_linux_box_is_standard_like_a_16gb_mac():
    p = machine.detect_profile(_linux(int(15.5 * 1024**2)))
    assert p.ram_reported_gb == 15.5 and p.ram_total_gb == 16 and p.tier == "standard"
    rec = model_advice.recommend(p, "cutout")
    # no accelerator here: the ONNX route (the torch rows need an mps or cuda device), comfortable
    # at 16 GB where the 16 GB Mac runs lite through PyTorch
    assert rec["use"] == "birefnet-lite-onnx" and rec["verdict"] == "ok"
    tiny = machine.detect_profile(_linux(int(7.6 * 1024**2)))
    assert tiny.ram_total_gb == 8 and tiny.tier == "light"
    assert model_advice.recommend(tiny, "segment")["use"] is not None


def test_reports_never_carry_the_home_folder(monkeypatch):
    home = str(Path.home())
    fake = profile("mps", 16, cache_dir=home + "/.cache/huggingface/hub")
    assert fake.to_dict()["cache_dir"] == "~/.cache/huggingface/hub"
    assert machine.display_path("/u/al/x", "/u/alice") == "/u/al/x"  # not a prefix
    assert machine.display_path("/u/alice/x", "/u/alice") == "~/x"
    assert machine.display_path("/u/alice", "/u/alice") == "~"
    monkeypatch.setattr(doctor, "run_checks", lambda: [])
    monkeypatch.setattr(machine, "detect_profile", lambda *a: fake)
    text = json.dumps(doctor.machine_report())
    assert home not in text


def test_unreadable_memory_is_an_unknown_tier_not_a_light_one():
    p = machine.detect_profile(FakeProbes(system="Linux", mach="x86_64"))
    assert (
        p.ram_total_gb == 0
        and p.tier == "unknown"
        and any("could not be read" in n for n in p.notes)
    )
    assert model_advice.recommend(p, "beats")["verdict"] == "ok"  # too small for memory to matter
    seg = model_advice.recommend(p, "segment")
    assert seg["verdict"] == "warn" and "could not be read" in seg["models"][0]["reason"]
    report = model_advice.models_report(p)
    # Silero VAD and the song sections have no weights and a few MB of memory: negligible, so comfortable
    assert {r["feature"] for r in report["comfortable"]} == {"speech_vad", "sections"}
    assert (
        "beats" in report["unjudged"]
    )  # Beat This! downloads weights and peaks at 1.4 GB: not negligible
    assert {"segment", "shot_cuts"} <= set(
        report["unjudged"]
    )  # OmniShotCut downloads: not negligible and not report["with_warnings"]
    text = doctor.format_machine(doctor.machine_report(p))
    assert "tier: unknown (memory could not be read)" in text and "memory: unknown" in text
    assert "memory: 0 GB" not in text and text.count("cannot be judged") == 0
    assert text.count("not judged, because the memory could not be read") == 1


def test_a_missing_vm_stat_leaves_free_memory_unknown():
    p = machine.detect_profile(
        FakeProbes(
            cmds={
                "sysctl -n hw.memsize": str(16 * 1024**3),
                "sysctl -n machdep.cpu.brand_string": "Apple M1\n",
            }
        )
    )
    assert p.ram_total_gb == 16 and p.ram_available_gb is None and p.device == "mps"


@pytest.mark.parametrize(
    "smi", [None, "", "No devices were found\n", "NVIDIA RTX, [N/A]\n", "garbage"]
)
def test_nvidia_smi_failing_or_garbage_means_cpu(smi):
    cmd = "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits"
    p = machine.detect_profile(_linux(8 * 1024**2, cmds={cmd: smi} if smi is not None else {}))
    assert p.device == "cpu" and p.gpu_name is None


def test_nvidia_smi_skips_a_bad_line_and_keeps_the_good_one():
    cmd = "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits"
    p = machine.detect_profile(_linux(32 * 1024**2, cmds={cmd: "Broken, [N/A]\nRTX 3080, 10240\n"}))
    assert (p.device, p.gpu_name, p.gpu_memory_gb, p.tier) == ("cuda", "RTX 3080", 10.0, "standard")


def test_a_cpu_only_torch_on_a_cuda_machine_means_cpu_and_a_note():
    cmd = "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits"
    p = machine.detect_profile(
        _linux(32 * 1024**2, cmds={cmd: "RTX 4090, 24564\n"}, versions={"torch": "2.6.0+cpu"})
    )
    assert (
        p.device == "cpu" and p.gpu_memory_gb == 24 and any("is a CPU build" in n for n in p.notes)
    )


def test_intel_mac_cannot_install_the_torch_extras_and_they_stay_out_of_the_install_line():
    p = machine.detect_profile(
        FakeProbes(
            mach="x86_64",
            cmds={
                "sysctl -n hw.memsize": str(32 * 1024**3),
                "sysctl -n machdep.cpu.brand_string": "Intel(R) Core(TM) i9\n",
                "sysctl -n sysctl.proc_translated": "0\n",
            },
        )
    )
    assert p.device == "cpu" and set(p.extras_unavailable) == {
        "sam",
        "sam3",
        "depth",
        "search",
        "describe",
        "shots",
        "cutout-torch",
        "beats-model",
        "stems",
        "diarize",
        "reframe",
        "body",
        "body3d",
    }
    rec = model_advice.recommend(p, "segment")
    assert rec["use"] is None and "Intel Mac" in rec["models"][0]["reason"]
    report = model_advice.models_report(p)
    install = report["install"]["comfortable"] or ""
    assert not any(x in install for x in ("sam", "depth", "search", "shots"))
    assert "cutout" in install and "beats" in install
    assert "extra unavailable: [sam]" in doctor.format_machine(
        {"machine": p.to_dict(), "models": report}
    )


def test_windows_reads_memory_and_the_chip_from_the_environment():
    p = machine.detect_profile(
        FakeProbes(
            system="Windows",
            mach="AMD64",
            env={"PROCESSOR_IDENTIFIER": "Intel64 Family 6 Model 140"},
            win_mem=(int(15.8 * 1024**3), 6 * 1024**3),
        )
    )
    assert (p.os, p.arch, p.chip) == ("windows", "x86_64", "Intel64 Family 6 Model 140")
    assert p.ram_total_gb == 16 and p.ram_available_gb == 6 and p.tier == "standard"
    failed = machine.detect_profile(FakeProbes(system="Windows", mach="AMD64"))
    assert failed.tier == "unknown"


def test_an_extra_below_its_floor_is_not_installed():
    modules = {"torch", "torchvision", "transformers", "accelerate", "PIL", "numpy"}
    p = machine.detect_profile(
        FakeProbes(
            modules=modules,
            versions={
                "torch": "2.5.1",
                "torchvision": "0.20",
                "transformers": "4.57.0",
                "accelerate": "1.2",
                "pillow": "11.0",
                "numpy": "2.0",
            },
        )
    )
    assert p.extras["sam"] is True and p.extras["depth"] is True
    assert p.extras["search"] is False and "[search] needs >= 5.19" in p.extra_problems["search"]
    assert p.extras["shots"] is False  # torch 2.5 < 2.6 (and no weights wheel)


def test_requirement_floors_match_pyproject():
    import re

    with open(ROOT / "pyproject.toml", "rb") as fh:
        extras = tomllib.load(fh)["project"]["optional-dependencies"]
    for extra, reqs in machine.EXTRA_REQUIREMENTS.items():
        declared = {}
        for line in extras[extra]:
            m = re.match(r"([A-Za-z0-9_.-]+)\s*(?:>=\s*([\d.]+))?", line)
            declared[m[1].lower()] = m[2]
        for _module, dist, floor in reqs:
            if floor:  # (soundfile has no floor: librosa brings it, so pyproject does not list it)
                assert declared[dist] == floor, (extra, dist)


@pytest.mark.parametrize(
    "env, prefix, kind",
    [
        ({"CLAUDE_PLUGIN_ROOT": "/p"}, "/venv", "plugin"),
        ({}, "/h/.cache/uv/archive-v0/abc", "uvx"),
        ({}, "C:\\Users\\a\\AppData\\Local\\uv\\cache\\archive-v0\\abc", "uvx"),
        ({}, "/h/.local/share/uv/tools/cutmaster-ai", "uv-tool"),
        ({}, "C:\\Users\\a\\AppData\\Roaming\\uv\\tools\\cutmaster-ai", "uv-tool"),
        ({"UV_CACHE_DIR": "/data/ucache"}, "/data/ucache/anything/x", "uvx"),
        ({"UV_TOOL_DIR": "/data/tools"}, "/data/tools/cutmaster-ai", "uv-tool"),
        ({}, "/h/project/.venv", "pip"),
    ],
)
def test_install_advice_follows_how_the_server_was_installed(env, prefix, kind):
    p = machine.detect_profile(FakeProbes(env=env, prefix=prefix))
    assert p.install_kind == kind
    line = model_advice.install_command(["search", "sam"], kind)
    assert line.startswith("pip install") == (kind == "pip")
    assert line.startswith("uv tool install") == (kind == "uv-tool")
    assert ("locked" in line) == (kind == "plugin")
    if kind in ("plugin", "uvx"):  # the extras the plugin already pins stay in the spec
        assert "cutmaster-ai[ai,interchange,qc,sam,search]" in line
    else:
        assert "cutmaster-ai[sam,search]" in line


def test_a_light_machine_gets_the_light_tier_model():
    mac8 = profile("mps", 8, chip="Apple M1")
    assert model_advice.recommend(mac8, "segment")["use"] == "sam2.1-tiny"
    assert model_advice.recommend(mac8, "detect_text")["use"] == "grounding-dino-tiny"
    assert model_advice.recommend(M1_16, "segment")["use"] == "sam2.1-small"


def test_a_cuda_run_is_judged_on_video_memory_not_ram():
    small_card = profile("cuda", 64, vram=4)
    row = next(
        m
        for m in model_advice.recommend(small_card, "segment")["models"]
        if m["id"] == "sam2.1-small"
    )
    assert row["verdict"] == "warn" and row["device"] == "cuda" and "4 GB" in row["reason"]
    tiny_card = profile("cuda", 64, vram=2)
    row = next(
        m
        for m in model_advice.recommend(tiny_card, "segment")["models"]
        if m["id"] == "sam2.1-small"
    )
    assert row["device"] == "cpu"  # too small a card: the CPU, judged on the 64 GB of RAM
    big_card = profile("cuda", 8, vram=24)
    row = next(
        m
        for m in model_advice.recommend(big_card, "segment")["models"]
        if m["id"] == "sam2.1-large"
    )
    assert row["verdict"] == "ok" and row["device"] == "cuda"


def test_disk_warning_only_for_models_that_download():
    full = profile("mps", 36, disk_free_gb=1.0)
    for feature in ("speech_vad",):
        assert not any(
            "model cache" in w
            for w in model_advice.recommend(full, feature)["models"][0]["warnings"]
        )
    assert not model_register.get_model("librosa-beats").downloads
    assert model_register.get_model("beat-this-final0").downloads  # a url row counts as a download
    assert not model_register.get_model("transnetv2").downloads
    assert model_register.get_model("omnishotcut-v1.5").downloads  # the shot_cuts default now
    assert any(
        "model cache" in w
        for w in model_advice.recommend(full, "shot_cuts")["models"][0]["warnings"]
    )
    assert model_register.get_model("siglip2-base").downloads


def test_legacy_hub_cache_variable_is_honoured():
    assert machine.model_cache_dir({"HUGGINGFACE_HUB_CACHE": "/legacy"}) == "/legacy"


def test_runtime_status_machine_is_cached_for_a_minute(monkeypatch):
    calls = []
    monkeypatch.setattr(machine, "detect_profile", lambda *a: calls.append(1) or M1_16)
    _project._machine_cache.clear()
    first = _project._machine_summary()
    assert _project._machine_summary() == first and len(calls) == 1
    _project._machine_cache["at"] -= 61
    _project._machine_summary()
    assert len(calls) == 2
    _project._machine_cache.clear()


# --- second round: errors, tiers by device, reasons, paths -----------------------------------------


def test_cap_and_backend_errors_carry_the_instruction_in_the_message():
    """In the default error mode a tool returns only the message, so the message holds the instruction."""
    from cutmaster_ai.errors import safe_resolve_call

    def outcome(fn):
        try:
            return str(fn())
        except Exception as exc:  # noqa: BLE001 - either error mode is fine; the text is the point
            return str(exc)

    @safe_resolve_call(gate=False)
    def over():
        model_backend.RemotePlan("replicate", "m", 5, 1).ensure_within_cap()

    @safe_resolve_call(gate=False)
    def remote():
        model_backend.require_backend("runpod")

    text = outcome(over)
    assert "ask the user to approve about $5.00" in text and "Do not change max_cost_usd" in text
    text = outcome(remote)
    assert "not available yet" in text and "backend='local'" in text


@pytest.mark.parametrize(
    "amount, text", [(0.004, "under $0.01"), (0.01, "$0.01"), (1.2, "$1.20"), (0, "$0.00")]
)
def test_tiny_costs_are_not_shown_as_zero(amount, text):
    assert model_backend.usd_text(amount) == text
    plan = model_backend.RemotePlan("replicate", "m", amount, 0.0001) if amount else None
    if plan and amount > 0.0001:
        with pytest.raises(ConfirmationRequired) as err:
            plan.ensure_within_cap()
        assert text in str(err.value)


@pytest.mark.parametrize("bad", [5, ["local"], {"a": 1}, 1.5, b"local"])
def test_a_backend_that_is_not_a_string_is_invalid(bad):
    with pytest.raises(InvalidAddress):
        model_backend.require_backend(bad)


def test_a_cpu_model_is_judged_on_ram_not_on_a_small_card():
    for ram, verdict in ((32, "ok"), (16, "warn")):
        box = profile("cuda", ram, vram=6)
        rec = model_advice.recommend(box, "cutout")
        row = next(
            m for m in rec["models"] if m["id"] == "birefnet-onnx"
        )  # the ONNX route is CPU only
        assert row["verdict"] == verdict
        assert row["device"] == "cpu" and row["tier"] == "standard" and row["tier_fits"]
        assert rec["use"] == "birefnet-lite" and rec["verdict"] == "ok"  # lite on the 6 GB card
    assert model_advice.recommend(profile("cuda", 64, vram=6), "cutout")["verdict"] == "ok"


def test_the_real_reason_leads_and_remote_is_mentioned_once():
    intel = machine.detect_profile(
        FakeProbes(
            mach="x86_64",
            cmds={
                "sysctl -n hw.memsize": str(16 * 1024**3),
                "sysctl -n machdep.cpu.brand_string": "Intel(R) Core(TM) i7\n",
                "sysctl -n sysctl.proc_translated": "0\n",
            },
        )
    )
    seg = model_advice.recommend(intel, "segment")
    assert seg["use"] is None and "Intel Mac" in seg["remote"]["reason"]
    assert "remote run" not in seg["remote"]["reason"]
    report = model_advice.models_report(intel)
    text = doctor.format_machine({"machine": intel.to_dict(), "models": report})
    assert "segment -> none: SAM 2.1 tiny" in text or "segment -> none: SAM 2.1 small" in text
    assert "PyTorch publishes no macOS Intel build" in text
    assert text.count("remote run") == 1
    voice = model_advice.recommend(intel, "speech_vad")
    assert voice["remote"]["better"] is False and "remote" not in voice["remote"]["reason"]
    assert model_advice.recommend(intel, "beats")["remote"]["better"] is False


def test_rosetta_is_treated_like_an_intel_mac():
    p = machine.detect_profile(
        FakeProbes(
            mach="x86_64",
            cmds={
                "sysctl -n hw.memsize": str(32 * 1024**3),
                "sysctl -n machdep.cpu.brand_string": "Apple M2 Pro\n",
                "sysctl -n sysctl.proc_translated": "1\n",
            },
        )
    )
    assert set(p.extras_unavailable) == {
        "sam",
        "sam3",
        "depth",
        "search",
        "describe",
        "shots",
        "cutout-torch",
        "beats-model",
        "stems",
        "diarize",
        "reframe",
        "body",
        "body3d",
    }
    assert "Rosetta" in p.extras_unavailable["sam"] and any("arm64 Python" in n for n in p.notes)
    install = model_advice.models_report(p)["install"]["comfortable"] or ""
    assert not any(x in install for x in ("sam", "depth", "search", "shots"))


def test_a_gpu_that_torch_cannot_use_is_named_in_the_device_line():
    cmd = "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits"
    p = machine.detect_profile(
        _linux(
            32 * 1024**2,
            cmds={cmd: "NVIDIA RTX 4090, 24564\n"},
            versions={"torch": "2.6.0"},
            torch_cuda=False,
        )
    )
    assert p.device == "cpu" and p.gpu_name == "NVIDIA RTX 4090"
    text = doctor.format_machine(doctor.machine_report(p))
    assert "device: cpu (GPU found: NVIDIA RTX 4090; torch is a CPU build" in text
    with_cuda = machine.detect_profile(
        _linux(
            32 * 1024**2,
            cmds={cmd: "NVIDIA RTX 4090, 24564\n"},
            versions={"torch": "2.6.0"},
            torch_cuda=True,
        )
    )
    assert with_cuda.device == "cuda"
    no_torch = machine.detect_profile(_linux(32 * 1024**2, cmds={cmd: "NVIDIA RTX 4090, 24564\n"}))
    assert no_torch.device == "cuda"  # torch not installed: nothing says it is a CPU build


def test_the_torch_cuda_probe_reads_the_file_list_without_importing(monkeypatch):
    import importlib.metadata as md

    class F(str):
        pass

    monkeypatch.setattr(
        md, "files", lambda name: [F("torch/lib/torch_cpu.dll"), F("torch/__init__.py")]
    )
    assert machine.Probes().torch_has_cuda() is False
    monkeypatch.setattr(md, "files", lambda name: [F("torch\\lib\\torch_cuda.dll")])
    assert machine.Probes().torch_has_cuda() is True
    monkeypatch.setattr(md, "files", lambda name: (_ for _ in ()).throw(md.PackageNotFoundError()))
    assert machine.Probes().torch_has_cuda() is None


def test_other_checks_and_the_error_fallback_carry_no_home_folder(monkeypatch, capsys):
    home = str(Path.home())
    checks = [
        doctor.Check("client config: x", "ok", f"{home}/Library/claude_desktop_config.json"),
        doctor.Check("y", "warn", f"{home}x/keep", fix=f"edit {home}/a"),
    ]
    monkeypatch.setattr(doctor, "run_checks", lambda: checks)
    monkeypatch.setattr(
        machine, "detect_profile", lambda *a: (_ for _ in ()).throw(RuntimeError(f"bad {home}/x"))
    )
    assert doctor.main(["--json"]) == 0
    out = capsys.readouterr().out
    assert home + "/" not in out and f"{home}x/keep" in out  # only a whole home path is replaced
    assert "~/Library/claude_desktop_config.json" in out
    assert doctor.main([]) == 0
    assert home + "/" not in capsys.readouterr().out


def test_speed_and_warnings_reach_doctor_and_runtime_status(monkeypatch, capsys):
    tight = profile(
        "mps", 8, chip="Apple M1", ram_available_gb=2.0, disk_free_gb=1.0, extras={"cutout": True}
    )
    report = model_advice.models_report(tight)
    row = next(r for r in report["with_warnings"] if r["feature"] == "cutout")
    assert row["speed"] == "about 0.2 s/frame, measured on Apple M4 Pro"
    assert any("free right now" in w for w in row["warnings"])
    text = doctor.format_machine(doctor.machine_report(tight))
    assert "      ! only 2 GB of memory is free right now" in text and "0.2 s/frame" in text
    monkeypatch.setattr(machine, "detect_profile", lambda *a: tight)
    _project._machine_cache.clear()
    summary = _project._machine_summary()
    _project._machine_cache.clear()
    assert "cutout" in summary["with_warnings"] and any(
        "free right now" in w for w in summary["warnings"]
    )


def test_a_laptop_that_reports_14_of_16_gb_counts_as_16_for_ram_only():
    assert machine.nominal_gb(14.0, machine._NOMINAL_FLOOR_RAM) == 16
    assert machine.nominal_gb(14.0) == 14.0  # VRAM keeps the strict band
    assert machine.nominal_gb(13.0, machine._NOMINAL_FLOOR_RAM) == 13.0  # too far under to be a 16
    assert machine.nominal_gb(16.0, machine._NOMINAL_FLOOR_RAM) == 16  # exact sizes never move up
    assert machine.nominal_gb(36.0, machine._NOMINAL_FLOOR_RAM) == 36
    assert machine.nominal_gb(48.0, machine._NOMINAL_FLOOR_RAM) == 48
    assert machine.nominal_gb(5000) == 5000
    p = machine.detect_profile(_linux(int(14.0 * 1024**2)))
    assert p.ram_total_gb == 16 and p.tier == "standard"


def test_every_pyproject_floor_of_a_model_extra_is_in_the_requirements():
    import re

    with open(ROOT / "pyproject.toml", "rb") as fh:
        extras = tomllib.load(fh)["project"]["optional-dependencies"]
    for extra, reqs in machine.EXTRA_REQUIREMENTS.items():
        dists = {dist for _, dist, _ in reqs}
        for line in extras[extra]:
            m = re.match(r"([A-Za-z0-9_.-]+)\s*>=", line)
            if m:
                assert m[1].lower() in dists, (extra, m[1])
