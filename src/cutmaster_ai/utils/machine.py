"""What this machine can run: OS, chip, device, memory, disk, installed extras, and a tier.

``detect_profile()`` reads the facts that decide which local models are comfortable (L7 model
foundation; ``utils.model_register`` and ``utils.model_advice`` use them). It is fast (a few
milliseconds of ``sysctl``/``vm_stat``, ``/proc`` or ``nvidia-smi``), offline, and imports no heavy
module: torch is never imported, the optional extras are found with ``find_spec`` and their
versions read from package metadata. Nothing is cached, so a profile is as fresh as the call;
memory that is free right now is read each time.

Every environment-dependent fact goes through a ``Probes`` object, so tests fake a whole machine.

Memory is reported as a *nominal* size. An operating system reports less than is installed (a 16 GB
Linux or Windows box shows about 15.5 GB, an 8 GB one about 7.6 GB), so a figure just under a common
size (``COMMON_GB``) is taken as that size before any tier or verdict is worked out: within 8 % for a
graphics card's VRAM (which is reported exactly), within 15 % for RAM, because a laptop's integrated
GPU reserves a share (a 16 GB laptop reports about 14 GB). For RAM the wider band is safe: the
nominal size only moves a machine up when it is within a sixth of the next size, the recommended
figures in the register carry that much headroom, and the free memory is still reported as read.
The reported figure is kept as ``ram_reported_gb``.

Tiers (``tier_of``). The number that matters is *model memory*: the memory a model can use.

* Apple silicon (``mps``): unified memory is GPU memory, so it is the machine's total RAM.
* NVIDIA (``cuda``): the card's VRAM (the largest card when there are several).
* Anything else (``cpu``): the machine's total RAM.

``TIER_FROM_GB`` holds the thresholds, the one place to change them:

======  ================  ================  =========================================================
device  standard from     heavy from        why
======  ================  ================  =========================================================
mps     16 GB             32 GB             8 GB cannot hold a 1 GB model beside Resolve; the
                                            cutout (lite, PyTorch fp16) peaks at 4.2 GB and the
                                            full model at 6.5 GB, so 8 GB runs it with a warning
                                            and 16 GB is comfortable
cuda    8 GB              16 GB             8 GB holds the small and base models; the large ones
                                            (a few GB of weights plus activations) want 16 GB
cpu     16 GB             never             no accelerator: large models would run at seconds a
                                            frame, so the best a CPU-only machine gets is standard
======  ================  ================  =========================================================

``light`` runs the small defaults (and anything that is not a neural net: the VAD and the beats);
``standard`` runs every default CutMaster ships; ``heavy`` also runs the large sizes and is where
the bigger models planned for later belong. ``unknown`` is a machine whose memory could not be read.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import platform
import re
import shutil
import sys
from dataclasses import asdict, dataclass, field

from . import proc

__all__ = [
    "COMMON_GB",
    "EXTRA_MODULES",
    "EXTRA_REQUIREMENTS",
    "TIERS",
    "TIER_FROM_GB",
    "MachineProfile",
    "Probes",
    "detect_profile",
    "display_path",
    "display_text",
    "model_cache_dir",
    "nominal_gb",
    "tier_of",
]

TIERS = ("light", "standard", "heavy")

#: device -> (GB of model memory where ``standard`` starts, where ``heavy`` starts or None).
TIER_FROM_GB: dict[str, tuple[float, float | None]] = {
    "mps": (16, 32),
    "cuda": (8, 16),
    "cpu": (16, None),
}

#: Memory sizes that are sold: a reported figure just under one of these is that size.
COMMON_GB = (1, 2, 3, 4, 6, 8, 10, 11, 12, 16, 18, 20, 24, 32, 36, 40, 48, 64, 80, 96, 128)
COMMON_GB += (192, 256, 384, 512, 768, 1024)
#: How far under a common size a reported figure may be and still count as it: VRAM, then RAM.
_NOMINAL_FLOOR = 0.92
_NOMINAL_FLOOR_RAM = 0.85
_NOMINAL_CEIL = 1.03

#: Optional extra -> ``(module, distribution, minimum version or None)`` for what it installs. The
#: minimums are the floors in ``pyproject.toml`` (a test compares them), so ``transformers`` 4.x
#: does not count as the ``search`` extra, which needs 5.0.
EXTRA_REQUIREMENTS: dict[str, tuple[tuple[str, str, str | None], ...]] = {
    "sam": (
        ("torch", "torch", "2.4"),
        ("torchvision", "torchvision", "0.19"),
        ("transformers", "transformers", "4.56"),
        ("accelerate", "accelerate", "1.0"),
        ("PIL", "pillow", "10.0"),
        ("numpy", "numpy", "1.26"),
    ),
    "sam3": (
        ("torch", "torch", "2.4"),
        ("torchvision", "torchvision", "0.19"),
        ("transformers", "transformers", "5.0"),  # Sam3VideoModel first ships in 5.0.0
        ("scipy", "scipy", "1.11"),  # connected components for CutMaster's cv-utils stand-in
        ("PIL", "pillow", "10.0"),
        ("numpy", "numpy", "1.26"),
        (
            "huggingface_hub",
            "huggingface-hub",
            "2.4",
        ),  # try_to_load_from_cache for every needed file
    ),
    "depth": (
        ("torch", "torch", "2.4"),
        ("torchvision", "torchvision", "0.19"),
        ("transformers", "transformers", "4.46"),
        ("PIL", "pillow", "10.0"),
        ("numpy", "numpy", "1.26"),
    ),
    "search": (
        ("torch", "torch", "2.4"),
        ("torchvision", "torchvision", "0.19"),
        ("transformers", "transformers", "5.19"),
        ("PIL", "pillow", "10.0"),
        ("numpy", "numpy", "1.26"),
    ),
    "describe": (
        ("torch", "torch", "2.4"),
        ("torchvision", "torchvision", "0.19"),
        ("transformers", "transformers", "5.19"),
        ("PIL", "pillow", "10.0"),
        ("numpy", "numpy", "1.26"),
    ),
    "cutout": (
        ("onnxruntime", "onnxruntime", "1.20"),
        ("huggingface_hub", "huggingface-hub", "0.25"),
        ("PIL", "pillow", "10.0"),
        ("numpy", "numpy", "1.26"),
    ),
    # the PyTorch route of ``cutout`` (pyproject: ``cutout`` installs it where a torch wheel exists)
    "cutout-torch": (
        ("torch", "torch", "2.8"),
        ("torchvision", "torchvision", "0.23"),
        ("safetensors", "safetensors", "0.4"),
        ("huggingface_hub", "huggingface-hub", "0.25"),
        ("PIL", "pillow", "10.0"),
        ("numpy", "numpy", "1.26"),
    ),
    "shots": (
        ("torch", "torch", "2.6"),
        ("torchvision", "torchvision", "0.19"),
        ("huggingface_hub", "huggingface-hub", "0.25"),
        ("numpy", "numpy", "1.26"),
        ("transnetv2_pytorch", "transnetv2-pytorch", None),
    ),
    "vad": (("pysilero_vad", "pysilero-vad", "3.4"),),
    "beats": (
        ("numpy", "numpy", "1.26"),
        ("librosa", "librosa", "0.10"),
        ("soundfile", "soundfile", None),
    ),
    # the Beat This! part of ``beats`` (pyproject: ``beats`` installs it where a torch wheel exists)
    "beats-model": (
        ("torch", "torch", "2.6"),
        ("einops", "einops", "0.7"),
        ("rotary_embedding_torch", "rotary-embedding-torch", "0.6"),
    ),
    "stems": (
        ("torch", "torch", "2.4"),
        ("demucs", "demucs", None),  # pinned with == in pyproject
        ("safetensors", "safetensors", "0.4"),
        ("huggingface_hub", "huggingface-hub", "0.25"),
        ("soundfile", "soundfile", "0.12"),
        ("numpy", "numpy", "1.26"),
    ),
    "diarize": (
        ("pyannote.audio", "pyannote.audio", None),  # pinned with == in pyproject; brings torch
        ("huggingface_hub", "huggingface-hub", "0.25"),
        ("soundfile", "soundfile", "0.12"),
        ("numpy", "numpy", "1.26"),
    ),
    "reframe": (
        ("torch", "torch", "2.4"),
        ("torchvision", "torchvision", "0.19"),
        ("rfdetr", "rfdetr", None),  # pinned with == in pyproject
        ("trackers", "trackers", "2.7"),
        ("supervision", "supervision", None),  # pinned with == in pyproject
        ("cv2", "opencv-python", "4.10"),
        ("PIL", "pillow", "10.0"),
        ("numpy", "numpy", "1.26"),
    ),
    # 2D body pose: ViTPose through transformers on top of the reframe detector and tracker
    "body": (
        ("torch", "torch", "2.4"),
        ("torchvision", "torchvision", "0.19"),
        ("transformers", "transformers", "4.56"),
        ("huggingface_hub", "huggingface-hub", "0.25"),
        ("rfdetr", "rfdetr", None),  # pinned with == in [reframe]
        ("trackers", "trackers", None),
        ("cv2", "opencv-python", None),
        ("PIL", "pillow", "10.0"),
        ("numpy", "numpy", "1.26"),
    ),
    # 3D body fit: SAM 3D Body's own code on top of the body extra, and a headless OpenGL renderer
    "body3d": (
        ("torch", "torch", "2.4"),
        ("scipy", "scipy", "1.11"),
        ("moderngl", "moderngl", "5.12"),
        ("cv2", "opencv-python", None),
        ("yacs", "yacs", "0.1.8"),
        ("roma", "roma", "1.5"),
        ("einops", "einops", "0.8"),
        ("timm", "timm", "1.0"),
        ("omegaconf", "omegaconf", "2.3"),
        ("pytorch_lightning", "pytorch-lightning", "2.5"),
        ("braceexpand", "braceexpand", "0.1.7"),
        ("numpy", "numpy", "1.26"),
    ),
}
EXTRA_MODULES: dict[str, tuple[str, ...]] = {
    extra: tuple(module for module, _, _ in reqs) for extra, reqs in EXTRA_REQUIREMENTS.items()
}
#: Extras that need PyTorch at a version no macOS Intel wheel exists for.
_TORCH_EXTRAS = (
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
)

_GB = 1024**3
_APPLE = re.compile(r"Apple M(\d+)")


def nominal_gb(reported: float, floor: float = _NOMINAL_FLOOR) -> float:
    """The installed size a reported memory figure stands for (15.5 -> 16, 7.6 -> 8); 0 stays 0.

    ``floor`` is how far under a size the figure may be (0.92 for VRAM, ``_NOMINAL_FLOOR_RAM`` for RAM).
    """
    if reported <= 0:
        return 0.0
    size = next(
        (s for s in COMMON_GB if s * _NOMINAL_CEIL >= reported), None
    )  # the size that covers it
    if size is not None and reported >= size * floor:
        return float(size)
    return round(reported, 1)


def _version_tuple(version: str) -> tuple[int, ...]:
    parts = []
    for piece in version.split("."):
        m = re.match(r"\d+", piece)
        if not m:
            break
        parts.append(int(m[0]))
    return tuple(parts)


@dataclass
class MachineProfile:
    """One machine's facts. ``tier`` and ``model_memory_gb`` are computed from them."""

    os: str  # macos | linux | windows | the platform name
    arch: str  # arm64 | x86_64
    chip: str  # "Apple M4 Pro", a CPU model name, or ""
    device: str  # mps | cuda | cpu: what torch would use here
    ram_total_gb: float  # nominal (see ``nominal_gb``); 0.0 when it could not be read
    ram_reported_gb: float = 0.0  # what the operating system reported
    ram_available_gb: float | None = None  # what is free right now (changes minute to minute)
    gpu_name: str | None = None  # a CUDA card; None on Apple silicon (the GPU is the chip)
    gpu_memory_gb: float | None = None  # a CUDA card's VRAM, nominal
    apple_generation: int | None = None  # 4 for an M4
    disk_free_gb: float | None = None  # free in the model cache's volume
    cache_dir: str = ""
    cpu_count: int = 1
    extras: dict[str, bool] = field(default_factory=dict)  # installed, at a high enough version
    extra_problems: dict[str, str] = field(default_factory=dict)  # installed but too old: why
    extras_unavailable: dict[str, str] = field(default_factory=dict)  # cannot install here: why
    install_kind: str = "pip"  # pip | uvx | plugin: how the running server was installed
    notes: list[str] = field(default_factory=list)

    @property
    def model_memory_gb(self) -> float:
        """The memory a model can use: VRAM on CUDA, else RAM (unified memory on Apple silicon)."""
        if self.device == "cuda":
            return self.gpu_memory_gb or 0.0
        return self.ram_total_gb

    @property
    def tier(self) -> str:
        return tier_of(self.device, self.model_memory_gb)

    def to_dict(self) -> dict:
        out = asdict(self)
        out["cache_dir"] = display_path(self.cache_dir)
        out["model_memory_gb"] = round(self.model_memory_gb, 1)
        out["tier"] = self.tier
        return out


def tier_of(device: str, model_memory_gb: float) -> str:
    """``light``, ``standard`` or ``heavy`` for a device class and its model memory in GB.

    ``unknown`` when the memory is 0 (it could not be read).
    """
    if model_memory_gb <= 0:
        return "unknown"
    standard, heavy = TIER_FROM_GB.get(device, TIER_FROM_GB["cpu"])
    if heavy is not None and model_memory_gb >= heavy:
        return "heavy"
    return "standard" if model_memory_gb >= standard else "light"


def display_path(path: str, home: str | None = None) -> str:
    """``path`` with the home folder written as ``~``, so a report never carries a user name."""
    home = home or os.path.expanduser("~")
    if home and home != os.sep and (path == home or path.startswith(home.rstrip(os.sep) + os.sep)):
        return "~" + path[len(home.rstrip(os.sep)) :]
    return path


def display_text(text: str, home: str | None = None) -> str:
    """``text`` with every path under the home folder written with ``~``.

    The home folder only counts as a whole path: ``/Users/alice`` inside ``/Users/alicex`` stays.
    """
    home = (home or os.path.expanduser("~")).rstrip("/\\")
    if not home:
        return text
    return re.sub(re.escape(home) + r"(?![\w.-])", "~", text)


def model_cache_dir(env: dict | None = None) -> str:
    """Where model weights land: ``CUTMASTER_MODEL_CACHE``, else the Hugging Face hub cache."""
    env = os.environ if env is None else env
    for key in ("CUTMASTER_MODEL_CACHE", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        if env.get(key):
            return os.path.expanduser(env[key])
    home = env.get("HF_HOME") or os.path.join(
        env.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "huggingface"
    )
    return os.path.join(os.path.expanduser(home), "hub")


# --------------------------------------------------------------------------
# Probes (everything environment-dependent)
# --------------------------------------------------------------------------


class Probes:
    """Environment access. Subclass in tests."""

    def system(self) -> str:
        return platform.system()

    def machine(self) -> str:
        return platform.machine()

    def environ(self) -> dict:
        return dict(os.environ)

    def prefix(self) -> str:
        return sys.prefix

    def cpu_count(self) -> int:
        return os.cpu_count() or 1

    def run(self, cmd: list[str], timeout: float = 3) -> str | None:
        r = proc.safe_run(cmd, timeout=timeout)
        return r.stdout if r.ok else None

    def read_text(self, path: str) -> str | None:
        try:
            with open(path, errors="replace") as fh:
                return fh.read()
        except OSError:
            return None

    def disk_free_bytes(self, path: str) -> int | None:
        """Free bytes on the volume that holds ``path`` (or its nearest existing parent)."""
        p = os.path.abspath(path)
        while p and not os.path.exists(p) and os.path.dirname(p) != p:
            p = os.path.dirname(p)
        try:
            return shutil.disk_usage(p).free
        except OSError:
            return None

    def windows_memory(self) -> tuple[int, int] | None:
        """``(total, available)`` bytes from ``GlobalMemoryStatusEx``, or None when it fails."""
        try:
            import ctypes

            class _Status(ctypes.Structure):
                _fields_ = [
                    ("length", ctypes.c_ulong),
                    ("load", ctypes.c_ulong),
                    ("total", ctypes.c_ulonglong),
                    ("avail", ctypes.c_ulonglong),
                    ("total_page", ctypes.c_ulonglong),
                    ("avail_page", ctypes.c_ulonglong),
                    ("total_virtual", ctypes.c_ulonglong),
                    ("avail_virtual", ctypes.c_ulonglong),
                    ("avail_extended", ctypes.c_ulonglong),
                ]

            status = _Status()
            status.length = ctypes.sizeof(_Status)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
                return None
            return int(status.total), int(status.avail)
        except Exception:  # noqa: BLE001 - a missing fact, not a failure
            return None

    def find_spec(self, module: str) -> bool:
        try:
            return importlib.util.find_spec(module) is not None
        except (ImportError, ValueError):
            return False

    def torch_has_cuda(self) -> bool | None:
        """Whether the installed torch ships CUDA libraries (read from its file list; torch is not imported).

        None when torch is not installed. PyPI's Windows wheel is a CPU build without a ``+cpu``
        suffix, so the version string alone does not say.
        """
        try:
            files = importlib.metadata.files("torch")
        except importlib.metadata.PackageNotFoundError:
            return None
        if not files:
            return None
        names = {str(f).replace("\\", "/").rsplit("/", 1)[-1] for f in files}
        return bool({"libtorch_cuda.so", "torch_cuda.dll", "libtorch_cuda.dylib"} & names)

    def version(self, dist: str) -> str | None:
        try:
            return importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            return None


# --------------------------------------------------------------------------
# Detection
# --------------------------------------------------------------------------


def _mac_memory(p: Probes) -> tuple[float | None, float | None]:
    """``(total, available)`` GB on macOS: ``hw.memsize`` and free + inactive + speculative + purgeable pages."""
    total = None
    out = p.run(["sysctl", "-n", "hw.memsize"])
    if out and out.strip().isdigit():
        total = int(out.strip()) / _GB
    avail = None
    vm = p.run(["vm_stat"])
    if vm:
        size = re.search(r"page size of (\d+) bytes", vm)
        pages = 0
        for key in ("free", "inactive", "speculative", "purgeable"):
            m = re.search(rf"Pages {key}:\s+(\d+)", vm)
            pages += int(m[1]) if m else 0
        if size and pages:
            avail = pages * int(size[1]) / _GB
    return total, avail


def _linux_memory(p: Probes) -> tuple[float | None, float | None]:
    text = p.read_text("/proc/meminfo") or ""
    found = {k: int(v) * 1024 / _GB for k, v in re.findall(r"^(\w+):\s+(\d+) kB", text, re.M)}
    return found.get("MemTotal"), found.get("MemAvailable")


def _nvidia(p: Probes) -> tuple[str, float] | None:
    """``(name, VRAM GB)`` of the largest NVIDIA card, from ``nvidia-smi``, or None.

    A line that does not read as ``name, MiB`` (``[N/A]``, a driver error) is skipped.
    """
    out = p.run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], timeout=5
    )
    best = None
    for line in (out or "").splitlines():
        name, _, mib = line.rpartition(",")
        if name.strip() and mib.strip().isdigit():
            gb = int(mib.strip()) / 1024
            if best is None or gb > best[1]:
                best = (name.strip(), gb)
    return (best[0], nominal_gb(best[1])) if best else None


def _install_kind(p: Probes, env: dict) -> str:
    """How the running server was installed.

    ``plugin`` (the Claude Code plugin's locked environment), ``uvx`` (a throwaway uv environment),
    ``uv-tool`` (``uv tool install``) or ``pip``. uv's folders are recognised on any OS by the
    ``uv`` folder with ``archive-v*``, ``environments-v*`` or ``tools`` beneath it, or by
    ``UV_CACHE_DIR`` / ``UV_TOOL_DIR`` when those are set.
    """
    if env.get("CLAUDE_PLUGIN_ROOT"):
        return "plugin"
    prefix = p.prefix().replace("\\", "/").rstrip("/")
    low = prefix.lower()
    for var, kind in (("UV_TOOL_DIR", "uv-tool"), ("UV_CACHE_DIR", "uvx")):
        base = (env.get(var) or "").replace("\\", "/").rstrip("/").lower()
        if base and (low == base or low.startswith(base + "/")):
            return kind
    parts = low.split("/")
    if "uv" in parts:
        after = parts[parts.index("uv") + 1 :]
        if after[:1] == ["tools"]:
            return "uv-tool"
        if any(re.match(r"(archive|environments|builds)-v\d+$", part) for part in after):
            return "uvx"
    return "pip"


def _extras(p: Probes) -> tuple[dict[str, bool], dict[str, str]]:
    """``(installed, problems)``: an extra is installed when every module is there at its floor."""
    installed: dict[str, bool] = {}
    problems: dict[str, str] = {}
    for extra, reqs in EXTRA_REQUIREMENTS.items():
        ok = True
        for module, dist, floor in reqs:
            if not p.find_spec(module):
                ok = False
                continue
            have = p.version(dist)
            if floor and have and _version_tuple(have) < _version_tuple(floor):
                ok = False
                problems.setdefault(
                    extra, f"{dist} {have} is installed; [{extra}] needs >= {floor}"
                )
        installed[extra] = ok
    return installed, problems


def detect_profile(probes: Probes | None = None) -> MachineProfile:
    """Read this machine. Never raises: a fact that cannot be read is left out (None or 0)."""
    p = probes or Probes()
    env = p.environ()
    system = p.system()
    arch = {"aarch64": "arm64", "AMD64": "x86_64", "amd64": "x86_64"}.get(p.machine(), p.machine())
    notes: list[str] = []
    unavailable: dict[str, str] = {}
    chip, generation, gpu, total, avail = "", None, None, None, None
    device = "cpu"

    if system == "Darwin":
        os_name = "macos"
        chip = (p.run(["sysctl", "-n", "machdep.cpu.brand_string"]) or "").strip()
        total, avail = _mac_memory(p)
        m = _APPLE.search(chip)
        generation = int(m[1]) if m else None
        translated = (p.run(["sysctl", "-n", "sysctl.proc_translated"]) or "").strip() == "1"
        if chip.startswith("Apple") and arch == "arm64":
            device = "mps"
        elif arch == "x86_64":
            if translated:
                why = (
                    "Python is an Intel (x86_64) build running under Rosetta, and PyTorch publishes "
                    "no macOS Intel build at the version it needs; install an arm64 Python"
                )
                notes.append(
                    "Python is running under Rosetta on an Apple silicon Mac, so torch cannot use the "
                    "GPU; install an arm64 Python (`uv python install 3.12`) to run on mps."
                )
            else:
                why = (
                    "PyTorch publishes no macOS Intel build at the version it needs, so this extra "
                    "cannot be installed on an Intel Mac"
                )
            unavailable = {extra: why for extra in _TORCH_EXTRAS}
    elif system == "Linux":
        os_name = "linux"
        cpu = p.read_text("/proc/cpuinfo") or ""
        m = re.search(r"^model name\s*:\s*(.+)$", cpu, re.M)
        chip = m[1].strip() if m else ""
        total, avail = _linux_memory(p)
    elif system == "Windows":
        os_name = "windows"
        chip = env.get("PROCESSOR_IDENTIFIER", "")
        mem = p.windows_memory()
        total, avail = (mem[0] / _GB, mem[1] / _GB) if mem else (None, None)
    else:
        os_name = system.lower()

    if device == "cpu" and system in ("Linux", "Windows"):
        gpu = _nvidia(p)
        if gpu:
            device = "cuda"
            torch_version = p.version("torch") or ""
            if torch_version.endswith("+cpu") or p.torch_has_cuda() is False:
                device = "cpu"  # a CUDA machine with a CPU-only torch wheel
                notes.append(
                    f"{f'torch {torch_version}'.strip()} is a CPU build, so models will not use "
                    f"the {gpu[0]}; install the CUDA build of torch."
                )

    if not total:
        notes.append("this machine's memory could not be read, so its tier is unknown.")
    cache = model_cache_dir(env)
    free = p.disk_free_bytes(cache)
    extras, problems = _extras(p)
    return MachineProfile(
        os=os_name,
        arch=arch,
        chip=chip,
        device=device,
        ram_total_gb=nominal_gb(total or 0.0, _NOMINAL_FLOOR_RAM),
        ram_reported_gb=round(total or 0.0, 1),
        ram_available_gb=None if avail is None else round(avail, 1),
        gpu_name=gpu[0] if gpu else None,
        gpu_memory_gb=gpu[1] if gpu else None,
        apple_generation=generation,
        disk_free_gb=None if free is None else round(free / _GB, 1),
        cache_dir=cache,
        cpu_count=p.cpu_count(),
        extras=extras,
        extra_problems=problems,
        extras_unavailable=unavailable,
        install_kind=_install_kind(p, env),
        notes=notes,
    )


if __name__ == "__main__":  # pragma: no cover
    import json

    json.dump(detect_profile().to_dict(), sys.stdout, indent=2)
