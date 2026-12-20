"""Split audio into stems with Demucs (D5): vocals, drums, bass, other, and a ``music`` sum.

Reads media; never touches Resolve. ``separate`` decodes a range with ffmpeg (44.1 kHz stereo, the
model's rate), runs HT Demucs over it in chunks and writes one 24-bit WAV per requested stem at
the source's own sample rate, plus a sidecar JSON, into a new folder that did not exist before.
The source is only read, and every file is created exclusively, so nothing can be overwritten.

Model decision (recorded in docs/THIRD_PARTY.md):

* ``demucs`` 4.1.0 (MIT, Meta's Demucs repository, maintained by its author) is the only package
  used; its three published weights are safetensors on Hugging Face (``adefossez/HTDemucs``,
  ``-ft``, ``-6s``), each pinned here to a commit and each file to its SHA-256.
* ``demucs.pretrained.get_model`` is never called: when the Hub fails it falls back to
  ``torch.load(weights_only=False)`` of a pickle from ``dl.fbaipublicfiles.com``, which runs
  whatever the file holds. The loader here reads the pinned files from the local Hugging Face
  cache only (no network in a tool call; ``cutmaster-ai models fetch <id>`` is the download step),
  copies each file to a private folder while checking its SHA-256 (so the bytes that were checked
  are the bytes that load), and checks the safetensors metadata before handing the copy to
  ``demucs.hf.load_safetensors_model``, which imports whatever class the metadata names and calls
  it: the class must be ``demucs.htdemucs.HTDemucs`` (all three pinned files are) and the file may
  carry no ``structure`` (which names more classes to import).
* The device is ``cuda`` when present, else ``mps`` on an Apple machine of the standard tier or
  above, else ``cpu``. Warm, ``mps`` ran 16 to 17x realtime against 3.9x for the CPU on this machine
  (an M4 Pro with other jobs running; the first ``mps`` run of a process is slower).
* ``htdemucs`` separates a voice from instruments. A **sung** music bed lands in the ``vocals``
  stem together with the dialogue (measured: the singer of a 1923 record is in it); every result
  says so.

Install the optional extra: ``pip install 'cutmaster-ai[stems]'``. torch and demucs are imported
only inside the functions that need them.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import tempfile
import threading
import time
from collections.abc import Callable
from typing import Any

from ..errors import InvalidAddress, ResolveError
from . import proc
from .lazy_numpy import np

__all__ = [
    "ALLOWED_CLASSES",
    "DEFAULT_MODEL",
    "DEFAULT_STEMS",
    "MAX_SPAN_S",
    "MODEL_IDS",
    "SAMPLE_RATE",
    "SUNG_WARNING",
    "StemsUnavailable",
    "StemsWeightsRefused",
    "check_disk",
    "check_metadata",
    "decode_window",
    "estimate",
    "load",
    "model_info",
    "pick_device",
    "plan_stems",
    "safe_name",
    "separate",
    "status",
]

SAMPLE_RATE = 44100  # the model's rate
DEFAULT_MODEL = "htdemucs"
DEFAULT_STEMS = ("vocals", "music")
#: The longest span one call separates (a 20 minute stereo float decode is 423 MB, and the four
#: separated sources four times that).
MAX_SPAN_S = 1200.0
OVERLAP = 0.25

#: What a result says about vocals: Demucs separates a voice from instruments, not a speaker from a
#: singer.
SUNG_WARNING = (
    "the vocals stem holds every voice, not only the dialogue: a music bed that is sung puts its "
    "singer in vocals beside the speaker (measured: a 1923 song's singer stayed in it, "
    "dialogue-to-bed ratio only moved from -5.7 to -4.3 dB). For a bed with no lyrics vocals is "
    "the dialogue and music is the bed (measured: dialogue 3.5 dB -> 14.0 dB)"
)

#: Classes the safetensors metadata may name as the model. ``load_safetensors_model`` imports and
#: calls whatever the metadata says, so anything else is refused before the file is loaded. The three
#: pinned files all name this one (checked 2026-12-17); the older ``HDemucs`` and ``Demucs`` classes
#: are not offered.
ALLOWED_CLASSES = frozenset({"demucs.htdemucs.HTDemucs"})

_SOURCES_4 = ("drums", "bass", "other", "vocals")
_SOURCES_6 = ("drums", "bass", "other", "vocals", "guitar", "piano")

#: model name -> the Hugging Face repository, its commit, the bag definition and each weights file
#: with its SHA-256 (the LFS object ids at that commit, read 2026-12-17). ``model_register`` has the
#: same repositories and commits; a test keeps the two in step.
_PINS: dict[str, dict[str, Any]] = {
    "htdemucs": {
        "repo": "adefossez/HTDemucs",
        "revision": "cbc8a9b1a87023b7fd74e7b3412e6321c0eab003",
        "yaml": "htdemucs.yaml",
        "files": {"955717e8": "d9fa14133cfcc034a6758923bb3a8ca9f8dfd0b582134643bbf83f72c17576dd"},
        "sources": _SOURCES_4,
        "register_id": "htdemucs",
    },
    "htdemucs_ft": {
        "repo": "adefossez/HTDemucs-ft",
        "revision": "d74ac89c3a1e874fc78f152555cf4d8533f06cd4",
        "yaml": "htdemucs_ft.yaml",
        "files": {
            "04573f0d": "68854b0d7c2b3274723b5761f6fd9f5aec5f1bcd3f0de7c1669546fdb7871b7c",
            "92cfc3b6": "a241863551f30d01c42bd7b97da40839922ead3acb0f1fcab25682f55b4eeb59",
            "d12395a8": "5b01a97567ae9a3178a6236fb520251045c03eb8834bc8c24a4eec11d6c8fb56",
            "f7e0c4bc": "2c85ab3c62dd6edd8e0b965e38b16fd1cdde357cc25de6b6bc9ce7c83f60925f",
        },
        "sources": _SOURCES_4,
        "register_id": "htdemucs_ft",
    },
    "htdemucs_6s": {
        "repo": "adefossez/HTDemucs-6s",
        "revision": "3c5ee475be622df764938de97e4281a7b07ffa58",
        "yaml": "htdemucs_6s.yaml",
        "files": {"5c90dfd2": "d2a1745f0744721f6b8ca5bf469b67c651ea5ed1b52998cab033b2158609d411"},
        "sources": _SOURCES_6,
        "register_id": "htdemucs_6s",
    },
}
MODEL_IDS = tuple(_PINS)

_LICENCE = "MIT"
_LICENCE_NOTE = (
    "weights published by the MIT-licensed Demucs repository; the Hugging Face cards state no "
    "separate terms; trained on MUSDB18-HQ plus 800 songs (Meta)"
)

_SIG = re.compile(r"[0-9a-f]{8}")


class StemsUnavailable(ResolveError):
    """torch, demucs or the weights are missing, so stems cannot be made."""

    code = "STEMS_UNAVAILABLE"
    category = "not_applied"
    remediation = (
        "Install the optional extra: pip install 'cutmaster-ai[stems]' (torch, demucs, "
        "safetensors, huggingface-hub, soundfile) and ffmpeg. The weights (84 MB for htdemucs) "
        "download once with: cutmaster-ai models fetch htdemucs"
    )


class StemsWeightsRefused(ResolveError):
    """A weights file is not the pinned one, or names code that is not Demucs's; it was not loaded."""

    code = "STEMS_WEIGHTS_REFUSED"
    category = "not_applied"
    remediation = (
        "Delete the file so the pinned one downloads again: cutmaster-ai models fetch <id>"
    )


# ---------------------------------------------------------------------------
# What is installed, which model, which device
# ---------------------------------------------------------------------------


def _missing() -> list[str]:
    names = ("torch", "demucs", "safetensors", "huggingface_hub", "soundfile", "numpy")
    return [n.replace("_", "-") for n in names if importlib.util.find_spec(n) is None]


def _cache_dir() -> str | None:
    """``CUTMASTER_MODEL_CACHE`` when set, else Hugging Face's own cache (where ``models fetch`` puts it)."""
    value = os.environ.get("CUTMASTER_MODEL_CACHE")
    return os.path.expanduser(value) if value else None


def _hub_file(model: str, filename: str) -> str | None:
    """The cached copy of a pinned file, or None. Never touches the network."""
    from huggingface_hub import hf_hub_download

    pin = _PINS[model]
    cache = _cache_dir()
    try:
        return hf_hub_download(
            pin["repo"],
            filename,
            revision=pin["revision"],
            local_files_only=True,
            **({"cache_dir": cache} if cache else {}),
        )
    except Exception:  # noqa: BLE001 - not cached, a broken cache, or no huggingface_hub
        return None


def status() -> dict:
    """What is installed, without importing torch: ``{available, missing, weights_cached}``.

    ``weights_cached`` maps each model name to whether all of its files are in the local cache.
    """
    missing = _missing()
    cached: dict[str, bool] = {}
    if "huggingface-hub" not in missing:
        for name, pin in _PINS.items():
            names = [pin["yaml"], *(f"{sig}.safetensors" for sig in pin["files"])]
            cached[name] = all(_hub_file(name, n) for n in names)
    return {"available": not missing, "missing": missing, "weights_cached": cached}


def require() -> None:
    missing = _missing()
    if missing:
        raise StemsUnavailable(f"{', '.join(missing)} not installed")


def model_info(model: str = "auto") -> dict:
    """The facts a result reports for a model name (``auto`` is ``htdemucs``): id, repo, revision, licence."""
    key = DEFAULT_MODEL if model in (None, "", "auto") else str(model).strip().lower()
    if key not in _PINS:
        raise InvalidAddress(f"model must be 'auto' or one of {list(MODEL_IDS)}, got {model!r}")
    pin = _PINS[key]
    return {
        "id": key,
        "repo": pin["repo"],
        "revision": pin["revision"],
        "sources": list(pin["sources"]),
        "licence": _LICENCE,
        "licence_note": _LICENCE_NOTE,
    }


def pick_device(request: str = "auto") -> str:
    """The device to run on. ``auto`` is ``cuda`` when torch has it, else ``mps`` on an Apple
    machine of the standard tier or above, else ``cpu``; a device asked for by name must exist.
    """
    request = (request or "auto").strip().lower()
    if request not in ("auto", "mps", "cpu", "cuda"):
        raise InvalidAddress(f"device must be auto, cpu, cuda or mps, got {request!r}")
    if request == "cpu":
        return "cpu"
    try:
        import torch
    except ImportError as exc:
        raise StemsUnavailable(f"torch is not installed ({exc})") from exc
    has_cuda = bool(torch.cuda.is_available())
    has_mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    if request == "cuda" and not has_cuda:
        raise InvalidAddress("device='cuda' was asked for but torch finds no NVIDIA GPU here")
    if request == "mps" and not has_mps:
        raise InvalidAddress("device='mps' was asked for but torch finds no Apple GPU here")
    if request != "auto":
        return request
    if has_cuda:
        return "cuda"
    if has_mps and _tier() in ("standard", "heavy"):
        return "mps"
    return "cpu"


def _tier() -> str:
    from . import machine

    try:
        return machine.detect_profile().tier
    except Exception:  # noqa: BLE001 - an unreadable machine is judged as the least capable
        return "light"


#: The longest span a light-tier machine (8 GB class) takes in one call: the model and a 5 minute
#: span peak near 3.5 GB, which leaves too little beside Resolve.
LIGHT_MAX_SPAN_S = 300.0


def check_capacity(span_s: float, model: str, device: str) -> None:
    """Refuse a span this machine is short of memory for (before a decode or a job starts).

    A light-tier machine takes ``LIGHT_MAX_SPAN_S`` per call; any machine is refused when the
    estimated peak is more than the memory free right now (CPU and Apple GPU share system memory).
    """
    from . import machine

    try:
        profile = machine.detect_profile()
    except Exception:  # noqa: BLE001
        return
    if profile.tier == "light" and span_s > LIGHT_MAX_SPAN_S:
        raise InvalidAddress(
            f"this machine is in the light tier ({profile.ram_total_gb:g} GB): one call separates "
            f"at most {LIGHT_MAX_SPAN_S / 60:g} minutes, and this span is {span_s / 60:.1f}. Give "
            "from_s and to_s for a part of it, and run the parts one after the other"
        )
    peak = estimate(span_s, model, device).get("peak_ram_gb")
    free = profile.ram_available_gb
    if device != "cuda" and peak and free is not None and peak > free:
        raise InvalidAddress(
            f"separating {span_s / 60:.1f} minutes needs about {peak:.1f} GB of memory and only "
            f"{free:.1f} GB is free right now; close something, or give from_s and to_s for a "
            "shorter part"
        )


def plan_stems(stems: list[str] | tuple[str, ...] | None, model: str) -> list[str]:
    """The stems to write, in order and without repeats; refuses a name the model does not make.

    ``music`` is everything but ``vocals`` summed (drums, bass, other, and guitar and piano with
    ``htdemucs_6s``), so ``vocals + music`` is the mix.
    """
    info = model_info(model)
    valid = [*info["sources"], "music"]
    if isinstance(stems, str):
        stems = [stems]
    wanted = list(stems) if stems else list(DEFAULT_STEMS)
    out: list[str] = []
    for name in wanted:
        key = name.strip().lower() if isinstance(name, str) else name
        if key not in valid:
            extra = ""
            if key in _SOURCES_6 and key not in info["sources"]:
                extra = f" ({key} needs model='htdemucs_6s')"
            raise InvalidAddress(f"stem {name!r} is not one of {valid} for {info['id']}{extra}")
        if key not in out:
            out.append(key)
    return out


def estimate(span_s: float, model: str = "auto", device: str = "cpu") -> dict:
    """What a run of ``span_s`` seconds will take and need, from the register's measured numbers."""
    from . import model_register

    info = model_info(model)
    spec = model_register.get_model(_PINS[info["id"]]["register_id"])
    out: dict[str, Any] = {"span_s": round(float(span_s), 2), "device": device}
    speed = spec.speed.get(device) if spec else None
    if speed and speed.unit == "x realtime":
        out["seconds"] = round(span_s / speed.value, 1)
        out["basis"] = f"{speed.value:g}x realtime, {speed.basis} on {speed.on}"
    else:
        out["seconds"] = None
        out["basis"] = f"no speed measured for {info['id']} on {device}"
    if spec and spec.peak_ram_gb:
        out["peak_ram_gb"] = round(_peak_gb(spec.peak_ram_gb, span_s), 1)
    return out


def _peak_gb(base_peak_gb: float, span_s: float) -> float:
    """Peak process memory for a span: the register's figure is for a 3 minute song (192 s).

    Measured here (htdemucs, CPU): 2.04 GB for 60 s, 2.56 GB for 192 s and 4.35 GB for 600 s, so
    about 1.8 GB for the model and 4.2 MB for each second of audio decoded, separated and held as
    four stems.
    """
    return max(base_peak_gb - 0.8, base_peak_gb + (span_s - 192.0) * 0.0042)


# ---------------------------------------------------------------------------
# Loading the weights (no get_model, no pickle, no network)
# ---------------------------------------------------------------------------


_LOAD_LOCK = threading.Lock()
_BAGS: dict[str, Any] = {}
#: One separation at a time: the chunks of a 20 minute file already use every core.
_RUN_LOCK = threading.Lock()


@contextlib.contextmanager
def _staged(path: str, want: str, label: str):
    """A private copy of a weights file, made while its SHA-256 is checked: yields the copy's path.

    The copy is the file that is then checked and loaded, so nothing can swap the original between
    the check and the load. The folder is made for this call (mode 0700) and removed afterwards.
    """
    folder = tempfile.mkdtemp(prefix="cm-stems-w-")
    try:
        copy = os.path.join(folder, os.path.basename(path))
        digest = hashlib.sha256()
        with open(path, "rb") as src, open(copy, "xb") as dst:
            for block in iter(lambda: src.read(1 << 20), b""):
                digest.update(block)
                dst.write(block)
        if digest.hexdigest() != want:
            raise StemsWeightsRefused(
                f"{label} is not the pinned file (SHA-256 mismatch against {want[:12]}...); it was "
                "not read"
            )
        yield copy
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def check_metadata(path: str) -> str:
    """Refuse a safetensors file whose metadata names code that is not Demucs's; returns its class.

    ``demucs.hf.load_safetensors_model`` imports ``metadata['klass']`` and every ``_class`` of
    ``metadata['structure']`` and calls the first with ``args`` and ``kwargs``. So the class must be
    one of ``ALLOWED_CLASSES`` and the file may carry no ``structure`` at all (the pinned files have
    none; it only exists for quantised models).
    """
    from safetensors import safe_open

    with safe_open(path, framework="pt") as fh:
        meta = fh.metadata() or {}
    name = os.path.basename(path)
    klass = meta.get("klass")
    if klass not in ALLOWED_CLASSES:
        raise StemsWeightsRefused(
            f"{name} names the model class {klass!r}, which is not {sorted(ALLOWED_CLASSES)}; it "
            "was not loaded"
        )
    if "structure" in meta:
        raise StemsWeightsRefused(
            f"{name} carries a 'structure', which makes Demucs import further classes by name; the "
            "pinned files have none, so it was not loaded"
        )
    try:
        for key in ("args", "kwargs"):
            json.loads(meta[key])
    except (KeyError, ValueError) as exc:
        raise StemsWeightsRefused(
            f"{name} has unreadable model metadata ({exc}); not loaded"
        ) from exc
    return klass


def _read_bag_yaml(model: str, path: str) -> dict:
    import yaml

    with open(path) as fh:
        bag = yaml.safe_load(fh)
    pin = _PINS[model]
    sigs = bag.get("models") if isinstance(bag, dict) else None
    if (
        not isinstance(sigs, list)
        or not sigs
        or not all(isinstance(s, str) and _SIG.fullmatch(s) and s in pin["files"] for s in sigs)
    ):
        raise StemsWeightsRefused(
            f"{os.path.basename(path)} lists models {sigs!r}, not files pinned for {model}; it was "
            "not used"
        )
    return bag


def load(model: str = DEFAULT_MODEL):
    """The pinned model (a Demucs ``BagOfModels``) on the CPU, built once per process.

    Reads only the local Hugging Face cache. A file that is missing raises ``StemsUnavailable``
    (run ``cutmaster-ai models fetch``); one that does not match its pinned SHA-256, or whose
    metadata names anything but Demucs classes, raises ``StemsWeightsRefused``.
    """
    info = model_info(model)
    name = info["id"]
    with _LOAD_LOCK:
        if name in _BAGS:
            return _BAGS[name]
        require()
        pin = _PINS[name]
        fetch = f"cutmaster-ai models fetch {name}"
        yaml_path = _hub_file(name, pin["yaml"])
        if not yaml_path:
            raise StemsUnavailable(
                f"the {name} weights are not downloaded; run: {fetch} (a tool call never downloads)"
            )
        bag = _read_bag_yaml(name, yaml_path)
        from demucs.apply import BagOfModels
        from demucs.hf import load_safetensors_model

        models = []
        for sig in bag["models"]:
            path = _hub_file(name, f"{sig}.safetensors")
            if not path:
                raise StemsUnavailable(
                    f"{sig}.safetensors of {name} is not downloaded; run: {fetch}"
                )
            with _staged(path, pin["files"][sig], f"{sig}.safetensors of {name}") as copy:
                check_metadata(copy)
                models.append(load_safetensors_model(copy))
        built = BagOfModels(models, bag.get("weights"), bag.get("segment"))
        built.eval()
        _BAGS[name] = built
        return built


# ---------------------------------------------------------------------------
# Decode, run, write
# ---------------------------------------------------------------------------


def decode_window(
    start_s: float, end_s: float, offset_s: float = 0.0
) -> tuple[float, float, float]:
    """``(ffmpeg_start, ffmpeg_length, lead_silence)``: how to decode Resolve's ``[start_s, end_s)``.

    ``offset_s`` is how much later Resolve plays the file than ffmpeg decodes it (an MP3's encoder
    delay: ``beats.playback_offset``). Resolve's time ``t`` is ffmpeg's ``t - offset_s``, so the decode
    starts ``offset_s`` earlier; where that is before the start of the file the missing part is
    silence, as Resolve plays it. The stem's first sample is then what Resolve plays at ``start_s``.
    """
    if start_s < 0 or end_s <= start_s:
        raise InvalidAddress("the range must start at 0 or later and have a positive length")
    first = start_s - offset_s
    last = end_s - offset_s
    if last <= 0:
        raise InvalidAddress(
            f"the range ends at {end_s:g} s, inside the {offset_s * 1000:.0f} ms of silence "
            "Resolve plays before this file's first sample"
        )
    lead = max(0.0, -first)
    return max(0.0, first), last - max(0.0, first), lead


def probe_channels(path: str) -> int | None:
    """Channels of the file's first audio stream, or None when ffprobe cannot say."""
    ffprobe = proc.which_tool("ffprobe")
    if not ffprobe or proc.option_like_path_error(path):
        return None
    res = proc.safe_run(
        [ffprobe, "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels",
         "-of", "csv=p=0", path],
        timeout=60,
    )  # fmt: skip
    text = (res.stdout or "").strip().split(",")[0] if res.ok else ""
    return int(text) if text.isdigit() else None


def _decode(
    path: str,
    start_s: float,
    end_s: float,
    offset_s: float,
    accurate_seek: bool = False,
    channels: int | None = None,
):
    """Float32 ``(2, samples)`` torch tensor of Resolve's ``[start_s, end_s)`` at 44.1 kHz stereo.

    Only the first audio stream is read, as ffmpeg's own pick (``-map 0:a:0``); Resolve's per-item
    channel mapping is not followed, and more than two channels are mixed down. ``accurate_seek``
    seeks on the output side (decoding from the start of the file), which is sample exact where an
    input-side seek is not (an MP3 seeks to a frame, and a VBR file's seek table is approximate).

    A mono file is copied to both channels at its own level, as Resolve plays it (ffmpeg's ``-ac 2``
    would lower it by 3 dB); ``channels`` says how many the file has (probed when None). More than
    two channels go through ffmpeg's downmix, which is not Resolve's: a 5.1 file comes out about
    3.9 dB quieter than Resolve plays it (the workflow says so).
    """
    if channels is None:
        channels = probe_channels(path)
    import soundfile
    import torch

    ff_start, ff_len, lead = decode_window(start_s, end_s, offset_s)
    ffmpeg = proc.which_tool("ffmpeg")
    if not ffmpeg:
        raise StemsUnavailable("ffmpeg was not found on PATH; it decodes the audio")
    msg = proc.option_like_path_error(path)
    if msg:
        raise InvalidAddress(msg)
    wanted = round((end_s - start_s) * SAMPLE_RATE)
    args = ["-y", "-loglevel", "error"]
    seek = ["-ss", f"{ff_start:.6f}"] if ff_start else []
    if not accurate_seek:
        args += seek
    with tempfile.TemporaryDirectory(prefix="cm-stems-") as tmp:
        wav = os.path.join(tmp, "audio.wav")
        args += ["-i", path, "-vn", "-map", "0:a:0"]
        args += seek if accurate_seek else []
        args += ["-t", f"{ff_len:.6f}"]
        args += ["-af", "pan=stereo|c0=c0|c1=c0"] if channels == 1 else ["-ac", "2"]
        args += ["-ar", str(SAMPLE_RATE)]
        args += ["-c:a", "pcm_f32le", wav]
        res = proc.safe_run(proc.ffmpeg_cmd(*args), timeout=proc.timeout_for(ff_len, floor=120))
        if not res.ok or not os.path.isfile(wav):
            raise InvalidAddress(
                f"ffmpeg could not decode audio from {os.path.basename(path)}: "
                f"{(res.stderr or res.error or '').strip()[-300:]}"
            )
        data, _ = soundfile.read(wav, dtype="float32", always_2d=True)
    pad = round(lead * SAMPLE_RATE)
    if pad:
        data = np.concatenate([np.zeros((pad, data.shape[1]), dtype="float32"), data])
    if len(data) < wanted:  # a file that ends early, or a rounding sample: silence to the length
        data = np.concatenate(
            [data, np.zeros((wanted - len(data), data.shape[1]), dtype="float32")]
        )
    data = data[:wanted]
    if len(data) < SAMPLE_RATE:
        raise InvalidAddress(
            f"fewer than one second of audio at {start_s:g} s in {os.path.basename(path)}"
        )
    return torch.from_numpy(np.ascontiguousarray(data.T))


def _apply(bag, wav, device: str, progress: Callable[[int, int], None] | None):
    """``(sources, 2, samples)`` for a normalised ``(2, samples)`` mix, chunked with overlap."""
    from demucs.apply import apply_model

    first = bag.models[0]
    segment = int(first.samplerate * float(first.segment))
    stride = int((1 - OVERLAP) * segment)
    total = len(range(0, wav.shape[-1], stride)) * len(bag.models)
    done = 0

    def callback(info: dict) -> None:
        nonlocal done
        if info.get("state") == "end":
            done += 1
            if progress:
                progress(done, total)

    return apply_model(
        bag,
        wav[None],
        shifts=0,
        split=True,
        overlap=OVERLAP,
        device=device,
        progress=False,
        callback=callback,
    )[0]


def _resample(stem, target_rate: int, wanted_len: int):
    """``stem`` (``(2, n)`` torch) at 44.1 kHz resampled to ``target_rate``; length ``wanted_len``.

    ``julius`` (Demucs's own dependency, a windowed sinc) rather than ffmpeg's soxr, which the
    common ffmpeg builds lack.
    """
    import julius
    import torch

    out = julius.resample_frac(stem, SAMPLE_RATE, target_rate)
    if out.shape[-1] < wanted_len:
        out = torch.nn.functional.pad(out, (0, wanted_len - out.shape[-1]))
    return out[..., :wanted_len]


def _new_folder(base_dir: str, name: str) -> str:
    """A folder under ``base_dir`` that did not exist (``name``, then ``name-2``...): never reused."""
    os.makedirs(base_dir, exist_ok=True)
    for n in range(1, 1000):
        path = os.path.join(base_dir, name if n == 1 else f"{name}-{n}")
        try:
            os.mkdir(path)
        except FileExistsError:
            continue
        return path
    raise InvalidAddress(f"could not make a new folder named {name!r} under {base_dir}")


def _write_wav(path: str, data, rate: int) -> None:
    """Write ``data`` (``(samples, 2)`` float) as 24-bit WAV; an existing file is never replaced."""
    import soundfile

    with open(path, "xb") as fh:
        soundfile.write(fh, data, rate, subtype="PCM_24", format="WAV")


def safe_name(text: str) -> str:
    """``text`` as one file name: letters and digits of any script are kept, anything else becomes ``_``."""
    cleaned = re.sub(r"[^\w. -]+", "_", text).strip(" ._") or "audio"
    return cleaned[:80]


#: Room left on the disk beyond the stems themselves.
DISK_MARGIN_BYTES = 256 * 1024**2


def check_disk(out_dir: str, count: int, span_s: float, rate: int) -> int:
    """Refuse when the stems would not fit: returns the bytes they need (24-bit stereo each)."""
    need = int(count * span_s * rate * 2 * 3) + 1024
    probe = os.path.abspath(out_dir)
    while not os.path.exists(probe) and os.path.dirname(probe) != probe:
        probe = os.path.dirname(probe)
    free = shutil.disk_usage(probe).free
    if free < need + DISK_MARGIN_BYTES:
        raise InvalidAddress(
            f"{count} stem(s) of {span_s:.0f} s need about {need / 1024**2:.0f} MB and only "
            f"{free / 1024**2:.0f} MB is free under {probe}; pick another output_dir or fewer stems"
        )
    return need


def separate(
    path: str,
    start_s: float,
    end_s: float,
    *,
    out_dir: str,
    model: str = "auto",
    device: str = "auto",
    stems: list[str] | None = None,
    offset_s: float = 0.0,
    source_rate: int | None = None,
    base: str | None = None,
    source: dict | None = None,
    progress: Callable[[int, int], None] | None = None,
    accurate_seek: bool = False,
    channels: int | None = None,
) -> dict:
    """Separate Resolve's ``[start_s, end_s)`` of ``path`` and write the stems under ``out_dir``.

    A new folder (``<base>-<timestamp>``) is made under ``out_dir`` and every file in it is created
    exclusively, so an earlier run or the source can never be overwritten. ``offset_s`` is the
    MP3 playback offset (see ``decode_window``), ``source_rate`` the rate the WAVs are written at
    (``None`` or 44100: the model's own). Returns the files, the model block, the device and the
    seconds each part took; the same facts go into ``<base>.stems.json`` beside the stems.
    ``accurate_seek`` decodes from the start of the file (see ``_decode``); use it for an MP3.
    """
    require()
    info = model_info(model)
    names = plan_stems(stems, info["id"])
    span = end_s - start_s
    if span > MAX_SPAN_S:
        raise InvalidAddress(
            f"the span is {span:.0f} s, over the {MAX_SPAN_S / 60:.0f} minute limit of one call: "
            "give from_s and to_s for a part of it"
        )
    rate = int(source_rate) if source_rate else SAMPLE_RATE
    run_device = pick_device(device)
    check_disk(out_dir, len(names), span, rate)
    started = time.monotonic()
    bag = load(info["id"])  # before decoding: a missing file fails in a second, not after a decode
    wav = _decode(path, start_s, end_s, offset_s, accurate_seek, channels)
    decoded = time.monotonic()
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std()
    if float(std) < 1e-6:
        raise InvalidAddress("the range is silent: there is nothing to separate")
    notes: list[str] = []
    with _RUN_LOCK:
        try:
            sources = _apply(bag, (wav - mean) / std, run_device, progress)
        except RuntimeError as exc:
            if run_device != "mps" or (device or "auto").strip().lower() != "auto":
                raise  # a device asked for by name is not swapped behind the caller's back
            notes.append(f"mps failed ({str(exc)[:120]}), so this run used the cpu")
            run_device = "cpu"
            sources = _apply(bag, (wav - mean) / std, run_device, progress)
    sources = sources * std  # not + mean: that would add the mix's DC offset to every stem
    n = wav.shape[-1]
    del wav
    separated = time.monotonic()

    by_name = dict(zip(bag.sources, sources, strict=True))
    if "music" in names:
        by_name["music"] = sum(v for k, v in by_name.items() if k != "vocals")
    picked = {name: by_name[name] for name in names}
    del sources, by_name
    wanted_len = n if rate == SAMPLE_RATE else round(n * rate / SAMPLE_RATE)
    if rate != SAMPLE_RATE:
        picked = {k: _resample(v, rate, wanted_len) for k, v in picked.items()}
    arrays = {k: v.T.contiguous().numpy() for k, v in picked.items()}
    peak = max(float(np.abs(a).max()) for a in arrays.values())
    gain = 0.999 / peak if peak > 0.999 else 1.0  # one gain for all: vocals + music stays the mix
    base_name = safe_name(base or os.path.splitext(os.path.basename(path))[0])
    folder = _new_folder(out_dir, f"{base_name}-{time.strftime('%Y%m%d-%H%M%S')}")
    base_name = os.path.basename(folder)  # the run's own name, so a clip name is never reused
    files = []
    sidecar = os.path.join(folder, f"{base_name}.stems.json")
    try:
        for name, array in arrays.items():
            target = os.path.join(folder, f"{base_name}.{name}.wav")
            _write_wav(target, array * gain, rate)
            files.append(
                {
                    "stem": name,
                    "path": target,
                    "seconds": round(len(array) / rate, 4),
                    "peak_dbfs": round(
                        20 * math.log10(max(float(np.abs(array).max()) * gain, 1e-9)), 2
                    ),
                }
            )
        finished = time.monotonic()
        warnings = [*notes, *([SUNG_WARNING] if "vocals" in names else [])]
        warnings += _gain_warning(gain, peak)
        result = _result(
            info, folder, files, rate, run_device, start_s, end_s, offset_s, gain, warnings
        )
        result["seconds"] = {
            "decode": round(decoded - started, 2),
            "separate": round(separated - decoded, 2),
            "write": round(finished - separated, 2),
            "total": round(finished - started, 2),
            "realtime": round(span / max(separated - decoded, 1e-9), 1),
        }
        tmp = sidecar + ".part"  # written whole, then renamed: no half a sidecar is ever there
        with open(tmp, "x") as fh:
            json.dump({**result, "source": source or {"path": path}}, fh, indent=2)
        os.replace(tmp, sidecar)
    except BaseException:
        for leftover in [*(row["path"] for row in files), sidecar, sidecar + ".part"]:
            with contextlib.suppress(OSError):  # our own new files only; nothing that was there
                os.unlink(leftover)
        with contextlib.suppress(OSError):
            os.rmdir(folder)
        raise
    result["sidecar"] = sidecar
    return result


def _gain_warning(gain: float, peak: float) -> list[str]:
    if gain >= 1.0:
        return []
    return [
        f"the stems peaked at {20 * math.log10(peak):.1f} dBFS, so all of them were lowered by "
        f"{-20 * math.log10(gain):.2f} dB to fit 24-bit WAV without clipping (vocals + music "
        "still adds up to the mix, scaled)"
    ]


def _result(info, folder, files, rate, device, start_s, end_s, offset_s, gain, warnings) -> dict:
    return {
        "folder": folder,
        "files": files,
        "sample_rate": rate,
        "model": info["repo"],
        "model_id": info["id"],
        "revision": info["revision"],
        "licence": info["licence"],
        "licence_note": info["licence_note"],
        "device": device,
        "range": {"from_s": round(start_s, 4), "to_s": round(end_s, 4)},
        "resolve_offset_s": round(offset_s, 5),
        "gain_db": round(20 * math.log10(gain), 3) if gain < 1.0 else 0.0,
        "warnings": warnings,
    }
