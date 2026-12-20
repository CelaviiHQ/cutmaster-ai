"""Local speaker diarization: pyannote ``speaker-diarization-community-1`` (D6), an explicit choice.

Who speaks when, without a Deepgram run: offline projects, or a user with no key. It is not a
default and nothing picks it for you: ``cutmaster_speaker_switch(model="pyannote-community-1")``.
Transcription stays Deepgram's job; this only says which speaker is talking at each moment.

What a user must do once (the weights are **gated**):

1. accept the conditions on https://huggingface.co/pyannote/speaker-diarization-community-1 while
   signed in to Hugging Face;
2. sign in on this machine (``hf auth login``, or set ``HF_TOKEN``): CutMaster never reads, stores,
   logs or prints the token, ``huggingface_hub`` resolves it for the download;
3. ``pip install 'cutmaster-ai[diarize]'`` and ``cutmaster-ai models fetch pyannote-community-1``
   (about 33 MB, into the model cache).

After that a run uses no network: the pipeline is loaded from the local snapshot at the pinned
revision (``local_files_only``) with ``HF_HUB_OFFLINE=1`` and pyannote's usage metrics forced off.

Licence: the pipeline is **CC-BY-4.0** (attribution required when you publish the diarization it
produces); the package ``pyannote.audio`` is MIT. Every result says so (``LICENCE``,
``LICENCE_NOTE``).

Safety: ``pyannote.audio`` 4.2.0 unpickles its checkpoints (``torch.load(weights_only=False)`` in
``core/model.py``, and it imports the class a checkpoint names), which this module cannot change.
So the three checkpoint and PLDA files are checked against SHA-256 values pinned here (read from the
Hub's file metadata at the pinned commit) **before** the pipeline is loaded, and a file that is not
byte for byte those is refused.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import os
import threading
from pathlib import Path

from ..errors import ResolveError
from . import machine, model_register
from .hf_offline import hf_offline

__all__ = [
    "LICENCE",
    "LICENCE_NOTE",
    "MODEL_ID",
    "DiarizeUnavailable",
    "diarize",
    "diarize_with_overlaps",
    "load_pipeline",
    "require",
    "run_switch_job",
    "status",
    "verify_weights",
]

MODEL_ID = "pyannote-community-1"
LICENCE = "CC-BY-4.0"
LICENCE_NOTE = (
    "pyannote speaker-diarization-community-1 by pyannoteAI; attribution required when you "
    "publish the diarization"
)
#: Files of the pinned snapshot whose bytes are checked before loading (Hub LFS metadata at the
#: pinned commit). ``config.yaml`` is a 444-byte git file pinned by the commit itself.
WEIGHT_SHA256 = {
    "segmentation/pytorch_model.bin": "7ad24338d844fb95985486eb1a464e32d229f6d7a03c9abe60f978bacf3f816e",
    "embedding/pytorch_model.bin": "6f10ff60898a1d185fa22e1d11e0bfa8a92efec811f11bca48cb8cafebefd929",
    "plda/plda.npz": "9b77bcd840692710dd3496f62ecfeed8d8e5f002fd991b785079b244eab7d255",
    "plda/xvec_transform.npz": "325f1ce8e48f7e55e9c8aa47e05d2766b7c48c4b25b8de8dd751e7a4cc5fbe8f",
}
#: ``config.yaml`` is a 444-byte git file with no LFS hash: it is pinned by its git blob id (SHA-1 of
#: ``blob <size>\0<bytes>``, the Hub's own value for the pinned commit). Its content cannot be read
#: without the gated access, so a SHA-256 of it could not be recorded here.
CONFIG_GIT_BLOB = "4022db43960736338378fdb6b5a85cfdae198910"
PIPELINE_CLASS = "pyannote.audio.pipelines.SpeakerDiarization"
#: The only sub-models the pipeline may name: folders of the snapshot whose files are pinned above.
MODEL_PATHS = frozenset({"$model/segmentation", "$model/embedding", "$model/plda"})
_RUNTIME = "pyannote.audio"
SAMPLE_RATE = 16000


class DiarizeUnavailable(ResolveError):
    """The local diarizer cannot run here: not installed, weights not fetched, or weights not as pinned."""

    code = "DIARIZE_UNAVAILABLE"
    category = "unsupported"


def _spec() -> model_register.ModelSpec:
    spec = model_register.get_model(MODEL_ID)
    assert spec is not None  # the register row is part of this feature
    return spec


def _runtime_installed() -> bool:
    try:
        return importlib.util.find_spec(_RUNTIME) is not None
    except (ImportError, ValueError):
        return False


def _raw_snapshot() -> Path | None:
    """The folder the Hub cache holds for the pinned revision, complete or not. No network."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        return None
    spec = _spec()
    value = os.environ.get("CUTMASTER_MODEL_CACHE")
    with contextlib.suppress(Exception):
        return Path(
            snapshot_download(
                spec.repo,
                revision=spec.revision,
                cache_dir=os.path.expanduser(value) if value else None,
                ignore_patterns=list(spec.ignore_patterns) or None,
                local_files_only=True,
            )
        )
    return None


def snapshot_dir() -> Path | None:
    """The local snapshot of the pinned revision, or None when it is missing **or partial**.

    A refused download (the terms not accepted) can leave a folder holding only the card:
    ``snapshot_download(local_files_only=True)`` still returns it, so "fetched" here means every
    pinned file and the config are in it. No network.
    """
    folder = _raw_snapshot()
    return folder if folder is not None and _all_files_present(folder) else None


def _all_files_present(folder: Path) -> bool:
    return (folder / "config.yaml").is_file() and all(
        (folder / rel).is_file() for rel in WEIGHT_SHA256
    )


def status() -> dict:
    """What a user needs to do next; reads nothing from the network and loads no model.

    ``weights_dir`` is set only when ``weights_fetched`` is true; a partial snapshot reads
    ``weights_fetched: false`` with ``partial: true`` and the files it lacks.
    """
    spec = _spec()
    folder = snapshot_dir()
    raw = _raw_snapshot() if folder is None else None
    out = {
        "model": MODEL_ID,
        "licence": LICENCE,
        "licence_note": LICENCE_NOTE,
        "revision": spec.revision,
        "runtime_installed": _runtime_installed(),
        "weights_fetched": folder is not None,
        "weights_dir": machine.display_path(str(folder)) if folder else None,
        "partial": raw is not None,
        "gated": True,
        "fetch": f"cutmaster-ai models fetch {MODEL_ID}",
    }
    if raw is not None:
        out["missing_files"] = [
            rel for rel in ("config.yaml", *WEIGHT_SHA256) if not (raw / rel).is_file()
        ]
    return out


def require() -> Path:
    """The snapshot folder, or ``DiarizeUnavailable`` saying what to install or run."""
    spec = _spec()
    if not _runtime_installed():
        raise DiarizeUnavailable(
            "pyannote.audio is not installed",
            remediation="pip install 'cutmaster-ai[diarize]' (it brings PyTorch)",
        )
    folder = snapshot_dir()
    if folder is None:
        from .model_fetch import gated_help

        partial = _raw_snapshot() is not None
        raise DiarizeUnavailable(
            f"the weights of {spec.label} are "
            + (
                "incomplete on this machine (an earlier download was refused or cut short)"
                if partial
                else "not on this machine"
            ),
            remediation=gated_help(spec),
        )
    return folder


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_blob_id(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()  # noqa: S324 - git's own id


def check_config(folder: str | os.PathLike) -> None:
    """Refuse a ``config.yaml`` that is not the pinned one, names another pipeline, or points outside the snapshot.

    Pyannote imports the class the config names and loads every model it points to, so the config
    is checked as strictly as the weights: its git blob id must be the pinned one, its pipeline
    must be ``SpeakerDiarization``, and every model path in its params must be one of the pinned
    ``$model/<subfolder>`` folders (a Hugging Face id or a path elsewhere is refused).
    """
    path = Path(folder) / "config.yaml"
    if not path.is_file():
        raise DiarizeUnavailable(
            f"config.yaml is missing from the snapshot of {MODEL_ID}",
            remediation=f"run `cutmaster-ai models fetch {MODEL_ID}` again",
        )
    if _git_blob_id(path) != CONFIG_GIT_BLOB:
        raise DiarizeUnavailable(
            f"config.yaml is not the file pinned for {MODEL_ID}; it is not loaded",
            remediation=f"delete the cached snapshot and run `cutmaster-ai models fetch {MODEL_ID}`",
        )
    try:
        import yaml

        cfg = yaml.safe_load(path.read_text())
        pipe = cfg["pipeline"]
        name, params = pipe["name"], pipe.get("params") or {}
    except Exception as exc:  # noqa: BLE001 - any shape other than the expected one is a refusal
        raise DiarizeUnavailable(f"config.yaml of {MODEL_ID} cannot be read: {exc}") from None
    if name != PIPELINE_CLASS:
        raise DiarizeUnavailable(f"config.yaml names the pipeline {name!r}, not {PIPELINE_CLASS}")
    for key, value in params.items():
        is_path = isinstance(value, str) and ("/" in value or value.startswith("$"))
        if is_path and value not in MODEL_PATHS:
            raise DiarizeUnavailable(
                f"config.yaml param {key!r} points to {value!r}, not one of the pinned folders"
            )


def verify_weights(folder: str | os.PathLike) -> None:
    """Refuse a snapshot whose pinned files are missing or not byte for byte the pinned ones.

    Checks the three weight files and the PLDA transform by SHA-256, then the config
    (:func:`check_config`).
    """
    root = Path(folder)
    check_config(root)
    for rel, want in WEIGHT_SHA256.items():
        path = root / rel
        if not path.is_file():
            raise DiarizeUnavailable(
                f"{rel} is missing from the snapshot of {MODEL_ID}",
                remediation=f"run `cutmaster-ai models fetch {MODEL_ID}` again",
            )
        if _sha256(path) != want:
            raise DiarizeUnavailable(
                f"{rel} is not the file pinned for {MODEL_ID} (SHA-256 differs); it is not loaded",
                remediation=f"delete the cached snapshot and run `cutmaster-ai models fetch {MODEL_ID}`",
            )


_RUN_LOCK = threading.RLock()


@contextlib.contextmanager
def _offline_and_quiet():
    """No Hub traffic and no usage metrics while pyannote is imported, loaded and run.

    The Hub is switched off with the shared ``utils.hf_offline.hf_offline()`` (a reference-counted
    switch of ``huggingface_hub.constants.HF_HUB_OFFLINE``, safe across threads and restored
    whatever order sections leave in); ``os.environ`` is not touched around a run, where another
    job's thread may read it. The one environment value set is ``PYANNOTE_METRICS_ENABLED=0``
    (pyannote reads it at import): left at 0 for the process, because turning metrics off is never
    wrong. A run lock keeps two diarizations from running at once.
    """
    os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
    with _RUN_LOCK, hf_offline():
        yield


def _pick_device(device: str | None) -> str:
    if device:
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def load_pipeline(device: str | None = None):
    """The community-1 pipeline from the local snapshot (verified, offline, metrics off)."""
    folder = require()
    verify_weights(folder)
    with _offline_and_quiet():
        from pyannote.audio import Pipeline

        try:
            from pyannote.audio.telemetry import set_telemetry_metrics

            set_telemetry_metrics(False)
        except ImportError:  # a pyannote without the module has nothing to switch off
            pass
        pipeline = Pipeline.from_pretrained(str(folder))
    if pipeline is None:
        raise DiarizeUnavailable(f"pyannote could not load the snapshot of {MODEL_ID}")
    import torch

    pipeline.to(torch.device(_pick_device(device)))
    return pipeline


def _turns_of(annotation) -> list[dict]:
    """``[{start_s, end_s, speaker}]`` with speakers named ``S1``, ``S2``... in order of first appearance."""
    names: dict[str, str] = {}
    out = []
    for segment, _track, label in annotation.itertracks(yield_label=True):
        name = names.setdefault(str(label), f"S{len(names) + 1}")
        out.append(
            {
                "start_s": round(float(segment.start), 3),
                "end_s": round(float(segment.end), 3),
                "speaker": name,
            }
        )
    out.sort(key=lambda t: (t["start_s"], t["end_s"]))
    return out


def _overlaps_of(annotation) -> list[tuple[float, float]]:
    """Where two speakers are heard at once, from the overlapping diarization (``Annotation.get_overlap``)."""
    try:
        regions = annotation.get_overlap()
    except AttributeError:
        return []
    return [(round(float(s.start), 3), round(float(s.end), 3)) for s in regions]


def diarize(
    path: str | os.PathLike,
    *,
    num_speakers: int | None = None,
    device: str | None = None,
    pipeline=None,
) -> list[dict]:
    """Speaker turns of a 16 kHz mono WAV: ``[{start_s, end_s, speaker}]`` (see :func:`diarize_with_overlaps`)."""
    return diarize_with_overlaps(path, num_speakers=num_speakers, device=device, pipeline=pipeline)[
        0
    ]


def diarize_with_overlaps(
    path: str | os.PathLike,
    *,
    num_speakers: int | None = None,
    device: str | None = None,
    pipeline=None,
) -> tuple[list[dict], list[tuple[float, float]]]:
    """``(turns, overlaps)`` of a 16 kHz mono WAV.

    ``turns`` come from ``exclusive_speaker_diarization`` (one speaker at a time, made for aligning
    with transcripts); ``overlaps`` is ``[(start_s, end_s)]`` where the overlapping diarization
    (``speaker_diarization``) heard two speakers at once. The switch needs both: a cut follows one
    speaker, and cross-talk is where it goes to the wide. The audio is read here and handed to
    pyannote as a waveform, so torchcodec and its ffmpeg libraries are not needed. ``pipeline``
    replaces the loaded one (tests).
    """
    pipe = pipeline if pipeline is not None else load_pipeline(device)
    import soundfile
    import torch

    data, rate = soundfile.read(str(path), dtype="float32", always_2d=True)
    waveform = torch.from_numpy(data.mean(axis=1, keepdims=True).T.copy())  # (1, samples)
    kwargs = {"num_speakers": int(num_speakers)} if num_speakers else {}
    with _offline_and_quiet():
        output = pipe({"waveform": waveform, "sample_rate": int(rate)}, **kwargs)
    overlapping = getattr(output, "speaker_diarization", None)
    return _turns_of(output.exclusive_speaker_diarization), (
        _overlaps_of(overlapping) if overlapping is not None else []
    )


def run_switch_job(params: dict, switch) -> dict:
    """Job body of ``cutmaster_speaker_switch(model="pyannote-community-1")``.

    Reads the programme audio of the timeline (Resolve, with the call gate), decodes it to a 16 kHz
    mono WAV and diarizes it (gate released), then runs the same switch as the transcript route
    with these turns. The result carries the model, its licence and the attribution line.
    """
    import tempfile

    from .. import addressing, resolve_gate
    from ..cutmaster.media import ffmpeg_audio
    from ..errors import gate_default
    from ..resolve import _boilerplate

    require()
    hold = (
        resolve_gate.hold("cutmaster_speaker_switch")
        if gate_default()
        else contextlib.nullcontext()
    )
    with hold:
        _, project, _ = _boilerplate()
        tl = (
            addressing.resolve_timeline(project, params["timeline"])
            if params["timeline"]
            else project.GetCurrentTimeline()
        )
        _track, segments, _skipped = ffmpeg_audio.read_audio_sources(tl, int(params["audio_track"]))
    with tempfile.TemporaryDirectory(prefix="cm-diarize-") as tmp:
        wav = Path(tmp) / "programme.wav"
        with resolve_gate.released():
            ffmpeg_audio.write_segments_wav(segments, wav, SAMPLE_RATE, 1)
            turns, overlaps = diarize_with_overlaps(wav)
    speakers = sorted({t["speaker"] for t in turns}, key=lambda s: int(s[1:]))
    info = {
        "model": MODEL_ID,
        "licence": LICENCE,
        "licence_note": LICENCE_NOTE,
        "turns_from": "pyannote community-1, run locally on the programme audio",
    }
    call = {k: v for k, v in params.items() if k != "model"}
    return switch(**call, turns=turns, speakers=speakers, overlaps=overlaps, extra=info)
