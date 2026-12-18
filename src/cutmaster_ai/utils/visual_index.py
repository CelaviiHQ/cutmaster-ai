"""A local visual index of media files: search clips by what is in them, find near-duplicate takes (L7-O-016, L7-O-017).

Everything here runs on the machine. A few frames of each file are decoded with ffmpeg, embedded
with SigLIP 2 (text and image share one space, so a sentence can be scored against a frame) and,
if asked, captioned with Florence-2 so a result carries a description a person can read. Nothing
is sent anywhere; the only network use is the one-time download of the model weights from
Hugging Face by the ``transformers`` library.

Models (recorded in docs/THIRD_PARTY.md), all through ``transformers`` and the same cache the SAM
and depth models use (``CUTMASTER_MODEL_CACHE`` or the Hugging Face cache):

* ``google/siglip2-base-patch16-224`` (Apache-2.0), the default: 224 px, fast, good at objects and scenes.
* ``google/siglip2-so400m-patch14-384`` (Apache-2.0), ``large``: 384 px, slower, better at small things.
* captions: ``florence-community/Florence-2-base-ft`` (MIT); ``large`` is the Large checkpoint (MIT).

Any other Hugging Face id is accepted as given and its licence is reported as unknown.

The index is a folder of small entries, one per media file, in ``<cache>/<model>/<key>/`` where the
key hashes the file's path, size and modification time: a changed or moved file is a new entry and
an unchanged one is never decoded again. An entry holds ``meta.json``, the embeddings as ``.npy`` and
the sampled frames as small JPEGs (the frame a search result points at). ``CUTMASTER_INDEX_DIR``
moves the cache; the default is the user cache folder of the platform. Entries of files that
changed, moved or were deleted are never pruned: delete the folder to start again.

Install the optional extra: ``pip install 'cutmaster-ai[search]'``. Nothing here imports torch
until an embedder is built, so the rest of the package and the offline tests never need it.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field

from ..errors import InvalidAddress, ResolveError
from . import proc, sam
from .lazy_numpy import np

__all__ = [
    "CAPTION_LICENCES",
    "DEFAULT_MODEL",
    "DEFAULT_THRESHOLD",
    "EMBED_LICENCES",
    "Entry",
    "IndexNotBuilt",
    "VisualIndexUnavailable",
    "active_model",
    "cache_root",
    "caption_model_id",
    "duplicate_groups",
    "embed_model_id",
    "file_key",
    "group_sheet",
    "index_files",
    "licence_note",
    "licence_of",
    "lookup",
    "plan_times",
    "release",
    "search_entries",
    "status",
]

EMBED_SIZES = {
    "base": "google/siglip2-base-patch16-224",
    "large": "google/siglip2-so400m-patch14-384",
}
CAPTION_SIZES = {
    "base": "florence-community/Florence-2-base-ft",
    "large": "florence-community/Florence-2-large-ft",
}
EMBED_LICENCES = {
    "google/siglip2-base-patch16-224": "Apache-2.0",
    "google/siglip2-so400m-patch14-384": "Apache-2.0",
}
CAPTION_LICENCES = {
    "florence-community/Florence-2-base-ft": "MIT",
    "florence-community/Florence-2-large-ft": "MIT",
}
DEFAULT_MODEL = "base"
#: Pairwise similarity (see ``clip_similarity``) above which two files count as the same setup.
#: Measured on real footage: retakes of one framing score 0.96 and up, the same place from another
#: angle or a different shot in it 0.89 to 0.94.
DEFAULT_THRESHOLD = 0.95
DEFAULT_CAPTION_MODEL = "base"

#: One sampled frame per this many seconds of footage, never fewer than MIN or more than MAX.
AUTO_STEP_SECONDS = 4.0
AUTO_MIN_FRAMES = 3
AUTO_MAX_FRAMES = 24
#: Longest side of the stored frames. The models resize to their own input; this is for the eye.
THUMB_SIDE = 512
_BATCH = 16
_TEXT_LENGTH = 64
_HF_ID = re.compile(r"[\w.-]+/[\w.-]+")
_FORMAT = 1  # bump when meta.json or the entry layout changes: older entries are then re-indexed


class VisualIndexUnavailable(ResolveError):
    """torch, transformers or the weights are missing, so the local models cannot run."""

    code = "VISUAL_INDEX_UNAVAILABLE"
    category = "not_applied"
    remediation = (
        "Install the optional extra: pip install 'cutmaster-ai[search]' (torch, transformers, "
        "pillow). The model weights download once on first use."
    )


class IndexNotBuilt(ResolveError):
    """No clip in scope has been indexed, so there is nothing to search or compare."""

    code = "INDEX_NOT_BUILT"
    category = "not_applied"
    remediation = (
        "Run cutmaster_index_clips for the bin first (a background job; poll cutmaster_job_status), "
        "then repeat this call."
    )

    def __init__(self, message: str = "", **kw):
        # The default error format shows only the message, so the instruction goes in the message.
        super().__init__(f"{message.rstrip('. ')}. {self.remediation}", **kw)


@dataclass
class Entry:
    """One indexed file: where it is, what was sampled, and the embeddings (``(n, d)``, unit length)."""

    path: str
    dir: str
    meta: dict
    emb: object = field(repr=False, default=None)

    @property
    def times(self) -> list[float]:
        return list(self.meta.get("times") or [])

    def frame_path(self, i: int) -> str:
        return os.path.join(self.dir, self.meta["frames"][i])

    def caption(self, i: int) -> str | None:
        caps = self.meta.get("captions")
        return caps[i] if caps else None


# ---------------------------------------------------------------------------
# Models and cache
# ---------------------------------------------------------------------------


def embed_model_id(model: str = DEFAULT_MODEL) -> str:
    """The Hugging Face id for ``base`` or ``large``, or a Hugging Face id as given."""
    return _model_id(model or DEFAULT_MODEL, EMBED_SIZES, "model")


def caption_model_id(model: str = DEFAULT_CAPTION_MODEL) -> str:
    return _model_id(model or DEFAULT_CAPTION_MODEL, CAPTION_SIZES, "caption_model")


def _model_id(model: str, sizes: dict, label: str) -> str:
    key = model.strip()
    if key in sizes:
        return sizes[key]
    if _HF_ID.fullmatch(key) and ".." not in key and not key.startswith(("-", ".")):
        return key
    raise InvalidAddress(
        f"{label} must be one of {sorted(sizes)} or a Hugging Face id (org/name), got {model!r}"
    )


_SEQUENCE = re.compile(r"\[\d+-\d+\]|%0?\d*d|#{2,}")


def _missing_reason(path: str) -> str:
    """Why a path is not a file: an image sequence (Resolve writes ``name_[0001-0100].exr``) or offline."""
    if _SEQUENCE.search(os.path.basename(path)):
        return "image sequence, not supported"
    return "the file is not on disk (offline media)"


def check_frames_per_clip(value) -> int:
    """``value`` when it is a whole number from 0 (automatic) to 64, else InvalidAddress."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidAddress("frames_per_clip must be a whole number (0 = automatic)")
    if not 0 <= value <= 64:
        raise InvalidAddress("frames_per_clip must be between 0 and 64")
    return value


def licence_of(model_name: str) -> str:
    """The licence of a model this module knows, else a pointer to its model card."""
    return (EMBED_LICENCES | CAPTION_LICENCES).get(
        model_name, "unknown: read the model card on huggingface.co"
    )


def licence_note(model_name: str) -> str | None:
    """A one-line warning when the model's licence is not one this module knows to be permissive."""
    lic = (EMBED_LICENCES | CAPTION_LICENCES).get(model_name)
    if lic is None:
        return (
            f"{model_name} is not a model CutMaster knows; check its licence before commercial use."
        )
    return None


def status() -> dict:
    """What is installed, without importing torch: ``{available, missing}``."""
    import importlib.util

    missing = [
        name
        for name in ("torch", "transformers", "PIL", "numpy")
        if importlib.util.find_spec(name) is None
    ]
    return {"available": not missing, "missing": missing}


def pick_device(request: str = "auto") -> str:
    """``mps`` when torch has it, else ``cpu``; the choice and its overrides are SAM's."""
    try:
        return sam.pick_device(request)
    except sam.SamUnavailable as exc:
        raise VisualIndexUnavailable(str(exc)) from exc


def cache_root() -> str:
    """``CUTMASTER_INDEX_DIR``, else the platform's user cache folder."""
    env = os.environ.get("CUTMASTER_INDEX_DIR")
    if env:
        return os.path.abspath(os.path.expanduser(env))
    if sys.platform == "darwin":
        base = os.path.join(os.path.expanduser("~"), "Library", "Caches")
    elif sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.path.join(
            os.path.expanduser("~"), "AppData", "Local"
        )
    else:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "cutmaster-ai", "visual-index")


def _slug(model_name: str) -> str:
    return model_name.replace("/", "--")


def file_key(path: str) -> tuple[str, int, int]:
    """``(key, size, mtime_ns)`` of a file: the key hashes its absolute path, size and mtime."""
    full = os.path.abspath(path)
    st = os.stat(full)
    digest = hashlib.sha1(f"{full}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:20]
    return digest, st.st_size, st.st_mtime_ns


def _entry_dir(model_name: str, key: str) -> str:
    return os.path.join(cache_root(), _slug(model_name), key)


def active_model() -> str | None:
    """The embedding model of the last index run, which a content search must use too."""
    try:
        with open(os.path.join(cache_root(), "active.json"), encoding="utf-8") as fh:
            return json.load(fh).get("model")
    except (OSError, ValueError):
        return None


def _set_active(model_name: str) -> None:
    os.makedirs(cache_root(), exist_ok=True)
    with open(os.path.join(cache_root(), "active.json"), "w", encoding="utf-8") as fh:
        json.dump({"model": model_name}, fh)


def lookup(path: str, model_name: str) -> Entry | None:
    """The entry for an unchanged file under ``model_name``, or None (never indexed, or changed)."""
    try:
        key, _, _ = file_key(path)
    except OSError:
        return None
    return _read_entry(_entry_dir(model_name, key), os.path.abspath(path))


def captions_for(path: str, model_name: str | None = None) -> list[str]:
    """The captions the active index holds for an unchanged file, in time order; ``[]`` when none.

    Reads ``meta.json`` only (never the embeddings), so it is cheap enough for a digest to call
    per clip; a file that was never indexed, changed since, or was indexed without captions
    gives ``[]``.
    """
    model_name = model_name or active_model()
    if not model_name:
        return []
    try:
        key, _, _ = file_key(path)
        with open(os.path.join(_entry_dir(model_name, key), "meta.json"), encoding="utf-8") as fh:
            meta = json.load(fh)
    except (OSError, ValueError):
        return []
    if not isinstance(meta, dict) or meta.get("format") != _FORMAT:
        return []
    caps = meta.get("captions")
    return [str(c) for c in caps if c] if isinstance(caps, list) else []


def _read_entry(directory: str, path: str) -> Entry | None:
    try:
        with open(os.path.join(directory, "meta.json"), encoding="utf-8") as fh:
            meta = json.load(fh)
        if meta.get("format") != _FORMAT:
            return None
        emb = np.load(os.path.join(directory, "emb.npy"))
    except (OSError, ValueError):
        return None
    if emb.shape[0] != len(meta.get("times") or []):
        return None
    return Entry(path=path, dir=directory, meta=meta, emb=emb)


# ---------------------------------------------------------------------------
# Media
# ---------------------------------------------------------------------------


_STILL_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".heic", ".exr", ".dpx", ".tga",
}  # fmt: skip
_STILL_CODECS = {"mjpeg", "png", "bmp", "tiff", "webp", "exr", "dpx", "targa", "jpeg2000", "heic"}


def _is_still(path: str, stream: dict, fmt: dict) -> bool:
    """A single-image input: an image extension, or an image codec with at most one frame."""
    if os.path.splitext(path)[1].lower() in _STILL_EXTENSIONS:
        return True
    frames = str(stream.get("nb_frames") or "")
    one = frames.isdigit() and int(frames) <= 1
    image_format = str(fmt.get("format_name") or "").endswith(("_pipe", "image2")) or (
        "image2" in str(fmt.get("format_name") or "")
    )
    return one or (image_format and stream.get("codec_name") in _STILL_CODECS)


def _rate(text) -> float:
    try:
        num, den = (float(x) for x in str(text or "0/1").split("/"))
        return num / den if den else 0.0
    except ValueError:
        return 0.0


def probe(path: str) -> dict:
    """``{duration, fps, width, height}`` of a file's first video stream; raises when it has none."""
    exe = proc.which_tool("ffprobe")
    if not exe:
        raise ResolveError("ffprobe was not found; install ffmpeg (brew install ffmpeg)")
    res = proc.safe_run(
        [
            exe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-protocol_whitelist",
            "file",
            "-show_entries",
            "stream=codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames,duration"
            ":format=duration,format_name",
            "-of",
            "json",
            path,
        ],
        timeout=60,
    )
    data = json.loads(res.stdout or "{}") if res.ok else {}
    streams = data.get("streams") or []
    if not streams:
        raise InvalidAddress("no video stream")
    s = streams[0]
    # avg_frame_rate is the rate of a variable-frame-rate file as played; r_frame_rate is the
    # timebase (often 90000/1 for such a file), so it is only the fallback.
    fps = _rate(s.get("avg_frame_rate")) or _rate(s.get("r_frame_rate"))
    if _is_still(path, s, data.get("format") or {}):
        # ffprobe gives a still a made-up duration (0.04 s); seeking into it drops the only frame.
        return {
            "duration": 0.0,
            "fps": 0.0,
            "width": int(s.get("width") or 0),
            "height": int(s.get("height") or 0),
        }
    raw = s.get("duration") or (data.get("format") or {}).get("duration")
    try:
        duration = float(raw)
    except (TypeError, ValueError):
        duration = 0.0
    if not math.isfinite(duration) or duration < 0:
        duration = 0.0
    return {
        "duration": duration,
        "fps": fps,
        "width": int(s.get("width") or 0),
        "height": int(s.get("height") or 0),
    }


def plan_times(duration: float, fps: float = 0.0, frames_per_clip: int = 0) -> list[float]:
    """Sample times in seconds: ``frames_per_clip`` evenly spread, or one per 4 s (3 to 24) when 0.

    Each time is the middle of an equal slice, so the first and last frame (often black or a
    slate) are not the ones sampled. A still or a one-frame file gives one time, 0.0.
    """
    if duration <= 0:
        return [0.0]
    n = frames_per_clip or min(
        AUTO_MAX_FRAMES, max(AUTO_MIN_FRAMES, math.ceil(duration / AUTO_STEP_SECONDS))
    )
    if fps > 0:
        n = min(n, max(1, int(duration * fps)))
    return [round(duration * (i + 0.5) / n, 3) for i in range(n)]


def extract_frames(path: str, times: list[float], out_dir: str) -> list[str]:
    """One JPEG per time (``f00.jpg``...), longest side ``THUMB_SIDE``; returns the file names.

    Each frame is its own fast input seek, so a long file is not decoded end to end.
    """
    ffmpeg = proc.which_tool("ffmpeg")
    if not ffmpeg:
        raise ResolveError("ffmpeg was not found; install it (brew install ffmpeg)")
    os.makedirs(out_dir, exist_ok=True)
    scale = (
        f"scale='if(gt(iw,ih),min({THUMB_SIDE},iw),-2)':'if(gt(iw,ih),-2,min({THUMB_SIDE},ih))'"
        ",format=yuvj420p"
    )
    names = []
    for i, t in enumerate(times):
        name = f"f{i:02d}.jpg"
        out = os.path.join(out_dir, name)
        # A seek of any size, even 0, drops the only frame of a still image: no -ss at t = 0.
        seek = ["-ss", f"{t:.3f}"] if t > 0 else []
        res = proc.safe_run(
            proc.ffmpeg_cmd(
                "-y",
                "-protocol_whitelist",
                "file",
                *seek,
                "-i",
                path,
                "-an",
                "-frames:v",
                "1",
                "-vf",
                scale,
                "-q:v",
                "3",
                out,
                ffmpeg=ffmpeg,
            ),
            timeout=120,
        )
        if not res.ok or not os.path.isfile(out) or os.path.getsize(out) == 0:
            raise ResolveError(f"ffmpeg could not decode a frame at {t:.2f}s of {path}")
        names.append(name)
    return names


# ---------------------------------------------------------------------------
# Models (the only torch code)
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _quiet_config_warnings():
    """Hide ``transformers`` log warnings while a model loads.

    The SigLIP 2 configs name text tokens (bos 49406, eos 49407) beyond the 32000-entry vocabulary
    and ``transformers`` warns about it on every load; the tokens are never used, so it is noise.
    Errors still show.
    """
    from transformers.utils import logging as hf_logging

    previous = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    try:
        yield
    finally:
        hf_logging.set_verbosity(previous)


def _features(out):
    """A feature tensor from ``get_*_features``, whether it returns a tensor or a model output."""
    return getattr(out, "pooler_output", out)


class Embedder:
    """SigLIP 2 through ``transformers``: unit-length image and text vectors in one space."""

    def __init__(self, model: str, device: str, local_only: bool = False):
        try:
            import torch
            from transformers import AutoModel, AutoProcessor
        except ImportError as exc:
            raise VisualIndexUnavailable(f"{exc.name or exc} is not installed") from exc
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        self.torch = torch
        self.device = device
        self.model_name = embed_model_id(model)
        cache = sam._cache_dir()
        kwargs = {"cache_dir": cache} if cache else {}
        if local_only:
            kwargs["local_files_only"] = True  # a search must never contact huggingface.co
        self._lock = threading.Lock()
        try:
            with _quiet_config_warnings():
                self.processor = AutoProcessor.from_pretrained(self.model_name, **kwargs)
                self.model = (
                    AutoModel.from_pretrained(self.model_name, **kwargs)
                    .to(device, dtype=torch.float32)
                    .eval()
                )
        except (OSError, ValueError) as exc:
            raise VisualIndexUnavailable(_load_failure(self.model_name, local_only, exc)) from exc
        if not callable(getattr(self.model, "get_text_features", None)):
            raise InvalidAddress(
                f"{self.model_name} has no text tower; the model must be a SigLIP or CLIP style one"
            )
        # Only SigLIP has a trained bias, which is what makes its sigmoid a probability.
        bias = getattr(self.model, "logit_bias", None)
        self.calibrated = bias is not None
        self.logit_scale = float(self.model.logit_scale.exp().item())
        self.logit_bias = float(bias.item()) if bias is not None else 0.0

    def _normalise(self, feats):
        feats = feats.float()
        return (feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-8)).cpu().numpy()

    def embed_images(self, paths: list[str]):
        from PIL import Image

        out = []
        with self._lock, self.torch.inference_mode():
            for i in range(0, len(paths), _BATCH):
                images = []
                for p in paths[i : i + _BATCH]:
                    with Image.open(p) as im:
                        images.append(im.convert("RGB"))
                inputs = self.processor(images=images, return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                out.append(self._normalise(_features(self.model.get_image_features(**inputs))))
        return np.concatenate(out, axis=0).astype(np.float32)

    def embed_text(self, queries: list[str]):
        with self._lock, self.torch.inference_mode():
            inputs = self.processor(
                text=[q.lower() for q in queries],
                padding="max_length",
                max_length=_TEXT_LENGTH,
                truncation=True,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items() if k != "attention_mask"}
            feats = _features(self.model.get_text_features(**inputs))
        return self._normalise(feats).astype(np.float32)

    def probability(self, cosine):
        """SigLIP's own calibration: the chance the text and the image belong together (0..1).

        None for a model without a trained bias (a CLIP style one): its cosine is all it has.
        """
        if not self.calibrated:
            return None
        z = self.logit_scale * np.asarray(cosine, dtype=np.float32) + self.logit_bias
        return 1.0 / (1.0 + np.exp(-z))

    def close(self) -> None:
        with self._lock:  # wait for a search or an index run that is using the model
            torch = self.torch
            self.model = self.processor = None
            if self.device == "mps" and hasattr(torch, "mps"):
                torch.mps.empty_cache()


class Captioner:
    """Florence-2 through ``transformers``: one short sentence per frame."""

    TASK = "<CAPTION>"

    def __init__(self, model: str, device: str):
        try:
            import torch
            from transformers import AutoProcessor, Florence2ForConditionalGeneration
        except ImportError as exc:
            raise VisualIndexUnavailable(f"{exc.name or exc} is not installed") from exc
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        self.torch = torch
        self.device = device
        self.model_name = caption_model_id(model)
        cache = sam._cache_dir()
        kwargs = {"cache_dir": cache} if cache else {}
        try:
            self.processor = AutoProcessor.from_pretrained(self.model_name, **kwargs)
            self.model = (
                Florence2ForConditionalGeneration.from_pretrained(self.model_name, **kwargs)
                .to(device, dtype=torch.float32)
                .eval()
            )
        except (OSError, ValueError) as exc:
            raise VisualIndexUnavailable(_load_failure(self.model_name, False, exc)) from exc

    def caption(self, paths: list[str]) -> list[str]:
        from PIL import Image

        out = []
        with self.torch.inference_mode():
            for p in paths:
                with Image.open(p) as im:
                    image = im.convert("RGB")
                inputs = self.processor(text=self.TASK, images=image, return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                ids = self.model.generate(**inputs, max_new_tokens=60, num_beams=3, do_sample=False)
                out.append(self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip())
        return out

    def close(self) -> None:
        torch = self.torch
        self.model = self.processor = None
        if self.device == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()


def _load_failure(model_name: str, local_only: bool, exc: Exception) -> str:
    if local_only:
        return (
            f"{model_name} is not in the local model cache, and a search never downloads: run "
            f"cutmaster_index_clips first ({exc})"
        )
    return f"could not load {model_name} (first use downloads it from huggingface.co): {exc}"


def load_embedder(model: str, device: str, local_only: bool = False) -> Embedder:
    """Build the real embedder. Tests replace this to run without torch."""
    return Embedder(model, device, local_only)


def load_captioner(model: str, device: str) -> Captioner:
    """Build the real captioner. Tests replace this to run without torch."""
    return Captioner(model, device)


_cached: dict = {}
_cached_lock = threading.Lock()


def get_embedder(model: str = DEFAULT_MODEL, device: str = "auto"):
    """The shared embedder for a search, kept loaded for the next one; never downloads.

    A search loads from the local model cache only (``VisualIndexUnavailable`` when the weights are
    not there). An index run does not use this: it builds and closes its own with ``load_embedder``,
    so a search with another model cannot close the model an index run is using.
    """
    name = embed_model_id(model)
    chosen = pick_device(device)
    with _cached_lock:
        held = _cached.get("embedder")
        if held is not None and held[0] == (name, chosen):
            return held[1]
        if held is not None:
            held[1].close()
            _cached.clear()
        emb = load_embedder(model, chosen, local_only=True)
        _cached["embedder"] = ((name, chosen), emb)
        return emb


def release() -> None:
    """Drop the shared search embedder (frees its memory; the next search loads it again)."""
    with _cached_lock:
        held = _cached.pop("embedder", None)
    if held is not None:
        held[1].close()


# ---------------------------------------------------------------------------
# Indexing
# ---------------------------------------------------------------------------


def _write_entry(directory: str, meta: dict, emb) -> None:
    np.save(os.path.join(directory, "emb.npy"), np.asarray(emb, dtype=np.float32))
    tmp = os.path.join(directory, f"meta.json.{uuid.uuid4().hex[:8]}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(meta, fh)
    os.replace(tmp, os.path.join(directory, "meta.json"))  # last: an entry exists once it has meta


def index_files(
    items: list[dict],
    *,
    model: str = DEFAULT_MODEL,
    caption: bool = False,
    caption_model: str = DEFAULT_CAPTION_MODEL,
    frames_per_clip: int = 0,
    device: str = "auto",
    progress=None,
) -> dict:
    """Index each ``{"path", "name"}`` in ``items``: decode, embed (and caption), write the entry.

    A file whose entry already exists (same path, size and mtime; same frame count if one was
    asked for; captions present if asked for) is not touched. A file that cannot be indexed
    (offline, no video stream, a decode failure) is reported and the run goes on. A failed ``mps``
    run is repeated on ``cpu`` and the result says so. ``progress(done, total)`` is called as files
    finish (files that need no work count as done at the start).
    """
    check_frames_per_clip(frames_per_clip)
    model_name = embed_model_id(model)
    cap_name = caption_model_id(caption_model) if caption else None
    started = time.monotonic()
    rows: list[dict] = []
    todo: list[tuple[dict, dict]] = []  # (item, row) still to do
    for item in items:
        path = os.path.abspath(item["path"])
        row = {"name": item.get("name") or os.path.basename(path), "path": path}
        if item.get("id"):
            row["unique_id"] = item["id"]
        rows.append(row)
        if not os.path.isfile(path):
            row.update(status="skipped", reason=_missing_reason(path))
            continue
        entry = lookup(path, model_name)
        if (
            entry is not None
            and (not frames_per_clip or entry.meta.get("n_frames") == frames_per_clip)
            and (
                not caption
                or (entry.meta.get("captions") and entry.meta.get("caption_model") == cap_name)
            )
        ):
            row.update(status="cached", frames=len(entry.times))
            continue
        todo.append((item, row))
    notes: list[str] = []
    used_device = None
    total = len(rows)
    done = total - len(todo)
    if progress:
        progress(done, total)
    if todo:
        chosen = pick_device(device)
        used_device = chosen
        # This run's own models: never the shared search embedder, which a search with another
        # model or device may close at any time.
        embedder = load_embedder(model, chosen)
        captioner = None
        try:
            captioner = load_captioner(caption_model, chosen) if caption else None
            for item, row in todo:
                t0 = time.monotonic()
                try:
                    _index_one(
                        row, item, model_name, cap_name, embedder, captioner, frames_per_clip
                    )
                except VisualIndexUnavailable:
                    raise
                except Exception as exc:  # noqa: BLE001 - one bad file must not stop the run
                    if used_device == "mps" and _is_device_error(exc):
                        notes.append(f"mps failed ({type(exc).__name__}: {exc}); repeated on cpu")
                        embedder.close()
                        if captioner is not None:
                            captioner.close()
                        used_device = "cpu"
                        embedder = load_embedder(model, "cpu")
                        captioner = load_captioner(caption_model, "cpu") if caption else None
                        try:
                            _index_one(
                                row,
                                item,
                                model_name,
                                cap_name,
                                embedder,
                                captioner,
                                frames_per_clip,
                            )
                        except Exception as exc2:  # noqa: BLE001
                            row.update(status="failed", reason=f"{type(exc2).__name__}: {exc2}")
                    else:
                        row.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
                row["seconds"] = round(time.monotonic() - t0, 3)
                done += 1
                if progress:
                    progress(done, total)
        finally:
            embedder.close()
            if captioner is not None:
                captioner.close()
    if any(r["status"] in ("indexed", "cached") for r in rows):
        _set_active(model_name)  # a fully cached re-run still makes this the model searches use
    counts = {
        s: sum(1 for r in rows if r["status"] == s)
        for s in ("indexed", "cached", "skipped", "failed")
    }
    indexed_rows = [r for r in rows if r["status"] == "indexed"]
    return {
        "model": model_name,
        "licence": licence_of(model_name),
        "licence_note": licence_note(model_name),
        "caption_model": cap_name,
        "caption_licence": licence_of(cap_name) if cap_name else None,
        "caption_licence_note": licence_note(cap_name) if cap_name else None,
        "device": used_device,
        "counts": counts,
        "seconds": round(time.monotonic() - started, 2),
        "seconds_per_clip": (
            round(sum(r["seconds"] for r in indexed_rows) / len(indexed_rows), 3)
            if indexed_rows
            else None
        ),
        "cache": cache_root(),
        "clips": rows,
        "notes": notes,
    }


def _is_device_error(exc: Exception) -> bool:
    """True for a failure of the accelerator, not of the file (a bad file fails on cpu too)."""
    text = f"{type(exc).__name__} {exc}".lower()
    return any(w in text for w in ("mps", "metal", "not implemented", "unsupported"))


def _index_one(row, item, model_name, cap_name, embedder, captioner, frames_per_clip) -> None:
    path = row["path"]
    key, size, mtime_ns = file_key(path)
    directory = _entry_dir(model_name, key)
    prior = _read_entry(directory, path)
    t0 = time.monotonic()
    try:
        info = probe(path)
    except InvalidAddress as exc:
        row.update(status="skipped", reason=str(exc))
        return
    if (
        prior is not None
        and captioner is not None
        and (not frames_per_clip or prior.meta.get("n_frames") == frames_per_clip)
    ):
        # Same frames, captions missing: caption them without decoding or embedding again.
        meta = dict(prior.meta)
        frames = [os.path.join(directory, n) for n in meta["frames"]]
        meta["captions"] = captioner.caption(frames)
        meta["caption_model"] = cap_name
        _write_entry(directory, meta, prior.emb)
        row.update(status="indexed", frames=len(frames), captioned_only=True)
        return
    times = plan_times(info["duration"], info["fps"], frames_per_clip)
    # Build beside the final folder and rename into place, so a reader never sees half an entry
    # and two overlapping runs cannot remove each other's work.
    work = f"{directory}.tmp-{uuid.uuid4().hex[:8]}"
    try:
        names = extract_frames(path, times, work)
        t_decode = time.monotonic()
        frames = [os.path.join(work, n) for n in names]
        emb = embedder.embed_images(frames)
        t_embed = time.monotonic()
        captions = captioner.caption(frames) if captioner is not None else None
        t_cap = time.monotonic()
        meta = {
            "format": _FORMAT,
            "path": path,
            "size": size,
            "mtime_ns": mtime_ns,
            "model": model_name,
            "n_frames": len(times) if frames_per_clip else 0,
            "times": times,
            "frames": names,
            "duration": info["duration"],
            "fps": info["fps"],
            "width": info["width"],
            "height": info["height"],
            "captions": captions,
            "caption_model": cap_name if captions else None,
            "created": time.time(),
        }
        _write_entry(work, meta, emb)
        shutil.rmtree(directory, ignore_errors=True)
        try:
            os.rename(work, directory)
        except OSError:
            # Another run finished this file between the two steps: keep theirs.
            shutil.rmtree(work, ignore_errors=True)
            if _read_entry(directory, path) is None:
                raise
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    row.update(
        status="indexed",
        frames=len(times),
        decode_seconds=round(t_decode - t0, 3),
        embed_seconds=round(t_embed - t_decode, 3),
        caption_seconds=round(t_cap - t_embed, 3) if captions else None,
    )


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


def search_entries(
    query: str, entries: list[Entry], embedder, *, min_score: float = 0.0
) -> list[dict]:
    """Score ``query`` against every frame of every entry; one row per entry, best first.

    ``score`` is SigLIP's probability (0..1) that the text and the best frame belong together
    (absent for a model that is not SigLIP, which has only ``cosine``, the raw similarity). ``frame_time`` is seconds from the start of the file.
    """
    if not (query or "").strip():
        raise InvalidAddress("query must not be empty")
    q = embedder.embed_text([query.strip()])[0]
    rows = []
    for e in entries:
        cos = np.asarray(e.emb) @ q
        i = int(np.argmax(cos))
        prob = embedder.probability(cos[i])  # None for a model that is not SigLIP
        score = None if prob is None else float(prob)
        if score is not None and score < min_score:
            continue
        rows.append(
            {
                "path": e.path,
                **({} if score is None else {"score": round(score, 4)}),
                "cosine": round(float(cos[i]), 4),
                "frame_time": e.times[i],
                "frame": int(round(e.times[i] * (e.meta.get("fps") or 0))),
                "frame_path": e.frame_path(i),
                "caption": e.caption(i),
            }
        )
    rows.sort(key=lambda r: -r["cosine"])  # the sigmoid is monotonic, so cosine orders both
    return rows


# ---------------------------------------------------------------------------
# Near-duplicates
# ---------------------------------------------------------------------------


def clip_similarity(entries: list[Entry]):
    """``(n, n)`` similarity of every pair of entries, 1.0 = the same pictures.

    For two files, each frame of one is matched to its most similar frame of the other, and those
    best matches are averaged; doing it both ways and averaging makes the score symmetric. A
    retake of the same setup matches frame for frame; a different shot of the same room does not.
    """
    n = len(entries)
    if n == 0:
        return np.zeros((0, 0), np.float32)
    allv = np.concatenate([np.asarray(e.emb, dtype=np.float32) for e in entries], axis=0)
    starts = np.cumsum([0] + [len(e.emb) for e in entries[:-1]])
    a = np.zeros((n, n), np.float32)
    for i, e in enumerate(entries):
        sims = np.asarray(e.emb, dtype=np.float32) @ allv.T  # (frames of i, all frames)
        best = np.maximum.reduceat(
            sims, starts, axis=1
        )  # (frames of i, n): best match in each file
        a[i] = best.mean(axis=0)
    return (a + a.T) / 2.0


def duplicate_groups(entries: list[Entry], threshold: float = DEFAULT_THRESHOLD) -> list[dict]:
    """Groups of entries whose pairwise similarity chains above ``threshold`` (two or more files).

    Single linkage: B joins A's group when B is close to any member, so the group's ``min_score``
    (the weakest pair inside it) tells how loose the chain is. Biggest group first.
    """
    if not 0.0 < threshold <= 1.0:
        raise InvalidAddress("threshold must be greater than 0 and at most 1")
    sim = clip_similarity(entries)
    n = len(entries)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            if sim[i, j] >= threshold:
                parent[find(i)] = find(j)
    members: dict[int, list[int]] = {}
    for i in range(n):
        members.setdefault(find(i), []).append(i)
    groups = []
    for idx in members.values():
        if len(idx) < 2:
            continue
        pairs = [float(sim[a, b]) for k, a in enumerate(idx) for b in idx[k + 1 :]]
        groups.append(
            {
                "indices": idx,
                "min_score": round(min(pairs), 4),
                "mean_score": round(sum(pairs) / len(pairs), 4),
                "scores": {
                    f"{a}:{b}": round(float(sim[a, b]), 4)
                    for k, a in enumerate(idx)
                    for b in idx[k + 1 :]
                },
            }
        )
    groups.sort(key=lambda g: (-len(g["indices"]), -g["mean_score"]))
    return groups


def group_sheet(
    entries: list[Entry],
    labels: list[str],
    out_path: str,
    *,
    cells: int = 6,
    tile_width: int = 200,
) -> dict:
    """A JPEG with one row per clip of a group: its name, then frames spread over the clip."""
    from PIL import Image, ImageDraw

    label_h = 16
    rows = []
    for e, label in zip(entries, labels, strict=True):
        n = len(e.times)
        picks = sorted({int(i) for i in np.linspace(0, n - 1, min(cells, n))})
        tiles = []
        for i in picks:
            with Image.open(e.frame_path(i)) as im:
                im = im.convert("RGB")
                th = max(2, round(im.height * tile_width / im.width))
                tiles.append(im.resize((tile_width, th)))
        rows.append((label, picks, tiles))
    tile_h = max(t.height for _, _, tiles in rows for t in tiles)
    columns = max(len(tiles) for _, _, tiles in rows)
    sheet = Image.new("RGB", (tile_width * columns, (tile_h + label_h) * len(rows)), (16, 16, 16))
    draw = ImageDraw.Draw(sheet)
    for r, (label, _, tiles) in enumerate(rows):
        y = r * (tile_h + label_h)
        draw.text((4, y + 2), label[:120], fill=(235, 235, 235))
        for c, tile in enumerate(tiles):
            sheet.paste(tile, (c * tile_width, y + label_h))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    sheet.save(out_path, quality=88)
    return {
        "path": out_path,
        "rows": [
            {"label": label, "frame_times": [e.times[i] for i in picks]}
            for (label, picks, _), e in zip(rows, entries, strict=True)
        ],
        "layout": "one row per clip, frames left to right in time order",
    }
