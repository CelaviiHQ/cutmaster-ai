"""A local visual index of media files: search clips by what is in them, find near-duplicate takes (L7-O-016, L7-O-017).

Everything here runs on the machine. A few frames of each file are decoded with ffmpeg, embedded
with SigLIP 2 or EmbeddingGemma 2 (text and image share one space, so a sentence can be scored
against a frame) and, if asked, captioned (Florence-2, or a Qwen3.5 model through ``utils.describe``)
so a result carries a description a person can read. Nothing is sent anywhere; the only network
use is the one-time download of the model weights from Hugging Face by the ``transformers``
library, and a search never downloads.

Models (recorded in docs/THIRD_PARTY.md), all through ``transformers`` and the same cache the SAM
and depth models use (``CUTMASTER_MODEL_CACHE`` or the Hugging Face cache). Each known model is
loaded at a pinned revision from safetensors:

* ``google/siglip2-base-patch16-224`` (Apache-2.0), ``base``, the default of a light machine: 224 px, fast.
* ``google/siglip2-so400m-patch14-384`` (Apache-2.0), ``large``: 384 px, slower, better at small things.
* ``google/embeddinggemma-2`` (Apache-2.0), ``gemma``: slower to index, better at matching a spoken
  line to a picture; the default of a standard or heavy machine (chosen by ``cutmaster_index_clips``).
* captions: ``florence-community/Florence-2-base-ft`` (MIT); ``large`` is the Large checkpoint (MIT).

Any other Hugging Face id is accepted as given (unpinned) and its licence is reported as unknown.

Index versioning: vectors of two models (or two revisions of one) are not comparable, so a search
ranks only the active index (``active.json``) and reports how many clips sit under another model.
Each entry's ``meta.json`` records ``model``, ``revision``, ``dim``, ``backend`` and ``space``.

The index is a folder of small entries, one per media file, in ``<cache>/<model>/<key>/`` where the
key hashes the file's path, size and modification time: a changed or moved file is a new entry and
an unchanged one is never decoded again. An entry holds ``meta.json``, the embeddings as ``.npy`` and
the sampled frames as small JPEGs (the frame a search result points at). ``CUTMASTER_INDEX_DIR``
moves the cache; the default is the user cache folder of the platform. Entries of files that
changed, moved or were deleted are never pruned: delete the folder to start again. An entry made
before revisions were recorded has none and is still accepted (its weights are the pinned ones).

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

from ..errors import AddressNotFound, InvalidAddress, ResolveError
from . import proc, sam
from .hf_offline import hf_offline, hf_online
from .lazy_numpy import np

__all__ = [
    "CAPTION_LICENCES",
    "DEFAULT_MODEL",
    "DEFAULT_THRESHOLD",
    "DUPLICATE_THRESHOLDS",
    "EMBED_DIMS",
    "EMBED_FAMILIES",
    "EMBED_LICENCES",
    "EMBED_REVISIONS",
    "Entry",
    "IndexJobRunning",
    "IndexNotBuilt",
    "VisualIndexUnavailable",
    "active_index",
    "active_model",
    "active_space",
    "cache_root",
    "borrow_embedder",
    "caption_model_id",
    "describe_elsewhere",
    "duplicate_groups",
    "embed_model_id",
    "file_key",
    "group_sheet",
    "index_files",
    "index_inventory",
    "indexed_elsewhere",
    "licence_note",
    "licence_of",
    "lookup",
    "plan_times",
    "ranked_index",
    "raise_nothing_to_search",
    "recovery_fields",
    "release",
    "search_entries",
    "space_of",
    "split_offline",
    "status",
    "threshold_for",
]

EMBED_SIZES = {
    "base": "google/siglip2-base-patch16-224",
    "large": "google/siglip2-so400m-patch14-384",
    "gemma": "google/embeddinggemma-2",
}
CAPTION_SIZES = {
    "base": "florence-community/Florence-2-base-ft",
    "large": "florence-community/Florence-2-large-ft",
}
EMBED_LICENCES = {
    "google/siglip2-base-patch16-224": "Apache-2.0",
    "google/siglip2-so400m-patch14-384": "Apache-2.0",
    "google/embeddinggemma-2": "Apache-2.0",
}
#: Pinned commits (read on the Hugging Face API 2026-12-17); tests/test_model_register.py checks
#: them against ``utils.model_register``. A Hugging Face id that is not here loads unpinned.
EMBED_REVISIONS = {
    "google/siglip2-base-patch16-224": "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2",
    "google/siglip2-so400m-patch14-384": "e8e487298228002f3d8a82e0cd5c8ea9c567f57f",
    "google/embeddinggemma-2": "f9972ac22e696a105c482202646979e33e4b5a1e",
}
CAPTION_REVISIONS = {
    "florence-community/Florence-2-base-ft": "0b03b6f15a4a211370fb204aee4e7dd48887ea37",
    "florence-community/Florence-2-large-ft": "26b734a54fdfbf9c398351eedfabb7f27fc470b7",
}
#: Which loader a model uses; a Hugging Face id that is not here is taken to be SigLIP style.
EMBED_FAMILIES = {
    "google/siglip2-base-patch16-224": "siglip",
    "google/siglip2-so400m-patch14-384": "siglip",
    "google/embeddinggemma-2": "gemma",
}
#: Vector size of the known models (an index entry records its own).
EMBED_DIMS = {
    "google/siglip2-base-patch16-224": 768,
    "google/siglip2-so400m-patch14-384": 1152,
    "google/embeddinggemma-2": 768,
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
#: The duplicate threshold of each model, used when a caller gives none (``DEFAULT_THRESHOLD`` for a
#: model not listed). Measured on nine public space clips with the same clip re-encoded, trimmed
#: 2 s and trimmed 8 s (a heavy trim), against every pair of different clips:
#:
#: * SigLIP 2 base: different clips score 0.78 at most; a 2 s trim 0.955; an 8 s trim 0.887.
#: * EmbeddingGemma 2: different clips 0.82 at most; a 2 s trim 0.952; an 8 s trim 0.920.
#:
#: At 0.95 the 2 s trims clear by 0.002 to 0.005 and the 8 s trims are missed. 0.88 (SigLIP) and
#: 0.90 (EmbeddingGemma 2) keep 0.10 and 0.08 above the highest different-clip pair and still catch
#: both trims. On real footage SigLIP 2 base once scored a different shot of the same place 0.89 to
#: 0.94, so a person who wants only true repeats raises ``threshold`` (0.95 or more). The so400m
#: model was not measured and takes the base value.
DUPLICATE_THRESHOLDS = {
    "google/siglip2-base-patch16-224": 0.88,
    "google/siglip2-so400m-patch14-384": 0.88,
    "google/embeddinggemma-2": 0.90,
}
#: Seconds to decode one sampled frame with ffmpeg (a seek and a scale), measured on an M4 Pro, and
#: to load a model that is already in the cache; both add to the embedding time in an estimate.
DECODE_SECONDS_PER_FRAME = 0.075
MODEL_LOAD_SECONDS = {"siglip": 3.0, "gemma": 4.0}
DEFAULT_CAPTION_MODEL = "base"
_GEMMA_MIN_TRANSFORMERS = (5, 19)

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

    @classmethod
    def missing(cls, names) -> VisualIndexUnavailable:
        """The error for missing packages, with the install line in its message."""
        return cls(f"missing: {', '.join(names)}. {cls.remediation}")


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


class IndexJobRunning(ResolveError):
    """An index job is already running; a second would race it for the active index."""

    code = "INDEX_JOB_RUNNING"
    category = "not_applied"
    remediation = "Poll cutmaster_job_status for the running job, then call again."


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

    @property
    def space(self) -> str:
        """The vector space this entry lives in (``space_of``); a legacy entry has no revision."""
        if isinstance(self.meta.get("space"), str) and self.meta["space"]:
            return self.meta["space"]
        dim = int(self.emb.shape[1]) if getattr(self.emb, "ndim", 0) == 2 else None
        model = self.meta.get("model") or "?"
        # An entry made before revisions were recorded was built from the pinned weights.
        return space_of(
            self.meta.get("backend") or "local",
            model,
            self.meta.get("revision") or EMBED_REVISIONS.get(model),
            dim,
        )

    @property
    def revision(self) -> str | None:
        return self.meta.get("revision") or EMBED_REVISIONS.get(self.meta.get("model") or "")

    @property
    def description(self) -> str | None:
        return self.meta.get("description") or None

    @property
    def shot_resolution_s(self) -> float | None:
        """How closely a shot boundary in ``meta["shots"]`` can be trusted, in seconds (None when unknown).

        The describer sees frames in pairs, so a boundary is good to about two sampling intervals: at
        the default one frame per 4 s that is about 8 s, not the frame.
        """
        value = self.meta.get("shot_resolution_s")
        return (
            float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None
        )

    def shot_at(self, t: float) -> dict | None:
        """The ``{start, end, description}`` of the shot covering ``t`` seconds, when shots were written."""
        for shot in self.meta.get("shots") or []:
            try:
                if float(shot["start"]) <= t <= float(shot["end"]):
                    return {k: shot[k] for k in ("start", "end", "description") if k in shot}
            except (KeyError, TypeError, ValueError):
                continue
        return None


# ---------------------------------------------------------------------------
# Models and cache
# ---------------------------------------------------------------------------


def embed_model_id(model: str = DEFAULT_MODEL) -> str:
    """The Hugging Face id for ``base`` or ``large``, or a Hugging Face id as given."""
    return _model_id(model or DEFAULT_MODEL, EMBED_SIZES, "model")


def caption_model_id(model: str = DEFAULT_CAPTION_MODEL) -> str:
    """The Hugging Face id for ``base``, ``large`` or a Qwen3.5 key (``utils.describe``), or an id as given."""
    key = (model or DEFAULT_CAPTION_MODEL).strip()
    d = _describe()
    if d is not None and d.is_describe_model(key):
        return d.DESCRIBE_MODELS[key]
    return _model_id(key, CAPTION_SIZES, "caption_model")


def _describe():
    """``utils.describe`` (the local Qwen3.5 describer; imports no torch), or None where it is absent."""
    try:
        from . import describe
    except ImportError:
        return None
    return describe


def is_vlm_caption(cap_name: str | None) -> bool:
    """True when ``cap_name`` (a repo) is a Qwen3.5 describer, which writes one description per clip."""
    d = _describe()
    return bool(cap_name and d is not None and cap_name in d.DESCRIBE_MODELS.values())


def revision_of(model_name: str | None) -> str | None:
    """The pinned commit of a known embedding or caption model, else None (an unpinned id)."""
    if not model_name:
        return None
    pin = EMBED_REVISIONS.get(model_name) or CAPTION_REVISIONS.get(model_name)
    if pin:
        return pin
    d = _describe()
    return d.REVISIONS.get(model_name) if d is not None else None


def embed_family(model_name: str) -> str:
    """``siglip`` or ``gemma``: the loader for ``model_name`` (an unknown id is taken to be SigLIP style)."""
    return EMBED_FAMILIES.get(model_name, "siglip")


def score_kind_of(model_name: str) -> str | None:
    """``probability`` (SigLIP's calibrated 0..1), ``cosine`` (EmbeddingGemma 2), None for an unknown id."""
    family = EMBED_FAMILIES.get(model_name)
    return {"siglip": "probability", "gemma": "cosine"}.get(family)


def threshold_for(model_name: str | None) -> float:
    """The duplicate threshold of ``model_name`` (``DEFAULT_THRESHOLD`` for a model without its own)."""
    return DUPLICATE_THRESHOLDS.get(model_name or "", DEFAULT_THRESHOLD)


def space_of(backend: str, model_name: str, revision: str | None, dim: int | None) -> str:
    """The vector space an index lives in: ``backend:repo@revision:dim``.

    Two indexes with the same space can be searched together; any difference means the scores are not
    comparable. A model whose revision is not known reads ``unpinned``.
    """
    return f"{backend}:{model_name}@{revision or 'unpinned'}:{dim if dim else '?'}"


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


def _known_licences() -> dict:
    d = _describe()
    return EMBED_LICENCES | CAPTION_LICENCES | (dict(d.LICENCES) if d is not None else {})


def licence_of(model_name: str) -> str:
    """The licence of a model this module knows, else a pointer to its model card."""
    return _known_licences().get(model_name, "unknown: read the model card on huggingface.co")


def licence_note(model_name: str) -> str | None:
    """A one-line warning when the model's licence is not one this module knows to be permissive."""
    lic = _known_licences().get(model_name)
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
        for name in ("torch", "torchvision", "transformers", "PIL", "numpy")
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


def _read_active() -> dict:
    try:
        with open(os.path.join(cache_root(), "active.json"), encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _recovered_model() -> str | None:
    """The model whose index folder was written to last (newest entry), or None.

    Used only when ``active.json`` is missing, unreadable or names a model with no index: an index
    that exists is never replaced by the tier's default model because a file was damaged. The one
    written to last is the one a person was using; the number of clips decides only a tie.
    """
    best = None
    for model, folder in _model_folders().items():
        count, newest = 0, 0.0
        try:
            with os.scandir(folder) as it:
                for entry in it:
                    if ".tmp-" in entry.name or not entry.is_dir():
                        continue
                    count += 1
                    newest = max(newest, entry.stat().st_mtime)
        except OSError:
            continue
        if count and (best is None or (newest, count) > best[:2]):
            best = (newest, count, model)
    return best[2] if best else None


def _usable_model_id(model: object) -> bool:
    """True for a model id an index can belong to: a known model, or one that has an index folder."""
    if not isinstance(model, str) or not model:
        return False
    return model in EMBED_FAMILIES or model in _model_folders()


def active_index() -> dict | None:
    """``{model, revision, space, recovered, note}`` of the index searches use, read once; None before any run.

    ``recovered`` is True (and ``note`` says why) when ``active.json`` was missing, unreadable or
    named a model that has no index, and the model was taken from the index folders instead. An
    ``active.json`` written before spaces were recorded holds only the model: its revision is the
    model's pin, which the earlier runs used.
    """
    data = _read_active()
    model = data.get("model")
    if _usable_model_id(model):
        revision = data.get("revision") if isinstance(data.get("revision"), str) else None
        revision = revision or EMBED_REVISIONS.get(model)
        space = data.get("space")
        if not (isinstance(space, str) and space):
            space = space_of("local", model, revision, EMBED_DIMS.get(model))
        return {
            "model": model,
            "revision": revision,
            "space": space,
            "recovered": False,
            "note": None,
        }
    found = _recovered_model()
    if found is None:
        return None
    revision = EMBED_REVISIONS.get(found)
    why = (
        f"active.json names {model!r}, which has no index"
        if model
        else "active.json was missing or unreadable"
    )
    return {
        "model": found,
        "revision": revision,
        "space": space_of("local", found, revision, EMBED_DIMS.get(found)),
        "recovered": True,
        "note": (
            f"{why}, so the most recently indexed model ({found}) is used. "
            "Run cutmaster_index_clips to write it again."
        ),
    }


def active_model() -> str | None:
    """The embedding model of the last index run, which a content search must use too."""
    active = active_index()
    return active["model"] if active else None


def active_space() -> str | None:
    """The vector space of the active index (``space_of``), or None before any index run."""
    active = active_index()
    return active["space"] if active else None


def ranked_index(entries: list) -> dict:
    """``{revision, space}`` of the entries a search ranked (so a report names what was really used)."""
    first = entries[0] if entries else None
    return {
        "revision": getattr(first, "revision", None),
        "space": getattr(first, "space", None),
    }


def recovery_fields(model_name: str | None) -> dict:
    """``{index_recovered, index_note}`` for a result, when the active model was recovered (else ``{}``)."""
    active = active_index()
    if active and active["recovered"] and active["model"] == model_name:
        return {"index_recovered": True, "index_note": active["note"]}
    return {}


def describe_elsewhere(elsewhere: dict[str, int]) -> str:
    """``{model: n}`` as words: ``3 under google/siglip2-base-patch16-224, 1 under ...``."""
    return ", ".join(f"{n} under {m}" for m, n in sorted(elsewhere.items()))


def split_offline(paths: list[str]) -> tuple[int, list[str]]:
    """``(offline, online)``: of clip file paths with no usable entry, those whose file is not on disk and the rest."""
    online = [p for p in paths if p and os.path.isfile(p)]
    return len(paths) - len(online), online


def raise_nothing_to_search(model_name: str, unindexed: int, offline: int, elsewhere: dict) -> None:
    """Raise why no clip in scope can be searched: all offline (no advice to give), or not indexed (with it)."""
    if unindexed == 0:
        raise AddressNotFound(
            f"every video clip in scope ({offline}) is offline: its file is not on disk, so there "
            "is nothing to search"
        )
    other = f"; {describe_elsewhere(elsewhere)} sit under another model" if elsewhere else ""
    gone = f"; {offline} more are offline" if offline else ""
    raise IndexNotBuilt(
        f"none of the {unindexed} online video clip(s) in scope is indexed under {model_name}, "
        f"the model of the last index run{other}{gone}"
    )


def _set_active(model_name: str, dim: int | None = None, revision: str | None = None) -> None:
    """Record the active index: written aside and renamed, so a crash never leaves a torn file."""
    os.makedirs(cache_root(), exist_ok=True)
    revision = revision or EMBED_REVISIONS.get(model_name)
    target = os.path.join(cache_root(), "active.json")
    tmp = f"{target}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "model": model_name,
                    "revision": revision,
                    "space": space_of(
                        "local", model_name, revision, dim or EMBED_DIMS.get(model_name)
                    ),
                    "set_at": time.time(),
                },
                fh,
            )
        os.replace(tmp, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp)
        raise


def _local_commit(model_name: str) -> str | None:
    """The commit the local Hugging Face cache resolves ``main`` to for ``model_name``, or None."""
    root = sam._cache_dir()
    if not root:
        try:
            from huggingface_hub import constants

            root = constants.HF_HUB_CACHE
        except ImportError:
            return None
    try:
        with open(
            os.path.join(root, "models--" + model_name.replace("/", "--"), "refs", "main"),
            encoding="utf-8",
        ) as fh:
            value = fh.read().strip()
    except OSError:
        return None
    return value if re.fullmatch(r"[0-9a-f]{40}", value) else None


def _expected_revision(model_name: str) -> str | None:
    """The revision an entry of ``model_name`` must have been built from to be used now.

    A known model's pin. A model that has none (a Hugging Face id given by the user) follows the
    weights actually in the local cache, else the revision the active index recorded, so a weight
    update never leaves vectors of two versions in one search.
    """
    pin = EMBED_REVISIONS.get(model_name)
    if pin:
        return pin
    local = _local_commit(model_name)
    if local:
        return local
    data = _read_active()
    if data.get("model") == model_name and isinstance(data.get("revision"), str):
        return data["revision"] or None
    return None


def lookup(path: str, model_name: str) -> Entry | None:
    """The entry for an unchanged file under ``model_name``, or None (never indexed, or changed).

    An entry built from another revision than the one in use (the pin, or for a model with none the
    weights in the local cache) is stale (None, so it is indexed again); one with no revision
    recorded predates pins and is accepted.
    """
    try:
        key, _, _ = file_key(path)
    except OSError:
        return None
    return _read_entry(_entry_dir(model_name, key), os.path.abspath(path), model_name)


def _model_folders() -> dict[str, str]:
    """``{model id: folder}`` for every model that has an index folder under ``cache_root()``."""
    root = cache_root()
    try:
        names = os.listdir(root)
    except OSError:
        return {}
    return {
        n.replace("--", "/"): os.path.join(root, n)
        for n in names
        if os.path.isdir(os.path.join(root, n))
    }


def models_by_path(paths: list[str]) -> dict[str, list[str]]:
    """``{path: [model id, ...]}``: which models hold an entry for each unchanged file.

    Cheap: one ``stat`` per path and one ``isfile`` per (path, model folder); no embedding is read.
    A path that is not a file on disk is left out.
    """
    out: dict[str, list[str]] = {}
    folders = None
    for path in paths:
        try:
            key, _, _ = file_key(path)
        except OSError:
            continue
        if folders is None:
            folders = _model_folders()
        out[path] = [
            model
            for model, folder in folders.items()
            if os.path.isfile(os.path.join(folder, key, "meta.json"))
        ]
    return out


def index_inventory(paths: list[str]) -> dict[str, int]:
    """``{model id: number of the files indexed under it}`` for ``paths`` (models with none are left out)."""
    counts: dict[str, int] = {}
    for models in models_by_path(paths).values():
        for model in models:
            counts[model] = counts.get(model, 0) + 1
    return counts


def indexed_elsewhere(paths: list[str], model_name: str) -> dict[str, int]:
    """For files not found under ``model_name``: ``{other model id: how many are indexed under it}``."""
    counts: dict[str, int] = {}
    for models in models_by_path(paths).values():
        if model_name in models:
            continue
        for model in models:
            counts[model] = counts.get(model, 0) + 1
    return counts


def elsewhere_note(elsewhere: dict[str, int], model_name: str) -> str | None:
    """What to tell the user when clips in scope sit under another model (None when none do)."""
    if not elsewhere:
        return None
    others = describe_elsewhere(elsewhere)
    return (
        f"Searched the active index ({model_name}) only. Clips indexed under another model are not "
        f"searched ({others}); run cutmaster_index_clips on them to bring them in (the active "
        "model stays the default), or switch with cutmaster_index_clips(model=...)."
    )


def captions_for(path: str, model_name: str | None = None) -> list[str]:
    """What the active index says about an unchanged file, in time order; ``[]`` when nothing.

    The sentences of its shots when a Qwen3.5 description was written, else the per-frame captions.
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
    shots = meta.get("shots")
    if isinstance(shots, list) and shots:
        found = [
            str(x.get("description")) for x in shots if isinstance(x, dict) and x.get("description")
        ]
        if found:
            return found
    caps = meta.get("captions")
    return [str(c) for c in caps if c] if isinstance(caps, list) else []


def _read_entry(directory: str, path: str, model_name: str | None = None) -> Entry | None:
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
    want = _expected_revision(model_name) if model_name else None
    if want and meta.get("revision") and meta["revision"] != want:
        return None  # built from other weights than the ones in use: the vectors are not comparable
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


@contextlib.contextmanager
def _hub_scope(local_only: bool):
    """A search's model load makes no Hub request; an index run's load may download.

    ``local_files_only`` stops ``transformers`` looking for weights, but ``huggingface_hub`` still
    asks the Hub about the agent harness while it builds a user-agent, so a search with the weights
    missing made a connection. ``utils.hf_offline`` switches the Hub off for the load (and puts it
    back, across threads). While an index run downloads, a search waits a few seconds and then says
    so, rather than switching it off under the download.
    """
    if not local_only:
        with hf_online():
            yield
        return
    stack = contextlib.ExitStack()
    try:
        stack.enter_context(hf_offline(timeout=5))
    except TimeoutError as exc:
        raise VisualIndexUnavailable(
            "a model is downloading for an index run right now; repeat the search in a moment"
        ) from exc
    with stack:
        yield


def _commit_of(model) -> str | None:
    """The commit a model was loaded from (``config._commit_hash``), for a model with no pin."""
    value = getattr(getattr(model, "config", None), "_commit_hash", None)
    return value if isinstance(value, str) and value else None


def _hub_kwargs(model_name: str, local_only: bool = False, pins: dict | None = None) -> dict:
    """Arguments for every ``from_pretrained``: cache folder, the pinned revision, safetensors only.

    A Hugging Face id that has no pin loads unpinned (as the user asked for it). ``local_only``
    is a search: it must never contact huggingface.co.
    """
    cache = sam._cache_dir()
    kwargs: dict = {"cache_dir": cache} if cache else {}
    pin = (pins or {**EMBED_REVISIONS, **CAPTION_REVISIONS}).get(model_name)
    if pin:
        kwargs["revision"] = pin
    kwargs["use_safetensors"] = True  # never unpickle weights
    if local_only:
        kwargs["local_files_only"] = True
    return kwargs


class SiglipEmbedder:
    """SigLIP 2 through ``transformers``: unit-length image and text vectors in one space."""

    family = "siglip"

    def __init__(self, model: str, device: str, local_only: bool = False):
        try:
            import torch
            from transformers import AutoModel, AutoProcessor
        except ImportError as exc:
            raise VisualIndexUnavailable.missing([str(exc.name or exc)]) from exc
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        self.torch = torch
        self.device = device
        self.model_name = embed_model_id(model)
        kwargs = _hub_kwargs(self.model_name, local_only)
        self._lock = threading.Lock()
        try:
            with _hub_scope(local_only), _quiet_config_warnings():
                self.processor = AutoProcessor.from_pretrained(self.model_name, **kwargs)
                self.model = (
                    AutoModel.from_pretrained(self.model_name, **kwargs)
                    .to(device, dtype=torch.float32)
                    .eval()
                )
        except (OSError, ValueError) as exc:
            raise VisualIndexUnavailable(_load_failure(self.model_name, local_only, exc)) from exc
        self.revision = EMBED_REVISIONS.get(self.model_name) or _commit_of(self.model)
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


#: The old name of ``SiglipEmbedder`` (it was the only embedder).
Embedder = SiglipEmbedder

#: EmbeddingGemma 2 puts its prompt in front of a search sentence (the model card's
#: ``SearchQuery`` prompt); a picture is the image token alone.
GEMMA_QUERY_PREFIX = "task: search result | query: "
GEMMA_IMAGE_PROMPT = "<|image|>"
_GEMMA_BATCH = 8


def gemma_dtype_name(device: str, requested: str | None = None, bf16_ok: bool = True) -> str:
    """``bfloat16`` on mps/cuda, ``float32`` on cpu; float16 is refused.

    EmbeddingGemma 2's activations overflow in float16 and the vectors come out NaN (model card),
    so a request for it is an error, not a silent substitution. ``bf16_ok`` is False for a CUDA
    card without bfloat16.
    """
    if requested is not None:
        name = str(requested).replace("torch.", "").lower()
        if name in ("float16", "fp16", "half"):
            raise InvalidAddress(
                "EmbeddingGemma 2 must not run in float16 (its activations overflow and the "
                "vectors are NaN, per the model card); use bfloat16 or float32"
            )
        if name in ("bfloat16", "bf16", "float32", "fp32"):
            return "bfloat16" if name in ("bfloat16", "bf16") else "float32"
        raise InvalidAddress(f"unknown dtype {requested!r}; use bfloat16 or float32")
    if device == "cpu":
        return "float32"
    return "bfloat16" if bf16_ok else "float32"


def _transformers_version() -> tuple[int, ...]:
    import importlib.metadata

    try:
        raw = importlib.metadata.version("transformers")
    except importlib.metadata.PackageNotFoundError:
        return ()
    parts = []
    for piece in raw.split(".")[:2]:
        digits = re.match(r"\d+", piece)
        parts.append(int(digits.group()) if digits else 0)
    return tuple(parts)


def gemma_supported() -> bool:
    """True when the installed ``transformers`` has EmbeddingGemma 2 (5.19 and later)."""
    return _transformers_version() >= _GEMMA_MIN_TRANSFORMERS


class GemmaEmbedder:
    """EmbeddingGemma 2 through ``transformers``: unit-length image and text vectors in one space.

    Native classes, no remote code and no sentence-transformers: ``AutoModel`` and ``AutoProcessor``,
    mean pooling of the last hidden state over the attention mask, then L2 normalisation (identical
    vectors to the sentence-transformers wrapper). It has no calibrated probability, so a result
    carries ``cosine`` only. ``text_only`` drops the vision tower (270M parameters instead of 740M)
    for a search, which only embeds the sentence. The audio tower is never loaded here
    (``audio_config=None``); the audio and sound-effect search loads the same model with it, so
    this is the one place to turn it on.
    """

    family = "gemma"
    calibrated = False

    def __init__(
        self,
        model: str,
        device: str,
        local_only: bool = False,
        text_only: bool = False,
        dtype: str | None = None,
    ):
        try:
            import torch
            from transformers import AutoModel, AutoProcessor
        except ImportError as exc:
            raise VisualIndexUnavailable.missing([str(exc.name or exc)]) from exc
        if not gemma_supported():
            raise VisualIndexUnavailable(
                "EmbeddingGemma 2 needs transformers 5.19 or later; update it "
                "(pip install -U 'cutmaster-ai[search]') or index with model='base' (SigLIP 2)"
            )
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        self.torch = torch
        self.device = device
        self.text_only = text_only
        self.model_name = embed_model_id(model)
        bf16_ok = device != "cuda" or bool(getattr(torch.cuda, "is_bf16_supported", lambda: True)())
        self.dtype = getattr(torch, gemma_dtype_name(device, dtype, bf16_ok))
        kwargs = _hub_kwargs(self.model_name, local_only)
        extra = {"audio_config": None, "dtype": self.dtype}
        if text_only:
            extra["vision_config"] = None
        self._lock = threading.Lock()
        try:
            with _hub_scope(local_only), _quiet_config_warnings():
                self.processor = AutoProcessor.from_pretrained(self.model_name, **kwargs)
                self.model = (
                    AutoModel.from_pretrained(self.model_name, **kwargs, **extra).to(device).eval()
                )
        except (OSError, ValueError) as exc:
            raise VisualIndexUnavailable(_load_failure(self.model_name, local_only, exc)) from exc
        self.revision = EMBED_REVISIONS.get(self.model_name) or _commit_of(self.model)

    def _to_device(self, inputs: dict) -> dict:
        return {
            k: v.to(self.device, dtype=self.dtype) if v.is_floating_point() else v.to(self.device)
            for k, v in inputs.items()
        }

    def _pool(self, inputs: dict):
        """Mean of the last hidden state over the attention mask, accumulated in float32, then unit length."""
        inputs = self._to_device(inputs)
        hidden = self.model(**inputs).last_hidden_state.float()
        mask = inputs["attention_mask"].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        pooled = pooled / pooled.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return pooled.cpu().numpy()

    def embed_images(self, paths: list[str]):
        from PIL import Image

        if self.text_only:
            raise InvalidAddress("this EmbeddingGemma 2 was loaded text-only (for a search)")
        out = []
        with self._lock, self.torch.inference_mode():
            for i in range(0, len(paths), _GEMMA_BATCH):
                images = []
                for p in paths[i : i + _GEMMA_BATCH]:
                    with Image.open(p) as im:
                        images.append(im.convert("RGB"))
                inputs = self.processor(
                    text=[GEMMA_IMAGE_PROMPT] * len(images),
                    images=[[im] for im in images],
                    padding=True,
                    return_tensors="pt",
                )
                out.append(self._pool(dict(inputs)))
        return np.concatenate(out, axis=0).astype(np.float32)

    def embed_text(self, queries: list[str]):
        with self._lock, self.torch.inference_mode():
            inputs = self.processor(
                text=[GEMMA_QUERY_PREFIX + q for q in queries],
                padding=True,
                return_tensors="pt",
            )
            return self._pool(dict(inputs)).astype(np.float32)

    def probability(self, cosine):
        """None: EmbeddingGemma 2 has no calibration, so a result carries ``cosine`` only."""
        return None

    def close(self) -> None:
        with self._lock:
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
            raise VisualIndexUnavailable.missing([str(exc.name or exc)]) from exc
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        self.torch = torch
        self.device = device
        self.model_name = caption_model_id(model)
        kwargs = _hub_kwargs(self.model_name)
        try:
            with _hub_scope(False):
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


class VlmCaptioner:
    """A Qwen3.5 model (``utils.describe``): one description and its shots per clip, not per frame."""

    def __init__(self, model: str, device: str):
        d = _describe()
        if d is None:
            raise VisualIndexUnavailable("the local describer (utils.describe) is not available")
        self.model_name = caption_model_id(model)
        key = next(k for k, repo in d.DESCRIBE_MODELS.items() if repo == self.model_name)
        self.device = device
        self._d = d
        self.describer = d.load_describer(
            key, device
        )  # DescribeUnavailable when the extra is missing

    def describe_clip(self, frame_paths: list[str], times: list[float]) -> dict:
        """``{description, shots, captions, note, model, revision, raw}`` (shot times in file seconds)."""
        return self._d.describe_clip(self.describer, frame_paths, times)

    def close(self) -> None:
        self.describer.close()


def _load_failure(model_name: str, local_only: bool, exc: Exception) -> str:
    if "safetensors" in str(exc).lower():
        return (
            f"{model_name} has no safetensors weights, and CutMaster loads safetensors only "
            f"(never pickled files): choose a model that ships model.safetensors ({exc})"
        )
    if local_only:
        return (
            f"{model_name} is not in the local model cache, and a search never downloads: run "
            f"cutmaster_index_clips first ({exc})"
        )
    return f"could not load {model_name} (first use downloads it from huggingface.co): {exc}"


def load_embedder(model: str, device: str, local_only: bool = False, text_only: bool = False):
    """Build the real embedder for the model's family. Tests replace this to run without torch.

    ``text_only`` (a search, which only embeds a sentence) loads just the text side where the model
    allows it (EmbeddingGemma 2); SigLIP always loads whole.
    """
    name = embed_model_id(model)
    if embed_family(name) == "gemma":
        return GemmaEmbedder(model, device, local_only, text_only)
    return SiglipEmbedder(model, device, local_only)


def load_captioner(model: str, device: str):
    """Build the real captioner (Florence-2 per frame, or a Qwen3.5 model per clip). Tests replace this."""
    if is_vlm_caption(caption_model_id(model)):
        return VlmCaptioner(model, device)
    return Captioner(model, device)


_cached: dict = {}
_cached_lock = threading.RLock()
_leases: dict[int, int] = {}  # id(embedder) -> borrowers
_retired: dict[int, object] = {}  # replaced while borrowed: closed when the last borrower is done


def _retire(embedder) -> None:
    """Close a replaced shared embedder now, or when its last borrower lets go (caller holds the lock)."""
    if _leases.get(id(embedder)):
        _retired[id(embedder)] = embedder
    else:
        embedder.close()


def get_embedder(model: str = DEFAULT_MODEL, device: str = "auto"):
    """The shared embedder for a search, kept loaded for the next one; never downloads.

    A search loads from the local model cache only (``VisualIndexUnavailable`` when the weights are
    not there). An index run does not use this: it builds and closes its own with ``load_embedder``,
    so a search with another model cannot close the model an index run is using. A caller that
    embeds more than once (a b-roll proposal) uses ``borrow_embedder`` so another search that
    changes the model cannot close it in between.
    """
    name = embed_model_id(model)
    chosen = pick_device(device)
    with _cached_lock:
        held = _cached.get("embedder")
        if held is not None and held[0] == (name, chosen):
            return held[1]
        if held is not None:
            _retire(held[1])
            _cached.clear()
        # A search only embeds its sentence: EmbeddingGemma 2 then loads without its vision tower.
        extra = {"text_only": True} if embed_family(name) == "gemma" else {}
        emb = load_embedder(model, chosen, local_only=True, **extra)
        _cached["embedder"] = ((name, chosen), emb)
        return emb


@contextlib.contextmanager
def borrow_embedder(model: str = DEFAULT_MODEL, device: str = "auto"):
    """The shared embedder, kept open until the block ends even if another search replaces it."""
    with _cached_lock:
        emb = get_embedder(model) if device == "auto" else get_embedder(model, device)
        _leases[id(emb)] = _leases.get(id(emb), 0) + 1
    try:
        yield emb
    finally:
        with _cached_lock:
            left = _leases.get(id(emb), 1) - 1
            if left > 0:
                _leases[id(emb)] = left
                retired = None
            else:
                _leases.pop(id(emb), None)
                retired = _retired.pop(id(emb), None)
        if retired is not None:
            retired.close()


def release() -> None:
    """Drop the shared search embedder (frees its memory; the next search loads it again)."""
    with _cached_lock:
        held = _cached.pop("embedder", None)
        if held is not None:
            _retire(held[1])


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
            and (not caption or _captioned(entry, cap_name))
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
    embedder = None
    if todo:
        chosen = pick_device(device)
        used_device = chosen

        def load_pair(dev: str):
            # This run's own models: never the shared search embedder, which a search with another
            # model or device may close at any time.
            emb = load_embedder(model, dev)
            try:
                return emb, (load_captioner(caption_model, dev) if caption else None)
            except BaseException:
                emb.close()
                raise

        try:
            embedder, captioner = load_pair(chosen)
        except (RuntimeError, TypeError) as exc:  # the accelerator failed while loading
            if chosen != "mps":
                raise
            notes.append(f"mps failed to load ({type(exc).__name__}: {exc}); repeated on cpu")
            used_device = "cpu"
            embedder, captioner = load_pair("cpu")
        try:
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
                        embedder, captioner = load_pair("cpu")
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
    dim = None
    done_rows = [r for r in rows if r["status"] in ("indexed", "cached")]
    if done_rows:
        for r in done_rows:  # the vector size of what this run indexed (one entry read is enough)
            found = lookup(r["path"], model_name)
            if found is not None:
                dim = int(found.emb.shape[1])
                break
    # The weights this run used: the pin, else the commit the loaded model came from, else (every
    # entry was cached, nothing loaded) the revision those entries are held to.
    revision = (
        EMBED_REVISIONS.get(model_name)
        or getattr(embedder, "revision", None)
        or _expected_revision(model_name)
    )
    if done_rows:
        _set_active(model_name, dim, revision)  # a fully cached re-run still makes this active
    for r in rows:
        if r.get("caption_note"):
            notes.append(f"{r['name']}: {r['caption_note']}")
    counts = {
        s: sum(1 for r in rows if r["status"] == s)
        for s in ("indexed", "cached", "skipped", "failed")
    }
    indexed_rows = [r for r in rows if r["status"] == "indexed"]
    return {
        "model": model_name,
        "revision": revision,
        "dim": dim or EMBED_DIMS.get(model_name),
        "backend": "local",
        "space": space_of("local", model_name, revision, dim or EMBED_DIMS.get(model_name)),
        "score_kind": score_kind_of(model_name),
        "licence": licence_of(model_name),
        "licence_note": licence_note(model_name),
        "caption_model": cap_name,
        "caption_revision": revision_of(cap_name) if cap_name else None,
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


def _captioned(entry: Entry, cap_name: str | None) -> bool:
    """True when the entry already holds captions or a description written by ``cap_name``."""
    meta = entry.meta
    return meta.get("caption_model") == cap_name and bool(
        meta.get("captions") or meta.get("description")
    )


def _caption_fields(captioner, cap_name: str, frames: list[str], times: list[float]) -> dict:
    """The ``meta.json`` fields a captioner writes for one clip.

    Florence-2 writes one sentence per frame (``captions``). A Qwen3.5 describer is called once per
    clip and also gives ``description`` and ``shots`` (``{start, end, description}`` in file
    seconds); ``captions[i]`` is then the description of the shot covering ``times[i]``. When the
    model's JSON could not be read, ``description`` is its raw text, ``shots`` is empty, ``captions``
    is None and ``caption_note`` says so.
    """
    fields: dict = {
        "caption_model": cap_name,
        "caption_revision": revision_of(cap_name),
        "description": None,
        "shots": [],
        "description_model": None,
        "description_revision": None,
        "shot_resolution_s": None,
    }
    if hasattr(captioner, "describe_clip"):
        res = captioner.describe_clip(frames, times)
        fields.update(
            captions=res.get("captions"),
            description=res.get("description"),
            shots=list(res.get("shots") or []),
            description_model=cap_name,
            description_revision=res.get("revision") or revision_of(cap_name),
            shot_resolution_s=res.get("resolution_s"),
        )
        if res.get("note"):
            fields["caption_note"] = res["note"]
    else:
        fields["captions"] = captioner.caption(frames)
    return fields


def _index_one(row, item, model_name, cap_name, embedder, captioner, frames_per_clip) -> None:
    path = row["path"]
    key, size, mtime_ns = file_key(path)
    directory = _entry_dir(model_name, key)
    prior = _read_entry(directory, path, model_name)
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
        # Same frames, captions missing or from another model: caption them without decoding or
        # embedding again.
        meta = dict(prior.meta)
        meta.pop("caption_note", None)
        frames = [os.path.join(directory, n) for n in meta["frames"]]
        meta.update(_caption_fields(captioner, cap_name, frames, list(meta["times"])))
        _write_entry(directory, meta, prior.emb)
        row.update(status="indexed", frames=len(frames), captioned_only=True)
        if meta.get("caption_note"):
            row["caption_note"] = meta["caption_note"]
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
        fields = (
            _caption_fields(captioner, cap_name, frames, times) if captioner is not None else {}
        )
        t_cap = time.monotonic()
        revision = getattr(embedder, "revision", None) or EMBED_REVISIONS.get(model_name)
        dim = int(emb.shape[1])
        meta = {
            "format": _FORMAT,
            "path": path,
            "size": size,
            "mtime_ns": mtime_ns,
            "model": model_name,
            "revision": revision,
            "dim": dim,
            "backend": "local",
            "space": space_of("local", model_name, revision, dim),
            "n_frames": len(times) if frames_per_clip else 0,
            "times": times,
            "frames": names,
            "duration": info["duration"],
            "fps": info["fps"],
            "width": info["width"],
            "height": info["height"],
            "captions": None,
            "caption_model": None,
            "created": time.time(),
        }
        meta.update(fields)
        if not (meta.get("captions") or meta.get("description")):
            meta["caption_model"] = None
        _write_entry(work, meta, emb)
        shutil.rmtree(directory, ignore_errors=True)
        try:
            os.rename(work, directory)
        except OSError:
            # Another run finished this file between the two steps: keep theirs.
            shutil.rmtree(work, ignore_errors=True)
            if _read_entry(directory, path, model_name) is None:
                raise
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    row.update(
        status="indexed",
        frames=len(times),
        decode_seconds=round(t_decode - t0, 3),
        embed_seconds=round(t_embed - t_decode, 3),
        caption_seconds=round(t_cap - t_embed, 3) if fields else None,
    )
    if meta.get("caption_note"):
        row["caption_note"] = meta["caption_note"]


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


def search_entries(
    query: str, entries: list[Entry], embedder, *, min_score: float = 0.0
) -> list[dict]:
    """Score ``query`` against every frame of every entry; one row per entry, best first.

    ``score`` is SigLIP's probability (0..1) that the text and the best frame belong together
    (absent for a model that is not SigLIP, which has only ``cosine``, the raw similarity: compare
    cosines within one result only). ``frame_time`` is seconds from the start of the file.
    ``description`` (the clip's) and ``shot`` (the ``{start, end, description}`` the best frame sits
    in) are there when the index was captioned with a Qwen3.5 model; they are for a person or Claude
    to read, never part of the ranking. ``shot_resolution_s`` says how closely the shot's start and
    end can be trusted (about two sampling intervals, 8 s at the default one frame per 4 s).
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
        row = {
            "path": e.path,
            **({} if score is None else {"score": round(score, 4)}),
            "cosine": round(float(cos[i]), 4),
            "frame_time": e.times[i],
            "frame": int(round(e.times[i] * (e.meta.get("fps") or 0))),
            "frame_path": e.frame_path(i),
            "caption": e.caption(i),
        }
        if e.description:
            row["description"] = e.description
        shot = e.shot_at(e.times[i])
        if shot:
            row["shot"] = shot
            if e.shot_resolution_s is not None:
                row["shot_resolution_s"] = e.shot_resolution_s  # a boundary is only this accurate
        rows.append(row)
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
