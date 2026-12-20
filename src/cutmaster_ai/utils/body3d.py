"""SAM 3D Body (Meta, SAM License) as a choice for ``cutmaster_track_body``: a 3D body fit per person.

SAM 3D Body reads one image and a person box and returns the body on the MHR rig (Momentum Human Rig,
Apache-2.0): a mesh in the camera's coordinates, 70 3D joints, their 2D projections, and the camera
(``focal_length``, ``pred_cam_t``). ``workflows/body_track.py`` runs it on every tracked person of every
frame; ``utils/bodyfit.py`` smooths and grounds the result; ``utils/bodyrender.py`` draws it.

Safety rules this module keeps (a test holds each one):

* **No network during a run.** The weights are downloaded by ``cutmaster-ai models fetch sam-3d-body``
  and the model's code by ``cutmaster-ai models fetch sam-3d-body-code`` (a GitHub archive at a pinned
  commit, SHA-256 checked); a run reads only the cache. Hugging Face is used in offline mode.
* **No remote code.** Meta's repository has no installable package, so the pinned archive is unpacked
  into the model cache (members checked against path traversal) and put on ``sys.path`` for the run.
  Its DINOv3 backbone variant calls ``torch.hub.load("facebookresearch/dinov3", source="github")``,
  which would fetch and execute code at run time: that checkpoint (``sam-3d-body-dinov3``) is
  therefore not offered here, only the ViT-H one, whose backbone is in the archive. Nothing is passed
  ``trust_remote_code``.
* **No pickle.** The checkpoint is loaded with ``torch.load(weights_only=True)``; one that needs more
  is refused, not loaded the unsafe way.
* **The rig loads as TorchScript, from the pinned revision.** MHR is built from ``assets/mhr_model.pt`` in
  ``facebook/sam-3d-body-vith`` (``MOMENTUM_ENABLED`` is set before Meta's code is imported, so an
  installed ``mhr`` or PyMomentum package never replaces it with a copy read from the working folder).
  That file ships under the SAM License inside the checkpoint repository; MHR upstream is Apache-2.0.
* **No Detectron2.** Meta's install pins Detectron2 only for its ViTDet person detector; CutMaster
  already has the boxes (RF-DETR, ByteTrack), so Detectron2 is neither installed nor imported.
* **The Hugging Face token is never read here**; every error text goes through ``scrub``.
* The code hard-codes ``cuda`` in its image estimator; this module drives the model itself with the
  device it was asked for (mps, cuda or cpu).

Nothing imports torch until a model is built, so the offline tests need no model.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import os
import re
import sys
import zipfile
from pathlib import Path

from ..errors import ResolveError
from . import machine, model_fetch, model_register
from .lazy_numpy import np

__all__ = [
    "CODE_COMMIT",
    "CODE_ID",
    "LICENCE",
    "LICENCE_NOTE",
    "MHR_LICENCE",
    "REGISTER_ID",
    "Body3DDeviceError",
    "Body3DEstimator",
    "Body3DGated",
    "Body3DUnavailable",
    "body3d_status",
    "check_missing_keys",
    "prepare_environment",
    "preflight",
    "scrub",
]

REGISTER_ID = "sam-3d-body"
CODE_ID = "sam-3d-body-code"
#: The commit of facebookresearch/sam-3d-body the archive is taken from (2026-12-20 main).
CODE_COMMIT = "b5c765a0d89d789985e186d396315e7590887b94"
LICENCE = "SAM License"
#: The rig is Apache-2.0 upstream, but the copy a run loads is the TorchScript ``assets/mhr_model.pt`` that
#: ships inside the SAM 3D Body checkpoint repository, which is under the SAM License.
MHR_LICENCE = "SAM License (as shipped in facebook/sam-3d-body-vith); MHR upstream is Apache-2.0"
LICENCE_NOTE = (
    "SAM 3D Body is under Meta's SAM License: commercial use is allowed; redistribution must carry the "
    "licence; no military, weapons, ITAR or espionage use. The body model it fits, MHR (Momentum Human "
    "Rig), is Apache-2.0 upstream; the TorchScript copy a run loads ships inside the SAM 3D Body repository "
    "under the SAM License. CutMaster does not ship the weights; you downloaded them from Hugging Face "
    "after accepting Meta's terms. Nothing leaves the machine."
)
HF_TOKEN_PATTERN = re.compile(r"hf_[A-Za-z0-9]{6,}")

#: Python modules the run imports, beyond what the 2D pose already needs.
_REQUIRED_MODULES = (
    "torch",
    "scipy",
    "moderngl",
    "cv2",
    "yacs",
    "roma",
    "einops",
    "timm",
    "omegaconf",
    "pytorch_lightning",
    "braceexpand",
)


class Body3DUnavailable(ResolveError):
    """The 3D extra, the model weights or its code are missing."""

    code = "BODY3D_UNAVAILABLE"
    category = "not_applied"
    remediation = (
        "Install the optional extra: pip install 'cutmaster-ai[body3d]', then download once: "
        "cutmaster-ai models fetch sam-3d-body; cutmaster-ai models fetch sam-3d-body-code. SAM 3D Body is gated: accept Meta's "
        "terms on https://huggingface.co/facebook/sam-3d-body-vith and log in with `hf auth login` "
        "first. Nothing downloads inside a tool call."
    )


class Body3DDeviceError(Body3DUnavailable):
    """The model could not be built or run on the device asked for (an Apple GPU out of memory, an
    operator ``mps`` lacks). The caller retries on the CPU; it is not a missing install."""

    code = "BODY3D_DEVICE"


class Body3DGated(Body3DUnavailable):
    """The SAM 3D Body weights are not on this machine and the account has no access to them."""

    code = "BODY3D_GATED"


def scrub(text) -> str:
    """Remove anything shaped like a Hugging Face token from an error text."""
    return model_fetch.scrub_secrets(HF_TOKEN_PATTERN.sub("hf_***", str(text)))


# ---------------------------------------------------------------------------
# Environment and cache
# ---------------------------------------------------------------------------


def body3d_status() -> dict:
    """What is installed, without importing torch: ``{available, missing}``."""
    missing = [m for m in _REQUIRED_MODULES if importlib.util.find_spec(m) is None]
    return {"available": not missing, "missing": missing}


def _spec(model_id: str) -> model_register.ModelSpec:
    spec = model_register.get_model(model_id)
    if spec is None:  # a register without the rows: a packaging error, not a user one
        raise Body3DUnavailable(f"{model_id} is not in the model register")
    return spec


def code_archive() -> Path | None:
    """The fetched code archive, or None."""
    spec = _spec(CODE_ID)
    path = model_fetch.weights_path(spec)
    return path if path and path.is_file() else None


def weights_files() -> dict[str, str] | None:
    """``{checkpoint, config, mhr}`` paths of the cached snapshot, or None when a file is missing
    (disk only, no network)."""
    spec = _spec(REGISTER_ID)
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    value = os.environ.get("CUTMASTER_MODEL_CACHE")
    cache = os.path.expanduser(value) if value else None
    out = {}
    for key, name in (
        ("checkpoint", "model.ckpt"),
        ("config", "model_config.yaml"),
        ("mhr", "assets/mhr_model.pt"),
    ):
        got = try_to_load_from_cache(spec.repo, name, cache_dir=cache, revision=spec.revision)
        if not isinstance(got, str):
            return None
        out[key] = got
    return out


def preflight() -> None:
    """Refuse a run that cannot start: the extra, the code archive, then the weights. Never downloads."""
    status = body3d_status()
    if not status["available"]:
        raise Body3DUnavailable(
            f"missing: {', '.join(status['missing'])}",
        )
    need = []
    if code_archive() is None:
        need.append(model_fetch.fetch_command(CODE_ID))
    if weights_files() is None:
        need.append(model_fetch.fetch_command(REGISTER_ID))
    if need:
        gate = (
            " SAM 3D Body is gated: accept Meta's terms at "
            f"https://huggingface.co/{_spec(REGISTER_ID).repo} while signed in and run `hf auth login` "
            "first."
            if any(REGISTER_ID in n for n in need)
            else ""
        )
        raise Body3DGated(
            "the SAM 3D Body files are not downloaded yet; run once: "
            + "; ".join(need)
            + ". A tool call never downloads."
            + gate,
            remediation="Run once: " + "; ".join(need) + "." + gate,
        )


#: Meta's model code hard-codes ``cuda`` in seven places (the ray condition, the hand crops, the wrist
#: indices). They are rewritten to the device of a tensor already in hand when the archive is unpacked, so the
#: model runs on Apple's ``mps`` or the CPU. Each rewrite must match the pinned commit exactly: a changed
#: file is refused, not guessed at. The SAM License allows modifications; the unpacked copy says so.
PATCH_VERSION = "device-2"
_BATCH_DEV = 'batch["img"].device'
PATCHES: tuple[tuple[str, str, str, int], ...] = (
    (
        "sam_3d_body/models/meta_arch/sam3d_body.py",
        ".repeat(B, N, 1, 1, 1)\n            .cuda()",
        f".repeat(B, N, 1, 1, 1)\n            .to({_BATCH_DEV})",
        1,
    ),
    (
        "sam_3d_body/models/meta_arch/sam3d_body.py",
        'recursive_to(batch_lhand, "cuda")',
        f"recursive_to(batch_lhand, {_BATCH_DEV})",
        1,
    ),
    (
        "sam_3d_body/models/meta_arch/sam3d_body.py",
        'recursive_to(batch_rhand, "cuda")',
        f"recursive_to(batch_rhand, {_BATCH_DEV})",
        1,
    ),
    (
        "sam_3d_body/models/meta_arch/sam3d_body.py",
        "torch.LongTensor([76, 40]).cuda()",
        "torch.LongTensor([76, 40]).to(joint_rotations.device)",
        2,
    ),
    (
        "sam_3d_body/models/meta_arch/sam3d_body.py",
        "torch.LongTensor([77, 41]).cuda()",
        "torch.LongTensor([77, 41]).to(joint_rotations.device)",
        2,
    ),
)


def _patch_device(root: Path) -> None:
    """Apply ``PATCHES`` under ``root`` (the unpacked repository); refuse when a source line is not
    where the pinned commit has it."""
    for rel, old, new, count in PATCHES:
        path = root / rel
        if not path.is_file():
            raise Body3DUnavailable(f"the code archive has no {rel}; fetch it again")
        text = path.read_text(encoding="utf-8")
        if text.count(old) != count:
            raise Body3DUnavailable(
                f"{rel} is not the pinned commit's file ({old!r} found {text.count(old)} times, "
                f"expected {count}); refusing to run code that was not read"
            )
        header = (
            ""
            if "# Modified by CutMaster" in text
            else (
                "# Modified by CutMaster AI: hard-coded cuda calls rewritten to the tensor's own device "
                "(SAM License section 1.a allows modifications).\n"
            )
        )
        path.write_text(header + text.replace(old, new), encoding="utf-8")


def unpack_code(archive: Path | None = None, dest: Path | None = None) -> Path:
    """Unpack the ``sam_3d_body`` package (and the licence) of the pinned archive into the cache and
    return the folder that holds it, ready for ``sys.path``.

    Only ``sam_3d_body/`` and ``LICENSE`` are extracted: the repository's ``tools/``, ``notebook/`` and
    ``demo.py`` are never put on the path where they could shadow a later import. Idempotent. Every
    member is checked: no absolute path, no ``..``, and the result stays under the destination.
    """
    archive = archive or code_archive()
    if archive is None:
        raise Body3DUnavailable(
            "the SAM 3D Body code is not downloaded",
            remediation=f"Run once: {model_fetch.fetch_command(CODE_ID)}",
        )
    dest = dest or Path(machine.model_cache_dir()) / CODE_ID / f"src-{CODE_COMMIT[:8]}"
    marker = dest / ".complete"
    root = dest / "code"
    stamp = f"{CODE_COMMIT}+{PATCH_VERSION}"
    if marker.is_file() and marker.read_text() == stamp and (root / "sam_3d_body").is_dir():
        return root
    if dest.is_dir():
        import shutil

        shutil.rmtree(dest)  # an older unpack: start clean so a patch is never applied twice
    root.mkdir(parents=True, exist_ok=True)
    base = root.resolve()
    prefix = f"sam-3d-body-{CODE_COMMIT}/"
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            name = member.filename
            if name.startswith("/") or ".." in Path(name).parts:
                raise Body3DUnavailable(f"the code archive has an unsafe member {name!r}; refused")
            rel = name[len(prefix) :] if name.startswith(prefix) else None
            if rel is None or not (rel.startswith("sam_3d_body/") or rel == "LICENSE"):
                continue
            target = (root / rel).resolve()
            if base != target and base not in target.parents:
                raise Body3DUnavailable(f"the code archive has an unsafe member {name!r}; refused")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(member))
    if not (root / "sam_3d_body").is_dir():
        raise Body3DUnavailable("the code archive does not hold sam_3d_body; fetch it again")
    _patch_device(root)
    marker.write_text(stamp)
    return root


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _quiet_stdout():
    """Meta's code ``print``s while it loads and runs; stdout is the MCP stream, so it goes to stderr."""
    with contextlib.redirect_stdout(sys.stderr):
        yield


def _cpu_mhr(mhr):
    """The MHR body model on the CPU, behind a module that takes and returns tensors on the caller's device.

    MHR's skinning runs in float64, which Apple's ``mps`` cannot do (``Cannot convert a MPS Tensor to
    float64``). It is a 10 ms step, so it stays on the CPU while the transformer runs on the GPU.
    """
    import torch

    class CpuMhr(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner.to("cpu")

        def forward(self, *tensors):
            device = tensors[0].device
            out = self.inner(*(t.to("cpu") for t in tensors))
            return tuple(o.to(device) for o in out)

    return CpuMhr(mhr)


#: Checkpoint keys that are expected to be absent: the MHR body model's buffers (the TorchScript rig is
#: loaded from ``assets/mhr_model.pt``, not from ``model.ckpt``).
_RIG_KEY_PREFIXES = (
    "head_pose.mhr.",
    "head_pose_hand.mhr.",
    "head_pose.hand_pose_comps_ori",
    "head_pose_hand.hand_pose_comps_ori",
)


def check_missing_keys(model_keys, checkpoint_keys) -> list[str]:
    """The model keys the checkpoint lacks that are not the MHR rig's: a clearly wrong checkpoint leaves
    the backbone or the decoders empty. Returns them (empty when the checkpoint fits)."""
    have = set(checkpoint_keys)
    return sorted(k for k in model_keys if k not in have and not k.startswith(_RIG_KEY_PREFIXES))


def prepare_environment() -> None:
    """Before Meta's code is imported: with the ``mhr`` pip package and PyMomentum installed, its
    ``mhr_head`` builds the rig from ``MHR.from_files`` in the working folder and ignores the
    checkpoint's own ``assets/mhr_model.pt``. Any value of ``MOMENTUM_ENABLED`` switches that off, so the
    rig always loads as TorchScript from the pinned revision."""
    os.environ.setdefault("MOMENTUM_ENABLED", "0")


class Body3DEstimator:
    """SAM 3D Body from the local cache. ``estimate`` is one forward per frame for all its boxes.

    ``hands`` False runs the body decoder only (still a full-body mesh: the hands stay in the
    model's default pose); True adds the two hand decoders, which is slower and only matters when the
    hands are the point.

    A failure on the Apple GPU or CUDA is not fatal: building the model raises ``Body3DDeviceError``
    (the caller retries on the CPU), and a forward that fails after loading moves the model to the CPU,
    says so in ``notes`` and runs again.
    """

    def __init__(self, device: str = "cpu", hands: bool = False):
        import torch

        preflight()
        files = weights_files()
        assert files is not None  # preflight checked
        prepare_environment()
        root = unpack_code()
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        self.torch = torch
        self.device = device
        self.hands = bool(hands)
        self.notes: list[str] = []
        try:
            with _quiet_stdout():
                self._build(files)
        except ResolveError:
            raise
        except Exception as exc:
            text = f"{type(exc).__name__}: {scrub(exc)[:300]}"
            if device != "cpu":
                raise Body3DDeviceError(f"could not load SAM 3D Body on {device}: {text}") from None
            raise Body3DUnavailable(f"could not load SAM 3D Body: {text}") from None

    def _build(self, files: dict) -> None:
        from sam_3d_body.models.meta_arch import SAM3DBody
        from sam_3d_body.sam_3d_body_estimator import SAM3DBodyEstimator
        from sam_3d_body.utils.checkpoint import load_state_dict
        from sam_3d_body.utils.config import get_config

        torch, device = self.torch, self.device
        cfg = get_config(files["config"])
        cfg.defrost()
        cfg.MODEL.MHR_HEAD.MHR_MODEL_PATH = files["mhr"]
        cfg.freeze()
        if "dinov3" in str(getattr(cfg.MODEL.BACKBONE, "TYPE", "")).lower():
            raise Body3DUnavailable(
                "this checkpoint uses a DINOv3 backbone, which Meta's code fetches with torch.hub "
                "from GitHub at run time; that is refused here. Use model='sam-3d-body' (the ViT-H "
                "checkpoint)."
            )
        model = SAM3DBody(cfg)
        ckpt = torch.load(files["checkpoint"], map_location="cpu", weights_only=True)
        state = ckpt.get("state_dict", ckpt)
        lacking = check_missing_keys(model.state_dict().keys(), state.keys())
        if lacking:
            raise Body3DUnavailable(
                f"the checkpoint does not match the model: {len(lacking)} weight(s) are missing "
                f"(for example {lacking[:3]}); fetch it again with `cutmaster-ai models fetch "
                f"{REGISTER_ID}`"
            )
        load_state_dict(model, state, strict=False)
        model.to(device).eval()
        if device == "mps":  # MHR skins in float64, which mps cannot do
            for head in (model.head_pose, getattr(model, "head_pose_hand", None)):
                if head is not None:
                    head.mhr = _cpu_mhr(head.mhr)
        self.model = model
        self._estimator = SAM3DBodyEstimator(model, cfg)
        self.faces = np.asarray(self._estimator.faces, np.int64)
        self._recursive_to = importlib.import_module("sam_3d_body.utils").recursive_to
        self._prepare_batch = importlib.import_module(
            "sam_3d_body.data.utils.prepare_batch"
        ).prepare_batch

    def _to_cpu(self, why: str) -> None:
        self.notes.append(f"SAM 3D Body failed on {self.device} ({why}); ran on cpu")
        self.model.to("cpu")
        self.device = "cpu"

    def estimate(self, rgb, boxes) -> list[dict]:
        """One dict per box (xyxy, pixels of ``rgb``): ``verts`` ``(V, 3)`` metres, camera system,
        without translation; ``cam_t`` ``(3,)``; ``focal`` px; ``kp3d`` ``(70, 3)``; ``kp2d``
        ``(70, 2)`` px of ``rgb``. Empty for no boxes."""
        boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
        if not len(boxes):
            return []
        try:
            return self._infer(rgb, boxes)
        except (RuntimeError, NotImplementedError, MemoryError) as exc:
            if self.device == "cpu":
                raise
            self._to_cpu(f"{type(exc).__name__}: {scrub(exc)[:120]}")
            return self._infer(rgb, boxes)

    def _infer(self, rgb, boxes) -> list[dict]:
        torch = self.torch
        est = self._estimator
        with torch.no_grad(), _quiet_stdout():
            batch = self._prepare_batch(rgb, est.transform, boxes)
            batch = self._recursive_to(batch, self.device)
            self.model._initialize_batch(batch)
            out = self.model.run_inference(
                rgb,
                batch,
                inference_type="full" if self.hands else "body",
                transform_hand=est.transform_hand,
                thresh_wrist_angle=est.thresh_wrist_angle,
            )
        pose_output = out[0] if self.hands else out
        mhr = self._recursive_to(self._recursive_to(pose_output["mhr"], "cpu"), "numpy")
        results = []
        for i in range(len(boxes)):
            results.append(
                {
                    "verts": np.asarray(mhr["pred_vertices"][i], np.float32),
                    "cam_t": np.asarray(mhr["pred_cam_t"][i], np.float64),
                    "focal": float(np.asarray(mhr["focal_length"][i]).reshape(-1)[0]),
                    "kp3d": np.asarray(mhr["pred_keypoints_3d"][i], np.float32),
                    "kp2d": np.asarray(mhr["pred_keypoints_2d"][i], np.float32),
                }
            )
        return results

    def close(self) -> None:
        import gc

        self.model = None
        self._estimator = None
        gc.collect()
        if self.device == "mps":
            self.torch.mps.empty_cache()
        elif self.device == "cuda":
            self.torch.cuda.empty_cache()
