"""Every local model CutMaster runs: licence, pin, size, memory, speed, and the tier it suits.

One table (``MODELS``) in one place, so ``utils.model_advice`` and ``cutmaster-ai doctor`` can say
what a machine can run without importing a model module. The values are the ones the existing
modules hold (``utils.sam``, ``depth``, ``detect``, ``birefnet``, ``visual_index``, ``transnet``,
``vad``, ``beats``): those modules still own their defaults and pins, and
``tests/test_model_register.py`` fails when this table drifts from them. A model that a later
feature adds is one more ``ModelSpec`` row (plus a ``FEATURES`` row for a new feature).

Sizes on disk are the weights file's size on the Hugging Face Hub (read 2026-12-17). Other numbers
that were not measured are listed in the row's ``estimated`` field, and a speed says on which
machine it was measured. ``min_ram_gb`` is the least memory the model can run in at all,
``rec_ram_gb`` the amount it runs comfortably in (beside Resolve), ``peak_ram_gb`` what the
process was measured to peak at. Memory is system RAM (Apple unified memory included);
``min_vram_gb`` and ``rec_vram_gb`` are the same two figures for a CUDA card's memory, used when
the model runs on CUDA. ``min_tier`` is the lowest machine tier (``utils.machine``) the model is
recommended for.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .machine import TIERS

__all__ = [
    "FEATURES",
    "MODELS",
    "NO_LOCAL_DEFAULT",
    "ModelSpec",
    "Speed",
    "feature_models",
    "get_model",
]

#: Licences that allow commercial use, as the existing modules record them.
_PERMISSIVE = {"Apache-2.0", "MIT", "BSD-3-Clause", "ISC"}
#: Licences that are not permissive but allow commercial use under conditions (read in full): the
#: SAM License. A row under one is ``commercial_use`` but still never a default (see ``choice_only``).
_COMMERCIAL_WITH_CONDITIONS = {"SAM License"}


@dataclass(frozen=True)
class Speed:
    """How fast a model ran: ``value`` in ``unit`` on ``on``. ``basis`` is measured or estimate."""

    value: float
    unit: str  # "s/frame" (seconds a frame), "s/person-frame" (a person on a frame), "frames/s" or "x realtime"
    basis: str  # "measured" | "estimate"
    on: str  # the hardware it was measured on, e.g. "Apple M4 Pro"


@dataclass(frozen=True)
class ModelSpec:
    id: str
    feature: str
    label: str
    extra: str | None  # the cutmaster-ai extra that installs its runtime; None = nothing to install
    licence: str
    size_gb: float  # on disk, weights only
    min_ram_gb: float
    rec_ram_gb: float
    devices: tuple[str, ...]  # device classes it runs on: mps, cuda, cpu
    min_tier: str
    default: bool = False  # the size/model the tool uses when none is asked for
    repo: str | None = None  # Hugging Face repository, where it has one
    revision: str | None = None  # pinned commit of ``repo``, where the code pins one
    peak_ram_gb: float | None = None
    min_vram_gb: float | None = None
    rec_vram_gb: float | None = None
    speed: dict[str, Speed] = field(default_factory=dict)  # device class -> speed
    estimated: tuple[str, ...] = ()  # numeric fields above that are estimates, not measurements
    note: str = ""
    #: Machine tiers on which this model is the default pick, where it is not the plain default
    #: (a stronger machine gets a bigger model). Empty = no preference; ``recommend`` then uses its
    #: usual rule. Each entry is one of ``utils.machine.TIERS``.
    tier_default: tuple[str, ...] = ()
    #: One weights file that is not on the Hugging Face Hub, and its SHA-256 (the pin; there is no
    #: revision). ``cutmaster-ai models fetch <id>`` downloads it and checks the hash.
    url: str | None = None
    sha256: str | None = None
    #: True when the Hugging Face repository is gated: the user accepts the owner's terms on the model
    #: page and logs in to Hugging Face before the download works (``doctor`` says so, no network).
    gated: bool = False
    #: Files of ``repo`` that ``cutmaster-ai models fetch`` skips (glob patterns): a second copy of the
    #: weights in another format that the code never loads.
    ignore_patterns: tuple[str, ...] = ()
    #: What a licence that is not in ``_PERMISSIVE`` actually allows, when "not for commercial work"
    #: would be wrong (the SAM License allows commercial use). Empty = the plain warning.
    licence_note: str = ""
    #: True for a model that is only ever an explicit choice: never ``default``, never the pick
    #: ``recommend`` puts forward, whatever its licence allows (owner policy: defaults are permissive).
    choice_only: bool = False
    #: Files of ``repo`` the loader needs. ``fetch`` and the tool's cache check treat the model as
    #: downloaded only when every one is in the cache (an interrupted download leaves a partial folder).
    required_files: tuple[str, ...] = ()

    @property
    def commercial_use(self) -> bool:
        """True when the licence allows commercial use: ``_PERMISSIVE`` or ``_COMMERCIAL_WITH_CONDITIONS``."""
        return self.licence in _PERMISSIVE or self.licence in _COMMERCIAL_WITH_CONDITIONS

    @property
    def downloads(self) -> bool:
        """True when the weights are downloaded: from the Hugging Face Hub into the model cache on
        first use (``repo``), or one file from ``url`` that the fetch command downloads.

        TransNetV2's weights ride in a pip wheel, Silero's are in its wheel and librosa has none.
        """
        return self.repo is not None or self.url is not None

    @property
    def negligible(self) -> bool:
        """True for a model so small that memory does not decide anything (no download, under 50 MB).

        Silero VAD and librosa: they run on any machine, and a remote run would never pay.
        """
        return not self.downloads and self.size_gb < 0.05

    def __post_init__(self):
        if self.min_tier not in TIERS:
            raise ValueError(f"{self.id}: min_tier must be one of {TIERS}")
        if not set(self.tier_default) <= set(TIERS):
            raise ValueError(f"{self.id}: tier_default must be tiers from {TIERS}")
        if self.choice_only and (self.default or self.tier_default):
            raise ValueError(f"{self.id}: a choice_only model is never a default")
        if self.url and not (self.url.startswith("https://") and self.sha256):
            raise ValueError(f"{self.id}: a url must be https and come with its sha256")


#: Features whose tool default is not a local model (``diarize``: the Deepgram transcript's labels), so
#: every row of theirs is an explicit choice, none is a ``default``, and ``recommend`` has no local
#: model to put forward (``use`` is None); ``models_report`` leaves them out.
NO_LOCAL_DEFAULT = frozenset({"diarize", "body3d"})

#: feature id -> (what it does, the tool that runs it).
FEATURES: dict[str, tuple[str, str]] = {
    "segment": (
        "Mask an object from points, boxes or words (SAM 2.1; SAM 3 by choice)",
        "cutmaster_segment_object",
    ),
    "detect_text": (
        "Find an object from a phrase, to prompt SAM",
        "cutmaster_segment_object (text)",
    ),
    "cutout": ("Cut out the foreground subject (BiRefNet)", "cutmaster_cutout_subject"),
    "depth": ("Relative depth map of a clip (Depth Anything V2)", "cutmaster_estimate_depth"),
    "clip_search": (
        "Search clips by what is in them; find retakes (SigLIP 2, EmbeddingGemma 2)",
        "cutmaster_index_clips, cutmaster_search_clips",
    ),
    "captions": (
        "One-sentence frame descriptions for the index (Florence-2)",
        "cutmaster_index_clips",
    ),
    "describe": (
        "Describe a shot or a clip in words, offline (Qwen3.5)",
        "cutmaster_describe_shot, cutmaster_index_clips (caption)",
    ),
    "shot_cuts": (
        "Find shot cuts, jump cuts and transitions (OmniShotCut; TransNetV2 as a choice)",
        "cutmaster_find_shot_cuts",
    ),
    "speech_vad": ("Tell speech from noise when cutting silence (Silero)", "cutmaster_cut_prepare"),
    "beats": (
        "Tempo, beats and bars of a music file (Beat This!; librosa as a choice)",
        "cutmaster_detect_beats",
    ),
    "sections": (
        "Song sections on the bar grid (self-similarity)",
        "cutmaster_detect_beats (sections), cutmaster_mark_beats (which=sections)",
    ),
    "stems": (
        "Split audio into vocals, drums, bass and other (HT Demucs)",
        "cutmaster_separate_stems",
    ),
    "reframe": (
        "Reframe to 9:16 around a tracked subject (RF-DETR, ByteTrack, YuNet)",
        "cutmaster_auto_reframe",
    ),
    "diarize": (
        "Who speaks when, locally (pyannote community-1, by choice)",
        "cutmaster_speaker_switch (model=)",
    ),
    "pose": (
        "2D body pose of every person in a shot, for overlays and joint-driven effects (ViTPose)",
        "cutmaster_track_body, cutmaster_attach_joint",
    ),
    "body3d": (
        "3D body fit per person for digital doubles, shadows and holdouts (SAM 3D Body, by choice)",
        "cutmaster_track_body (model=sam-3d-body)",
    ),
}

_M4 = "Apple M4 Pro"
_T = ("mps", "cuda", "cpu")
_EST = ("min_ram_gb", "rec_ram_gb", "min_vram_gb", "rec_vram_gb")


#: Pinned commits of the SAM 2.1 repositories (Hub API, 2026-12-17; the cached ``small`` snapshot is
#: the same commit). ``utils.sam.REVISIONS`` holds the copy the loader uses; a test compares the two.
_SAM_REVISIONS = {
    "tiny": "de431c4043854a71d8101e17995dfe596bf101a5",
    "small": "ee5bba1d82bb8749febdf90f45e84b687142ba03",
    "base_plus": "b7320756a13354e7530a63935656d35b2f91a290",
    "large": "665f8e2ad61cf5f53d65644ff27c8ee525124610",
}


def _sam(
    size: str,
    repo_size: str,
    gb: float,
    ram: tuple[float, float],
    vram: tuple[float, float],
    tier: str,
    **kw,
):
    return ModelSpec(
        id=f"sam2.1-{size}",
        feature="segment",
        label=f"SAM 2.1 {size.replace('_', ' ')}",
        extra="sam",
        licence="Apache-2.0",
        repo=f"facebook/sam2.1-hiera-{repo_size}",
        revision=_SAM_REVISIONS[size],
        size_gb=gb,
        min_ram_gb=ram[0],
        rec_ram_gb=ram[1],
        min_vram_gb=vram[0],
        rec_vram_gb=vram[1],
        devices=_T,
        min_tier=tier,
        estimated=_EST,
        **kw,
    )


def _depth(
    size: str,
    gb: float,
    ram: tuple[float, float],
    vram: tuple[float, float],
    tier: str,
    licence: str,
    **kw,
):
    return ModelSpec(
        id=f"depth-anything-v2-{size}",
        feature="depth",
        label=f"Depth Anything V2 {size}",
        extra="depth",
        licence=licence,
        repo=f"depth-anything/Depth-Anything-V2-{size.capitalize()}-hf",
        size_gb=gb,
        min_ram_gb=ram[0],
        rec_ram_gb=ram[1],
        min_vram_gb=vram[0],
        rec_vram_gb=vram[1],
        devices=_T,
        min_tier=tier,
        estimated=_EST,
        **kw,
    )


MODELS: tuple[ModelSpec, ...] = (
    # --- masks and tracking: utils.sam ---
    _sam("tiny", "tiny", 0.16, (8, 16), (4, 6), "light"),
    _sam(
        "small",
        "small",
        0.18,
        (8, 16),
        (4, 6),
        "standard",
        default=True,
        speed={"mps": Speed(0.5, "s/frame", "measured", _M4)},  # per object, 0.45 to 0.65
    ),
    _sam("base_plus", "base-plus", 0.32, (8, 16), (4, 6), "standard"),
    _sam("large", "large", 0.9, (16, 24), (8, 12), "heavy"),
    ModelSpec(
        id="sam3",
        feature="segment",
        label="SAM 3 (words, boxes, points; tracks every instance)",
        extra="sam3",
        licence="SAM License",  # commercial use allowed with conditions; an explicit choice only
        choice_only=True,
        licence_note=(
            "SAM 3 is under Meta's SAM License: commercial use is allowed, with conditions "
            "(redistribution carries the licence; no military, weapons, ITAR or espionage use)."
        ),
        repo="facebook/sam3",
        revision="3c879f39826c281e95690f02c7821c4de09afae7",
        gated=True,
        ignore_patterns=("sam3.pt",),  # Meta's own checkpoint; transformers loads model.safetensors
        required_files=(
            "config.json",
            "model.safetensors",
            "processor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.json",
            "merges.txt",
        ),
        size_gb=3.44,
        min_ram_gb=16,
        rec_ram_gb=32,
        peak_ram_gb=16.6,  # GPU memory, bf16, the most measured: 25 instances over 120 frames
        min_vram_gb=8,
        rec_vram_gb=16,
        devices=_T,
        min_tier="standard",
        # one person, fp32, 1008 px. The cost grows with the instances found: bf16 measured 2.0 s a
        # frame for 2 instances, 4.9 for 4, 5.5 for 8 and 9.7 for 25 (utils.sam3 holds the fit)
        speed={"mps": Speed(2.5, "s/frame", "measured", _M4)},
        estimated=("min_ram_gb", "min_vram_gb", "rec_vram_gb"),
        note=(
            "gated on Hugging Face: accept the terms on the model page and log in (hf auth login), "
            "then run `cutmaster-ai models fetch sam3`; runs every instance of a phrase in one pass, "
            "so the cost per frame grows far less per object than SAM 2.1. Peak GPU memory grows "
            "with the instances found and the frames: about 0.9 + 0.21 GB per instance + 0.092 GB "
            "per frame (3.2 GB for 2 instances over 24 frames, 7.7 GB for 8 over 60, 16.6 GB for "
            "25 over 120, measured on an M4 Pro in bf16)"
        ),
    ),
    # --- text to box: utils.detect ---
    ModelSpec(
        id="owlv2",
        feature="detect_text",
        label="OWLv2 base",
        extra="sam",
        licence="Apache-2.0",
        repo="google/owlv2-base-patch16-ensemble",
        revision="cfd3195ba4ea9592eec887ded089f4c08eff231d",
        size_gb=0.62,
        min_ram_gb=8,
        rec_ram_gb=16,
        min_vram_gb=4,
        rec_vram_gb=6,
        devices=_T,
        min_tier="standard",
        default=True,
        speed={"mps": Speed(0.27, "s/frame", "measured", _M4)},
        estimated=_EST,
    ),
    ModelSpec(
        id="grounding-dino-tiny",
        feature="detect_text",
        label="Grounding DINO tiny",
        extra="sam",
        licence="Apache-2.0",
        repo="IDEA-Research/grounding-dino-tiny",
        revision="a2bb814dd30d776dcf7e30523b00659f4f141c71",
        size_gb=0.69,
        min_ram_gb=8,
        rec_ram_gb=16,
        min_vram_gb=4,
        rec_vram_gb=6,
        devices=_T,
        min_tier="light",
        estimated=_EST,
    ),
    ModelSpec(
        id="grounding-dino-base",
        feature="detect_text",
        label="Grounding DINO base",
        extra="sam",
        licence="Apache-2.0",
        repo="IDEA-Research/grounding-dino-base",
        revision="12bdfa3120f3e7ec7b434d90674b3396eccf88eb",
        size_gb=0.93,
        min_ram_gb=8,
        rec_ram_gb=16,
        min_vram_gb=6,
        rec_vram_gb=8,
        devices=_T,
        min_tier="standard",
        estimated=_EST,
    ),
    # --- subject cutout: utils.birefnet. PyTorch with the vendored network (utils.birefnet_model) on
    # mps/cuda only; ONNX Runtime on the CPU (the route on machines with no GPU torch can use, so the
    # torch rows say "needs a mps/cuda device" there and ``recommend`` picks an ONNX row). PyTorch
    # on the CPU exists only as the fallback when onnxruntime is missing: not a recommendation. ---
    ModelSpec(
        id="birefnet-lite",
        feature="cutout",
        label="BiRefNet lite",
        extra="cutout-torch",
        licence="MIT",
        repo="ZhengPeng7/BiRefNet_lite",
        revision="aa62cd87eafb9cc43056d08ef3615a14628b831d",
        required_files=("model.safetensors",),
        ignore_patterns=("*.py",),  # the repository's own model code is never loaded, so never kept
        size_gb=0.18,
        min_ram_gb=8,
        rec_ram_gb=16,
        peak_ram_gb=4.2,
        min_vram_gb=4,
        rec_vram_gb=6,
        devices=("mps", "cuda"),
        min_tier="light",
        default=True,
        speed={"mps": Speed(0.2, "s/frame", "measured", _M4)},
        estimated=("min_ram_gb", "rec_ram_gb", "min_vram_gb", "rec_vram_gb"),
        note="PyTorch fp16 on mps/cuda; peak footprint 4.2 GB on mps (3.45 GB GPU + 0.8 GB process), batch 4 is no faster and 3 times the memory; on the CPU in fp32 (a fallback, not offered) 5.2 s/frame and 5.9 GB",
    ),
    ModelSpec(
        id="birefnet",
        feature="cutout",
        label="BiRefNet",
        extra="cutout-torch",
        licence="MIT",
        repo="ZhengPeng7/BiRefNet",
        revision="e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4",
        required_files=("model.safetensors",),
        ignore_patterns=("*.py",),  # the repository's own model code is never loaded, so never kept
        size_gb=0.44,
        min_ram_gb=12,
        rec_ram_gb=24,
        peak_ram_gb=6.5,
        min_vram_gb=6,
        rec_vram_gb=8,
        devices=("mps", "cuda"),
        min_tier="standard",
        speed={"mps": Speed(0.6, "s/frame", "measured", _M4)},
        estimated=("min_ram_gb", "rec_ram_gb", "min_vram_gb", "rec_vram_gb"),
        note="PyTorch fp16 on mps/cuda; peak footprint 6.5 GB on mps (5.8 GB GPU + 0.8 GB process), on the CPU in fp32 (a fallback, not offered) 6.4 s/frame and 9.0 GB",
    ),
    ModelSpec(
        id="birefnet-lite-onnx",
        feature="cutout",
        label="BiRefNet lite (ONNX)",
        extra="cutout",
        licence="MIT",
        repo="onnx-community/BiRefNet_lite-ONNX",
        revision="de15b22ba131738a16dff04aab8bdf8dc32e3ac1",
        required_files=("onnx/model.onnx",),
        ignore_patterns=("onnx/model_fp16.onnx",),  # a second, half-size copy the code never loads
        size_gb=0.22,
        min_ram_gb=12,
        rec_ram_gb=16,
        peak_ram_gb=10.4,
        devices=("cpu",),
        min_tier="standard",
        speed={"cpu": Speed(2.3, "s/frame", "measured", _M4)},
        estimated=("min_ram_gb", "rec_ram_gb"),
        note="the CPU route (ONNX Runtime); peak memory is the same whatever the range",
    ),
    ModelSpec(
        id="birefnet-onnx",
        feature="cutout",
        label="BiRefNet (ONNX)",
        extra="cutout",
        licence="MIT",
        repo="onnx-community/BiRefNet-ONNX",
        revision="534d3c82d3bb8b2f0867db6dfbc3a525b8e42f67",
        required_files=("onnx/model.onnx",),
        ignore_patterns=("onnx/model_fp16.onnx",),  # a second, half-size copy the code never loads
        size_gb=0.97,
        min_ram_gb=16,
        rec_ram_gb=24,
        peak_ram_gb=13.1,
        devices=("cpu",),
        min_tier="standard",
        speed={"cpu": Speed(3.6, "s/frame", "measured", _M4)},
        estimated=("min_ram_gb", "rec_ram_gb"),
        note="the CPU route (ONNX Runtime); peak memory is the same whatever the range",
    ),
    # --- depth: utils.depth (small is Apache-2.0; base and large are non commercial) ---
    _depth("small", 0.10, (4, 8), (2, 4), "light", "Apache-2.0", default=True),
    _depth("base", 0.39, (8, 16), (4, 6), "standard", "CC-BY-NC-4.0"),
    _depth("large", 1.34, (16, 24), (8, 10), "heavy", "CC-BY-NC-4.0"),
    # --- clip search and captions: utils.visual_index ---
    ModelSpec(
        id="siglip2-base",
        feature="clip_search",
        label="SigLIP 2 base",
        extra="search",
        licence="Apache-2.0",
        repo="google/siglip2-base-patch16-224",
        revision="75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2",
        size_gb=1.5,
        min_ram_gb=4,
        rec_ram_gb=8,
        min_vram_gb=2,
        rec_vram_gb=4,
        devices=_T,
        min_tier="light",
        default=True,
        speed={
            "mps": Speed(0.008, "s/frame", "measured", _M4),
            "cpu": Speed(0.06, "s/frame", "estimate", _M4),
        },
        estimated=_EST,
    ),
    ModelSpec(
        id="siglip2-so400m",
        feature="clip_search",
        label="SigLIP 2 so400m",
        extra="search",
        licence="Apache-2.0",
        repo="google/siglip2-so400m-patch14-384",
        revision="e8e487298228002f3d8a82e0cd5c8ea9c567f57f",
        size_gb=4.5,
        min_ram_gb=8,
        rec_ram_gb=16,
        min_vram_gb=4,
        rec_vram_gb=8,
        devices=_T,
        min_tier="standard",
        speed={"mps": Speed(0.127, "s/frame", "measured", _M4)},
        estimated=_EST,
    ),
    ModelSpec(
        id="embeddinggemma-2",
        feature="clip_search",
        label="EmbeddingGemma 2",
        extra="search",
        licence="Apache-2.0",
        repo="google/embeddinggemma-2",
        revision="f9972ac22e696a105c482202646979e33e4b5a1e",
        size_gb=1.49,
        min_ram_gb=8,
        rec_ram_gb=16,
        min_vram_gb=3,
        rec_vram_gb=4,
        devices=_T,
        min_tier="standard",
        tier_default=("standard", "heavy"),
        speed={
            "mps": Speed(0.268, "s/frame", "measured", _M4),
            "cpu": Speed(0.608, "s/frame", "measured", _M4),
        },
        estimated=_EST,
        note="bf16 on mps/cuda, fp32 on cpu, never fp16; the card asks deployments to follow the Gemma Prohibited Use Policy",
    ),
    ModelSpec(
        id="florence2-base",
        feature="captions",
        label="Florence-2 base",
        extra="search",
        licence="MIT",
        repo="florence-community/Florence-2-base-ft",
        revision="0b03b6f15a4a211370fb204aee4e7dd48887ea37",
        size_gb=0.46,
        min_ram_gb=4,
        rec_ram_gb=8,
        min_vram_gb=2,
        rec_vram_gb=4,
        devices=_T,
        min_tier="light",
        default=True,
        speed={"mps": Speed(0.25, "s/frame", "measured", "Apple silicon")},
        estimated=_EST,
    ),
    ModelSpec(
        id="florence2-large",
        feature="captions",
        label="Florence-2 large",
        extra="search",
        licence="MIT",
        repo="florence-community/Florence-2-large-ft",
        revision="26b734a54fdfbf9c398351eedfabb7f27fc470b7",
        size_gb=1.54,
        min_ram_gb=8,
        rec_ram_gb=16,
        min_vram_gb=6,
        rec_vram_gb=8,
        devices=_T,
        min_tier="standard",
        estimated=_EST,
    ),
    # --- shot cuts: utils.omnishotcut (the default) and utils.transnet (weights ride in the
    # transnetv2-pytorch wheel) ---
    ModelSpec(
        id="omnishotcut-v1.5",
        feature="shot_cuts",
        label="OmniShotCut v1.5",
        extra="shots",
        licence="MIT",
        repo="uva-cv-lab/OmniShotCut_v1.5",
        revision="1bc678977ad48c65d57d600296d95f97c1be293f",
        size_gb=0.21,
        min_ram_gb=2,
        rec_ram_gb=4,
        peak_ram_gb=1.9,
        min_vram_gb=1,
        rec_vram_gb=2,
        devices=("cuda", "mps", "cpu"),
        min_tier="light",
        default=True,
        speed={
            "mps": Speed(450, "frames/s", "measured", f"{_M4}, low end of 450 to 1,500"),
            "cpu": Speed(75, "frames/s", "measured", f"{_M4} under load, 50 to 100"),
        },
        estimated=("min_ram_gb", "rec_ram_gb", "min_vram_gb", "rec_vram_gb"),
        note=(
            "auto runs on mps on Apple silicon (identical shots to cpu); the cpu figure was "
            "measured while other processes loaded the machine (about 450 frames/s before that); "
            "peak memory measured at the 10,000-frame cap of one call (1.86 GB)"
        ),
    ),
    ModelSpec(
        id="transnetv2",
        feature="shot_cuts",
        label="TransNetV2",
        extra="shots",
        licence="MIT",
        size_gb=0.03,
        min_ram_gb=2,
        rec_ram_gb=4,
        peak_ram_gb=0.28,
        min_vram_gb=1,
        rec_vram_gb=2,
        devices=("cuda", "cpu"),  # mps is accepted by name but is slower and not auto-picked
        min_tier="light",
        default=False,
        speed={"cpu": Speed(267, "frames/s", "measured", _M4)},
        note="mps is accepted by name but measured slower on Apple silicon (212 frames/s)",
        estimated=("min_ram_gb", "rec_ram_gb", "min_vram_gb", "rec_vram_gb"),
    ),
    # --- shot and clip description: utils.describe (transformers on mps/cuda/cpu, no remote code) ---
    ModelSpec(
        id="qwen3.5-0.8b",
        feature="describe",
        label="Qwen3.5 0.8B",
        extra="describe",
        licence="Apache-2.0",
        repo="Qwen/Qwen3.5-0.8B",
        revision="2fc06364715b967f1860aea9cf38778875588b17",
        size_gb=1.75,
        min_ram_gb=8,
        rec_ram_gb=16,
        peak_ram_gb=2.5,
        min_vram_gb=3,
        rec_vram_gb=4,
        devices=_T,
        min_tier="light",
        tier_default=("light",),
        speed={
            "mps": Speed(1.5, "s/frame", "measured", _M4)
        },  # fastest of 3 runs, machine under load
        estimated=("min_ram_gb", "rec_ram_gb", "min_vram_gb", "rec_vram_gb"),
        note="reads text and names the subject; its shot_type is often wrong",
    ),
    ModelSpec(
        id="qwen3.5-2b",
        feature="describe",
        label="Qwen3.5 2B",
        extra="describe",
        licence="Apache-2.0",
        repo="Qwen/Qwen3.5-2B",
        revision="15852e8c16360a2fea060d615a32b45270f8a8fc",
        size_gb=4.55,
        min_ram_gb=16,
        rec_ram_gb=24,
        peak_ram_gb=6.1,
        min_vram_gb=6,
        rec_vram_gb=8,
        devices=_T,
        min_tier="standard",
        default=True,
        tier_default=("standard", "heavy"),
        speed={
            "mps": Speed(3.0, "s/frame", "measured", _M4)
        },  # fastest of 3 runs, machine under load
        estimated=("min_ram_gb", "rec_ram_gb", "min_vram_gb", "rec_vram_gb"),
    ),
    ModelSpec(
        id="qwen3.5-4b",
        feature="describe",
        label="Qwen3.5 4B",
        extra="describe",
        licence="Apache-2.0",
        repo="Qwen/Qwen3.5-4B",
        revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        size_gb=9.3,
        min_ram_gb=24,
        rec_ram_gb=32,
        min_vram_gb=10,
        rec_vram_gb=12,
        devices=_T,
        min_tier="heavy",
        peak_ram_gb=10.6,
        speed={
            "mps": Speed(7.1, "s/frame", "measured", _M4)
        },  # fastest of 3 runs, machine under load
        estimated=("min_ram_gb", "rec_ram_gb", "min_vram_gb", "rec_vram_gb"),
        note="a choice for heavy machines; 13 of 14 test stills gave valid JSON",
    ),
    # --- not neural networks: nothing to download ---
    ModelSpec(
        id="silero-vad",
        feature="speech_vad",
        label="Silero VAD",
        extra="vad",
        licence="MIT",
        size_gb=0.005,
        min_ram_gb=1,
        rec_ram_gb=2,
        devices=("cpu",),
        min_tier="light",
        default=True,
        estimated=("min_ram_gb", "rec_ram_gb"),
        note="the model is inside the pysilero-vad wheel",
    ),
    ModelSpec(
        id="beat-this-final0",
        feature="beats",
        label="Beat This! (final0)",
        extra="beats-model",
        licence="MIT",
        url="https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt",
        sha256="8c328b45f59d8dd3dff219253ff6a8d6482be57d0133a29140e2febbf8eb8331",
        size_gb=0.08,
        min_ram_gb=2,
        rec_ram_gb=4,
        peak_ram_gb=1.4,
        devices=("cuda", "cpu"),
        min_tier="light",
        default=True,
        speed={
            "cpu": Speed(150, "x realtime", "measured", _M4)
        },  # 15 minutes in 5.9 s, model load included
        estimated=("min_ram_gb", "rec_ram_gb"),
        note="weights from cloud.cp.jku.at, pinned by SHA-256; peak measured on a 15 minute track; mps is slower",
    ),
    ModelSpec(
        id="librosa-beats",
        feature="beats",
        label="librosa beat tracker",
        extra="beats",
        licence="ISC",
        size_gb=0.0,
        min_ram_gb=2,
        rec_ram_gb=4,
        peak_ram_gb=16.8,
        devices=("cpu",),
        min_tier="light",
        estimated=("min_ram_gb", "rec_ram_gb"),
        note="signal processing: no weights, nothing downloaded; peak measured on a 15 minute track (2.8 GB for 100 s)",
    ),
    ModelSpec(
        id="ssm-sections",
        feature="sections",
        label="Self-similarity sections",
        extra="beats",
        licence="ISC",
        size_gb=0.0,
        min_ram_gb=2,
        rec_ram_gb=4,
        devices=("cpu",),
        min_tier="light",
        default=True,
        speed={"cpu": Speed(600, "x realtime", "measured", _M4)},  # 10 minutes in 1.0 s, warm
        estimated=("min_ram_gb", "rec_ram_gb"),
        note="our own code (MIT) on librosa (ISC), scipy and scikit-learn (BSD-3-Clause): no weights; bars from the beats model; experimental, not yet scored on real music; the first run after an install compiles numba code (about 17 s)",
    ),
    # --- audio stems: utils.stems (demucs 4.1.0; weights are safetensors at pinned commits, each file
    # checked against its SHA-256; Demucs's own get_model, which can unpickle, is never called) ---
    ModelSpec(
        id="htdemucs",
        feature="stems",
        label="HT Demucs",
        extra="stems",
        licence="MIT",
        repo="adefossez/HTDemucs",
        revision="cbc8a9b1a87023b7fd74e7b3412e6321c0eab003",
        size_gb=0.084,
        min_ram_gb=4,
        rec_ram_gb=8,
        peak_ram_gb=2.6,
        min_vram_gb=2,
        rec_vram_gb=4,
        devices=("mps", "cuda", "cpu"),
        min_tier="light",
        default=True,
        speed={
            "cpu": Speed(3.9, "x realtime", "measured", "Apple M4 Pro, other jobs running"),
            "mps": Speed(16.8, "x realtime", "measured", "Apple M4 Pro, warm, other jobs running"),
        },
        estimated=("min_ram_gb", "rec_ram_gb", "min_vram_gb", "rec_vram_gb"),
        note=(
            "peak is for a 3 minute song and grows 4.2 MB a second (2.0 GB for 1 minute, 4.4 GB for 10); "
            "speeds were measured back to back with other jobs running on the machine: cpu 3.9x (11.6x "
            "idle, from the plan), mps 16.8x on its second run in a process (the first is slower, 15 to "
            "22x cold); mps is picked on Apple silicon at the standard tier and above"
        ),
    ),
    ModelSpec(
        id="htdemucs_ft",
        feature="stems",
        label="HT Demucs fine-tuned (bag of 4)",
        extra="stems",
        licence="MIT",
        repo="adefossez/HTDemucs-ft",
        revision="d74ac89c3a1e874fc78f152555cf4d8533f06cd4",
        size_gb=0.336,
        min_ram_gb=4,
        rec_ram_gb=8,
        min_vram_gb=2,
        rec_vram_gb=4,
        devices=("mps", "cuda", "cpu"),
        min_tier="heavy",
        peak_ram_gb=3.4,
        speed={"cpu": Speed(0.9, "x realtime", "measured", "Apple M4 Pro, other jobs running")},
        estimated=("min_ram_gb", "rec_ram_gb", "min_vram_gb", "rec_vram_gb", "peak_ram_gb"),
        note="four models run one after the other: 4.5 times the time of htdemucs (66.6 s for 60 s of audio, 2.8 GB peak), a little cleaner; peak is scaled to a 3 minute song",
    ),
    ModelSpec(
        id="htdemucs_6s",
        feature="stems",
        label="HT Demucs 6 sources",
        extra="stems",
        licence="MIT",
        repo="adefossez/HTDemucs-6s",
        revision="3c5ee475be622df764938de97e4281a7b07ffa58",
        size_gb=0.055,
        min_ram_gb=4,
        rec_ram_gb=8,
        min_vram_gb=2,
        rec_vram_gb=4,
        devices=("mps", "cuda", "cpu"),
        min_tier="standard",
        peak_ram_gb=2.6,
        speed={"cpu": Speed(4.1, "x realtime", "measured", "Apple M4 Pro, other jobs running")},
        estimated=("min_ram_gb", "rec_ram_gb", "min_vram_gb", "rec_vram_gb", "peak_ram_gb"),
        note="adds guitar and piano stems; the piano stem is weak (the Demucs README says so); 2.1 GB peak for 1 minute, scaled to a 3 minute song",
    ),
    # --- speaker diarization: utils.diarize (pyannote.audio 4.2.0; the pipeline is loaded from the
    # local snapshot at the pinned revision, with no network) ---
    ModelSpec(
        id="pyannote-community-1",
        feature="diarize",
        label="pyannote community-1",
        extra="diarize",
        licence="CC-BY-4.0",  # not in _PERMISSIVE: never a default (owner policy), an explicit choice
        licence_note=(
            "pyannote speaker-diarization-community-1 by pyannoteAI is CC-BY-4.0: commercial use is "
            "allowed with attribution when you publish the diarization it produces; the weights are "
            "gated on Hugging Face (accept the conditions there)."
        ),
        repo="pyannote/speaker-diarization-community-1",
        revision="3533c8cf8e369892e6b79ff1bf80f7b0286a54ee",
        gated=True,
        ignore_patterns=("diarization.gif",),  # the card's animation (861 kB): never loaded
        # every file the loader reads: a partial snapshot (an earlier 403 leaves only README.md) is not "downloaded"
        required_files=(
            "config.yaml",
            "segmentation/pytorch_model.bin",
            "embedding/pytorch_model.bin",
            "plda/plda.npz",
            "plda/xvec_transform.npz",
        ),
        size_gb=0.033,
        min_ram_gb=4,
        rec_ram_gb=8,
        devices=("cuda", "cpu"),
        min_tier="standard",
        estimated=("min_ram_gb", "rec_ram_gb", "speed"),
        note=(
            "CC-BY-4.0, attribution required; gated: accept the conditions on the model page, sign in "
            "to Hugging Face (hf auth login or HF_TOKEN), then run `cutmaster-ai models fetch pyannote-community-1`; after that it "
            "runs offline. An explicit choice (`cutmaster_speaker_switch(model=...)`): the tool uses "
            "the Deepgram transcript unless asked"
        ),
    ),
    # --- auto reframe: utils.reframe. RF-DETR checkpoints are plain files on repo.roboflow.com (not on the
    # Hub), pinned by SHA-256 and fetched with `cutmaster-ai models fetch`; rfdetr 1.13.2 also pins the
    # MD5s (nano fb6504cc..., small fb37061c..., medium 7223f764...). The checkpoints carry training
    # state, so the files are 366/386/405 MB ---
    ModelSpec(
        id="rfdetr-nano",
        feature="reframe",
        label="RF-DETR nano",
        extra="reframe",
        licence="Apache-2.0",
        url="https://repo.roboflow.com/rfdetr/nano_coco/checkpoint_best_regular.pth",
        sha256="d8d6b9ee57d4d0ed2b1f305163624712a0532cb7bce0c747317984fc5457440d",
        size_gb=0.37,
        min_ram_gb=4,
        rec_ram_gb=8,
        peak_ram_gb=1.7,
        devices=_T,
        min_tier="light",
        default=True,
        speed={
            "mps": Speed(0.023, "s/frame", "measured", _M4),
            "cpu": Speed(0.040, "s/frame", "measured", _M4),
        },
        estimated=("min_ram_gb", "rec_ram_gb"),
        note="finds people (COCO class 1) at 1280x720 input; ByteTrack and YuNet run beside it",
    ),
    ModelSpec(
        id="rfdetr-small",
        feature="reframe",
        label="RF-DETR small",
        extra="reframe",
        licence="Apache-2.0",
        url="https://repo.roboflow.com/rfdetr/small_coco/checkpoint_best_regular.pth",
        sha256="d81979a9213a2109345158ce9232668df4c1ae52e9b8db3f2ec0a8cbad959b33",
        size_gb=0.39,
        min_ram_gb=8,
        rec_ram_gb=8,
        peak_ram_gb=1.9,
        devices=_T,
        min_tier="standard",
        tier_default=("standard", "heavy"),
        speed={"mps": Speed(0.025, "s/frame", "measured", _M4)},
        estimated=("min_ram_gb", "rec_ram_gb", "peak_ram_gb"),
        note="the pick on standard and heavy machines",
    ),
    ModelSpec(
        id="rfdetr-medium",
        feature="reframe",
        label="RF-DETR medium",
        extra="reframe",
        licence="Apache-2.0",
        url="https://repo.roboflow.com/rfdetr/medium_coco/checkpoint_best_regular.pth",
        sha256="749ff6071828aaffac63e204c4f4135ed3d6cdae4d702e086c360edc3b5768c8",
        size_gb=0.41,
        min_ram_gb=8,
        rec_ram_gb=16,
        devices=_T,
        min_tier="heavy",
        speed={"mps": Speed(0.197, "s/frame", "measured", _M4)},
        estimated=("min_ram_gb", "rec_ram_gb"),
        note="a choice, never the default: 8 times slower than small on Apple silicon and no better on the test footage",
    ),
    ModelSpec(
        id="yunet",
        feature="reframe",
        label="YuNet (faces)",
        extra="reframe",
        licence="MIT",
        url="https://huggingface.co/opencv/face_detection_yunet/resolve/3cc26e7f1014a5ee5d74a42acee58bafc9d0a310/face_detection_yunet_2023mar.onnx",
        sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        size_gb=0.0002,
        min_ram_gb=1,
        rec_ram_gb=2,
        devices=("cpu",),
        min_tier="light",
        speed={"cpu": Speed(0.0075, "s/frame", "measured", _M4)},
        estimated=("min_ram_gb", "rec_ram_gb"),
        note=(
            "a companion that runs with every RF-DETR size: face positions for the head and headroom "
            "(OpenCV zoo 2023mar at a pinned commit; the files are MIT, the training set WIDER FACE is for "
            "non-commercial research)"
        ),
    ),
    # --- body pose: utils.pose. ViTPose through transformers (top-down: a person box in, 17 COCO keypoints
    # out), Apache-2.0 checkpoints from the usyd-community collection, pinned and loaded as safetensors.
    # Speeds are per person on one frame (the detector and tracker are the `reframe` rows) ---
    ModelSpec(
        id="vitpose-base",
        feature="pose",
        label="ViTPose base (simple decoder)",
        extra="body",
        licence="Apache-2.0",
        repo="usyd-community/vitpose-base-simple",
        revision="a93ac0c67e0b7e2c55287d21d4c460c8f3c54d45",
        size_gb=0.34,
        min_ram_gb=4,
        rec_ram_gb=8,
        min_vram_gb=2,
        rec_vram_gb=4,
        devices=_T,
        min_tier="light",
        default=True,
        speed={
            "mps": Speed(0.025, "s/frame", "measured", _M4)
        },  # per person, 15 to 33 ms over four clips
        estimated=("min_ram_gb", "rec_ram_gb", "min_vram_gb", "rec_vram_gb"),
        note=(
            "COCO-17 keypoints per person box; the default on every tier. Best mean keypoint score of the "
            "three on three of four test clips (spike 5); RTMPose-m (ONNX, CPU) measured 11 to 15 ms per "
            "person with a comparable score and stays a light-tier follow-up"
        ),
    ),
    ModelSpec(
        id="vitpose-plus-small",
        feature="pose",
        label="ViTPose++ small",
        extra="body",
        licence="Apache-2.0",
        repo="usyd-community/vitpose-plus-small",
        revision="0c30b6534bb621af0162b481176742577264e36e",
        size_gb=0.13,
        min_ram_gb=4,
        rec_ram_gb=8,
        min_vram_gb=2,
        rec_vram_gb=4,
        devices=_T,
        min_tier="light",
        speed={"mps": Speed(0.016, "s/frame", "measured", _M4)},
        estimated=("min_ram_gb", "rec_ram_gb", "min_vram_gb", "rec_vram_gb"),
        note=(
            "a choice: the smallest checkpoint; a mixture of experts trained on COCO, AI Challenger, MPII, "
            "AP-10K, APT-36K and COCO-WholeBody, so check those datasets' terms for your use"
        ),
    ),
    ModelSpec(
        id="vitpose-plus-base",
        feature="pose",
        label="ViTPose++ base",
        extra="body",
        licence="Apache-2.0",
        repo="usyd-community/vitpose-plus-base",
        revision="92be54d7a29e42fad47b6e2ca01dd9e685a61e0d",
        size_gb=0.5,
        min_ram_gb=4,
        rec_ram_gb=8,
        min_vram_gb=2,
        rec_vram_gb=4,
        devices=_T,
        min_tier="standard",
        speed={"mps": Speed(0.03, "s/frame", "measured", _M4)},
        estimated=("min_ram_gb", "rec_ram_gb", "min_vram_gb", "rec_vram_gb"),
        note=(
            "a choice: no better than vitpose-base on the test clips and slower; the same dataset caveat as "
            "ViTPose++ small"
        ),
    ),
    # --- 3D body fit: utils.body3d. SAM 3D Body (ViT-H checkpoint) on the MHR rig. Gated on Hugging Face
    # (manual approval), SAM License, a choice only. The model's code has no package, so a pinned GitHub
    # archive is a second row that `models fetch` downloads and checks. The DINOv3 checkpoint is not offered:
    # its backbone is loaded with torch.hub from GitHub at run time. ---
    ModelSpec(
        id="sam-3d-body",
        feature="body3d",
        label="SAM 3D Body (ViT-H, MHR rig)",
        extra="body3d",
        licence="SAM License",
        choice_only=True,
        licence_note=(
            "SAM 3D Body is under Meta's SAM License: commercial use is allowed, with conditions "
            "(redistribution carries the licence; no military, weapons, ITAR or espionage use). The MHR "
            "body rig it fits is Apache-2.0."
        ),
        repo="facebook/sam-3d-body-vith",
        revision="f7f4ba4f67739e297f291639afb7c59041745367",
        gated=True,
        required_files=("model.ckpt", "model_config.yaml", "assets/mhr_model.pt"),
        size_gb=2.39,
        peak_ram_gb=7.3,  # process memory, mps, body decoder only; 2.5 GB of it the GPU's driver memory
        min_ram_gb=16,
        rec_ram_gb=32,
        min_vram_gb=8,
        rec_vram_gb=16,
        devices=_T,
        min_tier="standard",
        speed={"mps": Speed(0.5, "s/person-frame", "measured", _M4)},
        estimated=("min_ram_gb", "rec_ram_gb", "min_vram_gb", "rec_vram_gb"),
        note=(
            "gated on Hugging Face with manual approval: request access on the model page and log in "
            "(hf auth login), then `cutmaster-ai models fetch sam-3d-body`, then `cutmaster-ai models fetch sam-3d-body-code`. The speed is "
            "measured on an M4 Pro on mps (fp32, body decoder only): 0.23 to 0.5 s per person per frame, 1.2 s "
            "with hands=True; 16 s on the CPU, which is only for a few frames. Peak memory about 7.3 GB. "
            "Per person per frame."
        ),
    ),
    ModelSpec(
        id="sam-3d-body-code",
        feature="body3d",
        label="SAM 3D Body source code (pinned commit)",
        extra="body3d",
        licence="SAM License",
        choice_only=True,
        licence_note="Meta's SAM License, the same terms as the weights.",
        url=(
            "https://github.com/facebookresearch/sam-3d-body/archive/"
            "b5c765a0d89d789985e186d396315e7590887b94.zip"
        ),
        sha256="58886285808df91b36f27216a58f76af7fc4770e1f94a3be612334ca69d64ef1",
        size_gb=0.0235,
        min_ram_gb=1,
        rec_ram_gb=2,
        devices=_T,
        min_tier="standard",
        estimated=("min_ram_gb", "rec_ram_gb"),
        note=(
            "Meta's inference code, which has no pip package: unpacked from the cache for a run, never "
            "fetched during one. A GitHub archive can change bytes; a hash mismatch refuses the download."
        ),
    ),
)

_BY_ID = {m.id: m for m in MODELS}


def get_model(model_id: str) -> ModelSpec | None:
    """The register row for ``model_id``, or None (a Hugging Face id given as is has no row)."""
    return _BY_ID.get(model_id)


def feature_models(feature: str) -> list[ModelSpec]:
    """Every model of a feature, default first, then smallest first."""
    rows = [m for m in MODELS if m.feature == feature]
    return sorted(rows, key=lambda m: (not m.default, m.size_gb))
