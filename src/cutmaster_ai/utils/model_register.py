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

__all__ = ["FEATURES", "MODELS", "ModelSpec", "Speed", "feature_models", "get_model"]

#: Licences that allow commercial use, as the existing modules record them.
_PERMISSIVE = {"Apache-2.0", "MIT", "BSD-3-Clause", "ISC"}


@dataclass(frozen=True)
class Speed:
    """How fast a model ran: ``value`` in ``unit`` on ``on``. ``basis`` is measured or estimate."""

    value: float
    unit: str  # "s/frame" (seconds a frame), "frames/s" or "x realtime"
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

    @property
    def commercial_use(self) -> bool:
        """True when the licence allows commercial use (the ones listed in ``_PERMISSIVE``)."""
        return self.licence in _PERMISSIVE

    @property
    def downloads(self) -> bool:
        """True when the weights come from the Hugging Face Hub into the model cache on first use.

        TransNetV2's weights ride in a pip wheel, Silero's are in its wheel and librosa has none.
        """
        return self.repo is not None

    @property
    def negligible(self) -> bool:
        """True for a model so small that memory does not decide anything (no download, under 50 MB).

        Silero VAD and librosa: they run on any machine, and a remote run would never pay.
        """
        return not self.downloads and self.size_gb < 0.05

    def __post_init__(self):
        if self.min_tier not in TIERS:
            raise ValueError(f"{self.id}: min_tier must be one of {TIERS}")


#: feature id -> (what it does, the tool that runs it).
FEATURES: dict[str, tuple[str, str]] = {
    "segment": ("Mask an object from points, boxes or words (SAM 2.1)", "cutmaster_segment_object"),
    "detect_text": (
        "Find an object from a phrase, to prompt SAM",
        "cutmaster_segment_object (text)",
    ),
    "cutout": ("Cut out the foreground subject (BiRefNet)", "cutmaster_cutout_subject"),
    "depth": ("Relative depth map of a clip (Depth Anything V2)", "cutmaster_estimate_depth"),
    "clip_search": (
        "Search clips by what is in them; find retakes (SigLIP 2)",
        "cutmaster_index_clips, cutmaster_search_clips",
    ),
    "captions": (
        "One-sentence frame descriptions for the index (Florence-2)",
        "cutmaster_index_clips",
    ),
    "shot_cuts": ("Find shot cuts and dissolves (TransNetV2)", "cutmaster_find_shot_cuts"),
    "speech_vad": ("Tell speech from noise when cutting silence (Silero)", "cutmaster_cut_prepare"),
    "beats": ("Tempo, beats and bars of a music file (librosa)", "cutmaster_detect_beats"),
}

_M4 = "Apple M4 Pro"
_T = ("mps", "cuda", "cpu")
_EST = ("min_ram_gb", "rec_ram_gb", "min_vram_gb", "rec_vram_gb")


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
    # --- subject cutout: utils.birefnet (ONNX Runtime, CPU only) ---
    ModelSpec(
        id="birefnet",
        feature="cutout",
        label="BiRefNet",
        extra="cutout",
        licence="MIT",
        repo="onnx-community/BiRefNet-ONNX",
        revision="534d3c82d3bb8b2f0867db6dfbc3a525b8e42f67",
        size_gb=0.97,
        min_ram_gb=16,
        rec_ram_gb=24,
        peak_ram_gb=13,
        devices=("cpu",),
        min_tier="standard",
        default=True,
        speed={"cpu": Speed(4.5, "s/frame", "measured", _M4)},
        estimated=("min_ram_gb",),
        note="peak memory is the same whatever the range; measured 13.2 GB",
    ),
    ModelSpec(
        id="birefnet-lite",
        feature="cutout",
        label="BiRefNet lite",
        extra="cutout",
        licence="MIT",
        repo="onnx-community/BiRefNet_lite-ONNX",
        revision="de15b22ba131738a16dff04aab8bdf8dc32e3ac1",
        size_gb=0.22,
        min_ram_gb=16,
        rec_ram_gb=24,
        peak_ram_gb=11,
        devices=("cpu",),
        min_tier="standard",
        speed={"cpu": Speed(2.4, "s/frame", "measured", _M4)},
        estimated=("min_ram_gb",),
        note="peak memory is the same whatever the range; measured 10.5 GB",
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
        size_gb=1.5,
        min_ram_gb=4,
        rec_ram_gb=8,
        min_vram_gb=2,
        rec_vram_gb=4,
        devices=_T,
        min_tier="light",
        default=True,
        speed={"mps": Speed(0.008, "s/frame", "measured", _M4)},
        estimated=_EST,
    ),
    ModelSpec(
        id="siglip2-so400m",
        feature="clip_search",
        label="SigLIP 2 so400m",
        extra="search",
        licence="Apache-2.0",
        repo="google/siglip2-so400m-patch14-384",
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
        id="florence2-base",
        feature="captions",
        label="Florence-2 base",
        extra="search",
        licence="MIT",
        repo="florence-community/Florence-2-base-ft",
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
        size_gb=1.54,
        min_ram_gb=8,
        rec_ram_gb=16,
        min_vram_gb=6,
        rec_vram_gb=8,
        devices=_T,
        min_tier="standard",
        estimated=_EST,
    ),
    # --- shot cuts: utils.transnet (weights ride in the transnetv2-pytorch wheel) ---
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
        default=True,
        speed={"cpu": Speed(267, "frames/s", "measured", _M4)},
        note="mps is accepted by name but measured slower on Apple silicon (212 frames/s)",
        estimated=("min_ram_gb", "rec_ram_gb", "min_vram_gb", "rec_vram_gb"),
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
        id="librosa-beats",
        feature="beats",
        label="librosa beat tracker",
        extra="beats",
        licence="ISC",
        size_gb=0.0,
        min_ram_gb=2,
        rec_ram_gb=4,
        devices=("cpu",),
        min_tier="light",
        default=True,
        estimated=("min_ram_gb", "rec_ram_gb"),
        note="signal processing: no weights, nothing downloaded",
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
