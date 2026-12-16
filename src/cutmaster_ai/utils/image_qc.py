"""Numeric image QC for a grade: does the result carry damage the source did not? (L4-W-002, W-007)

Ported from ``samuelgursky/davinci-resolve-mcp`` v5.14.48, ``src/utils/image_qc.py`` (MIT License,
Copyright (c) Samuel Gursky): the primitives, thresholds and flag logic are the upstream ones.
What differs: decoding goes through ``utils/proc.py`` (stdin closed, deadline, no option-like paths),
the inputs are decoded image frames (a viewer export, a render frame, or the source pushed through
a LUT by ffmpeg), a graded frame given without its source gets only the checks that need no source,
and ``crushed`` is added beside ``clipped``.

This answers a different question from "did Resolve apply what I asked".  A grade can land
exactly and still be flat, milky, crunchy or banded.  Flags carry a remedy, not just a label, and
``acceptable`` is simply "no flags".

**Measured on the real frame, never on the transform.**  Every metric is computed from a decoded
frame of the actual graded result, or of the source pushed through the LUT by ffmpeg.  Applying
the transform in numpy and measuring that would hide exactly the damage worth catching: LUT
interpolation, encode rounding and clamping are where banding and posterization appear.

**Display-referred only, and it refuses rather than guessing.**  Every metric is defined on
CIE Lab from an sRGB transfer function.  A log or scene-referred frame runs through the same
arithmetic and gives numbers that mean nothing, so ``working_space`` must be declared and a
non-display-referred value is refused; the file's own ``color_transfer`` tag is probed to catch a
mis-declaration (a warning: encoders tag loosely).

**Thresholds are advisory.**  There is no published spec for "too much banding".  The numbers are
chosen so a clean grade raises nothing and obvious damage raises something, and the report always
carries the raw measurements so a person can disagree with the flag rather than only the verdict.

numpy is the optional ``[qc]`` extra: this module imports without it, the flag logic and the
guardrails work without it, and every function that touches pixels calls ``require()`` first.
"""

from __future__ import annotations

import os
import re
import tempfile

from ..errors import AddressNotFound, InvalidAddress, ResolveError
from . import colorimetry, lookfit, proc
from .lazy_numpy import np, numpy_available  # imported on first use

#: Analysis raster: large enough that smooth-region and banding statistics mean something, small
#: enough that a frame decodes in well under a second.  ``measure`` uses the frame's own size up
#: to ``MEASURE_MAX_EDGE`` instead.
ANALYSIS_WIDTH = 960
ANALYSIS_HEIGHT = 540
MEASURE_MAX_EDGE = 1920

#: Encodings these metrics are defined on.
DISPLAY_REFERRED_SPACES = frozenset({"rec709", "srgb", "bt709", "display_p3", "rec1886"})

#: ffprobe ``color_transfer`` values that mean the frame is NOT display-referred SDR.
_NON_DISPLAY_TRANSFERS = frozenset(
    {"smpte2084", "arib-std-b67", "log100", "log316", "bt1361e", "smpte428"}
)

#: A region counts as "smooth" when it sits this close to its own local mean (skies, walls,
#: gradients: where amplification and banding show first).
SMOOTH_TOLERANCE_L = 0.8
#: Below this many smooth pixels the statistic is not worth reporting.
MIN_SMOOTH_PIXELS = 2000
SHADOW_L_MAX = 30.0  # shadows, for the shadow-noise ratio
HIGHLIGHT_L_MIN = 80.0  # highlights, for the posterization measure
CLIPPED_L = 96.5  # at or above this L* a pixel counts as clipped
CRUSHED_L = 1.0  # at or below this L* a pixel counts as crushed (not in upstream)

# Flag thresholds (advisory).
NOISE_OVERALL_RATIO = 1.5
NOISE_SHADOW_RATIO = 1.6
NOISE_SMOOTH_RATIO = 1.6
BANDING_LOSS = 0.30
POSTERIZATION_LOSS = 0.25
CLIP_GROWTH = 0.005
FLAT_CONTRAST_RATIO = 0.80
MILKY_BLACK_LIFT_L = 8.0
WASHED_OUT_CHROMA_RATIO = 0.60
#: Without a source, a frame with this fraction of pixels at an extreme is flagged (upstream
#: ``prebalance`` CLIP_WARN_FRACTION / CRUSH_WARN_FRACTION).
ABSOLUTE_EXTREME_FRACTION = 0.02

#: Rec.709 luma weights (applied to code values, as a waveform monitor does).
LUMA = (0.2126, 0.7152, 0.0722)


class ImageQcError(ResolveError):
    """A refusal or a failure of the image QC: bad inputs, no numpy or ffmpeg, an undecodable frame."""

    code = "IMAGE_QC"
    category = "not_applied"


def available() -> dict:
    """What this machine has: numpy, ffmpeg, ffprobe."""
    return {
        "numpy": numpy_available(),
        "ffmpeg": bool(proc.which_tool("ffmpeg")),
        "ffprobe": bool(proc.which_tool("ffprobe")),
        "analysis_raster": [ANALYSIS_WIDTH, ANALYSIS_HEIGHT],
    }


def require() -> None:
    """Raise a typed error that says how to install what is missing."""
    if not numpy_available():
        raise ImageQcError(
            "numpy is required for image QC and is not installed.",
            code="QC_UNAVAILABLE",
            category="unsupported",
            remediation="Install the qc extra: pip install 'cutmaster-ai[qc]' (or uv sync --extra qc).",
        )
    if not proc.which_tool("ffmpeg"):
        raise ImageQcError(
            "ffmpeg was not found.",
            code="QC_UNAVAILABLE",
            category="unsupported",
            remediation="Install ffmpeg (macOS: brew install ffmpeg).",
        )


# ---------------------------------------------------------------------------
# Decode
# ---------------------------------------------------------------------------


def _check_file(path: str, what: str) -> str:
    if not path or not isinstance(path, str):
        raise InvalidAddress(f"{what} must be a file path")
    path = os.path.expanduser(path)
    err = proc.option_like_path_error(path)
    if err:
        raise InvalidAddress(err)
    if not os.path.isfile(path):
        raise AddressNotFound(f"{what}: no file at {path}", unresolved=[path])
    return path


def _lut_filter(lut_path: str) -> str:
    """The ``lut3d`` filter text for one file (the path is quoted inside the filter graph)."""
    if "'" in lut_path or "\n" in lut_path:
        raise InvalidAddress(
            f"a quote or newline in the LUT path cannot be passed to ffmpeg: {lut_path!r}"
        )
    escaped = lut_path.replace("\\", "/").replace(":", r"\:")
    return f"lut3d=file='{escaped}'"


_INPUT_RANGE = re.compile(r"^[ \t]*LUT_[13]D_INPUT_RANGE[ \t]+(\S+)[ \t]+(\S+)[ \t]*$", re.M)


def _ffmpeg_cube(lut_path: str, tmp: str) -> str:
    """A copy of a ``.cube`` ffmpeg will load, or the file itself when it already loads.

    Resolve's own Film Looks and HDR cubes carry ``LUT_3D_INPUT_RANGE lo hi``; ffmpeg 8.1's
    ``lut3d`` filter rejects the file ("3D LUT is empty", measured on 21.2.1.7's master LUT
    folder).  The same range is ``DOMAIN_MIN`` / ``DOMAIN_MAX`` to ffmpeg, so a copy with that
    one line rewritten goes in the work folder.
    """
    if os.path.splitext(lut_path)[1].lower() != ".cube":
        return lut_path
    try:
        with open(lut_path, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError:
        return lut_path
    fixed, count = _INPUT_RANGE.subn(
        lambda m: (
            f"DOMAIN_MIN {' '.join([m.group(1)] * 3)}\nDOMAIN_MAX {' '.join([m.group(2)] * 3)}"
        ),
        text,
    )
    if not count:
        return lut_path
    out = os.path.join(tmp, "lut.cube")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(fixed)
    return out


def _decode(path: str, width: int, height: int, *, lut_path: str = "", gray: bool = False):
    """One frame as a uint8 array, shape ``(h, w, 3)`` or ``(h, w)`` when ``gray``.

    Nearest-neighbour on purpose.  Any averaging rescale invents intermediate values: it
    manufactures level density on the way in and hides the quantisation the banding and
    posterization metrics exist to find, and it attenuates noise (which would deflate the
    amplification ratios).  Neighbour sampling carries real pixel values through unchanged.
    """
    require()
    pix_fmt = "gray" if gray else "rgb24"
    with tempfile.TemporaryDirectory(prefix="cutmaster-qc-") as tmp:
        chain = [f"scale={width}:{height}:flags=neighbor", "format=rgb24"]
        if lut_path:
            chain.append(_lut_filter(_ffmpeg_cube(lut_path, tmp)))
        out = os.path.join(tmp, "frame.raw")
        res = proc.safe_run(
            proc.ffmpeg_cmd(
                "-loglevel", "error", "-y", "-i", path, "-frames:v", "1",
                "-vf", ",".join(chain), "-f", "rawvideo", "-pix_fmt", pix_fmt, out,
            ),
            timeout=120,
        )  # fmt: skip
        need = width * height * (1 if gray else 3)
        data = None
        if res.ok and os.path.isfile(out):
            data = np.fromfile(out, dtype=np.uint8)
    if data is None or data.size < need:
        raise ImageQcError(
            f"ffmpeg could not decode a frame from {path}: {(res.stderr or res.error or '')[-300:]}",
            code="QC_DECODE_FAILED",
        )
    shape = (height, width) if gray else (height, width, 3)
    return data[:need].reshape(shape)


def decode_frame(
    path: str, *, lut_path: str = "", width: int = ANALYSIS_WIDTH, height: int = ANALYSIS_HEIGHT
):
    """``(h, w, 3)`` float array in 0..1 of one frame, optionally pushed through a LUT by ffmpeg."""
    path = _check_file(path, "image")
    if lut_path:
        lut_path = _check_file(lut_path, "LUT")
    return _decode(path, width, height, lut_path=lut_path).astype(np.float64) / 255.0


def _native_size(path: str) -> tuple[int, int]:
    """Frame size capped to ``MEASURE_MAX_EDGE`` on the long edge, aspect kept."""
    try:
        w, h = lookfit.image_size(path)
    except lookfit.LookFitError as exc:
        raise ImageQcError(str(exc), code="QC_DECODE_FAILED") from exc
    longest = max(w, h)
    if longest > MEASURE_MAX_EDGE:
        scale = MEASURE_MAX_EDGE / longest
        w, h = max(1, round(w * scale)), max(1, round(h * scale))
    return w, h


# ---------------------------------------------------------------------------
# Working space
# ---------------------------------------------------------------------------


def _probe_color_transfer(path: str) -> str | None:
    ffprobe = proc.which_tool("ffprobe")
    if not ffprobe or proc.option_like_path_error(path):
        return None
    res = proc.safe_run(
        [
            ffprobe, "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=color_transfer", "-of", "default=nw=1:nk=1", path,
        ],
        timeout=30,
    )  # fmt: skip
    value = (res.stdout or "").strip().lower() if res.ok else ""
    return value or None


def check_working_space(paths: list[str], working_space: str) -> list[str]:
    """Refuse a non-display-referred declaration; return warnings for a contradicted file tag."""
    space = str(working_space or "").strip().lower().replace("-", "").replace(" ", "")
    if space not in DISPLAY_REFERRED_SPACES:
        raise ImageQcError(
            f"working_space {working_space!r} is not display-referred. These metrics are defined on "
            "sRGB-encoded L*/chroma; a log or scene-referred frame (ACEScct, S-Log3, LogC) produces "
            "numbers that look plausible and mean nothing. Convert to a display-referred space "
            f"first (a viewer export of a graded timeline is one), then run again. Accepted: "
            f"{', '.join(sorted(DISPLAY_REFERRED_SPACES))}.",
            code="QC_NOT_DISPLAY_REFERRED",
            category="refused",
        )
    warnings = []
    for path in paths:
        transfer = _probe_color_transfer(path)
        if transfer and transfer in _NON_DISPLAY_TRANSFERS:
            warnings.append(
                f"{os.path.basename(path)} is tagged color_transfer={transfer}, which contradicts "
                f"working_space={working_space}. The numbers assume a display-referred frame; treat "
                "them as unreliable until that is resolved."
            )
    return warnings


# ---------------------------------------------------------------------------
# Primitives (upstream)
# ---------------------------------------------------------------------------


def _box_blur(gray, k: int = 5):
    """Mean filter via summed-area table: O(1) per pixel, no scipy."""
    pad = k // 2
    padded = np.pad(gray, pad, mode="edge")
    csum = np.cumsum(np.cumsum(padded, axis=0), axis=1)
    csum = np.pad(csum, ((1, 0), (1, 0)))
    return (csum[k:, k:] - csum[:-k, k:] - csum[k:, :-k] + csum[:-k, :-k]) / float(k * k)


def _smooth_mask(luma, k: int = 7):
    """Pixels sitting close to their local mean: skies, walls, gradients."""
    return np.abs(luma - _box_blur(luma, k)) < SMOOTH_TOLERANCE_L


def _noise_level(rgb, mask=None) -> float:
    """High-frequency residual std: a grain / compression-noise estimate."""
    gray = rgb.mean(axis=-1)
    residual = gray - _box_blur(gray, 5)
    if mask is not None:
        if not mask.any():
            return 0.0
        residual = residual[mask]
    return float(residual.std())


def _level_density_loss(src_l, out_l, mask) -> float | None:
    """Fraction of distinct L* levels the grade collapsed inside ``mask``.

    Counting distinct quantised levels is what separates banding from a merely darker picture:
    a healthy grade moves levels, a damaging one merges them.
    """
    if mask.sum() < MIN_SMOOTH_PIXELS:
        return None
    levels_src = len(np.unique(np.round(src_l[mask], 1))) or 1
    levels_out = len(np.unique(np.round(out_l[mask], 1)))
    return round(max(0.0, 1.0 - levels_out / levels_src), 4)


def tonal_stats(lab) -> dict:
    """Black and white points (0.5th and 99.5th L* percentile), contrast (L* std) and mean chroma."""
    flat = lab.reshape(-1, 3)
    luma = flat[:, 0]
    return {
        "black_point_L": round(float(np.percentile(luma, 0.5)), 2),
        "white_point_L": round(float(np.percentile(luma, 99.5)), 2),
        "contrast_L_std": round(float(luma.std()), 2),
        "mean_chroma": round(float(np.hypot(flat[:, 1], flat[:, 2]).mean()), 2),
    }


def _noise_amplification(src_rgb, out_rgb, src_l) -> dict:
    shadows = src_l < SHADOW_L_MAX
    smooth = _smooth_mask(src_l)

    def ratio(mask) -> float:
        base = _noise_level(src_rgb, mask)
        if base < 1e-6:
            return 1.0
        return round(_noise_level(out_rgb, mask) / base, 3)

    out = {"overall_ratio": ratio(None), "shadow_ratio": ratio(shadows)}
    out["smooth_region_ratio"] = ratio(smooth) if smooth.sum() >= MIN_SMOOTH_PIXELS else 1.0
    out["smooth_region_pixels"] = int(smooth.sum())
    return out


def _damage(src_lab, out_lab) -> dict:
    src_l, out_l = src_lab[..., 0], out_lab[..., 0]
    smooth = _smooth_mask(src_l)
    highlights = out_l > HIGHLIGHT_L_MIN
    return {
        "clipped_fraction_source": round(float((src_l > CLIPPED_L).mean()), 5),
        "clipped_fraction_result": round(float((out_l > CLIPPED_L).mean()), 5),
        "crushed_fraction_source": round(float((src_l <= CRUSHED_L).mean()), 5),
        "crushed_fraction_result": round(float((out_l <= CRUSHED_L).mean()), 5),
        "highlight_posterization": _level_density_loss(src_l, out_l, highlights),
        "smooth_region_banding": _level_density_loss(src_l, out_l, smooth),
    }


# ---------------------------------------------------------------------------
# Verdict (pure: no numpy)
# ---------------------------------------------------------------------------


def _flag(flags: list, flag_id: str, detail: str, remedy: str) -> None:
    flags.append({"id": flag_id, "detail": detail, "remedy": remedy})


def flags_compared(source: dict, result: dict, noise: dict, damage: dict) -> list[dict]:
    """Every flag carries a remedy: a label alone does not tell an agent what to change."""
    flags: list[dict] = []
    if result["contrast_L_std"] < FLAT_CONTRAST_RATIO * source["contrast_L_std"]:
        _flag(
            flags,
            "flat",
            f"contrast fell from {source['contrast_L_std']} to {result['contrast_L_std']} (L* std)",
            "raise contrast or lower the lift; a match on mean colour can still read as flat",
        )
    if result["mean_chroma"] < WASHED_OUT_CHROMA_RATIO * source["mean_chroma"]:
        _flag(
            flags,
            "washed_out",
            f"mean chroma fell from {source['mean_chroma']} to {result['mean_chroma']}",
            "restore saturation; a desaturated image is not the same as a clean one",
        )
    if result["black_point_L"] > source["black_point_L"] + MILKY_BLACK_LIFT_L:
        _flag(
            flags,
            "milky",
            f"black point lifted from {source['black_point_L']} to {result['black_point_L']} L*",
            "bring the black point back down, or reduce the shadow lift",
        )
    if (
        noise["shadow_ratio"] > NOISE_SHADOW_RATIO
        or noise["overall_ratio"] > NOISE_OVERALL_RATIO
        or noise["smooth_region_ratio"] > NOISE_SMOOTH_RATIO
    ):
        _flag(
            flags,
            "noisy",
            f"noise ratios overall {noise['overall_ratio']}, shadow {noise['shadow_ratio']}, "
            f"smooth-region {noise['smooth_region_ratio']}",
            "reduce the shadow lift, temper the strength, or denoise before the grade node",
        )
    grew = damage["clipped_fraction_result"] - damage["clipped_fraction_source"]
    if grew > CLIP_GROWTH:
        _flag(
            flags,
            "clipped",
            f"clipped area grew by {round(grew * 100, 2)}% of frame",
            "soften the white point or add a highlight knee",
        )
    crushed = damage["crushed_fraction_result"] - damage["crushed_fraction_source"]
    if crushed > CLIP_GROWTH:
        _flag(
            flags,
            "crushed",
            f"crushed area grew by {round(crushed * 100, 2)}% of frame",
            "lift the black point a little or add a shadow knee; that shadow detail is gone",
        )
    if (damage["highlight_posterization"] or 0.0) > POSTERIZATION_LOSS:
        _flag(
            flags,
            "posterized",
            f"{round((damage['highlight_posterization'] or 0) * 100)}% of highlight levels collapsed",
            "reduce the stretch, or grade in higher precision before baking",
        )
    if (damage["smooth_region_banding"] or 0.0) > BANDING_LOSS:
        _flag(
            flags,
            "banding",
            f"{round((damage['smooth_region_banding'] or 0) * 100)}% of smooth-region levels collapsed",
            "soften the curve, reduce strength, or dither/denoise the source",
        )
    return flags


def flags_absolute(result: dict, damage: dict) -> list[dict]:
    """The flags that need no source: clipped, crushed and a lifted black point.

    ``flat``, ``washed_out``, ``noisy``, ``posterized`` and ``banding`` compare against the
    source, so a frame given alone cannot raise them; the report says so.
    """
    flags: list[dict] = []
    if damage["clipped_fraction_result"] >= ABSOLUTE_EXTREME_FRACTION:
        _flag(
            flags,
            "clipped",
            f"{round(damage['clipped_fraction_result'] * 100, 2)}% of the frame is at or above L* {CLIPPED_L}",
            "soften the white point or add a highlight knee",
        )
    if damage["crushed_fraction_result"] >= ABSOLUTE_EXTREME_FRACTION:
        _flag(
            flags,
            "crushed",
            f"{round(damage['crushed_fraction_result'] * 100, 2)}% of the frame is at or below L* {CRUSHED_L}",
            "lift the black point a little or add a shadow knee; that shadow detail is gone",
        )
    if result["black_point_L"] > MILKY_BLACK_LIFT_L:
        _flag(
            flags,
            "milky",
            f"black point sits at {result['black_point_L']} L* with no source to compare to "
            "(advisory: a high-key frame has no true black)",
            "bring the black point down, or reduce the shadow lift",
        )
    return flags


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def assess(
    *,
    graded_path: str = "",
    source_path: str = "",
    lut_path: str = "",
    working_space: str = "rec709",
) -> dict:
    """Measure the damage in a graded frame.

    Inputs: ``graded_path`` and ``source_path`` (compare a result with its source), ``source_path``
    and ``lut_path`` (the source pushed through the LUT by ffmpeg, then compared), or
    ``graded_path`` alone (the checks that need no source).
    """
    if bool(graded_path) == bool(lut_path):
        raise InvalidAddress("give exactly one of graded_path or lut_path")
    if lut_path and not source_path:
        raise InvalidAddress("lut_path needs source_path: the frame the LUT is applied to")
    require()
    graded_path = _check_file(graded_path, "graded_path") if graded_path else ""
    source_path = _check_file(source_path, "source_path") if source_path else ""
    lut_path = _check_file(lut_path, "lut_path") if lut_path else ""
    warnings = check_working_space([p for p in (source_path, graded_path) if p], working_space)

    if graded_path:
        out_rgb = decode_frame(graded_path)
        basis = "rendered_frame"
    else:
        out_rgb = decode_frame(source_path, lut_path=lut_path)
        basis = "lut_applied"
    out_lab = colorimetry.srgb_to_lab(out_rgb)
    result_stats = tonal_stats(out_lab)

    report: dict = {
        "basis": basis,
        "working_space": working_space,
        "compared": bool(source_path),
        "result": result_stats,
        "warnings": warnings,
        "measurement": {
            "raster": [ANALYSIS_WIDTH, ANALYSIS_HEIGHT],
            "note": (
                "Measured on a decoded frame of the real graded result, not on a simulated "
                "transform: LUT interpolation and encode rounding are where banding is introduced."
            ),
        },
    }
    if source_path:
        src_rgb = decode_frame(source_path)
        src_lab = colorimetry.srgb_to_lab(src_rgb)
        noise = _noise_amplification(src_rgb, out_rgb, src_lab[..., 0])
        damage = _damage(src_lab, out_lab)
        source_stats = tonal_stats(src_lab)
        flags = flags_compared(source_stats, result_stats, noise, damage)
        shift = float(
            colorimetry.delta_e2000(
                src_lab.reshape(-1, 3).mean(axis=0), out_lab.reshape(-1, 3).mean(axis=0)
            )
        )
        report.update(
            source=source_stats,
            noise_amplification=noise,
            damage=damage,
            grade_shift_delta_e2000=round(shift, 3),
        )
    else:
        damage = _damage(out_lab, out_lab)
        flags = flags_absolute(result_stats, damage)
        report["damage"] = {
            "clipped_fraction_result": damage["clipped_fraction_result"],
            "crushed_fraction_result": damage["crushed_fraction_result"],
        }
        report["not_checked"] = [
            "flat",
            "washed_out",
            "noisy",
            "posterized",
            "banding (these compare against a source frame; pass source_path)",
        ]
    report.update(acceptable=not flags, flags=flags)
    return report


def _stats_over(rgb, select=None) -> dict:
    """Means, R minus B, luma mean and 1st/99th luma percentile of ``rgb`` (n, 3) in 0..1."""
    pixels = rgb if select is None else rgb[select]
    mean = pixels.mean(axis=0)
    luma = pixels @ np.asarray(LUMA)
    return {
        "mean_rgb": [round(float(v), 5) for v in mean],
        "mean_rgb_255": [round(float(v) * 255.0, 2) for v in mean],
        "r_minus_b": round(float(mean[0] - mean[2]), 5),
        "r_minus_b_255": round(float(mean[0] - mean[2]) * 255.0, 2),
        "mean_luma": round(float(luma.mean()), 5),
        "shadow_end": round(float(np.percentile(luma, 1)), 5),
        "highlight_end": round(float(np.percentile(luma, 99)), 5),
    }


def measure(image_path: str, *, mask_path: str = "", working_space: str = "rec709") -> dict:
    """Numeric readout of one decoded frame, and of the part of it inside a mask.

    The frame is decoded at its own size (capped at ``MEASURE_MAX_EDGE`` on the long edge, with
    nearest-neighbour sampling) so a mask's pixel count is the real one for any frame up to that
    size.  A mask is an image: non-zero pixels are inside; one of another size is resampled to the
    frame's by nearest neighbour (``mask_resized``).
    """
    require()
    image_path = _check_file(image_path, "image_path")
    mask_path = _check_file(mask_path, "mask_path") if mask_path else ""
    warnings = check_working_space([image_path], working_space)
    width, height = _native_size(image_path)
    rgb = _decode(image_path, width, height).astype(np.float64).reshape(-1, 3) / 255.0
    result: dict = {
        "size": [width, height],
        "working_space": working_space,
        **_stats_over(rgb),
        "mask": None,
        "warnings": warnings,
    }
    if mask_path:
        mask = _decode(mask_path, width, height, gray=True).reshape(-1) > 0
        count = int(mask.sum())
        result["mask_resized"] = list(_native_size_raw(mask_path)) != [width, height]
        entry: dict = {"pixels": count, "fraction": round(count / mask.size, 6)}
        if count:
            entry.update(_stats_over(rgb, mask))
        else:
            warnings.append("the mask has no non-zero pixels; nothing was measured inside it")
        result["mask"] = entry
    return result


def _native_size_raw(path: str) -> tuple[int, int]:
    try:
        return lookfit.image_size(path)
    except lookfit.LookFitError:
        return (0, 0)


def measure_levels(image_path: str, *, working_space: str = "rec709") -> dict:
    """Per-channel black and white points (0.5th / 99.5th percentile), clipped and crushed fractions.

    The input of the pre-balance and reference-match planners (a plain dict per channel under
    ``percentiles``) plus the frame's mean colour in Lab.  Percentiles rather than min and max:
    one hot or dead pixel would otherwise define the correction.
    """
    require()
    image_path = _check_file(image_path, "image_path")
    warnings = check_working_space([image_path], working_space)
    rgb = decode_frame(image_path)
    percentiles = {}
    for index, channel in enumerate("rgb"):
        plane = rgb[..., index]
        percentiles[channel] = {
            "black": float(np.percentile(plane, 0.5)),
            "white": float(np.percentile(plane, 99.5)),
            "clipped": float((plane >= 0.996).mean()),
            "crushed": float((plane <= 0.004).mean()),
        }
    lab = colorimetry.srgb_to_lab(rgb).reshape(-1, 3)
    return {
        "percentiles": percentiles,
        "mean_lab": [float(v) for v in lab.mean(axis=0)],
        "warnings": warnings,
    }


def delta_e_after_affine(
    image_path: str,
    reference_path: str,
    black_in: list[float],
    gain: list[float],
    black_out: list[float],
) -> dict:
    """Mean-colour Delta E 2000 to a reference, before and after a per-channel affine map.

    The map is ``out = black_out + (in - black_in) * gain`` clamped to 0..1, which is what the
    end-point match computes.  "After" is predicted by this arithmetic, not read from Resolve.
    """
    require()
    rgb = decode_frame(_check_file(image_path, "image_path"))
    ref_lab = colorimetry.srgb_to_lab(decode_frame(_check_file(reference_path, "reference_path")))
    ref_mean = ref_lab.reshape(-1, 3).mean(axis=0)
    mapped = np.clip(
        np.asarray(black_out) + (rgb - np.asarray(black_in)) * np.asarray(gain), 0.0, 1.0
    )
    before = colorimetry.delta_e2000(
        colorimetry.srgb_to_lab(rgb).reshape(-1, 3).mean(axis=0), ref_mean
    )
    after = colorimetry.delta_e2000(
        colorimetry.srgb_to_lab(mapped).reshape(-1, 3).mean(axis=0), ref_mean
    )
    return {"before": round(float(before), 3), "after_predicted": round(float(after), 3)}
