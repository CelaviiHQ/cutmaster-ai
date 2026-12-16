"""L7-O-012: the look fit recovers a known CDL and a known LUT applied by ffmpeg.

Stated tolerances (8-bit levels are RGB code values 0..255, delta E is CIE76):

* CDL: slope within 0.02, offset within 0.02, power within 0.03, saturation within 0.03 of the
  CDL ffmpeg applied (slope, offset and power trade off a little, so the colour error is the
  real check): RMS error of the fitted CDL against the reference under 1.0 level.
* LUT (a split-toned, curved look no CDL can express): RMS error on the flat cells of the fitting
  image under 1.5 levels (held-out half under 2.0), and on a different image of the same kind
  under 2.0 levels, which is at most a quarter of the error of doing nothing.
"""

from __future__ import annotations

import shutil
import subprocess

import pytest

from cutmaster_ai.utils import lookfit as lf

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None and shutil.which("ffprobe") is None,
    reason="ffmpeg is needed to make and read the synthetic frames",
)

KNOWN_SLOPE = (1.15, 0.95, 0.85)
KNOWN_OFFSET = (0.02, 0.0, -0.03)
KNOWN_POWER = (0.9, 1.0, 1.15)
KNOWN_SAT = 1.2
_LUMA = (0.2126, 0.7152, 0.0722)

_WIDE = "c0=0x000000:c1=0xffffff:c2=0xc04030:c3=0x3060c0:c4=0x40b050:c5=0xd0b040:c6=0x704090"


def _ffmpeg(*args):
    exe = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    subprocess.run([exe, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def _gradient(path, seed, size="480x270"):
    _ffmpeg(
        "-f", "lavfi", "-i", f"gradients=s={size}:{_WIDE}:nb_colors=7:seed={seed}:speed=0",
        "-frames:v", "1", "-pix_fmt", "rgb48be", str(path),
    )  # fmt: skip


def _vf(src, dst, vf):
    _ffmpeg("-i", str(src), "-vf", vf, "-pix_fmt", "rgb48be", str(dst))


def known_cdl_filter() -> str:
    sop = ":".join(
        f"{c}='pow(clip(val/maxval*{KNOWN_SLOPE[i]}+({KNOWN_OFFSET[i]}),0,1),{KNOWN_POWER[i]})*maxval'"
        for i, c in enumerate("rgb")
    )
    rows = []
    for i, row in enumerate("rgb"):
        for j, col in enumerate("rgb"):
            gain = _LUMA[j] * (1 - KNOWN_SAT) + (KNOWN_SAT if i == j else 0.0)
            rows.append(f"{row}{col}={gain:.6f}")
    return f"format=gbrp16le,lutrgb={sop},format=rgb48le,colorchannelmixer={':'.join(rows)}"


def known_look(rgb):
    """Teal shadows, orange highlights, an S curve and extra red push: not a CDL."""
    r, g, b = rgb
    y = _LUMA[0] * r + _LUMA[1] * g + _LUMA[2] * b

    def curve(x):
        return x + 0.35 * x * (1 - x) * (2 * x - 1)

    out = [curve(r), curve(g), curve(b)]
    shadow, high = (1 - y) ** 2, y**2
    out[0] += -0.05 * shadow + 0.06 * high + 0.08 * max(0.0, r - max(g, b))
    out[1] += 0.02 * shadow + 0.01 * high
    out[2] += 0.06 * shadow - 0.07 * high
    return tuple(min(1.0, max(0.0, v)) for v in out)


def _lut3d(src, dst, cube):
    _vf(src, dst, f"format=rgb48le,lut3d=file={cube}:interp=trilinear,format=rgb48le")


@pytest.fixture(scope="module")
def frames(tmp_path_factory):
    d = tmp_path_factory.mktemp("lookfit")
    a, b = d / "a.png", d / "b.png"
    _gradient(a, 3)
    _gradient(b, 5)
    return d, a, b


def test_cdl_is_recovered_from_a_frame_pair(frames):
    d, _, _ = frames
    mid = d / "mid.png"  # no clipped channel, so slope / offset / power are identifiable
    _ffmpeg(
        "-f", "lavfi",
        "-i", "gradients=s=480x270:c0=0x203040:c1=0xe0c080:c2=0x40a060:c3=0xc03030:nb_colors=4:seed=3:speed=0",
        "-frames:v", "1", "-pix_fmt", "rgb48be", str(mid),
    )  # fmt: skip
    graded = d / "mid_cdl.png"
    _vf(mid, graded, known_cdl_filter())
    result = lf.fit_look(str(mid), str(graded))
    cdl = result["cdl"]
    for got, want, tol in (
        (cdl.slope, KNOWN_SLOPE, 0.02),
        (cdl.offset, KNOWN_OFFSET, 0.02),
        (cdl.power, KNOWN_POWER, 0.03),
    ):
        assert all(abs(g - w) <= tol for g, w in zip(got, want, strict=True)), (got, want)
    assert abs(cdl.saturation - KNOWN_SAT) <= 0.03
    report = result["report"]
    assert report["baseline"]["rms_8bit"] > 10  # the known grade is a real change
    assert report["cdl"]["rms_8bit"] < 1.0
    assert (
        report["holdout"]["cdl"]["rms_8bit"] < 1.0
    )  # not memorised: half the cells predict the rest


def test_cdl_carries_to_another_image_even_with_clipped_channels(frames):
    """On a full-range image the offset is not identifiable, but the colours still match."""
    d, a, b = frames
    graded_a, graded_b = d / "a_cdl.png", d / "b_cdl.png"
    _vf(a, graded_a, known_cdl_filter())
    _vf(b, graded_b, known_cdl_filter())
    cdl = lf.fit_look(str(a), str(graded_a))["cdl"]
    predicted = [cdl.apply(c) for c in lf.pool_pair(str(b), str(graded_b)).raw]
    target = lf.pool_pair(str(b), str(graded_b)).ref
    assert lf.error_report(predicted, target)["rms_8bit"] < 1.5


def test_known_lut_is_recovered_and_carries_to_another_image(frames):
    d, a, b = frames
    known = d / "known.cube"
    known.write_text(lf.lut_from_function(known_look, 33).to_cube("known"))
    graded_a, graded_b = d / "a_lut.png", d / "b_lut.png"
    _lut3d(a, graded_a, known)
    _lut3d(b, graded_b, known)

    result = lf.fit_look(str(a), str(graded_a))
    report = result["report"]
    assert report["baseline"]["rms_8bit"] > 6
    # Judged on flat cells: a cell across a steep gradient averages colours the look treats
    # differently, so even the exact look misses its pooled colour there (the fit down-weights it).
    assert report["cdl"]["rms_8bit_flat"] > 2.0  # a CDL cannot express this look
    assert report["lut"]["rms_8bit_flat"] < 1.5
    assert report["holdout"]["lut"]["rms_8bit_flat"] < 2.0

    fitted = d / "fit.cube"
    fitted.write_text(result["lut"].to_cube("fit"))
    b_fit = d / "b_fit.png"
    _lut3d(b, b_fit, fitted)
    unseen = lf.measure(str(b_fit), str(graded_b))
    do_nothing = lf.measure(str(b), str(graded_b))
    assert unseen["rms_8bit"] < 2.0
    assert unseen["rms_8bit"] < do_nothing["rms_8bit"] / 4


def test_cube_text_round_trips_and_lut_compose(tmp_path):
    lut = lf.lut_from_function(known_look, 9)
    again = lf.parse_cube(lut.to_cube("t"))
    assert again.size == 9
    assert (
        max(
            abs(x - y)
            for p, q in zip(lut.nodes, again.nodes, strict=True)
            for x, y in zip(p, q, strict=True)
        )
        < 1e-6
    )
    shift = lf.lut_from_function(lambda c: (min(1, c[0] + 0.1), c[1], c[2]), 9)
    both = lf.compose(lut, shift)
    probe = (0.3, 0.5, 0.7)
    assert both.apply(probe) == pytest.approx(shift.apply(lut.apply(probe)), abs=0.01)
    with pytest.raises(lf.LookFitError):
        lf.parse_cube("LUT_3D_SIZE 2\n0 0 0\n")


def test_cdl_apply_matches_the_asc_formula():
    cdl = lf.CDL(
        slope=(1.0, 2.0, 1.0), offset=(0.1, -0.5, 0.0), power=(2.0, 1.0, 1.0), saturation=0.0
    )
    out = cdl.apply((0.5, 0.5, 0.5))
    # channels: (0.6)^2 = 0.36, clamp(0.5) = 0.5, 0.5; saturation 0 collapses to Rec.709 luma
    luma = 0.2126 * 0.36 + 0.7152 * 0.5 + 0.0722 * 0.5
    assert out == pytest.approx((luma, luma, luma), abs=1e-9)
    assert cdl.as_resolve()["Saturation"] == "0"
    assert lf.CDL().as_resolve() == {
        "Slope": "1 1 1",
        "Offset": "0 0 0",
        "Power": "1 1 1",
        "Saturation": "1",
    }


def test_error_report_is_zero_for_identical_and_scales_with_difference():
    cells = [(i / 20, (i * 7 % 20) / 20, (i * 3 % 20) / 20) for i in range(20)]
    zero = lf.error_report(cells, cells)
    assert zero["rms_8bit"] == 0 and zero["delta_e_mean"] == 0
    shifted = [(min(1.0, r + 10 / 255), g, b) for r, g, b in cells]
    small = lf.error_report(shifted, cells)
    assert 0 < small["mae_8bit"] <= 10
    with pytest.raises(lf.LookFitError):
        lf.error_report(cells, cells[:5])


def test_too_few_pairs_is_refused():
    with pytest.raises(lf.LookFitError):
        lf.fit_cdl([((0.1, 0.2, 0.3), (0.2, 0.3, 0.4))] * 5)


def test_structure_report_tells_a_regrade_from_a_different_picture(frames):
    d, a, b = frames
    graded = d / "a_cdl.png"
    if not graded.exists():
        _vf(a, graded, known_cdl_filter())
    same = lf.structure_report(str(a), str(graded))
    assert same["colour_only"] is True, same["concerns"]
    assert same["luma_corr"] > 0.95 and same["edge_corr"] > 0.9
    other = lf.structure_report(str(a), str(b))
    assert other["colour_only"] is False
    assert other["concerns"]


def test_structure_report_flags_softness_and_a_reframed_aspect(tmp_path):
    a = tmp_path / "detail.png"
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=s=480x270", "-frames:v", "1", str(a))
    soft = tmp_path / "soft.png"
    _vf(a, soft, "scale=30:17:flags=area,scale=480:270:flags=bilinear")
    rep = lf.structure_report(str(a), str(soft))
    assert rep["sharpness_ratio"] < 0.7
    assert any("softer" in c for c in rep["concerns"])

    square = tmp_path / "square.png"
    _vf(a, square, "crop=270:270")
    rep = lf.structure_report(str(a), str(square))
    assert rep["aspect_mismatch"] is True
    assert any("centre-cropped" in c for c in rep["concerns"])
