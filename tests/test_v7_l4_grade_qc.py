"""L4-W-002..W-005, W-007: grade QC, the grade loop, the planners and the measure tool.

No Resolve.  The numeric tests decode synthetic frames with ffmpeg and need numpy (the ``[qc]``
extra); the flag logic, the guardrails, the planners and the loop's decisions are pure and run
without it.  The synthetic frames are 960 x 540, the analysis raster, so the decode is the identity.
"""

from __future__ import annotations

import contextlib
import inspect
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from cutmaster_ai.errors import InvalidAddress
from cutmaster_ai.safety import classes
from cutmaster_ai.tools import lut_files
from cutmaster_ai.utils import image_qc
from cutmaster_ai.workflows import grade_qc

W, H = image_qc.ANALYSIS_WIDTH, image_qc.ANALYSIS_HEIGHT
HAVE_NUMPY = image_qc.numpy_available()
HAVE_FFMPEG = shutil.which("ffmpeg") is not None
needs_pixels = pytest.mark.skipif(
    not (HAVE_NUMPY and HAVE_FFMPEG),
    reason="numpy ([qc] extra) and ffmpeg make and read the frames",
)


def unwrap(name):
    return inspect.unwrap(getattr(grade_qc, name))


# ---------------------------------------------------------------------------
# Synthetic frames
# ---------------------------------------------------------------------------


def ppm(path, arr):
    """Write a float (h, w, 3) array in 0..1 as an 8-bit PPM, which ffmpeg reads."""
    import numpy as np

    data = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
    h, w, _ = data.shape
    with open(path, "wb") as fh:
        fh.write(f"P6\n{w} {h}\n255\n".encode() + data.tobytes())
    return str(path)


def pgm(path, mask):
    import numpy as np

    h, w = mask.shape
    with open(path, "wb") as fh:
        fh.write(f"P5\n{w} {h}\n255\n".encode() + (mask.astype(np.uint8) * 255).tobytes())
    return str(path)


def base_frame():
    """A coloured horizontal ramp that spans black to bright with a slow vertical tint."""
    import numpy as np

    x = np.linspace(0.0, 0.92, W)[None, :]
    y = np.linspace(0.0, 1.0, H)[:, None]
    r = np.clip(x * (0.85 + 0.25 * y), 0, 1)
    g = np.clip(x * (0.95 - 0.1 * y), 0, 1)
    b = np.clip(x * (1.05 - 0.3 * y) + 0.02 * y, 0, 1)
    return np.stack([np.broadcast_to(c, (H, W)) for c in (r, g, b)], axis=-1)


def luma(a):
    return a @ [0.2126, 0.7152, 0.0722]


@pytest.fixture
def frames(tmp_path):
    """Name -> path of the source and of grades that are clean or carry one kind of damage."""
    import numpy as np

    src = base_frame()
    rng = np.random.default_rng(3)
    noise = rng.normal(0.0, 1.0, (H, W, 1))
    noisy_src = np.clip(src + 0.004 * noise, 0, 1)
    gray = luma(src)[..., None]
    out = {
        "source": src,
        "same": src.copy(),
        "flat": 0.5 + 0.3 * (src - 0.5),
        "clipped": np.clip(src * 1.7, 0, 1),
        "crushed": np.clip((src - 0.35) * 1.6, 0, 1),
        "milky": 0.16 + 0.84 * src,
        "washed": gray + 0.25 * (src - gray),
        "banded": np.floor(src * 6.0) / 6.0,
        "noisy_source": noisy_src,
        "noisy": np.clip(src + 0.02 * noise, 0, 1),
    }
    return {name: ppm(tmp_path / f"{name}.ppm", arr) for name, arr in out.items()}


def write_cube(path, fn, size=17):
    """A 3D .cube with red varying fastest; ``fn`` maps (r, g, b) to (r, g, b)."""
    last = size - 1
    rows = []
    for bi in range(size):
        for gi in range(size):
            for ri in range(size):
                rows.append("{:.6f} {:.6f} {:.6f}".format(*fn(ri / last, gi / last, bi / last)))
    with open(path, "w") as fh:
        fh.write(f'TITLE "t"\nLUT_3D_SIZE {size}\n' + "\n".join(rows) + "\n")
    return str(path)


# ---------------------------------------------------------------------------
# Working space, refusals and the missing extra
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("space", ["acescct", "slog3", "logc", "ACEScc", "rec2020_pq"])
def test_a_log_working_space_is_refused_not_converted(space):
    with pytest.raises(image_qc.ImageQcError) as exc:
        image_qc.check_working_space([], space)
    assert exc.value.code == "QC_NOT_DISPLAY_REFERRED" and exc.value.category == "refused"
    assert "rec709" in str(exc.value)


@pytest.mark.parametrize("space", ["rec709", "sRGB", "Rec-709", "bt709", "Rec 1886"])
def test_display_referred_spaces_pass(space):
    assert image_qc.check_working_space([], space) == []


def test_without_numpy_the_error_says_how_to_install(monkeypatch):
    monkeypatch.setattr(image_qc, "numpy_available", lambda: False)
    with pytest.raises(image_qc.ImageQcError) as exc:
        grade_qc.assess_grade(graded_path="/x.png")
    assert exc.value.code == "QC_UNAVAILABLE" and "cutmaster-ai[qc]" in exc.value.remediation


def test_input_combinations_are_checked_before_any_pixel_work(monkeypatch):
    monkeypatch.setattr(image_qc, "require", lambda: None)
    with pytest.raises(InvalidAddress):
        image_qc.assess()  # nothing
    with pytest.raises(InvalidAddress):
        image_qc.assess(graded_path="a.png", lut_path="b.cube", source_path="c.png")
    with pytest.raises(InvalidAddress):
        image_qc.assess(lut_path="b.cube")  # a LUT needs a frame to act on


def test_an_option_like_path_is_refused():
    with pytest.raises(InvalidAddress):
        image_qc._check_file("-i", "image")


# ---------------------------------------------------------------------------
# Flag logic (pure)
# ---------------------------------------------------------------------------

STATS = {"black_point_L": 4.0, "white_point_L": 92.0, "contrast_L_std": 25.0, "mean_chroma": 30.0}
CLEAN_NOISE = {"overall_ratio": 1.0, "shadow_ratio": 1.0, "smooth_region_ratio": 1.0}
CLEAN_DAMAGE = {
    "clipped_fraction_source": 0.001,
    "clipped_fraction_result": 0.001,
    "crushed_fraction_source": 0.001,
    "crushed_fraction_result": 0.001,
    "highlight_posterization": 0.0,
    "smooth_region_banding": None,
}


def ids(result=None, noise=None, damage=None):
    return [
        f["id"]
        for f in image_qc.flags_compared(
            STATS,
            {**STATS, **(result or {})},
            {**CLEAN_NOISE, **(noise or {})},
            {**CLEAN_DAMAGE, **(damage or {})},
        )
    ]


def test_an_unchanged_grade_raises_nothing():
    assert ids() == []


@pytest.mark.parametrize(
    ("flag", "kwargs"),
    [
        ("flat", {"result": {"contrast_L_std": 15.0}}),
        ("washed_out", {"result": {"mean_chroma": 12.0}}),
        ("milky", {"result": {"black_point_L": 14.0}}),
        ("noisy", {"noise": {"shadow_ratio": 2.0}}),
        ("clipped", {"damage": {"clipped_fraction_result": 0.05}}),
        ("crushed", {"damage": {"crushed_fraction_result": 0.05}}),
        ("posterized", {"damage": {"highlight_posterization": 0.5}}),
        ("banding", {"damage": {"smooth_region_banding": 0.5}}),
    ],
)
def test_each_flag_fires_on_its_own_and_carries_a_remedy(flag, kwargs):
    flags = image_qc.flags_compared(
        STATS,
        {**STATS, **kwargs.get("result", {})},
        {**CLEAN_NOISE, **kwargs.get("noise", {})},
        {**CLEAN_DAMAGE, **kwargs.get("damage", {})},
    )
    assert [f["id"] for f in flags] == [flag]
    assert flags[0]["remedy"] and flags[0]["detail"]


def test_thresholds_are_strict_edges():
    assert "flat" not in ids(result={"contrast_L_std": 20.0})  # exactly 0.8 of 25
    assert "milky" not in ids(result={"black_point_L": 12.0})  # exactly +8
    assert "clipped" not in ids(damage={"clipped_fraction_result": 0.006})  # growth 0.005


def test_a_frame_alone_raises_only_the_checks_that_need_no_source():
    result = {"black_point_L": 20.0}
    damage = {"clipped_fraction_result": 0.03, "crushed_fraction_result": 0.0}
    assert [f["id"] for f in image_qc.flags_absolute(result, damage)] == ["clipped", "milky"]
    assert (
        image_qc.flags_absolute({"black_point_L": 2.0}, {**damage, "clipped_fraction_result": 0.0})
        == []
    )


# ---------------------------------------------------------------------------
# Numbers from real decoded frames
# ---------------------------------------------------------------------------


@needs_pixels
def test_a_clean_grade_stays_silent(frames):
    out = grade_qc.assess_grade(graded_path=frames["same"], source_path=frames["source"])
    assert out["acceptable"] is True and out["flags"] == [] and out["compared"] is True
    assert out["grade_shift_delta_e2000"] == pytest.approx(0.0, abs=1e-6)


@needs_pixels
@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("flat", "flat"),
        ("clipped", "clipped"),
        ("crushed", "crushed"),
        ("milky", "milky"),
        ("washed", "washed_out"),
        ("banded", "banding"),
    ],
)
def test_each_kind_of_damage_is_found_in_the_decoded_frame(frames, name, expected):
    out = grade_qc.assess_grade(graded_path=frames[name], source_path=frames["source"])
    assert out["acceptable"] is False
    assert expected in [f["id"] for f in out["flags"]], out["flags"]
    assert all(f["remedy"] for f in out["flags"])


@needs_pixels
def test_amplified_noise_is_flagged_and_the_ratios_are_reported(frames):
    out = grade_qc.assess_grade(graded_path=frames["noisy"], source_path=frames["noisy_source"])
    assert "noisy" in [f["id"] for f in out["flags"]]
    assert out["noise_amplification"]["overall_ratio"] > 3.0


@needs_pixels
def test_a_graded_frame_alone_gets_the_source_free_checks_and_says_what_it_skipped(frames):
    clean = grade_qc.assess_grade(graded_path=frames["same"])
    assert clean["acceptable"] is True and clean["compared"] is False and "source" not in clean
    assert any("banding" in n for n in clean["not_checked"])
    clipped = grade_qc.assess_grade(graded_path=frames["clipped"])
    assert [f["id"] for f in clipped["flags"]] == ["clipped"]


@needs_pixels
def test_the_lut_route_applies_the_lut_with_ffmpeg_to_the_source(frames, tmp_path):
    identity = write_cube(tmp_path / "id.cube", lambda r, g, b: (r, g, b))
    boost = write_cube(
        tmp_path / "boost.cube", lambda r, g, b: tuple(min(1.0, 1.8 * c) for c in (r, g, b))
    )
    ok = grade_qc.assess_grade(source_path=frames["source"], lut_path=identity)
    assert ok["acceptable"] is True and ok["basis"] == "lut_applied"
    assert ok["grade_shift_delta_e2000"] < 0.5
    bad = grade_qc.assess_grade(source_path=frames["source"], lut_path=boost)
    assert "clipped" in [f["id"] for f in bad["flags"]]


@needs_pixels
def test_a_resolve_cube_with_an_input_range_line_loads_in_ffmpeg(frames, tmp_path):
    """Measured 2026-12-15: ffmpeg 8.1 rejects ``LUT_3D_INPUT_RANGE`` ("3D LUT is empty"), and
    Resolve's own Film Looks and HDR cubes carry it; the decode rewrites it to DOMAIN_MIN/MAX."""
    plain = write_cube(tmp_path / "plain.cube", lambda r, g, b: (r, g, b))
    text = (
        Path(plain)
        .read_text()
        .replace("LUT_3D_SIZE 17\n", "LUT_3D_SIZE 17\nLUT_3D_INPUT_RANGE 0.0 1.0\n")
    )
    ranged = tmp_path / "ranged.cube"
    ranged.write_text("# Resolve Film Look LUT\n" + text)
    ok = grade_qc.assess_grade(source_path=frames["source"], lut_path=str(ranged))
    assert ok["acceptable"] is True and ok["grade_shift_delta_e2000"] < 0.5
    assert "LUT_3D_INPUT_RANGE" in ranged.read_text()  # the user's file is not rewritten


@needs_pixels
def test_a_log_working_space_is_refused_before_decoding(frames):
    with pytest.raises(image_qc.ImageQcError) as exc:
        grade_qc.assess_grade(
            graded_path=frames["same"], source_path=frames["source"], working_space="slog3"
        )
    assert exc.value.code == "QC_NOT_DISPLAY_REFERRED"


@needs_pixels
def test_a_hdr_tagged_file_under_a_display_referred_declaration_warns(tmp_path):
    tagged = tmp_path / "pq.mkv"
    run = subprocess.run(
        [shutil.which("ffmpeg"), "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
         "color=c=gray:s=64x64:d=1", "-frames:v", "1", "-vf", "setparams=color_trc=smpte2084", "-c:v", "ffv1", str(tagged)],
        capture_output=True,
    )  # fmt: skip
    if run.returncode != 0 or image_qc._probe_color_transfer(str(tagged)) != "smpte2084":
        pytest.skip("this ffmpeg does not write a transfer tag into a test file")
    warnings = image_qc.check_working_space([str(tagged)], "rec709")
    assert warnings and "smpte2084" in warnings[0]


# ---------------------------------------------------------------------------
# measure_frame (W-007)
# ---------------------------------------------------------------------------


@needs_pixels
def test_a_flat_grey_frame_measures_its_value_and_no_cast(tmp_path):
    import numpy as np

    path = ppm(tmp_path / "grey.ppm", np.full((64, 96, 3), 128 / 255))
    out = grade_qc.measure_frame(path)
    assert out["size"] == [96, 64] and out["mask"] is None
    assert out["mean_rgb"] == pytest.approx([128 / 255] * 3, abs=1e-4)
    assert out["mean_rgb_255"] == pytest.approx([128.0] * 3, abs=0.01)
    assert out["r_minus_b"] == pytest.approx(0.0, abs=1e-9)
    assert out["mean_luma"] == pytest.approx(128 / 255, abs=1e-4)
    assert out["shadow_end"] == pytest.approx(out["highlight_end"], abs=1e-4)


@needs_pixels
def test_a_ramp_has_the_expected_percentiles_and_a_warm_cast_shows_in_r_minus_b(tmp_path):
    import numpy as np

    ramp = np.tile(np.linspace(0, 1, 200)[None, :, None], (20, 1, 3))
    out = grade_qc.measure_frame(ppm(tmp_path / "ramp.ppm", ramp))
    assert out["shadow_end"] == pytest.approx(0.01, abs=0.01)
    assert out["highlight_end"] == pytest.approx(0.99, abs=0.01)
    warm = ramp.copy()
    warm[..., 0] = np.clip(warm[..., 0] + 0.1, 0, 1)
    assert (
        grade_qc.measure_frame(ppm(tmp_path / "warm.ppm", warm))["r_minus_b"]
        > out["r_minus_b"] + 0.05
    )


@needs_pixels
def test_a_mask_gives_its_pixel_count_and_the_numbers_inside_it(tmp_path):
    import numpy as np

    img = np.zeros((40, 50, 3))
    img[:, :25] = (0.8, 0.4, 0.2)
    img[:, 25:] = (0.1, 0.1, 0.1)
    mask = np.zeros((40, 50), dtype=bool)
    mask[10:20, 5:15] = True  # 100 pixels, all in the orange half
    out = grade_qc.measure_frame(
        ppm(tmp_path / "i.ppm", img), mask_path=pgm(tmp_path / "m.pgm", mask)
    )
    assert out["mask"]["pixels"] == 100 and out["mask"]["fraction"] == pytest.approx(0.05)
    assert out["mask"]["mean_rgb_255"] == pytest.approx([204.0, 102.0, 51.0], abs=0.01)
    assert out["mask"]["r_minus_b"] == pytest.approx(0.6, abs=0.01)
    assert out["mean_rgb"][0] < out["mask"]["mean_rgb"][0]
    assert out["mask_resized"] is False


@needs_pixels
def test_an_empty_mask_is_reported_not_averaged(tmp_path):
    import numpy as np

    img = ppm(tmp_path / "i.ppm", np.full((10, 10, 3), 0.5))
    out = grade_qc.measure_frame(
        img, mask_path=pgm(tmp_path / "m.pgm", np.zeros((10, 10), dtype=bool))
    )
    assert out["mask"] == {"pixels": 0, "fraction": 0.0}
    assert any("no non-zero pixels" in w for w in out["warnings"])


@needs_pixels
def test_a_log_frame_is_refused_by_measure_frame(tmp_path):
    import numpy as np

    img = ppm(tmp_path / "i.ppm", np.full((10, 10, 3), 0.5))
    with pytest.raises(image_qc.ImageQcError, match="display-referred"):
        grade_qc.measure_frame(img, working_space="acescct")


@needs_pixels
def test_a_slope_change_raises_the_measured_red(frames, tmp_path):
    """The V3 check of W-007 in miniature: measure before and after a red slope change."""
    import numpy as np

    before = grade_qc.measure_frame(frames["source"])
    src = base_frame()
    src[..., 0] = np.clip(src[..., 0] * 1.3, 0, 1)
    after = grade_qc.measure_frame(ppm(tmp_path / "after.ppm", src))
    assert after["mean_rgb"][0] > before["mean_rgb"][0] + 0.05
    assert after["r_minus_b"] > before["r_minus_b"]


# ---------------------------------------------------------------------------
# grade_loop (W-003): decisions with a scripted assessment
# ---------------------------------------------------------------------------


@pytest.fixture
def look(tmp_path):
    return write_cube(tmp_path / "look.cube", lambda r, g, b: (r**0.8, g**0.9, b), size=5)


def scripted(monkeypatch, verdicts):
    """Replace ``assess_grade``; ``verdicts`` is a list of flag-id lists, one per attempt."""
    calls = []

    def fake(**kwargs):
        flags = verdicts[len(calls)]
        calls.append(kwargs)
        return {
            "acceptable": not flags,
            "flags": [{"id": f, "detail": "d", "remedy": "r"} for f in flags],
            "grade_shift_delta_e2000": 5.0 - len(calls),
        }

    monkeypatch.setattr(grade_qc, "assess_grade", fake)
    return calls


def test_a_look_that_always_clips_ends_in_needs_human(monkeypatch, look, tmp_path):
    calls = scripted(monkeypatch, [["clipped"], ["clipped"], ["clipped"]])
    out = grade_qc.grade_loop("src.png", look, out_dir=str(tmp_path / "loop"))
    assert out["status"] == "needs_human" and out["chosen"] is None and "manifest" not in out
    assert [a["strength"] for a in out["attempts"]] == [1.0, 0.8, 0.64]
    assert all(not a["acceptable"] for a in out["attempts"]) and len(calls) == 3
    assert (
        out["closest"]["strength"] == 1.0
    )  # same flag count: the stronger look is nearer the intent
    assert out["stopped"] == "3 attempts used" and "never" not in out["note"]


def test_the_first_clean_attempt_is_chosen_and_the_original_file_is_used_at_full_strength(
    monkeypatch, look, tmp_path
):
    calls = scripted(monkeypatch, [["clipped"], []])
    out = grade_qc.grade_loop("src.png", look, out_dir=str(tmp_path / "loop"))
    assert out["status"] == "accepted" and out["chosen"]["strength"] == 0.8
    assert calls[0]["lut_path"] == look  # strength 1.0 is the file as given
    assert calls[1]["lut_path"].endswith("look-att080.cube") and os.path.isfile(
        calls[1]["lut_path"]
    )
    assert out["manifest"]["lut_file"] == calls[1]["lut_path"]


def test_the_attenuated_copy_is_the_look_blended_toward_identity(monkeypatch, look, tmp_path):
    scripted(monkeypatch, [["clipped"], ["clipped"], []])
    out = grade_qc.grade_loop(
        "src.png", look, out_dir=str(tmp_path / "loop"), decay=0.5, floor=0.25
    )
    assert [a["strength"] for a in out["attempts"]] == [1.0, 0.5, 0.25]
    original = lut_files.read_cube(look)["values"]
    blended = lut_files.read_cube(out["attempts"][1]["lut_file"])["values"]
    size = 5
    for idx in (7, 33, 90):
        ident = ((idx % size) / 4, ((idx // size) % size) / 4, (idx // size**2) / 4)
        for c in range(3):
            assert blended[idx][c] == pytest.approx(
                ident[c] + 0.5 * (original[idx][c] - ident[c]), abs=2e-6
            )


def test_the_floor_stops_the_loop(monkeypatch, look, tmp_path):
    scripted(monkeypatch, [["flat"]] * 5)
    out = grade_qc.grade_loop(
        "s.png", look, max_tries=5, decay=0.6, floor=0.5, out_dir=str(tmp_path / "l")
    )
    assert [a["strength"] for a in out["attempts"]] == [1.0, 0.6, 0.5]
    assert out["status"] == "needs_human" and "floor" in out["stopped"]


def test_the_attempt_with_fewest_flags_is_the_closest(monkeypatch, look, tmp_path):
    scripted(monkeypatch, [["clipped", "flat"], ["clipped"], ["clipped", "milky"]])
    out = grade_qc.grade_loop("s.png", look, out_dir=str(tmp_path / "l"))
    assert out["status"] == "needs_human" and out["closest"]["strength"] == 0.8


def test_a_look_that_is_not_a_cube_cannot_be_backed_off_and_is_not_called_clean(
    monkeypatch, tmp_path
):
    f = tmp_path / "look.3dl"
    f.write_text("0 0 0\n")
    scripted(monkeypatch, [["clipped"]])
    out = grade_qc.grade_loop("s.png", str(f), out_dir=str(tmp_path / "l"))
    assert out["status"] == "needs_human" and len(out["attempts"]) == 1
    assert "cannot be attenuated" in out["stopped"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_tries": 0},
        {"max_tries": 11},
        {"decay": 1.0},
        {"decay": 0.0},
        {"floor": 0.0},
        {"floor": 1.5},
    ],
)
def test_loop_settings_are_validated(kwargs):
    with pytest.raises(InvalidAddress):
        grade_qc.grade_loop("s.png", "l.cube", **kwargs)


@needs_pixels
def test_the_loop_with_the_real_assessment_backs_a_clipping_look_off(frames, tmp_path):
    """A look that clips when full is attenuated until the assessment is clean, or reported."""
    strong = write_cube(
        tmp_path / "strong.cube", lambda r, g, b: tuple(min(1.0, 1.9 * c) for c in (r, g, b))
    )
    out = grade_qc.grade_loop(
        frames["source"], strong, max_tries=6, decay=0.7, floor=0.2, out_dir=str(tmp_path / "loop")
    )
    assert out["attempts"][0]["flags"] and not out["attempts"][0]["acceptable"]
    assert out["status"] == "accepted" and out["chosen"]["flags"] == []
    assert out["chosen"]["strength"] < 1.0 and out["chosen"]["acceptable"] is True


# --- applying the manifest (dry_run=False) ---------------------------------------------


def world(monkeypatch, tmp_path):
    from _l4_fakes import FakeItem, FakeProject, FakeTimeline, GState

    master = tmp_path / "LUT"
    master.mkdir()
    for mod in (lut_files,):
        monkeypatch.setattr(mod, "master_lut_dir", lambda: master)
    monkeypatch.setattr(lut_files, "_project_or_none", lambda: None)
    item = FakeItem("a", state=GState(("Node 1", "Node 2")))
    item.state.luts[0] = "old/previous.cube"
    tl = FakeTimeline([item])
    project = FakeProject(tl)
    monkeypatch.setattr(grade_qc, "_boilerplate", lambda: (None, project, None))
    return item, master


def test_dry_run_touches_nothing_and_an_accepted_manifest_applies_on_request(
    monkeypatch, look, tmp_path
):
    item, master = world(monkeypatch, tmp_path)
    scripted(monkeypatch, [[]])
    tool = unwrap("cutmaster_grade_loop")
    out = json.loads(tool("s.png", look, out_dir=str(tmp_path / "l")))
    assert out["dry_run"] is True and out["applied"] is None and out["status"] == "accepted"
    assert item.state.lut_calls == []

    scripted(monkeypatch, [[]])
    out = json.loads(tool("s.png", look, dry_run=False, node_index=2, out_dir=str(tmp_path / "l")))
    assert out["applied"]["verified"] is True and out["applied"]["node_index"] == 2
    assert (
        out["applied"]["set_lut_path"] == "MCP/look.cube" and out["applied"]["previous_lut"] == ""
    )
    assert item.state.luts == ["old/previous.cube", "MCP/look.cube"]
    assert (master / "MCP" / "look.cube").is_file()


def test_a_flagged_look_is_never_applied_even_with_dry_run_false(monkeypatch, look, tmp_path):
    item, _ = world(monkeypatch, tmp_path)
    scripted(monkeypatch, [["clipped"]] * 3)
    out = json.loads(
        unwrap("cutmaster_grade_loop")("s.png", look, dry_run=False, out_dir=str(tmp_path / "l"))
    )
    assert (
        out["status"] == "needs_human"
        and out["applied"] is None
        and "nothing applied" in out["apply_note"]
    )
    assert item.state.lut_calls == []


# ---------------------------------------------------------------------------
# Planners (pure)
# ---------------------------------------------------------------------------


def levels(black=(0.02, 0.02, 0.02), white=(0.92, 0.92, 0.92), clipped=0.0, crushed=0.0):
    return grade_qc.channel_levels(
        {
            c: {"black": black[i], "white": white[i], "clipped": clipped, "crushed": crushed}
            for i, c in enumerate("rgb")
        }
    )


def test_a_balanced_clip_gets_no_correction():
    plan = grade_qc.propose_balance(levels())
    assert plan["no_op"] is True and plan["operations"]["gain"] == {"r": 1.0, "g": 1.0, "b": 1.0}


def test_black_is_aligned_first_and_gain_comes_from_the_corrected_range():
    plan = grade_qc.propose_balance(levels(black=(0.05, 0.08, 0.14), white=(0.80, 0.82, 0.78)))
    ops = plan["operations"]
    assert ops["lift"] == {"r": -0.03, "g": -0.06, "b": -0.12}
    assert ops["gain"]["b"] == pytest.approx((0.92 - 0.02) / (0.78 - 0.12 - 0.02), abs=1e-4)
    assert "legal_limit" in ops and "untouched" in plan["midtones"]


def test_the_guardrail_refuses_what_a_pre_balance_may_not_do():
    for op in ("curves", "saturation", "qualifier", "midtone_neutralize", "vignette"):
        with pytest.raises(grade_qc.GuardrailViolation, match=op):
            grade_qc.validate_plan({"operations": {op: {}}})
    with pytest.raises(grade_qc.GuardrailViolation, match="unrecognized"):
        grade_qc.validate_plan({"operations": {"teleport": {}}})
    grade_qc.validate_plan({"operations": {"lift": {}, "gain": {}, "legal_limit": {}}})


def test_clipping_crushing_and_a_cast_are_flagged_not_fixed():
    problems = grade_qc.detect_problems(levels(black=(0.0, 0.0, 0.12), clipped=0.05, crushed=0.03))
    kinds = [(p["type"], p["channel"]) for p in problems]
    assert ("TECH", "r") in kinds and ("CREATIVE", "all") in kinds
    assert any("no grade recovers it" in p["description"] for p in problems)


def test_prebalance_groups_by_setup_picks_a_hero_and_lists_what_it_could_not_measure():
    clips = [
        {
            "name": "a1",
            "setup": "A001",
            "duration_seconds": 4.0,
            "levels": levels(black=(0.05,) * 3),
        },
        {
            "name": "a2",
            "setup": "A001",
            "duration_seconds": 9.0,
            "levels": levels(black=(0.06,) * 3),
        },
        {
            "name": "b1",
            "setup": "B002",
            "duration_seconds": 2.0,
            "levels": levels(white=(0.7,) * 3),
        },
        {"name": "dead", "setup": "B002", "error": "frame export failed: x"},
    ]
    out = grade_qc.plan_prebalance(clips)
    assert out["kind"] == "plan" and out["applied"] is False and out["setup_count"] == 2
    heroes = {p["clip"] for p in out["plans"] if p["is_hero"]}
    assert heroes == {"a2", "b1"}
    assert out["unanalyzed"] == [
        {"clip": "dead", "setup": "B002", "reason": "frame export failed: x"}
    ]
    assert out["planned_count"] == 3 and "NOT" not in out["note"] and "A PLAN" in out["note"]
    assert set(out["guardrails"]["allowed_operations"]) == {
        "lift",
        "gain",
        "gamma_master",
        "legal_limit",
    }
    for plan in out["plans"]:  # every plan passes the guardrail
        grade_qc.validate_plan(plan)


def test_prebalance_needs_clips():
    with pytest.raises(InvalidAddress):
        grade_qc.plan_prebalance([])


def test_reference_match_moves_end_points_and_shares_the_guardrail():
    ref = levels(black=(0.04, 0.04, 0.05), white=(0.90, 0.90, 0.88))
    tgt = levels(black=(0.10, 0.08, 0.12), white=(0.80, 0.82, 0.78))
    plan = grade_qc.propose_match(ref, tgt, reference_name="hero.png")
    lift, gain = plan["operations"]["lift"], plan["operations"]["gain"]
    assert lift == {"r": -0.06, "g": -0.04, "b": -0.07}
    for i, c in enumerate("rgb"):  # the end points land on the reference's
        black_out = ref[c]["black"] + (tgt[c]["black"] + lift[c] - ref[c]["black"]) * gain[c]
        white_out = ref[c]["black"] + (tgt[c]["white"] + lift[c] - ref[c]["black"]) * gain[c]
        assert black_out == pytest.approx(ref[c]["black"], abs=1e-4)
        assert white_out == pytest.approx(ref[c]["white"], abs=2e-4)
        slope, offset = plan["cdl_model"]["slope"][i], plan["cdl_model"]["offset"][i]
        assert tgt[c]["black"] * slope + offset == pytest.approx(ref[c]["black"], abs=2e-4)
        assert tgt[c]["white"] * slope + offset == pytest.approx(ref[c]["white"], abs=2e-4)
    assert "unverified" in plan["cdl_model"]["status"] and "END POINTS ONLY" in plan["scope"]
    assert plan["confidence"]["band"] == "medium"


def test_a_very_different_tonal_range_is_low_confidence():
    out = grade_qc.plan_reference_match(
        levels(),
        [{"name": "night", "levels": levels(black=(0.0,) * 3, white=(0.3,) * 3)}, {"name": "x"}],
        reference_name="ref",
    )
    assert out["low_confidence_clips"] == ["night"] and out["matched_count"] == 1
    assert out["unmatched"][0]["clip"] == "x" and out["applied"] is False
    assert "Low confidence" in out["note"]


def test_a_reference_match_cannot_permit_what_prebalance_forbids(monkeypatch):
    monkeypatch.setattr(
        grade_qc, "FORBIDDEN_OPERATIONS", {**grade_qc.FORBIDDEN_OPERATIONS, "gain": "test"}
    )
    with pytest.raises(grade_qc.GuardrailViolation):
        grade_qc.propose_match(levels(), levels())


# ---------------------------------------------------------------------------
# Planners over decoded frames, and the timeline route
# ---------------------------------------------------------------------------


@needs_pixels
def test_levels_measured_from_a_frame_match_a_hand_measurement(tmp_path):
    import numpy as np

    img = np.tile(np.linspace(0.1, 0.8, W)[None, :, None], (H, 1, 3))
    img[..., 0] += 0.05
    measured = image_qc.measure_levels(ppm(tmp_path / "f.ppm", img))
    lv = grade_qc.channel_levels(measured["percentiles"])
    assert lv["r"]["black"] == pytest.approx(0.15 + 0.005 * 0.7, abs=0.01)
    assert lv["g"]["white"] == pytest.approx(0.8 - 0.005 * 0.7, abs=0.01)
    assert lv["black_spread"] == pytest.approx(0.05, abs=0.005)


@needs_pixels
def test_plan_prebalance_from_files_measures_each_frame(tmp_path):
    import numpy as np

    ramp = np.tile(np.linspace(0.0, 1.0, W)[None, :, None], (H, 1, 3))
    lifted = np.clip(ramp * 0.7 + 0.15, 0, 1)
    cast = ramp.copy()
    cast[..., 2] = np.clip(cast[..., 2] * 0.7 + 0.12, 0, 1)
    # a missing file is a hard error (AddressNotFound), not a silent skip
    with pytest.raises(Exception, match="no file"):
        grade_qc.plan_prebalance_from_frames(
            [{"name": "gone", "image_path": str(tmp_path / "m.ppm")}]
        )
    out = grade_qc.plan_prebalance_from_frames(
        [
            {"name": "lifted", "image_path": ppm(tmp_path / "a.ppm", lifted), "setup": "A"},
            {"name": "cast", "image_path": ppm(tmp_path / "b.ppm", cast), "setup": "A"},
        ]
    )
    by_clip = {p["clip"]: p for p in out["plans"]}
    assert by_clip["lifted"]["operations"]["lift"]["r"] < -0.1  # black was at 0.15, target 0.02
    assert by_clip["cast"]["operations"]["lift"]["b"] < -0.08 and by_clip["cast"]["operations"][
        "lift"
    ]["r"] == pytest.approx(0.02, abs=0.01)
    assert out["applied"] is False


@needs_pixels
def test_plan_reference_match_reports_delta_e_before_and_after(tmp_path):
    import numpy as np

    ramp = np.tile(np.linspace(0.0, 1.0, W)[None, :, None], (H, 1, 3))
    reference = ppm(tmp_path / "ref.ppm", np.clip(ramp * 0.9 + 0.03, 0, 1))
    target = ppm(tmp_path / "t.ppm", np.clip(ramp * 0.4 + 0.1, 0, 1))
    out = grade_qc.plan_reference_match_from_frames(
        reference, [{"name": "t", "image_path": target}]
    )
    de = out["plans"][0]["delta_e2000_mean_colour"]
    assert de["before"] > 5.0 and de["after_predicted"] < de["before"] / 3
    assert out["plans"][0]["confidence"]["band"] == "low"  # 0.4 against 0.9 of range
    assert out["reference_levels"]["r"]["black"] == pytest.approx(0.03, abs=0.01)


@needs_pixels
def test_the_timeline_route_exports_one_frame_per_clip_and_cleans_up(monkeypatch, tmp_path):
    import numpy as np
    from _l4_fakes import FakeItem, FakeProject, FakeTimeline

    clips = []
    for i, (start, end) in enumerate([(100, 220), (220, 400)]):
        c = FakeItem(f"c{i}", name=f"clip {i}")
        c.start, c.end = start, end
        clips.append(c)
    title = FakeItem("t", kind="generator")
    title.start, title.end = 400, 440
    tl = FakeTimeline([*clips, title])
    project = FakeProject(tl)
    monkeypatch.setattr(grade_qc, "_boilerplate", lambda: (None, project, None))
    ramp = np.tile(np.linspace(0.0, 1.0, W)[None, :, None], (H, 1, 3))
    seen = {}

    @contextlib.contextmanager
    def fake_captured(frames, **kwargs):
        seen["frames"], seen["kwargs"] = list(frames), kwargs
        rows = [
            {
                "frame": f,
                "path": ppm(tmp_path / f"f{f}.ppm", np.clip(ramp * 0.7 + 0.1 * (k + 1), 0, 1)),
            }
            for k, f in enumerate(frames)
        ]
        yield rows
        seen["closed"] = True

    monkeypatch.setattr(grade_qc.media, "captured_frames", fake_captured)
    out = json.loads(unwrap("cutmaster_plan_prebalance")())
    assert seen["frames"] == [160, 310] and seen["kwargs"]["format"] == "png" and seen["closed"]
    assert [p["clip"] for p in out["plans"]] == ["clip 0", "clip 1"] and out["applied"] is False

    # a clip whose export failed is listed, not planned
    @contextlib.contextmanager
    def failing(frames, **kwargs):
        yield [{"frame": f, "error": "boom"} for f in frames]

    monkeypatch.setattr(grade_qc.media, "captured_frames", failing)
    out = json.loads(unwrap("cutmaster_plan_prebalance")())
    assert out["plans"] == [] and len(out["unanalyzed"]) == 2
    assert "boom" in out["unanalyzed"][0]["reason"]


# ---------------------------------------------------------------------------
# Surface
# ---------------------------------------------------------------------------


def test_classes_and_registration():
    expect = {
        "probe_grade": "read",
        "assess_grade": "read",
        "measure_frame": "read",
        "plan_prebalance": "read",
        "plan_reference_match": "read",
        "grade_loop": "write",
    }
    for name, cls in expect.items():
        assert classes.class_of(f"cutmaster_{name}") == cls
    for tool in (
        "cutmaster_assess_grade",
        "cutmaster_grade_loop",
        "cutmaster_measure_frame",
        "cutmaster_plan_prebalance",
        "cutmaster_plan_reference_match",
    ):
        assert callable(getattr(grade_qc, tool))
