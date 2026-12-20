# ruff: noqa: F811 - the matting tests' fixtures are imported by name and used as arguments
"""Rotomation slice 2: the 3D body fit (``cutmaster_track_body(model='sam-3d-body')``), offline.

No SAM 3D Body weights (they are gated) and no MHR assets: the 3D estimator is a fake that places a
box-built person at a known depth, so the maths (smoothing, ground plane, contacts, reprojection), the
OpenGL renderer, the pass writers and the job all run for real on synthetic data. The real model runs in
the last test, behind ``CUTMASTER_REAL_MODELS=1`` and only when its weights are in the cache.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tomllib
import zipfile
from pathlib import Path

import numpy as np
import pytest
from test_l7_matting import (  # noqa: F401 - fixtures used by name
    fake_sam,
    make_video,
    out_root,
    shot,
    wait_for,
)
from test_pose import (
    FakeModels,
    FakePose,
    FakeTracker,
    job_spec,
    needs_ffmpeg,
    out_dirs,  # noqa: F401
)

from cutmaster_ai.errors import AddressNotFound, InvalidAddress
from cutmaster_ai.utils import (
    body3d,
    bodyfit,
    bodypasses,
    bodyrender,
    jobs,
    machine,
    matte,
    model_fetch,
    model_register,
)
from cutmaster_ai.workflows import body_track, matting

ROOT = Path(__file__).resolve().parent.parent

needs_gl = pytest.mark.skipif(
    not bodyrender.available(), reason="needs moderngl and an OpenGL 3.3 context"
)


# ---------------------------------------------------------------------------
# A person built from boxes, in the model's camera system (metres, y down, feet at y = 0)
# ---------------------------------------------------------------------------


def _box(cx, cy, cz, sx, sy, sz, base):
    v = np.array(
        [[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], np.float32
    ) * np.array([sx, sy, sz], np.float32) / 2 + np.array([cx, cy, cz], np.float32)
    tris = [
        (0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
        (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3),
    ]  # fmt: skip
    return v, np.array(tris, np.int32) + base


def box_person(height=1.7):
    parts = [
        (-0.11, -0.45, 0, 0.16, 0.9, 0.16),  # left leg
        (0.11, -0.45, 0, 0.16, 0.9, 0.16),  # right leg
        (0, -1.15, 0, 0.42, 0.65, 0.22),  # torso
        (0, -1.6, 0, 0.2, 0.22, 0.2),  # head
        (-0.3, -1.15, 0, 0.1, 0.6, 0.1),  # arms
        (0.3, -1.15, 0, 0.1, 0.6, 0.1),
    ]
    verts, faces = [], []
    for p in parts:
        v, f = _box(*p, base=8 * len(parts[: len(verts)]))
        verts.append(v)
        faces.append(f)
    return np.concatenate(verts) * (height / 1.71), np.concatenate(faces)


FOCAL, DEPTH = 188.0, 4.0
IMG_W, IMG_H = 128, 96


class FakeBody3D:
    """Places a box person at depth 4 m inside each box it is given, with joints that project onto
    the places FakePose puts the 2D joints (so the reprojection error is zero)."""

    instances: list = []

    def __init__(self, device, hands=False, *, jitter=0.0, fail_every=0):
        self.device, self.hands, self.calls, self.closed = device, hands, 0, False
        self.jitter, self.fail_every = jitter, fail_every
        self.verts, self.faces = box_person()
        self.rng = np.random.default_rng(3)
        FakeBody3D.instances.append(self)

    def estimate(self, rgb, boxes):
        self.calls += 1
        h, w = rgb.shape[:2]
        out = []
        for x0, y0, x1, y1 in boxes:
            bw, bh = x1 - x0, y1 - y0
            z = DEPTH
            cam_t = np.array([((x0 + x1) / 2 - w / 2) * z / FOCAL, (y1 - h / 2) * z / FOCAL, z])
            kp2d = np.zeros((70, 2))
            for j in range(17):
                px = x0 + (j % 4 + 0.5) / 4 * bw
                py = y0 + (j // 4 + 0.5) / 5 * bh
                kp2d[bodyfit.COCO_FROM_MHR70[j]] = (px, py)
            for n, j in enumerate(range(15, 21)):  # the soles: along the box's bottom edge
                kp2d[j] = (x0 + (0.3 + 0.4 * (n % 2)) * bw, y1)
            kp2d[kp2d.sum(axis=1) == 0] = kp2d[0]
            # the joints sit where the 2D pose puts them, seen through this camera
            kp3d = np.stack(
                [
                    (kp2d[:, 0] - w / 2) * z / FOCAL - cam_t[0],
                    (kp2d[:, 1] - h / 2) * z / FOCAL - cam_t[1],
                    np.zeros(70),
                ],
                axis=1,
            )
            # a slow walk towards the camera, so the floor is a plane and not a line (a pixel or two
            # off the 2D pose, which the test tolerates)
            cam_t = cam_t + [0.004 * self.calls, 0.0, 0.012 * self.calls]
            noise = self.rng.normal(0, self.jitter, 3) if self.jitter else 0.0
            verts = self.verts + noise
            if self.fail_every and self.calls % self.fail_every == 0:
                verts = np.full_like(self.verts, np.nan)
            out.append(
                {
                    "verts": verts,
                    "cam_t": cam_t,
                    "focal": FOCAL,
                    "kp3d": kp3d,
                    "kp2d": kp2d,
                }
            )
        return out

    def close(self):
        self.closed = True


def _loader(**kw):
    def load(device, hands=False):
        return FakeBody3D(device, hands, **kw)

    return load


def spec3d(tmp_path, video, *, passes=("shadow", "double", "holdout"), light=None, **over):
    spec = job_spec(tmp_path, video, **over)
    spec["body3d"] = {
        "passes": list(passes),
        "light": bodypasses.parse_light(light),
        "hands": False,
        "load": over.get("body3d_load") or _loader(),
    }
    spec["overlay"] = body_track.pose_draw.parse_overlay("none")
    spec["track_base"] = 2
    return spec


# ---------------------------------------------------------------------------
# bodyfit: smoothing, failed frames, ground plane, contacts, reprojection
# ---------------------------------------------------------------------------


def _series(n=40, noise=0.0, seed=1, walk=0.03, nan_at=(), box_h=80.0, dz=0.0):
    rng = np.random.default_rng(seed)
    verts, _ = box_person()
    s = bodyfit.FitSeries()
    for i in range(n):
        t = np.array([-0.5 + walk * i, 0.89, DEPTH + dz * i]) + rng.normal(0, noise, 3)
        v = verts.copy()
        if i in nan_at:
            v[:] = np.nan
        kp3d = np.zeros((70, 3), np.float32)
        kp3d[:, 0] = np.linspace(-0.3, 0.3, 70)
        kp3d[list(bodyfit.FOOT_KEYPOINTS), 0] = [-0.1, -0.12, -0.1, 0.1, 0.12, 0.1, 0.1, 0.1][:8]
        kp2d = np.zeros((70, 2), np.float32) + [64, 48]
        s.add(i, v, t, FOCAL, kp3d, kp2d, [40, 10, 80, 90 if box_h == 80 else 10 + box_h])
    return s


def test_smoothing_lowers_the_jitter_and_keeps_every_frame_in_the_span():
    fit = bodyfit.smooth_fit(1, _series(noise=0.02, walk=0.0), 24.0)
    j = fit.metrics["jitter_mm_per_frame"]
    assert j["after"] < 0.6 * j["before"]
    assert fit.span == (0, 39) and fit.ok.all() and fit.failed == [] and len(fit.verts) == 40


def test_smoothing_does_not_lag_a_steady_walk():
    fit = bodyfit.smooth_fit(1, _series(noise=0.0), 24.0)
    walk = 0.03 * np.arange(40) - 0.5
    assert np.abs(fit.cam_t[5:-5, 0] - walk[5:-5]).max() < 0.01


def test_a_frame_that_is_not_a_person_is_failed_and_short_gaps_are_filled():
    fit = bodyfit.smooth_fit(1, _series(nan_at=(10, 11)), 24.0)
    assert fit.failed == []  # nothing is empty
    assert fit.ok.all() and fit.filled == [10, 11]  # a two-frame gap is bridged, and drawn
    assert fit.metrics["reasons"][10] == "not a number"


def test_a_long_gap_stays_empty():
    fit = bodyfit.smooth_fit(1, _series(nan_at=tuple(range(10, 20))), 24.0)
    assert not fit.ok[10:20].any() and fit.ok[:10].all() and fit.ok[20:].all()
    assert fit.failed == list(range(10, 20)) and fit.filled == []


def test_a_body_that_is_not_the_height_of_a_person_is_refused():
    v, _ = box_person(height=3.5)
    assert "tall" in bodyfit.plausible(v, [0, 0, 4])
    assert "behind" in bodyfit.plausible(box_person()[0], [0, 0, 0.1])
    assert bodyfit.plausible(box_person()[0], [0, 0, 4]) is None


def test_the_ground_plane_is_found_and_a_planted_walker_is_in_contact():
    # soles on y = 0.89 + 0 (feet at the box's y = 0), the camera 0.89 m above the floor
    fit = bodyfit.smooth_fit(1, _series(walk=0.01, dz=0.015), 24.0)
    ground = bodyfit.fit_ground(fit, 24.0, frame_size=(IMG_W, IMG_H))
    assert ground["source"] == "feet" and ground["tilt_deg"] < 2
    assert abs(ground["camera_height_m"] - 0.89) < 0.03
    assert fit.metrics["contact_share"] > 0.9 and abs(fit.snap).max() < 0.02


def test_an_airborne_frame_is_not_a_contact_and_keeps_its_own_height():
    s = _series(n=40, walk=0.01, dz=0.015)
    for i in range(18, 24):  # a jump: the whole body 0.3 m up
        s.cam_t[i] = s.cam_t[i] - [0, 0.3, 0]
    fit = bodyfit.smooth_fit(1, s, 24.0)
    bodyfit.fit_ground(fit, 24.0, frame_size=(IMG_W, IMG_H))
    assert not fit.contacts[19:23].any() and fit.contacts[:15].all()
    assert fit.metrics["contact_share"] < 0.9


def test_a_second_person_shares_the_first_ones_floor():
    a = bodyfit.smooth_fit(1, _series(walk=0.01, dz=0.015), 24.0)
    b = bodyfit.smooth_fit(2, _series(seed=2, walk=0.01, dz=0.015), 24.0)
    plane = bodyfit.fit_ground(a, 24.0, frame_size=(IMG_W, IMG_H))
    got = bodyfit.fit_ground(b, 24.0, plane=plane, frame_size=(IMG_W, IMG_H))
    assert got["source"] == "shared" and abs(got["d"] - plane["d"]) < 0.02


def test_reprojection_is_zero_when_the_fit_lands_on_the_2d_pose():
    s = _series()
    xy = np.tile(np.array(s.kp2d[0])[list(bodyfit.COCO_FROM_MHR70)], (40, 1, 1))
    fit = bodyfit.smooth_fit(1, s, 24.0, pose_xy=xy, pose_conf=np.ones((40, 17)), pose_span=(0, 39))
    assert fit.metrics["reprojection_px"] == 0.0


def test_a_fit_far_from_the_2d_pose_fails_its_frames():
    s = _series()
    xy = np.tile(np.array(s.kp2d[0])[list(bodyfit.COCO_FROM_MHR70)], (40, 1, 1)) + 60.0
    fit = bodyfit.smooth_fit(1, s, 24.0, pose_xy=xy, pose_conf=np.ones((40, 17)), pose_span=(0, 39))
    assert len(fit.failed) == 40 and not fit.ok.any()
    assert "from the 2D pose" in next(iter(fit.metrics["reasons"].values()))


def test_the_light_direction_follows_the_azimuth_convention():
    up = np.array([0.0, -1.0, 0.0])  # camera system: up is -y, forward +z, right +x
    behind = bodyfit.light_direction(up, 0, 45)  # a lamp on the camera side: light travels away
    assert behind[2] > 0.5 and abs(behind[0]) < 1e-6 and behind[1] > 0  # and down (+y)
    right = bodyfit.light_direction(up, 90, 45)  # a lamp on the right: light travels left
    assert right[0] < -0.5
    toward = bodyfit.light_direction(up, 180, 45)  # a lamp behind the subject: towards the camera
    assert toward[2] < -0.5
    overhead = bodyfit.light_direction(up, 0, 90)
    assert overhead[1] > 0.99


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def test_passes_and_light_are_parsed_and_refused_with_the_choices():
    assert bodypasses.parse_passes(None) == ["shadow", "double", "holdout"]
    assert bodypasses.parse_passes(["holdout", "double"]) == ["double", "holdout"]
    assert bodypasses.parse_passes("shadow,double") == ["shadow", "double"]
    with pytest.raises(InvalidAddress, match="normals"):
        bodypasses.parse_passes(["normals"])
    assert bodypasses.parse_light(None) == bodypasses.DEFAULT_LIGHT
    assert bodypasses.parse_light({"azimuth": 120})["elevation"] == 50.0
    for bad in ({"azimuth": "x"}, {"elevation": 2}, {"sun": 1}, "high", {"opacity": 2}):
        with pytest.raises(InvalidAddress):
            bodypasses.parse_light(bad)


# ---------------------------------------------------------------------------
# The renderer
# ---------------------------------------------------------------------------


@needs_gl
def test_the_double_lands_where_the_pinhole_camera_puts_the_body():
    verts, faces = box_person()
    r = bodyrender.BodyRenderer(IMG_W * 4, IMG_H * 4, faces)
    try:
        t = np.array([0.0, 0.89, DEPTH])
        rgba, sil = r.double(verts + t, FOCAL * 4)
        ys, xs = np.nonzero(sil > 128)
        assert abs(ys.min() - (IMG_H * 4 / 2 + (0.89 - 1.71) * FOCAL * 4 / DEPTH)) < 6  # head top
        assert abs(ys.max() - (IMG_H * 4 / 2 + 0.89 * FOCAL * 4 / DEPTH)) < 6  # soles
        assert abs((xs.min() + xs.max()) / 2 - IMG_W * 4 / 2) < 6
        assert rgba[..., 3].max() == 255 and rgba[sil == 0][:, :3].max() == 0
        inside = rgba[sil == 255][:, :3]
        assert 20 < inside.mean() < 235  # shaded grey, not black or blown out
        assert np.array_equal(sil, r.silhouette(verts + t, FOCAL * 4)) or abs(
            int(sil.astype(int).sum()) - int(r.silhouette(verts + t, FOCAL * 4).astype(int).sum())
        ) < 0.02 * int(sil.astype(int).sum())
    finally:
        r.close()


@needs_gl
def test_the_shadow_lies_on_the_floor_touches_the_feet_and_follows_the_light():
    verts, faces = box_person()
    t = np.array([0.0, 0.89, DEPTH])
    up, d = np.array([0.0, -1.0, 0.0]), -0.89
    r = bodyrender.BodyRenderer(IMG_W * 4, IMG_H * 4, faces)
    try:
        f = FOCAL * 4
        left = r.shadow(verts + t, f, up, d, bodyfit.light_direction(up, 90, 40))
        right = r.shadow(verts + t, f, up, d, bodyfit.light_direction(up, 270, 40))
        sole_y = IMG_H * 4 / 2 + 0.89 * f / DEPTH
        for sh in (left, right):
            ys, _xs = np.nonzero(sh > 8)
            assert ys.size and ys.max() >= sole_y - 6  # at the feet
            assert ys.min() > sole_y - 0.5 * f / DEPTH * 1.7  # never up on the body
        cx = IMG_W * 4 / 2
        assert np.nonzero(left > 8)[1].mean() < cx < np.nonzero(right > 8)[1].mean()
        assert left.max() <= 0.62 * 255
        overhead = r.shadow(verts + t, f, up, d, bodyfit.light_direction(up, 0, 90))
        spread = np.nonzero(overhead > 8)
        assert (spread[0].max() - spread[0].min()) < 0.25 * IMG_H * 4  # under the feet
        below = r.shadow(verts + t, f, up, d, np.array([0.0, -0.5, 0.8]))  # a lamp under the floor
        assert below.max() == 0
    finally:
        r.close()


@needs_gl
def test_a_wide_light_softens_the_edge_with_height():
    verts, faces = box_person()
    t = np.array([0.0, 0.89, DEPTH])
    up, d = np.array([0.0, -1.0, 0.0]), -0.89
    r = bodyrender.BodyRenderer(IMG_W * 4, IMG_H * 4, faces)
    try:
        sh = r.shadow(verts + t, FOCAL * 4, up, d, bodyfit.light_direction(up, 90, 25), radius=0.15)
        partial = ((sh > 10) & (sh < 0.5 * sh.max())).sum()
        assert partial > 200  # a penumbra, not a hard silhouette
    finally:
        r.close()


# ---------------------------------------------------------------------------
# The job, with a scripted 3D estimator and the real renderer and writers
# ---------------------------------------------------------------------------


@pytest.fixture
def fakes3d(out_dirs):
    FakeBody3D.instances = []
    yield


@needs_ffmpeg
@needs_gl
def test_the_job_fits_grounds_renders_three_passes_and_a_sheet(tmp_path, fakes3d):
    video = make_video(tmp_path / "plate.mp4", frames=10)
    res = body_track._track_job(spec3d(tmp_path, video))
    b = res["body3d"]
    assert b["model"] == "sam-3d-body" and b["licence"] == "SAM License"
    assert b["rig_licence"].startswith("SAM License (as shipped in facebook/sam-3d-body-vith)")
    assert "MHR upstream is Apache-2.0" in b["rig_licence"] and "SAM License" in res["licence_note"]
    assert res["licence"]["body3d"] == "SAM License"
    q = b["quality"]
    assert q["reprojection_px"] < 5 and q["fitted_frames"] == 10 and q["failed_frames"] == 0
    assert q["contact_share"] > 0.9
    assert set(q["jitter_mm_per_frame"]) == {"before", "after", "unit"}
    assert b["camera"]["mode"] == "static" and b["ground"]["source"] == "feet"
    assert b["light"] == {"azimuth": 30.0, "elevation": 50.0, "opacity": 0.6}
    assert list(b["passes"]) == ["shadow", "double", "holdout"]
    for n, name in enumerate(b["passes"]):
        p = b["passes"][name]
        assert p["frames"] == 10 and p["alpha"] and p["readback"]["verified"]
        assert p["place_with"]["tool"] == "cutmaster_place_matte"
        assert p["place_with"]["track_index"] == 2 + n  # one track each, above the source
        assert Path(p["path"]).is_file() and p["path"].endswith(f"-body3d-{name}.mov")
    sheet = b["contact_sheet"]
    assert Path(sheet["path"]).is_file() and sheet["cells"][0]["tracks"] == [1]
    fit = json.loads(Path(b["tracks"][0]["fit_json"]).read_text())
    assert fit["kind"] == "cutmaster-body-fit" and fit["licence"] == "SAM License"
    with np.load(Path(b["tracks"][0]["fit_json"]).parent / fit["arrays"]) as z:
        assert (
            z["verts"].dtype == np.float16
            and z["verts"].shape[0] == 10
            and z["faces"].shape[1] == 3
        )
    assert res["seconds"]["fit_3d"] is not None and "body3d.contact_sheet" in res["next"]
    # the 2D files are still written beside it
    assert res["tracks"][0]["pose_json"] and res["overlay"] is None


@needs_ffmpeg
@needs_gl
def test_the_rendered_passes_show_the_body_the_shadow_and_the_holdout(tmp_path, fakes3d):
    from test_l7_matting import decode_gray

    video = make_video(tmp_path / "plate.mp4", frames=6)
    res = body_track._track_job(spec3d(tmp_path, video))
    hold = res["body3d"]["passes"]["holdout"]["path"]
    alpha = decode_gray(hold, "alpha")
    assert alpha.shape == (6, IMG_H, IMG_W)
    assert 0.02 < (alpha[0] > 128).mean() < 0.3  # a person-sized blob, not the whole frame
    assert alpha[0, 0, 0] == 0
    shadow = decode_gray(res["body3d"]["passes"]["shadow"]["path"], "alpha")
    assert 0 < (shadow[0] > 8).mean() < 0.1 and shadow[0].max() <= 0.62 * 255 + 2
    double = decode_gray(res["body3d"]["passes"]["double"]["path"], "alpha")
    assert abs((double[0] > 128).mean() - (alpha[0] > 128).mean()) < 0.01  # same silhouette


@needs_ffmpeg
@needs_gl
def test_a_frame_without_a_usable_fit_is_reported_and_left_empty(tmp_path, fakes3d):
    video = make_video(tmp_path / "plate.mp4", frames=12)
    res = body_track._track_job(
        spec3d(
            tmp_path,
            video,
            passes=("holdout",),
            body3d_load=_loader(fail_every=4),
        )
    )
    b = res["body3d"]
    row = b["tracks"][0]
    # frames 3 and 7 have a frame either side: bridged and drawn. Frame 11 is the last one: empty.
    assert row["failed_frames"] == [11] and row["bridged_frames"] == [3, 7]
    assert b["quality"]["failed_frames"] == 1 and b["quality"]["bridged_frames"] == 2
    assert any(
        "no usable 3D fit on 1 frame(s) [11]: nothing is drawn there" in w for w in res["warnings"]
    )
    assert any(
        "no usable 3D fit on 2 frame(s) [3, 7]" in w and "bridged" in w and "is drawn there" in w
        for w in res["warnings"]
    )
    assert "filled_frames" not in row


@needs_ffmpeg
@needs_gl
def test_feet_out_of_frame_says_the_floor_is_a_guess(tmp_path, fakes3d):
    class FeetOut(FakeBody3D):
        def estimate(self, rgb, boxes):
            out = super().estimate(rgb, boxes)
            for o in out:
                o["kp3d"][15:21, 1] += 3.0  # the soles are 3 m lower: below the picture
            return out

    video = make_video(tmp_path / "plate.mp4", frames=8)
    res = body_track._track_job(
        spec3d(
            tmp_path,
            video,
            passes=("holdout",),
            body3d_load=lambda d, hands=False: FeetOut(d, hands),
        )
    )
    assert any("feet are out of frame" in w for w in res["warnings"])


@needs_ffmpeg
@needs_gl
def test_the_job_closes_the_3d_model_and_holds_the_lock(tmp_path, fakes3d):
    video = make_video(tmp_path / "plate.mp4", frames=6)
    body_track._track_job(spec3d(tmp_path, video, passes=("holdout",)))
    assert FakeBody3D.instances and all(i.closed for i in FakeBody3D.instances)


@needs_ffmpeg
@needs_gl
def test_a_failing_gpu_load_retries_on_the_cpu_and_says_so(tmp_path, fakes3d):
    calls = []

    def load(device, hands=False):
        calls.append(device)
        if device != "cpu":
            raise RuntimeError("MPS backend out of memory")
        return FakeBody3D(device, hands)

    video = make_video(tmp_path / "plate.mp4", frames=6)
    spec = spec3d(tmp_path, video, passes=("holdout",), body3d_load=load, device="mps")
    res = body_track._track_job(spec)
    assert calls[:2] == ["mps", "cpu"]
    assert any("SAM 3D Body failed on mps" in w for w in res["warnings"])
    assert res["body3d"]["quality"]["fitted_frames"] == 6


# ---------------------------------------------------------------------------
# The tool surface: arguments, preflight, the start response
# ---------------------------------------------------------------------------


def test_3d_arguments_are_refused_for_the_2d_model(monkeypatch):
    for bad in ({"passes": ["double"]}, {"light": {"azimuth": 10}}, {"hands": True}):
        with pytest.raises(InvalidAddress, match="belong to the 3D fit"):
            body_track.track_body(source="item", **bad)


def test_bad_3d_arguments_are_refused_before_resolve_is_read(monkeypatch):
    class Boom(AssertionError):
        pass

    def no_resolve(*a, **k):
        raise Boom("Resolve was read")

    monkeypatch.setattr(body_track, "_source_range", no_resolve)
    extras = {"body3d_load": _loader()}
    with pytest.raises(InvalidAddress, match="unknown pass"):
        body_track.track_body(
            source="item", model="sam-3d-body", passes=["mesh"], _job_extras=extras
        )
    with pytest.raises(InvalidAddress, match="light.elevation"):
        body_track.track_body(
            source="item", model="sam-3d-body", light={"elevation": 1}, _job_extras=extras
        )


def test_missing_3d_files_name_the_fetch_commands_and_the_gate(monkeypatch):
    monkeypatch.setattr(body_track.pose, "pose_status", lambda: {"available": True, "missing": []})
    monkeypatch.setattr(body_track, "_pose_cached", lambda m: True)
    monkeypatch.setattr(body_track.reframe, "models_ready", lambda d: [])
    monkeypatch.setattr(body_track.reframe, "pick_device", lambda d="auto": "cpu")
    monkeypatch.setattr(body3d, "body3d_status", lambda: {"available": True, "missing": []})
    monkeypatch.setattr(body3d, "code_archive", lambda: None)
    monkeypatch.setattr(body3d, "weights_files", lambda: None)
    monkeypatch.setattr(body_track, "_source_range", lambda *a: ({}, 0, 4, 5, "01:00:00:00"))
    with pytest.raises(body3d.Body3DGated) as err:
        body_track.track_body(source="item", model="sam-3d-body")
    text = str(err.value)
    assert "cutmaster-ai models fetch sam-3d-body-code" in text
    assert "cutmaster-ai models fetch sam-3d-body" in text
    assert "accept Meta's terms" in text and "never downloads" in text
    assert "hf_" not in text


def test_a_missing_3d_extra_names_what_is_missing(monkeypatch):
    monkeypatch.setattr(
        body3d, "body3d_status", lambda: {"available": False, "missing": ["moderngl"]}
    )
    with pytest.raises(body3d.Body3DUnavailable, match="moderngl"):
        body3d.preflight()


@needs_ffmpeg
@needs_gl
def test_track_body_starts_a_3d_job_with_the_places_the_passes_go(
    shot, tmp_path, monkeypatch, fakes3d
):
    extras = {
        "load_models": lambda d, dev: FakeModels(),
        "load_pose": FakePose,
        "find_cuts": lambda p, a, b: [],
        "body3d_load": _loader(),
    }
    started = body_track.track_body(
        source="item-plate",
        model="sam-3d-body",
        passes=["double", "shadow"],
        light={"azimuth": 100, "elevation": 35},
        device="cpu",
        _job_extras=extras,
    )
    assert started["model"] == "vitpose-base"  # the 2D model that finds the people
    b = started["body3d"]
    assert b["passes"] == ["shadow", "double"] and b["light"]["azimuth"] == 100.0
    assert b["camera"] == "static" and b["max_frames"] == 300
    assert started["licence"]["body3d"] == "SAM License" and started["overlay"] == "none"
    assert started["estimate_s"] > 0
    done = wait_for(started["job_id"])
    assert done["state"] == "done", done.get("error")
    passes = done["result"]["body3d"]["passes"]
    assert list(passes) == ["shadow", "double"]
    assert passes["shadow"]["place_with"]["source"] == started["source"]["id"]
    jobs.clear_jobs()


def test_a_3d_range_over_the_cap_is_refused(shot, monkeypatch):
    monkeypatch.setattr(body_track, "MAX_FRAMES_3D", 5)
    extras = {
        "load_models": lambda d, dev: FakeModels(),
        "load_pose": FakePose,
        "find_cuts": lambda p, a, b: [],
        "body3d_load": _loader(),
    }
    with pytest.raises(InvalidAddress, match="over the 5 one 3D run takes"):
        body_track.track_body(
            source="item-plate", model="sam-3d-body", device="cpu", _job_extras=extras
        )


# ---------------------------------------------------------------------------
# Register, fetch and the code archive
# ---------------------------------------------------------------------------


def test_the_register_rows_are_a_gated_choice_and_never_a_default():
    row = model_register.get_model("sam-3d-body")
    assert row.gated and row.choice_only and row.licence == "SAM License"
    assert row.commercial_use and row.repo == "facebook/sam-3d-body-vith"
    assert row.revision and len(row.revision) == 40 and row.extra == "body3d"
    assert "assets/mhr_model.pt" in row.required_files and "model.ckpt" in row.required_files
    code = model_register.get_model("sam-3d-body-code")
    assert code.url.startswith("https://github.com/facebookresearch/sam-3d-body/archive/")
    assert code.url.endswith(f"{body3d.CODE_COMMIT}.zip") and len(code.sha256) == 64
    assert {m.id for m in model_register.feature_models("body3d")} == {
        "sam-3d-body",
        "sam-3d-body-code",
    }
    assert "body3d" in model_register.NO_LOCAL_DEFAULT
    assert (
        model_register.get_model("sam-3d-body-dinov3") is None
    )  # torch.hub at run time: not offered
    assert {r.id for r in model_fetch.fetchable()} >= {"sam-3d-body", "sam-3d-body-code"}


def _pinned_source():
    """A stand-in for the pinned file: every line the device patches rewrite, as Meta wrote it."""
    lines = []
    for _rel, old, _new, count in body3d.PATCHES:
        lines += [old] * count
    return "\n".join(lines) + "\n"


def test_the_code_archive_unpacks_the_package_only_patches_the_cuda_calls_and_refuses_bad_members(
    tmp_path,
):
    root = f"sam-3d-body-{body3d.CODE_COMMIT}"
    rel = body3d.PATCHES[0][0]
    good = tmp_path / "good.zip"
    with zipfile.ZipFile(good, "w") as zf:
        zf.writestr(f"{root}/sam_3d_body/__init__.py", "")
        zf.writestr(f"{root}/{rel}", _pinned_source())
        zf.writestr(f"{root}/LICENSE", "SAM License")
        zf.writestr(f"{root}/demo.py", "import tools")
        zf.writestr(f"{root}/tools/build_sam.py", "x = 1")
        zf.writestr(f"{root}/notebook/utils.py", "x = 1")
    dest = tmp_path / "out"
    got = body3d.unpack_code(good, dest)
    text = (got / rel).read_text()
    assert ".cuda()" not in text and '"cuda"' not in text and "# Modified by CutMaster AI" in text
    assert text.count("joint_rotations.device") == 4 and (dest / ".complete").is_file()
    # nothing but the package and the licence is on the import path
    assert sorted(p.name for p in got.iterdir()) == ["LICENSE", "sam_3d_body"]
    assert body3d.unpack_code(good, dest) == got  # idempotent: not patched twice
    assert (got / rel).read_text() == text
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("../escape.py", "x = 1")
    with pytest.raises(body3d.Body3DUnavailable, match="unsafe member"):
        body3d.unpack_code(bad, tmp_path / "out2")
    assert not (tmp_path / "escape.py").exists()


def test_a_source_file_that_is_not_the_pinned_one_is_refused(tmp_path):
    root = f"sam-3d-body-{body3d.CODE_COMMIT}"
    rel = body3d.PATCHES[0][0]
    zpath = tmp_path / "changed.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr(f"{root}/sam_3d_body/__init__.py", "")
        zf.writestr(f"{root}/{rel}", "def other(): pass\n")
    with pytest.raises(body3d.Body3DUnavailable, match="not the pinned commit's file"):
        body3d.unpack_code(zpath, tmp_path / "out")


def test_error_texts_never_carry_a_token():
    assert "hf_" not in body3d.scrub("401 for hf_abcdefghijklmnop on the repo").replace(
        "hf_***", ""
    )


def test_the_module_never_downloads_or_loads_unsafely():
    src = Path(body3d.__file__).read_text()
    code = "".join(
        line for line in src.splitlines(True) if not line.lstrip().startswith(("*", "``"))
    )
    assert "weights_only=True" in src and "trust_remote_code=" not in code
    assert "snapshot_download" not in src and "urlopen" not in src and "hf_hub_download" not in src
    for module in (bodyfit, bodyrender, bodypasses):
        text = Path(module.__file__).read_text()
        assert "import torch" not in text and "urlopen" not in text


# ---------------------------------------------------------------------------
# The real model (gated weights): only with CUTMASTER_REAL_MODELS=1 and the files in the cache
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    os.environ.get("CUTMASTER_REAL_MODELS") != "1",
    reason="CUTMASTER_REAL_MODELS=1 runs real models",
)
def test_real_sam_3d_body_fits_a_synthetic_frame(tmp_path):
    if body3d.weights_files() is None or body3d.code_archive() is None:
        pytest.skip(
            "SAM 3D Body is gated and not fetched: cutmaster-ai models fetch sam-3d-body; cutmaster-ai models fetch sam-3d-body-code"
        )
    est = body3d.Body3DEstimator("cpu")
    try:
        rgb = np.full((480, 360, 3), 128, np.uint8)
        got = est.estimate(rgb, [[60, 40, 300, 460]])
    finally:
        est.close()
    assert len(got) == 1 and got[0]["verts"].shape[1] == 3 and got[0]["kp3d"].shape == (70, 3)
    assert got[0]["cam_t"][2] > 0 and shutil.which("ffmpeg") is not None
    assert FakeTracker is not None


def test_a_second_person_standing_off_the_shared_floor_gets_their_own_floor_height():
    a = bodyfit.smooth_fit(1, _series(walk=0.01, dz=0.015), 24.0)
    deeper = _series(seed=2, walk=0.01, dz=0.015)
    deeper.cam_t = [
        t + np.array([0.0, 0.25, 0.0]) for t in deeper.cam_t
    ]  # the model put them 25 cm low
    b = bodyfit.smooth_fit(2, deeper, 24.0)
    plane = bodyfit.fit_ground(a, 24.0, frame_size=(IMG_W, IMG_H))
    got = bodyfit.fit_ground(b, 24.0, plane=plane, frame_size=(IMG_W, IMG_H))
    assert abs(got["offset_m"] + 0.25) < 0.02 and got["normal"] == plane["normal"]
    assert b.metrics["contact_share"] > 0.9  # in contact with their own floor


def test_metas_prints_never_reach_stdout(capsys):
    with body3d._quiet_stdout():
        print("No Flash Attention!")
    out = capsys.readouterr()
    assert out.out == "" and "No Flash Attention!" in out.err


# ---------------------------------------------------------------------------
# Review fixes
# ---------------------------------------------------------------------------


def test_every_module_the_run_imports_is_in_the_extra_and_the_install_check():
    assert "braceexpand" in body3d._REQUIRED_MODULES  # Meta's data/utils/io.py imports it
    assert set(body3d._REQUIRED_MODULES) <= set(machine.EXTRA_MODULES["body3d"])
    with open(ROOT / "pyproject.toml", "rb") as fh:
        listed = tomllib.load(fh)["project"]["optional-dependencies"]["body3d"]
    assert any(line.startswith("braceexpand") for line in listed)


def test_the_rig_licence_is_the_one_the_loaded_file_ships_under():
    assert body3d.MHR_LICENCE.startswith("SAM License (as shipped in facebook/sam-3d-body-vith)")
    assert "MHR upstream is Apache-2.0" in body3d.MHR_LICENCE
    assert "TorchScript" in body3d.LICENCE_NOTE and "SAM License" in body3d.LICENCE_NOTE


def test_the_rig_always_loads_as_torchscript(monkeypatch):
    monkeypatch.delenv("MOMENTUM_ENABLED", raising=False)
    body3d.prepare_environment()
    assert os.environ["MOMENTUM_ENABLED"] == "0"  # any value switches Meta's pymomentum route off
    monkeypatch.setenv("MOMENTUM_ENABLED", "1")
    body3d.prepare_environment()
    assert os.environ["MOMENTUM_ENABLED"] == "1"  # the user's own setting is kept


def test_a_checkpoint_missing_more_than_the_rig_is_refused():
    model = [
        "backbone.encoder.w",
        "decoder.layers.0.w",
        "head_pose.mhr.character_torch.mesh.faces",
        "head_pose_hand.mhr.blend.shape_vectors",
        "head_pose.hand_pose_comps_ori",
    ]
    assert body3d.check_missing_keys(model, ["backbone.encoder.w", "decoder.layers.0.w"]) == []
    assert body3d.check_missing_keys(model, ["backbone.encoder.w"]) == ["decoder.layers.0.w"]


def test_the_speed_row_says_per_person_per_frame():
    assert model_register.get_model("sam-3d-body").speed["mps"].unit == "s/person-frame"


# -- shots, floors ------------------------------------------------------------


def test_each_shot_gets_its_own_floor_and_shares_it_only_inside_the_shot():
    a = bodyfit.smooth_fit(1, _series(walk=0.01, dz=0.015), 24.0)
    lower = _series(
        seed=2, walk=0.01, dz=0.015
    )  # after a cut the camera sits higher: the floor is further down
    lower.cam_t = [t + np.array([0.0, 0.4, 0.0]) for t in lower.cam_t]
    b = bodyfit.smooth_fit(2, lower, 24.0)
    c = bodyfit.smooth_fit(3, _series(seed=3, walk=0.01, dz=0.015), 24.0)
    size = (IMG_W, IMG_H)
    best = body_track._ground_by_shot([a, b, c], [0, 1, 0], 24.0, size)
    assert best[0] in (a, c) and best[1] is b
    assert b.ground["source"] == "feet" and abs(b.ground["camera_height_m"] - 1.29) < 0.04
    assert abs(a.ground["camera_height_m"] - 0.89) < 0.04
    other = c if best[0] is a else a
    assert other.ground["source"] == "shared"  # the same shot shares; the other shot did not


# -- a GPU failure retries on the CPU, through the real class -----------------------


class FakeModel:
    def __init__(self):
        self.moved = []

    def to(self, device):
        self.moved.append(device)
        return self


def _estimator_without_meta(monkeypatch, tmp_path, build):
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(body3d, "preflight", lambda: None)
    monkeypatch.setattr(
        body3d, "weights_files", lambda: {"checkpoint": "c", "config": "c", "mhr": "m"}
    )
    monkeypatch.setattr(body3d, "unpack_code", lambda *a, **k: tmp_path)
    monkeypatch.setattr(body3d.Body3DEstimator, "_build", build)


def test_a_model_that_will_not_build_on_the_gpu_is_retried_on_the_cpu(monkeypatch, tmp_path):
    seen = []

    def build(self, files):
        seen.append(self.device)
        if self.device != "cpu":
            raise RuntimeError("MPS backend out of memory")
        self.model, self.faces = FakeModel(), np.zeros((1, 3), np.int64)

    _estimator_without_meta(monkeypatch, tmp_path, build)
    with pytest.raises(body3d.Body3DDeviceError, match="could not load SAM 3D Body on mps"):
        body3d.Body3DEstimator("mps")
    notes: list[str] = []
    est = body_track._load_body3d({"body3d": {"hands": False}}, "mps", notes)
    assert est.device == "cpu" and seen[-2:] == ["mps", "cpu"]
    assert len(notes) == 1 and "mps" in notes[0] and "ran on cpu" in notes[0]
    # on the CPU a failure is a plain "unavailable", not a device error to retry
    seen.clear()

    def broken(self, files):
        raise RuntimeError("bad weights")

    monkeypatch.setattr(body3d.Body3DEstimator, "_build", broken)
    with pytest.raises(body3d.Body3DUnavailable) as err:
        body_track._load_body3d({"body3d": {"hands": False}}, "cpu", [])
    assert not isinstance(err.value, body3d.Body3DDeviceError)


def test_a_forward_that_fails_on_the_gpu_moves_the_model_to_the_cpu_and_says_so(
    monkeypatch, tmp_path
):
    def build(self, files):
        self.model, self.faces = FakeModel(), np.zeros((1, 3), np.int64)

    _estimator_without_meta(monkeypatch, tmp_path, build)
    calls = []

    def infer(self, rgb, boxes):
        calls.append(self.device)
        if self.device == "mps":
            raise RuntimeError("operator not implemented for mps")
        return [{"ok": True}]

    monkeypatch.setattr(body3d.Body3DEstimator, "_infer", infer)
    est = body3d.Body3DEstimator("mps")
    got = est.estimate(np.zeros((8, 8, 3), np.uint8), [[0, 0, 4, 4]])
    assert got == [{"ok": True}] and calls == ["mps", "cpu"]
    assert est.device == "cpu" and est.model.moved == ["cpu"]
    assert "failed on mps" in est.notes[0] and "ran on cpu" in est.notes[0]
    monkeypatch.setattr(
        body3d.Body3DEstimator,
        "_infer",
        lambda self, rgb, boxes: (_ for _ in ()).throw(RuntimeError("x")),
    )
    with pytest.raises(RuntimeError):  # already on the CPU: nowhere left to retry
        est.estimate(np.zeros((8, 8, 3), np.uint8), [[0, 0, 4, 4]])


@needs_ffmpeg
@needs_gl
def test_a_move_to_the_cpu_during_the_run_reaches_the_jobs_warnings(tmp_path, fakes3d):
    class Moved(FakeBody3D):
        notes = ["SAM 3D Body failed on mps (RuntimeError: x); ran on cpu"]

    video = make_video(tmp_path / "plate.mp4", frames=6)
    res = body_track._track_job(
        spec3d(
            tmp_path,
            video,
            passes=("holdout",),
            body3d_load=lambda d, hands=False: Moved(d, hands),
        )
    )
    assert any("ran on cpu" in w for w in res["warnings"])


# -- reprojection measures what is drawn -------------------------------------------------


def _consistent_series(n=12, shift_x=0.0):
    """Joints whose raw 2D output is the 2D pose, and whose 3D positions (shifted ``shift_x`` m) project
    onto the pose through FOCAL and the frame centre when ``shift_x`` is 0."""
    verts, _ = box_person()
    cam_t = np.array([-0.3, 0.5, DEPTH])
    pose = np.array([(40 + (j % 4) * 12.0, 20 + (j // 4) * 12.0) for j in range(17)])
    kp2d = np.zeros((70, 2), np.float32) + [64, 48]
    kp3d = np.zeros((70, 3), np.float32)
    for j, m in enumerate(bodyfit.COCO_FROM_MHR70):
        kp2d[m] = pose[j]
        kp3d[m] = [
            (pose[j][0] - IMG_W / 2) * DEPTH / FOCAL - cam_t[0] + shift_x,
            (pose[j][1] - IMG_H / 2) * DEPTH / FOCAL - cam_t[1],
            0.0,
        ]
    s = bodyfit.FitSeries()
    for i in range(n):
        s.add(i, verts, cam_t, FOCAL, kp3d, kp2d, [40, 10, 80, 90])
    return s, np.tile(pose, (n, 1, 1))


def test_reprojection_is_the_drawn_joints_against_the_pose_not_the_models_raw_2d():
    series, pose_xy = _consistent_series()
    args = dict(pose_xy=pose_xy, pose_conf=np.ones((12, 17)), pose_span=(0, 11))
    exact = bodyfit.smooth_fit(1, series, 24.0, frame_size=(IMG_W, IMG_H), **args)
    assert exact.metrics["reprojection_px"] < 0.1
    # the same raw output, but the 3D joints sit 0.25 m to the side: 188 * 0.25 / 4 = 11.75 px off
    off_series, _ = _consistent_series(shift_x=0.25)
    off = bodyfit.smooth_fit(1, off_series, 24.0, frame_size=(IMG_W, IMG_H), **args)
    assert abs(off.metrics["reprojection_px"] - 11.75) < 0.5
    # without the picture's size it can only judge the raw 2D output, which says nothing is wrong
    raw = bodyfit.smooth_fit(1, off_series, 24.0, **args)
    assert raw.metrics["reprojection_px"] < 0.1


def test_filled_frames_are_analysed_frames_that_failed_not_the_ones_between_analysed_frames():
    full = _series(n=20, nan_at=(6,))
    thinned = bodyfit.FitSeries()
    for i in range(0, 20, 2):  # analysis_fps at half the source rate
        thinned.add(
            full.frames[i], full.verts[i], full.cam_t[i], full.focal[i],
            full.kp3d[i], full.kp2d[i], full.boxes[i],
        )  # fmt: skip
    fit = bodyfit.smooth_fit(1, thinned, 24.0, step=2)
    assert fit.failed == [] and fit.filled == [6]  # the in-between odd frames are not "filled"
    assert fit.ok.all()


# -- no floor, a failing pass, a pool clip, progress -------------------------------------


@needs_ffmpeg
@needs_gl
def test_a_shadow_with_no_floor_is_dropped_with_a_warning_not_an_error(
    tmp_path, fakes3d, monkeypatch
):
    def no_floor(fit, fps, **kw):
        fit.ground, fit.contacts, fit.snap = (
            None,
            np.zeros(len(fit.ok), bool),
            np.zeros(len(fit.ok)),
        )
        return {}

    monkeypatch.setattr(body_track.bodyfit, "fit_ground", no_floor)
    video = make_video(tmp_path / "plate.mp4", frames=6)
    res = body_track._track_job(spec3d(tmp_path, video, passes=("shadow", "holdout")))
    assert list(res["body3d"]["passes"]) == ["holdout"]
    assert any("shadow pass was not rendered" in w for w in res["warnings"])
    assert res["body3d"]["ground"] is None and res["body3d"]["grounds"] == []


@needs_ffmpeg
@needs_gl
def test_a_later_pass_failing_leaves_no_clips_and_no_fit_files(tmp_path, fakes3d, monkeypatch):
    def boom(*a, **k):
        raise matte.MatteError("disk full")

    monkeypatch.setattr(bodypasses.matte, "write_matte", boom)  # the holdout is written last
    video = make_video(tmp_path / "plate.mp4", frames=6)
    spec = spec3d(tmp_path, video, passes=("shadow", "double", "holdout"))
    with pytest.raises(matte.MatteError):
        body_track._track_job(spec)
    out = Path(spec["out_dir"])
    assert list(out.glob("*body3d*")) == []  # no shadow, no double
    assert list((out / "fit").glob("*")) == []  # no fit files


@needs_ffmpeg
@needs_gl
def test_a_pool_clip_run_points_at_putting_the_clip_on_a_timeline(tmp_path, fakes3d):
    video = make_video(tmp_path / "plate.mp4", frames=6)
    res = body_track._track_job(
        spec3d(tmp_path, video, passes=("holdout",), source_kind="clip", source_id="clip-plate")
    )
    assert res["body3d"]["passes"]["holdout"]["place_with"] is None
    assert "put the clip on a timeline" in res["next"]
    assert "against that item" in res["next"]  # not the "use place_with" line a timeline item gets


@needs_ffmpeg
@needs_gl
def test_progress_never_goes_backwards_in_a_3d_run(tmp_path, fakes3d, monkeypatch):
    seen: list[int] = []
    monkeypatch.setattr(
        body_track.jobs, "report_progress", lambda done, total, stage=None: seen.append(done)
    )
    video = make_video(tmp_path / "plate.mp4", frames=8)
    body_track._track_job(spec3d(tmp_path, video))
    assert seen == sorted(seen) and 0 < seen[-1] < 1000


# -- arguments and the disk -------------------------------------------------------------


def test_a_2d_overlay_is_refused_with_the_3d_model(monkeypatch):
    class Boom(AssertionError):
        pass

    def no_resolve(*a, **k):
        raise Boom("Resolve was read")

    monkeypatch.setattr(body_track, "_source_range", no_resolve)
    extras = {"body3d_load": _loader()}
    for bad in ("skeleton", "glow:right_wrist"):
        with pytest.raises(InvalidAddress, match="2D model's clip"):
            body_track.track_body(
                source="item", model="sam-3d-body", overlay=bad, _job_extras=extras
            )
    for fine in ("", "none"):
        with pytest.raises(Boom):  # got past the argument checks
            body_track.track_body(
                source="item", model="sam-3d-body", overlay=fine, _job_extras=extras
            )


def test_the_pass_clips_are_counted_in_the_disk_check(shot, monkeypatch):
    monkeypatch.setattr(body_track, "_free_bytes", lambda folder: 1000)
    extras = {
        "load_models": lambda d, dev: FakeModels(),
        "load_pose": FakePose,
        "find_cuts": lambda p, a, b: [],
        "body3d_load": _loader(),
    }
    with pytest.raises(InvalidAddress, match="pass clip"):
        body_track.track_body(
            source="item-plate", model="sam-3d-body", device="cpu", _job_extras=extras
        )


# -- the renderer's resources ----------------------------------------------------------------


@needs_gl
def test_every_vertex_array_is_released_after_its_draw():
    verts, faces = box_person()
    r = bodyrender.BodyRenderer(64, 48, faces)

    class Vao:
        def __init__(self, real):
            self.real, self.released = real, False

        def render(self):
            self.real.render()

        def release(self):
            self.released = True
            self.real.release()

    class Ctx:
        def __init__(self, real):
            self.real, self.vaos = real, []

        def vertex_array(self, *a, **k):
            self.vaos.append(Vao(self.real.vertex_array(*a, **k)))
            return self.vaos[-1]

        def __getattr__(self, name):
            return getattr(self.real, name)

    try:
        r.ctx = Ctx(r.ctx)
        t = np.array([0.0, 0.89, DEPTH])
        r.double(verts + t, FOCAL)
        r.silhouette(verts + t, FOCAL)
        r.shadow(
            verts + t, FOCAL, [0, -1, 0], -0.89, bodyfit.light_direction([0, -1, 0], 0, 50), taps=3
        )
        assert len(r.ctx.vaos) == 1 + 1 + 3 and all(v.released for v in r.ctx.vaos)
    finally:
        r.ctx.real.release()


@needs_gl
def test_a_renderer_that_fails_to_build_releases_its_gl_context(monkeypatch):
    import moderngl

    class Ctx:
        released = False

        def buffer(self, *a, **k):
            return object()

        def program(self, *a, **k):
            raise RuntimeError("shader did not compile")

        def release(self):
            Ctx.released = True

    monkeypatch.setattr(moderngl, "create_standalone_context", lambda **k: Ctx())
    with pytest.raises(RuntimeError, match="shader"):
        bodyrender.BodyRenderer(8, 8, [[0, 1, 2]])
    assert Ctx.released


# ---------------------------------------------------------------------------
# Tester round: place_with timeline, bridged frames, estimate, degenerate floor, tail, small things
# ---------------------------------------------------------------------------


def test_place_with_names_the_timeline_so_another_current_timeline_does_not_hide_the_item(
    shot, out_root
):
    from test_l7_matting import synthetic_masks

    written = matte.write_matte(
        synthetic_masks(10), out_root / "pass.mov", fps=24, fmt="prores4444"
    )
    spec = {"source_id": "item-plate", "first": 0, "timeline_id": shot.tl.GetUniqueId()}
    with_tl = body_track._place_with(spec, written["path"], track_index=2)
    assert with_tl["timeline"] == "tl-T1" and with_tl["track_index"] == 2
    # a pool clip has no timeline and no key
    assert "timeline" not in body_track._place_with({**spec, "timeline_id": None}, "m.mov")
    other = shot.pool.CreateEmptyTimeline("other")  # makes it current, as Resolve does
    assert shot.project.current is other
    args = {k: v for k, v in with_tl.items() if k != "tool"}
    got = matting.place_matte(**args)
    assert got["placed"]["track"] == ["video", 2] and shot.project.current is other
    stale = {k: v for k, v in args.items() if k != "timeline"}
    with pytest.raises(AddressNotFound):  # the old behaviour: the current timeline has no such item
        matting.place_matte(**stale)


@needs_ffmpeg
@needs_gl
def test_a_3d_run_and_a_2d_run_put_the_timeline_in_every_place_with(shot, fakes3d):
    extras = {
        "load_models": lambda d, dev: FakeModels(),
        "load_pose": FakePose,
        "find_cuts": lambda p, a, b: [],
        "body3d_load": _loader(),
    }
    three = body_track.track_body(
        source="item-plate",
        model="sam-3d-body",
        passes=["holdout"],
        device="cpu",
        _job_extras=extras,
    )
    done = wait_for(three["job_id"])
    assert done["state"] == "done", done.get("error")
    tl_id = shot.tl.GetUniqueId()
    assert done["result"]["body3d"]["passes"]["holdout"]["place_with"]["timeline"] == tl_id
    two = body_track.track_body(
        source="item-plate", overlay="skeleton", device="cpu", _job_extras=extras
    )
    done = wait_for(two["job_id"])
    assert done["state"] == "done", done.get("error")
    assert done["result"]["overlay"]["place_with"]["timeline"] == tl_id
    assert done["result"]["place_with"]["timeline"] == tl_id
    jobs.clear_jobs()


def test_the_estimate_scales_with_the_device_and_the_hand_decoder():
    mps = body_track._body3d_s_per_person("mps", False)
    assert mps == pytest.approx(0.5)
    assert body_track._body3d_s_per_person("cpu", False) == pytest.approx(16.0)  # measured 16 s
    assert body_track._body3d_s_per_person("mps", True) == pytest.approx(1.2)  # measured 2.4 x
    assert body_track._body3d_s_per_person("cuda", False) == mps


@needs_ffmpeg
@needs_gl
def test_estimate_s_in_the_start_reply_grows_with_hands_and_with_the_cpu(
    shot, fakes3d, monkeypatch
):
    monkeypatch.setattr(body_track.reframe, "pick_device", lambda d="auto": d)
    extras = {
        "load_models": lambda d, dev: FakeModels(),
        "load_pose": FakePose,
        "find_cuts": lambda p, a, b: [],
        "body3d_load": _loader(),
    }
    estimates, ids = {}, []
    for key, device, hands in (
        ("mps", "mps", False),
        ("hands", "mps", True),
        ("cpu", "cpu", False),
    ):
        started = body_track.track_body(
            source="item-plate",
            model="sam-3d-body",
            passes=["holdout"],
            device=device,
            hands=hands,
            _job_extras=extras,
        )
        estimates[key] = started["estimate_s"]
        ids.append(started["job_id"])
    for job_id in ids:
        wait_for(job_id)
    jobs.clear_jobs()
    assert estimates["hands"] > 1.5 * estimates["mps"]
    assert estimates["cpu"] > 8 * estimates["mps"]


def test_a_floor_through_the_camera_is_not_a_floor():
    assert bodyfit.floor_usable({"camera_height_m": 0.89})
    assert bodyfit.floor_usable({"camera_height_m": 0.28})  # low, but a floor
    assert not bodyfit.floor_usable({"camera_height_m": 0.004})  # the airborne range
    assert not bodyfit.floor_usable(None) and not bodyfit.floor_usable({})


def _set_floor_height(monkeypatch, metres):
    real = bodyfit.fit_ground

    def fit_ground(fit, fps, **kw):
        ground = real(fit, fps, **kw)
        if ground:
            ground["camera_height_m"] = metres
        return ground

    monkeypatch.setattr(body_track.bodyfit, "fit_ground", fit_ground)


@needs_ffmpeg
@needs_gl
def test_a_degenerate_floor_drops_the_shadow_and_keeps_the_other_passes(
    tmp_path, fakes3d, monkeypatch
):
    _set_floor_height(monkeypatch, 0.004)
    video = make_video(tmp_path / "plate.mp4", frames=6)
    res = body_track._track_job(spec3d(tmp_path, video, passes=("shadow", "holdout")))
    assert list(res["body3d"]["passes"]) == ["holdout"]
    assert any("0.004 m from the camera" in w and "not a floor" in w for w in res["warnings"])
    assert any("shadow pass was not rendered" in w for w in res["warnings"])


@needs_ffmpeg
@needs_gl
def test_a_low_camera_warns_that_the_shadow_will_be_a_sliver(tmp_path, fakes3d, monkeypatch):
    _set_floor_height(monkeypatch, 0.28)
    video = make_video(tmp_path / "plate.mp4", frames=6)
    res = body_track._track_job(spec3d(tmp_path, video, passes=("shadow",)))
    assert list(res["body3d"]["passes"]) == ["shadow"]  # still rendered
    assert any("only 0.28 m above the floor" in w and "sliver" in w for w in res["warnings"])
    # a normal height says nothing
    _set_floor_height(monkeypatch, 0.9)
    res = body_track._track_job(spec3d(tmp_path, video, passes=("shadow",)))
    assert not any("sliver" in w or "not a floor" in w for w in res["warnings"])


def test_frames_after_the_last_analysed_sample_hold_the_last_fit():
    full = _series(n=24)
    sparse = bodyfit.FitSeries()
    for i in range(0, 24, 4):  # analysis_fps a quarter of the rate: samples 0, 4, .., 20
        sparse.add(
            full.frames[i], full.verts[i], full.cam_t[i], full.focal[i],
            full.kp3d[i], full.kp2d[i], full.boxes[i],
        )  # fmt: skip
    cut = bodyfit.smooth_fit(1, sparse, 24.0, step=4)
    assert cut.span == (0, 20)  # without the range's end the tail is simply missing
    held = bodyfit.smooth_fit(1, sparse, 24.0, step=4, end=23)
    assert held.span == (0, 23) and held.ok.all() and len(held.verts) == 24
    assert held.metrics["held_tail_frames"] == 3
    assert np.allclose(held.cam_t[21:], held.cam_t[20], atol=0.05)
    # a person who left before the last sample is not extended
    early = bodyfit.FitSeries()
    for i in range(0, 12, 4):
        early.add(
            full.frames[i], full.verts[i], full.cam_t[i], full.focal[i],
            full.kp3d[i], full.kp2d[i], full.boxes[i],
        )  # fmt: skip
    assert bodyfit.smooth_fit(1, early, 24.0, step=4, end=23).span == (0, 8)
    # every frame analysed: nothing to hold
    assert "held_tail_frames" not in bodyfit.smooth_fit(1, full, 24.0, end=23).metrics


@needs_ffmpeg
@needs_gl
def test_a_run_at_a_low_analysis_rate_reaches_the_end_of_the_range(tmp_path, fakes3d):
    video = make_video(tmp_path / "plate.mp4", frames=10)
    res = body_track._track_job(spec3d(tmp_path, video, passes=("holdout",), step=4))
    row = res["body3d"]["tracks"][0]
    assert row["last_frame"] == 9 and row["fitted_frames"] == 10  # samples 0, 4, 8; 9 is held
    assert row["held_tail_frames"] == 1
    assert any("last 1 frame(s)" in w and "held" in w for w in res["warnings"])


def test_pass_names_are_case_insensitive():
    assert bodypasses.parse_passes(["Shadow", " HOLDOUT "]) == ["shadow", "holdout"]
    assert bodypasses.parse_passes("Double,SHADOW") == ["shadow", "double"]
    with pytest.raises(InvalidAddress, match="unknown pass 'normals'"):
        bodypasses.parse_passes(["Normals"])


def test_a_track_too_short_to_smooth_says_so_instead_of_reporting_a_jitter_gain():
    short = bodyfit.smooth_fit(1, _series(n=4, noise=0.02, walk=0.0), 24.0)
    assert short.metrics["jitter_mm_per_frame"]["after"] is None
    assert "skipped" in short.metrics["smoothing"]
    long = bodyfit.smooth_fit(1, _series(n=40, noise=0.02, walk=0.0), 24.0)
    assert long.metrics["jitter_mm_per_frame"]["after"] is not None
    assert "smoothing" not in long.metrics


def test_the_range_size_is_checked_before_the_models(shot, monkeypatch):
    class Models(AssertionError):
        pass

    def no_models(*a, **k):
        raise Models("the model check ran first")

    monkeypatch.setattr(body_track, "_preflight", no_models)
    monkeypatch.setattr(body3d, "preflight", no_models)
    monkeypatch.setattr(body_track.reframe, "pick_device", lambda d="auto": "cpu")
    monkeypatch.setattr(body_track, "MAX_FRAMES_3D", 5)
    with pytest.raises(InvalidAddress, match="over the 5 one 3D run takes"):
        body_track.track_body(source="item-plate", model="sam-3d-body", device="cpu")
    monkeypatch.setattr(body_track, "MAX_FRAMES_3D", 300)
    with pytest.raises(Models):  # a range that fits goes on to the model check
        body_track.track_body(source="item-plate", model="sam-3d-body", device="cpu")


def test_an_airborne_person_on_a_well_fitted_floor_gets_no_contact_warning():
    well = {"source": "feet", "support": 149, "camera_height_m": 1.11}
    weak = {"source": "feet", "support": 8, "camera_height_m": 1.11}
    mesh = {"source": "mesh", "support": 40, "camera_height_m": 1.11}
    assert body_track._contact_warning("track 1", 0.008, well) is None  # the cartwheel
    assert body_track._contact_warning("track 1", 0.5, weak) is None  # enough contacts
    for guess in (weak, mesh, None):
        text = body_track._contact_warning("track 1", 0.05, guess)
        assert text and "5%" in text and "a guess" in text and "few foot points" in text
