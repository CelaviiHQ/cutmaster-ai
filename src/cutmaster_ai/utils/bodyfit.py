"""3D body fit maths (rotomation slice 2): smoothing, failed frames, ground plane, foot contacts, quality.

Pure numpy and scipy: no torch, no model, no GL. ``utils/body3d.py`` produces the per-frame fits (SAM 3D
Body on the MHR rig), ``utils/bodyrender.py`` draws them; this module turns the raw per-frame output of
one tracked person into a clean :class:`BodyFit` and the numbers that say whether to trust it.

Coordinates are the model's camera system (OpenCV): x right, y down, z forward, metres. A frame's
vertices are ``verts + cam_t``; a pixel is ``focal * X / Z + centre``. The camera is static (plan
section 2.1 A), so the ground plane is one plane for the whole range.

The numbers it reports (plan section 2.4):

* ``reprojection_px``: how far the fitted skeleton, projected through the fit's own camera, lies from
  the 2D pose (ViTPose) of the same person, over the joints both trust.
* ``jitter_mm_per_frame`` before and after smoothing: mean 3D joint speed.
* ``contact_share``: the share of frames with a foot on the ground plane.
* failed frames: no fit, or one that is not a plausible person (size, depth, NaN).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .lazy_numpy import np

__all__ = [
    "BODY_KEYPOINTS",
    "COCO_FROM_MHR70",
    "FOOT_KEYPOINTS",
    "BodyFit",
    "FitSeries",
    "fit_ground",
    "floor_usable",
    "light_direction",
    "plausible",
    "reprojection_px",
    "smooth_fit",
]

#: MHR70 index of each COCO-17 joint (nose .. right ankle), so a 3D fit is comparable to ViTPose.
COCO_FROM_MHR70: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 62, 41, 9, 10, 11, 12, 13, 14)
#: MHR70 index of the feet: ankles, then toes and heels (left, right).
FOOT_KEYPOINTS: tuple[int, ...] = (13, 14, 15, 16, 17, 18, 19, 20)
#: The body joints jitter is measured on (no fingers): the first 21 plus both wrists and the neck.
BODY_KEYPOINTS: tuple[int, ...] = (*range(21), 41, 62, 69)

#: A person must be between these heights (m) and at least this far from the camera (m) to be a fit.
MIN_HEIGHT_M, MAX_HEIGHT_M = 0.5, 2.6
MIN_DEPTH_M = 0.3
#: A fit whose own 2D joints are farther than this share of the person's height from the 2D pose
#: (over the joints both trust) is called a failure: the mesh is on something else.
MAX_REPROJ_SHARE = 0.35
#: Gaps of at most this many frames are filled by interpolation; longer ones are left empty.
MAX_FILL_FRAMES = 5
#: A stretch shorter than this is not filtered (the zero-phase filter needs the room), so a track with no
#: longer stretch is reported as not smoothed.
MIN_SMOOTH_FRAMES = 10
#: Low-pass cutoffs in Hz for the zero-phase filter: the body surface, and the root translation (the
#: depth is the noisiest number the model gives, so it is smoothed hardest).
CUTOFF_VERTS_HZ, CUTOFF_ROOT_HZ = 6.0, 2.5
#: Foot contact: the lowest point of the body is this near the plane (m) and moves slower than this
#: (m/s, in camera space, where the camera is static so a planted foot is still).
CONTACT_HEIGHT_M, CONTACT_SPEED_MS = 0.04, 0.6
#: The ground plane's normal may tilt at most this far (degrees) from the camera's down axis.
MAX_PLANE_TILT_DEG = 35.0
#: A floor closer to the camera than this (m) is a bad fit, not a floor: measured 0.004 m on an airborne range
#: and 0.89 to 1.18 m on good clips. Under ``LOW_CAMERA_M`` a floor is real but edge-on (0.28 m on the ballet
#: studio), and a cast shadow on it collapses to a thin stripe.
MIN_CAMERA_HEIGHT_M = 0.1
LOW_CAMERA_M = 0.4


@dataclass
class FitSeries:
    """Raw per-frame output for one person, before smoothing. ``frames`` are range offsets (analysed
    frames only); arrays hold one row per entry of ``frames``."""

    frames: list[int] = field(default_factory=list)
    verts: list = field(default_factory=list)  # each (V, 3) float, metres, camera system, no cam_t
    cam_t: list = field(default_factory=list)  # each (3,)
    focal: list = field(default_factory=list)  # each float, px
    kp3d: list = field(default_factory=list)  # each (70, 3), no cam_t
    kp2d: list = field(default_factory=list)  # each (70, 2), px in the source frame
    boxes: list = field(default_factory=list)  # each (4,) the person box the model was given

    def add(self, frame, verts, cam_t, focal, kp3d, kp2d, box) -> None:
        self.frames.append(int(frame))
        self.verts.append(np.asarray(verts, np.float32))
        self.cam_t.append(np.asarray(cam_t, np.float64).reshape(3))
        self.focal.append(float(focal))
        self.kp3d.append(np.asarray(kp3d, np.float32))
        self.kp2d.append(np.asarray(kp2d, np.float32))
        self.boxes.append(np.asarray(box, np.float64).reshape(4))


@dataclass
class BodyFit:
    """One person's fit on every frame of ``span`` (offsets from the range start), smoothed.

    ``ok`` is False on frames with no usable fit: nothing is drawn there. ``failed`` lists the analysed ones
    among them; ``filled`` the analysed frames that had no fit but were bridged and are drawn.
    ``verts`` is ``(n, V, 3)`` and excludes ``cam_t``; add it for the camera-space body.
    """

    number: int
    span: tuple[int, int]
    verts: object
    cam_t: object
    focal: object
    kp3d: object
    kp2d: object
    ok: object
    failed: list[int]
    filled: list[int]
    ground: dict | None = None
    contacts: object = None  # (n,) bool, a foot on the plane
    snap: object = None  # (n,) m, how far to move the body along the plane normal to sit on it
    metrics: dict = field(default_factory=dict)

    def world_verts(self, k: int):
        """Frame ``k`` (index into the span) in camera space, metres."""
        return self.verts[k] + self.cam_t[k]


# ---------------------------------------------------------------------------
# Plausibility
# ---------------------------------------------------------------------------


def plausible(verts, cam_t, kp3d=None) -> str | None:
    """None when one frame's fit can be a person, else why not. ``verts`` ``(V, 3)``, metres."""
    v = np.asarray(verts, float)
    t = np.asarray(cam_t, float)
    if not (np.isfinite(v).all() and np.isfinite(t).all()):
        return "not a number"
    if t[2] < MIN_DEPTH_M or (v[:, 2] + t[2]).min() < 0.05:
        return "behind or at the camera"
    height = float(np.ptp(v[:, 1]))
    if not MIN_HEIGHT_M <= height <= MAX_HEIGHT_M:
        return f"body {height:.2f} m tall"
    return None


# ---------------------------------------------------------------------------
# Smoothing
# ---------------------------------------------------------------------------


def _lowpass(values, fps: float, cutoff_hz: float):
    """Zero-phase 2nd-order Butterworth along axis 0 (no lag, so the double does not trail the plate).
    Returned unchanged when the series is too short to filter."""
    from scipy.signal import butter, filtfilt

    n = values.shape[0]
    if n < MIN_SMOOTH_FRAMES or fps <= 0:
        return values
    wn = min(cutoff_hz, 0.4 * fps) / (0.5 * fps)
    b, a = butter(2, wn)
    flat = values.reshape(n, -1)
    return filtfilt(b, a, flat, axis=0).reshape(values.shape).astype(values.dtype, copy=False)


def _interp(frames, values, grid):
    values = np.asarray(values)
    flat = values.reshape(len(frames), -1).astype(np.float64)
    out = np.empty((len(grid), flat.shape[1]))
    for j in range(flat.shape[1]):
        out[:, j] = np.interp(grid, frames, flat[:, j])
    return out.reshape((len(grid), *values.shape[1:]))


def _runs(mask) -> list[tuple[int, int]]:
    """``[start, stop)`` of each stretch of True in ``mask``."""
    out, start = [], None
    for i, v in enumerate(list(mask) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i))
            start = None
    return out


def _speed_mm(kp, ok_runs) -> float:
    """Mean 3D joint speed over the runs, mm per frame; ``kp`` is ``(n, 70, 3)`` in metres."""
    total, n = 0.0, 0
    for i0, i1 in ok_runs:
        if i1 - i0 > 1:
            d = np.linalg.norm(np.diff(kp[i0:i1][:, BODY_KEYPOINTS], axis=0), axis=-1)
            total += float(d.sum())
            n += d.size
    return 1000.0 * total / n if n else 0.0


def smooth_fit(
    number: int,
    series: FitSeries,
    fps: float,
    *,
    step: int = 1,
    pose_xy=None,
    pose_conf=None,
    pose_span: tuple[int, int] | None = None,
    min_score: float = 0.3,
    frame_size: tuple[int, int] | None = None,
    end: int | None = None,
) -> BodyFit:
    """Clean one person's per-frame fits: drop the implausible, fill short gaps, low-pass, measure.

    * An analysed frame has no usable fit when the model returned nothing usable (``plausible``) or its own
      2D joints lie far from the 2D pose (``MAX_REPROJ_SHARE`` of the person's height).
    * Gaps up to ``MAX_FILL_FRAMES`` analysed frames long are interpolated: ``filled`` lists the analysed
      frames that had no usable fit and were bridged this way (they are drawn; frames between analysed ones,
      with ``step`` over 1, are interpolated by design and not listed). Longer gaps stay empty, ``ok`` False,
      and those analysed frames are ``failed``: nothing is drawn there.
    * With ``end`` (the range's last frame) and ``step`` over 1, a person still fitted on the last analysed
      sample is held to ``end`` (the frames after it were never sampled); ``metrics["held_tail_frames"]``.
    * The body surface and 3D joints are low-passed at ``CUTOFF_VERTS_HZ``, the camera translation at
      ``CUTOFF_ROOT_HZ``, zero phase, run by stretch so nothing is invented across a gap.

    ``pose_xy`` ``(n, 17, 2)``, ``pose_conf`` ``(n, 17)`` and ``pose_span`` are the 2D pose of the same
    person on every frame of its span (``BodyTrack.xy``, ``.conf``, ``.span``); with them the
    reprojection error is measured and used to reject frames. With ``frame_size`` (width, height of the
    picture) ``fit.kp2d`` is the *smoothed* 3D joints plus the smoothed camera translation, projected
    through the focal length the passes are rendered with and the frame centre, so ``reprojection_px``
    measures what is drawn; without it ``kp2d`` stays the model's own raw 2D output. Returns a ``BodyFit`` whose
    ``metrics`` hold ``reprojection_px``, ``jitter_mm_per_frame`` (before, after) and the counts.
    """
    if not series.frames:
        raise ValueError("no frames to smooth")
    frames = np.asarray(series.frames)
    span = (int(frames[0]), int(frames[-1]))
    grid = np.arange(span[0], span[1] + 1)

    why: dict[int, str] = {}
    good = np.ones(len(frames), bool)
    for i in range(len(frames)):
        reason = plausible(series.verts[i], series.cam_t[i])
        if reason:
            good[i] = False
            why[int(frames[i])] = reason
    reproj_raw = _reprojection_series(series, frames, pose_xy, pose_conf, pose_span, min_score)
    for i, (err, height_px) in enumerate(reproj_raw):
        if good[i] and err is not None and height_px and err > MAX_REPROJ_SHARE * height_px:
            good[i] = False
            why[int(frames[i])] = f"joints {err:.0f} px from the 2D pose"

    # analysed frames that failed are dropped from the interpolation source
    src = frames[good]
    verts = np.stack(series.verts)[good]
    cam_t = np.stack(series.cam_t)[good]
    focal = np.asarray(series.focal)[good]
    kp3d = np.stack(series.kp3d)[good]
    kp2d = np.stack(series.kp2d)[good]
    if len(src) == 0:
        n = len(grid)
        empty = BodyFit(
            number,
            span,
            np.zeros((n, 1, 3), np.float32),
            np.zeros((n, 3)),
            np.zeros(n),
            np.zeros((n, 70, 3), np.float32),
            np.zeros((n, 70, 2), np.float32),
            np.zeros(n, bool),
            [int(f) for f in frames],
            [],
        )
        empty.metrics = {"reasons": why}
        return empty

    held = 0
    if (
        end is not None
        and step > 1
        and int(frames[-1]) == int(src[-1])
        and 0 < int(end) - int(frames[-1]) < step
    ):
        held = int(end) - int(
            frames[-1]
        )  # still tracked on the last sample: hold it to the range's end
        src = np.append(src, int(end))
        verts = np.concatenate([verts, verts[-1:]])
        cam_t = np.concatenate([cam_t, cam_t[-1:]])
        focal = np.append(focal, focal[-1])
        kp3d = np.concatenate([kp3d, kp3d[-1:]])
        kp2d = np.concatenate([kp2d, kp2d[-1:]])
        span = (span[0], int(end))
        grid = np.arange(span[0], span[1] + 1)

    ok = np.zeros(len(grid), bool)
    filled: list[int] = []
    have = set(src.tolist())
    analysed = set(frames.tolist())
    max_gap = max(step, 1) * (MAX_FILL_FRAMES + 1)
    for f in grid:
        j = int(np.searchsorted(src, f))
        if int(f) in have:
            ok[f - span[0]] = True
        elif 0 < j < len(src) and src[j] - src[j - 1] <= max_gap:
            ok[f - span[0]] = True
            if int(f) in analysed:  # an analysed frame that failed and was bridged
                filled.append(int(f))
    # Interpolate everything on the grid, then trust only ``ok`` frames
    g_verts = _interp(src, verts, grid).astype(np.float32)
    g_cam = _interp(src, cam_t, grid)
    g_focal = _interp(src, focal, grid)
    g_kp3d = _interp(src, kp3d, grid).astype(np.float32)
    g_kp2d = _interp(src, kp2d, grid).astype(np.float32)
    runs = _runs(ok)

    s_verts, s_cam, s_kp3d = g_verts.copy(), g_cam.copy(), g_kp3d.copy()
    for i0, i1 in runs:
        s_verts[i0:i1] = _lowpass(g_verts[i0:i1], fps, CUTOFF_VERTS_HZ)
        s_cam[i0:i1] = _lowpass(g_cam[i0:i1], fps, CUTOFF_ROOT_HZ)
        s_kp3d[i0:i1] = _lowpass(g_kp3d[i0:i1], fps, CUTOFF_VERTS_HZ)

    before = _speed_mm(g_kp3d + g_cam[:, None, :].astype(np.float32), runs)
    after = _speed_mm(s_kp3d + s_cam[:, None, :].astype(np.float32), runs)
    smoothed = any(i1 - i0 >= MIN_SMOOTH_FRAMES for i0, i1 in runs)
    if frame_size is not None:
        centre = (frame_size[0] / 2.0, frame_size[1] / 2.0)
        g_kp2d = _project(
            s_kp3d.astype(np.float64) + s_cam[:, None, :], g_focal[:, None], centre
        ).astype(np.float32)

    fit = BodyFit(
        number=number,
        span=span,
        verts=s_verts,
        cam_t=s_cam,
        focal=g_focal,
        kp3d=s_kp3d,
        kp2d=g_kp2d,
        ok=ok,
        failed=sorted(int(f) for f in frames[~good] if not ok[int(f) - span[0]]),
        filled=filled,
    )
    fit.metrics = {
        "jitter_mm_per_frame": {
            "before": round(before, 2),
            "after": round(after, 2) if smoothed else None,
        },
        "reasons": why,
    }
    if not smoothed:
        fit.metrics["smoothing"] = (
            f"skipped: no stretch of {MIN_SMOOTH_FRAMES} frames or more to filter"
        )
    if held:
        fit.metrics["held_tail_frames"] = held
    err = reprojection_px(fit, pose_xy, pose_conf, pose_span, min_score)
    if err is not None:
        fit.metrics["reprojection_px"] = err
    return fit


# ---------------------------------------------------------------------------
# Reprojection against the 2D pose
# ---------------------------------------------------------------------------


def _project(kp3d_cam, focal, centre):
    """Pixels of ``(70, 3)`` camera-space points through a pinhole camera."""
    z = np.maximum(kp3d_cam[..., 2], 1e-6)
    return np.stack(
        [focal * kp3d_cam[..., 0] / z + centre[0], focal * kp3d_cam[..., 1] / z + centre[1]],
        axis=-1,
    )


def _reprojection_series(series, frames, pose_xy, pose_conf, pose_span, min_score):
    """Per analysed frame: ``(mean joint distance in px or None, person height in px)``, from the
    model's own 2D joints (``kp2d``) against the 2D pose."""
    out = []
    for i, f in enumerate(frames):
        if pose_xy is None or pose_span is None or not pose_span[0] <= f <= pose_span[1]:
            out.append((None, 0.0))
            continue
        k = int(f) - pose_span[0]
        mine = series.kp2d[i][list(COCO_FROM_MHR70)]
        theirs = np.asarray(pose_xy[k], float)
        conf = np.asarray(pose_conf[k], float) if pose_conf is not None else np.ones(17)
        use = conf >= min_score
        box = series.boxes[i]
        h_px = float(box[3] - box[1])
        if use.sum() < 4 or h_px <= 0:
            out.append((None, h_px))
            continue
        out.append((float(np.linalg.norm(mine[use] - theirs[use], axis=-1).mean()), h_px))
    return out


def reprojection_px(fit: BodyFit, pose_xy, pose_conf, pose_span, min_score: float = 0.3):
    """Mean distance (px) between the smoothed fit's projected COCO joints and the 2D pose, over the
    joints the pose trusts on frames the fit is ``ok``; None without a pose or any overlap."""
    if pose_xy is None or pose_span is None:
        return None
    total, n = 0.0, 0
    for k in range(len(fit.ok)):
        f = fit.span[0] + k
        if not fit.ok[k] or not pose_span[0] <= f <= pose_span[1]:
            continue
        kk = f - pose_span[0]
        conf = np.asarray(pose_conf[kk], float) if pose_conf is not None else np.ones(17)
        use = conf >= min_score
        if not use.any():
            continue
        mine = fit.kp2d[k][
            list(COCO_FROM_MHR70)
        ]  # what is drawn, when smooth_fit was given frame_size
        d = np.linalg.norm(mine[use] - np.asarray(pose_xy[kk], float)[use], axis=-1)
        total += float(d.sum())
        n += d.size
    return round(total / n, 2) if n else None


# ---------------------------------------------------------------------------
# Ground plane and contacts
# ---------------------------------------------------------------------------

#: MHR70 keypoints of each foot's sole: big toe, small toe, heel (left, right). The ankle is above the sole.
_SOLES = ((15, 16, 17), (18, 19, 20))
#: A foot counts as seen when these joints lie inside the frame (pixels of the source).
_FRAME_MARGIN_PX = 2.0


def _lowest_points(fit: BodyFit, k: int, share: float = 0.06):
    """The lowest points of frame ``k``'s body (the soles on a standing body): vertices within ``share`` of
    the body's height of its lowest, in camera space. ``(m, 3)``. Used when no foot is in the frame."""
    w = fit.world_verts(k)
    y = w[:, 1]
    height = float(np.ptp(fit.verts[k][:, 1]))
    return w[y >= y.max() - share * height]


def _feet(fit: BodyFit, frame_size):
    """Per frame and foot: the sole points in camera space ``(n, 2, 3, 3)`` and whether the foot is in the
    picture and the fit is ok ``(n, 2)``."""
    pts = np.zeros((len(fit.ok), 2, 3, 3))
    seen = np.zeros((len(fit.ok), 2), bool)
    for f, idx in enumerate(_SOLES):
        pts[:, f] = fit.kp3d[:, list(idx)] + fit.cam_t[:, None, :]
        inside = np.ones(len(fit.ok), bool)
        if frame_size is not None:
            w, h = frame_size
            xy = fit.kp2d[:, list(idx)]
            inside = (
                (xy[..., 0] >= -_FRAME_MARGIN_PX)
                & (xy[..., 0] <= w + _FRAME_MARGIN_PX)
                & (xy[..., 1] >= -_FRAME_MARGIN_PX)
                & (xy[..., 1] <= h - _FRAME_MARGIN_PX)
            ).all(axis=1)
        seen[:, f] = fit.ok & inside
    return pts, seen


def _ransac_plane(cand, rng, down, tol=0.03):
    """``(up, point, support)`` of the plane through most of ``cand`` whose normal is within
    ``MAX_PLANE_TILT_DEG`` of the camera's down axis, or None."""
    cos_max = np.cos(np.radians(MAX_PLANE_TILT_DEG))
    best, best_n = None, -1
    for _ in range(300):
        pick = cand[rng.choice(len(cand), 3, replace=False)]
        nrm = np.cross(pick[1] - pick[0], pick[2] - pick[0])
        norm = np.linalg.norm(nrm)
        if norm < 1e-9:
            continue
        nrm = nrm / norm
        if nrm @ down < 0:
            nrm = -nrm
        if nrm @ down < cos_max:
            continue
        n_in = int((np.abs((cand - pick[0]) @ nrm) < tol).sum())
        if n_in > best_n:
            best, best_n = (nrm, pick[0]), n_in
    if best is None:
        return None
    nrm, p0 = best
    inl = np.abs((cand - p0) @ nrm) < tol
    if inl.sum() >= 3:
        c = cand[inl].mean(axis=0)
        n2 = np.linalg.svd(cand[inl] - c)[2][-1]
        if n2 @ nrm < 0:
            n2 = -n2
        if n2 @ down >= cos_max:
            nrm, p0 = n2, c
            inl = np.abs((cand - p0) @ nrm) < tol
    return nrm, p0, int(inl.sum())


def fit_ground(
    fit: BodyFit,
    fps: float,
    *,
    seed: int = 0,
    plane: dict | None = None,
    frame_size: tuple[int, int] | None = None,
) -> dict:
    """Fit the ground plane from the feet and mark the foot contacts.

    The plane is ``up . p = d`` with ``up`` a unit vector pointing up (towards -y in the camera system,
    tilted at most ``MAX_PLANE_TILT_DEG``). The points are each foot's lowest sole keypoint (big toe,
    small toe, heel) on frames where that foot is inside ``frame_size`` (a foot out of the picture is
    the model's guess, not a sighting); a robust RANSAC fit with a least-squares refit of the inliers.
    With no foot in the picture the plane is fitted to the lowest points of the mesh instead and
    ``source`` says ``mesh`` (a guess: no contacts are claimed). A foot is in *contact* when its lowest sole
    point is within ``CONTACT_HEIGHT_M`` of the plane and the foot's centre moves slower than
    ``CONTACT_SPEED_MS`` (the camera is static, so a planted foot is still while the body walks over it).
    ``snap`` is the distance to move the body along ``up`` so the planted foot sits on the plane,
    interpolated between contact frames (an airborne body keeps its own height).

    With ``plane`` (the ``ground`` of another person in the same static shot) that floor is used as it is.

    Sets ``fit.ground`` (``normal``, ``d``, ``camera_height_m``, ``tilt_deg``, ``support``, ``source``),
    ``fit.contacts`` and ``fit.snap``; returns ``fit.ground``.
    """
    n_f = len(fit.ok)
    idx = np.flatnonzero(fit.ok)
    fit.contacts = np.zeros(n_f, bool)
    fit.snap = np.zeros(n_f)
    if len(idx) < 3:
        fit.ground = None
        return {}
    down = np.array([0.0, 1.0, 0.0])
    pts, seen = _feet(fit, frame_size)
    sole_low = pts[:, :, :, :]  # (n, foot, 3 points, xyz)
    lowest = sole_low[
        np.arange(n_f)[:, None], np.arange(2)[None, :], np.argmax(sole_low[..., 1], axis=2)
    ]
    cand = lowest[seen]  # (m, 3)
    rng = np.random.default_rng(seed)
    support = 0
    offset = 0.0
    if plane is not None:
        up, d = np.asarray(plane["normal"], float), float(plane["d"])
        tilt = float(plane.get("tilt_deg", 0.0))
        source = "shared"
        support = int(plane.get("support", 0))
        # The model puts each person at its own depth, so a second person's soles can sit well off the first
        # one's plane (measured: 0.2 to 0.3 m on five dancers). Keep the shared floor's direction and move it
        # to where this person's feet are: the 20th percentile of the lowest sole point on the frames a foot
        # is in the picture (a planted foot is the floor).
        if seen.any():
            low_h = np.where(seen, lowest @ up - d, np.inf).min(axis=1)
            low_h = low_h[np.isfinite(low_h)]
            offset = float(np.percentile(low_h, 20))
            d += offset
    else:
        found = _ransac_plane(cand, rng, down) if len(cand) >= 3 else None
        source = "feet"
        if (
            found is None
        ):  # no foot in the picture, or a degenerate cloud: the mesh's own lowest points
            mesh = np.stack([_lowest_points(fit, k).mean(axis=0) for k in idx])
            found = _ransac_plane(mesh, rng, down) if len(mesh) >= 3 else None
            source = "mesh"
            if found is None:
                found = (down * -1.0, np.median(mesh, axis=0), 0)
                source = "camera-down"
        nrm, p0, support = found
        up = -nrm if nrm @ down > 0 else nrm
        d = float(up @ p0)
        tilt = float(np.degrees(np.arccos(np.clip(abs(up @ down), 0, 1))))
    n_f = len(fit.ok)
    contacts = np.zeros(n_f, bool)
    raw_snap = np.full(n_f, np.nan)
    if source in ("feet", "shared"):
        height = lowest @ up - d  # (n, foot) lowest sole point's height above the plane
        centre = sole_low.mean(axis=2)  # (n, foot, 3)
        speed = np.full((n_f, 2), np.inf)
        for k in range(1, n_f - 1):
            speed[k] = np.linalg.norm(centre[k + 1] - centre[k - 1], axis=-1) * fps / 2.0
        speed[0], speed[-1] = speed[1], speed[-2] if n_f > 2 else np.inf
        on = seen & (np.abs(height) < CONTACT_HEIGHT_M) & (speed < CONTACT_SPEED_MS)
        contacts = on.any(axis=1)
        for k in np.flatnonzero(contacts):
            f = int(np.argmin(np.where(on[k], np.abs(height[k]), np.inf)))
            raw_snap[k] = -height[k, f]
    cf = np.flatnonzero(contacts)
    if len(cf):
        fit.snap = np.interp(np.arange(n_f), cf, raw_snap[cf])
    fit.contacts = contacts
    fit.ground = {
        "normal": [round(float(x), 5) for x in up],
        "d": round(d, 4),
        "tilt_deg": round(tilt, 1),
        "support": support,
        "source": source,
        "offset_m": round(offset, 3),
        "camera_height_m": round(abs(d), 3),
    }
    fit.metrics["contact_share"] = round(float(contacts[fit.ok].mean()), 3) if fit.ok.any() else 0.0
    fit.metrics["feet_seen_share"] = round(float(seen.any(axis=1)[fit.ok].mean()), 3)
    return fit.ground


def floor_usable(ground: dict | None) -> bool:
    """True when ``ground`` is a floor a shadow can be cast on: it exists and is not as close to the camera
    as ``MIN_CAMERA_HEIGHT_M`` (a plane through the camera centre is the fit's failure, not a floor)."""
    return bool(ground) and float(ground.get("camera_height_m", 0.0)) >= MIN_CAMERA_HEIGHT_M


# ---------------------------------------------------------------------------
# Light
# ---------------------------------------------------------------------------


def light_direction(up, azimuth_deg: float, elevation_deg: float, camera_forward=(0.0, 0.0, 1.0)):
    """The unit direction light travels (from the lamp towards the scene), camera system.

    ``elevation_deg`` is the lamp's height above the ground (90 = straight overhead, shadow under the
    feet; 10 = a low sun, long shadows). ``azimuth_deg`` goes clockwise seen from above: 0 is a lamp on
    the camera's side shining at the subject (shadows fall away from the camera, behind the person), 90
    a lamp on the right of the frame (shadows fall to the left), 180 a lamp behind the person (shadows
    fall towards the camera), 270 on the left.
    """
    up = np.asarray(up, float)
    up = up / np.linalg.norm(up)
    fwd = np.asarray(camera_forward, float)
    fwd = fwd - (fwd @ up) * up  # along the ground, away from the camera
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(fwd, up)  # +x of the camera when up is -y: (z) x (-y) = +x
    if right[0] < 0:
        right = -right
    az, el = np.radians(azimuth_deg), np.radians(elevation_deg)
    # horizontal direction the lamp sits in (from the subject): az 0 is the camera side (-fwd)
    toward_lamp_h = -np.cos(az) * fwd + np.sin(az) * right
    lamp = np.cos(el) * toward_lamp_h + np.sin(el) * up
    return -lamp / np.linalg.norm(lamp)
