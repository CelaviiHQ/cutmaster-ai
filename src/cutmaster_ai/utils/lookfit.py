"""Fit a grade from a (raw frame, reference image) pair (L7-O-012).

A reference made by an image model is not a pixel-exact regrade of the raw frame: detail,
resolution, framing and even content can differ.  So the fit never compares full-size pixels.
Both images are decoded by ffmpeg and area-averaged onto the same coarse grid (48 samples on the
long edge by default); each grid cell is one (raw colour, reference colour) pair.  The pairs are
fitted two ways:

* ``fit_cdl``: the ten numbers of an ASC CDL (slope, offset, power per channel, saturation) by
  robust Levenberg-Marquardt (Huber weights, so cells where the model changed content count less).
* ``fit_lut``: a 3D LUT that starts from the CDL fit and adds a smoothed residual (samples are
  splatted into the grid, blurred and shrunk toward the CDL where no sample is near), so it
  can express looks a CDL cannot (split toning, per-channel curves) and falls back to the CDL
  where the picture never went.

Error is reported in 8-bit levels (RGB) and in CIE76 delta E, on the fitting grid and on a
held-out half of the grid.  ``structure_report`` says whether the reference is still the same
picture (luma and edge correlation, sharpness ratio, aspect), which is what decides whether the
numbers mean much.  Pure Python (numpy is an optional extra in this repo); ffmpeg does the decoding.

Colour model: values are display code values in 0..1 (what ``Timeline.ExportFrame`` writes), the
CDL is ``clamp(in * slope + offset)`` ** ``power`` then saturation about Rec.709 luma, clamped.
"""

from __future__ import annotations

import math
import os
import struct
import tempfile
from dataclasses import dataclass

from . import proc

RGB = tuple[float, float, float]
Pairs = list[tuple[RGB, RGB]]

_LUMA = (0.2126, 0.7152, 0.0722)
DEFAULT_LONG_EDGE = 48
_ASPECT_TOLERANCE = 0.03
_FLAT = 0.08  # luma spread inside a cell at which its weight has fallen to a half (per image)
_SUB = 4  # decode this many times finer than the grid to measure each cell's spread


class LookFitError(RuntimeError):
    """The images could not be read or the fit could not run."""


# ---------------------------------------------------------------------------
# Decoding and pooling
# ---------------------------------------------------------------------------


def image_size(path: str) -> tuple[int, int]:
    """``(width, height)`` of an image file, from ffprobe."""
    ffprobe = proc.which_tool("ffprobe")
    if not ffprobe:
        raise LookFitError("ffprobe was not found; install ffmpeg (macOS: brew install ffmpeg).")
    res = proc.safe_run(
        [
            ffprobe, "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", str(path),
        ],
        timeout=30,
    )  # fmt: skip
    try:
        w, h = res.stdout.strip().splitlines()[0].split("x")
        return int(w), int(h)
    except (ValueError, IndexError):
        raise LookFitError(f"could not read the size of {path}: {res.stderr[-200:]}") from None


def _decode(
    path: str, width: int, height: int, crop_aspect: float | None = None, sub: int = 1
) -> tuple[list[RGB], list[float]]:
    """Area-average ``path`` onto ``width`` x ``height`` cells.

    Returns one RGB (0..1) per cell and the luma standard deviation inside each cell (0 when
    ``sub`` is 1).  With ``sub`` > 1 the image is decoded ``sub`` times finer and each cell is the
    mean of a ``sub`` x ``sub`` block, which is what makes the spread measurable.
    """
    ffmpeg = proc.which_tool("ffmpeg")
    if not ffmpeg:
        raise LookFitError("ffmpeg was not found; install it (macOS: brew install ffmpeg).")
    dw, dh = width * sub, height * sub
    chain = ["format=rgb48le"]
    if crop_aspect:
        chain.append(f"crop='min(iw,ih*{crop_aspect:.6f})':'min(ih,iw/{crop_aspect:.6f})'")
    chain.append(f"scale={dw}:{dh}:flags=area")
    with tempfile.TemporaryDirectory(prefix="cutmaster-lookfit-") as tmp:
        out = os.path.join(tmp, "cells.rgb")
        res = proc.safe_run(
            proc.ffmpeg_cmd(
                "-y", "-i", str(path), "-frames:v", "1", "-vf", ",".join(chain),
                "-f", "rawvideo", "-pix_fmt", "rgb48le", out,
                ffmpeg=ffmpeg,
            ),
            timeout=60,
        )  # fmt: skip
        if not res.ok or not os.path.isfile(out):
            raise LookFitError(f"ffmpeg could not decode {path}: {res.stderr[-300:]}")
        with open(out, "rb") as fh:
            data = fh.read()
    need = dw * dh * 6
    if len(data) < need:
        raise LookFitError(f"decoded {len(data)} bytes from {path}, expected {need}")
    vals = struct.unpack(f"<{dw * dh * 3}H", data[:need])
    k = 1.0 / 65535.0
    if sub == 1:
        cells = [(vals[i] * k, vals[i + 1] * k, vals[i + 2] * k) for i in range(0, len(vals), 3)]
        return cells, [0.0] * len(cells)
    cells, spreads = [], []
    n = sub * sub
    for cy in range(height):
        for cx in range(width):
            sr = sg = sb = sy = syy = 0.0
            for dy in range(sub):
                base = ((cy * sub + dy) * dw + cx * sub) * 3
                for dx in range(sub):
                    r, g, b = (
                        vals[base + dx * 3] * k,
                        vals[base + dx * 3 + 1] * k,
                        vals[base + dx * 3 + 2] * k,
                    )
                    sr += r
                    sg += g
                    sb += b
                    y = _LUMA[0] * r + _LUMA[1] * g + _LUMA[2] * b
                    sy += y
                    syy += y * y
            mean_y = sy / n
            cells.append((sr / n, sg / n, sb / n))
            spreads.append(math.sqrt(max(0.0, syy / n - mean_y * mean_y)))
    return cells, spreads


@dataclass
class Grid:
    """The raw and reference images pooled onto one grid."""

    width: int
    height: int
    raw: list[RGB]
    ref: list[RGB]
    notes: list[str]
    weights: list[float]

    @property
    def pairs(self) -> Pairs:
        return list(zip(self.raw, self.ref, strict=True))

    def split(self, parity: int) -> tuple[Pairs, list[float]]:
        """The cells of one checkerboard colour (0 or 1) and their weights: a hold-out split."""
        keep = [
            i for i in range(len(self.raw)) if ((i % self.width) + (i // self.width)) % 2 == parity
        ]
        return [(self.raw[i], self.ref[i]) for i in keep], [self.weights[i] for i in keep]


def pool_pair(
    raw_path: str, ref_path: str, long_edge: int = DEFAULT_LONG_EDGE, sub: int = 1
) -> Grid:
    """Decode both images onto the raw frame's grid.

    The reference is centre-cropped to the raw aspect when the two differ by more than 3 %
    (a note says so), then stretched to the grid.  With ``sub`` > 1 each cell also gets a weight
    from how flat it is in both images (``1 / (1 + (luma spread / 0.08) ** 2)`` for each): a cell
    that straddles an edge or a line of text averages colours the grade treats separately, and a
    reference that moved an edge by a few pixels disagrees there, so such cells count for little.
    """
    rw, rh = image_size(raw_path)
    fw, fh = image_size(ref_path)
    aspect = rw / rh
    if aspect >= 1:
        width, height = long_edge, max(4, round(long_edge / aspect))
    else:
        width, height = max(4, round(long_edge * aspect)), long_edge
    notes: list[str] = []
    crop = None
    if abs((fw / fh) / aspect - 1) > _ASPECT_TOLERANCE:
        crop = aspect
        notes.append(
            f"reference is {fw}x{fh} and the raw frame {rw}x{rh}: the reference was centre-cropped "
            "to the raw aspect before pooling; if the model reframed, the pairs are not aligned"
        )
    raw, raw_spread = _decode(raw_path, width, height, None, sub)
    ref, ref_spread = _decode(ref_path, width, height, crop, sub)
    weights = [
        1.0 / ((1.0 + (a / _FLAT) ** 2) * (1.0 + (b / _FLAT) ** 2))
        for a, b in zip(raw_spread, ref_spread, strict=True)
    ]
    return Grid(width, height, raw, ref, notes, weights)


# ---------------------------------------------------------------------------
# Colour maths
# ---------------------------------------------------------------------------


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else 1.0 if v > 1.0 else v


@dataclass(frozen=True)
class CDL:
    """An ASC CDL: per-channel slope, offset, power and one saturation."""

    slope: RGB = (1.0, 1.0, 1.0)
    offset: RGB = (0.0, 0.0, 0.0)
    power: RGB = (1.0, 1.0, 1.0)
    saturation: float = 1.0

    def params(self) -> list[float]:
        return [*self.slope, *self.offset, *self.power, self.saturation]

    @staticmethod
    def from_params(p: list[float]) -> CDL:
        return CDL(tuple(p[0:3]), tuple(p[3:6]), tuple(p[6:9]), p[9])  # type: ignore[arg-type]

    def apply(self, rgb: RGB) -> RGB:
        return _cdl(self.params(), rgb)

    def as_resolve(self) -> dict:
        """The three triples and saturation as ``SetCDL`` spells them (no ``NodeIndex``)."""

        def triple(v):
            return " ".join(f"{round(x, 4):g}" for x in v)

        return {
            "Slope": triple(self.slope),
            "Offset": triple(self.offset),
            "Power": triple(self.power),
            "Saturation": f"{round(self.saturation, 4):g}",
        }

    def to_dict(self) -> dict:
        return {
            "slope": [round(x, 4) for x in self.slope],
            "offset": [round(x, 4) for x in self.offset],
            "power": [round(x, 4) for x in self.power],
            "saturation": round(self.saturation, 4),
        }


def _cdl(p: list[float], rgb: RGB) -> RGB:
    out = []
    for c in range(3):
        v = _clamp01(rgb[c] * p[c] + p[3 + c])
        out.append(v ** p[6 + c] if v > 0.0 else 0.0)
    luma = _LUMA[0] * out[0] + _LUMA[1] * out[1] + _LUMA[2] * out[2]
    s = p[9]
    return (
        _clamp01(luma + s * (out[0] - luma)),
        _clamp01(luma + s * (out[1] - luma)),
        _clamp01(luma + s * (out[2] - luma)),
    )


def _lab(rgb: RGB) -> tuple[float, float, float]:
    """sRGB code values to CIE Lab (D65); an approximation for Rec.709 display values."""

    def lin(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (lin(c) for c in rgb)
    x = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883

    def f(t):
        return t ** (1 / 3) if t > 216 / 24389 else (24389 / 27 * t + 16) / 116

    fx, fy, fz = f(x), f(y), f(z)
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def error_report(
    predicted: list[RGB], target: list[RGB], weights: list[float] | None = None
) -> dict:
    """Closeness of two colour lists: 8-bit RGB mean abs / RMS / p95 and CIE76 delta E mean / p95.

    With ``weights`` (from ``Grid.weights``) it adds the RMS and mean delta E over the *flat* cells
    only (weight at least 0.5), where the pooled colours are trustworthy: ``flat_samples``,
    ``rms_8bit_flat``, ``delta_e_mean_flat``.
    """
    n = len(predicted)
    if n == 0 or n != len(target):
        raise LookFitError("error_report needs two non-empty lists of the same length")
    abs_sum = sq_sum = 0.0
    dists, des = [], []
    for a, b in zip(predicted, target, strict=True):
        d = [(a[c] - b[c]) * 255.0 for c in range(3)]
        abs_sum += sum(abs(x) for x in d)
        sq_sum += sum(x * x for x in d)
        dists.append(math.sqrt(sum(x * x for x in d)))
        la, lb = _lab(a), _lab(b)
        des.append(math.sqrt(sum((la[c] - lb[c]) ** 2 for c in range(3))))

    def p95(v):
        return sorted(v)[min(len(v) - 1, int(0.95 * len(v)))]

    report = {
        "samples": n,
        "mae_8bit": round(abs_sum / (3 * n), 3),
        "rms_8bit": round(math.sqrt(sq_sum / (3 * n)), 3),
        "p95_rgb_distance_8bit": round(p95(dists), 3),
        "delta_e_mean": round(sum(des) / n, 3),
        "delta_e_p95": round(p95(des), 3),
    }
    if weights is not None:
        flat = [i for i, w in enumerate(weights) if w >= 0.5]
        if flat:
            report["flat_samples"] = len(flat)
            report["rms_8bit_flat"] = round(
                math.sqrt(sum(dists[i] ** 2 for i in flat) / (3 * len(flat))), 3
            )
            report["delta_e_mean_flat"] = round(sum(des[i] for i in flat) / len(flat), 3)
    return report


# ---------------------------------------------------------------------------
# CDL fit
# ---------------------------------------------------------------------------

_LOWER = [0.05] * 3 + [-0.5] * 3 + [0.2] * 3 + [0.0]
_UPPER = [4.0] * 3 + [0.5] * 3 + [4.0] * 3 + [3.0]
_HUBER = 0.03  # per-cell RGB distance (0..1 scale) beyond which a cell is down-weighted


def _solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve ``a x = b`` by Gaussian elimination with partial pivoting."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-14:
            raise LookFitError("singular system in the CDL fit")
        m[col], m[piv] = m[piv], m[col]
        for r in range(col + 1, n):
            f = m[r][col] / m[col][col]
            if f:
                for c in range(col, n + 1):
                    m[r][c] -= f * m[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][c] * x[c] for c in range(r + 1, n))) / m[r][r]
    return x


def _residuals(p: list[float], pairs: Pairs) -> list[float]:
    res: list[float] = []
    for raw, ref in pairs:
        out = _cdl(p, raw)
        res.extend((out[0] - ref[0], out[1] - ref[1], out[2] - ref[2]))
    return res


def _initial(pairs: Pairs, w: list[float]) -> list[float]:
    """Per-channel weighted mean/std match (slope, offset); power 1; saturation 1."""
    n = sum(w)
    p = [1.0] * 3 + [0.0] * 3 + [1.0] * 3 + [1.0]
    for c in range(3):
        ma = sum(wi * a[c] for wi, (a, _) in zip(w, pairs, strict=True)) / n
        mb = sum(wi * b[c] for wi, (_, b) in zip(w, pairs, strict=True)) / n
        va = sum(wi * (a[c] - ma) ** 2 for wi, (a, _) in zip(w, pairs, strict=True)) / n
        vb = sum(wi * (b[c] - mb) ** 2 for wi, (_, b) in zip(w, pairs, strict=True)) / n
        slope = math.sqrt(vb / va) if va > 1e-8 else 1.0
        p[c] = min(max(slope, 0.2), 3.0)
        p[3 + c] = min(max(mb - p[c] * ma, -0.4), 0.4)
    return p


def fit_cdl(pairs: Pairs, weights: list[float] | None = None, iterations: int = 60) -> CDL:
    """Robust least-squares ASC CDL taking each raw colour to its reference colour.

    ``weights`` (one per pair, default all 1) scale each cell; Huber weights on top reduce
    cells that stay far off, which are more likely changed content than colour.
    """
    if len(pairs) < 12:
        raise LookFitError("need at least 12 colour pairs to fit a CDL")
    base = list(weights) if weights is not None else [1.0] * len(pairs)
    p = _initial(pairs, base)
    lam = 1e-2
    weights = list(base)

    def cost(params, w):
        r = _residuals(params, pairs)
        return sum(w[i // 3] * r[i] * r[i] for i in range(len(r))), r

    best, r = cost(p, weights)
    for it in range(iterations):
        if it % 5 == 0:  # Huber reweighting, refreshed as the fit settles
            weights = [
                base[i]
                * min(1.0, _HUBER / max(1e-9, math.sqrt(sum(r[3 * i + c] ** 2 for c in range(3)))))
                for i in range(len(pairs))
            ]
            best, r = cost(p, weights)
        jac_cols = []
        for k in range(10):
            step = 1e-4
            q = p[:]
            q[k] += step
            rq = _residuals(q, pairs)
            jac_cols.append([(rq[i] - r[i]) / step for i in range(len(r))])
        jtj = [[0.0] * 10 for _ in range(10)]
        jtr = [0.0] * 10
        for i in range(len(r)):
            w = weights[i // 3]
            if w == 0.0:
                continue
            row = [jac_cols[k][i] for k in range(10)]
            for a in range(10):
                if row[a] == 0.0:
                    continue
                wa = w * row[a]
                jtr[a] += wa * r[i]
                for b in range(a, 10):
                    jtj[a][b] += wa * row[b]
        for a in range(10):
            for b in range(a):
                jtj[a][b] = jtj[b][a]
        improved = False
        for _ in range(8):
            damped = [row[:] for row in jtj]
            for a in range(10):
                damped[a][a] += lam * (jtj[a][a] + 1e-9)
            try:
                delta = _solve(damped, [-v for v in jtr])
            except LookFitError:
                lam *= 10
                continue
            trial = [min(max(p[k] + delta[k], _LOWER[k]), _UPPER[k]) for k in range(10)]
            trial_cost, trial_r = cost(trial, weights)
            if trial_cost < best:
                shrink = (best - trial_cost) / max(best, 1e-12)
                p, best, r = trial, trial_cost, trial_r
                lam = max(lam / 3, 1e-7)
                improved = True
                break
            lam *= 4
        if not improved or shrink < 1e-7:
            break
    return CDL.from_params(p)


# ---------------------------------------------------------------------------
# 3D LUT fit
# ---------------------------------------------------------------------------


@dataclass
class Lut3D:
    """A 3D LUT of ``size`` ** 3 RGB nodes, red varying fastest (the ``.cube`` order)."""

    size: int
    nodes: list[RGB]

    def apply(self, rgb: RGB) -> RGB:
        n = self.size
        pos = [_clamp01(c) * (n - 1) for c in rgb]
        i0 = [min(int(p), n - 2) for p in pos]
        f = [pos[k] - i0[k] for k in range(3)]
        acc = [0.0, 0.0, 0.0]
        for corner in range(8):
            dr, dg, db = corner & 1, (corner >> 1) & 1, (corner >> 2) & 1
            w = (f[0] if dr else 1 - f[0]) * (f[1] if dg else 1 - f[1]) * (f[2] if db else 1 - f[2])
            if w == 0.0:
                continue
            node = self.nodes[(i0[0] + dr) + n * ((i0[1] + dg) + n * (i0[2] + db))]
            acc[0] += w * node[0]
            acc[1] += w * node[1]
            acc[2] += w * node[2]
        return acc[0], acc[1], acc[2]

    def to_cube(self, title: str = "CutMaster look") -> str:
        lines = [
            f'TITLE "{title}"',
            f"LUT_3D_SIZE {self.size}",
            "DOMAIN_MIN 0.0 0.0 0.0",
            "DOMAIN_MAX 1.0 1.0 1.0",
        ]
        lines.extend(f"{r:.6f} {g:.6f} {b:.6f}" for r, g, b in self.nodes)
        return "\n".join(lines) + "\n"


def lut_from_function(fn, size: int = 17) -> Lut3D:
    """Sample ``fn(rgb) -> rgb`` on a ``size`` ** 3 grid."""
    step = 1.0 / (size - 1)
    return Lut3D(
        size,
        [
            fn((r * step, g * step, b * step))
            for b in range(size)
            for g in range(size)
            for r in range(size)
        ],
    )


def parse_cube(text: str) -> Lut3D:
    """Read a 3D ``.cube`` file (domain 0..1)."""
    size, nodes = 0, []
    for line in text.splitlines():
        parts = line.split()
        if (
            not parts
            or parts[0].startswith("#")
            or parts[0] in ("TITLE", "DOMAIN_MIN", "DOMAIN_MAX")
        ):
            continue
        if parts[0] == "LUT_3D_SIZE":
            size = int(parts[1])
        elif len(parts) == 3:
            nodes.append((float(parts[0]), float(parts[1]), float(parts[2])))
    if not size or len(nodes) != size**3:
        raise LookFitError(f"not a 3D .cube file: size {size}, {len(nodes)} nodes")
    return Lut3D(size, nodes)


def compose(inner: Lut3D, outer: Lut3D) -> Lut3D:
    """One LUT equal to ``inner`` followed by ``outer`` (for a second pass on the residual)."""
    return lut_from_function(lambda rgb: outer.apply(inner.apply(rgb)), inner.size)


def _blur(grid: list[float], n: int, passes: int) -> list[float]:
    """Separable [1 2 1]/4 blur of an ``n`` ** 3 scalar grid (edges clamp)."""
    strides = (1, n, n * n)
    for _ in range(passes):
        for stride in strides:
            nxt = grid[:]
            for idx in range(n**3):
                coord = (idx // stride) % n
                lo = idx - stride if coord > 0 else idx
                hi = idx + stride if coord < n - 1 else idx
                nxt[idx] = 0.25 * grid[lo] + 0.5 * grid[idx] + 0.25 * grid[hi]
            grid = nxt
    return grid


def fit_lut(
    pairs: Pairs,
    size: int = 17,
    prior: CDL | None = None,
    blur_passes: int = 2,
    shrink: float = 0.6,
    weights: list[float] | None = None,
) -> Lut3D:
    """CDL prior plus a smoothed residual: ``LUT(x) = prior(x) + splat-blur(ref - prior(raw))``.

    Each pair adds its residual to the 8 nodes around its raw colour (trilinear weights, scaled
    down for cells the prior already misses by a lot, which are more likely changed content).  The
    weight and the weighted residual grids are blurred, and ``shrink`` is the sample weight that
    pulls a node back to the prior where little data is near.  ``weights`` (one per pair) scale
    each cell's pull.
    """
    prior = prior or fit_cdl(pairs, weights)
    n = size
    den = [0.0] * n**3
    num = [[0.0] * n**3 for _ in range(3)]
    cell_w = weights if weights is not None else [1.0] * len(pairs)
    for (raw, ref), wc in zip(pairs, cell_w, strict=True):
        base = prior.apply(raw)
        res = [ref[c] - base[c] for c in range(3)]
        dist = math.sqrt(sum(x * x for x in res))
        w_cell = wc * min(1.0, 0.05 / max(dist, 1e-9))
        pos = [_clamp01(c) * (n - 1) for c in raw]
        i0 = [min(int(p), n - 2) for p in pos]
        f = [pos[k] - i0[k] for k in range(3)]
        for corner in range(8):
            dr, dg, db = corner & 1, (corner >> 1) & 1, (corner >> 2) & 1
            w = (f[0] if dr else 1 - f[0]) * (f[1] if dg else 1 - f[1]) * (f[2] if db else 1 - f[2])
            if w == 0.0:
                continue
            idx = (i0[0] + dr) + n * ((i0[1] + dg) + n * (i0[2] + db))
            den[idx] += w * w_cell
            for c in range(3):
                num[c][idx] += w * w_cell * res[c]
    den = _blur(den, n, blur_passes)
    num = [_blur(g, n, blur_passes) for g in num]
    step = 1.0 / (n - 1)
    nodes: list[RGB] = []
    for b in range(n):
        for g in range(n):
            for r in range(n):
                idx = r + n * (g + n * b)
                base = prior.apply((r * step, g * step, b * step))
                k = 1.0 / (den[idx] + shrink)
                nodes.append(tuple(_clamp01(base[c] + num[c][idx] * k) for c in range(3)))  # type: ignore[arg-type]
    return Lut3D(n, nodes)


# ---------------------------------------------------------------------------
# The whole fit, and the "is it still the same picture" report
# ---------------------------------------------------------------------------


def structure_report(raw_path: str, ref_path: str, long_edge: int = 192) -> dict:
    """Did the reference stay the same picture, so that a colour fit means something?

    Pools both images onto one grid and reports ``luma_corr`` (Pearson, tone-tolerant),
    ``edge_corr`` (Pearson of gradient magnitude: detail moved or lost shows here),
    ``sharpness_ratio`` (reference gradient energy over raw; below 1 the model softened it),
    sizes and ``aspect_mismatch``, and ``colour_only`` (a conservative yes/no) with ``concerns``.
    """
    grid = pool_pair(raw_path, ref_path, long_edge)
    w, h = grid.width, grid.height

    def luma(cells):
        return [_LUMA[0] * c[0] + _LUMA[1] * c[1] + _LUMA[2] * c[2] for c in cells]

    def edges(y):
        out = []
        for j in range(h - 1):
            for i in range(w - 1):
                v = y[j * w + i]
                out.append(abs(y[j * w + i + 1] - v) + abs(y[(j + 1) * w + i] - v))
        return out

    def pearson(a, b):
        n = len(a)
        ma, mb = sum(a) / n, sum(b) / n
        cov = sum((x - ma) * (y - mb) for x, y in zip(a, b, strict=True))
        va = sum((x - ma) ** 2 for x in a)
        vb = sum((y - mb) ** 2 for y in b)
        return cov / math.sqrt(va * vb) if va > 1e-12 and vb > 1e-12 else 0.0

    ya, yb = luma(grid.raw), luma(grid.ref)
    ea, eb = edges(ya), edges(yb)
    rw, rh = image_size(raw_path)
    fw, fh = image_size(ref_path)
    report = {
        "raw_size": [rw, rh],
        "reference_size": [fw, fh],
        "aspect_mismatch": abs((fw / fh) / (rw / rh) - 1) > _ASPECT_TOLERANCE,
        "luma_corr": round(pearson(ya, yb), 4),
        "edge_corr": round(pearson(ea, eb), 4),
        "sharpness_ratio": round(sum(eb) / max(sum(ea), 1e-12), 3),
    }
    concerns = list(grid.notes)
    if report["luma_corr"] < 0.9:
        concerns.append("luma structure differs: the picture was probably recomposed or relit")
    if report["edge_corr"] < 0.6:
        concerns.append("edges do not line up: detail moved or the framing changed")
    if report["sharpness_ratio"] < 0.7:
        concerns.append("the reference is much softer than the raw frame")
    if report["sharpness_ratio"] > 1.4:
        concerns.append("the reference has added detail or noise")
    report["concerns"] = concerns
    report["colour_only"] = not concerns
    return report


def fit_look(
    raw_path: str, ref_path: str, *, long_edge: int = DEFAULT_LONG_EDGE, lut_size: int = 17
) -> dict:
    """Fit a CDL and a LUT to a (raw, reference) pair and report the residual error of each.

    Returns ``cdl`` (the object, with ``cdl_dict``), ``lut`` (the object), and ``report``:
    grid size, ``baseline`` (raw against reference), ``cdl`` and ``lut`` error on all cells, and
    ``holdout`` (each model refitted on one checkerboard half and measured on the other half, to
    show how much the LUT is memorising).  Error keys are those of :func:`error_report`.
    """
    grid = pool_pair(raw_path, ref_path, long_edge, _SUB)
    pairs, w = grid.pairs, grid.weights
    cdl = fit_cdl(pairs, w)
    lut = fit_lut(pairs, lut_size, cdl, weights=w)
    raws = grid.raw

    holdout = {}
    (train, w_train), (test, w_test) = grid.split(0), grid.split(1)
    if len(train) >= 12 and len(test) >= 12:
        h_cdl = fit_cdl(train, w_train)
        h_lut = fit_lut(train, lut_size, h_cdl, weights=w_train)
        refs = [b for _, b in test]
        holdout = {
            "baseline": error_report([a for a, _ in test], refs, w_test),
            "cdl": error_report([h_cdl.apply(a) for a, _ in test], refs, w_test),
            "lut": error_report([h_lut.apply(a) for a, _ in test], refs, w_test),
        }
    report = {
        "grid": [grid.width, grid.height],
        "samples": len(pairs),
        "baseline": error_report(raws, grid.ref, w),
        "cdl": error_report([cdl.apply(c) for c in raws], grid.ref, w),
        "lut": error_report([lut.apply(c) for c in raws], grid.ref, w),
        "holdout": holdout,
        "notes": grid.notes,
    }
    return {"cdl": cdl, "lut": lut, "report": report}


def measure(a_path: str, b_path: str, long_edge: int = DEFAULT_LONG_EDGE) -> dict:
    """Colour difference between two images on the fitting grid (``error_report`` keys, with the flat-cell numbers)."""
    grid = pool_pair(a_path, b_path, long_edge, _SUB)
    return error_report(grid.raw, grid.ref, grid.weights)


def model_vs_image(
    model, raw_path: str, image_path: str, long_edge: int = DEFAULT_LONG_EDGE
) -> dict:
    """How closely ``model`` (a ``CDL`` or ``Lut3D``) predicts ``image_path`` from ``raw_path``.

    Used on the frame Resolve exported after a grade was applied: it says whether Resolve did what the
    fit assumed (the ``error_report`` keys, with the flat-cell numbers).
    """
    grid = pool_pair(raw_path, image_path, long_edge, _SUB)
    return error_report([model.apply(c) for c in grid.raw], grid.ref, grid.weights)
