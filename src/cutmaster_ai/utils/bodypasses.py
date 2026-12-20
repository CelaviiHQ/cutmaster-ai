"""Write the rendered passes of a 3D body fit as clips, and the digital-double contact sheet.

``utils/bodyfit.py`` holds the fits, ``utils/bodyrender.py`` draws one frame; this module walks the
range, draws every visible person each frame (nearest on top) and streams the result to
``utils.matte`` (ProRes 4444 with alpha, the same size, frame rate and timecode as the source, so
``cutmaster_place_matte`` puts each pass on the track above the shot).

Passes (route R1 of the rotomation plan):

``shadow``   black with alpha: the body's shadow on the fitted ground plane, lit by ``light``.
``double``   the grey mesh with alpha (the digital double, the review artefact).
``holdout``  the body silhouette as a matte (white where the body is), for a title or graphic that
             should pass behind the person.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Callable, Iterator, Sequence

from ..errors import InvalidAddress
from . import bodyfit, bodyrender, matte
from .lazy_numpy import np

__all__ = [
    "DEFAULT_LIGHT",
    "DEFAULT_PASSES",
    "PASSES",
    "double_sheet",
    "parse_light",
    "parse_passes",
    "render_clips",
]

PASSES = ("shadow", "double", "holdout")
DEFAULT_PASSES = PASSES
DEFAULT_LIGHT = {"azimuth": 30.0, "elevation": 50.0, "opacity": 0.6}


def parse_passes(passes) -> list[str]:
    """The passes asked for, in render order, without repeats. None or empty means the defaults."""
    if passes is None or passes == "" or passes == []:
        return list(DEFAULT_PASSES)
    if isinstance(passes, str):
        passes = [p for p in passes.replace(",", " ").split() if p]
    if not isinstance(passes, list | tuple):
        raise InvalidAddress(f"passes must be a list such as ['double', 'shadow'], got {passes!r}")
    passes = [p.strip().lower() if isinstance(p, str) else p for p in passes]
    bad = [p for p in passes if p not in PASSES]
    if bad:
        raise InvalidAddress(
            f"unknown pass {bad[0]!r}; the passes are {list(PASSES)}. (normals and a 3D skeleton are "
            "not in this slice; the 2D skeleton is overlay='skeleton' with the default model)"
        )
    return [p for p in PASSES if p in passes]


def parse_light(light) -> dict:
    """``{azimuth, elevation, opacity}`` from ``{"azimuth": deg, "elevation": deg}``.

    Azimuth runs clockwise seen from above: 0 is a lamp on the camera's side (the shadow falls behind the
    person), 90 a lamp on the right of the frame (shadow to the left), 180 behind the person (shadow
    towards the camera). Elevation is the lamp's height over the ground: 90 overhead, 10 a low sun.
    """
    out = dict(DEFAULT_LIGHT)
    if light in (None, "", {}):
        return out
    if not isinstance(light, dict):
        raise InvalidAddress(
            f"light must be an object like {{'azimuth': 30, 'elevation': 50}}, got {light!r}"
        )
    unknown = set(light) - set(out)
    if unknown:
        raise InvalidAddress(
            f"unknown light key(s) {sorted(unknown)}; use azimuth, elevation, opacity"
        )
    for key, (lo, hi) in {
        "azimuth": (-360.0, 360.0),
        "elevation": (5.0, 90.0),
        "opacity": (0.05, 1.0),
    }.items():
        if key in light:
            v = light[key]
            if isinstance(v, bool) or not isinstance(v, int | float) or not lo <= float(v) <= hi:
                raise InvalidAddress(
                    f"light.{key} must be a number from {lo:g} to {hi:g}, got {v!r}"
                )
            out[key] = float(v)
    return out


def _visible(fits: Sequence[bodyfit.BodyFit], frame: int) -> list[tuple[bodyfit.BodyFit, int]]:
    out = []
    for fit in fits:
        k = frame - fit.span[0]
        if 0 <= k < len(fit.ok) and fit.ok[k]:
            out.append((fit, k))
    return out


def _centre(width: int, height: int) -> tuple[float, float]:
    return (width / 2.0, height / 2.0)


def _over(acc_p, acc_a, rgba):
    """Straight-alpha ``rgba`` (uint8) over a premultiplied float accumulator, in place."""
    a = rgba[..., 3:4].astype(np.float32) / 255.0
    acc_p *= 1.0 - a
    acc_p += rgba[..., :3].astype(np.float32) * a
    acc_a *= 1.0 - a
    acc_a += a


def _plane_ready(fits) -> dict | None:
    for fit in fits:
        if bodyfit.floor_usable(fit.ground):
            return fit.ground
    return None


class _LampCache:
    """The direction the light travels for each person: a shot's floor sets which way is up, and a cut
    can change the camera, so every fit uses its own floor's normal."""

    def __init__(self, light: dict):
        self.light = light
        self._by_normal: dict[tuple, object] = {}

    def __call__(self, fit: bodyfit.BodyFit):
        key = tuple(fit.ground["normal"])
        if key not in self._by_normal:
            self._by_normal[key] = bodyfit.light_direction(
                key, self.light["azimuth"], self.light["elevation"]
            )
        return self._by_normal[key]


def _shadow_caster(fit: bodyfit.BodyFit, k: int, up) -> object:
    """The body of frame ``k`` moved along the floor's normal so its lowest point sits on the plane."""
    v = fit.world_verts(k)
    if fit.snap is not None:
        v = v + float(fit.snap[k]) * np.asarray(up)[None, :]
    return v


def render_clips(
    fits: Sequence[bodyfit.BodyFit],
    *,
    width: int,
    height: int,
    faces,
    fps: float,
    count: int,
    start_tc: str,
    out_dir: str,
    stem: str,
    passes: Sequence[str],
    light: dict,
    progress: Callable[[float, str], None] | None = None,
) -> dict:
    """Render ``passes`` for every frame ``0..count-1`` and write one clip per pass.

    Returns ``{pass: {path, frames, size, start_timecode, readback, seconds_per_frame, ...}}``. When a pass
    fails the clips of the passes before it are removed and the error is raised.
    ``progress(share, stage)`` is called with the share (0..1) of all the passes done.
    """
    results: dict[str, dict] = {}
    if not passes:
        return results
    plane = _plane_ready(fits)
    if "shadow" in passes and plane is None:
        raise InvalidAddress("no ground plane could be fitted, so there is no shadow to render")
    renderer = bodyrender.BodyRenderer(width, height, faces)
    focal_of = {id(f): float(np.median(f.focal[f.ok])) if f.ok.any() else 1000.0 for f in fits}
    centre = _centre(width, height)
    empty4 = np.zeros((height, width, 4), np.uint8)
    empty1 = np.zeros((height, width), np.uint8)
    lamp = _LampCache(light)
    done = 0
    total = len(passes) * count
    seconds: dict[str, float] = {}

    def tick(stage):
        nonlocal done
        done += 1
        if progress and done % 4 == 0:
            progress(done / total, stage)

    def shadow_frames() -> Iterator:
        for f in range(count):
            tick("rendering the shadow")
            vis = _visible(fits, f)
            if not vis:
                yield empty4
                continue
            sh = np.zeros((height, width), np.uint8)
            for fit, k in vis:
                if not bodyfit.floor_usable(fit.ground):
                    continue
                m = renderer.shadow(
                    _shadow_caster(fit, k, fit.ground["normal"]),
                    focal_of[id(fit)],
                    fit.ground["normal"],
                    fit.ground["d"],  # this person's own floor height (see bodyfit.fit_ground)
                    lamp(fit),
                    centre,
                    opacity=light["opacity"],
                )
                np.maximum(sh, m, out=sh)
            frame = np.zeros((height, width, 4), np.uint8)
            frame[..., 3] = sh
            yield frame

    def double_frames() -> Iterator:
        for f in range(count):
            tick("rendering the digital double")
            vis = sorted(_visible(fits, f), key=lambda fk: -float(fk[0].cam_t[fk[1]][2]))
            if not vis:
                yield empty4
                continue
            acc_p = np.zeros((height, width, 3), np.float32)
            acc_a = np.zeros((height, width, 1), np.float32)
            for fit, k in vis:
                rgba, _sil = renderer.double(fit.world_verts(k), focal_of[id(fit)], centre)
                _over(acc_p, acc_a, rgba)
            rgb = np.where(acc_a > 0, acc_p / np.maximum(acc_a, 1e-6), 0.0)
            yield np.concatenate([np.clip(rgb, 0, 255), acc_a * 255.0], axis=-1).astype(np.uint8)

    def holdout_frames() -> Iterator:
        for f in range(count):
            tick("rendering the holdout")
            vis = _visible(fits, f)
            if not vis:
                yield empty1
                continue
            m = np.zeros((height, width), np.uint8)
            for fit, k in vis:
                np.maximum(
                    m, renderer.silhouette(fit.world_verts(k), focal_of[id(fit)], centre), out=m
                )
            yield m

    import time

    try:
        for name in passes:
            t0 = time.monotonic()
            path = os.path.join(out_dir, f"{stem}-body3d-{name}.mov")
            if name == "holdout":
                written = matte.write_matte(
                    holdout_frames(),
                    path,
                    fps=fps,
                    fmt="prores4444",
                    start_timecode=start_tc,
                    expected_frames=count,
                )
            else:
                gen = shadow_frames() if name == "shadow" else double_frames()
                written = matte.write_rgba(
                    gen, path, fps=fps, start_timecode=start_tc, expected_frames=count
                )
            seconds[name] = time.monotonic() - t0
            results[name] = {
                "path": written["path"],
                "frames": written["frames"],
                "size": [written["width"], written["height"]],
                "start_timecode": written["start_timecode"],
                "alpha": True,
                "readback": written["readback"],
                "seconds_per_frame": round(seconds[name] / max(1, count), 4),
            }
    except BaseException:
        for (
            done_pass
        ) in results.values():  # a later pass failed: leave none of the earlier clips behind
            with contextlib.suppress(OSError):
                os.remove(done_pass["path"])
        raise
    finally:
        renderer.close()
    return results


# ---------------------------------------------------------------------------
# The digital-double contact sheet
# ---------------------------------------------------------------------------


def double_sheet(
    thumbs: dict,
    fits: Sequence[bodyfit.BodyFit],
    scale: tuple[float, float],
    out_path: str,
    *,
    faces,
    source_size: tuple[int, int],
    light: dict,
    show_shadow: bool = True,
    cols: int = 4,
    cell_w: int = 480,
) -> dict:
    """A JPEG of evenly spaced frames with the grey double (and its shadow) over the plate and each
    person numbered, the light written on every cell. ``thumbs`` is ``{frame offset: RGB array}`` at
    the decoded size, ``scale`` the factor from decoded to source pixels."""
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.load_default(size=26)
        small = ImageFont.load_default(size=16)
    except TypeError:
        font = small = ImageFont.load_default()
    frames = sorted(thumbs)
    first = thumbs[frames[0]]
    th, tw = first.shape[:2]
    src_w, _src_h = source_size
    k = tw / float(src_w)
    renderer = bodyrender.BodyRenderer(tw, th, faces)
    plane = _plane_ready(fits)
    lamp = _LampCache(light)
    cells, legend = [], []
    try:
        for n, f in enumerate(frames):
            plate = thumbs[f].astype(np.float32)
            present = []
            vis = sorted(_visible(fits, f), key=lambda fk: -float(fk[0].cam_t[fk[1]][2]))
            if show_shadow and plane is not None:
                sh = np.zeros((th, tw), np.uint8)
                for fit, kk in vis:
                    if not bodyfit.floor_usable(fit.ground):
                        continue
                    m = renderer.shadow(
                        _shadow_caster(fit, kk, fit.ground["normal"]),
                        float(np.median(fit.focal[fit.ok])) * k,
                        fit.ground["normal"],
                        fit.ground["d"],
                        lamp(fit),
                        None,
                        opacity=light["opacity"],
                        taps=8,
                    )
                    np.maximum(sh, m, out=sh)
                plate *= 1.0 - sh[..., None].astype(np.float32) / 255.0
            tops = []
            for fit, kk in vis:
                focal = float(np.median(fit.focal[fit.ok])) * k
                rgba, _ = renderer.double(fit.world_verts(kk), focal, None)
                a = rgba[..., 3:4].astype(np.float32) / 255.0 * 0.82
                plate = plate * (1.0 - a) + rgba[..., :3].astype(np.float32) * a
                ys = np.flatnonzero(rgba[..., 3].max(axis=1) > 0)
                xs = np.flatnonzero(rgba[..., 3].max(axis=0) > 0)
                if len(ys) and len(xs):
                    tops.append((fit.number, float(xs.mean()), float(ys[0])))
                present.append(fit.number)
            im = Image.fromarray(np.clip(plate, 0, 255).astype(np.uint8))
            draw = ImageDraw.Draw(im, "RGBA")
            for number, cx, top in tops:
                tx, ty = cx - 10, max(2.0, top - 40)
                draw.rectangle([tx - 4, ty - 2, tx + 24, ty + 30], fill=(0, 0, 0, 190))
                draw.text((tx, ty), str(number), fill=(255, 214, 0, 255), font=font)
            label = f"frame {f}   light az {light['azimuth']:g} el {light['elevation']:g}"
            draw.text((8, im.height - 26), label, fill=(255, 255, 255, 255), font=small)
            cells.append(im.resize((cell_w, max(2, round(im.height * cell_w / im.width)))))
            legend.append({"cell": n, "frame": f, "tracks": present})
    finally:
        renderer.close()
    rows = (len(cells) + cols - 1) // cols
    ch = max(c.height for c in cells)
    sheet = Image.new("RGB", (cell_w * min(cols, len(cells)), ch * rows))
    for i, cell in enumerate(cells):
        sheet.paste(cell, ((i % cols) * cell_w, (i // cols) * ch))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sheet.save(out_path, quality=85)
    return {"path": out_path, "cols": cols, "cells": legend}
