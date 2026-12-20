"""Draw the pose of ``utils/pose.py``: overlay frames with alpha, and the contact sheet.

Everything here is pure numpy and Pillow (imported inside the functions): no model, no Resolve.

An overlay is a stream of straight-alpha RGBA frames at the source's size, one per frame of the range,
for ``utils.matte.write_rgba``. Styles:

``skeleton``        bones and joints of every person, one colour per track.
``glow:<joints>``   a soft glowing dot on each named joint (``glow:right_wrist,left_wrist``).
``trail:<joints>``  the same dot with a fading trail of where the joint has been.
``none``            no overlay clip (the pose files and the contact sheet are still written).
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence

from ..errors import InvalidAddress
from .lazy_numpy import np
from .pose import EDGES, JOINTS, MIN_SCORE, BodyTrack, joint_index

__all__ = ["PALETTE", "contact_sheet", "overlay_frames", "parse_overlay"]

#: One colour per track (cycled): bright on both dark and light footage.
PALETTE: tuple[tuple[int, int, int], ...] = (
    (255, 64, 129),
    (0, 229, 255),
    (255, 214, 0),
    (118, 255, 3),
    (224, 64, 251),
    (255, 145, 0),
)
STYLES = ("skeleton", "glow", "trail", "none")
TRAIL_FRAMES = 20


def parse_overlay(spec: str) -> dict:
    """``"skeleton"``, ``"none"``, ``"glow:right_wrist,left_wrist"`` or ``"trail:right_wrist"`` as
    ``{style, joints: [index, ...], names: [...]}``."""
    raw = (spec or "skeleton").strip()
    style, _, rest = raw.partition(":")
    style = style.strip().lower()
    if style not in STYLES:
        raise InvalidAddress(
            f"overlay must be skeleton, none, glow:<joints> or trail:<joints>, got {spec!r}"
        )
    names = [p for p in (s.strip() for s in rest.split(",")) if p]
    if style in ("glow", "trail"):
        if not names:
            raise InvalidAddress(
                f"{style} needs the joints to follow, e.g. {style}:right_wrist (joints: "
                f"{', '.join(JOINTS)})"
            )
        idx = [joint_index(n) for n in names]
    else:
        if names:
            raise InvalidAddress(f"overlay {style!r} takes no joints, got {spec!r}")
        idx = []
    return {"style": style, "joints": idx, "names": [JOINTS[i] for i in idx]}


def _colour(track: BodyTrack) -> tuple[int, int, int]:
    return PALETTE[(track.number - 1) % len(PALETTE)]


def _present(tracks: Sequence[BodyTrack], frame: int):
    """``[(track, row)]`` of the tracks that have a pose on ``frame`` (offset from the range start)."""
    for tr in tracks:
        a, b = tr.span
        if tr.xy is not None and a <= frame <= b and len(tr.xy):
            yield tr, frame - a


def _sprite(radius: float, colour) -> tuple[object, int]:
    """A premultiplied RGBA glow sprite: a coloured Gaussian halo with a white core."""
    r = max(2, int(round(radius * 2.4)))
    ys, xs = np.mgrid[-r : r + 1, -r : r + 1].astype(np.float32)
    d2 = xs * xs + ys * ys
    sigma = max(1.0, radius / 1.6)
    halo = np.exp(-d2 / (2 * sigma * sigma))
    core = np.exp(-d2 / (2 * (sigma * 0.38) ** 2))
    alpha = np.clip(halo * 0.95 + core * 0.6, 0, 1)
    rgb = np.empty((*alpha.shape, 3), np.float32)
    for c in range(3):
        rgb[..., c] = (colour[c] / 255.0) * (1 - core) + core
    pm = np.concatenate([rgb * alpha[..., None], alpha[..., None]], axis=-1)
    return pm.astype(np.float32), r


def _over(acc, sprite, r: int, x: float, y: float, gain: float = 1.0) -> None:
    """Composite a premultiplied ``sprite`` centred at ``(x, y)`` onto premultiplied ``acc``."""
    h, w = acc.shape[:2]
    cx, cy = int(round(x)), int(round(y))
    x0, y0 = max(0, cx - r), max(0, cy - r)
    x1, y1 = min(w, cx + r + 1), min(h, cy + r + 1)
    if x0 >= x1 or y0 >= y1:
        return
    s = sprite[y0 - (cy - r) : y1 - (cy - r), x0 - (cx - r) : x1 - (cx - r)] * gain
    acc[y0:y1, x0:x1] = s + acc[y0:y1, x0:x1] * (1 - s[..., 3:4])


def _to_straight(acc) -> object:
    a = acc[..., 3:4]
    rgb = np.where(a > 1e-6, acc[..., :3] / np.maximum(a, 1e-6), 0.0)
    return (np.concatenate([np.clip(rgb, 0, 1), np.clip(a, 0, 1)], axis=-1) * 255 + 0.5).astype(
        np.uint8
    )


def _bones(layer, tr: BodyTrack, row: int, colour, width: float, scale: float = 1.0) -> None:
    from PIL import ImageDraw

    draw = ImageDraw.Draw(layer)
    xy, cf = tr.xy[row] * scale, tr.conf[row]
    col = (*colour, 255)
    dark = (0, 0, 0, 160)
    for a, b in EDGES:
        if cf[a] >= MIN_SCORE and cf[b] >= MIN_SCORE:
            seg = [tuple(xy[a]), tuple(xy[b])]
            draw.line(seg, fill=dark, width=int(round(width * 1.7)))
    for a, b in EDGES:
        if cf[a] >= MIN_SCORE and cf[b] >= MIN_SCORE:
            draw.line([tuple(xy[a]), tuple(xy[b])], fill=col, width=int(round(width)))
    rad = width * 1.15
    for j in range(17):
        if cf[j] >= MIN_SCORE:
            x, y = xy[j]
            draw.ellipse(
                [x - rad, y - rad, x + rad, y + rad], fill=(255, 255, 255, 255), outline=col
            )


def overlay_frames(
    tracks: Sequence[BodyTrack], width: int, height: int, count: int, overlay: dict
) -> Iterator[object]:
    """Yield ``count`` straight-alpha RGBA frames (``(height, width, 4)`` uint8) of the overlay."""
    from PIL import Image

    style, joints = overlay["style"], overlay["joints"]
    unit = height / 720.0
    sprites = (
        {tr.number: _sprite(max(6.0, 16.0 * unit), _colour(tr)) for tr in tracks}
        if style != "skeleton"
        else {}
    )
    ss = 2 if height <= 1440 else 1  # supersample the line work for smooth edges
    glowing = style != "skeleton"  # only glow and trail need the float accumulation buffer
    for f in range(count):
        acc = np.zeros((height, width, 4), np.float32) if glowing else None
        layer = Image.new("RGBA", (width * ss, height * ss), (0, 0, 0, 0))
        for tr, row in _present(tracks, f):
            colour = _colour(tr)
            if not glowing:
                _bones(layer, tr, row, colour, max(2.0, 3.2 * unit) * ss, ss)
            else:
                sprite, r = sprites[tr.number]
                for j in joints:
                    if tr.conf[row, j] < MIN_SCORE:
                        continue
                    if style == "trail":
                        _trail(layer, tr, row, j, colour, max(2.0, 4.0 * unit) * ss, ss)
                    _over(acc, sprite, r, *tr.xy[row, j])
        line = layer if ss == 1 else layer.resize((width, height), Image.LANCZOS)
        if not glowing:
            yield np.asarray(line)
            continue
        base = Image.fromarray(_to_straight(acc), "RGBA")
        yield np.asarray(Image.alpha_composite(base, line))


def _trail(layer, tr, row, joint, colour, width, scale) -> None:
    from PIL import ImageDraw

    draw = ImageDraw.Draw(layer)
    first = max(0, row - TRAIL_FRAMES)
    pts = [
        (float(tr.xy[i, joint, 0]) * scale, float(tr.xy[i, joint, 1]) * scale)
        for i in range(first, row + 1)
    ]
    n = len(pts)
    for i in range(1, n):
        t = i / max(n - 1, 1)
        draw.line(
            [pts[i - 1], pts[i]],
            fill=(*colour, int(40 + 215 * t * t)),
            width=max(1, int(round(width * (0.25 + 0.75 * t)))),
        )


def contact_sheet(
    thumbs: dict,
    tracks: Sequence[BodyTrack],
    scale: tuple[float, float],
    out_path: str,
    *,
    cols: int = 4,
    cell_w: int = 480,
) -> dict:
    """A JPEG of evenly spaced frames with every skeleton drawn and each track numbered.

    ``thumbs`` is ``{frame offset: RGB array}`` at the decoded size; ``scale`` is ``(kx, ky)``, the
    factor from decoded to source pixels (the tracks are in source pixels). Returns
    ``{path, cols, cells: [{cell, frame, tracks}]}``.
    """
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.load_default(size=26)
        small = ImageFont.load_default(size=16)
    except TypeError:  # Pillow before 10.1 has one size only
        font = small = ImageFont.load_default()
    kx, ky = scale
    frames = sorted(thumbs)
    cells, legend = [], []
    for n, f in enumerate(frames):
        im = Image.fromarray(thumbs[f]).convert("RGBA")
        h = im.height
        layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
        present = []
        for tr, row in _present(tracks, f):
            # joints are in source pixels: bring them to the decoded frame for drawing
            xy = tr.xy[row] / np.array([kx, ky])
            holder = BodyTrack(tr.number, tr.shot, tr.local_id)
            holder.xy, holder.conf, holder.span = xy[None], tr.conf[row][None], (0, 0)
            _bones(layer, holder, 0, _colour(tr), max(3.0, 6.0 * h / 720.0))
            present.append(tr.number)
            ok = [j for j in (0, 1, 2, 5, 6) if tr.conf[row, j] >= MIN_SCORE]
            if ok:
                top = min(float(xy[j, 1]) for j in ok)
                cx = float(np.mean([xy[j, 0] for j in ok]))
                draw = ImageDraw.Draw(layer)
                tx, ty = cx - 10, max(2, top - 44)
                draw.rectangle([tx - 4, ty - 2, tx + 24, ty + 30], fill=(0, 0, 0, 190))
                draw.text((tx, ty), str(tr.number), fill=(*_colour(tr), 255), font=font)
        im = Image.alpha_composite(im, layer).convert("RGB")
        ImageDraw.Draw(im).text((8, im.height - 26), f"frame {f}", fill=(255, 255, 255), font=small)
        cells.append(im.resize((cell_w, max(2, int(round(im.height * cell_w / im.width))))))
        legend.append({"cell": n, "frame": f, "tracks": present})
    rows = (len(cells) + cols - 1) // cols
    ch = max(c.height for c in cells)
    sheet = Image.new("RGB", (cell_w * min(cols, len(cells)), ch * rows))
    for i, cell in enumerate(cells):
        sheet.paste(cell, ((i % cols) * cell_w, (i // cols) * ch))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sheet.save(out_path, quality=85)
    return {"path": out_path, "cols": cols, "cells": legend}
