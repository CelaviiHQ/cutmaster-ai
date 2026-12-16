"""Safe-zone guides for a finished cut (L8-E-027).

``FormatSpec.safe_zones`` says how much of each edge a platform's own interface covers (TikTok and
Reels: 8% top, 18% bottom, 12% right). The Configure screen's "safe zones" option puts a guide
on the cut that shows those bands, so the editor does not park a caption or a face under them.

Why this is not ``InsertGeneratorIntoTimeline``: the ``Insert*IntoTimeline`` family takes no track,
frame or duration and lands on V1, locking the tracks below makes it fail, and a placed generator
cannot be re-targeted. The route that places things where they are wanted is
``AppendToTimeline`` with ``trackIndex`` and ``recordFrame``, which needs a media pool item. So:

1. :func:`render_guide_png` draws the guide as a PNG the size of the format, the unsafe bands
   tinted red and the rest transparent (pure Python, no image library).
2. The PNG is imported once and put on its own small timeline ``CM Safe Zones <format> <w>x<h>``
   (created once, found again by name).
3. That timeline's media pool item is placed on a new video track above the cut, from the cut's
   first frame to its last, with ``append_subclips_with_ranges`` (so the placement is checked
   before it is sent). A guide timeline shorter than the cut is repeated end to end.
4. The placement is read back from the track; the result says whether it landed.

The guide is decoration on a finished cut: nothing in here raises, and a failure is a result
``{"added": 0, "reason": ...}`` for the executor to report, never a failed build.

Status: the geometry, the PNG and the placement arithmetic are tested offline. The Resolve half
has not run on a real Resolve (it is Elioth's at the moment); the live checks it needs are listed
on the lane's E-027 line.
"""

from __future__ import annotations

import logging
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger("cutmaster-ai.cutmaster.safe_zones")

#: RGBA of the tinted unsafe bands: red at about 38% opacity.
GUIDE_RGBA = (255, 40, 40, 96)
TRACK_NAME = "CM Safe Zones"


@dataclass(frozen=True)
class ZoneRect:
    """One unsafe band, in pixels from the top-left of the frame."""

    edge: str  # "top" | "bottom" | "left" | "right"
    x: int
    y: int
    w: int
    h: int


def _bands(spec) -> dict[str, int]:
    z = spec.safe_zones
    return {
        "top": round(spec.height * max(0.0, z.top_pct) / 100.0),
        "bottom": round(spec.height * max(0.0, z.bottom_pct) / 100.0),
        "left": round(spec.width * max(0.0, z.left_pct) / 100.0),
        "right": round(spec.width * max(0.0, z.right_pct) / 100.0),
    }


def has_zones(spec) -> bool:
    """True when the format declares any safe zone."""
    return any(v > 0 for v in _bands(spec).values())


def zone_rects(spec) -> list[ZoneRect]:
    """The unsafe bands of ``spec`` as pixel rectangles (top and bottom span the full width; left
    and right span the height between them). Empty when the format declares none."""
    b = _bands(spec)
    w, h = spec.width, spec.height
    rects = []
    if b["top"]:
        rects.append(ZoneRect("top", 0, 0, w, b["top"]))
    if b["bottom"]:
        rects.append(ZoneRect("bottom", 0, h - b["bottom"], w, b["bottom"]))
    mid_h = h - b["top"] - b["bottom"]
    if b["left"] and mid_h > 0:
        rects.append(ZoneRect("left", 0, b["top"], b["left"], mid_h))
    if b["right"] and mid_h > 0:
        rects.append(ZoneRect("right", w - b["right"], b["top"], b["right"], mid_h))
    return rects


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    body = kind + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def render_guide_png(spec, path: Path | str) -> Path:
    """Write the guide image for ``spec`` (RGBA, ``spec.width`` x ``spec.height``) and return its path."""
    w, h = spec.width, spec.height
    b = _bands(spec)
    tint = bytes(GUIDE_RGBA)
    clear = bytes(4)
    full_row = b"\x00" + tint * w
    mid_row = b"\x00" + tint * b["left"] + clear * (w - b["left"] - b["right"]) + tint * b["right"]
    raw = bytearray()
    for y in range(h):
        raw += full_row if (y < b["top"] or y >= h - b["bottom"]) else mid_row
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
        + _png_chunk(b"IDAT", zlib.compress(bytes(raw), 6))
        + _png_chunk(b"IEND", b"")
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)
    return path


def guide_timeline_name(spec) -> str:
    """Name of the timeline that holds the guide for ``spec`` (one per format and size)."""
    return f"CM Safe Zones {spec.key} {spec.width}x{spec.height}"


def plan_pieces(guide_frames: int, cut_frames: int, start_frame: int) -> list[dict]:
    """Back-to-back pieces of the guide timeline that cover ``cut_frames`` from ``start_frame``.

    Each is ``{"start_frame": 0, "end_frame": n, "record_frame": r}`` (source range of the guide
    timeline, absolute record frame on the cut); the last is shortened to end with the cut.
    """
    if guide_frames <= 0 or cut_frames <= 0:
        return []
    pieces = []
    done = 0
    while done < cut_frames:
        n = min(guide_frames, cut_frames - done)
        pieces.append({"start_frame": 0, "end_frame": n, "record_frame": start_frame + done})
        done += n
    return pieces


def _fail(reason: str, **extra: Any) -> dict:
    return {"added": 0, "reason": reason, **extra}


def _guide_timeline(project, media_pool, spec, png: Path):
    """The guide timeline for ``spec``, created on first use; ``(timeline, created)``."""
    from ... import addressing, compat
    from ...context import restoring_folder, restoring_timeline
    from ...errors import AddressNotFound

    name = guide_timeline_name(spec)
    try:
        return addressing.resolve_timeline(project, name), False
    except AddressNotFound:
        pass

    with restoring_timeline(project), restoring_folder(media_pool):
        items = compat.import_media(media_pool, [str(png)])
        if not items:
            raise RuntimeError(f"Resolve did not import the guide image {png.name}")
        tl = compat.create_timeline_from_clips(media_pool, name, [items[0]])
        if not tl:
            raise RuntimeError(f"Resolve did not create the timeline '{name}'")
    return tl, True


def _add_top_track(new_tl) -> int:
    """Add one video track above every existing one and return its index; raises if it did not appear."""
    before = int(new_tl.GetTrackCount("video") or 0)
    added = new_tl.AddTrack("video")
    after = int(new_tl.GetTrackCount("video") or 0)
    if after != before + 1:
        raise RuntimeError(
            f"AddTrack('video') answered {added!r} and left the video track count at {after} "
            f"(was {before})"
        )
    try:
        named = new_tl.SetTrackName("video", after, TRACK_NAME)
        log.debug("SetTrackName answered %r", named)
    except Exception as exc:  # noqa: BLE001 - a name is a courtesy
        log.debug("could not name the guide track: %s", exc)
    return after


def drop_safe_zones(
    project,
    media_pool,
    new_tl,
    spec,
    *,
    work_dir: Path | str | None = None,
    build: str | None = None,
) -> dict:
    """Put the format's safe-zone guide on a new top video track of ``new_tl`` (see module doc).

    Returns ``{"added": <pieces placed>, "track": <index>, "verified": bool, "guide_timeline":
    name, "pieces": n, ...}``, or ``{"added": 0, "reason": ...}`` when the format declares no zones
    or any step failed. Never raises. The caller holds the Resolve gate (this is a Resolve section).
    """
    if not has_zones(spec):
        return _fail("format declares no safe zones")
    try:
        from ..resolve_ops.subclips import append_subclips_with_ranges

        if work_dir is None:
            from ...resolve import _resolve_safe_dir

            work_dir = _resolve_safe_dir(str(Path.home() / "Documents" / "resolve-exports"))
        png = Path(work_dir) / "cutmaster-guides" / f"{guide_timeline_name(spec)}.png"
        if not png.exists():
            render_guide_png(spec, png)

        guide_tl, created = _guide_timeline(project, media_pool, spec, png)
        guide_item = guide_tl.GetMediaPoolItem()
        if guide_item is None:
            return _fail(
                "the guide timeline has no media pool item", guide_timeline=guide_tl.GetName()
            )
        guide_frames = int(guide_tl.GetEndFrame()) - int(guide_tl.GetStartFrame())

        cut_start = int(new_tl.GetStartFrame())
        cut_frames = int(new_tl.GetEndFrame()) - cut_start
        pieces = plan_pieces(guide_frames, cut_frames, cut_start)
        if not pieces:
            return _fail(
                "the cut or the guide timeline has no length", guide_timeline=guide_tl.GetName()
            )

        track = _add_top_track(new_tl)
        segments = [
            {
                "source_item_id": guide_item.GetUniqueId(),
                "track_index": track,
                "media_type": "video",
                **piece,
            }
            for piece in pieces
        ]
        result = append_subclips_with_ranges(
            project, media_pool, segments, timeline=new_tl, build=build
        )
        if result.get("errors"):
            return _fail(
                "; ".join(result["errors"]), track=track, guide_timeline=guide_tl.GetName()
            )

        placed = new_tl.GetItemListInTrack("video", track) or []
        verified = (
            len(placed) == len(pieces)
            and int(placed[0].GetStart()) == cut_start
            and int(placed[-1].GetEnd()) == cut_start + cut_frames
        )
        if not verified:
            log.warning(
                "safe-zone guide placement did not read back: %d item(s) on V%d, wanted %d "
                "covering %d..%d",
                len(placed), track, len(pieces), cut_start, cut_start + cut_frames,
            )  # fmt: skip
        return {
            "added": len(placed),
            "track": track,
            "verified": verified,
            "pieces": len(pieces),
            "guide_timeline": guide_tl.GetName(),
            "guide_timeline_created": created,
            "guide_frames": guide_frames,
            "cut_frames": cut_frames,
        }
    except Exception as exc:  # noqa: BLE001 - decoration must not fail the build
        log.warning("safe-zone guides not placed: %s: %s", type(exc).__name__, exc)
        return _fail(f"{type(exc).__name__}: {exc}")
