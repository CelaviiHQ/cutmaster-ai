"""Look reference — ask an image model to regrade one frame for an aesthetic (L7-O-011).

``cutmaster_generate_look_reference`` exports a frame of the target clip (bound to the clip's
unique id and an absolute timeline frame, so a moved playhead cannot swap the clip), sends it
with an aesthetic written in words to an image-output Gemini model (the "Nano Banana" family;
the slug is ``llm.model_for("look_reference")``, override ``CUTMASTER_LOOK_REFERENCE_MODEL``),
saves what comes back beside the frame and a ``look.json`` manifest, and returns both pictures.
No grade is written: ``cutmaster_match_look`` fits one from the pair.

Data leaving the machine: the one frame and the prompt go to the Google Gemini API; one image
call costs money (``llm.usage_snapshot()`` counts it).
"""

from __future__ import annotations

import datetime
import json
import math
import os
import re
import shutil

from fastmcp.utilities.types import Image

from .. import resolve_gate
from ..addressing import resolve_item
from ..config import mcp
from ..errors import AddressNotFound, safe_resolve_call
from ..resolve import _boilerplate
from ..utils import lookfit, media, paths
from . import llm
from .color_assist import _target_item
from .vision import KEY_FREE_HINT, _data_sent

DEFAULT_LOOKS_DIR = os.path.join(os.path.expanduser("~"), "Documents", "resolve-exports", "looks")
MANIFEST = "look.json"

#: Aspect ratios the image models accept; the nearest to the frame is requested.
_ASPECTS = {
    "1:1": 1.0, "2:3": 2 / 3, "3:2": 3 / 2, "3:4": 3 / 4, "4:3": 4 / 3, "4:5": 4 / 5,
    "5:4": 5 / 4, "9:16": 9 / 16, "16:9": 16 / 9, "21:9": 21 / 9,
}  # fmt: skip

_EXT = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}

PROMPT = (
    "You are a colourist regrading ONE frame of a film. Apply this look: {look}\n\n"
    "Change colour only: colour balance, contrast, tone curve, saturation, hue relationships. "
    "Keep the exact framing, composition, geometry, every object, person and piece of text, the "
    "focus, the sharpness, the grain and the resolution of the original. Do not add, remove, "
    "move or redraw anything, and do not add vignettes, glows, blur or overlays. "
    "Return the whole frame, regraded."
)


def nearest_aspect(width: int, height: int) -> str:
    """The supported aspect-ratio string closest (in log ratio) to ``width`` x ``height``."""
    ratio = width / height
    return min(_ASPECTS, key=lambda k: abs(math.log(_ASPECTS[k] / ratio)))


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-")[:32] or "clip"


def resolve_target(tl, timeline_item_id: str, track_type: str, track_index, item_index):
    """The clip a look is made for: by unique id, by 1-based address, or the one under the playhead."""
    if timeline_item_id:
        return resolve_item(tl, timeline_item_id)
    return _target_item(tl, track_type, track_index, item_index)


def generate_look_reference(
    look: str,
    *,
    timeline_item_id: str = "",
    track_type: str = "video",
    track_index: int | None = None,
    item_index: int | None = None,
    frame: int | None = None,
    output_dir: str = "",
    aspect_ratio: str = "",
    image_size: str = "",
) -> dict:
    """Plain function behind the tool; returns the manifest dict (paths, ids, model, usage, structure)."""
    if not look or not look.strip():
        raise ValueError(
            "look must describe the aesthetic, for example 'warm teal-and-orange blockbuster'"
        )
    llm.require_gemini("Look reference", KEY_FREE_HINT)

    _, project, _ = _boilerplate()
    tl = project.GetCurrentTimeline()
    if not tl:
        raise AddressNotFound("No current timeline.")
    target = resolve_target(tl, timeline_item_id, track_type, track_index, item_index)
    start, end = int(target.GetStart()), int(target.GetEnd())
    if frame is None:
        playhead = (
            media.playhead_frame(tl)
            if not (timeline_item_id or track_index or item_index)
            else None
        )
        frame = (
            playhead
            if playhead is not None and start <= playhead < end
            else start + (end - start) // 2
        )
    if not start <= frame < end:
        raise AddressNotFound(
            f"frame {frame} is outside the clip '{target.GetName()}' ({start}..{end - 1}).",
            remediation="Pass a frame inside the clip, or leave frame empty for its middle.",
        )

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    base = paths.confine_output_path(output_dir or DEFAULT_LOOKS_DIR)
    look_dir = os.path.join(base, f"{stamp}-{_slug(target.GetName())}")
    os.makedirs(look_dir, exist_ok=True)

    with media.captured_frames([frame], timeline=tl, format="png") as rows:
        row = rows[0]
        if "error" in row:
            raise media.FrameExportError(row["error"])
        raw_path = os.path.join(look_dir, "raw.png")
        shutil.copyfile(row["path"], raw_path)
        timecode = row.get("timecode")
        size = (row.get("width"), row.get("height"))
    if not all(size):
        size = lookfit.image_size(raw_path)
    with open(raw_path, "rb") as fh:
        raw_bytes = fh.read()

    aspect = aspect_ratio or nearest_aspect(*size)
    with (
        llm.budget_scope("look-reference", max_images=1) as scope,
        resolve_gate.released(),  # the model round trip needs no Resolve call
    ):
        result = llm.call_image(
            "look_reference",
            PROMPT.format(look=look.strip()),
            images=[(raw_bytes, "image/png")],
            aspect_ratio=aspect,
            image_size=image_size,
        )
    data, mime = result.images[0]
    ref_path = os.path.join(look_dir, "reference" + _EXT.get(mime, ".png"))
    paths.write_atomically(ref_path, data)

    manifest = {
        "look": look.strip(),
        "dir": look_dir,
        "raw_path": raw_path,
        "reference_path": ref_path,
        "model": result.model,
        "aspect_ratio_requested": aspect,
        "timeline_id": tl.GetUniqueId(),
        "timeline": tl.GetName(),
        "item_id": target.GetUniqueId(),
        "item": target.GetName(),
        "frame": frame,
        "timecode": timecode,
        "raw_size": list(size),
        "reference_size": list(lookfit.image_size(ref_path)),
        "model_words": result.text,
        "usage": {
            "calls": scope["calls"],
            "tokens_in": result.tokens_in,
            "tokens_out": result.tokens_out,
            "images_in": 1,
            "images_out": len(result.images),
        },
        "data_sent": _data_sent(1, "look_reference"),
        "structure": lookfit.structure_report(raw_path, ref_path),
    }
    with open(os.path.join(look_dir, MANIFEST), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


@mcp.tool(output_schema=None)
@safe_resolve_call(mcp_errors=True)  # a string reply would not be an image
def cutmaster_generate_look_reference(
    look: str,
    timeline_item_id: str = "",
    track_type: str = "video",
    track_index: int | None = None,
    item_index: int | None = None,
    frame: int | None = None,
    output_dir: str = "",
    aspect_ratio: str = "",
) -> list:
    """Ask an image model to regrade a frame of a clip for an aesthetic; writes no grade.

    Exports one frame of the clip, sends it with ``look`` to the image model (Nano Banana family,
    ``CUTMASTER_LOOK_REFERENCE_MODEL``), saves ``raw.png``, ``reference.*`` and ``look.json`` in a
    new folder, and returns both pictures plus a JSON legend: paths, model, token usage and a
    ``structure`` report that says whether the model changed more than colour (luma and edge
    correlation, sharpness ratio, aspect). Then call ``cutmaster_match_look`` with the
    folder. Sends 1 frame to the Google Gemini API; each call costs money.

    Args:
        look: The aesthetic in words (for example 'faded 90s film stock, warm highlights, lifted teal blacks').
        timeline_item_id: Unique id of the clip; empty = the clip under the playhead.
        track_type: Track type (only with track_index/item_index).
        track_index: 1-based track index of the clip.
        item_index: 1-based item position on the track.
        frame: Absolute timeline frame inside the clip; empty = the playhead on the clip, else its middle.
        output_dir: Folder for the look folder; empty = ``~/Documents/resolve-exports/looks``.
        aspect_ratio: Output aspect (for example '16:9'); empty = nearest to the frame.
    """
    manifest = generate_look_reference(
        look,
        timeline_item_id=timeline_item_id,
        track_type=track_type,
        track_index=track_index,
        item_index=item_index,
        frame=frame,
        output_dir=output_dir,
        aspect_ratio=aspect_ratio,
    )

    def picture(path: str) -> Image:
        with open(path, "rb") as fh:
            return Image(
                data=fh.read(), format=os.path.splitext(path)[1].lstrip(".").replace("jpg", "jpeg")
            )

    return [
        picture(manifest["raw_path"]),
        picture(manifest["reference_path"]),
        json.dumps(manifest, separators=(",", ":"), default=str),
    ]
