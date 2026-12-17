"""Local visual search and near-duplicate takes (L7-O-016, L7-O-017).

``cutmaster_index_clips`` reads the media pool once, then samples, embeds and (optionally) captions
a few frames of every video clip in a background job (``utils/jobs.py``). Nothing leaves the
machine; the job never touches Resolve, so the scripting bridge stays free while the models run.
``cutmaster_search_clips`` (tools/media_pool.py) ranks the indexed clips against a sentence when
called with ``content=True``.

``cutmaster_find_duplicate_takes`` groups clips whose indexed frames are near-identical (retakes of
one setup) from the same index and writes one contact sheet per group. It changes nothing in
Resolve; tagging a group is a separate, explicit write through ``cutmaster_set_clip_color``.

The index itself (cache layout, models, licences) is ``utils/visual_index.py``.
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter

from ..config import mcp
from ..errors import AddressNotFound, InvalidAddress, OutputPathRefused, safe_resolve_call
from ..resolve import _boilerplate, _ser
from ..tools.media_pool import _bin_path, _resolve_bin, _walk_with_prefix
from ..utils import jobs, paths
from ..utils import visual_index as vi

DEFAULT_SHEET_DIR = os.path.join(
    os.path.expanduser("~"), "Documents", "resolve-exports", "duplicates"
)

#: Rows of each kind (indexed, skipped, failed) kept in an indexing report; the counts and reasons cover them all.
_REPORT_ROWS = 20
#: Pairs listed per duplicate group.
_MAX_PAIRS = 15


def _scope_video_clips(mp, bin_path: str, folder_id: str):
    """``(items, skipped)``: one ``{id, name, path, bin_path}`` per distinct video file under the bin."""
    from .. import compat

    if bin_path or folder_id:
        folder = _resolve_bin(mp, bin_path, folder_id, allow_root=True)
        prefix = _bin_path(mp, folder).rpartition("/")[0]
    else:
        folder, prefix = mp.GetRootFolder(), ""
    items, skipped, seen = [], [], set()
    for path, clip in _walk_with_prefix(folder, prefix):
        props = compat.get_clip_property(clip)
        kind = props.get("Type") or ""
        if "Video" not in kind and kind != "Still":
            continue  # audio, timelines, multicam and compound clips have no file to sample
        file_path = props.get("File Path") or ""
        name = clip.GetName()
        if not file_path:
            skipped.append(
                {"name": name, "unique_id": clip.GetUniqueId(), "reason": "no file path"}
            )
            continue
        if file_path in seen:
            continue  # one entry per file; the same file imported twice is indexed once
        seen.add(file_path)
        items.append({"id": clip.GetUniqueId(), "name": name, "path": file_path, "bin_path": path})
    return items, skipped


# ---------------------------------------------------------------------------
# cutmaster_index_clips
# ---------------------------------------------------------------------------


def _index_job(spec: dict) -> dict:
    """Runs on the job thread: the models, one entry per clip. Never touches Resolve."""
    report = vi.index_files(
        spec["items"],
        model=spec["model"],
        caption=spec["caption"],
        caption_model=spec["caption_model"],
        frames_per_clip=spec["frames_per_clip"],
        device=spec["device"],
        progress=jobs.report_progress,
    )
    rows = report.pop("clips")
    keep = []
    for status in (
        "skipped",
        "failed",
        "indexed",
    ):  # each kept to _REPORT_ROWS, so no list is unbounded
        keep += [r for r in rows if r["status"] == status][:_REPORT_ROWS]
    report["clips"] = keep
    report["clips_omitted"] = sum(1 for r in rows if r["status"] != "cached") - len(
        keep
    )  # cached rows are only counted
    report["reasons"] = dict(
        Counter(r["reason"][:120] for r in rows if r["status"] in ("skipped", "failed"))
    )
    report["skipped_before_start"] = spec["skipped"][:_REPORT_ROWS]
    report["skipped_before_start_total"] = len(spec["skipped"])
    report["search_with"] = {"tool": "cutmaster_search_clips", "content": True}
    report["duplicates_with"] = {"tool": "cutmaster_find_duplicate_takes"}
    return report


def index_clips(
    *,
    bin_path: str = "",
    folder_id: str = "",
    model: str = vi.DEFAULT_MODEL,
    caption: bool = False,
    caption_model: str = vi.DEFAULT_CAPTION_MODEL,
    frames_per_clip: int = 0,
    device: str = "auto",
) -> dict:
    """The plain function behind ``cutmaster_index_clips``; starts the job, returns its id."""
    model_name = vi.embed_model_id(model)  # refuse an unknown model before Resolve is read
    cap_name = vi.caption_model_id(caption_model) if caption else None
    vi.check_frames_per_clip(frames_per_clip)
    status = vi.status()
    if not status["available"]:
        raise vi.VisualIndexUnavailable(f"missing: {', '.join(status['missing'])}")
    _, _, mp = _boilerplate()
    items, skipped = _scope_video_clips(mp, bin_path, folder_id)
    spec = {
        "items": items,
        "skipped": skipped,
        "model": model,
        "caption": bool(caption),
        "caption_model": caption_model,
        "frames_per_clip": frames_per_clip,
        "device": device,
    }
    job_id = jobs.start_job("index_clips", _index_job, spec)
    return {
        "job_id": job_id,
        "state": "running",
        "poll": "cutmaster_job_status",
        "clips": len(items),
        "model": model_name,
        "licence": vi.licence_of(model_name),
        "licence_note": vi.licence_note(model_name),
        "caption_model": cap_name,
        "caption_licence": vi.licence_of(cap_name) if cap_name else None,
        "frames_per_clip": frames_per_clip or "automatic (one per 4 s, 3 to 24)",
        "cache": vi.cache_root(),
        "note": (
            "The models run in the background and never touch Resolve; nothing leaves this "
            "machine. A clip already indexed (same path, size and modification time) is skipped, "
            "so repeat the call after importing more media. Then search with "
            "cutmaster_search_clips(content=true) or run cutmaster_find_duplicate_takes."
        ),
    }


@mcp.tool
@safe_resolve_call
def cutmaster_index_clips(
    bin_path: str = "",
    folder_id: str = "",
    model: str = "base",
    caption: bool = False,
    caption_model: str = "base",
    frames_per_clip: int = 0,
    device: str = "auto",
) -> str:
    """Index the pictures of media pool clips locally, for content search and duplicate takes (background job).

    Samples a few frames of every video clip under a bin (the whole pool by default), embeds them
    with SigLIP 2 and keeps the result in a cache folder, so ``cutmaster_search_clips`` with
    ``content=true`` can answer "shots with a phone on a shelf" and
    ``cutmaster_find_duplicate_takes`` can group retakes. Fully offline: no API key, no frame
    leaves the machine; the first run downloads the model weights once from huggingface.co. The
    index is keyed by file path, size and modification time, so a repeat run only does new or
    changed clips. Returns a ``job_id`` at once: poll ``cutmaster_job_status`` for the report
    (per-clip seconds, skipped and failed files, the model and its licence). Resolve is not
    touched and no clip is changed. Needs ``pip install 'cutmaster-ai[search]'`` and ffmpeg. Runs
    on Apple ``mps`` and falls back to ``cpu``.

    Args:
        bin_path: Bin to index with its sub-bins; empty with no folder_id = the whole pool.
        folder_id: Bin unique id (preferred).
        model: ``base`` (SigLIP 2 base, 224 px, Apache-2.0, the default), ``large`` (SigLIP 2
            so400m, 384 px, Apache-2.0, slower, better at small objects) or a Hugging Face id of
            a SigLIP-style model (its licence is yours to check). The result names the licence.
        caption: Also write a one-sentence description of each frame with Florence-2 (MIT),
            which search results then carry. Adds about 0.25 s per frame on Apple silicon.
        caption_model: ``base`` or ``large`` Florence-2 (both MIT), or a Hugging Face id.
        frames_per_clip: Frames sampled per clip; 0 = one per 4 seconds, from 3 to 24.
        device: ``auto`` (mps, then cpu), ``mps``, ``cpu`` or ``cuda``.
    """
    return json.dumps(
        _ser(
            index_clips(
                bin_path=bin_path,
                folder_id=folder_id,
                model=model,
                caption=caption,
                caption_model=caption_model,
                frames_per_clip=frames_per_clip,
                device=device,
            )
        ),
        indent=2,
    )


# ---------------------------------------------------------------------------
# cutmaster_find_duplicate_takes
# ---------------------------------------------------------------------------


def find_duplicate_takes(
    *,
    bin_path: str = "",
    folder_id: str = "",
    threshold: float = vi.DEFAULT_THRESHOLD,
    output_dir: str = "",
    max_groups: int = 20,
) -> dict:
    """The plain function behind ``cutmaster_find_duplicate_takes``."""
    if isinstance(max_groups, bool) or not isinstance(max_groups, int) or max_groups < 1:
        raise InvalidAddress("max_groups must be a positive integer")
    _, _, mp = _boilerplate()
    items, _ = _scope_video_clips(mp, bin_path, folder_id)
    if not items:
        raise AddressNotFound(
            "the scope has no video clips (audio, timelines and compound clips have no frames to compare)"
        )
    model = vi.active_model()
    if model is None:
        raise vi.IndexNotBuilt("no clip has been indexed on this machine yet")
    status = vi.status()
    if not status["available"]:
        raise vi.VisualIndexUnavailable(f"missing: {', '.join(status['missing'])}")
    entries, clips, unindexed = [], [], 0
    for item in items:
        entry = vi.lookup(item["path"], model)
        if entry is None:
            unindexed += 1
            continue
        entries.append(entry)
        clips.append(item)
    if len(entries) < 2:
        raise vi.IndexNotBuilt(
            f"{len(entries)} clip(s) in scope are indexed under {model}, the model of the last "
            f"index run ({unindexed} not); need at least two to compare"
        )
    groups = vi.duplicate_groups(entries, threshold)
    try:
        base = paths.confine_output_path(output_dir or DEFAULT_SHEET_DIR)
        out_dir = os.path.join(base, f"duplicates-{int(time.time())}")
        if groups:
            os.makedirs(out_dir, exist_ok=True)
    except paths.OutputPathRefused as exc:
        raise OutputPathRefused(str(exc)) from exc
    except OSError as exc:
        raise OutputPathRefused(
            f"cannot write the contact sheets to {output_dir!r}: {exc.strerror or exc}. "
            "Choose a folder you can write to (output_dir)."
        ) from exc
    shown = []
    for n, g in enumerate(groups[:max_groups], start=1):
        idx = g["indices"]
        members = [clips[i] for i in idx]
        sheet = vi.group_sheet(
            [entries[i] for i in idx],
            [f"{m['name']}  ({m['bin_path']})" for m in members],
            os.path.join(out_dir, f"group-{n:02d}.jpg"),
        )
        pairs = sorted(
            (
                {
                    "a": clips[int(k.split(":")[0])]["id"],
                    "b": clips[int(k.split(":")[1])]["id"],
                    "score": v,
                }
                for k, v in g["scores"].items()
            ),
            key=lambda p: -p["score"],
        )
        shown.append(
            {
                "group": n,
                "clips": [
                    {
                        "unique_id": m["id"],
                        "name": m["name"],
                        "bin_path": m["bin_path"],
                        "file_path": m["path"],
                        "duration": round(entries[i].meta.get("duration") or 0.0, 2),
                    }
                    for m, i in zip(members, idx, strict=True)
                ],
                "min_score": g["min_score"],
                "mean_score": g["mean_score"],
                "pairs": pairs[:_MAX_PAIRS],
                "contact_sheet": sheet["path"],
                "sheet_rows": sheet["rows"],
            }
        )
    return {
        "model": model,
        "licence": vi.licence_of(model),
        "threshold": threshold,
        "clips_compared": len(entries),
        "unindexed": unindexed,
        "groups_found": len(groups),
        "truncated": len(groups) > len(shown),
        "groups": shown,
        "output_dir": out_dir,
        "tag_with": {
            "tool": "cutmaster_set_clip_color",
            "note": (
                "Nothing was changed in Resolve. To mark a group, look at its contact sheet, then "
                "call this tool once per clip_id with the same colour; that is a separate write."
            ),
        },
        "scale": (
            "score is the mean best-frame match between two clips, 1.0 = identical pictures. On "
            "real footage retakes of one framing scored 0.96 and up, another angle of the same "
            "place or a different shot in it 0.89 to 0.94; lower the threshold to see those."
        ),
    }


@mcp.tool
@safe_resolve_call
def cutmaster_find_duplicate_takes(
    bin_path: str = "",
    folder_id: str = "",
    threshold: float = 0.95,
    output_dir: str = "",
    max_groups: int = 20,
) -> str:
    """Group media pool clips that are near-identical takes of one setup, with a contact sheet per group.

    Works from the index ``cutmaster_index_clips`` built (run that first), fully offline. Two
    clips score by matching each sampled frame of one to its most similar frame of the other and
    averaging both ways, so retakes of one framing score high even when the action differs.
    Clips chain into a group when a pair clears ``threshold`` (``min_score`` is the weakest pair in
    the group). Each group has a JPEG contact sheet (one row per clip, frames in time order; look
    at it before acting) and its clips' unique ids. Read-only towards Resolve: nothing is tagged
    or changed. To mark a group, call ``cutmaster_set_clip_color`` per clip afterwards, as a
    separate write.

    Args:
        bin_path: Bin to compare, with its sub-bins; empty with no folder_id = the whole pool.
        folder_id: Bin unique id (preferred).
        threshold: Pair score from 0 to 1 above which two clips are the same setup (default
            0.95). Lower it (0.90) to include other angles of the same place; raise it (0.98)
            for true repeats.
        output_dir: Folder for the sheets; empty = ``~/Documents/resolve-exports/duplicates``.
        max_groups: Most groups to describe and draw (largest first).
    """
    return json.dumps(
        _ser(
            find_duplicate_takes(
                bin_path=bin_path,
                folder_id=folder_id,
                threshold=threshold,
                output_dir=output_dir,
                max_groups=max_groups,
            )
        ),
        indent=2,
    )
