"""Local visual search and near-duplicate takes (L7-O-016, L7-O-017).

``cutmaster_index_clips`` reads the media pool once, then samples, embeds and (optionally) captions
a few frames of every video clip in a background job (``utils/jobs.py``). Nothing leaves the
machine; the job never touches Resolve, so the scripting bridge stays free while the models run.
``cutmaster_search_clips`` (tools/media_pool.py) ranks the indexed clips against a sentence when
called with ``content=True``.

``cutmaster_find_duplicate_takes`` groups clips whose indexed frames are near-identical (retakes of
one setup) from the same index and writes one contact sheet per group. It changes nothing in
Resolve; tagging a group is a separate, explicit write through ``cutmaster_set_clip_color``.

The index itself (cache layout, models, licences) is ``utils/visual_index.py``. An index belongs to
one embedding model and revision: ``model="auto"`` keeps the model of the index that exists, and
only a machine with no index yet gets the model its tier suggests (EmbeddingGemma 2 on a standard
or heavy machine, SigLIP 2 base on a light one). Searches rank only the active index and say how
many clips sit under another.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import Counter

from ..config import mcp
from ..errors import AddressNotFound, InvalidAddress, OutputPathRefused, safe_resolve_call
from ..resolve import _boilerplate, _ser
from ..tools.media_pool import _bin_path, _resolve_bin, _walk_with_prefix
from ..utils import jobs, machine, model_advice, model_backend, model_register, paths
from ..utils import visual_index as vi

DEFAULT_SHEET_DIR = os.path.join(
    os.path.expanduser("~"), "Documents", "resolve-exports", "duplicates"
)

#: Rows of each kind (indexed, skipped, failed) kept in an indexing report; the counts and reasons cover them all.
_REPORT_ROWS = 20
#: Pairs listed per duplicate group.
_MAX_PAIRS = 15


_start_lock = threading.Lock()  # one index job at a time: checked and started together
#: Frames assumed for a clip whose length Resolve does not report (the automatic rate gives 3 to 24).
_GUESS_FRAMES = 5
#: An estimate at least this long is said up front, in the start reply.
_LONG_RUN_SECONDS = 120
#: How much slower than the measured machine another one may be: a rough allowance for the upper
#: figure of an estimate, not a measurement.
_OTHER_MACHINE_FACTOR = 3.0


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
        item = {"id": clip.GetUniqueId(), "name": name, "path": file_path, "bin_path": path}
        try:  # the length Resolve reports, for the up-front time estimate
            fps = float(props.get("FPS") or 0)
            frames = float(props.get("Frames") or 0)
            if fps > 0 and frames > 0:
                item["duration"], item["fps"] = frames / fps, fps
        except (TypeError, ValueError):
            pass
        items.append(item)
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


def _profile():
    """This machine (tests replace it)."""
    return machine.detect_profile()


def resolve_embed_model(model: str, profile=None) -> tuple[str, str]:
    """``(model to index with, rule)``: ``auto`` is the active index, else the machine tier's pick, else ``base``.

    Sticky on purpose: a machine that already has an index keeps its model, so a changed default
    never silently starts a second index and empties the searches. That holds when ``active.json``
    is missing, unreadable or names a model with no index: the most recently indexed model is kept
    (the rule says so), and the tier's pick is only for a machine with no index at all. Any other
    value is taken as given (``requested``).
    """
    key = (model or "auto").strip()
    if key.lower() != "auto":
        return key, "requested"
    active = vi.active_index()
    if active:
        if active["recovered"]:
            return active["model"], f"active index (recovered: {active['note']})"
        if vi.embed_family(active["model"]) == "gemma" and not vi.gemma_supported():
            return vi.DEFAULT_MODEL, (
                f"default ({active['model']} is the active index but needs transformers 5.19 or "
                "later, which is not installed: update it to keep using that index)"
            )
        return active["model"], "active index"
    try:
        use = model_advice.recommend(profile or _profile(), "clip_search")["use"]
        spec = model_register.get_model(use) if use else None
    except Exception:  # noqa: BLE001 - an unreadable machine must not stop indexing
        spec = None
    if (
        spec is not None
        and spec.repo
        and (vi.embed_family(spec.repo) != "gemma" or vi.gemma_supported())
    ):
        return spec.repo, "machine tier"
    return vi.DEFAULT_MODEL, "default"


def resolve_caption_model(caption_model: str, profile=None) -> tuple[str, str | None]:
    """``(caption model, note)``: ``auto`` is Florence-2 base on a light machine and the Qwen3.5 model of the tier otherwise.

    Falls back to Florence-2 base, with a note, when the Qwen models cannot run here (no
    ``[describe]`` extra).
    """
    key = (caption_model or "auto").strip()
    if key.lower() != "auto":
        return key, None
    d = vi._describe()
    profile = profile or _profile()
    if d is None or profile.tier in ("light", "unknown"):
        return "base", None
    if not d.status()["available"]:
        return "base", (
            "caption_model auto: the Qwen3.5 describer needs pip install 'cutmaster-ai[describe]'; "
            "used Florence-2 base"
        )
    return d.resolve_model("auto", profile), None


def _refuse_if_running() -> None:
    """Refuse a second index job while one runs: the last to finish would flip the active index."""
    for job in jobs.list_jobs():
        if job.get("name") == "index_clips" and job.get("state") == "running":
            raise vi.IndexJobRunning(
                f"an index job is already running (job {job['id']}); two runs would race to decide "
                f"which model searches use. Poll cutmaster_job_status(job_id={job['id']!r}) until it "
                "is done, then call again"
            )


def _register_row(model_name: str):
    return next(
        (m for m in model_register.MODELS if m.feature == "clip_search" and m.repo == model_name),
        None,
    )


def _estimate(model_name, items, by_path, frames_per_clip, device, profile) -> dict | None:
    """Time to index what is not indexed yet: decode and embed every planned frame, plus the model load.

    The embed speed is the register's for this device class; decoding a frame is
    ``vi.DECODE_SECONDS_PER_FRAME`` and a load ``vi.MODEL_LOAD_SECONDS`` (all measured on an M4 Pro).
    A clip whose length Resolve does not report counts as ``_GUESS_FRAMES`` frames. On any other
    machine the reply also gives an upper figure (``_OTHER_MACHINE_FACTOR`` times the first), because
    the speeds were not measured there. Captions are not included. None when the register has no
    speed for this device.
    """
    row = _register_row(model_name)
    dev = profile.device if device == "auto" else device
    speed = row.speed.get(dev) if row is not None else None
    if speed is None or speed.unit != "s/frame":
        return None
    todo = [it for it in items if it["path"] in by_path and model_name not in by_path[it["path"]]]
    frames, guessed = 0, 0
    for it in todo:
        if it.get("duration"):
            frames += len(vi.plan_times(it["duration"], it.get("fps") or 0.0, frames_per_clip))
        else:
            frames += frames_per_clip or _GUESS_FRAMES
            guessed += 1
    load = vi.MODEL_LOAD_SECONDS.get(vi.embed_family(model_name), 3.0) if todo else 0.0
    embed, decode = frames * speed.value, frames * vi.DECODE_SECONDS_PER_FRAME
    total = embed + decode + load
    same = speed.on.lower() in (profile.chip or "").lower()
    out = {
        "clips_to_index": len(todo),
        "frames": frames,
        "seconds": round(total, 1),
        "parts": {
            "embed": round(embed, 1),
            "decode": round(decode, 1),
            "load": round(load, 1),
        },
        "basis": (
            f"{speed.value:g} s a frame to embed on {dev} ({speed.basis} on {speed.on}), "
            f"{vi.DECODE_SECONDS_PER_FRAME:g} s a frame to decode, {load:g} s to load the model"
        ),
    }
    if not same and todo:
        out["seconds_other_machine"] = round(total * _OTHER_MACHINE_FACTOR, 1)
        out["basis"] += (
            f"; measured on {speed.on}, so this machine ({profile.chip or dev}) may take up to "
            f"about {_OTHER_MACHINE_FACTOR:g} times as long"
        )
    if guessed:
        out["clips_of_unknown_length"] = guessed
    return out


def _model_warnings(model_name: str, profile) -> list[str]:
    """What ``recommend`` says against running this model here (memory, tier, disk), in plain words."""
    row = _register_row(model_name)
    if row is None:
        return []
    found = next(
        (m for m in model_advice.recommend(profile, "clip_search")["models"] if m["id"] == row.id),
        None,
    )
    if found is None:
        return []
    out = [found["reason"]] if found["verdict"] != "ok" else []
    return out + list(found["warnings"])


def _slow_note(model_name: str, chosen_by: str, estimate: dict | None) -> str | None:
    parts = []
    if estimate and estimate["seconds"] >= _LONG_RUN_SECONDS:
        upper = estimate.get("seconds_other_machine")
        parts.append(
            f"This will take about {max(1, round(estimate['seconds'] / 60))} minutes"
            + (f" (up to about {max(1, round(upper / 60))} on a slower machine)" if upper else "")
            + f" for {estimate['frames']} frames; it runs in the background and Resolve stays free."
        )
    if chosen_by.startswith("machine tier") and vi.embed_family(model_name) == "gemma":
        parts.append(
            "EmbeddingGemma 2 was picked for this machine's tier: a whole index run takes about 4 "
            "times as long as with SigLIP 2 base (the embedding step alone about 30 times; "
            "decoding the frames costs the same for both), but it matches a spoken line to a shot "
            "better. Pass model='base' for the faster one."
        )
    return " ".join(parts) or None


def index_clips(
    *,
    bin_path: str = "",
    folder_id: str = "",
    model: str = "auto",
    backend: str = "local",
    caption: bool = False,
    caption_model: str = "auto",
    frames_per_clip: int = 0,
    device: str = "auto",
) -> dict:
    """The plain function behind ``cutmaster_index_clips``; starts the job, returns its id."""
    model_backend.require_backend(
        backend
    )  # first: a remote backend is refused before anything else
    _refuse_if_running()
    profile = _profile()
    model_arg, chosen_by = resolve_embed_model(model, profile)
    model_name = vi.embed_model_id(model_arg)  # refuse an unknown model before Resolve is read
    if caption:
        caption_arg, caption_note = resolve_caption_model(caption_model, profile)
        cap_name = vi.caption_model_id(caption_arg)
    else:
        caption_arg, caption_note, cap_name = caption_model, None, None
    vi.check_frames_per_clip(frames_per_clip)
    status = vi.status()
    if not status["available"]:
        raise vi.VisualIndexUnavailable.missing(status["missing"])
    if vi.embed_family(model_name) == "gemma" and not vi.gemma_supported():
        raise vi.VisualIndexUnavailable(
            "EmbeddingGemma 2 needs transformers 5.19 or later; update it "
            "(pip install -U 'cutmaster-ai[search]') or index with model='base' (SigLIP 2)"
        )
    if vi.is_vlm_caption(cap_name):
        described = vi._describe().status()
        if not described["available"]:
            raise vi._describe().DescribeUnavailable(f"missing: {', '.join(described['missing'])}")
    _, _, mp = _boilerplate()
    items, skipped = _scope_video_clips(mp, bin_path, folder_id)
    if not items:
        none_with_file = f"; {len(skipped)} clip(s) have no file path" if skipped else ""
        raise AddressNotFound(
            "the scope has no video clips to index (audio, timelines, compound and multicam clips "
            f"have no frames to sample{none_with_file}); choose a bin that holds footage"
        )
    previous = vi.active_model()
    switched = previous is not None and previous != model_name
    still_under_previous = None
    by_path = vi.models_by_path([it["path"] for it in items])
    if switched:
        still_under_previous = sum(
            1 for models in by_path.values() if previous in models and model_name not in models
        )
    try:
        estimate = _estimate(model_name, items, by_path, frames_per_clip, device, profile)
        warnings = _model_warnings(model_name, profile)
    except Exception:  # noqa: BLE001 - advice must never stop an index run
        estimate, warnings = None, []
    spec = {
        "items": items,
        "skipped": skipped,
        "model": model_arg,
        "caption": bool(caption),
        "caption_model": caption_arg,
        "frames_per_clip": frames_per_clip,
        "device": device,
    }
    with _start_lock:  # checked again with the start: two callers cannot both pass
        _refuse_if_running()
        job_id = jobs.start_job("index_clips", _index_job, spec)
    revision = vi.EMBED_REVISIONS.get(model_name)
    dim = vi.EMBED_DIMS.get(model_name)
    out = {
        "job_id": job_id,
        "state": "running",
        "poll": "cutmaster_job_status",
        "clips": len(items),
        "model": model_name,
        "model_chosen_by": chosen_by,
        "revision": revision,
        "dim": dim,
        "backend": "local",
        "space": vi.space_of("local", model_name, revision, dim),
        "score_kind": vi.score_kind_of(model_name),
        "licence": vi.licence_of(model_name),
        "licence_note": vi.licence_note(model_name),
        "caption_model": cap_name,
        "caption_revision": vi.revision_of(cap_name) if cap_name else None,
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
    if estimate:
        out["estimate"] = estimate
    slow = _slow_note(model_name, chosen_by, estimate)
    if slow:
        out["slow_note"] = slow
    if warnings:
        out["model_warnings"] = warnings
    if caption_note:
        out["caption_note"] = caption_note
    if switched:
        out["switched_from"] = previous
        out["still_under_previous"] = still_under_previous
        out["switch_note"] = (
            f"Searches now use {model_name}; clips indexed only under {previous} "
            "will not be found until this run finishes. To go back, run "
            f"cutmaster_index_clips(model={previous!r}): those entries are still cached, so it is instant."
        )
    return out


@mcp.tool
@safe_resolve_call
def cutmaster_index_clips(
    bin_path: str = "",
    folder_id: str = "",
    model: str = "auto",
    backend: str = "local",
    caption: bool = False,
    caption_model: str = "auto",
    frames_per_clip: int = 0,
    device: str = "auto",
) -> str:
    """Index the pictures of media pool clips locally, for content search and duplicate takes (background job).

    Samples a few frames of every video clip under a bin (the whole pool by default), embeds them
    and keeps the result in a cache folder, so ``cutmaster_search_clips`` with ``content=true``
    can answer "shots with a phone on a shelf" and ``cutmaster_find_duplicate_takes`` can group
    retakes. Fully offline: no API key, no frame leaves the machine; the first run downloads the
    model weights once from huggingface.co (about 1.5 GB for EmbeddingGemma 2). An index belongs
    to one model: searches use the last one indexed, and say how many clips are under another.
    Keyed by file path, size and modification time, so a repeat run only does new or changed
    clips. Returns a ``job_id`` at once: poll ``cutmaster_job_status`` for the report. Resolve is
    not touched. Needs ``pip install 'cutmaster-ai[search]'`` and ffmpeg; ``mps``, ``cuda`` or ``cpu``.

    Args:
        bin_path: Bin to index with its sub-bins; empty with no folder_id = the whole pool.
        folder_id: Bin unique id (preferred).
        model: ``auto`` (default) keeps the model of the index that exists, else EmbeddingGemma
            2 on a standard or heavy machine and SigLIP 2 base on a light one. Or ``gemma``
            (EmbeddingGemma 2, Apache-2.0, best at matching a spoken line to a shot, about 4x
            slower), ``base`` (SigLIP 2 base, fast), ``large`` (SigLIP 2 so400m) or a Hugging Face
            id of a SigLIP-style model (licence yours to check). A different model than the active
            one is a new index: the old stays cached, and the result says what is not yet in it.
        backend: ``local``; ``replicate`` and ``runpod`` are not available yet.
        caption: Also describe the footage (search results then carry it). Florence-2 (MIT)
            writes a sentence per frame, about 0.25 s a frame; a Qwen3.5 model writes the clip's
            description and its shots in one call.
        caption_model: ``auto`` (Florence-2 base on a light machine, else the Qwen3.5 model for
            the tier, needs ``[describe]``), ``base`` or ``large`` (Florence-2), ``qwen3.5-0.8b``,
            ``qwen3.5-2b`` or ``qwen3.5-4b``, or a Hugging Face id.
        frames_per_clip: Frames sampled per clip; 0 = one per 4 seconds, from 3 to 24.
        device: ``auto`` (mps, then cpu), ``mps``, ``cpu`` or ``cuda``.
    """
    return json.dumps(
        _ser(
            index_clips(
                bin_path=bin_path,
                folder_id=folder_id,
                model=model,
                backend=backend,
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
    threshold: float = 0.0,
    output_dir: str = "",
    max_groups: int = 20,
) -> dict:
    """The plain function behind ``cutmaster_find_duplicate_takes`` (``threshold`` 0 = the active model's own)."""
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
        raise vi.VisualIndexUnavailable.missing(status["missing"])
    entries, clips, missing = [], [], []
    for item in items:
        entry = vi.lookup(item["path"], model)
        if entry is None:
            missing.append(item["path"])
            continue
        entries.append(entry)
        clips.append(item)
    offline, online_missing = vi.split_offline(missing)
    unindexed = len(online_missing)
    elsewhere = vi.indexed_elsewhere(online_missing, model)  # indexed only under another model
    if len(entries) < 2:
        other = (
            f"; indexed under another model: {vi.describe_elsewhere(elsewhere)} (run "
            "cutmaster_index_clips with that model to compare them)"
            if elsewhere
            else ""
        )
        gone = f"; {offline} offline (file not on disk)" if offline else ""
        raise vi.IndexNotBuilt(
            f"{len(entries)} clip(s) in scope are indexed under {model}, the model of the last "
            f"index run ({unindexed} not{other}{gone}); need at least two to compare"
        )
    if isinstance(threshold, bool) or not isinstance(threshold, int | float):
        raise InvalidAddress("threshold must be a number from 0 to 1")
    used = vi.threshold_for(model) if threshold == 0 else float(threshold)
    groups = vi.duplicate_groups(entries, used)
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
        "threshold_used": used,
        **vi.ranked_index(entries),
        **vi.recovery_fields(model),
        "clips_compared": len(entries),
        "unindexed": unindexed,
        "offline": offline,
        "indexed_other_models": elsewhere,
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
            "score is the mean best-frame match between two clips, 1.0 = identical pictures. A "
            "copy of one clip trimmed by 2 s scored 0.95, by 8 s 0.89 to 0.92; different clips "
            "scored 0.82 at most, but on real footage another angle of the same place scored "
            "0.89 to 0.94 (SigLIP 2 base). Raise the threshold to 0.95 for true repeats only."
        ),
    }


@mcp.tool
@safe_resolve_call
def cutmaster_find_duplicate_takes(
    bin_path: str = "",
    folder_id: str = "",
    threshold: float = 0.0,
    output_dir: str = "",
    max_groups: int = 20,
) -> str:
    """Group media pool clips that are near-identical takes of one setup, with a contact sheet per group.

    Works from the active index ``cutmaster_index_clips`` built (run that first), fully offline;
    clips indexed only under another model are not compared and are counted in
    ``indexed_other_models``. Two clips score by matching each sampled frame of one to its most
    similar frame of the other and averaging both ways, so retakes of one framing score high even
    when the action differs.
    Clips chain into a group when a pair clears ``threshold`` (``min_score`` is the weakest pair in
    the group). Each group has a JPEG contact sheet (one row per clip, frames in time order; look
    at it before acting) and its clips' unique ids. Read-only towards Resolve: nothing is tagged
    or changed. To mark a group, call ``cutmaster_set_clip_color`` per clip afterwards, as a
    separate write.

    Args:
        bin_path: Bin to compare, with its sub-bins; empty with no folder_id = the whole pool.
        folder_id: Bin unique id (preferred).
        threshold: Pair score from 0 to 1 above which two clips are the same setup. 0 (the
            default) = the active model's own (0.88 SigLIP, 0.90 EmbeddingGemma 2; ``threshold_used``
            says). Lower it to include other angles of the same place; raise it (0.95) for
            true repeats.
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
