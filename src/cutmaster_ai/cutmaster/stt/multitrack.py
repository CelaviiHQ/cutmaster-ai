"""Transcribing several dialogue tracks (L8-E-038).

An interview may put the host on A1 and the guest on A2. Reading only one of them loses the
other, so the chosen tracks are transcribed separately and merged by timeline time, each word
labelled with the track it came from; or, when asked (``mode="mix"``), mixed down first and
transcribed once.

Every track's audio is on the timeline's clock (``media.ffmpeg_audio``: ``t = 0`` is the first
frame, silence in the gaps), so the merge is a sort by ``start_time`` and the merged words are in
timeline seconds, the same as one track's. Two paths, as for one track: the concatenated path (one
WAV per track) and the per-clip path (one WAV per timeline item, per track).

Each merged word is a dict in the pipeline's transcript shape (``word``, ``speaker_id``,
``start_time``, ``end_time``, ``confidence``) plus:

``track``            1-based audio track it came from (None after a mixdown)
``track_name``       the track's name in Resolve ("A1" when unnamed)
``speaker_id``       ``S<n>``: n is the track's place in the list you asked for (the mic is the
                     speaker), not the diarization label
``diarized_speaker`` the id the provider gave inside that track's own audio

Per-clip words also carry ``clip_index`` (made unique across tracks) and ``clip_metadata``
(with ``track``).

Mic bleed: a lavalier picks up the other speaker faintly and the engine may transcribe it, so
the same word can appear on both tracks within a moment. Those pairs are counted
(``cross_track_duplicates``) and, with ``drop_bleed=True``, the lower-confidence copy is dropped.
It is off by default: the rule is a heuristic that has not been checked against real interview
recordings.

One limit: the audio read is the source *file* of each item, not the channel an item selects, so
two tracks that point at different channels of the same file give the same audio.
"""

from __future__ import annotations

import asyncio
import logging
import re
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

log = logging.getLogger("cutmaster-ai.cutmaster.stt.multitrack")

#: Same word on two tracks starting this close together counts as one utterance heard twice.
BLEED_WINDOW_S = 0.15

_NON_WORD = re.compile(r"[^\w]+", re.UNICODE)


def _track_name(tl, track: int) -> str:
    try:
        name = tl.GetTrackName("audio", track)
    except Exception:  # noqa: BLE001
        name = ""
    return str(name or f"A{track}")


def label_words(
    words: list[dict], track: int, name: str, rank: int, *, speaker_from: str = "track"
) -> list[dict]:
    """Copies of ``words`` carrying ``track``, ``track_name`` and the speaker label.

    ``speaker_from="track"`` (default) sets ``speaker_id`` to ``S<rank>`` and keeps the provider's
    own id as ``diarized_speaker``; ``"diarization"`` leaves ``speaker_id`` as the provider gave it.
    """
    out = []
    for w in words:
        nw = dict(w)
        nw["diarized_speaker"] = w.get("speaker_id", "S1")
        if speaker_from == "track":
            nw["speaker_id"] = f"S{rank}"
        nw["track"] = track
        nw["track_name"] = name
        out.append(nw)
    return out


def _norm(text: str) -> str:
    return _NON_WORD.sub("", str(text).lower())


def find_bleed(words: list[dict]) -> list[int]:
    """Indexes (into ``words``, sorted by ``start_time``) of the copy to drop for each cross-track
    duplicate: same word, other track, starts within :data:`BLEED_WINDOW_S`; the lower confidence
    goes (a missing confidence counts 0.5; a tie keeps the earlier track)."""
    drop: set[int] = set()
    for i, a in enumerate(words):
        for j in range(i + 1, len(words)):
            b = words[j]
            if b["start_time"] - a["start_time"] > BLEED_WINDOW_S:
                break
            if a.get("track") == b.get("track") or _norm(a["word"]) != _norm(b["word"]):
                continue
            if not _norm(a["word"]):
                continue
            ca = a.get("confidence") if a.get("confidence") is not None else 0.5
            cb = b.get("confidence") if b.get("confidence") is not None else 0.5
            if ca > cb or (ca == cb and (a.get("track") or 0) <= (b.get("track") or 0)):
                drop.add(j)
            else:
                drop.add(i)
    return sorted(drop)


def merge_track_words(
    per_track: list[list[dict]], *, drop_bleed: bool = False
) -> tuple[list[dict], dict]:
    """Merge labelled word lists by ``start_time`` (ties: lower track first).

    Returns ``(words, {"cross_track_duplicates": n, "bleed_dropped": n})``.
    """
    merged = sorted(
        (w for words in per_track for w in words),
        key=lambda w: (w["start_time"], w.get("track") or 0, w["end_time"]),
    )
    dup = find_bleed(merged)
    if drop_bleed and dup:
        gone = set(dup)
        merged = [w for i, w in enumerate(merged) if i not in gone]
    return merged, {
        "cross_track_duplicates": len(dup),
        "bleed_dropped": len(dup) if drop_bleed else 0,
    }


def group_utterances(words: list[dict], max_gap_s: float = 1.0) -> list[dict]:
    """Consecutive words by the same speaker on the same track, split at a pause longer than
    ``max_gap_s``: ``{speaker_id, track, track_name, start_s, end_s, text, word_count}``."""
    out: list[dict] = []
    cur: dict | None = None
    for w in words:
        key = (w.get("speaker_id"), w.get("track"))
        if cur is not None and cur["_key"] == key and w["start_time"] - cur["end_s"] <= max_gap_s:
            cur["end_s"] = max(cur["end_s"], w["end_time"])
            cur["_words"].append(str(w["word"]))
            continue
        if cur is not None:
            out.append(cur)
        cur = {
            "_key": key,
            "speaker_id": w.get("speaker_id"),
            "track": w.get("track"),
            "track_name": w.get("track_name"),
            "start_s": w["start_time"],
            "end_s": w["end_time"],
            "_words": [str(w["word"])],
        }
    if cur is not None:
        out.append(cur)
    for u in out:
        u.pop("_key")
        words_ = u.pop("_words")
        u["text"] = " ".join(words_)
        u["word_count"] = len(words_)
    return out


def _default_transcribe(provider, model, language) -> Callable[[Path], list[dict]]:
    def run(wav: Path) -> list[dict]:
        from .base import transcribe_audio

        resp = transcribe_audio(Path(wav), model, provider, language=language)
        return [w.model_dump() for w in resp.words]

    return run


# ---------------------------------------------------------------------------
# Concatenated path: one WAV per track
# ---------------------------------------------------------------------------


def transcribe_track_wavs(
    track_wavs: dict[int, Path],
    names: dict[int, str] | None = None,
    *,
    provider: str | None = None,
    model: str | None = None,
    language: str | None = None,
    transcribe_fn: Callable[[Path], list[dict]] | None = None,
    speaker_from: str = "track",
    drop_bleed: bool = False,
    max_workers: int = 4,
) -> tuple[list[dict], dict]:
    """Transcribe each track's timeline-clock WAV and merge by time.

    ``track_wavs`` maps track number to WAV (the order of the dict is the speaker order:
    the first track is ``S1``). ``transcribe_fn(wav) -> [word dict]`` replaces the provider call
    in tests. The calls run in parallel threads (the provider call is network-bound). Returns
    ``(words, stats)``; ``stats["tracks"]`` is a list of ``{track, name, speaker_id, words}``.
    """
    fn = transcribe_fn or _default_transcribe(provider, model, language)
    order = list(track_wavs)
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(order)))) as pool:
        results = list(pool.map(lambda t: fn(Path(track_wavs[t])), order))

    labelled = []
    rows = []
    for rank, (track, words) in enumerate(zip(order, results, strict=True), start=1):
        name = (names or {}).get(track) or f"A{track}"
        labelled.append(label_words(words, track, name, rank, speaker_from=speaker_from))
        rows.append({"track": track, "name": name, "speaker_id": f"S{rank}", "words": len(words)})
    merged, stats = merge_track_words(labelled, drop_bleed=drop_bleed)
    stats["tracks"] = rows
    return merged, stats


# ---------------------------------------------------------------------------
# Per-clip path: one WAV per item, per track
# ---------------------------------------------------------------------------


async def transcribe_tracks_per_clip(
    specs_by_track: dict[int, list],
    out_dir: Path,
    names: dict[int, str] | None = None,
    *,
    provider: str | None = None,
    model: str | None = None,
    language: str | None = None,
    transcribe_fn: Callable | None = None,
    cache_root: Path | None = None,
    use_cache: bool = True,
    speaker_from: str = "track",
    drop_bleed: bool = False,
) -> tuple[list[dict], dict]:
    """Per-clip STT for each track's specs (from ``per_clip.build_clip_audio_specs``), merged.

    Extracts one WAV per item under ``out_dir/A<n>/`` (ffmpeg, no Resolve handle), transcribes
    through :func:`per_clip.transcribe_per_clip` (cache included) and merges the stitched words
    by time. ``clip_index`` is renumbered to be unique across tracks (a later track continues
    after the clips of the earlier ones) and ``clip_metadata`` gains ``track``.
    """
    from . import per_clip

    order = list(specs_by_track)
    words_by_track: list[list[dict]] = []
    rows: list[dict] = []
    clip_offset = 0
    totals = {"cache_hits": 0, "cache_misses": 0, "dropped": 0}
    for rank, track in enumerate(order, start=1):
        specs = specs_by_track[track]
        track_dir = Path(out_dir) / f"A{track}"
        specs = await asyncio.to_thread(per_clip.extract_per_clip_audio, specs, track_dir)
        stitched, stats = await per_clip.transcribe_per_clip(
            specs,
            use_cache=use_cache,
            cache_root=cache_root,
            transcribe_fn=transcribe_fn,
            provider=provider,
            model=model,
            language=language,
        )
        name = (names or {}).get(track) or f"A{track}"
        labelled = label_words(stitched, track, name, rank, speaker_from=speaker_from)
        for w in labelled:
            if w.get("clip_index") is not None:
                w["clip_index"] = int(w["clip_index"]) + clip_offset
            if isinstance(w.get("clip_metadata"), dict):
                w["clip_metadata"] = {**w["clip_metadata"], "track": track}
        clip_offset += max((s.item_index for s in specs), default=-1) + 1
        words_by_track.append(labelled)
        rows.append(
            {
                "track": track,
                "name": name,
                "speaker_id": f"S{rank}",
                "clips": len(specs),
                "words": len(labelled),
            }
        )
        for key in totals:
            totals[key] += stats[key]
    merged, merge_stats = merge_track_words(words_by_track, drop_bleed=drop_bleed)
    return merged, {**merge_stats, **totals, "tracks": rows}


# ---------------------------------------------------------------------------
# One call, for the chat tools and scripts
# ---------------------------------------------------------------------------


def transcribe_timeline_tracks(
    tl,
    tracks: list[int] | None = None,
    work_dir: Path | None = None,
    *,
    mode: str = "separate",
    per_clip: bool = False,
    provider: str | None = None,
    model: str | None = None,
    language: str | None = None,
    transcribe_fn: Callable | None = None,
    speaker_from: str = "track",
    drop_bleed: bool = False,
    project=None,
) -> dict:
    """Transcribe the dialogue tracks of a timeline and merge them by timeline time.

    ``tracks`` are 1-based audio tracks (``None`` = every track the picker calls dialogue).
    ``mode="separate"`` (default) transcribes each track on its own and labels the words;
    ``mode="mix"`` mixes the tracks into one WAV first (equal power) and transcribes that once
    (not combined with ``per_clip``). Resolve is read once, up front, so a caller that holds the
    Resolve gate keeps it only for that read; the ffmpeg and speech-to-text work runs with the
    gate released.

    Returns ``{"mode", "per_clip", "words", "tracks": [...], "stats": {...}, "left_out": {track:
    reason}}``. ``work_dir`` holds the WAVs and is kept when given; otherwise a temporary one is
    used and removed.

    Raises:
        ValueError: an unknown ``mode``, ``mode="mix"`` with ``per_clip``, or no track had audio.
    """
    from ... import resolve_gate
    from ..media import ffmpeg_audio

    if mode not in ("separate", "mix"):
        raise ValueError(f"mode must be 'separate' or 'mix', got {mode!r}")
    if mode == "mix" and per_clip:
        raise ValueError("mode='mix' cannot be combined with per_clip")

    if per_clip:
        return _per_clip_timeline(
            tl, tracks, work_dir, provider, model, language, transcribe_fn, speaker_from,
            drop_bleed, project,
        )  # fmt: skip

    sources, left_out = ffmpeg_audio.read_audio_tracks(tl, tracks)  # the Resolve section
    names = {t: _track_name(tl, t) for t in sources}

    def work(root: Path) -> dict:
        with resolve_gate.released():
            infos = ffmpeg_audio.write_track_wavs(sources, root)
            if mode == "mix":
                mixed = ffmpeg_audio.mix_wavs(
                    [Path(i["path"]) for i in infos.values()],
                    root / "mix.wav",
                    duration_s=max(i["duration_s"] for i in infos.values()),
                )
                fn = transcribe_fn or _default_transcribe(provider, model, language)
                words = fn(Path(mixed["path"]))
                stats: dict = {"tracks": [{"track": t, "name": names[t]} for t in infos]}
                rows = [{"track": None, "name": "mix", "mixed_tracks": list(infos), **mixed}]
            else:
                words, stats = transcribe_track_wavs(
                    {t: Path(i["path"]) for t, i in infos.items()},
                    names,
                    provider=provider,
                    model=model,
                    language=language,
                    transcribe_fn=transcribe_fn,
                    speaker_from=speaker_from,
                    drop_bleed=drop_bleed,
                )
                rows = [
                    {**i, "track": t, "name": names[t], "words": r["words"],
                     "speaker_id": r["speaker_id"]}
                    for (t, i), r in zip(infos.items(), stats["tracks"], strict=True)
                ]  # fmt: skip
        return {
            "mode": mode,
            "per_clip": False,
            "words": words,
            "tracks": rows,
            "stats": stats,
            "left_out": left_out,
        }

    if work_dir is not None:
        root = Path(work_dir)
        root.mkdir(parents=True, exist_ok=True)
        return work(root)
    with tempfile.TemporaryDirectory(prefix="cm-tracks-") as tmp:
        return work(Path(tmp))


def _per_clip_timeline(
    tl,
    tracks,
    work_dir,
    provider,
    model,
    language,
    transcribe_fn,
    speaker_from,
    drop_bleed,
    project,
) -> dict:
    from ... import resolve_gate
    from ..resolve_ops.track_picker import pick_audio_tracks
    from . import per_clip

    wanted = list(dict.fromkeys(tracks if tracks else pick_audio_tracks(tl)))
    specs_by_track: dict[int, list] = {}
    left_out: dict[int, str] = {}
    for track in wanted:  # the Resolve section
        specs = per_clip.build_clip_audio_specs(tl, track_index=track, project=project)
        if specs:
            specs_by_track[track] = specs
        else:
            left_out[track] = f"no audio items with a source file on A{track}"
    if not specs_by_track:
        raise ValueError(
            "No audio items with a source file on track(s) " + ", ".join(f"A{t}" for t in wanted)
        )
    names = {t: _track_name(tl, t) for t in specs_by_track}

    def run(root: Path) -> dict:
        with resolve_gate.released():
            words, stats = _run_async(
                transcribe_tracks_per_clip(
                    specs_by_track,
                    root,
                    names,
                    provider=provider,
                    model=model,
                    language=language,
                    transcribe_fn=transcribe_fn,
                    speaker_from=speaker_from,
                    drop_bleed=drop_bleed,
                )
            )
        return {
            "mode": "separate",
            "per_clip": True,
            "words": words,
            "tracks": stats["tracks"],
            "stats": stats,
            "left_out": left_out,
        }

    if work_dir is not None:
        root = Path(work_dir)
        root.mkdir(parents=True, exist_ok=True)
        return run(root)
    with tempfile.TemporaryDirectory(prefix="cm-tracks-") as tmp:
        return run(Path(tmp))


def _run_async(coro) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    coro.close()
    raise RuntimeError(
        "transcribe_timeline_tracks(per_clip=True) was called from a running event loop; "
        "await multitrack.transcribe_tracks_per_clip instead"
    )
