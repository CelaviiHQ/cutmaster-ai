"""Per-clip STT — transcribe each timeline audio item separately (v2-6).

v1 concatenated the whole timeline into one WAV and handed it to Gemini.
That works but throws away per-clip context: the Director has no idea
which words came from which source file, and can't reason about clip
metadata (duration, camera shot time, file name) when picking takes.

v2-6 runs STT per timeline audio item:

  - one WAV per item (no concat)
  - one Gemini call per WAV, parallel via asyncio.to_thread
  - word timestamps are local to each clip (0 = clip start); we offset them
    by the clip's timeline position so the downstream transcript is still
    expressed in timeline seconds (same contract v1 had)
  - every word gains ``clip_index`` + ``clip_metadata`` so the Director
    prompt can show a metadata table

Cache: per-clip results keyed by ``(source_path, src_in_frame, src_out_frame)``
land under ``~/.cutmaster/cutmaster/per-clip-stt/v2/<provider>/<sha1>.json``, each with the
signature of what made it (provider, model, language, source size and mtime: ``core.cache_sig``),
so a re-rendered source, another model or another language is a miss, not a stale hit. Re-running
analyze on a modified timeline only re-transcribes items whose source range
changed; untouched takes are loaded from disk (a full re-transcribe of a
15-take wedding interview dropped from ~40s to ~4s in the prototype).

All helpers here are pure-Python — the Resolve-facing
:func:`build_clip_audio_specs` is guarded so unit tests can exercise every
other path without Resolve or ffmpeg.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

from ..media import tools

log = logging.getLogger("cutmaster-ai.cutmaster.per_clip_stt")


CACHE_ROOT = Path.home() / ".cutmaster" / "cutmaster" / "per-clip-stt" / "v2"


@dataclass
class ClipAudioSpec:
    """Metadata + file pointers for one timeline audio item.

    A single timeline item can resolve to *multiple* contiguous source
    ranges when it's a compound clip spanning several underlying files —
    ``segments`` holds the authoritative list (seconds into the source
    file), and the cache key hashes all of them so trimming invalidates
    only the affected takes.

    ``source_path`` / ``source_in_frame`` / ``source_out_frame`` retain
    the pre-compound-support shape for the user-facing ``metadata()``
    payload. For compound items they reflect the first segment only and
    are marked with a ``...`` suffix on ``source_name``.
    """

    item_index: int  # 0-based within the audio track
    source_name: str  # media-pool clip name (user-facing)
    source_path: str  # primary source file (first segment)
    source_in_frame: int  # inclusive start frame in source (first segment)
    source_out_frame: int  # exclusive end frame in source (first segment)
    timeline_offset_s: float  # timeline seconds where this clip starts
    duration_s: float
    # [(source_path, in_s, out_s), ...] — one entry per contiguous file range.
    segments: list[tuple[str, float, float]] = field(default_factory=list)
    wav_path: str = ""  # filled by extract_per_clip_audio
    # Source seconds consumed per timeline second (a retimed item). ``segments`` already
    # spans ``duration_s * speed`` of source; extraction stretches it back to ``duration_s``.
    speed: float = 1.0

    @property
    def cache_key(self) -> str:
        seg_payload = "||".join(f"{p}|{i:.6f}|{o:.6f}" for p, i, o in self.segments)
        payload = f"{seg_payload}|v2"
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()

    def metadata(self) -> dict:
        """User-facing metadata attached to every word from this clip."""
        return {
            "source_name": self.source_name,
            "source_path": self.source_path,
            "duration_s": round(self.duration_s, 3),
            "timeline_offset_s": round(self.timeline_offset_s, 3),
            "source_in_frame": self.source_in_frame,
            "source_out_frame": self.source_out_frame,
            "segment_count": len(self.segments),
        }


# ---------------------------------------------------------------------------
# Timeline → specs (Resolve-facing)
# ---------------------------------------------------------------------------


def build_clip_audio_specs(tl, track_index: int | None = None, project=None) -> list[ClipAudioSpec]:
    """Read audio track ``track_index`` and return one ``ClipAudioSpec`` per item.

    ``track_index`` is 1-based. When ``None`` (the default), the track
    is auto-picked via :func:`track_picker.pick_audio_tracks` — the
    first dialogue-labelled track, falling back to the lowest-numbered
    non-music track. Passing an explicit int forces that track (Tier 2
    override path).

    Each item is resolved to its underlying source file(s) via
    :func:`source_resolver.resolve_item_to_segments`, which walks through
    compound / nested-timeline MP items by matching project-timeline names
    and recursing. Items that cannot be resolved (generators, unmatched
    compounds, broken links) are skipped with a warning so the pipeline
    can surface which takes need attention.
    """
    from ..media.ffmpeg_audio import apply_item_speed
    from ..media.frame_math import _timeline_fps, _timeline_start_frame
    from ..media.source_resolver import resolve_item_to_segments
    from ..resolve_ops.track_picker import pick_audio_tracks

    if project is None:
        from ...resolve import _boilerplate  # lazy — Resolve connection

        _, project, _ = _boilerplate()

    if track_index is None:
        # Auto-pick: take the first dialogue-labelled track.
        track_index = pick_audio_tracks(tl)[0]

    fps = _timeline_fps(tl)
    tl_start = _timeline_start_frame(tl)
    items = tl.GetItemListInTrack("audio", track_index) or []
    out: list[ClipAudioSpec] = []

    for idx, item in enumerate(items):
        mp_item = item.GetMediaPoolItem()
        if not mp_item:
            log.warning("Audio item %d has no media pool item (generator?); skipping", idx)
            continue

        segments = resolve_item_to_segments(project, item, outer_fps=fps)
        if not segments:
            log.warning(
                "Audio item %d ('%s') could not be resolved to a source file; skipping",
                idx,
                mp_item.GetName() or "?",
            )
            continue

        # A retimed item plays ``speed`` source seconds per timeline second.
        segments, speed, skip_reason = apply_item_speed(item, mp_item, segments)
        if not segments:
            log.warning(
                "Audio item %d ('%s') skipped: %s",
                idx,
                mp_item.GetName() or "?",
                skip_reason,
            )
            continue

        duration_frames = item.GetDuration()
        timeline_offset_frame = item.GetStart() - tl_start
        seg_tuples = [(str(s.path), s.in_s, s.out_s) for s in segments]
        first_seg = segments[0]
        first_fps = first_seg.source_fps or fps
        first_in_frame = int(round(first_seg.in_s * first_fps))
        first_out_frame = int(round(first_seg.out_s * first_fps))

        source_name = str(mp_item.GetName() or f"item_{idx}")
        if len(segments) > 1:
            source_name = f"{source_name} (compound, {len(segments)} segments)"

        out.append(
            ClipAudioSpec(
                item_index=idx,
                source_name=source_name,
                source_path=str(first_seg.path),
                source_in_frame=first_in_frame,
                source_out_frame=first_out_frame,
                timeline_offset_s=timeline_offset_frame / fps,
                duration_s=duration_frames / fps,
                segments=seg_tuples,
                speed=speed,
            )
        )

    return out


# ---------------------------------------------------------------------------
# ffmpeg — one WAV per spec
# ---------------------------------------------------------------------------


def _require_ffmpeg() -> None:
    tools.require_tool("ffmpeg")


def _extract_wav(
    seg_path: str,
    in_s: float,
    out_s: float,
    wav: Path,
    sample_rate: int,
    channels: int,
    speed: float = 1.0,
) -> None:
    """One ffmpeg range-extract to a mono WAV. Raises ``RuntimeError`` on failure or timeout."""
    from ..media.ffmpeg_audio import extract_range_wav  # lazy

    extract_range_wav(
        seg_path, in_s, out_s, wav, sample_rate, channels, speed, what="ffmpeg per-clip extract"
    )


def extract_per_clip_audio(
    specs: list[ClipAudioSpec],
    out_dir: Path,
    sample_rate: int = 16000,
    channels: int = 1,
) -> list[ClipAudioSpec]:
    """Extract one WAV per spec into ``out_dir``. Mutates specs' ``wav_path``.

    The FPS hint used to derive source frames lives on the spec indirectly
    (timeline-offset + duration); for ffmpeg we work in seconds from the
    source start — converting frames back via ``source_in_frame / fps``
    would introduce drift, so we use the duration directly alongside the
    frame-derived in-point via ``source_in_frame``. Because ffmpeg's ``-ss``
    accepts fractional seconds, we read FPS from each source via ffprobe
    only as a last resort; specs already carry the timeline fps through
    ``timeline_offset_s`` and ``duration_s``.
    """
    import tempfile

    _require_ffmpeg()
    out_dir.mkdir(parents=True, exist_ok=True)

    for spec in specs:
        wav = out_dir / f"clip_{spec.item_index:03d}_{spec.cache_key[:8]}.wav"
        segments = spec.segments or [
            (spec.source_path, spec.source_in_frame / _probe_fps(Path(spec.source_path)), None)
        ]

        # Validate sources up front so we fail fast rather than mid-concat.
        for seg_path, _, _ in segments:
            tools.refuse_option_like(seg_path)
            p = Path(seg_path)
            if not p.exists():
                raise FileNotFoundError(f"Source file missing: {p}")

        if len(segments) == 1:
            seg_path, in_s, out_s = segments[0]
            # Single-segment fast path.
            if out_s is None:
                out_s = in_s + spec.duration_s * spec.speed
            _extract_wav(seg_path, in_s, out_s, wav, sample_rate, channels, spec.speed)
        else:
            # Multi-segment: extract each to a temp wav then concat.
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                seg_wavs: list[Path] = []
                for i, (seg_path, in_s, out_s) in enumerate(segments):
                    seg_wav = tmp_dir / f"seg_{i:03d}.wav"
                    try:
                        _extract_wav(seg_path, in_s, out_s, seg_wav, sample_rate, channels)
                    except RuntimeError as exc:
                        raise RuntimeError(f"{exc} (segment {i})") from exc
                    seg_wavs.append(seg_wav)

                concat_list = tmp_dir / "concat.txt"
                concat_list.write_text("".join(f"file '{w}'\n" for w in seg_wavs))
                r = tools.run(
                    tools.ffmpeg(
                        "-y",
                        "-loglevel",
                        "error",
                        "-f",
                        "concat",
                        "-safe",
                        "0",
                        "-i",
                        str(concat_list),
                        "-c",
                        "copy",
                        str(wav),
                    ),
                    tools.CONCAT_TIMEOUT_S,
                    "ffmpeg per-clip concat",
                )
                if r.returncode != 0:
                    raise RuntimeError(f"ffmpeg per-clip concat failed: {r.stderr.strip()}")

        spec.wav_path = str(wav)

    return specs


def _probe_fps(src: Path) -> float:
    """Return the media fps via ffprobe, or 24.0 as a last-ditch fallback.

    Audio-only sources return 0 — the caller uses timeline-derived duration
    in that case, so we just need a non-zero divisor.
    """
    tools.refuse_option_like(src)
    if not tools.find_tool("ffprobe"):
        return 24.0
    try:
        r = tools.run(
            tools.ffprobe(
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=r_frame_rate",
                "-of",
                "json",
                str(src),
            ),
            tools.FFPROBE_TIMEOUT_S,
            f"ffprobe of {src.name}",
        )
    except RuntimeError:
        return 24.0
    if r.returncode != 0:
        return 24.0
    try:
        payload = json.loads(r.stdout)
        streams = payload.get("streams") or []
        if not streams:
            return 24.0
        rate = streams[0].get("r_frame_rate", "24/1")
        num, den = rate.split("/")
        fps = float(num) / max(float(den), 1.0)
        return fps if fps > 0 else 24.0
    except Exception:
        return 24.0


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------


def cache_path_for(spec: ClipAudioSpec, root: Path | None = None) -> Path:
    base = root or CACHE_ROOT
    base.mkdir(parents=True, exist_ok=True)
    return base / f"{spec.cache_key}.json"


def cache_meta(
    spec: ClipAudioSpec,
    provider: str | None,
    model: str | None = None,
    language: str | None = None,
) -> dict:
    """The signature meta a transcript of ``spec`` made now would carry (``core.cache_sig``)."""
    from ..core import cache_sig
    from . import registry

    return cache_sig.build_meta(
        "per_clip_stt",
        provider=(provider or "").lower() or None,
        model=model,
        language=language,
        # who-spoke-when depends on the diarizer: v1-labelled entries are a miss, not a stale hit
        diarize_model=registry.default_diarize_model(provider or ""),
        **cache_sig.source_parts(*(seg[0] for seg in spec.segments)),
    )


def _diarize_pinned() -> bool:
    """A user who names a diarize model gets that model: a legacy transcript is not served for it."""
    from . import deepgram

    return deepgram.diarize_model_pinned()


def load_cached_entry(
    spec: ClipAudioSpec,
    root: Path | None = None,
    meta: dict | None = None,
) -> tuple[list[dict] | None, bool]:
    """``(words, legacy)``: the cached word list for ``spec`` (None on a miss) and whether it is a legacy hit.

    With ``meta`` (from :func:`cache_meta`) the entry must carry the same signature: a
    different provider, model, language, diarize model or source file is a miss, logged with
    the reason. An entry written before the diarize model was part of the signature (it has none)
    is a **legacy hit**: the transcript is as good as it was, only its words carry no
    ``speaker_confidence``; nobody pays again for it unless they ask for a refresh, or name a
    diarize model with ``CUTMASTER_DEEPGRAM_DIARIZE_MODEL`` (then it is a miss).
    """
    path = cache_path_for(spec, root)
    if not path.exists():
        return None, False
    try:
        payload = json.loads(path.read_text())
    except Exception as exc:
        log.warning("per-clip cache %s unreadable: %s", path, exc)
        return None, False
    words = payload.get("words")
    if not isinstance(words, list):
        return None, False
    if meta is not None:
        from ..core import cache_sig

        stored = payload.get("meta")
        if cache_sig.miss_reasons(stored, meta):
            legacy = (
                "diarize_model" in meta
                and not _diarize_pinned()
                and isinstance(stored, dict)
                and "diarize_model" not in stored
                and stored.get("signature") == cache_sig.without(meta, "diarize_model")["signature"]
            )
            if legacy:
                return words, True
            cache_sig.check(stored, meta, f"per-clip STT {spec.source_name}")
            return None, False
    return words, False


def load_cached_words(
    spec: ClipAudioSpec,
    root: Path | None = None,
    meta: dict | None = None,
) -> list[dict] | None:
    """Return the cached word list for ``spec`` or None on miss (see :func:`load_cached_entry`)."""
    return load_cached_entry(spec, root, meta)[0]


def save_cached_words(
    spec: ClipAudioSpec,
    words: list[dict],
    root: Path | None = None,
    meta: dict | None = None,
) -> None:
    path = cache_path_for(spec, root)
    payload = {
        "cache_key": spec.cache_key,
        "source_path": spec.source_path,
        "source_in_frame": spec.source_in_frame,
        "source_out_frame": spec.source_out_frame,
        "words": words,
    }
    if meta is not None:
        payload["meta"] = meta
    path.write_text(json.dumps(payload))


# ---------------------------------------------------------------------------
# Stitching
# ---------------------------------------------------------------------------


def _stitch_one(spec: ClipAudioSpec, clip_words: list[dict]) -> list[dict]:
    """Offset per-clip word timestamps into timeline seconds + annotate.

    Words whose ``end_time`` exceeds the clip's duration are silently
    dropped — Gemini occasionally extrapolates past the clip end, same
    failure mode v1 guarded against at the global level.
    """
    metadata = spec.metadata()
    offset = spec.timeline_offset_s
    limit = spec.duration_s + 0.25  # grace

    stitched: list[dict] = []
    for w in clip_words:
        end = float(w.get("end_time", 0.0))
        if end > limit:
            continue
        start = float(w.get("start_time", 0.0))
        out: dict = {
            "word": w.get("word", ""),
            "speaker_id": w.get("speaker_id", "S1"),
            "start_time": round(start + offset, 3),
            "end_time": round(end + offset, 3),
            "clip_index": spec.item_index,
            "clip_metadata": metadata,
        }
        if w.get("confidence") is not None:
            out["confidence"] = w["confidence"]
        if w.get("speaker_confidence") is not None:
            out["speaker_confidence"] = w["speaker_confidence"]
        stitched.append(out)
    return stitched


def stitch_transcripts(
    specs: list[ClipAudioSpec],
    per_clip_words: list[list[dict]],
) -> list[dict]:
    """Flatten per-clip word lists into one timeline-ordered transcript.

    ``per_clip_words[i]`` is the STT result for ``specs[i]``; the two lists
    must share an index. Output is sorted by timeline ``start_time`` so the
    Director still sees words in playback order even if upstream sorted
    specs differently.
    """
    if len(specs) != len(per_clip_words):
        raise ValueError(
            f"specs ({len(specs)}) and per_clip_words ({len(per_clip_words)}) "
            "must have the same length"
        )
    flat: list[dict] = []
    for spec, words in zip(specs, per_clip_words, strict=True):
        flat.extend(_stitch_one(spec, words))
    flat.sort(key=lambda w: w["start_time"])
    return flat


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


async def transcribe_per_clip(
    specs: list[ClipAudioSpec],
    *,
    use_cache: bool = True,
    refresh: bool = False,
    cache_root: Path | None = None,
    max_concurrency: int = 4,
    transcribe_fn=None,
    provider: str | None = None,
    model: str | None = None,
    language: str | None = None,
) -> tuple[list[dict], dict]:
    """Run STT across every spec, returning ``(stitched_transcript, stats)``.

    ``transcribe_fn(spec) -> list[dict]`` is injectable so tests avoid
    Gemini; default implementation calls :func:`stt.transcribe_audio` on
    ``spec.wav_path`` and unwraps the Pydantic result.

    ``provider`` overrides the STT backend per run (``"gemini"`` or
    ``"deepgram"``); used by pipeline to honour the user's Preset-screen
    choice without mutating env vars. When ``transcribe_fn`` is supplied
    the provider value is ignored (tests own the dispatch).

    Cache isolation: when ``cache_root`` is left as ``None``, each
    provider gets its own subdirectory under :data:`CACHE_ROOT`
    (``per-clip-stt/<provider>/``) so switching providers mid-run never
    serves a stale cross-provider transcript. Tests supply an explicit
    ``cache_root`` and bypass that logic.

    ``model`` and ``language`` are passed to the provider and are part of the cache signature,
    as are the provider and each source file's size and mtime (:func:`cache_meta`).

    ``refresh`` transcribes every clip again (and overwrites its cache entry): the explicit way
    to get ``speaker_confidence`` for transcripts cached before the diarize model was recorded.

    Stats: ``{"cache_hits": n, "cache_misses": n, "legacy_cache_hits": n, "dropped": n}``;
    ``legacy_cache_hits`` (present only when there was one) counts hits whose entry has no
    diarize model (no ``speaker_confidence``).
    """
    if transcribe_fn is None:
        transcribe_fn = _make_default_transcribe(provider, model, language)

    if cache_root is None and provider:
        cache_root = CACHE_ROOT / provider.lower()
    if model is None and provider:
        from . import registry

        model = registry.default_model(provider)

    sem = asyncio.Semaphore(max(1, max_concurrency))
    results: list[list[dict]] = [[] for _ in specs]
    stats = {"cache_hits": 0, "cache_misses": 0, "dropped": 0}

    async def _one(i: int, spec: ClipAudioSpec) -> None:
        # A caller that names no provider (a test with its own ``transcribe_fn``) gets no signature.
        meta = cache_meta(spec, provider, model, language) if (provider or language) else None
        if use_cache and not refresh:
            cached, legacy = load_cached_entry(spec, cache_root, meta)
            if cached is not None:
                results[i] = cached
                stats["cache_hits"] += 1
                if legacy:
                    stats["legacy_cache_hits"] = stats.get("legacy_cache_hits", 0) + 1
                return
        stats["cache_misses"] += 1
        async with sem:
            words = await asyncio.to_thread(transcribe_fn, spec)
        if use_cache:
            save_cached_words(spec, words, cache_root, meta)
        results[i] = words

    await asyncio.gather(*(_one(i, s) for i, s in enumerate(specs)))

    stitched = stitch_transcripts(specs, results)
    stats["dropped"] = sum(len(w) for w in results) - len(stitched)
    return stitched, stats


def _make_default_transcribe(
    provider: str | None, model: str | None = None, language: str | None = None
):
    """Bind ``provider`` (and model, language) into a closure matching ``transcribe_fn``'s signature."""

    def _run(spec: ClipAudioSpec) -> list[dict]:
        if not spec.wav_path:
            raise ValueError(
                f"spec for item {spec.item_index} has no wav_path — call "
                "extract_per_clip_audio first"
            )
        from . import transcribe_audio  # lazy

        if model is None and language is None:
            resp = transcribe_audio(Path(spec.wav_path), provider=provider)
        else:
            resp = transcribe_audio(Path(spec.wav_path), model, provider, language=language)
        return [w.model_dump() for w in resp.words]

    return _run


# Kept for callers that imported the old name directly.
def _default_transcribe(spec: ClipAudioSpec) -> list[dict]:
    return _make_default_transcribe(None)(spec)


# ---------------------------------------------------------------------------
# Prompt helper
# ---------------------------------------------------------------------------


def clip_metadata_table(transcript: list[dict]) -> str:
    """Render a compact markdown table of clip metadata for the Director.

    Consumed by :func:`director._clip_metadata_block`. Returns an empty
    string when the transcript has no ``clip_metadata`` annotations (v1
    transcripts + the concatenated-audio path both satisfy that).
    """
    seen: dict[int, dict] = {}
    for w in transcript:
        idx = w.get("clip_index")
        if idx is None:
            continue
        if idx not in seen:
            seen[idx] = w.get("clip_metadata") or {}
    if not seen:
        return ""

    lines = [
        "| clip | source | duration | timeline pos |",
        "|------|--------|---------:|-------------:|",
    ]
    for idx in sorted(seen):
        meta = seen[idx]
        name = meta.get("source_name", "?")
        dur = meta.get("duration_s", 0.0)
        off = meta.get("timeline_offset_s", 0.0)
        lines.append(f"| {idx} | {name} | {dur:.1f}s | {off:.1f}s |")
    return "\n".join(lines)


@dataclass
class PerClipStatus:
    """Stage summary for the /events SSE + run state."""

    specs_total: int
    cache_hits: int
    cache_misses: int
    words_total: int
    dropped_out_of_range: int
    items: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "specs_total": self.specs_total,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "words_total": self.words_total,
            "dropped_out_of_range": self.dropped_out_of_range,
            "items": self.items,
        }
