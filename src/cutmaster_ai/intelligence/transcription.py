"""Whole-timeline transcription — extract audio + STT in one MCP call.

Chains :func:`cutmaster.media.ffmpeg_audio.read_audio_sources` (the one Resolve read),
:func:`cutmaster.media.ffmpeg_audio.write_segments_wav` (ffmpeg) and
:func:`cutmaster.stt.base.transcribe_audio` so callers don't have to juggle a temp WAV. The
intermediate audio is deleted on success; ``keep_audio=True`` keeps it for debugging.
The Resolve gate is held only while the timeline's audio items are read; ffmpeg and the
speech-to-text call run with it released.
"""

from __future__ import annotations

import json
from pathlib import Path

from .. import resolve_gate
from ..addressing import resolve_timeline
from ..config import mcp
from ..cutmaster.media.ffmpeg_audio import read_audio_sources, write_segments_wav
from ..cutmaster.stt.base import DEFAULT_PROVIDER, transcribe_audio
from ..errors import TimelineNotFound, safe_resolve_call
from ..resolve import _boilerplate, _resolve_safe_dir
from ..utils import jobs

_VALID_FORMATS = ("json", "srt", "vtt", "txt")


def _find_timeline(project, name: str = "", timeline_id: str = ""):
    """Return a timeline by id, else by name, else the current one.

    Addressed without switching Resolve's current timeline; a name that matches two
    timelines raises ``AmbiguousAddress`` listing their ids.
    """
    ref = timeline_id or name
    if ref:
        return resolve_timeline(project, ref)
    tl = project.GetCurrentTimeline()
    if tl is None:
        raise TimelineNotFound("No current timeline — open one or pass timeline_name.")
    return tl


def _fmt_ts(seconds: float, *, vtt: bool = False) -> str:
    """``HH:MM:SS,mmm`` (SRT) or ``HH:MM:SS.mmm`` (VTT)."""
    total_ms = max(0, int(round(seconds * 1000)))  # carry first: 1.9996 s is 2000 ms, not 1.1000
    h, rem = divmod(total_ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    sec, ms = divmod(rem, 1000)
    sep = "." if vtt else ","
    return f"{h:02d}:{m:02d}:{sec:02d}{sep}{ms:03d}"


def _group_into_cues(
    words: list[dict],
    *,
    max_gap_s: float = 0.8,
    max_duration_s: float = 5.0,
    max_chars: int = 84,
) -> list[dict]:
    """Group word-level entries into subtitle cues.

    Splits on: speaker change, gap above ``max_gap_s``, cue length above
    ``max_duration_s``, or text length above ``max_chars``.
    """
    cues: list[dict] = []
    if not words:
        return cues

    cur: dict | None = None
    for w in words:
        text = (w.get("word") or "").strip()
        if not text:
            continue
        start = float(w.get("start_time", 0.0))
        end = float(w.get("end_time", start))
        speaker = w.get("speaker_id") or "S1"

        if cur is None:
            cur = {"start": start, "end": end, "speaker": speaker, "text": text}
            continue

        gap = start - cur["end"]
        prospective = (cur["text"] + " " + text).strip()
        if (
            speaker != cur["speaker"]
            or gap > max_gap_s
            or (end - cur["start"]) > max_duration_s
            or len(prospective) > max_chars
        ):
            cues.append(cur)
            cur = {"start": start, "end": end, "speaker": speaker, "text": text}
        else:
            cur["end"] = end
            cur["text"] = prospective

    if cur is not None:
        cues.append(cur)
    return cues


def _render_srt(cues: list[dict]) -> str:
    lines: list[str] = []
    for i, c in enumerate(cues, start=1):
        lines.append(str(i))
        lines.append(f"{_fmt_ts(c['start'])} --> {_fmt_ts(c['end'])}")
        lines.append(c["text"])
        lines.append("")
    return "\n".join(lines)


def _render_vtt(cues: list[dict]) -> str:
    lines: list[str] = ["WEBVTT", ""]
    for c in cues:
        lines.append(f"{_fmt_ts(c['start'], vtt=True)} --> {_fmt_ts(c['end'], vtt=True)}")
        lines.append(c["text"])
        lines.append("")
    return "\n".join(lines)


def _render_txt(cues: list[dict]) -> str:
    return "\n".join(f"[{_fmt_ts(c['start'])}] {c['text']}" for c in cues)


def transcribe_timeline_to_file(
    timeline_name: str = "",
    output_dir: str = "",
    audio_track: int = 0,
    provider: str = "",
    output_format: str = "json",
    keep_audio: bool = False,
    timeline_id: str = "",
) -> dict:
    """Extract a timeline's audio, transcribe it and write the transcript; returns a result dict.

    The plain function behind ``cutmaster_transcribe_timeline`` (the ``cutmaster-ai transcribe``
    command and other repos call this one). Hold the Resolve gate around it as the MCP wrapper
    does; the audio read is the only step that keeps it: ffmpeg and the speech-to-text step
    run with it released. Keys: ``path``, ``timeline``, ``provider``,
    ``duration_s``, ``word_count``, ``audio_kept``, ``audio_path``.
    """
    if output_format not in _VALID_FORMATS:
        raise ValueError(f"output_format must be one of {_VALID_FORMATS}, got {output_format!r}.")

    _, project, _ = _boilerplate()
    tl = _find_timeline(project, timeline_name, timeline_id)
    tl_name = tl.GetName() or "timeline"

    out_root = output_dir.strip() or str(
        Path.home() / "Documents" / "resolve-exports" / "transcripts"
    )
    out_root = _resolve_safe_dir(out_root)
    out_dir = Path(out_root).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    safe_stem = "".join(c if c.isalnum() or c in "-_." else "_" for c in tl_name) or "timeline"
    transcript_path = out_dir / f"{safe_stem}.{output_format}"

    audio_dest = out_dir / (f"{safe_stem}.wav" if keep_audio else f".{safe_stem}.tmp.wav")

    try:
        track_arg = audio_track if audio_track and audio_track > 0 else None
        _, segments, _skipped = read_audio_sources(tl, track_arg)  # the only Resolve calls

        chosen_provider = (provider or DEFAULT_PROVIDER).lower()
        with resolve_gate.released():  # ffmpeg and speech-to-text need no Resolve call
            audio_info = write_segments_wav(segments, audio_dest)
            transcript = transcribe_audio(audio_dest, provider=chosen_provider)
        words = [w.model_dump() for w in transcript.words]

        if output_format == "json":
            payload = {
                "timeline": tl_name,
                "duration_s": audio_info["duration_s"],
                "provider": chosen_provider,
                "words": words,
            }
            transcript_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        else:
            cues = _group_into_cues(words)
            if output_format == "srt":
                transcript_path.write_text(_render_srt(cues), encoding="utf-8")
            elif output_format == "vtt":
                transcript_path.write_text(_render_vtt(cues), encoding="utf-8")
            else:  # txt
                transcript_path.write_text(_render_txt(cues), encoding="utf-8")

        return {
            "path": str(transcript_path),
            "timeline": tl_name,
            "provider": chosen_provider,
            "duration_s": audio_info["duration_s"],
            "word_count": len(words),
            "audio_kept": bool(keep_audio),
            "audio_path": str(audio_dest) if keep_audio else None,
        }
    finally:
        if not keep_audio:
            try:
                audio_dest.unlink(missing_ok=True)
            except Exception:
                pass


def _run_in_background(**kwargs) -> dict:
    """The job body: the same work, holding the Resolve gate on this worker thread."""
    with resolve_gate.hold("transcribe_timeline"):
        return transcribe_timeline_to_file(**kwargs)


@mcp.tool
@safe_resolve_call
def cutmaster_transcribe_timeline(
    timeline_name: str = "",
    output_dir: str = "",
    audio_track: int = 0,
    provider: str = "",
    output_format: str = "json",
    keep_audio: bool = False,
    timeline_id: str = "",
    background: bool = False,
) -> str:
    """Transcribe an entire timeline's audio in one call.

    Extracts the timeline's audio to a temp WAV (via ffmpeg on source
    files — no Resolve render queue), then transcribes with Deepgram or
    Gemini. Word-level timestamps with diarization (Deepgram) are
    preserved. Sends the timeline's audio to the chosen provider (Deepgram or
    Google Gemini).

    Args:
        timeline_name: Timeline to transcribe. Empty = current timeline. A name that
            matches two timelines is refused; pass ``timeline_id`` then.
        output_dir: Directory to write the transcript into. Empty =
            ``~/Documents/resolve-exports/transcripts``.
        audio_track: 1-based audio track index. ``0`` = auto-pick
            (prefers dialogue-labelled tracks).
        provider: ``"deepgram"`` or ``"gemini"``. Empty = env default
            (``CUTMASTER_STT_PROVIDER``, else Deepgram if its key is set,
            else Gemini).
        output_format: ``json`` | ``srt`` | ``vtt`` | ``txt``. JSON
            preserves per-word timestamps + speaker IDs + confidence.
        keep_audio: If True, leave the intermediate WAV next to the
            transcript instead of deleting it.
        timeline_id: Timeline unique id; takes precedence over ``timeline_name``.
            Resolve's current timeline is not changed either way.
        background: If True, return ``{job_id}`` at once and run the work in a background
            job; poll it with ``cutmaster_job_status``. The timeline is checked first, so a
            wrong name fails here, not in the job.

    Returns:
        JSON string with ``path``, ``timeline``, ``provider``,
        ``duration_s``, and ``word_count`` (with ``background``: ``job_id`` and ``state``;
        the same keys arrive in the job's ``result``).
    """
    kwargs = {
        "timeline_name": timeline_name,
        "output_dir": output_dir,
        "audio_track": audio_track,
        "provider": provider,
        "output_format": output_format,
        "keep_audio": keep_audio,
        "timeline_id": timeline_id,
    }
    if not background:
        return json.dumps(transcribe_timeline_to_file(**kwargs), indent=2)

    if output_format not in _VALID_FORMATS:
        raise ValueError(f"output_format must be one of {_VALID_FORMATS}, got {output_format!r}.")
    _, project, _ = _boilerplate()
    tl = _find_timeline(project, timeline_name, timeline_id)  # fail here, not in the job
    kwargs["timeline_id"] = tl.GetUniqueId()
    job_id = jobs.start_job("transcribe_timeline", _run_in_background, **kwargs)
    return json.dumps(
        {
            "job_id": job_id,
            "state": "running",
            "timeline": tl.GetName(),
            "poll": "cutmaster_job_status",
        },
        indent=2,
    )
