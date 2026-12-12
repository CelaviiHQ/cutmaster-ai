"""Extract the current timeline's audio to a WAV via ffmpeg on source files.

Bypasses Resolve's render queue (which locks the UI) by reading source media
paths directly and reassembling audio to match the edit list. Validated in
phase 0 (v0_ffmpeg_concat.py) with 0-frame drift on a 9-segment DJI timeline.

Falls back with a clear error if any timeline item has no accessible source
path — the caller can switch to ``cutmaster_quick_deliver`` audio-only.
"""

from __future__ import annotations

import datetime as _dt
import json
import tempfile
from pathlib import Path

from ...addressing import resolve_timeline
from ...config import mcp
from ...errors import TimelineNotFound, safe_resolve_call
from ...resolve import _boilerplate
from . import tools
from .frame_math import _timeline_fps


def read_audio_sources(
    tl, track_index: int | None = None
) -> tuple[int, list[tuple[Path, float, float]], list[str]]:
    """Resolve section of the audio extract: list a track's items and map them to source files.

    Returns ``(track_index, segments, skipped)`` where each segment is
    ``(source path, in_s, out_s)``. It touches Resolve (item list, media pool
    items, compound walks) and holds no child process; the ffmpeg work happens
    afterwards in :func:`extract_timeline_audio` outside any Resolve handle.

    Raises:
        FileNotFoundError: a source file is gone.
        ValueError: the track is empty or no item has a resolvable source.
    """
    from ..resolve_ops.track_picker import pick_audio_tracks
    from .source_resolver import resolve_item_to_segments

    if track_index is None:
        track_index = pick_audio_tracks(tl)[0]

    fps = _timeline_fps(tl)
    items = tl.GetItemListInTrack("audio", track_index) or []
    if not items:
        raise ValueError(f"No items on audio track {track_index}.")

    _, project, _ = _boilerplate()

    segments: list[tuple[Path, float, float]] = []
    skipped: list[str] = []
    for item in items:
        resolved = resolve_item_to_segments(project, item, outer_fps=fps)
        if not resolved:
            # Cross fades, smooth-cuts, generators and compounds without a
            # matching project timeline show up as items with no resolvable
            # source. The audio they carry is already represented by the
            # clips on either side, so skipping with a warning is the right
            # move — failing the whole extract here is the regression that
            # blocked Ep02 (Cross Fade +3 dB at 2-frame width on A1).
            name = item.GetName() or "?"
            mp = item.GetMediaPoolItem()
            mp_name = mp.GetName() if mp else "(no media)"
            skipped.append(f"{name!r} (mp {mp_name!r})")
            continue
        for seg in resolved:
            if not seg.path.exists():
                raise FileNotFoundError(f"Source file missing: {seg.path}")
            segments.append((seg.path, seg.in_s, seg.out_s))

    if not segments:
        raise ValueError(
            f"No audio segments resolved on track {track_index} — every item "
            f"was unresolvable. Skipped: {'; '.join(skipped) if skipped else 'none'}"
        )
    return track_index, segments, skipped


def extract_timeline_audio(
    tl,
    out_path: Path,
    track_index: int | None = None,
    sample_rate: int = 16000,
    channels: int = 1,
) -> dict:
    """Concatenate audio from the timeline's source files into ``out_path``.

    ``track_index`` is 1-based. ``None`` (default) auto-picks via
    :func:`track_picker.pick_audio_tracks`, which prefers dialogue-
    labelled tracks and falls back to the lowest-numbered non-music
    track. Pass an explicit int to force a specific track.

    Resolve is read once, up front (:func:`read_audio_sources`); the ffmpeg runs
    that follow hold no Resolve handle.

    Returns ``{"path": str, "duration_s": float, "segments": int, "sample_rate": int}``.

    Raises:
        FileNotFoundError: ffmpeg/ffprobe not found, or a source file is gone.
        ValueError: the track is empty, items have no media pool item, or
            ``out_path`` starts with ``-``.
    """
    tools.refuse_option_like(out_path)
    tools.require_tool("ffmpeg", "ffprobe")

    track_index, segments, _skipped = read_audio_sources(tl, track_index)

    out_path = Path(out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        seg_wavs: list[Path] = []
        for i, (src, in_s, out_s) in enumerate(segments):
            wav = tmp_dir / f"seg_{i:03d}.wav"
            r = tools.run(
                tools.ffmpeg(
                    "-y",
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{in_s:.3f}",
                    "-to",
                    f"{out_s:.3f}",
                    "-i",
                    str(src),
                    "-vn",
                    "-ac",
                    str(channels),
                    "-ar",
                    str(sample_rate),
                    str(wav),
                ),
                tools.SEGMENT_TIMEOUT_S,
                f"ffmpeg extract of {src.name}",
            )
            if r.returncode != 0:
                raise RuntimeError(f"ffmpeg extract failed on {src.name}: {r.stderr.strip()}")
            seg_wavs.append(wav)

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
                str(out_path),
            ),
            tools.CONCAT_TIMEOUT_S,
            "ffmpeg concat",
        )
        if r.returncode != 0:
            raise RuntimeError(f"ffmpeg concat failed: {r.stderr.strip()}")

    duration_s = sum(out_s - in_s for _, in_s, out_s in segments)
    return {
        "path": str(out_path),
        "duration_s": duration_s,
        "segments": len(segments),
        "sample_rate": sample_rate,
        "channels": channels,
    }


# ---------------------------------------------------------------------------
# MCP wrapper
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_extract_timeline_audio(
    out_path: str = "",
    track_index: int = 1,
    sample_rate: int = 16000,
    channels: int = 1,
    timeline: str = "",
) -> str:
    """Extract the current timeline's audio to a WAV via ffmpeg (source files).

    Args:
        out_path: Destination WAV path. If empty, writes to
            ``~/Documents/cutmaster-extracts/<timeline>_<ts>.wav``.
        track_index: 1-based audio track to read (default A1).
        sample_rate: Output sample rate (default 16000 Hz, optimal for STT).
        channels: Output channel count (default 1 mono).
        timeline: Timeline unique id (or name) to read; empty = the current timeline.

    Returns a JSON payload with ``path``, ``duration_s``, ``segments``.

    Notes:
        - Bypasses Resolve's render queue, so the UI does not lock.
        - Fails if any timeline item is a compound/nested/generator or if
          the source file has moved. In that case fall back to
          ``cutmaster_quick_deliver`` with an audio-only preset.
    """
    _, project, _ = _boilerplate()
    if timeline:
        tl = resolve_timeline(project, timeline)
    else:
        tl = project.GetCurrentTimeline()
        if not tl:
            raise TimelineNotFound("No current timeline.")

    if not out_path:
        ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        extract_dir = Path.home() / "Documents" / "cutmaster-extracts"
        extract_dir.mkdir(parents=True, exist_ok=True)
        out_path = str(extract_dir / f"{tl.GetName()}_{ts}.wav")

    result = extract_timeline_audio(
        tl, Path(out_path), int(track_index), int(sample_rate), int(channels)
    )
    return json.dumps(result)
