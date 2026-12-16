"""Extract a timeline audio track to a WAV whose clock is the timeline's clock.

Bypasses Resolve's render queue (which locks the UI) by reading source media
paths directly and reassembling audio to match the edit list. Each audio item is
placed at its own timeline position: ``t = 0`` in the WAV is the timeline's first
frame, silence fills the gaps between items and before a late first item, and a
retimed item is time-stretched to the length it plays on the timeline. A word the
speech-to-text engine stamps at ``t`` seconds therefore sits at ``t`` seconds on the
timeline (frame ``timeline_start + round(t * fps)``), which is what every consumer
downstream (Director segments, ``resolve_segments``, markers, captions,
``execute_plan``) assumes.

Falls back with a clear error if any timeline item has no accessible source
path — the caller can switch to ``cutmaster_quick_deliver`` audio-only.
"""

from __future__ import annotations

import datetime as _dt
import functools
import json
import tempfile
import wave
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

from ...addressing import resolve_timeline
from ...config import mcp
from ...errors import TimelineNotFound, safe_resolve_call
from ...resolve import _boilerplate
from . import tools
from .frame_math import _timeline_fps, _timeline_start_frame

#: Speeds closer to 1 than this are normal speed (``GetSpeed`` reads 149.99999999999997 for 150%).
_SPEED_EPS = 1e-3


class AudioSegment(NamedTuple):
    """One contiguous range of one source file and where it plays on the timeline."""

    path: Path
    in_s: float  # seconds into the source file
    out_s: float  # exclusive; the source range read is ``out_s - in_s`` long
    start_s: float  # seconds from the timeline start where this piece begins to play
    speed: float = 1.0  # source seconds consumed per timeline second

    @property
    def placed_s(self) -> float:
        """Seconds this piece occupies on the timeline."""
        return (self.out_s - self.in_s) / self.speed


def atempo_filter(speed: float) -> str:
    """ffmpeg ``atempo`` chain for ``speed`` (each stage is limited to 0.5 to 100)."""
    stages: list[float] = []
    remaining = float(speed)
    while remaining < 0.5:
        stages.append(0.5)
        remaining /= 0.5
    while remaining > 100.0:
        stages.append(100.0)
        remaining /= 100.0
    stages.append(remaining)
    return ",".join(f"atempo={s:.9g}" for s in stages)


@functools.lru_cache(maxsize=256)
def _channels_per_stream(path: str, mtime_ns: int, size: int) -> tuple[int, ...]:
    """Channel count of each audio stream of ``path`` (ffprobe); ``()`` when it cannot be read.

    ``mtime_ns`` and ``size`` are only part of the cache key, so a file re-rendered to the same
    path is probed again.
    """
    try:
        r = tools.run(
            tools.ffprobe(
                "-v",
                "error",
                "-select_streams",
                "a",
                "-show_entries",
                "stream=channels",
                "-of",
                "csv=p=0",
                path,
            ),
            tools.FFPROBE_TIMEOUT_S,
            f"ffprobe of {Path(path).name}",
        )
    except RuntimeError:
        return ()
    if r.returncode != 0:
        return ()
    counts: list[int] = []
    for line in (getattr(r, "stdout", "") or "").splitlines():
        line = line.strip().rstrip(",")
        if line.isdigit():
            counts.append(int(line))
    return tuple(counts)


def audio_stream_channels(src) -> tuple[int, ...]:
    """Channels of each audio stream of ``src``, in stream order (``()`` if it cannot be probed)."""
    path = Path(src)
    try:
        st = path.stat()
    except OSError:
        return ()
    return _channels_per_stream(str(path), st.st_mtime_ns, st.st_size)


def merge_streams_filter(stream_channels: tuple[int, ...], tail: str = "") -> str:
    """filter_complex that sums every audio stream of input 0 into one mono stream ``[a]``.

    ``amerge`` joins the streams' channels side by side, and ``pan`` adds them up (gain 1 each:
    a channel that holds speech is not made quieter by a silent one beside it). ``tail`` is a
    further filter chain, such as ``atempo``, applied to the sum. Not ``-ac 1`` after ``amerge``:
    the merged channels have no layout, ffmpeg's downmix then keeps the first and the sum is
    averaged 1/N (measured: -24 dB against -18 dB for one live stream of two).
    """
    n = len(stream_channels)
    total = sum(stream_channels)
    inputs = "".join(f"[0:a:{i}]" for i in range(n))
    summed = "+".join(f"c{i}" for i in range(total))
    chain = f"{inputs}amerge=inputs={n},pan=mono|c0={summed}"
    if tail:
        chain += f",{tail}"
    return f"{chain}[a]"


def extract_range_wav(
    src,
    in_s: float,
    out_s: float,
    wav: Path,
    sample_rate: int,
    channels: int,
    speed: float = 1.0,
    *,
    what: str = "ffmpeg extract",
) -> None:
    """Extract ``[in_s, out_s)`` of ``src`` to a 16-bit PCM WAV, time-stretched by ``speed``.

    A source with several audio streams (production MXF often carries one mono stream per
    channel) is summed over all of them, so the take is silent only if every stream is; ffmpeg's
    default would pick one stream, which can be a dead scratch channel. A single-stream source
    is read exactly as before. Video is never decoded (``-vn``).

    Raises ``RuntimeError`` on failure or timeout.
    """
    args = ["-y", "-loglevel", "error", "-ss", f"{in_s:.6f}", "-to", f"{out_s:.6f}", "-i", str(src)]
    stream_channels = audio_stream_channels(src)
    tempo = atempo_filter(speed) if abs(speed - 1.0) > _SPEED_EPS else ""
    if len(stream_channels) > 1:
        args += [
            "-vn",
            "-filter_complex",
            merge_streams_filter(stream_channels, tempo),
            "-map",
            "[a]",
            "-ac",
            str(channels),
            "-ar",
            str(sample_rate),
        ]
    else:
        args += ["-vn", "-ac", str(channels), "-ar", str(sample_rate)]
        if tempo:
            args += ["-af", tempo]
    args += ["-c:a", "pcm_s16le", str(wav)]
    r = tools.run(tools.ffmpeg(*args), tools.SEGMENT_TIMEOUT_S, f"{what} of {Path(src).name}")
    if r.returncode != 0:
        raise RuntimeError(f"{what} failed on {Path(src).name}: {r.stderr.strip()}")


def apply_item_speed(item, mp_item, resolved) -> tuple[list, float, str | None]:
    """Return ``(segments, speed, skip_reason)`` for ``item`` after its retime.

    ``resolve_item_to_segments`` sizes the source range by the item's timeline
    duration, which is only right at normal speed: at 200% the item plays two
    seconds of source per timeline second. A freeze (0%) or reverse (negative)
    cannot be a forward source range and is skipped; a nested timeline reads 0%
    too (measured on 21.2.1.7) and is kept at normal speed.
    """
    from ... import compat
    from ..resolve_ops.source_mapper import _item_clip_speed

    speed = _item_clip_speed(item, mp_item)
    if abs(speed - 1.0) <= _SPEED_EPS:
        return resolved, 1.0, None
    file_backed = bool(compat.get_clip_property(mp_item, "File Path"))
    if speed <= 0:
        if file_backed:
            return [], speed, f"speed reads {speed * 100:g}% (freeze or reverse)"
        return resolved, 1.0, None
    if not file_backed or len(resolved) != 1:
        return resolved, 1.0, None
    seg = resolved[0]
    return [replace(seg, out_s=seg.in_s + (seg.out_s - seg.in_s) * speed)], speed, None


def read_audio_sources(
    tl, track_index: int | None = None
) -> tuple[int, list[AudioSegment], list[str]]:
    """Resolve section of the audio extract: list a track's items and place them on the timeline.

    Returns ``(track_index, segments, skipped)`` where each segment is an
    :class:`AudioSegment` (source path, source range, timeline start, speed). It
    touches Resolve (item list, media pool items, compound walks) and holds no
    child process; the ffmpeg work happens afterwards in
    :func:`extract_timeline_audio` outside any Resolve handle.

    Raises:
        FileNotFoundError: a source file is gone.
        ValueError: the track is empty or no item has a resolvable source.
    """
    from ..resolve_ops.track_picker import pick_audio_tracks
    from .source_resolver import resolve_item_to_segments

    if track_index is None:
        track_index = pick_audio_tracks(tl)[0]

    fps = _timeline_fps(tl)
    tl_start = _timeline_start_frame(tl)
    items = tl.GetItemListInTrack("audio", track_index) or []
    if not items:
        raise ValueError(f"No items on audio track {track_index}.")

    _, project, _ = _boilerplate()

    segments: list[AudioSegment] = []
    skipped: list[str] = []
    for item in items:
        resolved = resolve_item_to_segments(project, item, outer_fps=fps)
        reason = None
        speed = 1.0
        if resolved:
            resolved, speed, reason = apply_item_speed(item, item.GetMediaPoolItem(), resolved)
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
            why = f": {reason}" if reason else ""
            skipped.append(f"{name!r} (mp {mp_name!r}){why}")
            continue
        at_s = (int(item.GetStart()) - tl_start) / fps
        for seg in resolved:
            if not seg.path.exists():
                raise FileNotFoundError(f"Source file missing: {seg.path}")
            piece = AudioSegment(seg.path, seg.in_s, seg.out_s, at_s, speed)
            segments.append(piece)
            at_s += piece.placed_s

    if not segments:
        raise ValueError(
            f"No audio segments resolved on track {track_index} — every item "
            f"was unresolvable. Skipped: {'; '.join(skipped) if skipped else 'none'}"
        )
    return track_index, segments, skipped


def assemble_on_timeline(
    pieces: list[tuple[Path, int, int]], out_path: Path, sample_rate: int, channels: int
) -> int:
    """Write ``out_path``: each WAV in ``pieces`` placed at its start sample, silence elsewhere.

    ``pieces`` is ``[(wav, start_sample, length_samples), ...]``; every WAV must be
    16-bit PCM at ``sample_rate`` and ``channels``. A WAV that runs short is padded and
    one that runs long is cut, so a later piece never moves. Where two pieces overlap
    the earlier one wins and the later one loses its head, so every remaining sample
    stays at its true position. Returns the length written, in samples (the end of
    the last piece).
    """
    width = 2 * channels
    chunk = 1 << 16
    cursor = 0
    with wave.open(str(out_path), "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(2)
        out.setframerate(sample_rate)

        def silence(n: int) -> None:
            while n > 0:
                step = min(n, chunk)
                out.writeframes(bytes(step * width))
                n -= step

        for wav_path, start, length in sorted(pieces, key=lambda p: p[1]):
            drop = max(0, cursor - start)
            if drop >= length:
                continue
            silence(start + drop - cursor)
            cursor = start + drop
            want = length - drop
            with wave.open(str(wav_path), "rb") as src:
                if (src.getnchannels(), src.getsampwidth(), src.getframerate()) != (
                    channels,
                    2,
                    sample_rate,
                ):
                    raise RuntimeError(
                        f"extracted segment {wav_path.name} is not {channels}ch 16-bit "
                        f"{sample_rate} Hz PCM"
                    )
                src.readframes(drop)
                while want > 0:
                    data = src.readframes(min(want, chunk))
                    if not data:
                        break
                    out.writeframes(data)
                    got = len(data) // width
                    cursor += got
                    want -= got
            silence(want)  # the segment ran short
            cursor += max(want, 0)
    return cursor


def write_segments_wav(
    segments: list[AudioSegment],
    out_path: Path,
    sample_rate: int = 16000,
    channels: int = 1,
) -> dict:
    """The ffmpeg half of :func:`extract_timeline_audio`: no Resolve handle is touched.

    ``segments`` come from :func:`read_audio_sources`.  A caller that holds the Resolve
    gate reads the segments under it and calls this with the gate released.  Returns the
    dict documented on :func:`extract_timeline_audio`.

    Raises:
        FileNotFoundError: ffmpeg/ffprobe not found.
        ValueError: ``out_path`` starts with ``-``.
    """
    tools.refuse_option_like(out_path)
    tools.require_tool("ffmpeg", "ffprobe")

    out_path = Path(out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        pieces: list[tuple[Path, int, int]] = []
        for i, seg in enumerate(segments):
            wav = tmp_dir / f"seg_{i:03d}.wav"
            extract_range_wav(seg.path, seg.in_s, seg.out_s, wav, sample_rate, channels, seg.speed)
            pieces.append(
                (wav, round(seg.start_s * sample_rate), round(seg.placed_s * sample_rate))
            )
        total = assemble_on_timeline(pieces, out_path, sample_rate, channels)

    speech_s = sum(seg.placed_s for seg in segments)
    duration_s = total / sample_rate
    return {
        "path": str(out_path),
        "duration_s": duration_s,
        "segments": len(segments),
        "sample_rate": sample_rate,
        "channels": channels,
        "silence_s": max(0.0, duration_s - speech_s),
    }


def extract_timeline_audio(
    tl,
    out_path: Path,
    track_index: int | None = None,
    sample_rate: int = 16000,
    channels: int = 1,
) -> dict:
    """Write the track's audio to ``out_path`` on the timeline's own clock.

    ``t = 0`` in the WAV is the timeline's start frame. Each audio item sits at its
    timeline position, the gaps (and a first item that starts late) are silence, and
    a retimed item is stretched to the length it plays.

    ``track_index`` is 1-based. ``None`` (default) auto-picks via
    :func:`track_picker.pick_audio_tracks`, which prefers dialogue-
    labelled tracks and falls back to the lowest-numbered non-music
    track. Pass an explicit int to force a specific track. Only that track is
    read; other tracks are not mixed in.

    Resolve is read once, up front (:func:`read_audio_sources`); the ffmpeg runs
    that follow (:func:`write_segments_wav`) hold no Resolve handle.

    Returns ``{"path", "duration_s", "segments", "sample_rate", "channels",
    "silence_s"}``: ``duration_s`` is the WAV length (the end of the last item, counted
    from the timeline start) and ``silence_s`` how much of it is padding.

    Raises:
        FileNotFoundError: ffmpeg/ffprobe not found, or a source file is gone.
        ValueError: the track is empty, items have no media pool item, or
            ``out_path`` starts with ``-``.
    """
    tools.refuse_option_like(out_path)
    tools.require_tool("ffmpeg", "ffprobe")

    track_index, segments, _skipped = read_audio_sources(tl, track_index)
    return write_segments_wav(segments, out_path, sample_rate, channels)


# ---------------------------------------------------------------------------
# Several dialogue tracks (L8-E-038)
# ---------------------------------------------------------------------------
#
# Each track is read and written on its own: the WAV for track N starts at the timeline's first
# frame with silence in the gaps, exactly like the single-track WAV, so a word at ``t`` seconds in
# any of them is at ``t`` seconds on the timeline and the tracks can be merged by time. The
# Resolve half (read) and the ffmpeg half (write, mix) are separate, as for one track.


def read_audio_tracks(
    tl, tracks: list[int] | None = None
) -> tuple[dict[int, tuple[list[AudioSegment], list[str]]], dict[int, str]]:
    """Resolve section for several tracks: ``({track: (segments, skipped)}, {track: why_not})``.

    ``tracks`` are 1-based; ``None`` takes every track the picker calls dialogue
    (:func:`track_picker.pick_audio_tracks`: all dialogue-labelled tracks, else the first
    non-music one). An empty track, or one with nothing resolvable, is left out and named in the
    second dict; a missing source file still raises ``FileNotFoundError``.

    Raises:
        ValueError: no requested track had anything to read.
    """
    from ..resolve_ops.track_picker import pick_audio_tracks

    wanted = list(dict.fromkeys(tracks if tracks else pick_audio_tracks(tl)))
    found: dict[int, tuple[list[AudioSegment], list[str]]] = {}
    left_out: dict[int, str] = {}
    for track in wanted:
        try:
            _, segments, skipped = read_audio_sources(tl, track)
        except ValueError as exc:
            left_out[track] = str(exc)
            continue
        found[track] = (segments, skipped)
    if not found:
        raise ValueError(
            "No audio could be read from track(s) "
            + ", ".join(f"A{t}" for t in wanted)
            + ": "
            + "; ".join(left_out.values())
        )
    return found, left_out


def write_track_wavs(
    sources: dict[int, tuple[list[AudioSegment], list[str]]],
    out_dir: Path,
    sample_rate: int = 16000,
    channels: int = 1,
    stem: str = "track",
) -> dict[int, dict]:
    """ffmpeg half: one timeline-clock WAV per track in ``out_dir`` (``<stem>_A<n>.wav``).

    Returns ``{track: write_segments_wav's dict}``; no Resolve handle is touched.
    """
    out_dir = Path(out_dir)
    return {
        track: write_segments_wav(segments, out_dir / f"{stem}_A{track}.wav", sample_rate, channels)
        for track, (segments, _skipped) in sources.items()
    }


def mix_wavs(
    wavs: list[Path], out_path: Path, sample_rate: int = 16000, *, duration_s: float | None = None
) -> dict:
    """Mix mono WAVs that share the timeline clock into one mono WAV on the same clock.

    Each input is padded with silence to the longest, so nothing moves; the sum is equal-power
    (every input at ``1/sqrt(N)``). ``duration_s`` is the longest input's length (read from the
    WAVs when omitted). Returns ``{"path", "duration_s", "inputs"}``.
    """
    tools.refuse_option_like(out_path)
    tools.require_tool("ffmpeg")
    wavs = [Path(w) for w in wavs]
    if not wavs:
        raise ValueError("mix_wavs needs at least one WAV")
    out_path = Path(out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if duration_s is None:
        longest = 0.0
        for w in wavs:
            with wave.open(str(w), "rb") as fh:
                longest = max(longest, fh.getnframes() / fh.getframerate())
        duration_s = longest

    n = len(wavs)
    args = ["-y", "-loglevel", "error"]
    for w in wavs:
        args += ["-i", str(w)]
    if n == 1:
        args += ["-ar", str(sample_rate), "-ac", "1", "-c:a", "pcm_s16le", str(out_path)]
    else:
        padded = "".join(f"[{i}:a]apad[p{i}];" for i in range(n))
        joined = "".join(f"[p{i}]" for i in range(n))
        weight = f"{1 / n**0.5:.6f}"
        summed = "+".join(f"{weight}*c{i}" for i in range(n))
        args += [
            "-filter_complex",
            f"{padded}{joined}amerge=inputs={n},pan=mono|c0={summed}[m]",
            "-map",
            "[m]",
            "-t",
            f"{duration_s:.6f}",
            "-ar",
            str(sample_rate),
            "-c:a",
            "pcm_s16le",
            str(out_path),
        ]
    r = tools.run(tools.ffmpeg(*args), tools.CONCAT_TIMEOUT_S, "ffmpeg track mixdown")
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg track mixdown failed: {r.stderr.strip()}")
    return {"path": str(out_path), "duration_s": duration_s, "inputs": n}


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

    Returns a JSON payload with ``path``, ``duration_s``, ``segments``, ``silence_s``.

    Notes:
        - Time zero in the WAV is the timeline's first frame: items sit at their
          timeline positions and gaps are silence, so a word at ``t`` seconds in the WAV
          is at ``t`` seconds on the timeline.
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
