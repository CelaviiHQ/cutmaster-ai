"""Known media for the L6 loudness and mix tests, generated with ffmpeg ``lavfi`` at test time.

No binaries are committed. ``ffmpeg`` and ``ffprobe`` must be on PATH (or Homebrew's directory);
the tests skip cleanly when they are not.
"""

from __future__ import annotations

import pytest

from cutmaster_ai.utils import proc

HAVE_FFMPEG = bool(proc.which_tool("ffmpeg") and proc.which_tool("ffprobe"))
needs_ffmpeg = pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg/ffprobe not installed")

#: 1 kHz sine, mono, 48 kHz, default amplitude: ebur128 reads I -21.1 LUFS, true peak -18.1 dBTP.
SINE = "sine=f=1000:r=48000"
BURSTS = "volume=0:precision=float:enable='1-between(t,0.5,2.5)-between(t,5,7)'"


def make(
    path,
    *inputs: str,
    filter_complex: str | None = None,
    codec: str = "pcm_s16le",
    extra=(),
    maps=(),
):
    """Run ffmpeg to write *path* from lavfi *inputs* (``volume`` always with ``precision=float``: the default fixed precision quantises 0.1 to 0.125)."""
    cmd = ["-y", "-v", "error"]
    for spec in inputs:
        cmd += ["-f", "lavfi", "-i", spec]
    if filter_complex:
        cmd += ["-filter_complex", filter_complex, "-map", "[o]"]
    for m in maps:
        cmd += ["-map", m]
    cmd += ["-c:a", codec, *extra, str(path)]
    res = proc.safe_run(proc.ffmpeg_cmd(*cmd), timeout=60)
    assert res.ok, res.stderr
    return str(path)


def sine(path, seconds=5.0, volume_db=0.0, freq=1000):
    spec = f"sine=f={freq}:r=48000:d={seconds}"
    if volume_db:
        spec += f",volume={volume_db}dB:precision=float"
    return make(path, spec)


def two_level(path):
    """3 s at -21.1 LUFS then 3 s at -27.1 LUFS."""
    return make(
        path,
        f"{SINE}:d=3",
        f"{SINE}:d=3,volume=-6dB:precision=float",
        filter_complex="[0:a][1:a]concat=n=2:v=0:a=1[o]",
    )


def silence(path, seconds=3.0):
    return make(path, f"anullsrc=r=48000:cl=mono:d={seconds}")


def bursts(path, freq=300, seconds=10.0, volume_db=0.0):
    """Tone at 0.5-2.5 s and 5-7 s of *seconds*, digital silence elsewhere."""
    spec = f"sine=f={freq}:r=48000:d={seconds},"
    if volume_db:
        spec += f"volume={volume_db}dB:precision=float,"
    return make(path, spec + BURSTS)
