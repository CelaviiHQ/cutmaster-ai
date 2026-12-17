"""Matte output contract (L7-O-005): one writer for every matting tool.

Soft mask frames go in; a ProRes clip comes out, in one of two forms:

``prores4444``  ProRes 4444 with a 16-bit alpha channel holding the matte over solid white RGB.
                Drop it on a track above its source and Resolve composites it with the alpha.
``gray``        A grayscale matte clip (ProRes 422 HQ, luma = matte, neutral chroma), white = in.
                Use it where a tool wants the matte as a picture (Fusion MatteControl, an external
                matte, a luminance key).

The clip has the frame count and frame rate it was given, and carries the start timecode it was
given (the source range's first frame), so it lines up with its source by timecode and by frame.
``write_matte`` reads the file back with ffprobe and raises if the frame count, frame rate or
timecode differ from what was asked for. ffmpeg is the user's own install (``proc.which_tool``).

Mask frames are 2-D arrays of one shape: ``uint8`` 0..255, or ``float`` 0..1 (what a model's
sigmoid gives). The writer never resizes: size the masks to the source before writing.

``bits=16`` keeps 16 bits per sample into the encoder (``uint16`` 0..65535 is accepted too). The
``gray`` form then holds the full 10 bits of ProRes luma, which a smooth depth ramp needs to avoid
banding; the alpha of ``prores4444`` still quantises to 8 bits of steps through ffmpeg's alphamerge.

A file is never overwritten: when the name is taken the clip is written as ``name-r2.mov``,
``name-r3.mov`` and so on, because Resolve plays its cached decode of a re-rendered file.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Iterable
from fractions import Fraction

from ..addressing import _exact_fps, frames_to_timecode
from ..errors import InvalidAddress, ResolveError
from . import proc
from .lazy_numpy import np
from .paths import confine_output_path

__all__ = ["FORMATS", "MatteError", "write_matte"]

FORMATS = ("prores4444", "gray")

#: Slack for a clip that is just over this many frames per second off a whole number.
_WRITE_TIMEOUT_FLOOR = 120.0


class MatteError(ResolveError):
    """A matte clip could not be written, or did not read back as requested."""

    code = "MATTE_WRITE_FAILED"
    category = "not_applied"
    remediation = (
        "Check that ffmpeg is installed (brew install ffmpeg) and the output folder is writable."
    )


def _as_uint8(frame) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.ndim != 2:
        raise InvalidAddress(f"a matte frame must be 2-D (height, width); got shape {arr.shape}")
    if arr.dtype == np.uint8:
        return arr
    if arr.dtype.kind == "f":
        return (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    if arr.dtype == np.bool_:
        return arr.astype(np.uint8) * 255
    raise InvalidAddress(f"a matte frame must be uint8 0..255 or float 0..1; got {arr.dtype}")


def _as_uint16(frame) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.ndim != 2:
        raise InvalidAddress(f"a matte frame must be 2-D (height, width); got shape {arr.shape}")
    if arr.dtype == np.uint16:
        return arr
    if arr.dtype == np.uint8:
        return arr.astype(np.uint16) * 257
    if arr.dtype.kind == "f":
        return (np.clip(arr, 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16)
    if arr.dtype == np.bool_:
        return arr.astype(np.uint16) * 65535
    raise InvalidAddress(f"a matte frame must be uint8, uint16 or float 0..1; got {arr.dtype}")


def _fps_fraction(fps) -> Fraction:
    value = float(fps)
    if not value > 0:
        raise InvalidAddress(f"fps must be positive, got {fps!r}")
    return _exact_fps(value)


def _free_path(path: str) -> str:
    """``path``, or ``stem-r2.ext``, ``stem-r3.ext``... the first name not taken."""
    if not os.path.exists(path):
        return path
    stem, ext = os.path.splitext(path)
    n = 2
    while os.path.exists(f"{stem}-r{n}{ext}"):
        n += 1
    return f"{stem}-r{n}{ext}"


def _probe(path: str) -> dict:
    """ffprobe read of the written clip: counted frames, rate, size, codec, timecode."""
    exe = proc.which_tool("ffprobe")
    if not exe:
        raise MatteError(
            "ffprobe was not found next to ffmpeg; install ffmpeg (brew install ffmpeg)"
        )
    res = proc.safe_run(
        [
            exe,
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,pix_fmt,r_frame_rate,nb_read_frames,width,height:stream_tags=timecode",
            "-of",
            "json",
            path,
        ],
        timeout=60,
    )
    if not res.ok:
        raise MatteError(f"ffprobe could not read {path}: {(res.stderr or res.error or '')[-300:]}")
    streams = json.loads(res.stdout or "{}").get("streams") or []
    if not streams:
        raise MatteError(f"{path} has no video stream")
    return streams[0]


def write_matte(
    frames: Iterable,
    out_path: str,
    *,
    fps: float,
    fmt: str = "prores4444",
    start_timecode: str | None = None,
    drop_frame: bool = False,
    expected_frames: int | None = None,
    bits: int = 8,
) -> dict:
    """Write soft mask ``frames`` as a ProRes matte clip and read it back.

    Args:
        frames: Iterable of 2-D mask arrays, all one shape (``uint8`` 0..255 or ``float`` 0..1).
        out_path: Target ``.mov`` path, under the allowed output roots. A taken name gets ``-rN``.
        fps: Frame rate of the source range (23.976 and the other NTSC rates become exact).
        fmt: ``prores4444`` (alpha) or ``gray`` (a grayscale matte clip).
        start_timecode: Timecode of the first frame, ``HH:MM:SS:FF`` (``;`` for drop frame).
            ``None`` writes ``00:00:00:00``.
        drop_frame: Only used when ``start_timecode`` is ``None`` (the colon is then a semicolon).
        expected_frames: When given, the writer refuses unless it was handed exactly this many.
        bits: 8 (the default) or 16, the sample depth handed to ffmpeg; see the module notes.

    Returns ``{path, format, frames, fps, width, height, start_timecode, duration_s, codec,
    pix_fmt, alpha, readback}``. ``readback`` holds what ffprobe read from the file and
    ``verified`` is True only when frame count, rate and timecode all match; any mismatch raises
    ``MatteError`` (the file is removed).
    """
    if fmt not in FORMATS:
        raise InvalidAddress(f"fmt must be one of {FORMATS}, got {fmt!r}")
    if bits not in (8, 16):
        raise InvalidAddress(f"bits must be 8 or 16, got {bits!r}")
    rate = _fps_fraction(fps)
    rate_text = f"{rate.numerator}/{rate.denominator}"
    option_err = proc.option_like_path_error(out_path)
    if option_err:
        raise InvalidAddress(option_err)
    if not str(out_path).lower().endswith(".mov"):
        raise InvalidAddress(f"out_path must end in .mov, got {out_path!r}")
    ffmpeg = proc.which_tool("ffmpeg")
    if not ffmpeg:
        raise MatteError("ffmpeg was not found; install it (brew install ffmpeg)")
    target = _free_path(confine_output_path(out_path))
    os.makedirs(os.path.dirname(target), exist_ok=True)

    work = tempfile.mkdtemp(prefix=".matte-", dir=os.path.dirname(target))
    raw = os.path.join(work, "matte.gray")
    count = 0
    shape: tuple[int, int] | None = None
    try:
        with open(raw, "wb") as fh:
            for frame in frames:
                arr = _as_uint16(frame) if bits == 16 else _as_uint8(frame)
                if shape is None:
                    shape = arr.shape
                elif arr.shape != shape:
                    raise InvalidAddress(
                        f"frame {count} is {arr.shape[1]}x{arr.shape[0]}; the first was "
                        f"{shape[1]}x{shape[0]}: every matte frame must be one size"
                    )
                fh.write(np.ascontiguousarray(arr.astype("<u2" if bits == 16 else "u1")).tobytes())
                count += 1
        if shape is None or count == 0:
            raise InvalidAddress("no frames to write")
        if expected_frames is not None and count != expected_frames:
            raise InvalidAddress(
                f"{count} matte frame(s) given; the source range has {expected_frames}"
            )
        height, width = shape
        tc = start_timecode or frames_to_timecode(0, float(rate), drop_frame)
        size = f"{width}x{height}"
        out_tmp = os.path.join(work, "matte.mov")
        gray_in = "gray16le" if bits == 16 else "gray"
        common = ["-f", "rawvideo", "-pix_fmt", gray_in, "-s", size, "-framerate", rate_text]
        if fmt == "prores4444":
            args = [
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"color=c=white:s={size}:r={rate_text}",
                *common,
                "-i",
                raw,
                "-filter_complex",
                f"[1:v]format={gray_in}[a];[0:v][a]alphamerge,format=yuva444p10le",
                "-frames:v",
                str(count),
                "-c:v",
                "prores_ks",
                "-profile:v",
                "4444",
                "-pix_fmt",
                "yuva444p10le",
                "-alpha_bits",
                "16",
            ]
        else:
            args = [
                "-y",
                *common,
                "-i",
                raw,
                "-frames:v",
                str(count),
                "-vf",
                "format=yuv422p10le",
                "-c:v",
                "prores_ks",
                "-profile:v",
                "3",
            ]
        args += ["-vendor", "apl0", "-timecode", tc, "-an", out_tmp]
        res = proc.safe_run(
            proc.ffmpeg_cmd(*args, ffmpeg=ffmpeg),
            timeout=proc.timeout_for(count / float(rate), factor=4.0, floor=_WRITE_TIMEOUT_FLOOR),
        )
        if not res.ok or not os.path.isfile(out_tmp):
            raise MatteError(
                "ffmpeg could not write the matte clip: "
                f"{(res.stderr or res.error or 'timed out').strip()[-400:]}"
            )
        info = _probe(out_tmp)
        got_frames = int(info.get("nb_read_frames") or -1)
        got_rate = info.get("r_frame_rate")
        got_tc = (info.get("tags") or {}).get("timecode")
        rate_ok = False
        try:
            num, den = (int(x) for x in str(got_rate).split("/"))
            rate_ok = den != 0 and Fraction(num, den) == rate
        except (ValueError, ZeroDivisionError):
            pass
        tc_ok = got_tc is not None and got_tc.replace(";", ":") == tc.replace(";", ":")
        if got_frames != count or not rate_ok or not tc_ok:
            raise MatteError(
                f"the matte clip did not read back as written: frames {got_frames} (wrote "
                f"{count}), rate {got_rate} (wanted {rate_text}), timecode {got_tc} (wanted {tc})"
            )
        shutil.move(out_tmp, target)
    finally:
        shutil.rmtree(work, ignore_errors=True)

    return {
        "path": target,
        "format": fmt,
        "frames": count,
        "fps": float(rate),
        "fps_exact": rate_text,
        "width": width,
        "height": height,
        "start_timecode": tc,
        "duration_s": round(count / float(rate), 6),
        "codec": "prores",
        "pix_fmt": info.get("pix_fmt"),
        "alpha": fmt == "prores4444",
        "bits": bits,
        "readback": {
            "frames": got_frames,
            "r_frame_rate": got_rate,
            "timecode": got_tc,
            "verified": True,
        },
        "verified": True,
    }
