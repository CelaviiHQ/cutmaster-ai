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
import subprocess
import tempfile
from collections.abc import Iterable
from fractions import Fraction

from ..addressing import _exact_fps, frames_to_timecode
from ..errors import InvalidAddress, ResolveError
from . import proc
from .lazy_numpy import np
from .paths import confine_output_path

__all__ = ["FORMATS", "MatteError", "write_matte", "write_rgba"]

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


def _log_tail(path: str) -> str:
    try:
        with open(path, "rb") as fh:
            return fh.read()[-400:].decode("utf-8", "replace").strip() or "no ffmpeg output"
    except OSError:
        return "no ffmpeg output"


def _stop(child) -> None:
    """Close an encoder's input and kill it if it is still running (a failed or abandoned write)."""
    if child is None:
        return
    if child.stdin and not child.stdin.closed:
        try:
            child.stdin.close()
        except OSError:
            pass
    if child.poll() is None:
        proc.kill_tree(child)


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
    out_tmp = os.path.join(work, "matte.mov")
    err_path = os.path.join(work, "ffmpeg.log")
    tc = start_timecode or frames_to_timecode(0, float(rate), drop_frame)
    count = 0
    shape: tuple[int, int] | None = None
    child = None
    try:
        # The frames are piped to ffmpeg as they arrive: no raw temp file (a 2400-frame UHD range
        # would be 20 GB), and a failure in the producer stops the encoder at once.
        for frame in frames:
            arr = _as_uint16(frame) if bits == 16 else _as_uint8(frame)
            if shape is None:
                shape = arr.shape
                height, width = shape
                size = f"{width}x{height}"
                gray_in = "gray16le" if bits == 16 else "gray"
                common = [
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    gray_in,
                    "-s",
                    size,
                    "-framerate",
                    rate_text,
                ]
                if fmt == "prores4444":
                    # white from a generator, the matte (read from the pipe) as its alpha; the
                    # generator never ends, so the merge stops with the matte's last frame
                    args = [
                        "-y", "-f", "lavfi", "-i", f"color=c=white:s={size}:r={rate_text}",
                        *common, "-i", "pipe:0",
                        "-filter_complex",
                        f"[1:v]format={gray_in}[a];[0:v][a]alphamerge=shortest=1,format=yuva444p10le",
                        "-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le",
                        "-alpha_bits", "16",
                    ]  # fmt: skip
                else:
                    args = [
                        "-y", *common, "-i", "pipe:0", "-vf", "format=yuv422p10le",
                        "-c:v", "prores_ks", "-profile:v", "3",
                    ]  # fmt: skip
                args += ["-vendor", "apl0", "-timecode", tc, "-an", out_tmp]
                with open(err_path, "wb") as err:
                    child = subprocess.Popen(  # noqa: S603 - argv list built above
                        proc.ffmpeg_cmd(*args, ffmpeg=ffmpeg),
                        stdin=subprocess.PIPE,
                        stdout=subprocess.DEVNULL,
                        stderr=err,
                        env=proc.child_env(),
                        start_new_session=True,
                    )
            elif arr.shape != shape:
                raise InvalidAddress(
                    f"frame {count} is {arr.shape[1]}x{arr.shape[0]}; the first was "
                    f"{shape[1]}x{shape[0]}: every matte frame must be one size"
                )
            try:
                child.stdin.write(
                    np.ascontiguousarray(arr.astype("<u2" if bits == 16 else "u1")).tobytes()
                )
            except (BrokenPipeError, OSError) as exc:
                raise MatteError(
                    f"ffmpeg stopped while the matte was being written (frame {count}): "
                    f"{_log_tail(err_path)}"
                ) from exc
            count += 1
        if shape is None or count == 0:
            raise InvalidAddress("no frames to write")
        if expected_frames is not None and count != expected_frames:
            raise InvalidAddress(
                f"{count} matte frame(s) given; the source range has {expected_frames}"
            )
        child.stdin.close()
        try:
            code = child.wait(
                timeout=proc.timeout_for(
                    count / float(rate), factor=4.0, floor=_WRITE_TIMEOUT_FLOOR
                )
            )
        except subprocess.TimeoutExpired as exc:
            raise MatteError("ffmpeg timed out while encoding the matte clip") from exc
        if code != 0 or not os.path.isfile(out_tmp):
            raise MatteError(f"ffmpeg could not write the matte clip: {_log_tail(err_path)}")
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
        _stop(child)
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


def write_rgba(
    frames: Iterable,
    out_path: str,
    *,
    fps: float,
    start_timecode: str | None = None,
    drop_frame: bool = False,
    expected_frames: int | None = None,
) -> dict:
    """Write straight-alpha RGBA ``frames`` as a ProRes 4444 clip and read it back.

    The overlay twin of :func:`write_matte` (an overlay carries its own colours, a matte is white):
    each frame is a ``(height, width, 4)`` ``uint8`` array, all one shape, streamed to ffmpeg so a
    long clip is never held in memory. The same rules apply: a taken name gets ``-rN``, the frame
    count, rate and start timecode are read back with ffprobe and any difference raises
    ``MatteError`` (the file is removed). Returns the same dict as :func:`write_matte`
    (``alpha`` is True, ``format`` is ``rgba``).
    """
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
    work = tempfile.mkdtemp(prefix=".overlay-", dir=os.path.dirname(target))
    out_tmp = os.path.join(work, "overlay.mov")
    err_path = os.path.join(work, "ffmpeg.log")
    tc = start_timecode or frames_to_timecode(0, float(rate), drop_frame)
    count = 0
    shape: tuple[int, int] | None = None
    child = None
    try:
        for frame in frames:
            arr = np.asarray(frame)
            if arr.ndim != 3 or arr.shape[2] != 4 or arr.dtype != np.uint8:
                raise InvalidAddress(
                    f"an overlay frame must be (height, width, 4) uint8 RGBA; got {arr.shape} {arr.dtype}"
                )
            if shape is None:
                shape = arr.shape[:2]
                height, width = shape
                args = [
                    "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{width}x{height}",
                    "-framerate", rate_text, "-i", "pipe:0",
                    # RGB to Rec.709 limited range, and say so in the stream: with no tags Resolve
                    # assumes another matrix and shifts the colours (255,64,129 came back 255,86,129)
                    "-vf", "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuva444p10le,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv",
                    "-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le",
                    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                    "-color_range", "tv",
                    "-alpha_bits", "16", "-vendor", "apl0", "-timecode", tc, "-an", out_tmp,
                ]  # fmt: skip
                with open(err_path, "wb") as err:
                    child = subprocess.Popen(  # noqa: S603 - argv list built above
                        proc.ffmpeg_cmd(*args, ffmpeg=ffmpeg),
                        stdin=subprocess.PIPE,
                        stdout=subprocess.DEVNULL,
                        stderr=err,
                        env=proc.child_env(),
                        start_new_session=True,
                    )
            elif arr.shape[:2] != shape:
                raise InvalidAddress(
                    f"frame {count} is {arr.shape[1]}x{arr.shape[0]}; the first was "
                    f"{shape[1]}x{shape[0]}: every overlay frame must be one size"
                )
            child.stdin.write(np.ascontiguousarray(arr).tobytes())
            count += 1
        if shape is None or count == 0:
            raise InvalidAddress("no frames to write")
        if expected_frames is not None and count != expected_frames:
            raise InvalidAddress(
                f"{count} overlay frame(s) given; the source range has {expected_frames}"
            )
        child.stdin.close()
        code = child.wait(
            timeout=proc.timeout_for(count / float(rate), factor=4.0, floor=_WRITE_TIMEOUT_FLOOR)
        )
        if code != 0 or not os.path.isfile(out_tmp):
            with open(err_path, "rb") as fh:
                tail = fh.read()[-400:].decode("utf-8", "replace")
            raise MatteError(f"ffmpeg could not write the overlay clip: {tail.strip()}")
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
                f"the overlay clip did not read back as written: frames {got_frames} (wrote "
                f"{count}), rate {got_rate} (wanted {rate_text}), timecode {got_tc} (wanted {tc})"
            )
        shutil.move(out_tmp, target)
    finally:
        if child is not None:
            if child.stdin and not child.stdin.closed:
                try:
                    child.stdin.close()
                except OSError:
                    pass
            if child.poll() is None:
                proc.kill_tree(child)
        shutil.rmtree(work, ignore_errors=True)
    return {
        "path": target,
        "format": "rgba",
        "frames": count,
        "fps": float(rate),
        "fps_exact": rate_text,
        "width": width,
        "height": height,
        "start_timecode": tc,
        "duration_s": round(count / float(rate), 6),
        "codec": "prores",
        "pix_fmt": info.get("pix_fmt"),
        "alpha": True,
        "bits": 8,
        "readback": {
            "frames": got_frames,
            "r_frame_rate": got_rate,
            "timecode": got_tc,
            "verified": True,
        },
        "verified": True,
    }
