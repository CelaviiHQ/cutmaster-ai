#!/usr/bin/env python3
"""Counter clips for the L7 frame-capture checks: a solid colour with the frame number drawn big.

ffmpeg here has no ``drawtext`` (no libfreetype), so the digits come from a 5x7 bitmap font
drawn in plain Python and piped to ffmpeg as raw frames.  The same font decodes a frame back to
its number (:func:`decode_frame`), so a live check can assert "this export shows frame N"
without a person looking at it.

    python scripts/l7_counter_fixture.py OUT.mov --frames 240 --color 200,40,40
    python scripts/l7_counter_fixture.py --decode frame.png      # prints the number
"""

from __future__ import annotations

import argparse
import subprocess
import sys

W, H = 640, 360
SCALE = 12  # one font cell is 12x12 px on the 640x360 canvas
DIGITS = 4
ORIGIN = (40, 130)  # top-left of the first digit
GAP = 1  # cells between digits

FONT = {
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00010", "00100", "01000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("00110", "01000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
}


def render(number: int, color: tuple[int, int, int]) -> bytes:
    """One RGB24 frame: ``color`` background, ``number`` (zero-padded to 4) in white."""
    row_bg = bytes(color) * W
    rows = [bytearray(row_bg) for _ in range(H)]
    text = f"{number:0{DIGITS}d}"[-DIGITS:]
    for d, ch in enumerate(text):
        glyph = FONT[ch]
        x0 = ORIGIN[0] + d * (5 + GAP) * SCALE
        for gy, line in enumerate(glyph):
            for gx, bit in enumerate(line):
                if bit != "1":
                    continue
                for y in range(ORIGIN[1] + gy * SCALE, ORIGIN[1] + (gy + 1) * SCALE):
                    row = rows[y]
                    for x in range(x0 + gx * SCALE, x0 + (gx + 1) * SCALE):
                        row[x * 3 : x * 3 + 3] = b"\xff\xff\xff"
    return b"".join(bytes(r) for r in rows)


def make_clip(out: str, frames: int, color, rate: str = "24", start_number: int = 0) -> None:
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", rate, "-i", "-",
        "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", "-g", "1", out,
    ]  # fmt: skip
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert p.stdin is not None
    for n in range(frames):
        p.stdin.write(render(start_number + n, color))
    p.stdin.close()
    if p.wait():
        raise SystemExit("ffmpeg failed")


def decode_frame(path: str) -> int | None:
    """The number drawn in an image written from a clip made here; None if unreadable.

    Works at any size with the same aspect: the image is scaled to 640x360 first.
    """
    res = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", path, "-vf", f"scale={W}:{H}",
         "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        capture_output=True,
        check=False,
    )  # fmt: skip
    gray = res.stdout
    if len(gray) != W * H:
        return None
    digits = []
    for d in range(DIGITS):
        x0 = ORIGIN[0] + d * (5 + GAP) * SCALE
        bits = []
        for gy in range(7):
            line = ""
            for gx in range(5):
                cx = x0 + gx * SCALE + SCALE // 2
                cy = ORIGIN[1] + gy * SCALE + SCALE // 2
                line += "1" if gray[cy * W + cx] > 215 else "0"
            bits.append(line)
        match = [k for k, g in FONT.items() if g == tuple(bits)]
        if not match:
            return None
        digits.append(match[0])
    return int("".join(digits))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?")
    ap.add_argument("--frames", type=int, default=240)
    ap.add_argument("--color", default="200,40,40")
    ap.add_argument("--rate", default="24")
    ap.add_argument("--start-number", type=int, default=0)
    ap.add_argument("--decode")
    a = ap.parse_args()
    if a.decode:
        print(decode_frame(a.decode))
        return 0
    if not a.out:
        ap.error("out is required")
    make_clip(a.out, a.frames, tuple(int(v) for v in a.color.split(",")), a.rate, a.start_number)
    return 0


if __name__ == "__main__":
    sys.exit(main())
