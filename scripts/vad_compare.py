#!/usr/bin/env python3
"""Compare silence methods on your own audio (L8-E-010). No media is shipped; bring a WAV.

    uv run --extra vad python scripts/vad_compare.py talk.wav --words talk.words.json

Prints, per method (fixed -40 dB ``silencedetect``, the calibrated RMS gate, the voice-activity
model): silence spans, silence seconds, ``is_silence_tail`` count, the share of silence time and of
spoken word time that falls inside the transcript's word intervals (Deepgram word ends include the
pause after the word, so the absolute numbers read high; compare methods, not against zero), and
how far the model's speech ends sit from the transcript's word ends.

``--words`` is a word-timed transcript: a JSON list of ``{"start_time", "end_time"}`` (what
``cutmaster-ai-transcribe`` writes). Without it only span counts and seconds are printed.
``--official`` also runs the official ``silero-vad`` package (needs torch) on the same file and
prints how much of the silence time the two agree on.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from cutmaster_ai.cutmaster.analysis.audio_cues import analyze_audio_cues  # noqa: E402
from cutmaster_ai.utils import vad  # noqa: E402


def _overlap(a, b) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def _inter(xs, ys) -> float:
    return sum(_overlap(x, y) for x in xs for y in ys)


def _total(xs) -> float:
    return sum(b - a for a, b in xs)


def _merge(spans):
    out: list[list[float]] = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [tuple(s) for s in out]


def _official_silences(wav: Path, duration_s: float, min_s: float):
    import torch
    from silero_vad import load_silero_vad

    pcm, _ = vad._read_pcm16(wav)  # noqa: SLF001 - the same 16 kHz decode the model path uses
    x = torch.frombuffer(bytearray(pcm), dtype=torch.int16).float() / 32768.0
    model = load_silero_vad(onnx=False)
    probs = [float(model(x[i : i + 512], 16000)) for i in range(0, len(x) - 511, 512)]
    return vad.silences_between(
        vad.probs_to_spans(probs, duration_s=duration_s), duration_s, min_duration_s=min_s
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("wav", type=Path)
    ap.add_argument("--words", type=Path)
    ap.add_argument("--tightness", default="tight")
    ap.add_argument("--official", action="store_true")
    args = ap.parse_args()

    words = json.loads(args.words.read_text()) if args.words else []
    word_spans = _merge([(w["start_time"], w["end_time"]) for w in words])
    print(f"{args.wav.name}: voice-activity model available: {vad.vad_status()['available']}")
    print(
        f"{'mode':7} {'method':9} {'spans':>5} {'sil_s':>6} {'tails':>5} {'in_words%':>9} {'words_cut%':>10}"
    )
    results = {}
    for mode in ("fixed", "rms", "vad"):
        try:
            r = analyze_audio_cues(
                args.wav, words, gate=mode, tightness=args.tightness, use_cache=False
            )
        except vad.VadUnavailable as exc:
            print(f"{mode:7} unavailable: {exc}")
            continue
        results[mode] = r
        sil = _total(r.silences)
        tails = sum(1 for c in r.cues if c.get("is_silence_tail"))
        inw = f"{100 * _inter(r.silences, word_spans) / sil:9.1f}" if words and sil else f"{'':>9}"
        cut = f"{100 * _inter(r.silences, word_spans) / _total(word_spans):10.1f}" if words else ""
        flag = "" if any("is_silence_tail" in c for c in r.cues) else "  (no silence evidence)"
        print(f"{mode:7} {r.method:9} {len(r.silences):5d} {sil:6.1f} {tails:5d} {inw} {cut}{flag}")

    vad_run = results.get("vad")
    if vad_run and words and vad_run.speech:
        # speech_end = span end minus the padding the model path adds
        ends = [b - vad.SPEECH_PAD_S for _, b in vad_run.speech]
        offs = [
            min(ends, key=lambda e: abs(e - w["end_time"])) - w["end_time"]
            for i, w in enumerate(words[:-1])
            if words[i + 1]["start_time"] - w["end_time"] >= 0.4
        ]
        if offs:
            print(
                f"model speech end minus word end, {len(offs)} words followed by a >=0.4 s gap: "
                f"median {statistics.median(offs) * 1000:.0f} ms, min {min(offs) * 1000:.0f}, "
                f"max {max(offs) * 1000:.0f}"
            )
    if args.official and vad_run:
        from cutmaster_ai.cutmaster.data.tightness import tightness_settings

        pcm, duration_s = vad._read_pcm16(args.wav)  # noqa: SLF001
        official = _official_silences(
            args.wav, duration_s, tightness_settings(args.tightness).min_strip_s
        )
        both = _inter(official, vad_run.silences)
        a_s, b_s = _total(official), _total(vad_run.silences)
        print(
            f"official silero-vad (torch): {len(official)} spans, {a_s:.1f} s; agreement with the "
            f"wheel above {100 * 2 * both / (a_s + b_s):.1f}% of silence time"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
