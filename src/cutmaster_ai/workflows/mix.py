"""Rough-mix planner and its measured render (L6-W-006, L6-W-007).

``cutmaster_plan_mix`` measures the stems with ffmpeg ``ebur128`` and plans gains and ducking
windows; ``cutmaster_render_mix`` renders that plan with ffmpeg filters into a new folder and
reports the loudness it achieved, measured on the file it wrote. Neither calls Resolve, and
no number the render reports is derived: the offset comes from a measured first pass and the
result from a measurement of the output.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil

from ..config import mcp
from ..errors import (
    InvalidAddress,
    OutputPathRefused,
    ResolveError,
    safe_resolve_call,
)
from ..tools import audio_qc as qc
from ..utils import paths

#: Field values (``adlib/audio.py``): sidechain keyed by the dialogue, limiter ceiling (linear).
DEFAULT_LIMITER_CEILING = 0.85
DUCK_THRESHOLD = 0.02
DEFAULT_DUCK_RATIO = 2.0
_MUSIC_FADE_S = 0.3
#: Re-measure and correct the offset when the limited mix misses the target by more than this.
REFINE_WITHIN_LU = 0.05
MAX_REFINEMENTS = 3
#: Silence closer to the whole length than this counts as "silence everywhere".
_EVERYWHERE_SLACK_S = 0.05

_STEREO = "aformat=sample_rates=48000:channel_layouts=stereo"
_SIL_START = re.compile(r"silence_start:\s*(-?[\d.]+)")
_SIL_END = re.compile(r"silence_end:\s*(-?[\d.]+)")


def _path_list(value, what: str) -> list[str]:
    value = qc._json_arg(value, what)
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not value or not all(isinstance(v, str) for v in value):
        raise InvalidAddress(f"{what} must be a non-empty list of file paths.")
    return value


def _bus_graph(n: int, *, gain_db: float = 0.0, tail: str = "") -> str:
    """Filter graph that converts *n* inputs to stereo 48 kHz, sums them (no normalising) into ``[m]``."""
    pre = "".join(f"[{i}:a]{_STEREO}[a{i}];" for i in range(n))
    mix = "".join(f"[a{i}]" for i in range(n)) + f"amix=inputs={n}:normalize=0:duration=longest"
    if gain_db:
        mix += f",volume={gain_db:.4f}dB"
    if tail:
        mix += "," + tail
    return f"{pre}{mix}[m]"


def parse_silencedetect(stderr: str, total_seconds: float) -> list[tuple[float, float]]:
    """``(start, end)`` of each silence in ``silencedetect`` output; an open one ends at *total_seconds*."""
    out: list[tuple[float, float]] = []
    open_at: float | None = None
    for line in re.split(r"\r\n|\r|\n", stderr or ""):
        if "silencedetect" not in line:
            continue
        m = _SIL_START.search(line)
        if m:
            open_at = max(0.0, float(m.group(1)))
            continue
        m = _SIL_END.search(line)
        if m and open_at is not None:
            out.append((open_at, min(total_seconds, float(m.group(1)))))
            open_at = None
    if open_at is not None:
        out.append((open_at, total_seconds))
    return [(a, b) for a, b in out if b > a]


def duck_windows(
    silences: list[tuple[float, float]], total: float, attack_s: float, release_s: float
) -> tuple[list[dict], str | None]:
    """Speech regions (the complement of *silences*) padded by attack and release, merged.

    Returns ``(windows, gate_unusable)``. With no silence at all, or silence over the whole
    length, the gate told us nothing: no windows are invented and the reason is returned.
    """
    if not silences:
        return [], "no_silence_found"
    speech: list[tuple[float, float]] = []
    cursor = 0.0
    for a, b in sorted(silences):
        if a > cursor + 1e-6:
            speech.append((cursor, a))
        cursor = max(cursor, b)
    if cursor < total - 1e-6:
        speech.append((cursor, total))
    if not speech or sum(b - a for a, b in speech) < _EVERYWHERE_SLACK_S:
        return [], "silence_everywhere"
    merged: list[list[float]] = []
    for a, b in speech:
        a, b = max(0.0, a - attack_s), min(total, b + release_s)
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [{"start": round(a, 3), "end": round(b, 3)} for a, b in merged], None


def _stem_row(path: str, role: str, m: qc.Loudness) -> dict:
    return {
        "path": path,
        "role": role,
        "integrated_lufs": m.integrated_lufs,
        "true_peak_dbtp": m.true_peak_dbtp,
        "lra_lu": m.lra_lu,
        "audio_streams": m.audio_streams,
    }


def _measure_stem(path: str, role: str, usable: list[dict], skipped: list[dict]) -> None:
    try:
        full = qc.clean_path(path, f"{role} stem")
        m = qc.run_loudness(full)
    except ResolveError as exc:
        if exc.code == "FFMPEG_NOT_FOUND":
            raise
        skipped.append({"path": path, "role": role, "reason": str(exc)})
        return
    if m.integrated_lufs is None:
        skipped.append({"path": full, "role": role, "reason": m.reason or "not_measurable"})
        return
    usable.append(_stem_row(full, role, m))


def plan_mix(
    dialogue: list[str],
    music: str | None = None,
    *,
    standard: str | None = None,
    target_lufs: float | None = None,
    bed_offset_lu: float = -12.0,
    gate_db: float = -40.0,
    min_silence_s: float = 0.30,
    attack_s: float = 0.040,
    release_s: float = 0.450,
    duck_ratio: float = DEFAULT_DUCK_RATIO,
) -> dict:
    """Measure the stems and plan the gains and ducking windows. Renders nothing."""
    target = qc.resolve_target(standard, target_lufs)
    if target is None:
        raise InvalidAddress("Give a standard or a target_lufs to plan the mix against.")
    bed = qc._num(bed_offset_lu, "bed_offset_lu")
    gate = qc._num(gate_db, "gate_db")
    min_sil = qc._num(min_silence_s, "min_silence_s", minimum=0.0, exclusive=True)
    attack = qc._num(attack_s, "attack_s", minimum=0.0)
    release = qc._num(release_s, "release_s", minimum=0.0)
    ratio = qc._num(duck_ratio, "duck_ratio", minimum=1.0)
    if ratio > 20.0:
        raise InvalidAddress("duck_ratio must be between 1 and 20.")
    dialogue = _path_list(dialogue, "dialogue")
    gated = not target["gradeable"]

    usable_dialogue: list[dict] = []
    skipped: list[dict] = []
    for p in dialogue:
        _measure_stem(p, "dialogue", usable_dialogue, skipped)
    music_rows: list[dict] = []
    if music:
        _measure_stem(music, "music", music_rows, skipped)
    music_row = music_rows[0] if music_rows else None

    plan: dict = {
        "target": target,
        "gated": gated,
        "bed_offset_lu": bed,
        "dialogue": usable_dialogue,
        "dialogue_bus": None,
        "music": music_row,
        "dialogue_gain_db": None,
        "music_gain_db": None,
        "total_seconds": None,
        "duck": {
            "gate_db": gate,
            "min_silence_s": min_sil,
            "attack_s": attack,
            "release_s": release,
            "ratio": ratio,
            "windows": [],
            "gate_unusable": None,
        },
        "programme_trim_db": None,
        "programme_trim_basis": "gated_standard_never_trimmed" if gated else "unavailable",
        "skipped": skipped,
        "warnings": [],
    }

    total = None
    if usable_dialogue:
        paths_ = [r["path"] for r in usable_dialogue]
        durations = [qc.probe_media(p)["duration_seconds"] or 0.0 for p in paths_]
        total = max(durations)
        bus = qc.loudness_of_filter_graph(
            paths_,
            _bus_graph(len(paths_)),
            duration_seconds=total,
            what="measuring the dialogue sum",
        )
        plan["dialogue_bus"] = bus.as_dict() | {"stems": len(paths_)}
        if bus.integrated_lufs is None:
            plan["warnings"].append(f"The dialogue sum could not be measured ({bus.reason}).")
            plan["duck"]["gate_unusable"] = "no_dialogue"
        else:
            plan["dialogue_gain_db"] = round(target["target_lufs"] - bus.integrated_lufs, 2)
            graph = _bus_graph(len(paths_), gain_db=plan["dialogue_gain_db"])
            args: list[str] = []
            for p in paths_:
                args += ["-vn", "-i", p]
            stderr = qc.run_ffmpeg(
                [
                    *args,
                    "-filter_complex",
                    f"{graph};[m]silencedetect=noise={gate}dB:d={min_sil}[o]",
                    "-map",
                    "[o]",
                    "-f",
                    "null",
                    "-",
                ],
                duration_seconds=total,
                what="finding the silences in the dialogue",
            )
            windows, unusable = duck_windows(
                parse_silencedetect(stderr, total), total, attack, release
            )
            plan["duck"]["windows"] = windows
            plan["duck"]["gate_unusable"] = unusable
            if unusable:
                plan["warnings"].append(
                    f"The silence gate at {gate} dB was unusable ({unusable}); no ducking windows were invented."
                )
    else:
        plan["duck"]["gate_unusable"] = "no_dialogue"
        plan["warnings"].append(
            "No dialogue stem could be measured; nothing to set the gains from."
        )

    if music_row is not None:
        plan["music_gain_db"] = round(target["target_lufs"] + bed - music_row["integrated_lufs"], 2)
        if total is None:
            total = qc.probe_media(music_row["path"])["duration_seconds"]
    plan["total_seconds"] = None if total is None else round(total, 4)

    if not gated and plan["dialogue_gain_db"] is not None:
        # Dialogue at the target plus the bed under it, summed in power, ignoring the ducking:
        # an estimate. cutmaster_render_mix replaces it with a measured first pass.
        extra = 10 * math.log10(1 + 10 ** (bed / 10)) if music_row is not None else 0.0
        plan["programme_trim_db"] = round(-extra, 1)
        plan["programme_trim_basis"] = "estimate"
    return plan


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------


def _need_number(plan: dict, key: str, *, allow_none: bool = False):
    value = plan.get(key)
    if value is None and allow_none:
        return None
    return qc._num(value, f"plan.{key}")


def _safe_stem(path: str) -> str:
    return re.sub(r"[^A-Za-z0-9 ._-]", "_", os.path.splitext(os.path.basename(path))[0]) or "stem"


def _ffmpeg(inputs: list[str], graph: str, total: float, out: str, codec: str) -> None:
    args: list[str] = []
    for p in inputs:
        args += ["-vn", "-i", p]
    qc.run_ffmpeg(
        [
            *args,
            "-filter_complex",
            graph,
            "-map",
            "[o]",
            "-t",
            f"{total:.6f}",
            "-c:a",
            codec,
            "-ar",
            "48000",
            "-y",  # the refinement loop rewrites reference-mix.wav in its own output folder
            out,
        ],
        duration_seconds=total,
        what=f"writing {os.path.basename(out)}",
    )


def render_mix(
    plan: dict, out_dir: str, *, limiter_ceiling: float = DEFAULT_LIMITER_CEILING
) -> dict:
    """Render *plan* (from :func:`plan_mix`) into the new folder *out_dir* and measure the result."""
    plan = qc._json_arg(plan, "plan")
    if not isinstance(plan, dict):
        raise InvalidAddress("plan must be the object cutmaster_plan_mix returned.")
    ceiling = qc._num(limiter_ceiling, "limiter_ceiling", minimum=0.0625)
    if ceiling > 1.0:
        raise InvalidAddress("limiter_ceiling is a linear level between 0.0625 and 1.")
    target = plan.get("target")
    if not isinstance(target, dict) or target.get("target_lufs") is None:
        raise InvalidAddress("plan has no target; plan the mix with a standard or target_lufs.")
    gated = not target.get("gradeable", True)
    dialogue = [r["path"] for r in plan.get("dialogue") or []]
    music_row = plan.get("music")
    music = music_row["path"] if music_row else None
    if not dialogue and not music:
        raise InvalidAddress("plan has no stem to render.")
    sources = [qc.clean_path(p, "stem") for p in [*dialogue, *([music] if music else [])]]
    dgain = _need_number(plan, "dialogue_gain_db") if dialogue else 0.0
    mgain = _need_number(plan, "music_gain_db") if music else 0.0
    total = _need_number(plan, "total_seconds")
    if total <= 0:
        raise InvalidAddress("plan.total_seconds must be positive.")
    duck = plan.get("duck") or {}

    out = os.path.abspath(os.path.expanduser(out_dir))
    try:
        out = paths.confine_output_path(out)
    except paths.OutputPathRefused as exc:
        raise OutputPathRefused(str(exc)) from exc
    source_dirs = {os.path.dirname(os.path.realpath(p)) for p in sources}
    if os.path.realpath(out) in source_dirs:
        raise InvalidAddress(
            f"{out} is the folder of a source stem; never write beside source media."
        )
    if os.path.isdir(out) and os.listdir(out):
        raise InvalidAddress(
            f"{out} already holds files.",
            remediation=(
                "Write a new versioned folder (for example "
                f"{out}-v2): Resolve plays its cached copy of a file it has loaded, so stems "
                "are never re-rendered under the same names."
            ),
        )
    if os.path.isfile(out):
        raise InvalidAddress(f"{out} is a file.")

    created = not os.path.isdir(out)
    os.makedirs(out, exist_ok=True)
    tmp = os.path.join(out, "_tmp")
    os.makedirs(tmp)
    try:
        result = _render_into(
            out, tmp, plan, dialogue, music, dgain, mgain, total, duck, target, gated, ceiling
        )
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        if created:
            shutil.rmtree(out, ignore_errors=True)
        raise
    shutil.rmtree(tmp, ignore_errors=True)
    return result


def _render_into(
    out, tmp, plan, dialogue, music, dgain, mgain, total, duck, target, gated, ceiling
) -> dict:
    # 1. gained dialogue stems (float, unclipped)
    raw_dialogue = []
    for i, p in enumerate(dialogue):
        dest = os.path.join(tmp, f"dlg-{i}.wav")
        _ffmpeg(
            [p],
            f"[0:a]{_STEREO},volume={dgain:.4f}dB,apad=whole_dur={total:.6f}[o]",
            total,
            dest,
            "pcm_f32le",
        )
        raw_dialogue.append(dest)
    # 2. the music bed, ducked under the dialogue
    raw_music = None
    ducked = False
    if music:
        raw_music = os.path.join(tmp, "music.wav")
        fade = min(_MUSIC_FADE_S, total)
        bed = (
            f"[0:a]{_STEREO},volume={mgain:.4f}dB,apad=whole_dur={total:.6f},atrim=0:{total:.6f},"
            f"afade=t=out:st={total - fade:.6f}:d={fade:.6f}"
        )
        if raw_dialogue and not duck.get("gate_unusable"):
            n = len(raw_dialogue)
            key = "".join(f"[{i + 1}:a]" for i in range(n))
            attack = max(0.01, qc._num(duck.get("attack_s", 0.04), "duck.attack_s") * 1000)
            release = max(0.01, qc._num(duck.get("release_s", 0.45), "duck.release_s") * 1000)
            ratio = min(
                20.0, max(1.0, qc._num(duck.get("ratio", DEFAULT_DUCK_RATIO), "duck.ratio"))
            )
            graph = (
                f"{bed}[mus];{key}amix=inputs={n}:normalize=0[key];"
                f"[mus][key]sidechaincompress=threshold={DUCK_THRESHOLD}:ratio={ratio:.3f}:"
                f"attack={attack:.3f}:release={release:.3f}[o]"
            )
            _ffmpeg([music, *raw_dialogue], graph, total, raw_music, "pcm_f32le")
            ducked = True
        else:
            _ffmpeg([music], f"{bed}[o]", total, raw_music, "pcm_f32le")
    # 3. the raw premix and its measured loudness
    parts = [*raw_dialogue, *([raw_music] if raw_music else [])]
    n = len(parts)
    mix_graph = (
        "".join(f"[{i}:a]" for i in range(n)) + f"amix=inputs={n}:normalize=0:duration=longest[o]"
    )
    raw_mix = os.path.join(tmp, "mix-raw.wav")
    _ffmpeg(parts, mix_graph, total, raw_mix, "pcm_f32le")
    raw = qc.run_loudness(raw_mix)
    if raw.integrated_lufs is None:
        raise ResolveError(
            f"The raw premix could not be measured ({raw.reason}); nothing was rendered.",
            code="PREMIX_NOT_MEASURABLE",
            category="not_applied",
        )
    # 4. one offset for every stem (none for a dialogue-gated standard), then the limiter. The
    # limiter takes a little loudness off, so the first offset is corrected from the measured
    # result (at most MAX_REFINEMENTS times); nothing is derived, each step is measured.
    offset = None if gated else round(target["target_lufs"] - raw.integrated_lufs, 2)
    mix_path = os.path.join(out, "reference-mix.wav")
    passes = 0
    limiter_bound = False
    previous: float | None = None
    while True:
        gain = f"volume={offset:.4f}dB" if offset else "anull"
        _ffmpeg(
            [raw_mix],
            f"[0:a]{gain},alimiter=limit={ceiling:.4f}:level=0[o]",
            total,
            mix_path,
            "pcm_s24le",
        )
        final = qc.run_loudness(mix_path)
        if gated or final.integrated_lufs is None or passes >= MAX_REFINEMENTS:
            break
        miss = target["target_lufs"] - final.integrated_lufs
        if abs(miss) <= REFINE_WITHIN_LU:
            break
        if previous is not None and abs(final.integrated_lufs - previous) < REFINE_WITHIN_LU:
            limiter_bound = (
                True  # more gain no longer raises the loudness: the ceiling is the limit
            )
            break
        previous = final.integrated_lufs
        offset = round(offset + miss, 2)
        passes += 1
    gain = f"volume={offset:.4f}dB" if offset else "anull"
    files: list[str] = []
    stems: list[tuple[str, str]] = [
        (p, f"dialogue-{i + 1:02d}-{_safe_stem(dialogue[i])}.wav")
        for i, p in enumerate(raw_dialogue)
    ]
    if raw_music:
        stems.append((raw_music, "music-ducked.wav" if ducked else "music.wav"))
    for src, name in stems:
        dest = os.path.join(out, name)
        _ffmpeg([src], f"[0:a]{gain}[o]", total, dest, "pcm_s24le")
        files.append(dest)
    files.append(mix_path)
    # 5. what the file actually measures (the last pass of the loop above)
    verdict = qc.grade(final, target)
    if limiter_bound:
        verdict["notes"].append(
            f"The limiter ceiling ({ceiling}) caps the loudness: more gain no longer raised it. "
            "Raise limiter_ceiling or lower the target."
        )
    achieved = {
        "integrated_lufs": final.integrated_lufs,
        "true_peak_dbtp": final.true_peak_dbtp,
        "lra_lu": final.lra_lu,
        "reason": final.reason,
    }
    if gated:
        status = "not_graded"
    elif verdict["within_tolerance"] is True and verdict["true_peak_ok"] is not False:
        status = "pass"
    else:
        status = "fail"
    levels = {
        "plan": plan,
        "offset_db": offset,
        "raw_premix": {
            "integrated_lufs": raw.integrated_lufs,
            "true_peak_dbtp": raw.true_peak_dbtp,
        },
        "limiter_ceiling": ceiling,
        "refinements": passes,
        "limiter_bound": limiter_bound,
        "music_ducked": ducked,
        "achieved": achieved,
        "reference_lufs": final.integrated_lufs,
        "target": target,
        "verdict": {**verdict, "status": status},
    }
    levels_path = os.path.join(out, "levels.json")
    paths.write_atomically(levels_path, json.dumps(levels, indent=1))
    return {
        "out_dir": out,
        "files": files,
        "levels_json": levels_path,
        "offset_db": offset,
        "refinements": passes,
        "limiter_bound": limiter_bound,
        "achieved": achieved,
        "target": target,
        "verdict": {**verdict, "status": status},
        "music_ducked": ducked,
    }


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call(gate=False)
def cutmaster_plan_mix(
    dialogue: list[str] | str,
    music: str | None = None,
    standard: str | None = None,
    target_lufs: float | None = None,
    bed_offset_lu: float = -12.0,
    gate_db: float = -40.0,
    min_silence_s: float = 0.30,
    attack_s: float = 0.040,
    release_s: float = 0.450,
    duck_ratio: float = 2.0,
) -> str:
    """Plan a rough audio mix from stem files with ffmpeg: measure loudness, set dialogue and music gains, find ducking windows. Renders nothing.

    Measures every stem (ebur128), brings the dialogue sum to the target, puts the music bed
    ``bed_offset_lu`` under it and finds the speech regions with ``silencedetect`` at ``gate_db``
    (padded by attack and release) as ducking windows. A stem that cannot be analysed is listed
    in ``skipped`` with the reason. A gate that finds no silence, or only silence, sets
    ``duck.gate_unusable`` and no windows are invented; the fixed gate is a weak point, pass a
    ``gate_db`` that suits the material. A dialogue-gated standard is never trimmed at
    programme level. Never calls Resolve; feed the result to ``cutmaster_render_mix``.

    Args:
        dialogue: Absolute paths of the dialogue stems (timed from 0, full length).
        music: Absolute path of the music bed.
        standard: Key from ``cutmaster_list_loudness_standards``.
        target_lufs: Custom target (overrides the standard's).
        bed_offset_lu: Music level relative to the dialogue, in LU.
        gate_db: Level under which dialogue counts as silence.
        min_silence_s: Shortest silence that counts.
        attack_s: Duck starts this long before speech.
        release_s: Duck lasts this long after speech.
        duck_ratio: Sidechain compressor ratio (1 to 20) used by the render.
    """
    return json.dumps(
        plan_mix(
            dialogue,
            music,
            standard=standard,
            target_lufs=target_lufs,
            bed_offset_lu=bed_offset_lu,
            gate_db=gate_db,
            min_silence_s=min_silence_s,
            attack_s=attack_s,
            release_s=release_s,
            duck_ratio=duck_ratio,
        )
    )


@mcp.tool
@safe_resolve_call(gate=False)
def cutmaster_render_mix(
    plan: dict | str,
    out_dir: str,
    limiter_ceiling: float = DEFAULT_LIMITER_CEILING,
) -> str:
    """Render a mix plan to WAV stems and a reference mix with ffmpeg, and report the loudness it achieved, measured on the file.

    Writes a new folder: gained dialogue stems, the music bed ducked by a sidechain keyed to
    the dialogue, ``reference-mix.wav`` and ``levels.json``. One programme offset, measured
    from a first pass of the premix, is applied to every stem (none for a dialogue-gated
    standard), then a limiter; the final file is measured again and graded against the
    target, so an over-ceiling true peak shows as ``true_peak_over`` instead of being hidden.
    Refuses a folder that already holds files and the folder of a source stem: a loaded file
    is cached by Resolve, so write a new versioned folder each time. Never calls Resolve.

    Args:
        plan: The object ``cutmaster_plan_mix`` returned.
        out_dir: A new folder (absolute path).
        limiter_ceiling: Linear limiter ceiling, 0.0625 to 1 (0.85 is -1.4 dBFS sample peak).
    """
    return json.dumps(render_mix(plan, out_dir, limiter_ceiling=limiter_ceiling))
