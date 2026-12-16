"""Loudness and level QC of audio files, measured with ffmpeg (L6-W-001 to L6-W-005).

Nothing here calls Resolve, so every tool works with Resolve closed. Every number is read from
ffmpeg's analysis of the audio, never derived and never taken from a Resolve return value.
Resolve's own per-clip analysis is ``cutmaster_analyze_audio_levels``; the two are not
interchangeable (one clip as placed, against the mix of an export).

Plain functions carry the logic and ``@mcp.tool`` wrappers sit on top, so other modules (the
render verifier, the mix planner) import ``measure_loudness`` and never parse ``ebur128`` again.
The shape ``measure_loudness`` returns is a contract with L1: ``integrated_lufs``,
``true_peak_dbtp``, ``within_tolerance``, ``true_peak_ok`` and ``flags``.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field

from ..config import mcp
from ..errors import AddressNotFound, InvalidAddress, ResolveError, safe_resolve_call
from ..utils import proc

#: EBU's gating needs one 400 ms block; a shorter window has no integrated value.
MIN_GATED_SECONDS = 0.4
#: Below this a section's integrated value rests on a handful of blocks.
ROUGH_SECONDS = 1.0
#: A window may run this far past the probed duration (container rounding).
_DURATION_SLACK = 0.05
#: Tolerance used when a custom ``target_lufs`` comes without ``tolerance_lu``.
DEFAULT_TOLERANCE_LU = 1.0

_EPS = 1e-6

# ---------------------------------------------------------------------------
# Standards (L6-W-005)
# ---------------------------------------------------------------------------

#: ``Timeline.GetNormalizeAudioModes()`` on Resolve 21.2.1.7, in the order Resolve returns them
#: (api_verification.md, 2026-12-12). ``resolve_mode`` below must be one of these.
RESOLVE_NORMALIZE_MODES = (
    "Sample Peak Program",
    "True Peak",
    "ITU-R BS.1770-1",
    "ITU-R BS.1770-4",
    "ATSC A/85",
    "EBU R128",
    "OP-59",
    "TR-B32",
    "AGCOM 219/09/CSP",
    "Netflix",
    "YouTube",
    "Disney - 2.0",
    "Disney - 5.1+",
    "TencentVideo",
)


def _standard(
    key, name, target, tolerance, peak, *, gradeable=True, note="", mode=None, sends_target=False
):
    return {
        "key": key,
        "name": name,
        "target_lufs": target,
        "tolerance_lu": tolerance,
        "max_true_peak_dbtp": peak,
        "gradeable": gradeable,
        "note": note,
        "resolve_mode": mode,
        "resolve_sends_target": sends_target,
    }


#: Named targets. The numbers are upstream's table, not a citation of each spec: check one
#: against its current text before relying on it for a delivery. A custom target is always
#: allowed (the Walk the Show ad uses -15 LUFS). ``resolve_mode`` is the ``NormalizeAudioLevel``
#: mode that normalises to the same target; ``resolve_sends_target`` is True when that mode takes
#: ``targetLoudness`` (only ``ITU-R BS.1770-1/-4`` and ``TencentVideo`` do) so the caller passes
#: this standard's ``target_lufs``, False when the mode uses its own fixed target.
LOUDNESS_STANDARDS: dict[str, dict] = {
    s["key"]: s
    for s in (
        _standard(
            "web",
            "Web streaming",
            -16.0,
            2.0,
            -1.0,
            note="Generic web target; no Resolve mode carries it, BS.1770-4 takes the target as given.",
            mode="ITU-R BS.1770-4",
            sends_target=True,
        ),
        _standard(
            "podcast",
            "Podcast",
            -16.0,
            1.5,
            -1.0,
            note="Resolve's BS.1770-4 mode takes the target as given.",
            mode="ITU-R BS.1770-4",
            sends_target=True,
        ),
        _standard(
            "youtube",
            "YouTube",
            -14.0,
            1.0,
            -1.0,
            note="YouTube normalises playback down to -14 LUFS; quieter uploads are not turned up.",
            mode="YouTube",
        ),
        _standard(
            "ebu_r128",
            "EBU R128",
            -23.0,
            0.5,
            -1.0,
            note="Programme loudness, +/-0.5 LU.",
            mode="EBU R128",
        ),
        _standard(
            "atsc_a85",
            "ATSC A/85",
            -24.0,
            2.0,
            -2.0,
            note="Broadcast (US); the spec gates on dialogue, here the whole programme is measured.",
            mode="ATSC A/85",
        ),
        _standard(
            "ott_dialogue_gated",
            "OTT dialogue-gated (Netflix-style)",
            -27.0,
            2.0,
            -2.0,
            gradeable=False,
            note=(
                "The target applies to dialogue-gated loudness; a full-programme integrated value "
                "cannot be graded against it, so measurements carry no verdict."
            ),
            mode="Netflix",
        ),
    )
}


def list_loudness_standards() -> list[dict]:
    """The standards table as a list of fresh dicts."""
    return [dict(s) for s in LOUDNESS_STANDARDS.values()]


# ---------------------------------------------------------------------------
# ffmpeg plumbing
# ---------------------------------------------------------------------------


def _need_tool(name: str) -> str:
    found = proc.which_tool(name)
    if not found:
        raise ResolveError(
            f"{name} was not found on PATH.",
            code="FFMPEG_NOT_FOUND",
            category="unsupported",
            remediation="Install ffmpeg (macOS: brew install ffmpeg).",
        )
    return found


def _num(value, name: str, *, minimum: float | None = None, exclusive: bool = False) -> float:
    """A finite float that is not a bool."""
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise InvalidAddress(f"{name} must be a finite number, got {value!r}.")
    if minimum is not None and (value <= minimum if exclusive else value < minimum):
        raise InvalidAddress(f"{name} must be {'>' if exclusive else '>='} {minimum}, got {value}.")
    return float(value)


def clean_path(path: str, what: str = "path") -> str:
    """Absolute path of an existing file: ``~`` expanded, a leading ``-`` refused."""
    if not isinstance(path, str) or not path.strip():
        raise InvalidAddress(f"{what} must be a non-empty string.")
    msg = proc.option_like_path_error(path)
    if msg:
        raise InvalidAddress(msg)
    full = os.path.expanduser(path)
    if not os.path.isabs(full):
        raise InvalidAddress(f"{what} must be an absolute path, got {path!r}.")
    if not os.path.isfile(full):
        raise AddressNotFound(f"No file at {full}.", unresolved=[full])
    return full


def _json_arg(value, what: str):
    """Accept a JSON string where a list or object is expected (some clients send one)."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError as exc:
            raise InvalidAddress(f"{what} is not valid JSON: {exc}") from exc
    return value


def probe_media(path: str) -> dict:
    """``{duration_seconds, audio_streams}`` of *path* from ffprobe.

    ``audio_streams`` lists ``{index, stream_index, codec, channels, sample_rate}`` where
    ``index`` counts audio streams from 0 (what ``stream=`` takes). A file with no audio stream
    raises, naming the streams that are there.
    """
    ffprobe = _need_tool("ffprobe")
    res = proc.safe_run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=index,codec_type,codec_name,channels,sample_rate,duration",
            "-of",
            "json",
            "-i",
            path,
        ],
        timeout=60,
    )
    if not res.ok:
        raise InvalidAddress(
            f"ffprobe could not read {path}: {(res.stderr or res.error or '').strip()[-300:]}"
        )
    try:
        data = json.loads(res.stdout)
    except ValueError as exc:
        raise InvalidAddress(f"ffprobe returned no usable data for {path}.") from exc
    streams = data.get("streams") or []
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    if not audio:
        found = [f"{s.get('codec_type', '?')} {s.get('codec_name', '?')}" for s in streams]
        raise InvalidAddress(
            f"{path} has no audio stream (streams found: {', '.join(found) or 'none'})."
        )
    duration = None
    for raw in ((data.get("format") or {}).get("duration"), audio[0].get("duration")):
        try:
            duration = float(raw)
            break
        except (TypeError, ValueError):
            continue
    return {
        "duration_seconds": duration,
        "audio_streams": [
            {
                "index": i,
                "stream_index": s.get("index"),
                "codec": s.get("codec_name"),
                "channels": s.get("channels"),
                "sample_rate": int(s["sample_rate"])
                if str(s.get("sample_rate", "")).isdigit()
                else None,
            }
            for i, s in enumerate(audio)
        ],
    }


def run_ffmpeg(args: list[str], *, duration_seconds: float | None, what: str) -> str:
    """Run ffmpeg with *args* (after ``-nostdin -hide_banner -nostats``) and return stderr.

    Stdin is closed, the time limit scales with the media duration and the process tree is
    killed on timeout (``utils/proc.py``). A failure raises with the tail of ffmpeg's message.
    """
    cmd = proc.ffmpeg_cmd("-nostats", *args, ffmpeg=_need_tool("ffmpeg"))
    res = proc.safe_run(cmd, timeout=proc.timeout_for(duration_seconds, factor=1.0))
    if res.timed_out:
        raise ResolveError(
            f"ffmpeg timed out while {what}.",
            code="FFMPEG_TIMEOUT",
            category="busy",
            retryable=True,
        )
    if not res.ok:
        raise ResolveError(
            f"ffmpeg failed while {what}: {(res.stderr or res.error or '').strip()[-400:]}",
            code="FFMPEG_FAILED",
            category="not_applied",
        )
    return res.stderr


# ---------------------------------------------------------------------------
# ebur128 parser (L6-W-001)
# ---------------------------------------------------------------------------

_SUMMARY_LINE = re.compile(r"^\[Parsed_ebur128_\d+ @ 0x[0-9a-fA-F]+\] Summary:\s*$")
_VALUE = r"(-?(?:\d+(?:\.\d+)?|inf))"
_I_LINE = re.compile(rf"^\s+I:\s+{_VALUE}\s+LUFS\s*$")
_LRA_LINE = re.compile(rf"^\s+LRA:\s+{_VALUE}\s+LU\s*$")
_PEAK_LINE = re.compile(rf"^\s+Peak:\s+{_VALUE}\s+dBFS\s*$")
_THRESHOLD_LINE = re.compile(rf"^\s+Threshold:\s+{_VALUE}\s+LUFS\s*$")


def _float_or_none(text: str) -> float | None:
    value = float(text)
    return value if math.isfinite(value) else None


def parse_ebur128_summary(stderr: str) -> dict | None:
    """Read the last ``Summary:`` block of ffmpeg's ``ebur128`` output.

    The block starts at the last line that begins ``[Parsed_ebur128_N @ 0x...] Summary:`` (a
    tag value that spells the same words is indented, so it does not match) and ends at the
    next line that begins ``[``. ``I:`` is read under "Integrated loudness", ``LRA:`` under
    "Loudness range" and ``Peak:`` only under "True peak" (never "Sample peak"); a line with
    ``TARGET:`` is a per-frame log line and is ignored. No Summary block gives ``None``.
    """
    lines = re.split(r"\r\n|\r|\n", stderr or "")
    starts = [i for i, line in enumerate(lines) if _SUMMARY_LINE.match(line)]
    if not starts:
        return None
    out: dict = {"integrated": None, "lra": None, "true_peak": None, "gate_threshold": None}
    seen: set[str] = set()
    section = ""
    for line in lines[starts[-1] + 1 :]:
        if line.startswith("["):
            break
        if "TARGET:" in line:
            continue
        stripped = line.strip().lower()
        if stripped.endswith(":") and stripped[:-1] in {
            "integrated loudness",
            "loudness range",
            "true peak",
            "sample peak",
        }:
            section = stripped[:-1]
            continue
        if section == "integrated loudness" and "integrated" not in seen:
            m = _I_LINE.match(line)
            if m:
                out["integrated"] = _float_or_none(m.group(1))
                seen.add("integrated")
                continue
            m = _THRESHOLD_LINE.match(line)
            if m:
                out["gate_threshold"] = _float_or_none(m.group(1))
        elif section == "loudness range" and "lra" not in seen:
            m = _LRA_LINE.match(line)
            if m:
                out["lra"] = _float_or_none(m.group(1))
                seen.add("lra")
        elif section == "true peak" and "true_peak" not in seen:
            m = _PEAK_LINE.match(line)
            if m:
                out["true_peak"] = _float_or_none(m.group(1))
                seen.add("true_peak")
    out["seen_peak_section"] = "true_peak" in seen
    return out


@dataclass
class Loudness:
    """One loudness measurement. ``None`` means "not measured", with ``reason`` saying why."""

    integrated_lufs: float | None = None
    lra_lu: float | None = None
    true_peak_dbtp: float | None = None
    silent: bool = False
    reason: str | None = None
    audio_streams: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "integrated_lufs": self.integrated_lufs,
            "lra_lu": self.lra_lu,
            "true_peak_dbtp": self.true_peak_dbtp,
            "silent": self.silent,
            "reason": self.reason,
            "audio_streams": self.audio_streams,
        }


def loudness_from_stderr(
    stderr: str, analysed_seconds: float | None, audio_streams: list[dict] | None = None
) -> Loudness:
    """Turn ffmpeg's stderr into a :class:`Loudness`.

    Digital silence and a window shorter than 400 ms both print ``I: -70.0 LUFS`` with
    ``Threshold: 0.0 LUFS``; the analysed length tells them apart.
    """
    out = Loudness(audio_streams=list(audio_streams or []))
    parsed = parse_ebur128_summary(stderr)
    if parsed is None or parsed["integrated"] is None:
        out.reason = "no_summary"
        return out
    if analysed_seconds is not None and analysed_seconds < MIN_GATED_SECONDS - _EPS:
        out.reason = "too_short"
        out.true_peak_dbtp = parsed["true_peak"]
        return out
    if parsed["integrated"] <= -70.0 + _EPS and not parsed["gate_threshold"]:
        out.silent = True
        out.reason = "silent" if parsed["true_peak"] is None else "below_gate"
        return out
    out.integrated_lufs = parsed["integrated"]
    out.lra_lu = parsed["lra"]
    out.true_peak_dbtp = parsed["true_peak"]
    return out


_EBUR128 = "ebur128=peak=true:framelog=quiet"


def run_loudness(
    path: str,
    *,
    start_seconds: float | None = None,
    end_seconds: float | None = None,
    stream: int = 0,
    merge_streams: bool = False,
) -> Loudness:
    """Measure *path* (an existing absolute file) with ``ebur128``.

    ``ffmpeg -vn [-ss S] [-t D] -i PATH [-map 0:a:N] -af ebur128=peak=true:framelog=quiet -f null -``.
    ``-vn`` is always on (without it audio is decoded once per video frame). The default stream
    is the first audio stream; ``merge_streams`` mixes all of them through ``amerge`` (a
    production MXF carries one mono stream per channel and the default one can be a dead
    scratch channel). The result lists the file's audio streams so a caller sees when it
    matters.
    """
    info = probe_media(path)
    streams = info["audio_streams"]
    duration = info["duration_seconds"]
    if not merge_streams and not 0 <= stream < len(streams):
        raise InvalidAddress(
            f"stream {stream} is out of range: the file has {len(streams)} audio stream(s)."
        )
    start = 0.0 if start_seconds is None else _num(start_seconds, "start_seconds", minimum=0.0)
    end = (
        None
        if end_seconds is None
        else _num(end_seconds, "end_seconds", minimum=start, exclusive=True)
    )
    if duration is not None and start >= duration + _DURATION_SLACK:
        raise InvalidAddress(
            f"start_seconds {start} is past the end of the file ({duration:.3f} s)."
        )
    stop = end if end is not None else duration
    if stop is not None and duration is not None:
        stop = min(stop, duration)
    analysed = None if stop is None else max(0.0, stop - start)
    pre: list[str] = []
    if start > 0:
        pre += ["-ss", f"{start:.6f}"]
    if end is not None:
        pre += ["-t", f"{end - start:.6f}"]
    if merge_streams and len(streams) > 1:
        labels = "".join(f"[0:a:{s['index']}]" for s in streams)
        graph = f"{labels}amerge=inputs={len(streams)},{_EBUR128}[o]"
        tail = ["-filter_complex", graph, "-map", "[o]"]
    else:
        pick = 0 if merge_streams else stream
        tail = ["-map", f"0:a:{pick}", "-af", _EBUR128]
    stderr = run_ffmpeg(
        ["-vn", *pre, "-i", path, *tail, "-f", "null", "-"],
        duration_seconds=analysed or duration,
        what=f"measuring loudness of {os.path.basename(path)}",
    )
    return loudness_from_stderr(stderr, analysed, streams)


def loudness_of_filter_graph(
    inputs: list[str], graph: str, *, duration_seconds: float | None, what: str
) -> Loudness:
    """Measure the output of a filter graph over *inputs* (``graph`` ends in label ``[m]``).

    Used by the mix planner to measure a sum of stems; ``ebur128`` is appended to ``[m]``.
    """
    args: list[str] = []
    for p in inputs:
        args += ["-vn", "-i", p]  # -vn is an input option: one per input
    full = f"{graph};[m]{_EBUR128}[o]"
    stderr = run_ffmpeg(
        [*args, "-filter_complex", full, "-map", "[o]", "-f", "null", "-"],
        duration_seconds=duration_seconds,
        what=what,
    )
    return loudness_from_stderr(stderr, duration_seconds)


# ---------------------------------------------------------------------------
# Targets and verdicts (L6-W-002)
# ---------------------------------------------------------------------------


def resolve_target(
    standard: str | None = None,
    target_lufs: float | None = None,
    tolerance_lu: float | None = None,
    max_true_peak_dbtp: float | None = None,
) -> dict | None:
    """The target to grade against, or None. Explicit values win over the named standard.

    A custom ``target_lufs`` without ``tolerance_lu`` (and no standard to take it from) uses
    ``DEFAULT_TOLERANCE_LU``.
    """
    base: dict = {}
    if standard is not None:
        if standard not in LOUDNESS_STANDARDS:
            raise InvalidAddress(
                f"Unknown loudness standard {standard!r}; known: {', '.join(LOUDNESS_STANDARDS)}."
            )
        base = dict(LOUDNESS_STANDARDS[standard])
    if target_lufs is None and not base:
        if tolerance_lu is not None or max_true_peak_dbtp is not None:
            raise InvalidAddress(
                "tolerance_lu and max_true_peak_dbtp need a standard or target_lufs."
            )
        return None
    target = {
        "standard": base.get("key"),
        "name": base.get("name", "custom"),
        "target_lufs": base.get("target_lufs"),
        "tolerance_lu": base.get("tolerance_lu"),
        "max_true_peak_dbtp": base.get("max_true_peak_dbtp"),
        "gradeable": base.get("gradeable", True),
        "note": base.get("note", ""),
    }
    if target_lufs is not None:
        target["target_lufs"] = _num(target_lufs, "target_lufs")
        target["name"] = f"custom ({base['name']} limits)" if base else "custom"
        target["gradeable"] = True
        if base:
            target["note"] = ""
    if tolerance_lu is not None:
        target["tolerance_lu"] = _num(tolerance_lu, "tolerance_lu", minimum=0.0)
    elif target["tolerance_lu"] is None:
        target["tolerance_lu"] = DEFAULT_TOLERANCE_LU
    if max_true_peak_dbtp is not None:
        target["max_true_peak_dbtp"] = _num(max_true_peak_dbtp, "max_true_peak_dbtp")
    return target


def grade(measure: Loudness, target: dict | None) -> dict:
    """``deviation_lu``, ``within_tolerance``, ``true_peak_ok``, ``flags`` and ``notes`` for one measurement.

    ``flags`` holds failures only. A dialogue-gated standard gets no verdict (all ``None``)
    and a note; an unmeasured value gets ``None`` and the reason as a flag.
    """
    out: dict = {
        "deviation_lu": None,
        "within_tolerance": None,
        "true_peak_ok": None,
        "flags": [],
        "notes": [],
    }
    if measure.silent:
        out["flags"].append("silent")
    elif measure.reason and measure.integrated_lufs is None:
        out["flags"].append(measure.reason)
    if target is None:
        return out
    if not target["gradeable"]:
        out["notes"].append(
            target["note"] or "This standard cannot be graded from a full-programme value."
        )
        return out
    if measure.integrated_lufs is not None and target["target_lufs"] is not None:
        dev = measure.integrated_lufs - target["target_lufs"]
        out["deviation_lu"] = round(dev, 1)
        out["within_tolerance"] = abs(dev) <= target["tolerance_lu"] + _EPS
        if not out["within_tolerance"]:
            out["flags"].append("integrated_out_of_tolerance")
    ceiling = target["max_true_peak_dbtp"]
    if measure.true_peak_dbtp is not None and ceiling is not None:
        out["true_peak_ok"] = measure.true_peak_dbtp <= ceiling + _EPS
        if not out["true_peak_ok"]:
            out["flags"].append("true_peak_over")
    return out


def measure_loudness(
    path: str,
    *,
    start_seconds: float | None = None,
    end_seconds: float | None = None,
    standard: str | None = None,
    target_lufs: float | None = None,
    tolerance_lu: float | None = None,
    max_true_peak_dbtp: float | None = None,
    stream: int = 0,
    merge_streams: bool = False,
) -> dict:
    """Integrated loudness of a file (or a window of it), graded against a target when given.

    Returns ``{path, window, integrated_lufs, lra_lu, true_peak_dbtp, silent, reason,
    audio_streams, target, deviation_lu, within_tolerance, true_peak_ok, flags, notes}``.
    ``true_peak_dbtp`` is ffmpeg's inter-sample ("true") peak, not the sample peak.
    """
    full = clean_path(path)
    target = resolve_target(standard, target_lufs, tolerance_lu, max_true_peak_dbtp)
    measure = run_loudness(
        full,
        start_seconds=start_seconds,
        end_seconds=end_seconds,
        stream=stream,
        merge_streams=merge_streams,
    )
    verdict = grade(measure, target)
    if not merge_streams and len(measure.audio_streams) > 1:
        verdict["notes"].append(
            f"The file has {len(measure.audio_streams)} audio streams; only stream {stream} was measured. "
            "Pass merge_streams=true to measure them together."
        )
    info = probe_media(full)
    window = {
        "start_seconds": float(start_seconds or 0.0),
        "end_seconds": end_seconds if end_seconds is not None else info["duration_seconds"],
    }
    return {
        "path": full,
        "window": window,
        **measure.as_dict(),
        "target": target,
        **verdict,
    }


# ---------------------------------------------------------------------------
# Sections (L6-W-003)
# ---------------------------------------------------------------------------


def measure_sections(
    path: str,
    sections: list[dict],
    *,
    close: str | None = None,
    flag_lu: float = 2.0,
    standard: str | None = None,
    target_lufs: float | None = None,
    tolerance_lu: float | None = None,
    max_true_peak_dbtp: float | None = None,
) -> dict:
    """Loudness per named section plus the whole file, with the "close sits under the body" flag.

    With ``close`` named, ``top`` is the loudest integrated value among the other measurable
    sections; ``close_flag`` is ``{gap_lu, threshold}`` when ``top - close`` exceeds ``flag_lu``,
    else None. A section under 0.4 s is not measurable (``None``, ``reason``), never zero.
    """
    full = clean_path(path)
    sections = _json_arg(sections, "sections")
    if not isinstance(sections, list) or not sections:
        raise InvalidAddress(
            "sections must be a non-empty list of {name, start_seconds, end_seconds}."
        )
    flag_lu = _num(flag_lu, "flag_lu", minimum=0.0)
    target = resolve_target(standard, target_lufs, tolerance_lu, max_true_peak_dbtp)
    info = probe_media(full)
    duration = info["duration_seconds"]
    names: set[str] = set()
    for row in sections:
        if not isinstance(row, dict) or not isinstance(row.get("name"), str) or not row["name"]:
            raise InvalidAddress(f"each section needs a name, got {row!r}.")
        if row["name"] in names:
            raise InvalidAddress(f"duplicate section name {row['name']!r}.")
        names.add(row["name"])
        a = _num(row.get("start_seconds"), f"{row['name']}.start_seconds", minimum=0.0)
        b = _num(row.get("end_seconds"), f"{row['name']}.end_seconds")
        if b <= a:
            raise InvalidAddress(
                f"section {row['name']!r}: end_seconds {b} must be after start_seconds {a}."
            )
        if duration is not None and b > duration + _DURATION_SLACK:
            raise InvalidAddress(
                f"section {row['name']!r} ends at {b} s, past the end of the file ({duration:.3f} s)."
            )
    if close is not None and close not in names:
        raise InvalidAddress(f"close {close!r} is not one of the section names: {sorted(names)}.")
    rows = []
    for row in sections:
        a, b = float(row["start_seconds"]), float(row["end_seconds"])
        if duration is not None:
            b = min(b, duration)
        m = run_loudness(full, start_seconds=a, end_seconds=b)
        verdict = grade(m, target)
        warnings = []
        if b - a < ROUGH_SECONDS and m.integrated_lufs is not None:
            warnings.append("Section is under 1 s; the value rests on few blocks and is rough.")
        rows.append(
            {
                "name": row["name"],
                "start": a,
                "end": b,
                "integrated_lufs": m.integrated_lufs,
                "true_peak_dbtp": m.true_peak_dbtp,
                "reason": m.reason,
                "deviation_lu": verdict["deviation_lu"],
                "within_tolerance": verdict["within_tolerance"],
                "true_peak_ok": verdict["true_peak_ok"],
                "warnings": warnings,
            }
        )
    close_flag = None
    notes: list[str] = []
    if close is not None:
        close_row = next(r for r in rows if r["name"] == close)
        others = [
            r["integrated_lufs"]
            for r in rows
            if r["name"] != close and r["integrated_lufs"] is not None
        ]
        if close_row["integrated_lufs"] is None:
            notes.append(
                f"close section {close!r} could not be measured ({close_row['reason']}); no flag."
            )
        elif not others:
            notes.append("No other section could be measured; nothing to compare the close with.")
        else:
            top = max(others)
            gap = top - close_row["integrated_lufs"]
            if gap > flag_lu + _EPS:
                close_flag = {"gap_lu": round(gap, 1), "threshold": flag_lu}
    whole = run_loudness(full)
    whole_verdict = grade(whole, target)
    return {
        "path": full,
        "sections": rows,
        "whole_file": {
            "integrated_lufs": whole.integrated_lufs,
            "true_peak_dbtp": whole.true_peak_dbtp,
            "lra_lu": whole.lra_lu,
            "reason": whole.reason,
            "deviation_lu": whole_verdict["deviation_lu"],
            "within_tolerance": whole_verdict["within_tolerance"],
            "true_peak_ok": whole_verdict["true_peak_ok"],
        },
        "close": close,
        "close_flag": close_flag,
        "target": target,
        "notes": notes + whole_verdict["notes"],
    }


# ---------------------------------------------------------------------------
# Level under events (L6-W-004)
# ---------------------------------------------------------------------------

_RMS_LINE = re.compile(rf"\] RMS level dB:\s+{_VALUE}\s*$")


def parse_astats_overall_rms(stderr: str) -> float | None:
    """``RMS level dB`` from the ``Overall`` block of ``astats``; None for ``-inf`` or no block."""
    lines = re.split(r"\r\n|\r|\n", stderr or "")
    overall = [
        i
        for i, line in enumerate(lines)
        if re.search(r"\[Parsed_astats_\d+ @ 0x[0-9a-fA-F]+\] Overall\s*$", line)
    ]
    if not overall:
        return None
    for line in lines[overall[-1] + 1 :]:
        m = _RMS_LINE.search(line)
        if m:
            return _float_or_none(m.group(1))
    return None


def _mono_downmix(channels: int | None) -> str:
    """Filter that averages all channels into one (the mean a mono librosa load takes)."""
    if not channels or channels <= 1:
        return "anull"
    share = f"{1.0 / channels:.9f}"
    return "pan=mono|c0=" + "+".join(f"{share}*c{i}" for i in range(channels))


def _window_rms_db(path: str, info: dict, at: float, window: float) -> float | None:
    chain = _mono_downmix((info["audio_streams"][0] or {}).get("channels"))
    stderr = run_ffmpeg(
        [
            "-vn",
            "-ss",
            f"{at:.6f}",
            "-t",
            f"{window:.6f}",
            "-i",
            path,
            "-map",
            "0:a:0",
            "-af",
            f"{chain},astats",
            "-f",
            "null",
            "-",
        ],
        duration_seconds=window,
        what=f"reading the level of {os.path.basename(path)} at {at:.3f} s",
    )
    return parse_astats_overall_rms(stderr)


def measure_level_under_events(
    take_path: str, events: list[dict], *, window_seconds: float = 0.1, flag_db: float = 6.0
) -> dict:
    """RMS level (dBFS, mono mean of the channels) of the take, and of each event's stem, over ``[at, at + window]``.

    ``flag`` is True when ``take_db > effect_db - flag_db``: the take has its own version of
    the sound within ``flag_db`` of the effect. Digital silence is ``None`` and never flags.
    ``signature`` is passed through; the caller decides what a flag means.
    """
    take = clean_path(take_path, "take_path")
    events = _json_arg(events, "events")
    if not isinstance(events, list) or not events:
        raise InvalidAddress(
            "events must be a non-empty list of {name, at_seconds, stem_path?, signature?}."
        )
    window = _num(window_seconds, "window_seconds", minimum=0.0, exclusive=True)
    flag_db = _num(flag_db, "flag_db", minimum=0.0)
    take_info = probe_media(take)
    stems: dict[str, dict] = {}
    parsed = []
    for row in events:
        if not isinstance(row, dict) or not isinstance(row.get("name"), str) or not row["name"]:
            raise InvalidAddress(f"each event needs a name, got {row!r}.")
        at = _num(row.get("at_seconds"), f"{row['name']}.at_seconds", minimum=0.0)
        stem = row.get("stem_path")
        stem_full = clean_path(stem, f"{row['name']}.stem_path") if stem else None
        limit = take_info["duration_seconds"]
        if limit is not None and at + window > limit + _DURATION_SLACK:
            raise InvalidAddress(
                f"event {row['name']!r}: window {at:.3f}-{at + window:.3f} s runs past the end of the take ({limit:.3f} s)."
            )
        if stem_full:
            stems.setdefault(stem_full, probe_media(stem_full))
            limit = stems[stem_full]["duration_seconds"]
            if limit is not None and at + window > limit + _DURATION_SLACK:
                raise InvalidAddress(
                    f"event {row['name']!r}: window runs past the end of its stem ({limit:.3f} s)."
                )
        parsed.append((row, at, stem_full))
    out = []
    for row, at, stem_full in parsed:
        take_db = _window_rms_db(take, take_info, at, window)
        effect_db = _window_rms_db(stem_full, stems[stem_full], at, window) if stem_full else None
        flag = take_db is not None and effect_db is not None and take_db > effect_db - flag_db
        item = {
            "name": row["name"],
            "at_seconds": at,
            "take_db": None if take_db is None else round(take_db, 1),
            "effect_db": None if effect_db is None else round(effect_db, 1),
            "flag": bool(flag),
        }
        if "signature" in row:
            item["signature"] = row["signature"]
        out.append(item)
    return {"take_path": take, "window_seconds": window, "flag_db": flag_db, "events": out}


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call(gate=False)
def cutmaster_measure_loudness(
    path: str,
    start_seconds: float | None = None,
    end_seconds: float | None = None,
    standard: str | None = None,
    target_lufs: float | None = None,
    tolerance_lu: float | None = None,
    max_true_peak_dbtp: float | None = None,
    stream: int = 0,
    merge_streams: bool = False,
) -> str:
    """Measure the loudness (LUFS, LRA, true peak) of an audio or video file or a render, with ffmpeg ebur128, and check it against a target.

    Reads the file's audio only; never calls Resolve, so it works with Resolve closed. Pass the
    output path of a render to check what ships. Measured with
    ``ebur128=peak=true:framelog=quiet`` on one audio stream (the first unless ``stream`` says
    otherwise, or all of them with ``merge_streams``); ``true_peak_dbtp`` is the inter-sample
    peak. A dialogue-gated standard returns the measurement and a note but no verdict.
    For a clip still inside a timeline use ``cutmaster_analyze_audio_levels``: that is Resolve's
    analysis of one item as placed and is not interchangeable with this measurement of a mix.

    Args:
        path: Absolute path (``~`` is expanded) of an existing file.
        start_seconds: Start of the window; omit for the beginning.
        end_seconds: End of the window; omit for the end of the file.
        standard: A key from ``cutmaster_list_loudness_standards`` to grade against.
        target_lufs: Custom target; overrides the standard's.
        tolerance_lu: Allowed deviation in LU (default: the standard's, else 1.0).
        max_true_peak_dbtp: True-peak ceiling in dBTP (default: the standard's).
        stream: Audio stream to measure, counted from 0.
        merge_streams: Mix every audio stream (one mono stream per channel files).
    """
    return json.dumps(
        measure_loudness(
            path,
            start_seconds=start_seconds,
            end_seconds=end_seconds,
            standard=standard,
            target_lufs=target_lufs,
            tolerance_lu=tolerance_lu,
            max_true_peak_dbtp=max_true_peak_dbtp,
            stream=stream,
            merge_streams=merge_streams,
        )
    )


@mcp.tool
@safe_resolve_call(gate=False)
def cutmaster_measure_loudness_sections(
    path: str,
    sections: list[dict] | str,
    close: str | None = None,
    flag_lu: float = 2.0,
    standard: str | None = None,
    target_lufs: float | None = None,
    tolerance_lu: float | None = None,
    max_true_peak_dbtp: float | None = None,
) -> str:
    """Measure loudness (LUFS) by named section of a file with ffmpeg, and flag a close that sits too far under the body.

    One ``ebur128`` run per section, plus the whole file. With ``close`` named, ``close_flag`` is
    ``{gap_lu, threshold}`` when the loudest other section is more than ``flag_lu`` LU above it.
    A section under 0.4 s cannot be measured (``None`` with a reason); one under 1 s is rough.
    Never calls Resolve.

    Args:
        path: Absolute path of an existing file.
        sections: List of ``{name, start_seconds, end_seconds}``; names are unique.
        close: Name of the section to compare with the rest (the closing line).
        flag_lu: Gap in LU above which the close is flagged.
        standard: Optional key from ``cutmaster_list_loudness_standards``.
        target_lufs: Optional custom target.
        tolerance_lu: Allowed deviation in LU.
        max_true_peak_dbtp: True-peak ceiling in dBTP.
    """
    return json.dumps(
        measure_sections(
            path,
            sections,
            close=close,
            flag_lu=flag_lu,
            standard=standard,
            target_lufs=target_lufs,
            tolerance_lu=tolerance_lu,
            max_true_peak_dbtp=max_true_peak_dbtp,
        )
    )


@mcp.tool
@safe_resolve_call(gate=False)
def cutmaster_measure_level_under_events(
    take_path: str,
    events: list[dict] | str,
    window_seconds: float = 0.1,
    flag_db: float = 6.0,
) -> str:
    """Measure the take's own level (RMS dB) under each placed sound effect, and flag a take that already carries the sound.

    For each event the take and the effect's stem are read over ``[at, at + window]`` as a mono
    mean of their channels with ffmpeg ``astats``. ``flag`` means the take is within ``flag_db``
    of the effect, so the take has its own version of the sound. Silence reads ``null`` and never
    flags. Never calls Resolve.

    Args:
        take_path: Absolute path of the take's audio.
        events: List of ``{name, at_seconds, stem_path?, signature?}``; ``signature`` is passed through.
        window_seconds: Length of the window read at each event.
        flag_db: How close to the effect the take has to be to flag.
    """
    return json.dumps(
        measure_level_under_events(
            take_path, events, window_seconds=window_seconds, flag_db=flag_db
        )
    )


@mcp.tool
@safe_resolve_call(gate=False)
def cutmaster_list_loudness_standards() -> str:
    """List the named loudness targets (LUFS, tolerance, true-peak ceiling) used by the loudness QC and delivery tools.

    Each entry has ``key``, ``name``, ``target_lufs``, ``tolerance_lu``, ``max_true_peak_dbtp``,
    ``gradeable`` (False for a dialogue-gated standard: no verdict can be given from a
    full-programme value), ``note``, ``resolve_mode`` (the matching
    ``cutmaster_get_normalize_audio_modes`` name) and ``resolve_sends_target`` (True when that
    mode takes ``target_loudness`` so the standard's ``target_lufs`` has to be passed). The
    numbers are upstream's; a custom target is always allowed.
    """
    return json.dumps({"standards": list_loudness_standards()})
