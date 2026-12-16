"""Named delivery targets: what to render, how to pin it, and how to check the file (L1-W-006 to W-009).

A target is a named render intent (``prores_422_hq``, ``h264_1080_web``, ``vertical_1080x1920``)
resolved against what this Resolve build can render.  The table holds format and codec
candidates, size, audio, a QC spec and the *name* of a loudness standard; the loudness numbers
live in ``tools/audio_qc.LOUDNESS_STANDARDS`` (L6) and are never repeated here.

The format/codec matrix differs per build (20 formats and 271 pairs on 19.1.3.7, 23 and 326 on
21.0.4.5) and a pair the matrix lists is proved only by ``SetCurrentRenderFormatAndCodec``
returning True and reading back, so ``available`` here is a first filter, not a promise.

``check_deliverable`` is a Python re-implementation of the pure comparison in upstream
``resolve-advanced/server/deliverable-qc.mjs`` (per-field pass/fail over an ffprobe object).
Portions follow samuelgursky/davinci-resolve-mcp, MIT licence, Copyright (c) samuelgursky and
contributors.
"""

from __future__ import annotations

import difflib
import fnmatch
import json
import os
import re
from typing import Any

from ..config import mcp
from ..errors import (
    AddressNotFound,
    InvalidAddress,
    ResolveError,
    safe_resolve_call,
)
from ..resolve import _boilerplate
from ..utils import proc as _proc
from . import delivery as _delivery

# ---------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------


def _target(
    key: str,
    label: str,
    fmt: str,
    codecs: list[str],
    *,
    size: tuple[int, int] | None = None,
    audio: str | None = None,
    quality: int | None = None,
    video_codec: str = "",
    audio_probe: str = "",
    loudness: str | None = None,
    sequence: bool = False,
    note: str = "",
) -> dict:
    video: dict[str, Any] = {}
    if video_codec:
        video["codec"] = video_codec
    if size:
        video["width"], video["height"] = size
    qc: dict[str, Any] = {"container": fmt, "video": video}
    if audio_probe:
        qc["audio"] = {"codec": audio_probe}
    return {
        "key": key,
        "label": label,
        "format_id": fmt,
        "codecs": codecs,
        "size": size,
        "audio_codec": audio,
        "export_audio": not sequence,
        "video_quality": quality,
        "qc": qc,
        "loudness_standard": loudness,
        "sequence": sequence,
        "note": note,
    }


def _prores(key: str, label: str, ids: list[str], descr: str) -> dict:
    return _target(
        key,
        label,
        "mov",
        [*ids, descr, f"Apple {descr}"],
        audio="lpcm",
        video_codec="prores",
        audio_probe="pcm_*",
    )


def _dnxhr(key: str, label: str, cid: str | list[str], descr: str) -> dict:
    ids = [cid] if isinstance(cid, str) else cid
    return _target(
        key,
        label,
        "mxf",
        [*ids, descr, f"Avid {descr}"],
        audio="lpcm",
        video_codec="dnxhd",
        audio_probe="pcm_*",
    )


def _web(key: str, label: str, ids: list[str], probe: str, size, note: str = ""):
    return _target(
        key,
        label,
        "mp4",
        ids,
        size=size,
        audio="aac",
        video_codec=probe,
        audio_probe="aac",
        loudness="web",
        note=note,
    )


TARGETS: dict[str, dict] = {
    t["key"]: t
    for t in (
        _prores(
            "prores_422_proxy",
            "ProRes 422 Proxy",
            ["ProRes422P", "ProRes422Proxy"],
            "ProRes 422 Proxy",
        ),
        _prores("prores_422_lt", "ProRes 422 LT", ["ProRes422LT"], "ProRes 422 LT"),
        _prores("prores_422", "ProRes 422", ["ProRes422"], "ProRes 422"),
        _prores("prores_422_hq", "ProRes 422 HQ", ["ProRes422HQ"], "ProRes 422 HQ"),
        _prores("prores_4444", "ProRes 4444", ["ProRes4444"], "ProRes 4444"),
        _prores("prores_4444_xq", "ProRes 4444 XQ", ["ProRes4444XQ"], "ProRes 4444 XQ"),
        _dnxhr("dnxhr_lb", "DNxHR LB", "DNxHRLB", "DNxHR LB"),
        _dnxhr("dnxhr_sq", "DNxHR SQ", "DNxHRSQ", "DNxHR SQ"),
        _dnxhr("dnxhr_hq", "DNxHR HQ", "DNxHRHQ", "DNxHR HQ"),
        # 21.2.1.7 offers HQX and 444 only with a bit depth in the id (DNxHRHQX_10/_12, DNxHR444_10/_12).
        _dnxhr("dnxhr_hqx", "DNxHR HQX", ["DNxHRHQX_10", "DNxHRHQX_12", "DNxHRHQX"], "DNxHR HQX"),
        _dnxhr("dnxhr_444", "DNxHR 444", ["DNxHR444_10", "DNxHR444_12", "DNxHR444"], "DNxHR 444"),
        _target(
            "dnxhd_1080p_220",
            "DNxHD 1080p 220",
            "mxf",
            ["DNxHD1080p220", "DNxHD 1080p 220", "Avid DNxHD 1080p 220"],
            size=(1920, 1080),
            audio="lpcm",
            video_codec="dnxhd",
            audio_probe="pcm_*",
            note="The 'dnxhd' shorthand of cutmaster_quick_deliver is DNxHD 1080p 145; this is 220.",
        ),
        _web("h264_720_web", "H.264 720p web", ["H264", "H.264"], "h264", (1280, 720)),
        _web("h264_1080_web", "H.264 1080p web", ["H264", "H.264"], "h264", (1920, 1080)),
        _web("h264_2160_web", "H.264 2160p web", ["H264", "H.264"], "h264", (3840, 2160)),
        _web("h265_1080", "H.265 1080p", ["H265", "H.265"], "hevc", (1920, 1080)),
        _web("h265_2160", "H.265 2160p", ["H265", "H.265"], "hevc", (3840, 2160)),
        _web(
            "vertical_1080x1920",
            "Vertical 1080x1920",
            ["H264", "H.264"],
            "h264",
            (1080, 1920),
            "Render a timeline made for 9:16; this pins the raster, it does not reframe.",
        ),
        _web(
            "square_1080",
            "Square 1080x1080",
            ["H264", "H.264"],
            "h264",
            (1080, 1080),
            "Render a timeline made for 1:1; this pins the raster, it does not reframe.",
        ),
        _target(
            "dpx_sequence",
            "DPX sequence",
            "dpx",
            ["RGB10", "RGB10Bit"],
            video_codec="dpx",
            sequence=True,
        ),
        _target(
            "exr_sequence",
            "EXR sequence",
            "exr",
            ["RGBHalf", "RGB half"],
            video_codec="exr",
            sequence=True,
        ),
        _target(
            "tiff_sequence",
            "TIFF sequence",
            "tif",
            ["RGB16", "RGB 16 bit"],
            video_codec="tiff",
            sequence=True,
        ),
        _target(
            "png_sequence",
            "PNG sequence",
            "png",
            ["RGB8", "RGB 8 bit"],
            video_codec="png",
            sequence=True,
            note="Not every Resolve build has a PNG render format; see 'available'.",
        ),
    )
}

#: Platform names and the shorthands of ``constants.RENDER_PRESETS`` mapped to target keys.
ALIASES: dict[str, str] = {
    "youtube": "h264_1080_web",
    "vimeo": "h264_1080_web",
    "web": "h264_1080_web",
    "tiktok": "vertical_1080x1920",
    "reels": "vertical_1080x1920",
    "instagram_reels": "vertical_1080x1920",
    "instagram_story": "vertical_1080x1920",
    "instagram_feed": "square_1080",
    "instagram_square": "square_1080",
    "master": "prores_422_hq",
    "vfx": "exr_sequence",
    "avid": "dnxhr_hq",
    "h264": "h264_1080_web",
    "h265": "h265_1080",
    "prores422": "prores_422",
    "prores422hq": "prores_422_hq",
    "prores4444": "prores_4444",
    "proxylt": "prores_422_proxy",
    "dnxhd": "dnxhd_1080p_220",
    "dnxhr": "dnxhr_hq",
    "tiff": "tiff_sequence",
    "dpx": "dpx_sequence",
    "exr": "exr_sequence",
}


def _norm(name: str) -> str:
    return re.sub(r"[\s-]+", "_", str(name).strip().lower())


def find_target(name: str) -> dict:
    """The target for a key, alias or shorthand; unknown names raise listing the nearest."""
    if not isinstance(name, str) or not name.strip():
        raise InvalidAddress("a delivery target name is required.")
    key = _norm(name)
    key = ALIASES.get(key, key)
    if key in TARGETS:
        return TARGETS[key]
    near = difflib.get_close_matches(key, [*TARGETS, *ALIASES], n=5, cutoff=0.5)
    raise AddressNotFound(
        f"unknown delivery target {name!r}."
        + (f" Nearest: {', '.join(near)}." if near else "")
        + " cutmaster_list_delivery_targets lists them all.",
        unresolved=[name],
    )


# ---------------------------------------------------------------------------
# Matching against what this build renders
# ---------------------------------------------------------------------------


def _match_codec(codecs: dict, candidates: list[str]) -> str | None:
    """The first candidate (ids before descriptions) this format offers, as its codec id.

    Descriptions drift between builds (every DNx description gained "Avid "), so a description
    matches exactly or as the tail of the build's longer one.
    """
    for cand in candidates:
        low = cand.lower()
        for desc, cid in codecs.items():
            d, i = str(desc).lower(), str(cid).lower()
            if low in (d, i) or d.endswith(" " + low):
                return str(cid)
    return None


def _match_format(formats: dict, fmt: str) -> str | None:
    for display, fid in formats.items():
        if fmt.lower() in (str(fid).lower(), str(display).lower()):
            return str(fid)
    return None


def _live_matrix() -> tuple[dict | None, Any, str | None]:
    """``(formats, project, reason)``: this build's ``GetRenderFormats()`` or why it is unknown."""
    try:
        _, project, _ = _boilerplate()
    except ResolveError as exc:
        return None, None, f"Resolve is not reachable ({exc}); availability is not checked"
    formats = project.GetRenderFormats()
    if not isinstance(formats, dict):
        return None, project, "GetRenderFormats() returned nothing; availability is not checked"
    return formats, project, None


def availability(target: dict, formats: dict | None, project) -> dict:
    """``{available, format_id, codec_id, reason}`` for one target against the live matrix."""
    if formats is None:
        return {
            "available": None,
            "format_id": target["format_id"],
            "codec_id": target["codecs"][0],
            "reason": None,
        }
    fmt = _match_format(formats, target["format_id"])
    if fmt is None:
        return {
            "available": False,
            "format_id": target["format_id"],
            "codec_id": None,
            "reason": f"this build has no render format {target['format_id']!r}",
        }
    codecs = project.GetRenderCodecs(fmt) or {}
    codec = _match_codec(codecs, target["codecs"])
    if codec is None:
        offered = sorted({str(v) for v in codecs.values()})
        return {
            "available": False,
            "format_id": fmt,
            "codec_id": None,
            "reason": f"format {fmt!r} offers no codec matching {target['codecs'][:3]}; it offers: "
            f"{', '.join(offered) or 'none'}",
        }
    return {"available": True, "format_id": fmt, "codec_id": codec, "reason": None}


def _settings_of(target: dict) -> dict:
    settings: dict[str, Any] = {"ExportVideo": True, "ExportAudio": target["export_audio"]}
    if target["size"]:
        settings["FormatWidth"], settings["FormatHeight"] = target["size"]
    if target["audio_codec"]:
        settings["AudioCodec"] = target["audio_codec"]
    if target["video_quality"] is not None:
        settings["VideoQuality"] = target["video_quality"]
    return settings


def _aliases_of(key: str) -> list[str]:
    return sorted(a for a, k in ALIASES.items() if k == key)


def _public(target: dict) -> dict:
    return {
        "key": target["key"],
        "label": target["label"],
        "format_id": target["format_id"],
        "codec_candidates": target["codecs"],
        "size": list(target["size"]) if target["size"] else None,
        "audio_codec": target["audio_codec"],
        "sequence": target["sequence"],
        "loudness_standard": target["loudness_standard"],
        "aliases": _aliases_of(target["key"]),
        "note": target["note"],
    }


@mcp.tool
@safe_resolve_call
def cutmaster_list_delivery_targets(resolve_live: bool = True) -> str:
    """List the named delivery targets (ProRes, DNxHR, H.264/H.265 web, vertical, square, sequences).

    Each target names a format, codec candidates, raster, audio, a QC spec and a loudness
    standard. With ``resolve_live`` the build's own format and codec lists are consulted and each
    target is marked ``available`` (true, false with a reason, or null when Resolve is not
    reachable). The matrix is a first filter: a pair is proved only when it is set. Platform
    names (youtube, tiktok, master, vfx, avid ...) and the quick_deliver shorthands are aliases.

    Args:
        resolve_live: Check each target against this build's formats and codecs.
    """
    formats, project, reason = _live_matrix() if resolve_live else (None, None, None)
    rows = []
    for target in TARGETS.values():
        row = _public(target)
        if resolve_live:
            row.update(availability(target, formats, project))
        rows.append(row)
    out: dict[str, Any] = {"targets": rows, "count": len(rows)}
    if reason:
        out["live_note"] = reason
    unavailable = [r["key"] for r in rows if r.get("available") is False]
    if unavailable:
        out["unavailable"] = unavailable
    return json.dumps(out, indent=2)


def _resolve_target(name: str, resolve_live: bool) -> dict:
    target = find_target(name)
    formats, project, reason = _live_matrix() if resolve_live else (None, None, None)
    avail = availability(target, formats, project)
    out = {
        **_public(target),
        "settings": _settings_of(target),
        "qc_spec": target["qc"],
        **avail,
    }
    if reason:
        out["live_note"] = reason
    if avail["available"] is False:
        out["why_unavailable"] = avail["reason"]
    return out


@mcp.tool
@safe_resolve_call
def cutmaster_resolve_delivery_target(name: str, resolve_live: bool = True) -> str:
    """Turn a delivery target name or alias into concrete render settings and a QC spec.

    Returns ``{format_id, codec_id, settings, qc_spec, loudness_standard, available}`` ready for
    cutmaster_prepare_render_job or an entry of cutmaster_deliver_outputs. An unknown name lists
    the nearest ones; a target this build cannot render says why.

    Args:
        name: Target key, platform alias (youtube, tiktok, master ...) or quick_deliver shorthand.
        resolve_live: Pick the codec this build actually offers.
    """
    return json.dumps(_resolve_target(name, resolve_live), indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_prepare_delivery_job(
    target: str,
    timeline: str = "",
    output_dir: str = "",
    custom_name: str = "",
) -> str:
    """Resolve a delivery target, pin it, queue one job and return it with its QC spec (not started).

    Refuses to queue when Resolve rejects the format and codec, and lists the codecs this machine
    does offer. Start it with cutmaster_start_render, wait with cutmaster_wait_for_render, then
    check the file with cutmaster_verify_deliverable.

    Args:
        target: Target key, platform alias or shorthand (cutmaster_list_delivery_targets).
        timeline: Timeline name or unique id (default the current one).
        output_dir: Output folder (default ~/Documents/resolve-exports).
        custom_name: File name without extension (default the timeline name).
    """
    resolved = _resolve_target(target, True)
    if resolved["available"] is False:
        raise ResolveError(
            f"target {resolved['key']!r} is not available on this build: {resolved['reason']}.",
            code="TARGET_UNAVAILABLE",
            category="refused",
            remediation="cutmaster_list_delivery_targets shows what this build can render.",
        )
    resolve, project, _ = _boilerplate()
    _delivery._refuse_if_rendering(project)
    job = _delivery._prepare_job(
        resolve,
        project,
        output_dir=output_dir,
        filename=custom_name,
        timeline=timeline or None,
        format_name=resolved["format_id"],
        codec=resolved["codec_id"] or resolved["codec_candidates"][0],
        settings=resolved["settings"],
    )
    job.update(
        target=resolved["key"],
        qc_spec=resolved["qc_spec"],
        loudness_standard=resolved["loudness_standard"],
        next=[
            "cutmaster_start_render",
            "cutmaster_wait_for_render",
            "cutmaster_verify_deliverable",
        ],
    )
    return json.dumps(job, indent=2, default=str)


# ---------------------------------------------------------------------------
# QC of a finished file
# ---------------------------------------------------------------------------

_PROBE_ENTRIES = (
    "format=duration,size,format_name:"
    "stream=index,codec_type,codec_name,width,height,r_frame_rate,pix_fmt,channels,sample_rate"
)


def _fps(text: Any) -> float | None:
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*", str(text or ""))
    if m and float(m.group(2)):
        return float(m.group(1)) / float(m.group(2))
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def probe_media(path: str) -> dict:
    """ffprobe ``path`` into ``{video, audio: [...], format: {container, duration, size}}``."""
    exe = _proc.which_tool("ffprobe")
    if not exe:
        raise ResolveError(
            "ffprobe was not found, so nothing in the file can be checked.",
            code="FFPROBE_MISSING",
            category="not_applied",
            remediation="Install ffmpeg (for example `brew install ffmpeg`).",
        )
    res = _proc.safe_run(
        [exe, "-v", "error", "-show_entries", _PROBE_ENTRIES, "-of", "json", path], timeout=60
    )
    if not res.ok:
        raise ResolveError(
            f"ffprobe cannot read {path!r} (truncated or not media): "
            f"{(res.stderr or res.error or '').strip()[-300:]}",
            code="PROBE_FAILED",
            category="not_applied",
        )
    try:
        data = json.loads(res.stdout or "{}")
    except ValueError:
        raise ResolveError("ffprobe printed no JSON", code="PROBE_FAILED") from None
    streams = data.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    fmt = data.get("format") or {}
    try:
        duration = float(fmt.get("duration"))
    except (TypeError, ValueError):
        duration = None
    return {
        "video": None
        if video is None
        else {
            "codec": video.get("codec_name"),
            "width": video.get("width"),
            "height": video.get("height"),
            "fps": _fps(video.get("r_frame_rate")),
            "pixFmt": video.get("pix_fmt"),
        },
        "audio": [
            {
                "codec": a.get("codec_name"),
                "channels": a.get("channels"),
                "sampleRate": int(a["sample_rate"])
                if str(a.get("sample_rate", "")).isdigit()
                else None,
            }
            for a in audio
        ],
        "format": {
            "container": os.path.splitext(path)[1].lstrip(".").lower(),
            "duration": duration,
            "size": int(fmt["size"]) if str(fmt.get("size", "")).isdigit() else None,
        },
    }


def _same(expected: Any, actual: Any) -> bool:
    if actual is None:
        return False
    if isinstance(expected, str) and isinstance(actual, str):
        return fnmatch.fnmatchcase(actual.lower(), expected.lower())
    try:
        return float(expected) == float(actual)
    except (TypeError, ValueError):
        return str(expected).lower() == str(actual).lower()


def check_deliverable(probe: dict, spec: dict, filename: str | None = None, fps_tol: float = 0.01):
    """Per-field pass/fail of a probe against a spec; only what the spec names is asserted.

    Spec: ``{video: {codec, width, height, fps, pixFmt}, audio: {codec, channels, sampleRate,
    streams}, container, durationSeconds, durationTolSeconds, filenameRegex}``.  String values
    are matched case-insensitively with ``*`` wildcards (``pcm_*``).  A field that cannot be read
    fails with ``actual: None``; nothing is filled in.
    """
    fields: list[dict] = []

    def add(field, expected, actual, passed, note=""):
        row = {"field": field, "expected": expected, "actual": actual, "pass": passed}
        if note:
            row["note"] = note
        fields.append(row)

    video = probe.get("video") or {}
    for key, want in (spec.get("video") or {}).items():
        got = video.get(key)
        if key == "fps":
            add("video.fps", want, got, got is not None and abs(float(want) - got) <= fps_tol)
        else:
            add(f"video.{key}", want, got, _same(want, got))
    audio = probe.get("audio") or []
    first = audio[0] if audio else {}
    aspec = spec.get("audio") or {}
    if "streams" in aspec:
        add("audio.streams", aspec["streams"], len(audio), int(aspec["streams"]) == len(audio))
    for key in ("codec", "channels", "sampleRate"):
        if key in aspec:
            got = first.get(key)
            if key == "channels":
                got = sum(a.get("channels") or 0 for a in audio) if audio else None
            add(f"audio.{key}", aspec[key], got, _same(aspec[key], got))
    fmt = probe.get("format") or {}
    if spec.get("container") is not None:
        add(
            "container",
            spec["container"],
            fmt.get("container"),
            _same(spec["container"], fmt.get("container")),
        )
    if spec.get("durationSeconds") is not None:
        tol = float(spec.get("durationTolSeconds", 0.5))
        got = fmt.get("duration")
        add(
            "duration",
            f"{spec['durationSeconds']}s +/-{tol}",
            got,
            got is not None and abs(float(spec["durationSeconds"]) - got) <= tol,
        )
    if spec.get("filenameRegex") is not None and filename is not None:
        try:
            ok = re.search(spec["filenameRegex"], filename) is not None
            add("filename", spec["filenameRegex"], filename, ok)
        except re.error:
            add("filename", spec["filenameRegex"], filename, False, "invalid regex")
    failed = [f["field"] for f in fields if f["pass"] is False]
    return {"pass": not failed, "field_count": len(fields), "failed": failed, "fields": fields}


def _merge_spec(base: dict, extra: dict) -> dict:
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in base.items()}
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update(v)
        else:
            out[k] = v
    return out


@mcp.tool
@safe_resolve_call
def cutmaster_verify_deliverable(
    path: str,
    target: str = "",
    spec: dict | str | None = None,
    check_loudness: bool | None = None,
) -> str:
    """Check a finished file against a delivery target or an explicit spec, field by field (report only).

    ffprobe reads container, video codec, raster, frame rate, audio codec, channels, sample rate and
    duration; only the fields the spec names are asserted (Resolve has no bitrate key). Loudness is
    measured by cutmaster_measure_loudness's engine with the target's standard and added
    (integrated LUFS, true peak, within tolerance; a dialogue-gated standard is measured but not
    graded). Never clears a deliverable: ``gate`` is ``review``. A field that cannot be read fails
    with ``actual: null``. Single files only: use cutmaster_verify_render_output for a sequence.

    Args:
        path: The rendered file.
        target: A delivery target key or alias (cutmaster_list_delivery_targets).
        spec: Extra or overriding fields: {video:{codec,width,height,fps}, audio:{codec,channels,
            sampleRate}, container, durationSeconds, durationTolSeconds, filenameRegex}.
        check_loudness: Measure loudness (default: when the target carries a loudness standard).
    """
    if not isinstance(path, str) or not os.path.isabs(path):
        raise InvalidAddress("path must be an absolute file path.")
    if os.path.isdir(path):
        raise InvalidAddress(
            "an image sequence or folder cannot be checked as one file; use cutmaster_verify_render_output."
        )
    if not os.path.isfile(path):
        raise AddressNotFound(f"no file at {path!r}.", unresolved=[path])
    if isinstance(spec, str) and spec.strip():
        try:
            spec = json.loads(spec)
        except json.JSONDecodeError as exc:
            raise InvalidAddress(f"spec is not valid JSON ({exc}).") from None
    if spec is not None and not isinstance(spec, dict):
        raise InvalidAddress("spec must be an object.")
    found = find_target(target) if target else None
    if found and found["sequence"]:
        raise InvalidAddress(
            f"{found['key']} renders an image sequence; use cutmaster_verify_render_output."
        )
    effective = _merge_spec(found["qc"] if found else {}, spec or {})
    if not effective and not (found and found["loudness_standard"]):
        raise InvalidAddress("give a target or a spec naming at least one field to check.")
    probe = probe_media(path)
    result = check_deliverable(probe, effective, os.path.basename(path))
    result.update(file=path, target=found["key"] if found else None, probe=probe)
    standard = found["loudness_standard"] if found else None
    want_loudness = standard is not None if check_loudness is None else bool(check_loudness)
    if want_loudness:
        measured, problems, warnings = _delivery._measure_loudness(path, standard or "", None)
        result["loudness"] = measured
        if warnings:
            result["warnings"] = warnings
        if measured:
            graded = measured.get("within_tolerance")
            result["fields"].append(
                {
                    "field": "loudness",
                    "expected": standard,
                    "actual": {
                        "integrated_lufs": measured.get("integrated_lufs"),
                        "true_peak_dbtp": measured.get("true_peak_dbtp"),
                        "within_tolerance": graded,
                    },
                    "pass": None if graded is None else bool(graded) and not problems,
                    **({"note": "not gradeable: measured only"} if graded is None else {}),
                }
            )
            if problems:
                result["failed"].append("loudness")
                result["pass"] = False
    result["field_count"] = len(result["fields"])
    result["gate"] = "review"
    result["note"] = "measurement only; a person signs off a deliverable"
    return json.dumps(result, indent=2, default=str)
