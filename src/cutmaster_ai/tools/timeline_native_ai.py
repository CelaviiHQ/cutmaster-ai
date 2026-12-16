"""Resolve-native timeline-level AI ops — auto-captions + scene-cut detection.

Studio-only. Each wrapper triggers a documented timeline method:

- ``CreateSubtitlesFromAudio({autoCaptionSettings})`` — non-blocking since 21.1.1;
  progress is read from ``Project.GetCreateSubtitlesFromAudioStatus()``.  A *string*
  return is Resolve's failure reason (an Extras pack missing, for example).
- ``DetectSceneCuts()`` — non-blocking since 21.1.1; progress is read from
  ``Project.GetDetectSceneCutsStatus()``.  **Destructive** — inserts scene cuts into
  the timeline; we snapshot the project first via ``snapshot_project``.

Neither call's return value means the work is done.  The tools wait on the status
getter (``wait_seconds``), hold the target timeline until the job ends, and count
subtitle tracks / timeline items only after the status is ``Complete``.

Caption settings constants are looked up at runtime from the live ``resolve``
handle (e.g. ``resolve.AUTO_CAPTION_ENGLISH``) so we don't hard-code the
numeric enum values — they can shift between Resolve builds. See
``api_verification.md``.
"""

import json

from .. import context
from ..config import mcp
from ..errors import (
    InvalidAddress,
    ResolveVersionTooOld,
    WriteNotApplied,
    api_has,
    safe_resolve_call,
)
from ..resolve import _boilerplate, _require_studio
from ..utils import jobwait
from .timeline_edit import archive_first
from .timeline_mgmt import _count_items

# Caption language friendly-name → Resolve constant suffix
_LANGUAGES: dict[str, str] = {
    "auto": "AUTO_CAPTION_AUTO",
    "danish": "AUTO_CAPTION_DANISH",
    "dutch": "AUTO_CAPTION_DUTCH",
    "english": "AUTO_CAPTION_ENGLISH",
    "french": "AUTO_CAPTION_FRENCH",
    "german": "AUTO_CAPTION_GERMAN",
    "italian": "AUTO_CAPTION_ITALIAN",
    "japanese": "AUTO_CAPTION_JAPANESE",
    "korean": "AUTO_CAPTION_KOREAN",
    "mandarin": "AUTO_CAPTION_MANDARIN_SIMPLIFIED",
    "mandarin-simplified": "AUTO_CAPTION_MANDARIN_SIMPLIFIED",
    "mandarin-traditional": "AUTO_CAPTION_MANDARIN_TRADITIONAL",
    "norwegian": "AUTO_CAPTION_NORWEGIAN",
    "portuguese": "AUTO_CAPTION_PORTUGUESE",
    "russian": "AUTO_CAPTION_RUSSIAN",
    "spanish": "AUTO_CAPTION_SPANISH",
    "swedish": "AUTO_CAPTION_SWEDISH",
    # 21.1 stub (names read at call time; absent on an older build)
    "finnish": "AUTO_CAPTION_FINNISH",
    "hindi": "AUTO_CAPTION_HINDI",
    "indonesian": "AUTO_CAPTION_INDONESIAN",
    "malay": "AUTO_CAPTION_MALAY",
    "polish": "AUTO_CAPTION_POLISH",
    "romanian": "AUTO_CAPTION_ROMANIAN",
    "turkish": "AUTO_CAPTION_TURKISH",
    "vietnamese": "AUTO_CAPTION_VIETNAMESE",
    "tamil": "AUTO_CAPTION_TAMIL",
    "thai": "AUTO_CAPTION_THAI",
}

#: Languages the 21.2.1 stub marks as extended: they need ``extendedLanguageSupport`` (and the
#: extended models from the Extras package).  The constants exist on 21.2.1.7 (measured).
_EXTENDED_LANGUAGES: dict[str, str] = {
    name.lower(): f"AUTO_CAPTION_{name}"
    for name in [
        "AFRIKAANS",
        "ARABIC",
        "ARMENIAN",
        "AZERBAIJANI",
        "BELARUSIAN",
        "BOSNIAN",
        "BULGARIAN",
        "CANTONESE",
        "CATALAN",
        "CROATIAN",
        "CZECH",
        "ESTONIAN",
        "GALICIAN",
        "GREEK",
        "HEBREW",
        "HUNGARIAN",
        "ICELANDIC",
        "KANNADA",
        "KAZAKH",
        "LATVIAN",
        "LITHUANIAN",
        "MACEDONIAN",
        "MAORI",
        "MARATHI",
        "MYANMAR",
        "NEPALI",
        "PERSIAN",
        "SERBIAN",
        "SLOVAK",
        "SLOVENIAN",
        "SWAHILI",
        "TAGALOG",
        "UKRAINIAN",
        "URDU",
        "WELSH",
    ]
}
_ALL_LANGUAGES = {**_LANGUAGES, **_EXTENDED_LANGUAGES}

_PRESETS: dict[str, str] = {
    "default": "AUTO_CAPTION_SUBTITLE_DEFAULT",
    "subtitle": "AUTO_CAPTION_SUBTITLE_DEFAULT",
    "teletext": "AUTO_CAPTION_TELETEXT",
    "netflix": "AUTO_CAPTION_NETFLIX",
}

_LINE_BREAKS: dict[str, str] = {
    "single": "AUTO_CAPTION_LINE_SINGLE",
    "double": "AUTO_CAPTION_LINE_DOUBLE",
}


def _available_languages(resolve) -> list[str]:
    """Friendly language names whose constant exists on the running build."""
    return sorted(k for k, v in _ALL_LANGUAGES.items() if getattr(resolve, v, None) is not None)


def _resolve_constant(resolve, suffix: str, label: str) -> float | int:
    """Look up a constant on the live resolve object; raise if missing.

    Constants register after a timeline has been fetched, and the test is
    ``is None``: a value of 0.0 is a real constant.
    """
    value = getattr(resolve, suffix, None)
    if value is None:
        raise ValueError(
            f"Resolve constant '{suffix}' (for {label}) is not exposed on this "
            "Resolve build — likely a version mismatch."
        )
    return value


def _caption_settings(
    resolve,
    form: str,
    lang_key: str,
    preset_key: str,
    break_key: str,
    gap_frames: int,
    chars_per_line: int,
    extended: bool,
) -> dict:
    """The ``autoCaptionSettings`` dict in one of two key forms.

    ``enum``: the ``SUBTITLE_*`` constants as keys (what the code has always sent;
    measured on 21.0).  ``string``: the keys the 21.2.1 stub types
    (``language``, ``captionPreset``, ``charsPerLine``, ``lineBreak``, ``gap``,
    ``extendedLanguageSupport``).  Measured on 21.2.1.7: both forms are parsed and
    validated the same way (a valid value starts the job, an out-of-range ``gap``,
    ``charsPerLine``, ``captionPreset``, ``lineBreak`` or ``language`` returns False
    in either form, an unknown key returns False), so the caller may pick either; this
    never retries with the other one.
    """
    lang = _resolve_constant(resolve, _ALL_LANGUAGES[lang_key], "language value")
    preset = _resolve_constant(resolve, _PRESETS[preset_key], "caption preset value")
    brk = _resolve_constant(resolve, _LINE_BREAKS[break_key], "line break value")
    if form == "string":
        settings: dict = {
            "language": lang,
            "captionPreset": preset,
            "lineBreak": brk,
            "gap": gap_frames,
        }
        if chars_per_line:
            settings["charsPerLine"] = chars_per_line
        if extended:
            settings["extendedLanguageSupport"] = True
        return settings
    if form != "enum":
        raise InvalidAddress("settings_form must be 'enum' or 'string'")
    if extended:
        raise InvalidAddress("extended_language_support needs settings_form='string'")
    settings = {
        _resolve_constant(resolve, "SUBTITLE_LANGUAGE", "language key"): lang,
        _resolve_constant(resolve, "SUBTITLE_CAPTION_PRESET", "caption preset key"): preset,
        _resolve_constant(resolve, "SUBTITLE_LINE_BREAK", "line break key"): brk,
        _resolve_constant(resolve, "SUBTITLE_GAP", "gap key"): gap_frames,
    }
    if chars_per_line:
        settings[_resolve_constant(resolve, "SUBTITLE_CHARS_PER_LINE", "chars-per-line key")] = (
            chars_per_line
        )
    return settings


def _job_summary(rec: dict) -> dict:
    return {
        "state": rec.get("state"),
        "status": rec.get("status"),
        "percent": rec.get("percent"),
        "error": rec.get("error"),
        "elapsed": round(float(rec.get("elapsed") or 0.0), 2),
        "timed_out": bool(rec.get("timed_out")),
        "note": rec.get("note"),
    }


def _missing_extras(resolve) -> list:
    """Extras packages that are not installed (best effort; shape is read defensively)."""
    if not api_has(resolve, "GetExtrasPackages"):
        return []
    try:
        packages = resolve.GetExtrasPackages() or []
    except Exception:
        return []
    out = []
    for pkg in packages:
        if isinstance(pkg, dict) and str(pkg.get("status", "")).lower() != "installed":
            out.append({"name": pkg.get("name") or pkg.get("id"), "status": pkg.get("status")})
    return out


@mcp.tool
@safe_resolve_call
def cutmaster_create_subtitles_from_audio(
    language: str = "auto",
    caption_preset: str = "default",
    chars_per_line: int = 0,
    line_break: str = "single",
    gap_frames: int = 0,
    wait_seconds: float = 120.0,
    extended_language_support: bool = False,
    settings_form: str = "enum",
    timeline: str = "",
) -> str:
    """Generate a subtitle track on a timeline via Resolve's AI.

    The call returns before captions exist (non-blocking since Resolve 21.1.1).  The
    tool polls ``GetCreateSubtitlesFromAudioStatus`` until the job is ``Complete``,
    ``Cancelled`` or ``Failed``, holds the target timeline until then, and counts
    subtitle tracks before and after: the count is the verdict, since an accepted
    job can still add nothing.  A call that outlives ``wait_seconds`` returns
    ``complete: false`` and the job keeps running (nothing is cancelled).  A subtitle
    track must be styled once in the UI before text applies.  A timeline with no audio
    clips is refused (Resolve returns False for it).  The first call after Resolve
    starts can return ``None`` and start nothing; the tool reports that as not started.

    Args:
        language: ``auto`` (Resolve detects), or one of: ``english`` /
            ``spanish`` / ``french`` / ``german`` / ``italian`` /
            ``portuguese`` / ``japanese`` / ``korean`` /
            ``mandarin`` (simplified) / ``mandarin-traditional`` /
            ``russian`` / ``dutch`` / ``danish`` / ``swedish`` /
            ``norwegian``, and from 21.1 ``finnish`` / ``hindi`` /
            ``indonesian`` / ``malay`` / ``polish`` / ``romanian`` /
            ``turkish`` / ``vietnamese`` / ``tamil`` / ``thai``.  The 35 extended
            languages (``arabic``, ``czech``, ``greek``, ``hebrew``, ``hungarian``,
            ``ukrainian``, ``welsh``, ...; see ``_EXTENDED_LANGUAGES``) switch on
            ``extended_language_support`` and ``settings_form='string'`` by themselves and
            fail when the extended models (Extras package) are not installed.
        caption_preset: ``default`` (Subtitle Default) / ``teletext`` /
            ``netflix``. Netflix forces 16 chars-per-line if you don't
            override; default is 42.
        chars_per_line: 1–60. ``0`` = use Resolve's default for the
            chosen preset.
        line_break: ``single`` (one line per caption) or ``double``.
        gap_frames: 0–10. ``0`` = no gap between cues.
        wait_seconds: How long to wait for the job (0 returns the first status at once).
        extended_language_support: Enable extended languages (21.1.2+; fails when the
            extended models are not installed). Needs ``settings_form='string'``.
        settings_form: ``enum`` (SUBTITLE_* constants as keys, the form measured on
            21.0) or ``string`` (the string keys the 21.2.1 stub documents). Both are
            accepted on 21.2.1.7.
        timeline: Timeline name or unique id; empty = the current timeline.

    Studio only.
    """
    _require_studio("CreateSubtitlesFromAudio")
    lang_key = language.strip().lower()
    preset_key = caption_preset.strip().lower()
    break_key = line_break.strip().lower()
    if preset_key not in _PRESETS:
        raise ValueError(f"Invalid caption_preset '{caption_preset}'. Allowed: {sorted(_PRESETS)}.")
    if break_key not in _LINE_BREAKS:
        raise ValueError(f"Invalid line_break '{line_break}'. Allowed: single / double.")
    if not (0 <= gap_frames <= 10):
        raise ValueError("gap_frames must be 0..10.")
    if chars_per_line and not (1 <= chars_per_line <= 60):
        raise ValueError("chars_per_line must be 0 (default) or 1..60.")
    if wait_seconds < 0:
        raise ValueError("wait_seconds must be 0 or more.")

    if lang_key not in _ALL_LANGUAGES:
        raise ValueError(f"Invalid language '{language}'. Allowed: {sorted(_ALL_LANGUAGES)}.")
    resolve, project, _ = _boilerplate()
    if getattr(resolve, _ALL_LANGUAGES[lang_key], None) is None:
        raise ResolveVersionTooOld(
            f"language '{language}' needs Resolve >= 21.1 ({_ALL_LANGUAGES[lang_key]} is not "
            f"exposed on this build). This build has: {_available_languages(resolve)}.",
            floor="21.1",
        )
    if lang_key in _EXTENDED_LANGUAGES:
        # extended languages need the string-key form with extendedLanguageSupport on
        extended_language_support, settings_form = True, "string"
    with context.restoring_timeline(project, timeline or None) as tl:
        if tl is None:
            return "No current timeline."
        if _count_items(tl, ("audio",)) == 0:
            raise InvalidAddress(
                f"timeline {tl.GetName()!r} has no audio clips to caption: Resolve answers "
                "CreateSubtitlesFromAudio with False when there is nothing to transcribe "
                "(measured on 21.2.1.7)"
            )
        settings = _caption_settings(
            resolve,
            settings_form,
            lang_key,
            preset_key,
            break_key,
            gap_frames,
            chars_per_line,
            extended_language_support,
        )
        tracks_before = int(tl.GetTrackCount("subtitle") or 0)
        rec = jobwait.run_and_wait(
            lambda: tl.CreateSubtitlesFromAudio(settings),
            "subtitles",
            timeout=float(wait_seconds),
            project=project,
        )
        tracks_after = int(tl.GetTrackCount("subtitle") or 0)
        timeline_name = tl.GetName()
    job = _job_summary(rec)
    if rec["state"] == "not-started":
        extras = _missing_extras(resolve)
        raise WriteNotApplied(
            f"Resolve did not start the caption job: {rec.get('error') or rec.get('note')}"
            + (f". Extras packages not installed: {extras}" if extras else "")
        )
    if rec["state"] in ("failed", "cancelled"):
        extras = _missing_extras(resolve)
        raise WriteNotApplied(
            f"the caption job {rec['state']}: {rec.get('error') or rec.get('status')}"
            + (f". Extras packages not installed: {extras}" if extras else "")
        )
    complete = rec["state"] in ("complete", "blocking-build")
    return json.dumps(
        {
            "timeline": timeline_name,
            "language": lang_key,
            "preset": preset_key,
            "settings_form": settings_form,
            "job": job,
            "complete": complete,
            "subtitle_tracks_before": tracks_before,
            "subtitle_tracks_after": tracks_after,
            "created": complete and tracks_after > tracks_before,
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_detect_scene_cuts(
    timeline_name: str = "",
    wait_seconds: float = 120.0,
    timeline: str = "",
    archive: bool = False,
) -> str:
    """Run Resolve's AI scene-cut detector on a timeline.

    Args:
        timeline_name: Deprecated alias of ``timeline``.
        wait_seconds: How long to wait for the job (0 returns the first status at once).
        timeline: Timeline name or unique id to operate on. Empty = current timeline.
        archive: Duplicate the timeline into the Archive bin (``<name>_archived_vNN``) first.

    **Destructive** — inserts cuts directly into the timeline. The call returns
    before the work is done (non-blocking since Resolve 21.1.1): the tool polls
    ``GetDetectSceneCutsStatus`` until the job ends, holds the timeline until then,
    restores the caller's timeline, and reports the item-count delta counted after
    ``Complete``.  A call that outlives ``wait_seconds`` returns ``complete: false``
    and the job keeps running.  The wrapper snapshots the project first via
    ``snapshot_project(... label="pre_detect_scene_cuts")``. Studio only.
    """
    from ..cutmaster.core.snapshot import snapshot_project  # local import

    _require_studio("DetectSceneCuts")
    if wait_seconds < 0:
        raise ValueError("wait_seconds must be 0 or more.")
    resolve, project, mp = _boilerplate()
    target = timeline or timeline_name or None

    with context.restoring_timeline(project, target) as tl:
        if tl is None:
            return "No current timeline."
        archived = archive_first(project, mp, tl, "detect_scene_cuts") if archive else None
        snap = snapshot_project(resolve, project, label="pre_detect_scene_cuts")
        items_before = _count_items(tl, ("video",))
        rec = jobwait.run_and_wait(
            lambda: tl.DetectSceneCuts(),
            "scene_cuts",
            timeout=float(wait_seconds),
            project=project,
        )
        items_after = _count_items(tl, ("video",))
        name = tl.GetName()
    if rec["state"] in ("not-started", "failed", "cancelled"):
        raise WriteNotApplied(
            f"scene-cut detection on '{name}' did not run to completion "
            f"({rec['state']}: {rec.get('error') or rec.get('note') or rec.get('status')})"
        )
    complete = rec["state"] in ("complete", "blocking-build")
    out = {
        "timeline": name,
        "job": _job_summary(rec),
        "complete": complete,
        "items_before": items_before,
        "items_after": items_after if complete else None,
        "cuts_added": (items_after - items_before) if complete else None,
        "snapshot": snap.get("path"),
    }
    if archived:
        out["archive"] = archived
    return json.dumps(out, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_get_timeline_ai_job_status(job: str) -> str:
    """Read the status of the last subtitle or scene-cut job without starting one (21.1.1+).

    Use it when ``cutmaster_create_subtitles_from_audio`` or ``cutmaster_detect_scene_cuts``
    returned ``complete: false`` and the job kept running.  ``status`` is Resolve's own
    dict untouched (``JobStatus``, ``CompletionPercentage``, ``Error`` ...); ``terminal``
    is true once the job is Complete, Cancelled or Failed.

    Args:
        job: 'subtitles' or 'scene_cuts'.
    """
    if job not in ("subtitles", "scene_cuts"):
        raise InvalidAddress("job must be 'subtitles' or 'scene_cuts'")
    _, project, _ = _boilerplate()
    rec = jobwait.poll_once(job, project=project)
    if rec["state"] == "blocking-build":
        raise ResolveVersionTooOld(f"needs Resolve >= 21.1.1: {rec.get('note')}", floor="21.1.1")
    terminal = rec["state"] in ("complete", "failed", "cancelled")
    return json.dumps(
        {
            "job": job,
            "status": rec["raw"],
            "state": rec["state"],
            "terminal": terminal,
            "error": rec.get("error"),
        },
        indent=2,
    )
