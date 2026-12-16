"""Resolve-native media-pool transcription (Studio).

Distinct from ``cutmaster_transcribe_timeline`` in
``intelligence/transcription.py``:

- This module triggers Resolve's **own** transcription engine on a media-pool
  clip (or an entire folder), embedding the transcript into the clip's
  metadata where Resolve uses it for smart bins, captions-from-audio, and
  the inspector's transcript pane.
- ``cutmaster_transcribe_timeline`` extracts timeline audio to a WAV and
  ships it out to Deepgram or Gemini, returning a transcript *file* on disk.

Both are useful; agents pick the right one for the consumer.

API surface (Blackmagic 21.2.1 README and stub):

- ``MediaPoolItem.TranscribeAudio(useSpeakerDetection=None, transcribeAsNestedClip=False)``
- ``Folder.TranscribeAudio(useSpeakerDetection=None, transcribeAsNestedClip=False)``
- ``MediaPoolItem.ClearTranscription(clearNestedClipTranscription=False)``
- ``Folder.ClearTranscription()`` (no arguments)
- ``Project.GetTranscribeAudioStatus()`` (21.1.1+)

Since 21.1.1 ``TranscribeAudio`` returns when the job is *queued*; completion is
read from the project-wide status, then confirmed per clip (``Transcription
Status`` property and, where the build has it, ``GetTranscription()``).  There
is no ``language`` argument: a string passed there is coerced into the
speaker-detection flag; the language comes from the project's Speech
Recognition setting.  Transcription with the extended language models needs an
Extras download; Resolve falls back to its built-in models when it is missing.
"""

import json
import re

from .. import addressing, compat
from ..config import mcp
from ..errors import (
    ConfirmationRequired,
    InvalidAddress,
    ResolveVersionTooOld,
    WriteNotApplied,
    api_has,
    safe_resolve_call,
)
from ..readback import ai_result
from ..resolve import _boilerplate, _require_studio, build_at_least, is_studio, resolve_build
from ..safety.destructive import register_destructive
from .media_pool import _resolve_bin, _resolve_clip, read_status_job, run_status_job

register_destructive("clear_folder_transcription", rating="medium")

#: Lowest build that takes each ``TranscribeAudio`` / ``ClearTranscription`` argument.
_SPEAKER_DETECTION_FLOOR = "21.0"
_NESTED_CLIP_FLOOR = "21.1"


def _gate(argument: str, value, floor: str) -> None:
    """Refuse a supplied argument on a build below its floor (unknown build: let Resolve decide)."""
    if value is not None and build_at_least(floor) is False:
        raise ResolveVersionTooOld(
            f"{argument} needs Resolve >= {floor}; this build is {resolve_build().version}",
            build=resolve_build().version,
            floor=floor,
        )


def _transcribe_args(use_speaker_detection, transcribe_as_nested_clip) -> list:
    """Positional arguments to send: only what the caller supplied, in stub order."""
    _gate("use_speaker_detection", use_speaker_detection, _SPEAKER_DETECTION_FLOOR)
    _gate("transcribe_as_nested_clip", transcribe_as_nested_clip, _NESTED_CLIP_FLOOR)
    for name, value in (
        ("use_speaker_detection", use_speaker_detection),
        ("transcribe_as_nested_clip", transcribe_as_nested_clip),
    ):
        if value is not None and not isinstance(value, bool):
            raise InvalidAddress(f"{name} must be true or false, got {value!r}")
    if transcribe_as_nested_clip is not None:
        return [use_speaker_detection, transcribe_as_nested_clip]
    if use_speaker_detection is not None:
        return [use_speaker_detection]
    return []


def _has_transcript(value) -> bool:
    """A non-empty ``GetTranscription()`` result (a dict with content, or a list)."""
    if isinstance(value, dict):
        lists = [v for v in value.values() if isinstance(v, list)]
        return any(lists) if lists else bool(value)
    return bool(value)


def _clip_state(clip) -> dict:
    status = compat.get_clip_property(clip).get("Transcription Status") or ""
    has_text = None
    if status and api_has(clip, "GetTranscription"):
        has_text = _has_transcript(clip.GetTranscription())
    return {
        "unique_id": clip.GetUniqueId(),
        "name": clip.GetName(),
        "transcription_status": status,
        "done": bool(status) and has_text is not False,
    }


def _report(project, start, clips, wait_seconds: float, what: str) -> str:
    """Start a transcription, wait up to ``wait_seconds``, report job and per-clip state."""
    record = run_status_job(start, "transcribe", project=project, wait_seconds=wait_seconds)
    state = record["state"]
    if state == "not-started" and record["error"]:
        raise WriteNotApplied(
            f"Resolve did not start transcription of {what}: {record['error']}",
            remediation="The extended language models need an Extras download; check the clip has audio.",
        )
    if state == "blocking-build":
        failure = ai_result(record["start_return"])
        if not failure:
            raise WriteNotApplied(
                f"Resolve refused to transcribe {what}: {failure.reason or 'returned False'}"
            )
    if state in ("failed", "cancelled"):
        raise WriteNotApplied(
            f"transcription of {what} {state}: {record['error'] or record['status']}"
        )

    return _summarise(record, clips)


def _summarise(record: dict, clips: list) -> str:
    """The result of a started or re-read job: project status, then each clip's own state."""
    state, raw = record["state"], record["raw"]
    if state in ("failed", "cancelled"):
        raise WriteNotApplied(f"transcription {state}: {record['error'] or record['status']}")
    out = {
        "state": state,
        "status": raw,
        "waited_seconds": round(record["elapsed"], 1),
        "note": record["note"],
        "clips_in_scope": len(clips),
    }
    if state == "running":
        out.update(done=False, clips_done=None)
        return json.dumps(out, indent=2)
    states = [_clip_state(c) for c in clips]
    done = [s for s in states if s["done"]]
    out.update(
        done=True,
        clips_done=len(done),
        verified=len(done) == len(states),
        unfinished_clips=[s["name"] for s in states if not s["done"]],
    )
    if state == "not-started":
        out["done"] = len(done) == len(states)
    return json.dumps(out, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_transcribe_clip(
    clip_name: str = "",
    clip_id: str = "",
    use_speaker_detection: bool | None = None,
    transcribe_as_nested_clip: bool | None = None,
    wait_seconds: float = 30.0,
    status_only: bool = False,
) -> str:
    """Trigger Resolve's transcription on a single media-pool clip (Studio).

    Since Resolve 21.1.1 the call only queues the job, so this tool polls
    ``Project.GetTranscribeAudioStatus()`` for up to ``wait_seconds`` and then
    checks the clip itself (``Transcription Status`` and, on builds that have
    it, ``GetTranscription()``).  When the wait runs out the result is
    ``{done: false, status}`` and the job keeps running in Resolve.  A second
    transcription while one is in progress is refused (the status is project
    wide).  Below 21.1.1 the call blocks and its result is final.  On 21.2.1.7 the
    status goes ``Initializing`` (already there when the call returns), ``Analyzing``,
    ``Complete`` and then stays ``Complete`` until the next job; it never returns to
    ``Inactive``, so ``Complete`` means idle, not "this clip is done" (the clip's own
    ``Transcription Status`` and ``GetTranscription()`` decide that).

    There is no language argument: the language is the project's Speech
    Recognition setting.  Extended language models need an Extras download;
    without it Resolve uses its built-in models.

    Args:
        clip_name: Name of the media-pool clip (ambiguous names are an error).
        clip_id: Clip unique id (preferred).
        use_speaker_detection: Identify speakers (Resolve 21.0+).  Omitted sends nothing and
            Resolve's default is ON (21.2.1.7: omitted and True both label segments
            'Speaker 1', 'Speaker 2'; False gives one segment with no speaker).
        transcribe_as_nested_clip: Transcribe a nested timeline clip as one clip (21.1+).
        wait_seconds: Seconds to wait for completion (default 30; 0 returns right after the start).
        status_only: Start nothing: read the project's transcription status again (and the
            clip's own state when a clip is given).  Use it after ``{done: false}``.
    """
    if status_only:
        _, project, media_pool = _boilerplate()
        clips = [_resolve_clip(media_pool, clip_id, clip_name)] if (clip_id or clip_name) else []
        return _summarise(read_status_job("transcribe", project=project), clips)
    if not (clip_id or clip_name).strip():
        raise InvalidAddress("clip_id or clip_name is required.")
    args = _transcribe_args(use_speaker_detection, transcribe_as_nested_clip)
    _require_studio("TranscribeAudio")
    _, project, media_pool = _boilerplate()
    clip = _resolve_clip(media_pool, clip_id, clip_name)
    return _report(
        project,
        lambda: clip.TranscribeAudio(*args),
        [clip],
        wait_seconds,
        f"clip {clip.GetName()!r}",
    )


@mcp.tool
@safe_resolve_call
def cutmaster_clear_clip_transcription(
    clip_name: str = "",
    clip_id: str = "",
    clear_nested_clip_transcription: bool | None = None,
) -> str:
    """Clear Resolve's transcription from a media-pool clip (Studio).

    Removes the transcript from the clip.  Useful before re-transcribing with
    different settings.  The result carries the clip's ``Transcription Status``
    read back afterwards.

    Args:
        clip_name: Name of the media-pool clip (ambiguous names are an error).
        clip_id: Clip unique id (preferred).
        clear_nested_clip_transcription: Also clear the nested clip's transcript (21.1+).
    """
    if not (clip_id or clip_name).strip():
        raise InvalidAddress("clip_id or clip_name is required.")
    _gate("clear_nested_clip_transcription", clear_nested_clip_transcription, _NESTED_CLIP_FLOOR)
    if clear_nested_clip_transcription is not None and not isinstance(
        clear_nested_clip_transcription, bool
    ):
        raise InvalidAddress("clear_nested_clip_transcription must be true or false")
    _require_studio("ClearTranscription")
    _, _, media_pool = _boilerplate()
    clip = _resolve_clip(media_pool, clip_id, clip_name)
    args = [] if clear_nested_clip_transcription is None else [clear_nested_clip_transcription]
    result = ai_result(clip.ClearTranscription(*args))
    if not result:
        raise WriteNotApplied(
            f"Resolve did not clear the transcription on {clip.GetName()!r}: "
            f"{result.reason or 'returned False'}"
        )
    status = compat.get_clip_property(clip).get("Transcription Status") or ""
    return json.dumps(
        {
            "unique_id": clip.GetUniqueId(),
            "cleared": True,
            "transcription_status": status,
            "verified": not status,
        },
        indent=2,
    )


@mcp.tool
@safe_resolve_call
def cutmaster_transcribe_folder(
    folder_name: str = "",
    folder_id: str = "",
    use_speaker_detection: bool | None = None,
    transcribe_as_nested_clip: bool | None = None,
    wait_seconds: float = 30.0,
    status_only: bool = False,
) -> str:
    """Bulk-transcribe every clip in a media-pool folder (Studio).

    An empty ``folder_name`` and ``folder_id`` means the root bin, that is the
    whole media pool, nested bins included; the result's ``clips_in_scope``
    says how many clips that is.  Completion is read exactly as in
    ``cutmaster_transcribe_clip`` (project-wide status, then per clip); the job
    status carries ``CompletionPercentage``, ``CurrentClipIndex``,
    ``TotalClips`` and ``EstimatedTimeRemaining`` while it runs.  Clips with no
    audio never get a transcript and are listed in ``unfinished_clips``.

    Args:
        folder_name: Bin name or path ('' = the root bin).
        folder_id: Bin unique id (preferred).
        use_speaker_detection: Identify speakers (Resolve 21.0+); omitted = on (see
            ``cutmaster_transcribe_clip``).
        transcribe_as_nested_clip: Transcribe nested timeline clips as one clip (21.1+).
        wait_seconds: Seconds to wait for completion (default 30; 0 returns right after the start).
        status_only: Start nothing: read the project's transcription status again and each clip's
            own state.  Use it after ``{done: false}``.
    """
    if not status_only:
        args = _transcribe_args(use_speaker_detection, transcribe_as_nested_clip)
        _require_studio("TranscribeAudio")
    _, project, media_pool = _boilerplate()
    if folder_name or folder_id:
        folder = _resolve_bin(media_pool, folder_name, folder_id, allow_root=True)
    else:
        folder = media_pool.GetRootFolder()
    clips = [clip for _, clip in addressing.walk_clips(folder)]
    if status_only:
        return _summarise(read_status_job("transcribe", project=project), clips)
    return _report(
        project,
        lambda: folder.TranscribeAudio(*args),
        clips,
        wait_seconds,
        f"folder {folder.GetName()!r}",
    )


# ---------------------------------------------------------------------------
# Phase 3 (L2-P-014, P-015, P-023, P-027): read, clear a folder, probe, write
# ---------------------------------------------------------------------------

_ELLIPSES = ("\u2026", "...")


def _frames_between(tc: str | None, start_tc: str | None, fps) -> int | None:
    """Frames of ``tc`` after ``start_tc`` (the file-relative frame), or None when unreadable."""
    try:
        return addressing.timecode_to_frames(tc, fps) - addressing.timecode_to_frames(start_tc, fps)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _shape_transcription(raw: dict, include_words: bool, start_tc, fps, as_frames: bool) -> dict:
    segments = []
    for seg in raw.get("segments") or []:
        row = {k: seg.get(k) for k in ("start", "end", "text", "speaker")}
        if as_frames:
            row["start_frame"] = _frames_between(seg.get("start"), start_tc, fps)
            row["end_frame"] = _frames_between(seg.get("end"), start_tc, fps)
        if include_words:
            row["words"] = [
                {k: w.get(k) for k in ("start", "end", "text")} for w in seg.get("words") or []
            ]
        segments.append(row)
    return {"language": raw.get("language"), "segments": segments}


@mcp.tool
@safe_resolve_call
def cutmaster_get_clip_transcription(
    clip_name: str = "",
    clip_id: str = "",
    include_words: bool = False,
    use_nested_clip_transcription: bool = False,
    frames: bool = False,
) -> str:
    """Read the transcript Resolve holds for a pool clip (``GetTranscription``, Resolve 21.1+).

    Returns ``{language, segments: [{start, end, text, speaker, words?}], status}``.  Times are the
    clip's SOURCE timecode strings (``'(...)'`` text is silence), so a clip that starts at
    ``Start TC`` 01:00:00:00 reports times from 01:00:00:00; ``frames=true`` adds file-relative
    ``start_frame``/``end_frame`` (timecode minus ``Start TC``, at the clip ``FPS``).  A timeline's
    pool item needs ``use_nested_clip_transcription``.  Below 21.1 only the ``Transcription``
    property exists: a preview, flagged ``truncated`` when it ends in an ellipsis.

    Args:
        clip_name: Clip name (ambiguous names are an error).
        clip_id: Clip unique id (preferred).
        include_words: Add each segment's word list with times.
        use_nested_clip_transcription: Read a nested timeline clip's transcript.
        frames: Add file-relative frame numbers next to the timecodes.
    """
    if not (clip_id or clip_name).strip():
        raise InvalidAddress("clip_id or clip_name is required.")
    _, _, media_pool = _boilerplate()
    clip = _resolve_clip(media_pool, clip_id, clip_name)
    props = compat.get_clip_property(clip)
    out = {
        "unique_id": clip.GetUniqueId(),
        "name": clip.GetName(),
        "status": props.get("Transcription Status") or "",
    }
    if not api_has(clip, "GetTranscription"):
        preview = (clip.GetMetadata() or {}).get("Transcription") or ""
        out.update(
            language=None,
            segments=[],
            preview=preview,
            truncated=preview.rstrip().endswith(_ELLIPSES),
            note="GetTranscription needs Resolve >= 21.1; this is the Transcription property preview",
        )
        return json.dumps(out)
    raw = clip.GetTranscription(True) if use_nested_clip_transcription else clip.GetTranscription()
    if not isinstance(raw, dict) or not raw.get("segments"):
        out.update(language=None, segments=[], note="the clip has no transcript")
        return json.dumps(out)
    fps = props.get("FPS")
    out.update(_shape_transcription(raw, include_words, props.get("Start TC"), fps, frames))
    out["start_tc"] = props.get("Start TC")
    return json.dumps(out)


@mcp.tool
@safe_resolve_call
def cutmaster_clear_folder_transcription(folder_name: str = "", folder_id: str = "") -> str:
    """Clear Resolve's transcripts from every clip in a bin and its sub-bins (Studio).

    ``Folder.ClearTranscription`` takes no arguments, so nested-clip transcripts cannot be cleared
    here (``cutmaster_clear_clip_transcription`` can).  Returns ``{clips_in_scope, cleared,
    still_transcribed}`` from a read of each clip's ``Transcription Status``.

    Args:
        folder_name: Bin name or path ('' = the root bin, the whole pool).
        folder_id: Bin unique id (preferred).
    """
    _require_studio("ClearTranscription")
    _, _, media_pool = _boilerplate()
    folder = (
        _resolve_bin(media_pool, folder_name, folder_id, allow_root=True)
        if (folder_name or folder_id)
        else media_pool.GetRootFolder()
    )
    clips = [clip for _, clip in addressing.walk_clips(folder)]
    had = [c for c in clips if compat.get_clip_property(c).get("Transcription Status")]
    result = ai_result(folder.ClearTranscription())
    if not result:
        raise WriteNotApplied(
            f"Resolve did not clear transcriptions in {folder.GetName()!r}: "
            f"{result.reason or 'returned False'}"
        )
    left = [c.GetName() for c in had if compat.get_clip_property(c).get("Transcription Status")]
    if left:
        raise WriteNotApplied(
            f"ClearTranscription returned True but these clips still have one: {left}"
        )
    return json.dumps(
        {
            "folder_id": folder.GetUniqueId(),
            "clips_in_scope": len(clips),
            "cleared": len(had),
            "still_transcribed": 0,
        }
    )


#: ``(object, method, floor)`` rows for the capability probe; floors from Blackmagic's changelog.
_CAPABILITY_ROWS = (
    ("MediaPoolItem", "TranscribeAudio", "21.0"),
    ("MediaPoolItem", "ClearTranscription", "21.0"),
    ("MediaPoolItem", "GetTranscription", "21.1"),
    ("MediaPoolItem", "SetTranscription", "21.1.2"),
    ("Folder", "TranscribeAudio", "21.0"),
    ("Folder", "ClearTranscription", "21.0"),
    ("Project", "GetTranscribeAudioStatus", "21.1.1"),
    ("Project", "GetAnalyzeForSlateStatus", "21.1.1"),
    ("Project", "GetSmartReframeStatus", "21.1.1"),
    ("MediaPool", "CreateMulticamClip", "21.1"),
    ("MediaPoolItem", "GetParentFolder", "21.1.2"),
    ("MediaPoolItem", "ExportThumbnails", "21.2"),
    ("Resolve", "GetExtrasPackages", "21.2"),
    ("Folder", "SetName", "21.2.1"),
)


@mcp.tool
@safe_resolve_call
def cutmaster_transcription_capabilities() -> str:
    """What transcription and related AI calls this Resolve can do, before a long call is made.

    Read-only, runs nothing.  Returns the edition (Studio or not), the build, one row per method
    ``{object, method, present, floor, meets_floor}`` (``present`` is a real callable check),
    the Extras packages when Resolve 21.2+ lists them, and the ``Transcription Status`` of the
    first clip in the current bin.  Call it before ``cutmaster_transcribe_folder``.
    """
    resolve, project, media_pool = _boilerplate()
    build = resolve_build()
    folder = media_pool.GetCurrentFolder() or media_pool.GetRootFolder()
    clip = next(iter(folder.GetClipList() or []), None) or next(
        (c for _, c in addressing.walk_clips(media_pool.GetRootFolder())), None
    )
    objects = {
        "MediaPoolItem": clip,
        "Folder": folder,
        "Project": project,
        "MediaPool": media_pool,
        "Resolve": resolve,
    }
    rows = []
    for obj_name, method, floor in _CAPABILITY_ROWS:
        target = objects[obj_name]
        rows.append(
            {
                "object": obj_name,
                "method": method,
                "present": api_has(target, method) if target is not None else None,
                "floor": floor,
                "meets_floor": build_at_least(floor),
            }
        )
    out: dict = {
        "studio": bool(is_studio()),
        "build": build.version,
        "methods": rows,
        "first_clip_transcription_status": (
            compat.get_clip_property(clip).get("Transcription Status") or "" if clip else None
        ),
    }
    if api_has(resolve, "GetExtrasPackages"):
        out["extras_packages"] = [
            {"name": p.get("name"), "status": p.get("status")}
            for p in resolve.GetExtrasPackages() or []
        ]
    else:
        out["extras_packages"] = None
        out["extras_note"] = (
            "Resolve.GetExtrasPackages needs 21.2; installed packs cannot be listed"
        )
    return json.dumps(out, indent=2)


_TC_RE = re.compile(r"^(\d+):(\d\d):(\d\d)[:;](\d\d+)$")


def _tc_key(value, where: str) -> tuple[int, int, int, int]:
    m = _TC_RE.match(value) if isinstance(value, str) else None
    if not m:
        raise InvalidAddress(f"{where} must be a timecode string like 00:00:01:00, got {value!r}")
    return tuple(int(g) for g in m.groups())  # type: ignore[return-value]


def validate_transcription(data) -> dict:
    """Check a transcript against the rules ``SetTranscription`` documents (README 21.1.2).

    ``segments`` non-empty; every segment a non-empty ``words`` list and every word a ``text``;
    a segment has ``start`` and ``end`` unless its first and last words carry them; times are
    timecode strings in ascending order, segments not overlapping; ``language`` and ``speaker``
    optional.  Returns the dict unchanged; raises ``InvalidAddress`` naming the first problem.
    """
    if not isinstance(data, dict):
        raise InvalidAddress("transcription must be an object {language?, segments: [...]}")
    segments = data.get("segments")
    if not isinstance(segments, list) or not segments:
        raise InvalidAddress("segments must be a non-empty list (use ClearTranscription to remove)")
    if "language" in data and not isinstance(data["language"], str):
        raise InvalidAddress("language must be a string")
    previous_end = None
    for i, seg in enumerate(segments):
        where = f"segments[{i}]"
        if not isinstance(seg, dict):
            raise InvalidAddress(f"{where} must be an object")
        words = seg.get("words")
        if not isinstance(words, list) or not words:
            raise InvalidAddress(f"{where}.words must be a non-empty list")
        for j, word in enumerate(words):
            if (
                not isinstance(word, dict)
                or not isinstance(word.get("text"), str)
                or not word["text"]
            ):
                raise InvalidAddress(f"{where}.words[{j}] needs a non-empty text")
        start = seg.get("start", words[0].get("start"))
        end = seg.get("end", words[-1].get("end"))
        if start is None or end is None:
            raise InvalidAddress(
                f"{where} needs start and end, or first/last words that carry them"
            )
        start_k, end_k = _tc_key(start, f"{where}.start"), _tc_key(end, f"{where}.end")
        if end_k < start_k:
            raise InvalidAddress(f"{where} ends ({end}) before it starts ({start})")
        if previous_end is not None and start_k < previous_end:
            raise InvalidAddress(f"{where} starts ({start}) before the previous segment ends")
        previous_end = end_k
        last = start_k
        for j, word in enumerate(words):
            for edge in ("start", "end"):
                if word.get(edge) is None:
                    continue
                key = _tc_key(word[edge], f"{where}.words[{j}].{edge}")
                if key < last:
                    raise InvalidAddress(f"{where}.words[{j}].{edge} is out of order")
                last = key
    return data


def _spoken_words(transcription: dict) -> list[str]:
    return [
        w.get("text")
        for seg in transcription.get("segments") or []
        for w in seg.get("words") or []
        if w.get("text") != "(...)"
    ]


@mcp.tool
@safe_resolve_call
def cutmaster_set_clip_transcription(
    transcription: dict,
    clip_name: str = "",
    clip_id: str = "",
    confirm: bool = False,
) -> str:
    """Store a transcript made elsewhere (e.g. Deepgram) on a pool clip (``SetTranscription``, 21.1.2+).

    ``transcription`` is the shape ``cutmaster_get_clip_transcription`` returns, with ``words`` on
    every segment (see ``validate_transcription`` for the rules; times are the clip's source
    timecodes).  Resolve rebuilds each segment's ``text`` by joining its word texts with nothing
    between them, so the words carry their own space the way its own transcripts do (``" Hello,"``,
    ``" world"``).  It REPLACES an existing transcript:
    pass ``confirm=true`` when the clip has one; the old one comes back as ``previous``.  Unknown
    speaker names are enrolled in the project (listed as ``new_speakers``).  Read back and compared;
    a timeline's own transcript cannot be set.

    Args:
        transcription: ``{language?, segments: [{start?, end?, speaker?, words: [{text, start?, end?}]}]}``.
        clip_name: Clip name (ambiguous names are an error).
        clip_id: Clip unique id (preferred).
        confirm: Allow replacing an existing transcript.
    """
    validate_transcription(transcription)
    _require_studio("SetTranscription")
    _, _, media_pool = _boilerplate()
    clip = _resolve_clip(media_pool, clip_id, clip_name)
    if build_at_least("21.1.2") is False or not api_has(clip, "SetTranscription"):
        raise ResolveVersionTooOld(
            f"SetTranscription needs Resolve >= 21.1.2; this build is {resolve_build().version}",
            build=resolve_build().version,
            floor="21.1.2",
        )
    kind = str(compat.get_clip_property(clip, "Type") or "")
    if kind.lower() in ("timeline", "compound"):
        raise InvalidAddress(
            f"{clip.GetName()!r} is a {kind}: a timeline's transcript is generated from its clips"
        )
    previous = clip.GetTranscription() if api_has(clip, "GetTranscription") else None
    has_previous = isinstance(previous, dict) and bool(previous.get("segments"))
    if has_previous and not confirm:
        raise ConfirmationRequired(
            f"{clip.GetName()!r} already has a transcript with {len(previous['segments'])} segment(s); "
            "SetTranscription replaces it",
            remediation="Pass confirm=true; the old transcript is returned as 'previous'.",
        )
    old_speakers = {s.get("speaker") for s in (previous or {}).get("segments", [])} - {None}
    result = clip.SetTranscription(transcription)
    got = clip.GetTranscription()
    sent_words, got_words = _spoken_words(transcription), _spoken_words(got or {})
    if not (
        isinstance(got, dict)
        and len(got.get("segments") or []) == len(transcription["segments"])
        and sent_words == got_words
    ):
        raise WriteNotApplied(
            f"SetTranscription returned {result!r} but the clip reads back "
            f"{len((got or {}).get('segments') or [])} segment(s) / {len(got_words)} word(s) "
            f"instead of {len(transcription['segments'])} / {len(sent_words)}"
        )
    new_speakers = sorted(
        {s.get("speaker") for s in transcription["segments"]} - {None} - old_speakers
    )
    return json.dumps(
        {
            "unique_id": clip.GetUniqueId(),
            "segments": len(got["segments"]),
            "status": compat.get_clip_property(clip).get("Transcription Status") or "",
            "new_speakers": new_speakers,
            "previous": previous if has_previous else None,
            "verified": True,
        }
    )
