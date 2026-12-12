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

from .. import addressing, compat
from ..config import mcp
from ..errors import (
    InvalidAddress,
    ResolveVersionTooOld,
    WriteNotApplied,
    api_has,
    safe_resolve_call,
)
from ..readback import ai_result
from ..resolve import _boilerplate, _require_studio, build_at_least, resolve_build
from .media_pool import _resolve_bin, _resolve_clip, run_status_job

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
    state, raw = record["state"], record["raw"]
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
    """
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
    """
    args = _transcribe_args(use_speaker_detection, transcribe_as_nested_clip)
    _require_studio("TranscribeAudio")
    _, project, media_pool = _boilerplate()
    if folder_name or folder_id:
        folder = _resolve_bin(media_pool, folder_name, folder_id, allow_root=True)
    else:
        folder = media_pool.GetRootFolder()
    clips = [clip for _, clip in addressing.walk_clips(folder)]
    return _report(
        project,
        lambda: folder.TranscribeAudio(*args),
        clips,
        wait_seconds,
        f"folder {folder.GetName()!r}",
    )
