"""Timeline critique tools — AI editorial feedback and analysis.

Uses Gemini to analyze timeline structure, pacing, and content,
providing editorial feedback without requiring frame export for
structure-based analysis.

Data leaving the machine: clip names, durations and marker notes go to the
Google Gemini API. No pixels are sent by these tools, except by
``cutmaster_visual_continuity_check``, which sends contact sheets of the frames either side of
each cut (one image per eight cuts) and says so in its ``data_sent``.

Every frame number in the structure sent to the model, and in the markers it
suggests, is relative to the timeline start (frame 0 is the first frame), the
same space ``cutmaster_add_timeline_marker`` takes.
"""

import json

from pydantic import BaseModel

from .. import compat, resolve_gate
from ..addressing import classify_items, resolve_timeline
from ..config import mcp
from ..constants import MARKER_COLORS
from ..errors import InvalidAddress, TimelineNotFound, api_has, safe_resolve_call
from ..resolve import _boilerplate, _ser
from ..utils import media
from . import llm, vision
from .vision import DESTINATION

FRAME_SPACE = "frames are relative to the timeline start; frame 0 is the first frame"


def _require_gemini():
    """Return the Gemini client or raise ValueError."""
    return llm.require_gemini("AI critique tools")


def _data_sent() -> dict:
    return {"destination": DESTINATION, "images": 0, "model": llm.model_for("critique")}


def _timeline(project, timeline: str):
    """The addressed timeline (id, name or index) without switching, else the current one."""
    if timeline:
        return resolve_timeline(project, timeline)
    tl = project.GetCurrentTimeline()
    if not tl:
        raise TimelineNotFound("No current timeline.")
    return tl


def _track_rows(tl, track_type: str, index: int) -> list[dict]:
    """``{unique_id, name, start, end, duration, kind}`` per item, in timeline frames.

    ``kind`` comes from L3's ``describe_track_items`` (ruling 3) when it exists; until then
    from ``addressing.classify_items`` (``GetType()`` first, geometry otherwise).
    """
    try:
        from ..tools.timeline_edit import describe_track_items  # type: ignore[attr-defined]
    except ImportError:
        describe_track_items = None
    if describe_track_items is not None:
        return list(describe_track_items(tl, track_type, index))
    items = tl.GetItemListInTrack(track_type, index) or []
    kinds = classify_items(items, track_type)
    return [
        {
            "unique_id": it.GetUniqueId(),
            "name": it.GetName(),
            "start": it.GetStart(),
            "end": it.GetEnd(),
            "duration": it.GetDuration() if api_has(it, "GetDuration") else None,
            "kind": kind,
        }
        for it, kind in zip(items, kinds, strict=True)
    ]


def _get_timeline_structure(timeline: str = "") -> dict:
    """Extract the full structure of a timeline for analysis; all frames timeline-relative."""
    _, project, _ = _boilerplate()
    tl = _timeline(project, timeline)

    start = int(tl.GetStartFrame() or 0)
    end = int(tl.GetEndFrame() or start)
    structure = {
        "name": tl.GetName(),
        "frame_space": FRAME_SPACE,
        "start_frame": 0,
        "end_frame": end - start,
        "tracks": {},
    }

    try:
        structure["start_timecode"] = tl.GetStartTimecode()
    except (AttributeError, TypeError):
        pass

    fps = compat.get_setting(tl, "timelineFrameRate")
    if fps is not None:
        structure["fps"] = fps

    for track_type in ("video", "audio"):
        track_count = tl.GetTrackCount(track_type) or 0
        tracks = []
        for ti in range(1, track_count + 1):
            track_info = {
                "index": ti,
                "name": tl.GetTrackName(track_type, ti),
                "clips": [],
                "transitions": [],
            }
            for row in _track_rows(tl, track_type, ti):
                entry = {
                    "unique_id": row.get("unique_id"),
                    "name": row.get("name"),
                    "kind": row.get("kind"),
                    "duration": row.get("duration"),
                    "start": row["start"] - start,
                    "end": row["end"] - start,
                }
                if row.get("kind") == "transition":
                    track_info["transitions"].append(entry)
                else:
                    track_info["clips"].append(entry)
            tracks.append(track_info)
        structure["tracks"][track_type] = tracks

    # Markers: ``GetMarkers`` frame ids are already relative to the timeline start.
    try:
        markers = tl.GetMarkers() or {}
        structure["markers"] = [{"frame": frame, **_ser(info)} for frame, info in markers.items()]
    except (AttributeError, TypeError):
        pass

    return structure


def _clip_total(structure: dict) -> int:
    return sum(len(t["clips"]) for tt in structure["tracks"].values() for t in tt)


# ---------------------------------------------------------------------------
# Rhythm, measured in code (L7-W-005)
# ---------------------------------------------------------------------------
# Ported from the rhythm part of upstream ``rhythm_audit.py`` (samuelgursky/davinci-resolve-mcp,
# MIT licence): monotony and unmotivated breaks, windowed as there.  Description, never a
# verdict: no score, no target, and cuts per minute is reported as a number only.

#: Coefficient of variation below which a run of shots reads as metronomic.
MONOTONY_CV = 0.15
#: Shortest run that can be called monotonous (also the fewest clips we will measure).
MONOTONY_MIN_RUN = 6
#: A shot this many times the mean of the up-to-four shots before it is a break.
BREAK_RATIO = 1.8
#: A break with a marker this close (seconds) is motivated.
BREAK_MARKER_S = 2.0


def _cv(values: list[float]) -> float:
    """Spread relative to the mean (scale-free); 0 for fewer than two values."""
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    if mean <= 0:
        return 0.0
    return (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5 / mean


def _picture_clips(structure: dict) -> list[dict]:
    """The clips of V1, else of the first video track that has any (transitions are not clips)."""
    tracks = structure.get("tracks", {}).get("video", [])
    for track in tracks:
        if track["index"] == 1 and track["clips"]:
            return track["clips"]
    return next((t["clips"] for t in tracks if t["clips"]), [])


def _rhythm_findings(structure: dict) -> dict:
    """Pacing measured from the cut list; pure Python, no model.

    Over the clips of the picture track: ``monotony`` (runs of at least 6 consecutive shots whose
    durations vary by less than 0.15 CV), ``unmotivated_breaks`` (a shot at least 1.8 times the
    mean of the up to four before it, with no marker within 2 s of its start) and
    ``motivated_breaks`` (the same, with a marker).  ``cuts_per_minute`` is a description.
    Fewer than 6 clips abstain: ``{"abstained": True, "reason": ...}``.  Frames are relative to
    the timeline start, as in ``structure``.
    """
    clips = sorted(_picture_clips(structure), key=lambda c: c["start"])
    if len(clips) < MONOTONY_MIN_RUN:
        return {
            "abstained": True,
            "reason": f"{len(clips)} clip(s); rhythm needs at least {MONOTONY_MIN_RUN} shots to "
            "show a pattern",
        }
    try:
        fps = float(structure.get("fps"))
    except (TypeError, ValueError):
        return {"abstained": True, "reason": "the timeline frame rate is unreadable"}
    if fps <= 0:
        return {"abstained": True, "reason": "the timeline frame rate is unreadable"}

    shots = [
        {"name": c.get("name"), "start": int(c["start"]), "seconds": (c["end"] - c["start"]) / fps}
        for c in clips
        if c["end"] > c["start"]
    ]
    if len(shots) < MONOTONY_MIN_RUN:
        return {"abstained": True, "reason": f"{len(shots)} shot(s) with a length"}

    monotony = []
    start = 0
    while start < len(shots):
        end = start + 1
        while (
            end < len(shots) and _cv([s["seconds"] for s in shots[start : end + 1]]) <= MONOTONY_CV
        ):
            end += 1
        run = shots[start:end]
        if len(run) >= MONOTONY_MIN_RUN:
            lengths = [s["seconds"] for s in run]
            monotony.append(
                {
                    "start_frame": run[0]["start"],
                    "shots": len(run),
                    "mean_seconds": round(sum(lengths) / len(lengths), 2),
                    "lengths": [round(x, 2) for x in lengths],
                }
            )
            start = end
        else:
            start += 1

    marker_seconds = [float(m["frame"]) / fps for m in structure.get("markers", []) if "frame" in m]
    motivated, unmotivated = [], []
    for i in range(2, len(shots)):
        prior = [s["seconds"] for s in shots[max(0, i - 4) : i]]
        norm = sum(prior) / len(prior)
        if norm <= 0:
            continue
        ratio = shots[i]["seconds"] / norm
        if ratio < BREAK_RATIO:
            continue
        at = shots[i]["start"] / fps
        record = {
            "frame": shots[i]["start"],
            "shot": shots[i]["name"],
            "seconds": round(shots[i]["seconds"], 2),
            "local_norm_seconds": round(norm, 2),
            "ratio": round(ratio, 2),
        }
        near = [m for m in marker_seconds if abs(m - at) <= BREAK_MARKER_S]
        if near:
            motivated.append(record)
        else:
            unmotivated.append(record)

    total = sum(s["seconds"] for s in shots)
    return {
        "abstained": False,
        "shots": len(shots),
        "cuts_per_minute": round(len(shots) / (total / 60.0), 1) if total > 0 else None,
        "monotony": monotony,
        "unmotivated_breaks": unmotivated,
        "motivated_breaks": motivated,
        "markers_considered": len(marker_seconds),
        "note": "Description, not a target: no score, and cuts per minute is not a goal.",
    }


def _rhythm_prompt_block(rhythm: dict) -> str:
    """The "Measured, not judged" section of the critique prompt."""
    if rhythm.get("abstained"):
        body = f"Rhythm was not measured: {rhythm['reason']}."
    else:
        body = json.dumps({k: v for k, v in rhythm.items() if k != "abstained"}, indent=2)
    return (
        "Measured, not judged (computed in code from the cut list; comment on it, do not "
        f"recompute it, and do not treat cuts per minute as a target):\n{body}"
    )


@mcp.tool
@safe_resolve_call
def cutmaster_timeline_critique(
    focus: str = "",
    timeline: str = "",
) -> str:
    """Get AI editorial feedback on a timeline.

    Analyzes the timeline structure (clip order, durations, pacing)
    and provides editorial suggestions. Does not analyze visual content
    unless combined with frame analysis. Pacing is measured in code first
    (monotony, breaks with no marker near them, cuts per minute) and given to
    the model as "Measured, not judged"; the result carries it as ``rhythm``.
    Sends clip names, durations and marker notes to the Google Gemini API.

    Args:
        focus: Specific aspect to focus on — 'pacing', 'structure',
               'transitions', 'audio', or empty for general feedback.
        timeline: Timeline id, name or 1-based index. Empty = the current timeline.
    """
    _require_gemini()

    structure = _get_timeline_structure(timeline)
    rhythm = _rhythm_findings(structure)

    focus_text = (
        f"Focus specifically on: {focus}." if focus else "Provide general editorial feedback."
    )

    prompt = (
        "You are a professional film editor reviewing a timeline. "
        "Analyze this timeline structure and provide editorial feedback.\n\n"
        f"Timeline data ({FRAME_SPACE}):\n{json.dumps(structure, indent=2)}\n\n"
        f"{_rhythm_prompt_block(rhythm)}\n\n"
        f"{focus_text}\n\n"
        "Consider:\n"
        "1. Pacing — are clip durations appropriate? Any too long or too short?\n"
        "2. Structure — does the edit flow logically?\n"
        "3. Track usage — are tracks well-organized?\n"
        "4. Markers — are there notes or issues flagged?\n"
        "5. Specific suggestions for improvement\n\n"
        "Be concise and actionable. Refer to clips by name."
    )

    with resolve_gate.released():
        critique = llm.call_text("critique", prompt)

    return json.dumps(
        {
            "critique": critique,
            "rhythm": rhythm,
            "timeline": structure["name"],
            "total_clips": _clip_total(structure),
            "focus": focus or "general",
            "data_sent": _data_sent(),
        },
        indent=2,
    )


class MarkerSuggestion(BaseModel):
    frame: int
    color: str
    name: str
    note: str


class MarkerSuggestions(BaseModel):
    markers: list[MarkerSuggestion]


_COLORS_BY_LOWER = {c.lower(): c for c in MARKER_COLORS}


def _marker_problems(
    markers: list[MarkerSuggestion], length: int
) -> list[tuple[MarkerSuggestion, str]]:
    """Each marker that cannot be used, with the reason; the first of a duplicate frame stays."""
    problems = []
    seen: set[int] = set()
    for m in markers:
        if m.color.strip().lower() not in _COLORS_BY_LOWER:
            problems.append((m, f"color {m.color!r} is not a marker color"))
        elif not 0 <= m.frame < length:
            problems.append((m, f"frame {m.frame} is outside 0..{length - 1}"))
        elif m.frame in seen:
            problems.append((m, f"frame {m.frame} is already used by another marker"))
        else:
            seen.add(m.frame)
    return problems


@mcp.tool
@safe_resolve_call
def cutmaster_suggest_markers(
    criteria: str = "Mark any clips shorter than 1 second, any gaps, and any jump cuts.",
    timeline: str = "",
) -> str:
    """AI analyzes the timeline and suggests where markers should be placed.

    Returns a list of suggested markers with frame positions, colors,
    and notes. Does NOT add them — use cutmaster_add_timeline_marker to apply.
    Frames are relative to the timeline start (frame 0 is the first frame), the
    space cutmaster_add_timeline_marker takes. Suggestions with an unknown color,
    a frame outside the timeline or a repeated frame are listed under `rejected`.
    Sends clip names, durations and marker notes to the Google Gemini API.

    Args:
        criteria: What to look for (e.g. 'short clips', 'gaps',
                  'potential b-roll positions', 'rhythm changes').
        timeline: Timeline id, name or 1-based index. Empty = the current timeline.
    """
    _require_gemini()

    structure = _get_timeline_structure(timeline)
    length = structure["end_frame"] - structure["start_frame"]
    colors = ", ".join(sorted(MARKER_COLORS))

    prompt = (
        "You are a professional film editor analyzing a timeline.\n\n"
        f"Timeline data ({FRAME_SPACE}):\n{json.dumps(structure, indent=2)}\n\n"
        f"Criteria: {criteria}\n\n"
        "Based on the timeline structure, suggest markers to add.\n"
        f"Frames are relative to the timeline start: frame 0 is the first frame and the "
        f"timeline is {length} frames long, so use frames from 0 to {length - 1}.\n"
        "For each marker provide:\n"
        "- frame: an integer frame, each marker on a different frame\n"
        f"- color: one of {colors}\n"
        "- name: short marker name\n"
        "- note: explanation\n"
        "If no issues found, return an empty list."
    )

    def validate(parsed: MarkerSuggestions) -> list[str]:
        return [f"marker {m.name!r}: {why}" for m, why in _marker_problems(parsed.markers, length)]

    with resolve_gate.released():
        parsed = llm.call_structured(
            "critique", prompt, MarkerSuggestions, validate=validate, accept_best_effort=True
        )

    bad = {id(m): why for m, why in _marker_problems(parsed.markers, length)}
    suggested = [
        {
            "frame": m.frame,
            "color": _COLORS_BY_LOWER[m.color.strip().lower()],
            "name": m.name,
            "note": m.note,
        }
        for m in parsed.markers
        if id(m) not in bad
    ]
    rejected = [
        {"frame": m.frame, "color": m.color, "name": m.name, "reason": bad[id(m)]}
        for m in parsed.markers
        if id(m) in bad
    ]

    return json.dumps(
        {
            "suggested_markers": suggested,
            "count": len(suggested),
            "rejected": rejected,
            "frame_space": FRAME_SPACE,
            "criteria": criteria,
            "data_sent": _data_sent(),
        },
        indent=2,
    )


# ---------------------------------------------------------------------------
# Visual continuity (L7-W-001)
# ---------------------------------------------------------------------------

#: Cuts per picture sent to the model: one grid, one call (two frames per cut).
CUTS_PER_GRID = 8
#: A clip shorter than this many frames is reported as a possible error.
SHORT_CLIP_FRAMES = 12
#: A clip this many times longer or shorter than the median is reported (5 clips or more).
UNUSUAL_RATIO = 4.0
CONCERNS = ("none", "jump", "continuity", "mismatch", "flash")


class CutConcern(BaseModel):
    cut_index: int
    concern: str
    evidence: str
    confidence: float


class CutConcerns(BaseModel):
    cuts: list[CutConcern]


def _continuity_checks(tl, track: int, rows: list[dict]) -> dict:
    """Arithmetic findings on a video track's clips; never sent to the model (D-L7-6)."""
    items = tl.GetItemListInTrack("video", track) or []
    clips = []
    for item, row in zip(items, rows, strict=False):
        if row.get("kind") == "transition":
            continue
        try:
            mp = item.GetMediaPoolItem()
            media_id = mp.GetUniqueId() if mp else None
        except Exception:
            media_id = None
        clips.append({**row, "media": media_id or row.get("name")})

    def who(row: dict) -> dict:
        return {"id": row.get("unique_id"), "name": row.get("name"), "frame": row.get("start")}

    repeats = [
        {"frame": b["start"], "outgoing": who(a), "incoming": who(b)}
        for a, b in zip(clips, clips[1:], strict=False)
        if a["media"] and a["media"] == b["media"]
    ]
    short = [
        {**who(c), "frames": c["duration"]}
        for c in clips
        if isinstance(c.get("duration"), int) and c["duration"] < SHORT_CLIP_FRAMES
    ]
    unusual = []
    durations = sorted(c["duration"] for c in clips if isinstance(c.get("duration"), int))
    if len(durations) >= 5:
        median = durations[len(durations) // 2]
        for c in clips:
            d = c.get("duration")
            if (
                isinstance(d, int)
                and median > 0
                and not median / UNUSUAL_RATIO < d < median * UNUSUAL_RATIO
            ):
                unusual.append({**who(c), "frames": d, "median_frames": median})
    return {
        "same_clip_back_to_back": repeats,
        "short_clips": short,
        "unusual_durations": unusual,
        "not_checked": "out-of-order naming: a name is not evidence",
    }


def _continuity_prompt(chunk: list[dict], first: int, sheet: dict) -> str:
    last = first + len(chunk) - 1
    if sheet["labelled"]:
        layout = (
            'Each frame carries a label "c<N> out <timecode>" (the last frame of the outgoing '
            'shot) or "c<N> in <timecode>" (the first frame of the incoming shot); N is the cut '
            "number."
        )
    else:
        layout = (
            f"Row 1 is cut {first}, row 2 the next cut, and so on down to cut {last}; in each row "
            "the left frame is the last frame of the outgoing shot and the right frame is the "
            "first frame of the incoming shot."
        )
    return (
        "You are a script supervisor checking continuity across cuts. The picture is a contact "
        f"sheet of cuts {first} to {last} of one edit, two frames per cut. {layout}\n\n"
        "For every cut return one entry with: cut_index (the cut number), concern (one of "
        "none, jump, continuity, mismatch, flash), evidence (what you can see in the two "
        "frames, short; empty for none), confidence (0 to 1).\n"
        "- jump: the same subject and framing barely change, so the cut reads as a jump cut.\n"
        "- continuity: a prop, costume, position or eyeline changes within what looks like one "
        "scene.\n"
        "- mismatch: exposure, colour, look or aspect differs between the two frames.\n"
        "- flash: one of the frames is black, white or a stray frame.\n"
        "Report only what is visible in the pictures; do not suggest edits."
    )


def _continuity_validator(expected: set[int]):
    def validate(parsed: CutConcerns) -> list[str]:
        problems = []
        seen = [c.cut_index for c in parsed.cuts]
        for c in parsed.cuts:
            if c.concern not in CONCERNS:
                problems.append(
                    f"cut {c.cut_index}: concern {c.concern!r} is not one of {CONCERNS}"
                )
            if not 0.0 <= c.confidence <= 1.0:
                problems.append(f"cut {c.cut_index}: confidence {c.confidence} is outside 0..1")
        if set(seen) != expected or len(seen) != len(expected):
            problems.append(
                f"return exactly one entry for each of the cuts {sorted(expected)}; got {seen}"
            )
        return problems

    return validate


@mcp.tool
@safe_resolve_call
def cutmaster_visual_continuity_check(
    timeline: str = "",
    track: int = 1,
    max_cuts: int = 16,
    dry_run: bool = False,
) -> str:
    """Look at the frames either side of each cut on a video track and flag continuity concerns.

    Cuts are clips that meet on the track. Arithmetic checks run in code and never reach the
    model: the same clip back to back, clips under 12 frames, durations far from the median.
    The picture check builds one contact sheet per 8 cuts (Resolve's labelled grid on 21.2+,
    else ffmpeg tiles with a legend) and sends it to Gemini in one call per sheet; each cut comes
    back as none, jump, continuity, mismatch or flash with the evidence seen and a confidence.
    Evidence and flags only, never an edit. ``dry_run`` counts the cuts, sheets and images and
    names the model without exporting a frame or calling it. Sends contact sheets of the
    timeline to the Google Gemini API.

    Args:
        timeline: Timeline id, name or 1-based index. Empty = the current timeline.
        track: Video track the cuts come from.
        max_cuts: Most cuts to review in this call (1 to 64); ``not_reviewed`` says how many remain.
        dry_run: Report the plan and the deterministic findings only; no frames, no model call.
    """
    if isinstance(max_cuts, bool) or not isinstance(max_cuts, int) or not 1 <= max_cuts <= 64:
        raise InvalidAddress("max_cuts must be an integer from 1 to 64")
    if isinstance(track, bool) or not isinstance(track, int) or track < 1:
        raise InvalidAddress("track must be a 1-based track number")
    if not dry_run:
        _require_gemini()

    from ..tools.timeline_edit import describe_track_items

    _, project, _ = _boilerplate()
    tl = media._timeline_handle(project, timeline)
    rows = describe_track_items(tl, "video", track)
    deterministic = _continuity_checks(tl, track, rows)
    cuts, not_a_cut = vision._cuts_from_track(tl, track)
    for n, cut in enumerate(cuts, 1):
        cut["cut"] = n
    chosen = cuts[:max_cuts]
    chunks = [chosen[i : i + CUTS_PER_GRID] for i in range(0, len(chosen), CUTS_PER_GRID)]
    model = llm.model_for("continuity")
    result: dict = {
        "timeline": tl.GetName(),
        "track": track,
        "cut_count": len(cuts),
        "deterministic": deterministic,
        "not_a_cut": not_a_cut,
        "not_reviewed": len(cuts) - len(chosen),
        "frame_space": "absolute timeline frames (the space of an item's start)",
    }
    if dry_run:
        result.update(
            dry_run=True,
            cuts=[{"cut": c["cut"], "frame": c["frame"]} for c in chosen],
            grids=len(chunks),
            images=len(chunks),
            frames=2 * len(chosen),
            model=model,
        )
        return json.dumps(result, indent=2)
    if not chosen:
        result.update(
            grids=[],
            findings=[],
            cuts=[],
            note="no clips meet on this track, so there is no cut to look at",
        )
        return json.dumps(result, indent=2)

    grids, reviewed, warnings = [], [], []
    with llm.budget_scope("continuity-check") as usage:
        for chunk in chunks:
            frames = [f for cut in chunk for f in (cut["frame"] - 1, cut["frame"])]
            labels = [
                f"c{cut['cut']} {side} {media._timecode_of(tl, f) or f}"
                for cut in chunk
                for side, f in (("out", cut["frame"] - 1), ("in", cut["frame"]))
            ]
            sheet, extra = vision._sheet_from_timeline(
                tl, frames, pixels=None, size=None, cols=2, width=0, ext="jpg", labels=labels
            )
            try:
                with open(sheet["path"], "rb") as fh:
                    image = fh.read()
            finally:
                media._remove_staging(sheet.get("staging_dir"))
            first = chunk[0]["cut"]
            validate = _continuity_validator({c["cut"] for c in chunk})
            with resolve_gate.released():  # the model round trip needs no Resolve call
                parsed = llm.call_structured(
                    "continuity",
                    _continuity_prompt(chunk, first, sheet),
                    CutConcerns,
                    images=[(image, "image/jpeg")],
                    validate=validate,
                    accept_best_effort=True,
                )
            leftover = getattr(parsed, "_validation_errors", None) or validate(parsed)
            warnings += [f"cuts {first}-{chunk[-1]['cut']}: {w}" for w in leftover]
            said = {c.cut_index: c for c in parsed.cuts}
            for cut in chunk:
                c = said.get(cut["cut"])
                reviewed.append(
                    {
                        "cut": cut["cut"],
                        "frame": cut["frame"],
                        "outgoing": cut["outgoing"],
                        "incoming": cut["incoming"],
                        "concern": c.concern if c and c.concern in CONCERNS else "unanswered",
                        "evidence": c.evidence if c else "",
                        "confidence": c.confidence if c else None,
                    }
                )
            grids.append(
                {
                    "cuts": [first, chunk[-1]["cut"]],
                    "route": sheet["route"],
                    "labelled": sheet["labelled"],
                    **extra,
                }
            )
    result.update(
        cuts=reviewed,
        findings=[c for c in reviewed if c["concern"] not in ("none", "unanswered")],
        grids=grids,
        warnings=warnings,
        usage={k: usage.get(k) for k in ("calls", "tokens", "images")},
        data_sent={
            "destination": DESTINATION,
            "images": len(grids),
            "model": model,
            "note": "contact sheets of the timeline's frames",
        },
    )
    return json.dumps(result, indent=2, default=str)
