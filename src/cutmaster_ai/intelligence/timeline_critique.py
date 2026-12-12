"""Timeline critique tools — AI editorial feedback and analysis.

Uses Gemini to analyze timeline structure, pacing, and content,
providing editorial feedback without requiring frame export for
structure-based analysis.

Data leaving the machine: clip names, durations and marker notes go to the
Google Gemini API. No pixels are sent by these tools.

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
from ..errors import TimelineNotFound, api_has, safe_resolve_call
from ..resolve import _boilerplate, _ser
from . import llm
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


@mcp.tool
@safe_resolve_call
def cutmaster_timeline_critique(
    focus: str = "",
    timeline: str = "",
) -> str:
    """Get AI editorial feedback on a timeline.

    Analyzes the timeline structure (clip order, durations, pacing)
    and provides editorial suggestions. Does not analyze visual content
    unless combined with frame analysis.
    Sends clip names, durations and marker notes to the Google Gemini API.

    Args:
        focus: Specific aspect to focus on — 'pacing', 'structure',
               'transitions', 'audio', or empty for general feedback.
        timeline: Timeline id, name or 1-based index. Empty = the current timeline.
    """
    _require_gemini()

    structure = _get_timeline_structure(timeline)

    focus_text = (
        f"Focus specifically on: {focus}." if focus else "Provide general editorial feedback."
    )

    prompt = (
        "You are a professional film editor reviewing a timeline. "
        "Analyze this timeline structure and provide editorial feedback.\n\n"
        f"Timeline data ({FRAME_SPACE}):\n{json.dumps(structure, indent=2)}\n\n"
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


@mcp.tool
@safe_resolve_call
def cutmaster_visual_continuity_check(timeline: str = "") -> str:
    """Check continuity from the cut list of video track 1 (structure only, no pictures).

    Sends the clip names and durations on each cut of V1 to Gemini and asks it to flag
    back-to-back repeats, very short clips, out-of-order naming and unusual durations.
    Transitions are not treated as clips. It does NOT look at any frame; to see the
    frames either side of each cut, use `cutmaster_review_cuts`.
    Sends clip names and durations to the Google Gemini API.

    Args:
        timeline: Timeline id, name or 1-based index. Empty = the current timeline.
    """
    _require_gemini()

    _, project, _ = _boilerplate()
    tl = _timeline(project, timeline)

    items = [r for r in _track_rows(tl, "video", 1) if r.get("kind") != "transition"]
    if len(items) < 2:
        return "Need at least 2 clips on V1 to check continuity."

    cuts = []
    for i in range(len(items) - 1):
        clip_a = items[i]
        clip_b = items[i + 1]
        cuts.append(
            {
                "cut_index": i,
                "from_clip": clip_a["name"],
                "from_duration": clip_a["duration"],
                "to_clip": clip_b["name"],
                "to_duration": clip_b["duration"],
            }
        )

    prompt = (
        "You are a script supervisor checking for continuity issues.\n\n"
        f"Timeline cuts:\n{json.dumps(cuts, indent=2)}\n\n"
        "Based on the clip names and durations, flag any potential issues:\n"
        "1. Same clip appearing back-to-back (possible jump cut)\n"
        "2. Very short clips (< 12 frames) that might be errors\n"
        "3. Any naming patterns suggesting out-of-order shots\n"
        "4. Clips with unusual durations\n\n"
        "Note: This is structure-based analysis only. For visual continuity, "
        "the frames at the cut must be looked at separately."
    )

    with resolve_gate.released():
        analysis = llm.call_text("critique", prompt)

    return json.dumps(
        {
            "analysis": analysis,
            "cut_count": len(cuts),
            "timeline": tl.GetName(),
            "data_sent": _data_sent(),
        },
        indent=2,
    )
