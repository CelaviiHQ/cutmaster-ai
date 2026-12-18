"""The cut-plan and cut-report schemas (L8-E-036).

One documented shape shared by the chat tools, the review page and the panel's Review screen.
The plan is what the chat model writes; the validator returns it normalised (``segments`` a
flat, ordered list with times); the report says what the plan does.  Plain dicts and JSON
Schema, no pydantic: the plan crosses the MCP boundary as JSON and must round-trip as text.

Plan, as the model writes it::

    {
      "schema": "cutmaster.cut_plan/1",          # optional
      "fingerprint": "<digest.source_fingerprint>",   # copy it from the digest; a stale one is refused
      "preset": "interview",                     # guidance only, from the digest overview
      "format": "horizontal",                    # horizontal | vertical_short | square
      "name": "Interview cut",                   # optional timeline name
      "handle_s": 0.1,                           # kept either side of every cut, never past half a gap
      "captions": false,                         # write an SRT beside the snapshot
      "allow_reuse": false,                      # true: the same source may play twice (a cold open)
      "segments": [                              # playback order
        {"words": [0, 212], "drop": ["c4", [90, 92], {"kind": "filler", "min_confidence": "medium"}],
         "reason": "the story of the first job", "role": "hook"}
        # or {"start_s": 12.34, "end_s": 40.1, "reason": "..."} (checked against word edges)
      ],
      "markers": [{"at_s": 55.2, "name": "B-roll: the shop", "color": "Blue",
                   "note": "", "duration_frames": 48}]
    }

``words`` are indexes into the digest's word list (inclusive); a cut can then never land
inside a word.  ``drop`` removes inside a segment: a candidate id from the digest, an inclusive
word range, or a filter over all the candidates inside the segment.  Times in ``start_s`` /
``end_s`` and ``at_s`` are seconds on the analysed timeline.
"""

from __future__ import annotations

PLAN_SCHEMA_ID = "cutmaster.cut_plan/1"
REPORT_SCHEMA_ID = "cutmaster.cut_report/1"
DIGEST_SCHEMA_ID = "cutmaster.cut_digest/1"

FORMATS = ("horizontal", "vertical_short", "square")
CONFIDENCES = ("low", "medium", "high")
CANDIDATE_KINDS = ("filler", "restart", "pause")

#: Issue levels: an ``error`` blocks the build, a ``warning`` is shown and does not.
LEVELS = ("error", "warning", "info")

#: Every issue code the validator can return, with what it means.
ISSUE_CODES = {
    "SCHEMA": "the plan is not an object of the documented shape",
    "EMPTY_PLAN": "no segments, or every segment dropped away",
    "BAD_SEGMENT": "a segment names neither words nor times, or names both badly",
    "WORD_INDEX_RANGE": "a word index is outside the transcript, or first is after last",
    "UNKNOWN_CANDIDATE": "a drop names a candidate id the digest does not have",
    "DROP_NEEDS_WORDS": "drop is only allowed on a segment given by words",
    "BAD_SPAN": "a segment is shorter than one frame",
    "OUT_OF_BOUNDS": "a segment or marker lies outside the analysed timeline",
    "CUT_INSIDE_WORD": "a time-based cut lands inside a spoken word",
    "OVERLAP": "two segments cover the same source time (allow_reuse permits it)",
    "REUSED_SOURCE": "the same source plays twice (allowed by allow_reuse)",
    "NO_SOURCE": "a segment lies over no clip on the picked video track",
    "PARTIAL_GAP": "part of a segment lies over a gap and will be dropped",
    "UNCUTTABLE_SOURCE": "a segment lies over a freeze, a reverse, a nested timeline or a clip with no media",
    "RETIMED_SOURCE": "a segment lies over a retimed clip; its pieces are placed at real time",
    "HANDLE_SHORT": "a cut leaves less than the handle floor of source before or after it",
    "HANDLE_UNKNOWN": "the source length is unknown, so the handle was not checked",
    "TOO_SHORT": "a segment is shorter than half a second",
    "UNKNOWN_FORMAT": "format is not one of horizontal, vertical_short, square",
    "OVER_MAX_DURATION": "the cut is longer than the format's platform cap",
    "TAKE_DUPLICATE": "segments come from more than one take of the same line",
    "MARKER_CUT_OUT": "a marker falls where the cut removes the picture; it will be skipped",
    "MARKER_BAD": "a marker is malformed",
    "TIME_MISMATCH": "a segment gives words and start_s/end_s that disagree; the words win",
    "DROP_OUTSIDE": "a drop names a candidate that lies outside the segment's words; it changes nothing",
    "NO_REASON": "a segment gives no reason",
    "STALE_PLAN": "the plan's fingerprint is not the digest's: the timeline or the digest changed",
    "FINGERPRINT_MISSING": "the plan carries no fingerprint, so staleness was not checked",
}

_SEGMENT = {
    "type": "object",
    "properties": {
        "words": {
            "type": "array",
            "items": {"type": "integer", "minimum": 0},
            "minItems": 2,
            "maxItems": 2,
            "description": "first and last word index, inclusive",
        },
        "start_s": {"type": "number", "minimum": 0},
        "end_s": {"type": "number", "minimum": 0},
        "drop": {
            "type": "array",
            "items": {
                "oneOf": [
                    {"type": "string", "description": "a candidate id, e.g. c12"},
                    {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 0},
                        "minItems": 2,
                        "maxItems": 2,
                    },
                    {
                        "type": "object",
                        "properties": {
                            "kind": {"enum": list(CANDIDATE_KINDS)},
                            "min_confidence": {"enum": list(CONFIDENCES)},
                        },
                        "required": ["kind"],
                    },
                ]
            },
        },
        "reason": {"type": "string"},
        "role": {"type": "string"},
    },
}

_MARKER = {
    "type": "object",
    "properties": {
        "at_s": {"type": "number", "minimum": 0},
        "name": {"type": "string"},
        "color": {"type": "string"},
        "note": {"type": "string"},
        "duration_frames": {"type": "integer", "minimum": 1},
    },
    "required": ["at_s"],
}

CUT_PLAN_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": PLAN_SCHEMA_ID,
    "type": "object",
    "properties": {
        "schema": {"const": PLAN_SCHEMA_ID},
        "fingerprint": {"type": "string"},
        "preset": {"type": "string"},
        "format": {"enum": list(FORMATS)},
        "name": {"type": "string"},
        "handle_s": {"type": "number", "minimum": 0, "maximum": 0.5},
        "captions": {"type": "boolean"},
        "allow_reuse": {"type": "boolean"},
        "segments": {"type": "array", "items": _SEGMENT, "minItems": 1},
        "markers": {"type": "array", "items": _MARKER},
    },
    "required": ["segments"],
}

_LIFT = {
    "type": "object",
    "properties": {
        "start_s": {"type": "number"},
        "end_s": {"type": "number"},
        "seconds": {"type": "number"},
        "kind": {"type": "string", "description": "filler, restart, pause or editorial"},
        "confidence": {"type": ["string", "null"]},
        "why": {"type": "string"},
        "text": {"type": "string"},
    },
}

CUT_REPORT_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": REPORT_SCHEMA_ID,
    "type": "object",
    "properties": {
        "schema": {"const": REPORT_SCHEMA_ID},
        "plan_id": {"type": "string"},
        "summary": {
            "type": "object",
            "properties": {
                "lift_count": {"type": "integer"},
                "estimated_seconds_removed": {"type": "number"},
                "largest_lifts": {"type": "array", "items": _LIFT},
                "source_unchanged": {"type": ["boolean", "null"]},
                "note": {"type": "string"},
            },
        },
        "sections": {
            "type": "object",
            "properties": {
                "what_changes": {"type": "array", "items": _LIFT},
                "kept": {"type": "array"},
                "left_alone": {"type": "array"},
                "not_verified": {"type": "array"},
                "needs_a_human": {"type": "array"},
            },
        },
        "issues": {"type": "array"},
        "execution": {"type": ["object", "null"]},
        "abstentions": {"type": "array", "items": {"type": "string"}},
    },
}

#: The line the report carries about the source timeline (the E-017 wording).
SOURCE_NOTE = "the source timeline is not modified; the cut lands on a new timeline"

ABSTENTIONS = (
    "Fluency is not performance: a clean take is not a better take.",
    "Relevance and story were judged by the chat model, not scored by CutMaster.",
    "A pause or filler kept in the plan was left alone on purpose, not missed.",
)
