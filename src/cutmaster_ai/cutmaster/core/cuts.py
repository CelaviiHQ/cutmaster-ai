"""Typed cut record, with evidence, and the ``unverified`` / ``skipped`` taxonomy (L8-E-006).

Decisions used to carry only a free-text ``reason``. A :class:`CutRecord` says what kind of
cut it is, where, what was done, how sure the stage was, why, and on what evidence; a stage
that could not analyse something says so with :class:`Unverified` and a stage that
deliberately left something alone says so with :class:`Skipped`. Nothing downstream may
treat an ``unverified`` item as clean.

``CutSegment`` (``core/director.py``) is the Gemini ``response_schema`` for the Director
(``DirectorPlan.selected_clips``): fields added to it would change what the model is asked
to produce and break the validator loop. So the records live here and on the run record
instead of on ``CutSegment``::

    run["cut_records"]   list of CutRecord.to_dict()
    run["unverified"]    list of {what, why}
    run["skipped"]       list of {what, why}

Stages write with :func:`set_stage_records`, which replaces what the same stage wrote on an
earlier pass, so re-running a stage never duplicates records. ``plan.selected_clips`` is
unchanged; the panel joins records to plan items by span.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

CutKind = Literal["filler", "restart", "false_start", "pause", "silence", "take_choice", "director"]
#: ``remove``/``trim``: time taken out of the cut. ``keep``: a pick (the Director's
#: selections). ``flag``: noticed and deliberately not acted on. ``snap``: a boundary moved
#: inside its gap. ``mark``: a marker suggestion.
CutAction = Literal["remove", "trim", "keep", "flag", "snap", "mark"]
Confidence = Literal["high", "medium", "low"]

#: Actions that take time out of the cut.
LIFT_ACTIONS = ("remove", "trim")


class CutRecord(BaseModel):
    """One decision about a span of the analysed timeline, in timeline seconds.

    The field names are the ones ``cutmaster_apply_cuts`` (L3-O-003) consumes. ``span`` is
    ``(start_s, end_s)``; ``confidence`` is ``None`` for a Director pick (a model's choice
    carries no calibrated confidence); ``evidence`` is a free dict, with ``stage`` naming the
    stage that wrote the record (what :func:`set_stage_records` replaces by). A record whose
    ``evidence["marginal"]`` is true (a gate that barely separated signal from noise) is
    listed under "Needs a human" in the plan report.
    """

    kind: CutKind
    span: tuple[float, float]
    action: CutAction
    confidence: Confidence | None = None
    rationale: str = ""
    evidence: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _ordered(self) -> CutRecord:
        if self.span[1] < self.span[0]:
            raise ValueError(f"span end {self.span[1]} is before start {self.span[0]}")
        return self

    @property
    def seconds(self) -> float:
        return self.span[1] - self.span[0]

    def to_dict(self) -> dict:
        """JSON-safe form (``span`` as a two-item list), the shape stored on the run."""
        data = self.model_dump(mode="json")
        data["span"] = [float(self.span[0]), float(self.span[1])]
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CutRecord:
        return cls.model_validate(dict(data))


class Unverified(BaseModel):
    """Something a stage could not check: reported as not checked, never as clean.

    ``stage`` (set by the build stages) names the stage that wrote the note, so a rebuild can
    drop what the last build said (:func:`drop_stage_notes`); it is left out of the stored row
    when unset.
    """

    what: str
    why: str
    stage: str | None = None

    def to_dict(self) -> dict:
        return self.model_dump(exclude_none=True)


class Skipped(BaseModel):
    """Something a stage deliberately did not act on, with the reason (``stage`` as on ``Unverified``)."""

    what: str
    why: str
    stage: str | None = None

    def to_dict(self) -> dict:
        return self.model_dump(exclude_none=True)


# ---------------------------------------------------------------------------
# Writing to a run record
# ---------------------------------------------------------------------------


def set_stage_records(run: dict, stage: str, records: Iterable[CutRecord]) -> list[dict]:
    """Make ``records`` the ``stage``'s records on ``run["cut_records"]``.

    Each record is tagged ``evidence["stage"] = stage``; records an earlier pass of the same
    stage wrote are dropped first. Returns the stored list. The caller saves the run.
    """
    kept = [
        r for r in run.get("cut_records") or [] if (r.get("evidence") or {}).get("stage") != stage
    ]
    fresh = []
    for rec in records:
        data = rec.to_dict()
        data["evidence"] = {**data["evidence"], "stage": stage}
        fresh.append(data)
    run["cut_records"] = kept + fresh
    return run["cut_records"]


def drop_stage_notes(run: dict, stage: str) -> None:
    """Remove the ``unverified`` and ``skipped`` rows ``stage`` wrote on an earlier pass.

    Records are replaced per stage (:func:`set_stage_records`); these two lists are appended to,
    so a rebuild at another tightness otherwise kept the last build's "kept as breathing room"
    lines (measured live 2026-12-15: a ``tight`` plan listing the 0.3 s x 2.5 threshold of a
    ``balanced`` build). Rows without a ``stage`` (analyze's) are kept.
    """
    for key in ("unverified", "skipped"):
        if key in run:
            run[key] = [r for r in run[key] if r.get("stage") != stage]


def _extend_unique(run: dict, key: str, items: Iterable[Unverified | Skipped]) -> list[dict]:
    have = run.setdefault(key, [])
    seen = {(r.get("what"), r.get("why")) for r in have}
    for item in items:
        row = item.to_dict()
        if (row["what"], row["why"]) not in seen:
            have.append(row)
            seen.add((row["what"], row["why"]))
    return have


def add_unverified(run: dict, items: Iterable[Unverified]) -> list[dict]:
    """Append to ``run["unverified"]`` (an identical ``what``/``why`` is kept once)."""
    return _extend_unique(run, "unverified", items)


def add_skipped(run: dict, items: Iterable[Skipped]) -> list[dict]:
    """Append to ``run["skipped"]`` (an identical ``what``/``why`` is kept once)."""
    return _extend_unique(run, "skipped", items)


# ---------------------------------------------------------------------------
# Adapters from the stages that exist today
# ---------------------------------------------------------------------------

_SCRUB_KIND: dict[str, tuple[CutKind, Confidence]] = {
    "filler": ("filler", "high"),
    "restart": ("restart", "medium"),
    "dead_air": ("silence", "medium"),
}


def records_from_scrub(
    removed: Sequence[Mapping[str, Any]], kept: Sequence[Mapping[str, Any]] = ()
) -> list[CutRecord]:
    """One record per run of adjacent words the scrubber removed for the same reason.

    ``removed`` is ``ScrubResult.removed`` (each word carries ``_reason``); with ``kept``
    (``ScrubResult.kept``) two removed words are one record only when no kept word starts
    between them, so a restart collapsed from five tokens is one record, not five. Spans are
    in transcript seconds, which are timeline seconds. A word removed as a false start
    carries ``_n`` / ``_gap_s`` / ``_confidence`` (L8-E-008): its record is ``false_start``
    with that confidence and the repeat length and gap as evidence.
    """
    starts = sorted(float(w.get("start_time", 0.0)) for w in kept)
    out: list[CutRecord] = []
    run_words: list[Mapping[str, Any]] = []

    def flush() -> None:
        if not run_words:
            return
        first = run_words[0]
        reason = str(first.get("_reason"))
        kind, confidence = _SCRUB_KIND.get(reason, ("filler", "medium"))
        evidence: dict[str, Any] = {"reason": reason}
        if first.get("_n") is not None:  # an n-gram false start, not a verbatim-run restart
            kind = "false_start"
            confidence = first.get("_confidence") or "medium"
            evidence.update(n=first["_n"], gap_s=first.get("_gap_s"))
        start = float(first.get("start_time", 0.0))
        end = float(run_words[-1].get("end_time", start))
        text = " ".join(str(w.get("word", "")).strip() for w in run_words).strip()
        evidence["words"] = [str(w.get("word", "")) for w in run_words]
        out.append(
            CutRecord(
                kind=kind,
                span=(start, max(start, end)),
                action="remove",
                confidence=confidence,
                rationale=f"{reason.replace('_', ' ')}: {text}"[:200],
                evidence=evidence,
            )
        )
        run_words.clear()

    for word in removed:
        if run_words:
            prev = run_words[-1]
            same = word.get("_reason") == prev.get("_reason") and word.get("_n") == prev.get("_n")
            lo = float(prev.get("start_time", 0.0))
            hi = float(word.get("start_time", 0.0))
            between_kept = bisect_left(starts, hi) - bisect_right(starts, lo) > 0
            if not same or between_kept:
                flush()
        run_words.append(word)
    flush()
    return out


def records_from_dicts(rows: Iterable[Mapping[str, Any]]) -> list[CutRecord]:
    """Validate the plain-dict records the detectors emit (``analysis/_records.py``)."""
    return [CutRecord.from_dict(r) for r in rows]


def scrub_stage_records(result: Any) -> list[CutRecord]:
    """Every record a ``ScrubResult`` stands for: removals, plus the flags it left in.

    Removals come from :func:`records_from_scrub`; of the scrubber's own ``records`` only the
    ``flag`` ones are added (single repeated words it noticed and kept), because its removal
    records describe words ``removed`` already carries.
    """
    flags = [r for r in getattr(result, "records", None) or [] if r.get("action") == "flag"]
    return [*records_from_scrub(result.removed, result.kept), *records_from_dicts(flags)]


def records_from_director(selected_clips: Iterable[Any]) -> list[CutRecord]:
    """A ``director`` record (action ``keep``, no confidence) per selected clip.

    Accepts ``CutSegment`` objects or the dicts of ``plan["director"]["selected_clips"]``.
    """
    out = []
    for clip in selected_clips:
        get = clip.get if isinstance(clip, Mapping) else lambda k, d=None, c=clip: getattr(c, k, d)
        role = get("arc_role", None)
        out.append(
            CutRecord(
                kind="director",
                span=(float(get("start_s", 0.0)), float(get("end_s", 0.0))),
                action="keep",
                confidence=None,
                rationale=str(get("reason", "") or ""),
                evidence={"arc_role": str(getattr(role, "value", role))} if role else {},
            )
        )
    return out


def snap_run_plan(
    run: dict, segments: Sequence[Any], fps: float, *, prosody: Any = None
) -> list[dict]:
    """Score every boundary of a plan against the run's audio evidence (L8-E-012).

    Reads the words (``run["transcript"]``, the raw transcript with the fillers still in, so a
    snap cannot run into a word the scrubber took out of the cut; ``run["scrubbed"]`` when there
    is none), ``run["audio_gate"]``, ``run["silences"]`` and
    ``run["envelope"]`` (written by the audio-cues stage), calls
    ``analysis.cut_snap.snap_plan_boundaries`` and stores its records (stage ``cut_snap``) and
    ``unverified`` items on the run. Returns ``offsets`` for
    ``resolve_segments(..., offsets=...)``. Without audio evidence the boundaries are scored
    on word gaps alone and ``unverified`` says so. The caller saves the run.
    """
    from ..analysis.cut_snap import snap_plan_boundaries
    from ..media.silence_gate import GateResult

    gate = None
    if run.get("audio_gate"):
        try:
            gate = GateResult.from_dict(run["audio_gate"])
        except Exception:
            gate = None
    result = snap_plan_boundaries(
        list(segments),
        run.get("transcript") or run.get("scrubbed") or [],
        fps=fps,
        silences=[tuple(s) for s in run.get("silences") or []] or None,
        envelope=[tuple(e) for e in run.get("envelope") or []] or None,
        gate=gate,
        tightness=run.get("tightness") or "tight",
        prosody=prosody,
        silence_method=run.get("silence_method"),
    )
    set_stage_records(run, "cut_snap", records_from_dicts(result["cut_records"]))
    add_unverified(run, [Unverified(**u, stage="cut_snap") for u in result["unverified"]])
    return result["offsets"]
