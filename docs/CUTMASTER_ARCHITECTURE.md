# CutMaster AI — Architecture

This is the map. Read this once before diving into `src/cutmaster_ai/cutmaster/` and you'll save yourself an afternoon tracing imports.

For **setup** (API keys, running the panel, Claude Code plugin), see [`SETUP.md`](./SETUP.md). For the layers around this product (foundations, the four buckets), see [`ARCHITECTURE.md`](./ARCHITECTURE.md). For what v7 changed, see [`v7-port-notes.md`](./v7-port-notes.md). What leaves your machine: [`PRIVACY.md`](./PRIVACY.md).

---

## 1. What CutMaster does

A DaVinci Resolve-side agent that takes a raw (or assembled) timeline and produces a narrative cut on a new timeline, with B-roll markers, an SRT caption file, and an optional short-form reformat. It runs on Resolve Studio; the primary verified build is 21.2.1 ([`RESOLVE_COMPAT.md`](./RESOLVE_COMPAT.md)). Three entry points hit the same Python core:

| Entry point | Transport | Consumer |
|---|---|---|
| `cutmaster-ai` | MCP stdio | Claude Code / Desktop. The `cutmaster_cut_*` tools cut from chat, with the host's own model doing the editorial thinking (`cutmaster/chat/`) |
| `cutmaster-ai-panel` | HTTP `127.0.0.1:8765`, bearer token | React panel bundled inside Resolve's Workflow Integration (or a browser tab) |
| `cutmaster-ai-transcribe` | Command line, JSON on stdout | Other repositories that need a word-timed transcript |

Every CutMaster function is a plain Python function the HTTP panel calls directly; MCP gets thin `@mcp.tool` adapters.

---

## 2. Data flow

```
                     ┌─────────────────────────────────┐
                     │       DaVinci Resolve           │
                     │   (Studio, External scripting   │
                     │    = Local)                     │
                     └───────────────┬─────────────────┘
                                     │  media pool items,
                                     │  timeline object
                                     ▼
    ┌──────────────────────────────────────────────────────────┐
    │ core/pipeline.run_analyze                                │
    │                                                          │
    │  estimate.py     → cost preview before anything is sent  │
    │  source id + fingerprint recorded on the run             │
    │  media/vfr.py    → rejects VFR sources                   │
    │                                                          │
    │  media/ffmpeg_audio.py (one WAV, timeline clock)         │
    │    OR stt/per_clip.py (one WAV per clip, cached)         │
    │    OR stt/multitrack.py (one WAV per dialogue track)     │
    │      ↓                                                   │
    │  stt/base.transcribe_audio → stt/registry (providers:    │
    │       gemini, deepgram), recorded by stt/usage.py        │
    │      ↓                                                   │
    │  stt/reconcile.py                                        │
    │      · collapse_to_solo  (expected=1)                    │
    │      · reconcile_with_llm  (expected≥2 + per-clip)       │
    │      ↓                                                   │
    │  analysis/scrubber.py → filler / dead-air / restart      │
    │      removal, at the chosen tightness                    │
    │      ↓                                                   │
    │  analysis/audio_cues.py (calibrated silence gate)        │
    │  analysis/shot_tagger.py (frames, optional)              │
    └───────────────┬──────────────────────────────────────────┘
                    │  run["transcript"], run["scrubbed"]
                    │  (persisted to ~/.cutmaster/cutmaster/<id>.json)
                    ▼
    ┌──────────────────────────────────────────────────────────┐
    │  Configure screen (UI)                                   │
    │    analysis/themes.py   → story chapters + hook cands.   │
    │    analysis/auto_detect → cascade preset recommendation  │
    │  User picks preset, themes, excludes, format, speakers…  │
    └───────────────┬──────────────────────────────────────────┘
                    │  UserSettings
                    ▼
    ┌──────────────────────────────────────────────────────────┐
    │ http/routes/cutmaster/build.py::build_plan               │
    │                                                          │
    │  branch on preset/mode:                                  │
    │    · preset=clip_hunter   → Clip Hunter Director         │
    │    · preset=tightener     → no Director, deterministic   │
    │    · timeline_mode=assembled → assembled Director        │
    │    · else                 → raw-dump Director            │
    │                                                          │
    │  core/director.py  (variants, one retry loop)            │
    │      ↓                                                   │
    │  analysis/marker_agent.py  (skipped for tightener /      │
    │      clip hunter)                                        │
    │      ↓                                                   │
    │  resolve_ops/segments.py → per-item source-frame pieces  │
    │                         (auto-splits cross-boundary)     │
    │                         (fps-aware src-in/out)           │
    │      ↓                                                   │
    │  core/cuts.py   typed cut records, `unverified`,         │
    │                 `skipped`; plan_fingerprint over the plan│
    └───────────────┬──────────────────────────────────────────┘
                    │  run["plan"]  (+ core/report.py: what the
                    │               plan changes, leaves alone,
                    │               could not verify)
                    ▼
    ┌──────────────────────────────────────────────────────────┐
    │ core/execute.py::execute_plan                            │
    │                                                          │
    │  plan_fingerprint(plan) == approved_plan_fingerprint?    │
    │      else PlanChangedSinceReview, nothing touched        │
    │  source timeline id + fingerprint unchanged?             │
    │      else SourceTimelineChanged (strict_source)          │
    │  core/snapshot.py → .drp of the project (rollback)       │
    │  media/formats.py → new-timeline resolution (read back)  │
    │  resolve_ops/ → appends via clipinfo, audio mirror       │
    │  media/time_mapping.py → marker positions on new timeline│
    │  analysis/captions.py → SRT file next to the snapshot    │
    │      (subtitle track only on Resolve below 21, see §5)   │
    │  resolve_ops/readback.py → planned versus placed         │
    │                                                          │
    │  → creates <source>_AI_Cut  (or _AI_Clip_N) and returns  │
    │    `accounting`, `handles`, `report`                     │
    └──────────────────────────────────────────────────────────┘
```

**Cutting from chat** takes a shorter path to the same executor. `cutmaster_cut_prepare` transcribes the dialogue (Deepgram, priced first) and returns a paged digest with cut-point evidence; the host's model writes a plan; `cutmaster_cut_validate_plan` checks it against the digest; `cutmaster_cut_review` renders a review page (HTML, or plain chat text); `cutmaster_cut_build` builds the approved plan into a new timeline through `execute_plan`. The deterministic parts live in `cutmaster/chat/` (pure functions, no Resolve and no model); the tools module holds the only Resolve and Deepgram calls.

**Key invariant**: every agent call routes through `llm.call_structured` with a Pydantic `response_schema` and an optional validator that feeds errors back on retry. The validator is what killed the verbatim-timestamp regressions in v1.

**The subtitle track.** The pipeline always writes the SRT. It does not import the SRT onto a subtitle track on Resolve 21 and later, or when the Resolve version cannot be read: appending a subtitle clip aborts the Resolve process (`try/except` cannot catch that). The run returns `gated: true` with a reason and the SRT path, and the editor imports the SRT by hand. On builds below 21 the track is created. The gate is in `execute._subtitle_append_blocked`; it has not been re-probed on 21.2.1. `cutmaster_create_subtitles_from_audio` is Resolve's own `CreateSubtitlesFromAudio`, a separate path.

---

## 3. Run state & events

Every `POST /cutmaster/analyze` creates a **run** identified by a 12-character lowercase hex ID. Everything else is keyed by that run. Ids are validated before they become file names.

**On disk** (`~/.cutmaster/cutmaster/<run_id>.json`):

```python
{
    "run_id": "578b231e5efa",
    "timeline_name": "Timeline 1",
    "preset": "vlog",
    "created_at": "2026-04-17T20:56:36",
    "status": "done",              # pending | running | done | failed
    "stages": {...},               # latest event per stage
    "events": [...],               # full event log (replayed to late SSE subscribers)
    "transcript": [...],           # raw STT words (timeline seconds)
    "scrubbed": [...],             # post-scrub words
    "source_timeline_id": "...",   # recorded at analyze
    "source_fingerprint": "...",   # structure of the source timeline at analyze
    "estimate": {...},             # cost preview
    "cut_records": [...],          # typed decisions with evidence
    "unverified": [...],           # what a stage could not check
    "skipped": [...],              # what a stage deliberately left alone
    "speaker_reconciliation": {...},  # optional
    "plan": {
        "preset": ...,
        "user_settings": {...},
        "director": {...},         # DirectorPlan.model_dump()
        "markers": {...},          # MarkerPlan.model_dump()
        "resolved_segments": [...],
        "plan_fingerprint": "...",
        # mode-specific:
        "tightener": {...},        # when preset=tightener
        "clip_hunter": {...},      # when preset=clip_hunter
    },
    "execute": {...},              # what Resolve actually did, with `accounting`
    "error": null
}
```

**Live events** flow through two channels:

1. **In-memory** `asyncio.Queue` per run → `GET /cutmaster/events/{run_id}` over SSE. Events arrive as `{stage, status, message, data, ts}` with `status ∈ {started, complete, failed, progress}`. The stream closes on `done` or `error`.
2. **Persistent** — every event also appends to `run["events"]` so late subscribers replay history before live events resume. This is what makes the browser-reload resume work.

Debug artefacts next to the run state:

- `<run_id>.director_prompt.txt` — the exact string sent to the Director for the last build (all variants; rework passes are numbered).
- `<run_id>/clip_*.wav` — per-clip WAVs when per-clip STT is on.
- `per-clip-stt/v2/<sha1>/…`, `shot-tags/v2/`, `boundary-frames/v2/`, `audio-cues/v1/` — caches, each entry carrying the signature of what made it (§5).

Usage of every model and speech call is written to the `ai_usage` table (`migrations/0002_ai_usage.sql`) by whichever process made the call; `GET /cutmaster/usage` reads it.

---

## 4. Extension points

### 4.1 Add an STT provider

A provider is one `ProviderSpec` in `cutmaster/stt/registry.py`. `base.transcribe_audio`, `base.available_providers`, the panel's provider picker (`GET /cutmaster/stt-providers`) and `cutmaster-ai-transcribe` all read the registry, so nothing else changes.

```python
# src/cutmaster_ai/cutmaster/stt/whisper.py
from .base import TranscriptResponse, TranscriptWord
from .registry import ProviderSpec, ProviderUnavailable, register


def is_configured() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY"))


def transcribe(audio_path, model=None, language=None) -> TranscriptResponse:
    if not is_configured():
        raise ProviderUnavailable("OPENAI_API_KEY not set.")  # exit code 2 on the command line
    # ... call the engine with word-level timestamps
    words = [TranscriptWord(word=w["word"], start_time=w["start"],
                            end_time=w["end"], speaker_id="S1")
             for w in api_response["words"]]
    return TranscriptResponse(words=words)


register(ProviderSpec(
    name="whisper",
    label="Whisper (OpenAI API)",
    is_configured=is_configured,
    transcribe=transcribe,
    install_hint="Set OPENAI_API_KEY.",
    unavailable_reason=lambda: "OPENAI_API_KEY not set",
    default_model=lambda: "whisper-1",
    local=False,            # True for an engine that runs on this machine
))
```

`ProviderUnavailable` means "this engine cannot be used right now" (no key, no SDK, service down); a caller with a fallback catches it. Registration happens when the module is imported, so import yours before the registry is read (the built-ins are registered at the bottom of `registry.py`). Every successful call is recorded by `stt/usage.py` and priced by `stt/pricing.py`; add a price row there or the cost shows as unknown. A provider that sends audio off the machine must also be listed in [`PRIVACY.md`](./PRIVACY.md).

### 4.2 Add a content-type preset

Add a `PresetBundle` in `cutmaster/data/presets.py`:

```python
TRAVEL_VLOG = PresetBundle(
    key="travel_vlog",
    label="Travel Vlog",
    role="travel documentary editor",
    hook_rule="the first landscape or arrival shot",
    pacing="breathe on wide shots, cut tight on action",
    cue_vocabulary=["arrived at", "this is", "look at that", "check out"],
    marker_vocabulary=["B-Roll: {location}", "Cutaway: {subject}"],
    theme_axes=["locations", "food", "people", "moments"],
    scrub_defaults={"remove_fillers": True, "remove_dead_air": True,
                    "collapse_restarts": True, "dead_air_threshold_s": 0.8},
    exclude_categories=[
        ExcludeCategory(key="logistics", label="Logistics talk",
                        description="Train times, hotel check-ins, route planning.",
                        checked_by_default=True),
        # ... 3-5 more, see existing presets for patterns
    ],
    default_custom_focus_placeholder="e.g. emphasise the street food scenes",
    # Optional: speaker_awareness fragment if the preset is interview-like.
)
```

Add to `PRESETS` dict + the `Preset` Literal. Invariant tests in `tests/cutmaster/test_presets.py` enforce the shape — add the key to `CONTENT_TYPE_PRESETS` there.

Run `pytest tests/cutmaster/test_presets.py -v` and the Preset picker should show your new card.

### 4.3 Add a Director variant

Pattern used by all existing variants (raw-dump, assembled, clip-hunter):

1. Define the schema in `cutmaster/core/director.py`:
   ```python
   class MyDirectorPlan(BaseModel):
       ...  # what the model must return
   ```
2. Write the prompt renderer:
   ```python
   def _my_prompt(preset, transcript, user_settings) -> str:
       exclude = _exclude_block(preset, user_settings)
       focus = _focus_block(user_settings)
       speakers = _speaker_block(preset, transcript, user_settings)
       ...
   ```
3. Write the validator — returns `list[str]` of errors that get fed back on retry:
   ```python
   def validate_my_plan(plan, transcript, ...) -> list[str]:
       errors = []
       # verbatim timestamp, ranges, ordering, etc.
       return errors
   ```
4. Write the agent entry:
   ```python
   def build_my_plan(transcript, preset, user_settings) -> MyDirectorPlan:
       prompt = _my_prompt(preset, transcript, user_settings)
       return llm.call_structured(
           agent="director", prompt=prompt, response_schema=MyDirectorPlan,
           validate=lambda p: validate_my_plan(p, transcript),
           temperature=0.4,
       )
   ```
5. Branch in `http/routes/cutmaster/build.py::build_plan` — the earlier the branch the higher the priority. Tightener and Clip Hunter branch before assembled/raw-dump because they short-circuit later stages.
6. Record the picks as cut records (`core/cuts.py`) so the plan report and the Review screen can show them with their evidence.

### 4.4 Add an output Format

Add a `FormatSpec` in `cutmaster/media/formats.py` (width, height, max duration, safe zones, reframe default). No wiring changes needed — Configure screen auto-lists it and Execute reads it via the same path as the existing formats. The executor reads the timeline's width and height back after writing them and reports `verified`.

### 4.5 Add a cut detector

A detector under `cutmaster/analysis/` is a pure function: words (and, where it uses audio, the calibrated silence gate) in, evidence out. It must not decide: `cut_snap.py` ("aim, never decide"), `take_ranking.py` and `swallowed_retakes.py` return evidence and flags. Anything it could not analyse goes in `unverified`, never silently dropped. Write its output as cut records with a `kind`, `confidence`, `rationale` and `evidence`.

---

## 5. Invariants worth knowing

Paid-for lessons. Every bullet here is defensive code that exists because something bit us.

- **`recordFrame` is timeline-absolute and `endFrame` is exclusive.** `AppendToTimeline`'s `recordFrame` is the frame on the timeline's own clock (a timeline that starts at 01:00:00:00 starts at frame 86400), and an end frame is one past the last frame placed, so duration is `end - start`. `addressing.to_record_frame` refuses a value that already looks absolute, and `end_exclusive` / `duration_frames` are the only conversions to use.

- **Timeline markers are relative, not absolute.** `Timeline.AddMarker(frameId, ...)` treats `frameId` as a 0-based offset from timeline start. Going through the absolute frame (`86400 + offset`) parks markers an hour past the end. The executor passes the position in new-timeline seconds times the frame rate, with no start offset; `addressing.to_marker_frame` converts an absolute frame to a marker frame for tools that start from one.

- **Cache entries carry a signature.** A cache keyed on the source path and timestamp alone serves a stale answer after the model, the prompt, the response schema, the speech-to-text language or the source file changes. Each entry stores `meta` (the parts it was made from) and a `signature` (a hash of them). A read recomputes it; a mismatch is a miss, and `core/cache_sig.miss_reasons` names why (`prompt_changed`, `model_changed`, `source_modified`, …). Caches live in `v2` directories; a new signature part means a new directory version, not a silent reuse.

- **Not analysed is not clean.** A stage that could not check something says so (`unverified`), a stage that left something alone on purpose says so (`skipped`), and the plan report lists both under "Not verified". Nothing downstream may treat an unverified item as fine.

- **A plan is approved by hash.** `plan_fingerprint` (one function in `core/execute.py`, shared with the panel's review step) hashes the plan with key order ignored and its own field left out. `execute_plan(approved_plan_fingerprint=...)` refuses before touching Resolve when it differs. The source timeline's id and a structural fingerprint recorded at analyze are compared at execute; an editor who trimmed the timeline in between gets `SourceTimelineChanged`.

- **Planned is not placed.** `AppendToTimeline` can drop colliding records without an error, return fewer items than were sent, and an errored chunk's placements can vanish on save. After the build the new timeline is read back and compared with the plan (`resolve_ops/readback.py`), and the project is saved and re-read.

- **Word times are timeline times.** The audio extract puts every item at its timeline position with silence in the gaps, so a transcript word's `start_time` is a timeline second. Before this a track's items were joined end to end and every gap shifted the words.

- **LLM STT extrapolates past audio end.** Gemini sometimes produces word timestamps well beyond the actual WAV duration. Every STT path clamps to `audio_duration + 0.25s` post-hoc. Provider-agnostic. Gemini can also leave a repeated sentence out of its transcript entirely (measured), so a retake can be invisible to every detector downstream; Deepgram keeps it.

- **Deepgram needs `filler_words=true`.** Without it "um" and "uh" never reach the word list, so filler removal never sees them.

- **Source fps vs timeline fps matter.** A 30 fps source on a 24 fps timeline produces a mismatch between timeline-frames and source-media-frames. `frame_math._source_fps` reads the media's FPS property; `resolve_segments` scales by `source_fps / tl_fps` before passing to `AppendToTimeline`. Resolve floors the duration of a ranged append for mixed rates, so pieces are placed at their planned length by computing it the same way.

- **Verbatim timestamps are sacred.** The Director's `start_s` / `end_s` must match word-start / word-end times exactly — no rounding, no paraphrasing. `director._build_timestamp_sets` + `validate_plan` catch rounding in the retry loop. Applies to every Director variant.

- **Auto-split is the common case.** On raw-dump timelines, 10–20 % of Director-picked segments cross a source-clip boundary. `resolve_segments` splits them into multiple `ResolvedCutSegment`s anchored at the right source frames. Speed-ramped clips surface a warning — they currently land frame-accurate but human-verified only.

- **Per-clip STT speakers are clip-local.** Gemini transcribing each clip independently assigns `S1` / `S2` fresh per clip — `stt/reconcile.py` exists to stitch them into a global roster when the user sets `expected_speakers`.

- **Structured outputs are mandatory.** Every LLM call goes through `llm.call_structured` with a Pydantic `response_schema`. Without it Gemini returns bare arrays, string-typed numbers, and missing fields. Never call `client.models.generate_content` directly.

- **Never edit the user's timeline in place, never touch source media.** The build makes a new timeline with a unique name. The project is snapshotted first; a never-saved project ("Untitled Project") refuses with a message to save it once.

- **One Resolve call at a time.** The panel and the MCP server are separate processes; Resolve-touching sections hold `resolve_gate`, and ffmpeg, ffprobe and model calls run with it released.

- **Panel state isn't persistent by default.** `persist.ts` + `/cutmaster/state/<id>` resume a browser reload. The backend state file is the source of truth; localStorage just remembers the run ID.

---

## 6. Module map

One line per module. When you need to read one, know what it owns.

```
cutmaster/
├── __init__.py                    package marker
│
├── core/                          pipeline + agents + state + execute
│   ├── pipeline.py                analyze orchestrator (estimate → vfr → audio → STT → speakers → scrub → cues)
│   ├── state.py                   run dict persistence, SSE queue, emit helper, run-id validation
│   ├── director.py                raw / assembled / clip-hunter schemas + prompts + validators
│   ├── validator_loop.py          outer retry: re-run the Director when boundary checks say "jarring"
│   ├── execute.py                 build new timeline, markers, SRT; plan_fingerprint; source check
│   ├── cuts.py                    typed cut records, unverified / skipped taxonomy
│   ├── report.py, report_tool.py  plan and execution report (what changes, left alone, not verified)
│   ├── estimate.py                cost preview for an analyze run
│   ├── cache_sig.py               cache signatures and miss reasons
│   ├── safe_zones.py              safe-zone guide for a finished cut (not wired into execute yet)
│   ├── timeouts.py                bounded waits on STT / LLM calls (CUTMASTER_*_TIMEOUT_S)
│   └── snapshot.py                .drp project snapshot before mutation
│
├── chat/                          cut from chat (pure helpers + the five MCP tools)
│   ├── digest.py                  paged transcript digest with cut-point evidence
│   ├── plan.py                    validate and normalise a plan against a digest
│   ├── review.py                  review page (HTML) and plain-chat form
│   ├── schema.py                  JSON Schema of the plan, report and digest
│   ├── cost.py, guidance.py       cost shaping; editorial guidance text
│   ├── report.py                  the cut report
│   ├── source.py                  where the dialogue and clip rows come from
│   └── tools.py                   MCP tools; the only Resolve and Deepgram calls
│
├── stt/                           speech-to-text + speaker handling
│   ├── registry.py                ProviderSpec table; built-ins gemini and deepgram
│   ├── base.py                    transcribe_audio, shared TranscriptResponse schema, default provider
│   ├── gemini.py                  Gemini backend (about 8 min of audio validated)
│   ├── deepgram.py                Deepgram Nova-3 backend (long-form + diarization)
│   ├── per_clip.py                per-item extraction + cache + parallel STT
│   ├── multitrack.py              several dialogue tracks, merged by timeline time
│   ├── speakers.py                detect / stats / apply_labels (pure helpers)
│   ├── reconcile.py               cross-clip solo collapse + LLM reconciler
│   ├── usage.py, pricing.py       usage record and the one price table
│   └── cli.py, __main__.py        cutmaster-ai-transcribe
│
├── analysis/                      LLM agents + heuristic analysers
│   ├── scrubber.py                filler / dead-air / restart removal (false starts, tightness)
│   ├── tightener.py               no-LLM per-take word-block segmenter
│   ├── auto_detect/               cascade preset classifier (metadata → structure → cues → opener → LLM)
│   ├── themes.py                  chapters + hook candidates + theme axes
│   ├── marker_agent.py            B-roll / cutaway suggestions over selected words
│   ├── captions.py                SRT / WebVTT; vertical-short and horizontal rule sets
│   ├── audio_cues.py              deterministic cues from a calibrated silence gate
│   ├── dead_space.py              marker specs for strippable silence
│   ├── cut_snap.py                scores frames in a gap next to a joint ("aim, never decide")
│   ├── prosody.py                 optional numpy tier: energy, pitch, breath events
│   ├── take_dedup.py, take_ranking.py   near-duplicate takes; fluency evidence per take
│   ├── swallowed_retakes.py       flag, never a cut point
│   ├── shot_tagger.py, boundary_validator.py   Gemini vision layers (frames)
│   └── shot_metadata_stamper.py, shot_color_painter.py   write tags and colours back to clips
│
├── media/                         media IO + time math
│   ├── vfr.py                     ffprobe-based VFR detection
│   ├── ffmpeg_audio.py            audio extraction on the timeline clock
│   ├── ffmpeg_frames.py           frame extraction
│   ├── silence_gate.py            measured silence gate
│   ├── source_resolver.py         source file for a timeline item
│   ├── frame_math.py              timeline ↔ frame ↔ source-fps conversions (re-exports addressing's timecode math)
│   ├── time_mapping.py            source → new-timeline position (captions + markers)
│   └── formats.py                 horizontal / vertical_short / square specs
│
├── resolve_ops/                   DaVinci Resolve API operations
│   ├── segments.py                CutSegment[] → per-item source-frame pieces (fps-aware)
│   ├── source_mapper.py           timeline seconds → source frames (with speed)
│   ├── subclips.py                subclip creation helpers
│   ├── assembled.py               timeline-item → take-entry helpers
│   ├── readback.py                planned versus placed accounting, durability check
│   ├── timeline_fingerprint.py    source timeline id and structural fingerprint
│   ├── audio_mirror.py            audio-only appends for dialogue not linked to the picture
│   ├── track_items.py, track_picker.py, groups.py, handles.py, secondary_tracks.py
│
└── data/                          static bundles + registries
    ├── presets.py                 preset bundles + Preset Literal
    ├── excludes.py                ExcludeCategory schema (preset-declared UI filters)
    ├── axis_resolution.py, axis_compat.py, cut_intents.py, content_profiles.py, tightness.py
```

LLM dispatch lives one level up at `intelligence/llm.py`, shared by CutMaster and all single-shot `intelligence/` tools (vision, color_assist, critique). It carries the usage meter and the optional spending caps.

```
http/routes/cutmaster/      feature-split FastAPI package
├── __init__.py             aggregates sub-routers under /cutmaster prefix
├── _models.py              Pydantic request/response models
├── _helpers.py             _require_scrubbed, _dump_director_prompt, plan_fingerprint
├── _gate.py, _sensory_gates.py   Resolve call gate holders; sensory layer toggles
├── analyze.py              POST /analyze, /analyze/estimate, /events/{id}, /state/{id}, /cancel/{id}
├── presets.py              /presets, /formats, /stt-providers, detect, analyze-themes
├── info.py                 /source-aspect, /project-info, /speakers, /director-prompt, /tracks
├── build.py                POST /build-plan — the Director + Marker + resolver branches
├── execute.py              POST /execute, /delete-cut, /paint-shot-colors, /stamp-shot-metadata
├── report.py               GET /plan-report/{id}
├── usage.py                GET /usage, /usage/runs
├── diagnostics.py          GET /diagnostics (the doctor checks, STT providers, state database)
├── runs.py                 /runs, /delete-run, /clone-run
└── critique.py, debug.py, sensory_cache.py
```

Every route except `GET /ping`, `GET /pro/status` and the static page needs the bearer token (`http/security.py`; see [`../SECURITY.md`](../SECURITY.md)).

---

## 7. Reading order for a new contributor

Thirty minutes to build a mental model:

1. This file.
2. [`cutmaster/core/pipeline.py`](../src/cutmaster_ai/cutmaster/core/pipeline.py) — top-down, `run_analyze` orchestrator.
3. [`cutmaster/core/director.py`](../src/cutmaster_ai/cutmaster/core/director.py) — the prompt variants; read the docstrings before the prompt bodies.
4. [`cutmaster/core/execute.py`](../src/cutmaster_ai/cutmaster/core/execute.py) — how a plan becomes a real Resolve timeline, and how it is checked afterwards.
5. [`http/routes/cutmaster/build.py`](../src/cutmaster_ai/http/routes/cutmaster/build.py) — the best place to see all preset branches at once.
6. The panel: [`apps/panel/src/App.tsx`](../apps/panel/src/App.tsx) → any screen you touched.

Then pick one item from §4's extension points and add it. Shipping a new preset is the fastest way to understand the whole data flow.
