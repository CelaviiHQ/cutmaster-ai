---
name: cut
description: Cut a timeline from chat. Use when the user asks to cut, tighten, shorten or restructure a timeline and wants you to make the editorial calls. You read a transcript digest, choose the story, write a cut plan, show a review, and build a new timeline once the user approves. Needs DEEPGRAM_API_KEY; the source timeline is never modified.
---

# /cut: cut a timeline from chat

You are the editor. CutMaster supplies facts (a Deepgram transcript with word times, cut-point evidence, a plan validator, the builder). It makes no editorial decisions and calls no other model. The panel does the same job with API keys; here your own judgment replaces those calls.

## Usage

```
/cut [what you want] [preset]
```

- `/cut tighten this interview` : take out fillers, false starts and dead air, keep the order.
- `/cut a 60 second short from the pricing section` : choose moments, vertical format.
- `/cut` : ask what they want, then decide.

## Before you start

- DaVinci Resolve Studio is open on a **saved** project, with the timeline to cut on screen or named. The build takes a project snapshot first and refuses an unsaved project.
- `DEEPGRAM_API_KEY` is set for the MCP server. It is the only key needed. The dialogue audio goes to Deepgram; nothing else leaves the machine.
- One dialogue track is transcribed (the picked one, or `audio_track`). Dialogue on a second track is not read yet.

## Method

1. **Find out the job.** What is it for, how long, which format (`horizontal`, `vertical_short`, `square`), tighten or restructure? Pick a preset (table below) and tell the user which. Its guidance text comes back in the overview; follow it.
2. **Price it.** `cutmaster_cut_prepare(estimate_only=true)` says what the transcription costs. Say the figure; a long interview is cents. A repeat of the same audio is cached and free.
3. **Prepare.** `cutmaster_cut_prepare(preset=...)`. Keep the `run_id` and the `source_fingerprint`. The overview names the speakers, the takes, how many candidates of each kind were found, and what could not be verified: tell the user that last part, do not drop it.
4. **Read all of it.** The first page arrives with the overview. Call `cutmaster_cut_digest(run_id, start_word=next_start_word)` until `next_start_word` is null. For more than about 20 000 words read with `detail="skim"` first, then page the stretches you will use in full. Do not plan from a part you have not read.
   - An utterance row is `[first_word, last_word, start_s, end_s, speaker, text]`. **Word indexes are how you address the transcript.**
   - A candidate row is `[id, kind, word_a, word_b, start_s, end_s, confidence, note]`: `filler` and `restart` name words that could go; `pause` names the two words either side of a silence.
   - `cutmaster_cut_digest(run_id, start_word=n, max_words=60, detail="words")` gives per-word times when you need an exact cut inside a sentence.
5. **Choose.** Decide the story first, then the tightness.
   - Everything you keep, you keep for a reason; write it in the segment's `reason`.
   - A **pause** after a full stop is breathing room: keep it unless it is long and `high`. A pause mid-phrase is hesitation: usually go. A pause between speakers is the other person's cue: leave it.
   - A **filler** is safe to take out. A **restart** (`medium`) is a repeated phrase: read it; take it out when the second try is the better one, keep it when it is emphasis.
   - Where `take_groups` list near-duplicate takes, keep one. The takes' filler and restart counts are evidence of a clean take, not of a good performance: choose by what is said and how it lands.
   - Keep question and answer together unless the preset says to trim the interviewer. Never end a piece mid-thought.
   - Mark a spot for cutaway footage with a `markers` entry (`at_s`, `name`, `color`); markers are cues, not edits.
   - Leave `handle_s` at its default (0.1 s of room either side of each cut) unless asked.
6. **Write the plan** (JSON). Playback order. A tighten of the whole timeline is one segment with drop filters; a story cut is a list of word ranges.

```json
{
  "fingerprint": "<source_fingerprint>",
  "preset": "interview",
  "format": "horizontal",
  "name": "Interview, tightened",
  "segments": [
    {"words": [0, 8211],
     "drop": [{"kind": "filler"},
              {"kind": "pause", "min_confidence": "high"},
              "c14", [903, 911]],
     "reason": "the whole interview, order kept"}
  ],
  "markers": [{"at_s": 301.2, "name": "B-roll: the shop", "color": "Blue"}]
}
```

   `drop` takes a candidate id, an inclusive word range, or a filter `{kind, min_confidence}` over every candidate inside the segment. A piece can instead be `{"start_s": ..., "end_s": ...}` if both land on word edges. `allow_reuse: true` lets one source play twice (a cold open). `captions: true` writes an SRT beside the project snapshot (the subtitle track is not filled on Resolve 21).
7. **Validate.** `cutmaster_cut_validate_plan(run_id, plan)`. Fix every error and rerun. Warnings (short handles, near-duplicate takes, a retimed clip) go to the user. An empty plan returns the schema and an example. Note the `plan_id`.
8. **Show the review.** `cutmaster_cut_review(run_id, plan)`:
   - If you can publish an artifact from a file, publish the file at `path`. If you can publish an artifact but only from text, call again with `inline=true`.
   - Otherwise call with `format="markdown"` and show it in the chat.
   - Say in your own words what the cut keeps, what it takes out, and what needs a human. **Stop and ask.** Do not build on silence.
9. **Build.** Only after a clear yes: `cutmaster_cut_build(run_id, plan, approved_plan_id=plan_id)`. If the user wanted a change, change the plan, validate and review again: the plan id changes with the plan, so an old approval never builds a new plan. The build makes a **new** timeline; the source is never touched.
10. **Look at the cut.** The reply carries a sheet of frames either side of the first cuts. Look at it: a jump in framing, a cut through a gesture, a flash of the wrong shot. Continue with `cutmaster_review_cuts(timeline=<new id>, first_cut=next_first_cut)` until you have seen every cut or the user says enough. Report what you saw and what you did not look at. If something is wrong, revise the plan and build again as a second new timeline.
11. **Hand over.** Name the new timeline, say the source is unchanged, give the snapshot path, list the report's "needs a human" items.

## Presets

| key | for |
|---|---|
| auto | anything: generic documentary-editor guidance |
| vlog | retention curve, front-load the payoff, keep beats tight |
| product_demo | one beat per feature, no rambling, demo first |
| wedding | breathing room, let ambient silence and music-led beats land |
| interview | preserve conversational cadence, do not rush the subject's pauses; source order |
| tutorial | aggressive on intro and preamble, never rush the steps |
| podcast | conversation-paced, do not fragment question and answer |
| presentation | deliberate, complete thoughts, keep intentional pauses |
| reaction | light touch, let reactions and pauses breathe |
| tightener | surgical: fillers and dead air out, story order kept (pauses from 0.3 s) |
| clip_hunter | self-contained moments for short-form |
| short_generator | 3 to 8 spans into one 45 to 90 s short, jump cuts welcome |

## When it refuses

| code | what to do |
|---|---|
| `STT_NOT_CONFIGURED` | set `DEEPGRAM_API_KEY` for the MCP server |
| `CONFIRMATION_REQUIRED` (cost) | say the estimate; call again with a higher `max_cost_usd` if the user agrees |
| `VFR_SOURCE` | variable frame rate media: transcode to constant frame rate first |
| `PLAN_INVALID` | read the errors; fix the plan |
| `PLAN_CHANGED_SINCE_REVIEW` | the plan changed after the user saw it: review it again |
| `SOURCE_TIMELINE_CHANGED` | the timeline was edited after analysis: prepare again |
| `AMBIGUOUS_SOURCE` | two timelines share the name: rename one |
| `BUILD_FAILED` | the half-built timeline was removed and the current timeline restored; read the reason |

## Limits, stated plainly

- Fluency is not performance, and relevance is your call, not a score: say so when you rank takes.
- V2 and higher video tracks and A2 and higher audio are not carried into the cut from chat.
- A cut is placed at frame precision; word times come from Deepgram and can be a few hundredths of a second off.
- Cuts inside the digest's word times were checked against the transcript, not by ear. Say what you looked at and what you did not.

## What this build cannot do

- If a tool refuses, quote the remediation line its error carries. Do not invent menu paths or UI steps.
- The cut sheet and `cutmaster_review_cuts` use Resolve's native labelled grid, which needs Resolve 21.2 or later; below that they tile frames with ffmpeg and the legend says which frame is in which cell.
- `captions: true` writes an SRT; the subtitle track is not filled on Resolve 21 and later (see `docs/api-limitations.md`).
- Floors for every skill: `docs/skill-build-floors.md`.
