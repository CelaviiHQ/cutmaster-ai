---
name: review
description: Review the current timeline with editorial feedback. Use when asked to review, critique or check pacing, structure, transitions, audio or continuity of a cut. Looks at the frames either side of every cut before it says anything about the picture (no frames, no review), measures pacing in code, sends only metadata to the critique model, and tells the user what left the machine. Offers markers for what it finds; it never edits the cut.
---

# /review: frames first, then opinion

Editorial feedback on the current timeline. **No frames, no review:** a judgement about cuts, continuity or flow needs the frames either side of each cut in front of you. Metadata alone (clip names, durations, markers) can describe pacing; it cannot see a jump cut.

If a tool refuses, quote the remediation line its error carries. Do not invent menu paths or UI steps.

## Usage

```
/review [focus]
```

`/review`, `/review pacing`, `/review structure`, `/review continuity`.

## Steps

1. `cutmaster_get_current_timeline` confirms a timeline is active.
2. **Show gaps before cutting.** `cutmaster_list_timeline_items` per track: report gaps and overlaps, very short clips and transitions before anything else. This is what a reviewer sees first, and the review is of the timeline as it is.
3. **Look at the cuts.** `cutmaster_review_cuts` returns the frames either side of each video-track cut as one image (outgoing, then incoming) for you to look at. It sends nothing to Google. It stops when it returns no frames: then say you cannot review the picture, and do not infer one from metadata. One call shows at most `max_cuts` within a 48-cell cap; continue with `next_first_cut` until you have seen every cut or the user says enough. Report what you saw and what you did not look at. Cuts come from clips that meet; gaps and transitions are listed in the legend as not a cut.
4. **Hand off to the cut reviewer** when the plugin ships the `cut-reviewer` agent: it judges frames and refuses when it has none. Otherwise do steps 3 and 5 yourself.
5. **Continuity and rhythm.**
   - **Cuts inside one clip.** A flattened export, a render of an earlier cut or a screen recording can hold edits the timeline list cannot show. `cutmaster_find_shot_cuts(source=<item id>)` starts a background job (read the result with `cutmaster_job_status`) that finds where the shots change inside the item, with a confidence each and the record frame (`timeline_frame`); it reads the file and changes nothing (Resolve's own scene-cut detection splits the clip on the timeline, which is a different job and needs the user's say-so). It needs the `[shots]` extra. It judges the picture, so a flash or a fast whip can read as a cut: look at the frames (step 3) before you report a low-confidence one, and say it is a detector's finding. Rows with `kind: "jump"` are jump cuts (the picture jumps inside one continuous shot, a piece taken out): flag them with a marker (`cutmaster_add_timeline_markers`), never edit them out; a jump in a nearly static shot can still be missed, and `model="transnetv2"` never labels jumps. A transition row also has a `transition` name (dissolve, wipe, push, slide, zoom, fade, doorway).
   - `cutmaster_visual_continuity_check` builds one contact sheet per 8 cuts and sends each sheet to Gemini; arithmetic checks (same clip back to back, clips under 12 frames, durations far from the median) run in code and never reach the model. Run it with `dry_run` first: it counts cuts, sheets and images and names the model without sending anything. Each cut comes back as none, jump, continuity, mismatch or flash with the evidence and a confidence. Evidence and flags only.
   - `cutmaster_timeline_critique(focus)` measures pacing in code first (monotony, breaks with no marker near them, cuts per minute) and gives it to the model as "Measured, not judged"; the result carries it as `rhythm`. It sends clip names, durations and marker notes to Google Gemini. It does not look at the picture.
6. **Say what left the machine.** The result's `data_sent` field names what was sent to Google (or that nothing was). Quote it. Needs `GEMINI_API_KEY` for the Gemini routes; the frame route needs no key.
7. **Markers.** If the user wants them, `cutmaster_suggest_markers` proposes frames, colours and notes (it adds nothing; unknown colours, out-of-range or repeated frames are listed under `rejected`). Offer to add with `cutmaster_add_timeline_marker` and add only what the user accepts.
8. **Word-level editing and spoken search** are not review. Point to the transcription tools (`media-analysis`) and the `tighten` and `cut` skills.

## Review aspects

| Focus | What it checks |
|-------|---------------|
| pacing | Clip durations, rhythm, cuts per minute (measured in code first) |
| structure | Scene order, act breaks, flow |
| transitions | Cut types, gaps, hard cuts vs. dissolves |
| audio | Audio track usage, sync, gaps |
| continuity | Jump cuts, repeated clips, naming patterns, and the frames themselves |
| (empty) | All of the above |

Structure and story are judgements: say they are yours, not measurements.

## Traps

| Trap | What to do | Confirmed on |
|---|---|---|
| The review image is the full timeline composite, not the single track | State it when a higher track covers the one you are reviewing | 21.2.1.7 |
| On 21.1 and later transitions are items in the list | Cut detection uses clips that meet; read the legend | 21.2.1.7 |
| `cutmaster_find_shot_cuts` finds more or fewer cuts than the timeline shows | A dissolve comes back as one `dissolve` event (`start`, `end`, `frame` in the middle, `transition` its kind), not as a cut; `kind: "jump"` is a jump cut; confidence under 0.7 needs a look at the frames | measured on a 2,250-frame test file |
| A critique from metadata | It cannot see the picture; do not present it as a frame review | 21.2.1.7 |
| A tool that sends data off the machine | Quote `data_sent` | 21.2.1.7 |

## What this build cannot do

- The frame review uses Resolve's native labelled grid (`cutmaster_review_cuts`, `cutmaster_visual_continuity_check`, `cutmaster_contact_sheet`: each needs Resolve 21.2 or later for it, via `ExportThumbnails`). Below 21.2 the tools tile frames with ffmpeg and the legend says which frame is in which cell; if frames cannot be exported at all the tool says so and the review stops.
- Single-frame export (`cutmaster_capture_frame`, `cutmaster_export_current_frame`) needs Resolve 21.1.2 or later; below that the still route is used or the tool reports it cannot.
- Free edition: no scripting. Measured traps: `docs/api-limitations.md`; floors: `docs/skill-build-floors.md`.

## Requirements

`GEMINI_API_KEY` for the model-backed checks; a timeline with clips.

Deliverable: what you looked at, what you did not, the findings with evidence, what left the machine, and markers only if accepted.
