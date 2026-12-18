---
name: assembly
description: Assemble a timeline from media pool clips. Use when asked for a rough cut, first cut, assembly, selects timeline or "make me a timeline" from a bin or a list of clips. Probes media first, builds from a plan or a bin with the right tool, proves what was placed, and reviews with a contact sheet. The deliverable is a timeline, not a rendered video; no titles, effects or grading unless asked.
---

# /assembly: build a timeline from clips

Creates a timeline from media pool clips and proves what landed on it. **The timeline is the deliverable, not a finished video.** When the user wants a story cut from the footage (the editorial calls made for them), this is only Stage 0 of the `cut` skill: build the source timeline here, then continue there. Do not add titles, captions, effects, transitions, music or grading unless asked: styling is the editor's work and is usually thrown away.

If a tool refuses, quote the remediation line its error carries. Do not invent menu paths or UI steps.

Structure adapted from the `resolve-rough-cut` skill of davinci-resolve-mcp (MIT). Traps enter this skill only with a build we confirmed them on, or are labelled.

## Usage

```
/assembly <timeline_name> [--bin <path>] [--clips <names>] [--tracks 2v 4a]
```

## Steps

1. **Probe before importing.** `cutmaster_get_clip_info` gives `fps` (never assume 24), `start_tc` and sample rate for a pool clip; `cutmaster_detect_vfr` checks a media file for variable frame rate. Two things routinely differ from what filenames suggest: the real frame rate and rotation. Report mixed frame rates before building.
2. **Get the media into the pool.** `cutmaster_import_media` (or `cutmaster_ingest_media`, see `ingest`) puts files into a named bin, checks each item's parent bin and puts the current bin back. Raw `ImportMedia` lands in whichever bin is current and returns nothing useful; use the tool.
3. **Pick the builder.**

   | Situation | Tool |
   |---|---|
   | A planned build with tracks, source ranges and record positions | `cutmaster_build_timeline_from_plan` (then `cutmaster_compare_timeline_to_plan` after others edit) |
   | Ad-hoc ranges of one or more clips | `cutmaster_append_subclips_with_ranges` on a new timeline |
   | Clips in the order given, one step | `cutmaster_quick_assembly` (names or ids) |
   | Everything in a bin, with a track layout | `cutmaster_assembly_from_bin` |
   | Clips only, Resolve's placement | `cutmaster_create_timeline_from_clips` |
   | Add to an existing timeline's end | `cutmaster_append_clips_to_timeline` |

   `cutmaster_build_timeline_from_plan` takes `{timeline, bin?, start_timecode?, video: [...], audio: [...]}` with entries `{file | id, track, in, out, rec, media?, track_name?}`. `in` and `out` are source frames and **`out` is exclusive**; `rec` counts from the timeline start. It refuses an existing timeline name, refuses overlaps on a track up front, places everything in one append, saves, and compares each entry with what the timeline holds. A mismatch raises and the error carries a `manifest` to undo the build.
4. **Use a unique name.** Resolve refuses a duplicate timeline name; builds below 21.2.1 can block on a modal dialog for it. The tools refuse an existing name before calling Resolve.
5. **Read the proof.** Each tool proves placement from the tracks after saving, not from Resolve's return value. Report `appended` against `requested`, any `short`, `errors` and `warnings`, and the mixed-rate durations the result lists. If the append fails the new empty timeline is left in place and the error says so; tell the user.
6. **Review with a contact sheet, not frame by frame.** `cutmaster_contact_sheet` over the timeline (up to 48 cells in one image, labelled on Resolve's native grid when it needs Resolve 21.2 or later, with an ffmpeg tile and a legend below that). Looking at 48 frames in one image costs far less than 48 captures. Use `cutmaster_capture_frame` for one frame at native size. The `review` skill covers cut review.
7. **Report**: timeline name, clip count, track layout, anything not found or skipped, and what you did not check.

## Traps

| Trap | What to do | Confirmed on |
|---|---|---|
| `end` frame is exclusive: duration is end minus start | Plan with `out` exclusive; `GetEndFrame` is exclusive too | 21.2.1.7 |
| A clip at another frame rate places `floor(N * timeline_fps / clip_fps)` frames (144 frames of 24 fps media on a 23.976 timeline place 143) | Expect the shorter length; the result lists `mixed_rate_durations`. Do not plan frame-exact on mixed-rate media. | 21.2.1.7 |
| `GetLeftOffset` counts timeline frames on mixed-rate items | Read source ranges with the source-frame getters, not the offset | 21.2.1.7 |
| `CreateTimelineFromClips` does not need the clips' bin to be current | It builds either way; files the new timeline's pool item in the clips' bin | 21.2.1.7 |
| `AddSubFolder` makes the new bin current | Tools restore the current bin; raw scripts must | 21.2.1.7 |
| Clips with the same name in different bins | Address by unique id; a bare name raises `AMBIGUOUS_ADDRESS` listing both | 21.2.1.7 |
| Appending a subtitle pool item aborts Resolve 21 and later | The tools refuse it; never append an imported SRT item | reported by upstream on 21.1.2 and 21.0.3; refusal is in our guard |
| A WAV import freezes the project frame rate | Source frames of audio count in the media's own rate | reported by upstream, not yet verified here |
| `CreateTimelineFromClips` and `AppendToTimeline` take clip-info dicts; the list-of-clips forms are deprecated | Our tools use the dict forms | DOC 21.2.1 |
| `AppendToTimeline` with frame ranges crashed for OGraf and Lottie clips | Fixed in 21.1.2; below that, do not range-append them | DOC 21.2.1 |
| A timeline imported from a file changes project settings unless told not to | See `conform` | DOC 21.2.1 |
| A subtitle track | The pipeline's subtitle-track import is gated off on Resolve 21 and later; do not promise one | docs/api-limitations.md |

## What this build cannot do

- Resolve's native labelled thumbnail grid needs Resolve 21.2 or later; `cutmaster_contact_sheet` falls back to ffmpeg tiles below it.
- `cutmaster_capture_frame` needs Resolve 21.1.2 or later to leave the playhead and page alone.
- Linked audio and the track layout come from Resolve: `CreateTimelineFromClips` has no track or media-type field, so `cutmaster_assembly_from_bin` adds empty tracks and names them; it does not place clips on them.
- Free edition: no scripting. Measured traps: `docs/api-limitations.md`; floors: `docs/skill-build-floors.md`.

Deliverable: a named timeline with a verified clip list, the proof from the tool, and a contact sheet you looked at.
