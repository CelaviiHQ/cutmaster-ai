---
name: media-analysis
description: Read and understand source footage without changing it. Use when asked what is in a clip or timeline, to look at frames, transcribe, describe shots, read on-screen text, check for variable frame rate, find slates, classify audio, or run Resolve's own AI analysis (IntelliSearch, slate, audio classification). Routes to frame capture and contact sheets first (nothing leaves the machine), then transcript, then Gemini-backed description, then Resolve's AI operations. Analysis only.
---

# /media-analysis: analyze, never modify

**The first rule: analyze, never modify source media.** Do not transcode, convert, proxy, relink or rewrite a source file. Outputs go to new files, sidecars and new timelines. A tool that generates media (`cutmaster_remove_motion_blur`, `cutmaster_generate_speech`) writes a new pool item and leaves the source; say so and ask first.

If a tool refuses, quote the remediation line its error carries. Do not invent menu paths or UI steps.

This skill is a router. It points at the tools and their traps; `cutmaster_describe_tool` has each tool's full text.

Structure adapted from the `resolve-media-analysis` skill of davinci-resolve-mcp (MIT).

## Route, in this order

Pick the cheapest route that answers the question, and name what leaves the machine before you use it.

| Question | Route | Leaves the machine? |
|---|---|---|
| What does this frame look like? | `cutmaster_capture_frame` (one frame, native size) | No. You look at the image yourself. |
| What happens across this range? | `cutmaster_contact_sheet` (up to 48 cells, one image) | No |
| What is in this clip file? | `cutmaster_contact_sheet` with `path`, or `cutmaster_export_clip_thumbnails` | No |
| Are the cuts clean? | `cutmaster_review_cuts` (see `review`) | No |
| Is the media variable frame rate? | `cutmaster_detect_vfr` on the file | No |
| What was said, with word times? | Resolve's transcript (below), or `cutmaster_cut_prepare` (Deepgram) | Audio goes to Deepgram on the second route only |
| A written description of the shot | `cutmaster_describe_shot`, `cutmaster_analyze_frame`, `cutmaster_ocr_frame` | One frame goes to Google Gemini; needs `GEMINI_API_KEY` |
| Slates, faces, audio kind | Resolve's AI operations (below) | No, they run inside Resolve |

**Host vision first.** `cutmaster_capture_frame` and `cutmaster_contact_sheet` return an image you look at with your own model. They need no Gemini key. With no `GEMINI_API_KEY` set, the route still completes: look at the frames and describe them yourself. The Gemini-backed tools are for when the user wants a stored written description; they refuse without the key and say so.

Frame tools read the viewer's processed output, so grade, Fusion and titles are in the picture. `cutmaster_capture_frame` needs Resolve 21.1.2 or later to leave the playhead and page alone. `cutmaster_contact_sheet` uses Resolve's own labelled grid when it needs Resolve 21.2 or later and tiles frames with ffmpeg below that (the legend says which frame is in which cell). `cutmaster_export_clip_thumbnails` needs Resolve 21.2 or later and has no fallback.

## Transcripts

1. `cutmaster_transcription_capabilities` first: edition, build, which transcription methods exist, installed Extras packages, and the status of the first clip in the current bin. It runs nothing.
2. `cutmaster_transcribe_clip` or `cutmaster_transcribe_folder` (Studio). Since 21.1.1 the Resolve call only queues the job, so the tool polls for up to `wait_seconds`. When the wait runs out the result is `{done: false, status}` and the job keeps running in Resolve: say "started", not "done", and poll again. Polling the job status needs Resolve 21.1.1 or later. A second transcription while one runs is refused: the status is project wide.
3. Read it with `cutmaster_get_clip_transcription` (needs Resolve 21.1 or later): segments with source-timecode times, speaker and words. `frames=true` adds file-relative frames. Below 21.1 only a truncated preview exists, flagged `truncated`.
4. A transcript made elsewhere (Deepgram) can be stored on a clip with `cutmaster_set_clip_transcription` (needs Resolve 21.1.2 or later). It replaces an existing transcript: pass `confirm=true` only after asking.
5. There is no language argument: the language is the project's Speech Recognition setting.

Timeline-level transcription with word times through Deepgram or Gemini is `cutmaster_transcribe_timeline`; the audio leaves the machine for the provider you pick.

## Resolve's AI operations

These run inside Resolve Studio and send nothing to a cloud service from here. Each can fail with a string instead of a bool when its Extras package is missing.

| Tool | What it does | Notes |
|---|---|---|
| `cutmaster_analyze_intellisearch` | face and content index of a clip or bin | needs Resolve 21.0 or later; needs the "AI IntelliSearch" Extras pack |
| `cutmaster_analyze_slate` | marks each slate with a duration marker | needs Resolve 21.0 or later; same pack; non-blocking since 21.1.1 (the tool polls) |
| `cutmaster_classify_audio` | Dialogue, Music, Effect on a clip's `Category` | needs Resolve 21.0 or later; no pack |
| `cutmaster_clear_audio_classification` | back to Uncategorized | needs Resolve 21.0 or later |
| `cutmaster_remove_motion_blur` | renders deblurred copies | needs Resolve 21.0 or later; blocks the scripting bridge |
| `cutmaster_generate_speech` | text to a WAV in the pool | needs Resolve 21.0 or later; needs the "AI Speech Generator" pack |

`cutmaster_list_extras_packages` (needs Resolve 21.2 or later) says which packs are installed. If one is missing, say which and that the user installs it from Resolve's Extras Download Manager; `cutmaster_install_extras_package` (needs Resolve 21.2 or later) queues a download of gigabytes, so it needs `confirm=true` and the user's yes.

## Traps

| Trap | What to do | Confirmed on |
|---|---|---|
| `cutmaster_remove_motion_blur` blocks Resolve while it runs (about 3.3 s per frame at the default 1920x1080, 0.35 s with source resolution) | It refuses when the frames in scope would block longer than `max_blocking_seconds` (default 120). Narrow the range with marks, set `RenderAtSourceRes`, or raise the limit on purpose. Output lands under `~/DaVinci Resolve Media/<project>/Renders`. | 21.2.1.7 |
| Transcription status `Complete` stays after the job | `Complete` means idle, not "this clip is done"; read the clip's own `Transcription Status` | 21.2.1.7 |
| Slate analysis colour argument | A plain colour name returns False here; the tool sends the live `MARKER_*` constant | 21.2.1.7 (docs/api-limitations.md) |
| Missing Extras pack | Some calls return a string reason instead of False | 21.0.2.4 (docs/api-limitations.md) |
| Clip with no audio | Classification and transcription skip it; the result lists it | 21.2.1.7 |
| Scene-cut detection and subtitle creation are non-blocking | `cutmaster_detect_scene_cuts` and `cutmaster_create_subtitles_from_audio` need Resolve 21.1.1 or later to poll; `cutmaster_get_timeline_ai_job_status` reads the last job without starting one | 21.2.1.7 |
| Subtitle track import from the pipeline | Gated off on Resolve 21 and later (appending a subtitle item aborts Resolve); an SRT is written instead | see docs/api-limitations.md |

## What this build cannot do

- The Resolve AI operations need Resolve 21.0 or later, as in the table; below that the tool refuses with the floor.
- Polling transcription, subtitle and scene-cut jobs (`cutmaster_transcribe_clip`, `cutmaster_transcribe_folder`, `cutmaster_create_subtitles_from_audio`, `cutmaster_detect_scene_cuts`, `cutmaster_get_timeline_ai_job_status`) needs Resolve 21.1.1 or later; below it the call blocks and its result is final.
- A transcript read needs Resolve 21.1 or later; a transcript write needs Resolve 21.1.2 or later.
- On the free edition there is no scripting; everything here needs Studio.
- Measured traps and floors: `docs/api-limitations.md`, `docs/skill-build-floors.md`.

Deliverable: what you looked at (frames, ranges), what each route returned, what left the machine, and what you could not check.
