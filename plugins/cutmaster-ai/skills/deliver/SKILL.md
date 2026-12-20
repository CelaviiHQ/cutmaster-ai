---
name: deliver
description: Render and export the current timeline from DaVinci Resolve, then check the file. Use when asked to deliver, render, export or "send out" a timeline, or to produce several formats at once. Accepts a shorthand (h264, h265, prores422hq, youtube, instagram) or a named delivery target. Queues a job, waits for it by job status with stall detection, then verifies the output file exists, has the right duration and, if asked, the right loudness.
---

# /deliver: render, wait, verify

Render the current timeline with minimal friction, and **check the file before saying it is done**. A job at 100% can hold a stub.

If a tool refuses, quote the remediation line its error carries. Do not invent menu paths or UI steps.

Structure adapted from the `resolve-delivery` skill of davinci-resolve-mcp (MIT).

## Usage

```
/deliver [preset] [output_path]
```

`/deliver` (h264 into the exports folder), `/deliver h265`, `/deliver prores422hq /Volumes/Exports/`, `/deliver prores4444 ~/Desktop/final.mov`.

## Preset shorthands

| Shorthand | Format | Codec |
|-----------|--------|-------|
| h264 | mp4 | H.264 |
| h265 | mp4 | H.265/HEVC |
| prores422 | mov | Apple ProRes 422 |
| prores422hq | mov | Apple ProRes 422 HQ |
| prores4444 | mov | Apple ProRes 4444 |
| proxylt | mov | Apple ProRes Proxy |
| dnxhd | mxf | DNxHD |
| dnxhr | mxf | DNxHR |
| tiff | tif | 16-bit TIFF |
| dpx | dpx | 10-bit DPX |
| exr | exr | OpenEXR Half |

Platform names (youtube, tiktok, master, vfx, avid and more) are aliases of delivery targets. `cutmaster_list_delivery_targets` lists the targets with format, codec, raster, audio, QC spec and loudness standard; with `resolve_live` each is marked available or not on this build. `cutmaster_resolve_delivery_target` turns a name into concrete settings. A pair is proved only when it is set.

## Steps

1. **Run `/preflight` first** if the project has not been checked. It finds offline media and a missing render folder before a render finds them for you.
2. **Short path (one timeline, one format).** `cutmaster_quick_deliver(preset, output_path, filename)`: it pins the format and settings, queues one checked job, starts it and reports the job's `state`. Your page, current timeline and render mode are put back.
3. **Step path (when you need the file checked against a target).**
   1. `cutmaster_prepare_delivery_job(target, output_dir, custom_name)` resolves the target, pins it, queues one job and returns it with its QC spec; it does not start it. It refuses if Resolve rejects the format and codec and lists the codecs this machine does offer.
   2. `cutmaster_start_render(job_ids)`. A job is identified by its **id string**; index-based `StartRendering`, `DeleteRenderJobByIndex` and `GetRenderJobStatus(idx)` are no longer supported. It refuses while a render is already running.
   3. `cutmaster_wait_for_render(job_ids, wait_seconds, loudness_standard=...)`. It polls percentage and error and the output folder, never the localised status text. A long render is a series of short calls: when it says `next: "call again"`, call again.
   4. `cutmaster_verify_deliverable(path, target)` checks the finished file field by field (container, codec, raster, frame rate, audio, duration) and, with `check_loudness`, loudness. It never clears a deliverable: `gate` is `review`, and you report the findings.
4. **Several formats.** `cutmaster_batch_deliver(presets=[...])` queues each preset as its own checked job in its own sub-folder; a refused preset is listed in `errors` and the rest go on. For several outputs of one timeline with a per-clip Super Scale (and the values put back afterwards), one tool does it: `cutmaster_deliver_outputs`. If a call is killed, run `cutmaster_restore_clip_overrides`.
5. **Quick Export** (YouTube or Vimeo style presets): `cutmaster_quick_export` starts it, waits up to `wait_seconds`, and answers with the new file checked by ffprobe. Resolve leaves the status at Inactive while it writes, so the file is the answer. Upload is forced off unless `allow_upload`. When time runs out it says `next: cutmaster_quick_export_status`.
6. **Post-render checklist** (report each):
   - the output file exists and its size is above zero (`cutmaster_verify_render_output`; it refuses a job that is not complete);
   - duration is within one frame of the timeline (the tool compares with the job's marks);
   - audio stream present when the timeline has audio;
   - loudness against a named standard if the user asked. The user states the target; `cutmaster_list_loudness_standards` names the standards, and `cutmaster_measure_loudness` measures the file (see `audio`). A dialogue-gated standard is measured but not graded.
7. **Report the rendered file's path and its measured duration**, not "render started".

## If a render does not progress

`IsRenderingInProgress` stays true when a render hangs behind a dialog. `cutmaster_check_render_progress` tells a working render from a hung one by job percentage and output-folder change: `progressing`, `quiet`, `stalled` (nothing changed for `stall_seconds`), `completed`, `failed`. Poll it; do not wait forever. `cutmaster_stop_render` stops it. Say what you saw and ask the user before relaunching anything.

## Traps

| Trap | What to do | Confirmed on |
|---|---|---|
| Scripted MP4 or H.264 renders have stalled in Resolve's background helper on the test Mac; audio-only WAV renders worked | Watch with `cutmaster_check_render_progress`; if it stalls, report it, do not retry in a loop. A ProRes `.mov` render of the same timeline worked. | 21.2.1.7 (api_verification wave 3; docs/api-limitations.md) |
| A job queued with no valid output folder blocks Resolve behind a modal "Render Path Inaccessible" dialog | The tools refuse unless an output folder is known; set `TargetDir` first | 21.2.1.7 |
| A job with `ExportVideo` false, or a format and flag mismatch, never renders and wedges the queue until Resolve is relaunched | Do not set `ExportVideo` false on a video format; check the entry the queue returns | 21.2.1.7 |
| A job at 100% can write a stub; content before the timeline start makes Resolve rewrite marks to one frame that still shows Complete | `cutmaster_verify_render_output` | 21.2.1.7 |
| `JobStatus` is a localised string | Use the tool's `state`, derived from percentage and error | DOC and 21.2.1.7 |
| `FormatWidth`, `FormatHeight`, `FrameRate`, `AudioBitDepth` revert to the timeline's values when the page leaves Deliver | Set them in the same call that queues the job (the prepare tools do) | 21.2.1.7 |
| `GetRenderCodecs` returns `{description: id}` and only the id is accepted | Use the ids; the tools accept display names and map them | 21.0.4 |
| `Project.GetRenderSettings` does not exist | `cutmaster_get_render_settings` reads settings back from a queued job (see `preflight`) | DOC 21.2.1 |
| Subtitles | The pipeline's subtitle-track import is gated off on Resolve 21 and later; `deliver` does not promise burned-in or sidecar subtitles from a pipeline run. Render keys `ExportSubtitle` and `SubtitleFormat` were inert on 19.x; not re-verified on 21 | docs/api-limitations.md |
| Render settings `RenderAtSourceResolution`, `DisableSizingAndBlankingOutput`, `FlatPass` | Exist from 21.2.1 only; handles, full extents and data burn from 21.0.4 | DOC 21.2.1 |

## A vertical version of a landscape timeline

Rendering a 16:9 timeline into a 9:16 preset letterboxes it. Build the vertical timeline first with the `reframe` skill (`cutmaster_auto_reframe`: a plan to look at, then a new 1080x1920 timeline), then deliver that timeline here.

## What this build cannot do

- The non-blocking Quick Export status (`cutmaster_quick_export`, `cutmaster_quick_export_status`) needs Resolve 21.1.1 or later.
- Audio codec and format lists (`cutmaster_get_audio_render_codecs`, `cutmaster_get_audio_render_formats`) each needs Resolve 21.1 or later.
- `cutmaster_get_render_settings`: render settings are read back from a queued job, because `Project.GetRenderSettings` does not exist on any build.
- Free edition: no scripting.
- Measured traps: `docs/api-limitations.md`; floors: `docs/skill-build-floors.md`.

Deliverable: the path of the rendered file, its measured duration and (if asked) loudness, and what was not checked.
