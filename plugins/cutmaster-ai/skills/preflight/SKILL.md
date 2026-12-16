---
name: preflight
description: Pre-render checklist for the open project and timeline. Use before delivering or when asked to check that a timeline is ready to render. Verifies a project and timeline are open, media is online, the timeline has no empty or mixed-rate surprises, the render format and output folder are set (settings are read back from a queued job), markers are clear and the build supports what the delivery needs. Read-only apart from one queued job it deletes again; reports pass, warn or fail per check.
---

# /preflight: pre-render checklist

Run a comprehensive check on the current project and timeline before rendering. Report each check as pass, warn or fail with the evidence. Nothing is rendered and no media is changed.

If a tool refuses, quote the remediation line its error carries. Do not invent menu paths or UI steps.

## Usage

```
/preflight
```

## Checks, in order

### 1. Project and build
- `cutmaster_get_current_project` and `cutmaster_get_current_timeline`: a project is open and a timeline exists. If not, stop and say so.
- `cutmaster_get_version`: the build and `unavailable_on_this_build`. State the build, and which tools in this delivery need a floor the build does not clear (see the floors in "What this build cannot do").

### 2. The linter
- `cutmaster_project_lint`: graded findings, most severe first. It checks no project or timeline, mixed frame rates, empty timelines, no render format, unmanaged colour science, offline media, and delivery readiness (a queued job's folder missing, a render already running, no known output folder, Magic Mask nodes). `ok` is true when nothing is an error. Report counts and the errors.
- If this timeline came from a conform, also `cutmaster_conform_lint` (gaps, overlaps, reused source ranges, effects that do not survive interchange). Report its `not_checked` list: a rule with no data is not a pass.

### 3. Media
- `cutmaster_verify_timeline_media`: every item online. Name each offline or unlinked item with its unique id. `unlinked` (no pool item) is not `missing` (file absent); a foreign-OS path is its own bucket.
- Mixed frame rates in the pool: `cutmaster_list_clips` gives `fps` per clip; a mix is a warning, with the frame-length consequence in the `assembly` skill.

### 4. Timeline structure
- `cutmaster_list_timeline_items` for video track 1 and any other used track: items exist; flag very short clips (under 2 frames) and gaps. Items carry a `kind` (clip, transition, generator, subtitle); on Resolve 21.1 or later transitions appear in the list, so use ids, not positions.

### 5. Render configuration
- `cutmaster_get_render_format_and_codec`: report the format and codec.
- `cutmaster_get_render_settings(target_dir=...)`: **render settings come from a queued job, not from the project.** `Project.GetRenderSettings` does not exist on any build, so the tool adds a job, reads its entry from the job list and deletes it again; the queue is left as it was. It queues only when an output folder is known (`target_dir`, or the folder of a job already in the queue), because a job with no valid output folder blocks Resolve behind a modal "Render Path Inaccessible" dialog. Without a folder it returns format, codec and mode with a reason. Check `TargetDir` is set and writable and that resolution matches the project. `CustomName` cannot be read back or cleared, and keys listed in `not_readable` are not in the job entry at all: say so rather than reporting them.
- State the build for render-setting keys that need one: `ExportSubtitle` and `SubtitleFormat` need 20.2; handles, full extents and data burn need 21.0.4; `RenderAtSourceResolution`, `DisableSizingAndBlankingOutput` and `FlatPass` need 21.2.1.
- Audio render lists (`cutmaster_get_audio_render_codecs`, `cutmaster_get_audio_render_formats`): each needs Resolve 21.1 or later.
- A render already in progress is an error for a new one: `cutmaster_is_rendering`, and for a stalled one `cutmaster_check_render_progress`.

### 6. Audio
- `cutmaster_get_audio_track_info`: an audio-only deliverable needs audio items on the timeline (an audio-only render of a timeline with none wedged the render queue).
- If the user states a loudness standard (`cutmaster_list_loudness_standards`), say that loudness is measured on the **rendered file** by `cutmaster_measure_loudness` after the render (see `audio` and `deliver`); preflight cannot pass it beforehand. `cutmaster_analyze_audio_levels` (needs Resolve 21.1.2 or later) is a pre-render estimate only.

### 7. Markers
- `cutmaster_get_timeline_markers`: report Red markers (issues) and any "TODO" or "FIX" notes; markers outside the timeline are listed under `out_of_range`.

### 8. Captions
- Do not promise a subtitle track. The pipeline's subtitle-track import is gated off on Resolve 21 and later; an SRT is written instead. If the delivery needs burned-in or sidecar subtitles, say it must be set up by hand and verify the output.

### 9. Summary
- Print: X checks passed, Y warnings, Z failures, and the evidence for each.
- All clear: "Ready to render. Use /deliver to start."
- Otherwise list each issue with the fix the tool's remediation gave.

## Traps

| Trap | What to do | Confirmed on |
|---|---|---|
| `Project.GetRenderSettings` does not exist | Read back from a queued job (above) | DOC 21.2.1 |
| `AddRenderJob` with no valid folder blocks Resolve behind a modal | Never queue without a known output folder | 21.2.1.7 |
| `CustomName` and a cleared `TargetDir` cannot be read back | State the limit | 21.2.1.7 |
| `IsRenderingInProgress` stays true behind a dialog | Use `cutmaster_check_render_progress` | 21.2.1.7 |
| Scripted MP4 or H.264 renders have stalled in Resolve's background helper on the test Mac | Tell the user to expect to watch it; audio-only WAV rendered | 21.2.1.7 (api_verification wave 3) |
| Colour-science writes refuse after the Fusion page has loaded | `cutmaster_set_color_science_mode` refuses; `acknowledge_trap=true` accepts the risk of freezing Resolve | 21.2.1.7 |
| Mixed frame rates | Warn; lengths floor at the timeline rate | 21.2.1.7 |

## What this build cannot do

- Reading render settings: `cutmaster_get_render_settings` works by reading back from a queued job; `Project.GetRenderSettings` is not available on any build.
- `cutmaster_get_version` and `cutmaster_project_lint` need nothing special; the render key and audio list floors above need the builds stated.
- Free edition: no scripting. Measured traps: `docs/api-limitations.md`; floors: `docs/skill-build-floors.md`.

Deliverable: the checklist with pass, warn or fail per check, and the evidence behind each.
