---
name: audio
description: Measure and mix audio for a DaVinci Resolve timeline. Use when asked to check or set loudness, hit a loudness target, isolate voice, level or normalize clips, duck music under dialogue, plan a rough mix from stems, or verify a render's audio. Rough mix first, plan and measure before applying, the user states the target, and the number shipped is measured on the rendered file.
---

# /audio: measure, plan, then apply

Audio work in order: **rough mix before anything else**, plan and measure before applying, loudness contracts, a silence gate. The loudness target is the user's to state (platforms differ; an ad, a streaming master and a web upload do not share one number). Ask for it; do not assume one.

If a tool refuses, quote the remediation line its error carries. Do not invent menu paths or UI steps.

Structure adapted from the `resolve-audio` skill of davinci-resolve-mcp (MIT).

## Steps

1. **Orient.** `cutmaster_audio_boundary_report` lists the build, which audio methods exist, the AI Speech Generator's status, each audio track's sub type, enabled and locked state, item counts and voice isolation, and the limits the API has. `cutmaster_get_audio_track_info` has the per-track rows.
2. **Get the target.** `cutmaster_list_loudness_standards` names the targets (LUFS, tolerance, true-peak ceiling, whether a verdict can be given). A custom target is always allowed. A dialogue-gated standard returns a measurement and a note, never a verdict from a full-programme number.
3. **Rough mix from stems (ffmpeg, no Resolve).** `cutmaster_plan_mix` measures every stem, sets dialogue and music-bed gains and finds ducking windows. It renders nothing. Inspect `skipped` and `duck.gate_unusable`: a gate that finds no silence, or only silence, invents no windows; pass a `gate_db` that suits the material. Then `cutmaster_render_mix` writes a **new** versioned folder of stems, `reference-mix.wav` and `levels.json`, and reports the loudness it achieved, measured on the file. It refuses a folder that already holds files, because Resolve caches a loaded file: always write a new versioned folder.
4. **Measure what exists.** `cutmaster_measure_loudness` on a file or a render (ffmpeg ebur128: integrated LUFS, loudness range, true peak). It never calls Resolve. `cutmaster_measure_loudness_sections` splits a file into named sections and flags a close that sits too far under the body. `cutmaster_measure_level_under_events` checks whether a take already carries a sound effect before you place one.
5. **Resolve's own analysis, before render.** `cutmaster_analyze_audio_levels` needs Resolve 21.1.2 or later: integrated LUFS and true peak of each audio clip as placed. The clip's gain counts, and a mono file on a stereo track reads 3 dB louder than the file itself. It is a pre-render check, not a deliverable verdict.
6. **Apply, then read back.** Pick one:
   - `cutmaster_normalize_audio_level` (needs Resolve 21.1 or later; modes from `cutmaster_get_normalize_audio_modes`, which also needs Resolve 21.1 or later). It writes each clip's `AudioVolume`; `previous` holds the old values. Peak modes take dBFS; only `ITU-R BS.1770-1`, `ITU-R BS.1770-4` and `TencentVideo` honour a loudness target, the others normalize to their own fixed target.
   - `cutmaster_set_audio_clip_level` (needs Resolve 21.1 or later): gain and pan of one clip, read back.
   - `cutmaster_apply_fairlight_preset` (needs Resolve 20.2.2 or later): replaces the timeline's mixer state and Resolve has no undo for it; the result says `verified: null` because the preset cannot be read back. `cutmaster_get_fairlight_presets` (needs Resolve 20.2.2 or later) lists names; on 21.2.1.7 it returned none, so a preset must first be saved in the Fairlight UI.
   - Track faders: Resolve's API has no track-level volume. `cutmaster_set_audio_track_volume` is deprecated and always raises; use the clip level.
7. **Voice isolation.** `cutmaster_voice_isolation` (needs Resolve 20.1 or later) sets it on a track through `SetVoiceIsolationState` and reads it back; a refusal or a differing readback raises. `cutmaster_set_item_voice_isolation_state` and `cutmaster_get_voice_isolation_state` (both need Resolve 20.1 or later) work per clip and per track. Amounts outside 0 to 100 are refused here because Resolve clips them silently, and a disabled clip stores no amount (it reads 0).
8. **Verify the deliverable.** Render, then `cutmaster_measure_loudness` on the output file, with the standard from step 2. Say which route measured the number: Resolve's analysis (step 5) or the file (step 4). They are not interchangeable.

## Cut to music (beats and bars)

`cutmaster_detect_beats` reads tempo, beat times, bar starts and a confidence from a music file, a pool clip or a music item on the timeline; it writes nothing and needs `pip install 'cutmaster-ai[beats]'` (librosa, ISC licence, no model weights). `cutmaster_mark_beats` puts timeline markers on the beats or the bar starts of a music item and reads them back.

1. **Detect first.** Pass the music item's id: the part of the file it shows (in and out offsets, speed) is analysed and `beat_frames` are timeline-relative marker frames. Say the tempo and `confidence` (about 0.95 for steady music; under 0.5 means no clear beat). If `tempo_bpm` is half or double what the user hears, use `tempo_alternatives` or pass `bpm_hint`. **Read `notes` before trusting the score:** `confidence` rates the beats found, so it stays high when beats are missing. A note that the first beat is far from where the audio starts means a quiet or beatless intro (no beats are reported there) or missing beats; check the first and last beat by ear. If the tempo changes in the music, a clear change (100 to 130 BPM) is followed and shown in `tempo_segments` with approximate change points; a short or gradual change is not, and a note says when the tempo looks unsteady: analyse each part with `bpm_hint` and `window_start_s`/`window_end_s`.
1b. **MP3s.** An MP3 with LAME encoder delay plays in Resolve about 47 ms (48 kHz) or 51 ms (44.1 kHz) later than ffmpeg decodes it; for an item or clip the beats include that and `resolve_offset_s` says how much (a bare file path is in ffmpeg's time and a note says so). MP3s without the header, AAC and WAV have none. If the offset matters to the cut or looks wrong, use a WAV or AAC copy.
2. **Treat bar starts as a suggestion.** librosa has no downbeat tracker; `downbeat_source` is `heuristic` and one real track came out one beat off. Ask the user for one known bar start (a drop, a downbeat they hear) and pass it as `downbeat_at_s` (source seconds): that fixes which beat starts a bar. Later bars follow the detected beats, so a missed beat, a tempo change or an odd bar moves them; check a bar well after the anchor by ear.
3. **Mark.** `cutmaster_mark_beats` with `which="beats"` (or `"downbeats"`), `every` for every Nth, `from_s` and `to_s` for a range (seconds from the timeline start), `downbeat_color` to tell bar starts apart. Run `dry_run` first on a long track; one call writes at most 500 markers and analyses at most 15 minutes (use `from_s` and `to_s`). A frame that already holds a marker is skipped and listed in `skipped_existing`; check `verified` and `added`.
4. **Size an edit to the beat.** An insert of N whole beats is `round(N * 60 / tempo_bpm * fps)` frames; cut on `beat_frames`.

The first analysis after an install compiles librosa's numba code and can take about 25 s.

## Which loudness route

| Route | Measures | When |
|---|---|---|
| `cutmaster_measure_loudness` (ffmpeg) | a file or a render | the number that ships; works with Resolve closed |
| `cutmaster_analyze_audio_levels` (Resolve) | one clip as placed | a quick pre-render check; needs Resolve 21.1.2 or later |
| `cutmaster_normalize_audio_level` (Resolve) | writes gain to hit a target | when the user wants Resolve to do the gain; needs Resolve 21.1 or later |

## Traps

| Trap | What to do | Confirmed on |
|---|---|---|
| Silence gate fixed at one level | A fixed gate is a weak point. Pass `gate_db` for the material and read `duck.gate_unusable`. | ffmpeg 8.1 (api_verification, L6) |
| Digital silence or a window under 0.4 s reads -70 LUFS | Only the analysed length tells silence from a quiet file; a silent file's true peak is `-inf` | ffmpeg 8.1 (api_verification, L6) |
| A mono file split to stereo reads 3 dB different | State the channel layout you measured | ffmpeg 8.1 (api_verification, L6) |
| Overwriting a stem in place | Resolve may keep playing the old audio from its cache. Write a new versioned file and import it as a new pool item. | 21.2.1.7 (mixed result: seen once, not reproduced the second time) |
| A WAV import freezes the project frame rate | Source frames of an audio item count in the media's own rate, not the timeline's | reported by upstream; the tool docs say so; not separately verified here |
| Audio-only render of a timeline with no audio items | The job stays at "Ready for background render" and wedges the render queue until Resolve is relaunched. Check `cutmaster_get_audio_track_info` for items first. | 21.2.1.7 (api_verification wave 3) |
| The audio-only preset from the Edit page | The load returns True and changes nothing; the Deliver page is needed | 21.2.1.7 |
| `cutmaster_insert_audio_at_playhead` | The destination is whichever track is selected in Resolve and Resolve has returned False for generated media; check `verified` | 21.2.1.7 |
| Dialogue-gated standards (Netflix, Disney 5.1+) | Measured but not graded from a full-programme value | ffmpeg 8.1 |
| Scripted MP4 or H.264 renders | They can stall in Resolve's background helper on the test Mac while audio-only WAV renders work. Poll `cutmaster_check_render_progress` and do not wait forever. | 21.2.1.7 (api_verification wave 3) |

## What this build cannot do

- No track fader volume on any build; use clip level and normalize.
- Voice isolation needs Resolve 20.1 or later; native loudness analysis needs Resolve 21.1.2 or later; the normalizer needs Resolve 21.1 or later; Fairlight presets need Resolve 20.2.2 or later.
- `Timeline.EnableVoiceIsolationState` does not exist; the working call is `SetVoiceIsolationState`.
- Free edition: no scripting. Everything here that calls Resolve needs Studio; the ffmpeg tools do not.
- Measured traps and floors: `docs/api-limitations.md`, `docs/skill-build-floors.md`.

Deliverable: the target the user stated, the measured number on the shipped file, the route that measured it, and what was changed and read back.
