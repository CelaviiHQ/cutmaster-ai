### Added

- Loudness QC of files, measured with ffmpeg `ebur128` and never through Resolve (they work with Resolve closed): `cutmaster_measure_loudness` (integrated LUFS, LRA and true peak of a file or a render, graded against a standard or a custom target), `cutmaster_measure_loudness_sections` (loudness by named section, with the close-versus-body flag), `cutmaster_measure_level_under_events` (the take's own RMS level under each placed effect) and `cutmaster_list_loudness_standards` (web, podcast, EBU R128, ATSC A/85, dialogue-gated OTT; each with the matching Resolve normalise mode). A dialogue-gated standard returns the measurement and no verdict.
- `cutmaster_plan_mix` and `cutmaster_render_mix`: measure dialogue and music stems, plan gains and ducking windows, then render stems and a reference mix with ffmpeg into a new folder and report the loudness measured on the file written. The render refuses a folder that already holds files, never writes beside source media, and says when the limiter ceiling caps the loudness (`limiter_bound`).

### Notes

- The ad's reference mix measures -15.3 LUFS, LRA 5.7 LU and -0.9 dBTP; against `web` (ceiling -1 dBTP) that is flagged `true_peak_over`. The render's default limiter ceiling (0.85, the field value) gave -0.8 dBTP on the ad's stems, so pass a lower `limiter_ceiling` for `web`.
