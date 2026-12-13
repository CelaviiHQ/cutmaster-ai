### Fixed

- `cutmaster_add_render_job`, `cutmaster_start_render` and `cutmaster_quick_deliver` refuse a job Resolve would start and never render (video in the audio-only Wave format, or no video in a video format with an empty output name). On 21.2.1.7 such a job sat at 0% with `IsRenderingInProgress` True and blocked every later job until Resolve was relaunched.
- `cutmaster_verify_render_output` reports a truncated or corrupt output file (a non-empty MP4 with no `moov` atom that ffprobe cannot open) as a problem; it used to answer `ok` with a "checks skipped" warning.
