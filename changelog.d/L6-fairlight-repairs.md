### BREAKING

- `cutmaster_set_audio_track_volume` always raises `NOT_SUPPORTED`: Resolve has no track-level volume, and the `audioTrack{N}Volume` setting it wrote never existed. It names the replacements (`cutmaster_set_audio_clip_level`, `cutmaster_normalize_audio_level`, `cutmaster_apply_fairlight_preset`). Kept for one release.
- `cutmaster_apply_fairlight_preset` returns JSON `{applied, preset, verified: null, note}` and raises on a False or string return, instead of returning a failure sentence.
- Failures in the Fairlight tools are raised (`TimelineNotFound`, `WriteNotApplied`), not returned as "No current timeline." / "Failed ..." strings.

### Fixed

- `cutmaster_voice_isolation` now sets voice isolation (`Timeline.SetVoiceIsolationState`) and reads it back; it used to only open the Fairlight page. New parameters `enabled` (default True) and `amount` (0 to 100, optional).
- `cutmaster_insert_audio_at_playhead`: `start_offset` and `duration` are samples, not frames. It switches to the Fairlight page for the call and restores the page, and verifies by counting audio items.
- `cutmaster_get_audio_track_info`: audio cross-fades are no longer counted in `clip_count` (new `transition_count`); adds `sub_type`, `voice_isolation` and `include_items`.
- `cutmaster_get_fairlight_presets` accepts the empty dict Resolve 21.2.1.7 returns and says so.
- `cutmaster_voice_isolation` with `enabled=False` and an `amount` no longer raises on a correct write: Resolve does not store an amount for a disabled track (it reads back 0), so only `isEnabled` is verified and the result carries a note.
