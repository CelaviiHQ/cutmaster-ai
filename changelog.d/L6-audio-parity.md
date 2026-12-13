### Added

- Audio tools for Resolve 21.x, all acting on the current timeline and verified live on 21.2.1.7: `cutmaster_get_voice_isolation_state`, `cutmaster_get_item_voice_isolation_state`, `cutmaster_set_item_voice_isolation_state`, `cutmaster_get_normalize_audio_modes`, `cutmaster_normalize_audio_level`, `cutmaster_set_audio_clip_level`, `cutmaster_get_audio_clip_properties`, `cutmaster_analyze_audio_levels`, `cutmaster_get_source_audio_channel_mapping`, `cutmaster_set_source_audio_channel_mapping`, `cutmaster_generate_speech` and `cutmaster_audio_boundary_report`.
- `cutmaster_analyze_audio_levels` is Resolve's own loudness analysis of a clip as placed (clip gain counts, a mono file on a stereo track reads 3 dB louder, channel mapping is ignored). It is a pre-render check, not a verdict on an export.

### Notes

- Resolve accepts and silently clips an out-of-range voice isolation amount, clip volume, pan, speech speed, pitch or variation, and stores an out-of-range channel index as 0; these tools refuse such values instead.
- `cutmaster_normalize_audio_level` takes `target_loudness` only for `ITU-R BS.1770-1`, `ITU-R BS.1770-4` and `TencentVideo`; every other standard normalises to its own fixed target.
- `cutmaster_generate_speech` always sends `AddToTimeline`: Resolve adds the clip to the timeline when the key is absent.
