### Added

- `cutmaster-ai-transcribe` (also `python -m cutmaster_ai.cutmaster.stt`): word-timed transcript of an audio file as JSON, for other repositories to call instead of reaching into the virtualenv. Compact output `{"provider", "words": [[word, start, end], ...]}` or `--full`; only JSON on stdout; exit 2 when the provider is unavailable (key or SDK missing, network failure, key rejected), 1 for a usage error or any other failure; `--timeline [NAME]` transcribes a Resolve timeline. The console-script line goes in `pyproject.toml`.
- Speech-to-text provider registry (`stt/registry.py`): `ProviderSpec`, `register`, `provider_info()` (label, availability, reason, install hint, offline flag per provider). `available_providers()` still returns `{name: bool}`. A new `ProviderUnavailable` error (a `RuntimeError` and a `ValueError`) marks "cannot use this engine now".
- Every transcription is recorded: provider, model, audio seconds, bytes and estimated cost go to the usage meter and sink (`llm.report_usage`, agent `stt`, record `units`) and to `stt.usage.stt_usage_snapshot()`. Prices live in `stt/pricing.py` with a last-verified date.
- `core/estimate.py`: `estimate_analysis`, `read_timeline_stats`, `estimate_for_run` give the frames, calls, tokens, audio seconds and cost an analyze run would send, before it sends anything.
- Caption profiles: `horizontal` (2 lines of 42 characters, blocks of 0.833 to 7 s, 0.084 s between blocks, best-break cutting, orphan rebalance) beside today's `vertical_short`; `profile_for_format`. A word longer than a line is hard-wrapped; `<laughs>` is written `[laughs]` (Resolve strips angle-bracket runs). `render_vtt`, `write_vtt` and `format_youtube_chapters`.
- Cache signatures (`core/cache_sig.py`): shot tags, per-clip transcripts and boundary frames record what made them (model, prompt, schema, provider, language, source size and mtime); a changed part is a logged miss (`model_changed`, `prompt_changed`, `source_modified`, ...) instead of a stale hit. The stamper records `cutmaster.analysis_signature` and `cutmaster.analysed_at` in Resolve and skips an item whose stamp is current (`skipped_current`, `tags_stale`).
- A source with several audio streams is read as the sum of all of them, so a silent first stream no longer transcribes as silence.
- Several dialogue tracks (`stt/multitrack.py`): each track is transcribed on its own and merged by timeline time with `track`, `track_name` and `speaker_id` labels, or mixed down first; `media.ffmpeg_audio.read_audio_tracks`, `write_track_wavs`, `mix_wavs`.
- `core/safe_zones.py`: safe-zone guide image, geometry and placement on a new top video track (not wired into `execute_plan` yet; the live check is pending).

### Changed

- Deepgram requests send `filler_words=true` (`transcribe(..., filler_words=True)`): without it "um" and "uh" never reach the word list, so filler removal and filler candidates could not fire. Measured live: the same sentence gave no fillers without it and "um, uh, um" with it. Deepgram errors for a rejected key, no credit, rate limiting or a 5xx are `ProviderUnavailable`.
- The caches moved to `v2` directories (`shot-tags`, `per-clip-stt`, `boundary-frames`); the first run after the change pays for tags and transcripts once. The `v1` folders are left on disk, unused.
- `transcribe_audio` takes an optional `language`.
