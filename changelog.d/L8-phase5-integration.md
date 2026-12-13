### Added

- Analyze can read several dialogue tracks (L8-E-038): `audio_tracks` (and `mix_tracks`) on `POST /analyze` and `run_analyze`; each track is transcribed on its own and the words are merged by timeline time with a `track` label and a speaker per track. Audio cues are not computed for such a run and the run says so. `stt_model` and `stt_language` choose the provider's model and language.

### Changed

- `/build-plan` now writes the Director's picks as typed cut records, hands the take fluency evidence to the raw-dump Director, and scores every cut point against the run's audio evidence: `resolve_segments(offsets=)` moves a boundary inside the gap it sits in, and the reasons are in the plan's `cut_records`. The cut records and the tightener's pause records are saved on the run, which is what the plan report reads.
- `/execute` hands the stale-source policy to `execute_plan(strict_source=)`: the fingerprint is compared in the same gate hold that builds, before any change. `clone-run` carries the source timeline's id and fingerprint, so a clone of a run whose source was re-cut is flagged too.
- The MCP server records its model and speech-to-text calls in the `ai_usage` table (source `mcp`), as the panel does.
- The audio-cue cache entry carries a signed meta (gate parameters, source size and mtime); per-clip transcripts are keyed on the effective model and language.
