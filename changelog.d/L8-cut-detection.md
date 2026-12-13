### Added

- Tightness axis (`generous` / `balanced` / `tight`, default `tight`: today's numbers) on `ScrubParams`, shared by the tightener, the silence gate and the cut-point scorer (`data/tightness.py`).
- Tightener (`plan_tighten`): a pause after a sentence end or a comma has to be longer to be cut, a removed pause keeps a handle of silence each side, and every removed pause or pause kept as breathing room comes back as a cut record or `skipped` item. An unpunctuated transcript falls back to the plain gap with low confidence and an `unverified` note. `build_tightener_segments` is unchanged.
- Scrubber false starts: immediate repeats of 4, 3 or 2 words (gap under 0.6 s, fillers looked through) are removed as restarts; a repeated single word is flagged, and removed only with `remove_single_word_repeats`.
- Auto-calibrated silence gate (`media/silence_gate.py`, `analyze_audio_cues`): the gate is measured from the audio's own dynamics, spans come from the same RMS envelope, and with no credible separation `is_silence_tail` is left unset and an `unverified` item says why. The audio-cue cache key includes the gate parameters.
- `analysis/dead_space.py` (marker specs for strippable silence, Red or Yellow), `analysis/cut_snap.py` (frame offsets for cut points inside the gap, with reasons), `analysis/take_ranking.py` (fluency evidence per dedup take, shown in the Director's take-group block), `analysis/swallowed_retakes.py` (loud audio no word covers), `validate_markers` in `analysis/marker_agent.py` (marker windows clipped to their piece), and an optional numpy prosody tier (`analysis/prosody.py`).

### Changed

- The RMS envelope pass limits `astats` and `ametadata` to the one measure: same values, a quarter of the time and 2% of the log text.
- With no usable silence gate, `compute_audio_cues` no longer reports `is_silence_tail: false`; the key is absent.
