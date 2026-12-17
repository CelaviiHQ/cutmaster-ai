---
name: tighten
description: Tighten one long recording (talking head, screencast, tutorial, podcast video, interview) by taking out dead air, fillers and false starts, and deliver a new variant timeline. Use when asked to tighten a recording, remove silences or pauses, or turn a raw one-take recording into a first cut. Subtractive only. The original timeline is never touched; large lifts and what silence cannot hear go back to the editor.
---

# /tighten: one long take, minus the dead air

Turns one long raw take into a tightened **variant** timeline. The variant is the deliverable; the original timeline is never touched. A tighten is pure subtraction: do not grade, caption or add anything.

If a tool refuses, quote the remediation line its error carries. Do not invent menu paths or UI steps.

Structure adapted from the `resolve-tighten-recording` skill of davinci-resolve-mcp (MIT); the numbers below are ours.

## The deliverable contract

Deliver a new variant timeline: plan, review with the user, confirm, build. The variant runs generous on purpose. Recovering over-cut material is slow and invisible; trimming further is fast and visible.

Two things always go back with the variant:

- **The largest lifts.** A lift is silence to the microphone, nothing more. Upstream measured a 29-second lift that was 70% silent on-screen demonstration: real content, cut because nobody spoke. Anything over about 15 seconds gets a human look before the variant is trusted. Our own number is not measured yet; do not quote one.
- **What silence-driven tightening cannot hear** (last section).

## Route A: from chat (the default)

This is the `cut` skill with the `tightener` preset. Needs `DEEPGRAM_API_KEY`; the dialogue audio goes to Deepgram and nothing else leaves the machine.

1. `cutmaster_cut_prepare(estimate_only=true)` and say the price. Then `cutmaster_cut_prepare(preset="tightener")`. Keep `run_id` and `source_fingerprint`; tell the user what the overview says could not be verified.
2. Read the whole digest: `cutmaster_cut_digest(run_id, start_word=next_start_word)` until `next_start_word` is null. Word indexes address the transcript.
3. Write one segment covering the whole timeline with drop filters, order kept:
   `{"words": [0, <last>], "drop": [{"kind": "filler"}, {"kind": "pause", "min_confidence": "high"}], "reason": "tighten, order kept"}`. Raise the pause bar when the material is instructional: a pause while the presenter operates the screen is pacing, not dead air.
4. `cutmaster_cut_validate_plan`, then `cutmaster_cut_review`. Show the largest lifts. Stop and ask.
5. After a clear yes: `cutmaster_cut_build(run_id, plan, approved_plan_id=plan_id)`. It builds a **new** timeline, takes a project snapshot first and refuses an unsaved project. Name the variant for the action (`tightened`, `dead-air pass`), not a default.
6. Look at the cuts with `cutmaster_review_cuts` (floor in the `review` skill), then verify (below).

Fillers: in the panel's Tightener mode a short filler such as "uh" can stay in the audio, because removing the word leaves a gap shorter than the block gap and the blocks merge again; the chat cut with the `filler` drop filter removes the filler words the digest lists. Check the report and listen; do not promise either to the user.

## Route B: Resolve's native silence tools

Both rewrite the timeline they run on, so **duplicate first** and run them on the copy.

1. `cutmaster_duplicate_timeline` (an existing name is refused). Make the copy current.
2. `cutmaster_ripple_delete_silence` on an audio item: needs Resolve 21.1.2 or later. Resolve's own defaults: threshold -25 dB, no padding, minimum silence of one frame-rate's worth of frames. The linked video is cut and rippled with it. Read the result's before and after.
3. `cutmaster_delete_gaps`: needs Resolve 21.1.2 or later. Closes every gap on unlocked tracks. A locked track does not move, so a clip on V2 can slide against V1 if V1 is locked: unlock first or leave it. Its `archive` option copies the timeline into the `Archive` bin first.
4. To shorten or extend an item by hand use `cutmaster_set_item_start` and `cutmaster_set_item_end` (needs Resolve 21.2.1 or later). The offset calls fail for Fusion comps, generators and adjustment clips; start and end do not.

Native routes remove silence only; they do not read words.

## Verify, in this order

1. **Original unchanged.** `cutmaster_list_timeline_items` on the source timeline before and after: same ids, same count.
2. **Counts.** The variant has video and audio items; if audio is mirrored the audio count roughly equals the video count. If the video count stands alone, the variant is silent: stop and say so.
3. **Duration.** Variant duration is about the original minus the report's estimated seconds removed.
4. **Placement.** Spot-check first, middle and last pieces with `cutmaster_list_timeline_items` against the plan. Gapless proves the assembly is contiguous, not that the right frames were kept.
5. **Frames.** `cutmaster_review_cuts` on the new timeline. Report what you saw and what you did not look at.

## Coordinate trap

Three coordinate systems look alike and all look like plausible frame pairs: transcript seconds (from the audio sent to the transcriber), source frames in the clip, and timeline frames of the variant. Never place a range by hand using numbers from another system: cut lengths stay right, nothing errors, and every clip lands at the wrong moment of the right file. Let `cutmaster_cut_build` map them (`cutmaster/media/time_mapping.py` and `frame_math.py` own the arithmetic). When the audio was extracted from a timeline with gaps, gaps are not padded, so every transcript time after a gap is earlier than its timeline position. If you must verify a placement, place one range, read it back, and compare position, duration and source span before the rest.

## Traps

| Trap | What to do | Confirmed on |
|---|---|---|
| Word edges include the pause after the word | Word-gap arithmetic understates pauses; do not cut inside a word. The validator refuses a cut inside a word. | 21.2.1.7 (api_verification, L8 Deepgram edges) |
| Short filler survives the Tightener | See the Fillers paragraph; read the report | 21.2.1.7 (api_verification, Tightener on `um.wav`) |
| Swallowed retakes | A retake can be missing from the transcript (a provider returned a repeated sentence once). The report flags stretches of speech-level audio no word covers as low-confidence `unverified`; nothing is cut because of one. The upstream "word longer than 1.2 s" flag is not implemented: no such word appeared in 24 trials. | 21.2.1.7 (api_verification, L8-E-013) |
| Speed-ramped or retimed source | The ranged append carries no retime; later items shift. The plan warns. | 21.2.1.7 |
| Second dialogue track | Only the picked track is read. | by design of the chat cut (see `cut`); not separately probed |
| V2 and A2 and up | Not carried into a chat cut. Say so in the hand-over. | by design of the chat cut (see `cut`); not separately probed |
| Multicam compound clips | Reported by upstream as not reaching transcription; keep plain tracks. Not yet verified here. | reported by upstream |

## How silence is found

`cutmaster_cut_prepare` reports which method found the silences (`overview.silence_method`: `vad` or `rms_gate`; the panel run stores it as `silence_method`). Say which one ran in the hand-over.

- `vad`: a voice-activity model (Silero) decides what is speech, so a fan, a crowd or a room tone under the voice does not hide the pauses. It runs when the optional extra is installed (`pip install 'cutmaster-ai[vad]'`: a few MB, no download; on macOS with an Intel chip pip has to build it from source, which needs a compiler). If the model fails mid-run the RMS gate is used and `unverified` lists `silence_method` with the reason. Very quiet or distant speech reads as not-speech: when the model hears under half the time the transcript has words, `unverified` lists `silence_method` too, and the silences are not to be trusted without a listen. Transcription is still Deepgram; the model only separates speech from not-speech.
- `rms_gate`: with no extra, the level of the quietest windows of this recording sets the gate. A noisy room can leave no credible gate; the overview then lists "silence gate" under what could not be verified, and no silence tail is flagged. Do not substitute a guess.
- Measured on a real recording with room noise mixed in 17 dB under the voice, the RMS gate sat inside the noise and cut 56% of the spoken word time; the model cut 8%. At 9 dB under the voice the RMS gate refused and the model's silences still matched the clean-room ones to 95%. Caveats: the reference is Deepgram's word times, a model can call whispered or very quiet speech not-speech so the largest-lifts check above still applies, and a person has not yet listened to the results.

## What silence-driven tightening cannot hear

It measures the microphone, not the meaning. Report all of these as known limits when you hand over the variant:

- Audible fillers and tight restarts the filler vocabulary does not list (the vocabulary is English; other languages pass through unflagged).
- Real retakes: a sentence re-read seconds later or reworded. That is an editor pass over the transcript, not a tool call.
- Retakes the transcript never contains (above).

## What this build cannot do

- Native silence and gap tools: `cutmaster_ripple_delete_silence` and `cutmaster_delete_gaps` need Resolve 21.1.2 or later. Below that the tool refuses; use Route A.
- `cutmaster_review_cuts` shows Resolve's native labelled grid (needs Resolve 21.2 or later); below that it tiles frames with ffmpeg and the legend says which frame is in which cell.
- Item trims by `cutmaster_set_item_start` and `cutmaster_set_item_end` need Resolve 21.2.1 or later.
- Transcription by Resolve itself is non-blocking since 21.1.1 (see `media-analysis`); this skill transcribes through Deepgram.
- Resolve's scripted MP4 or H.264 renders can stall on the test Mac; to preview the variant use `cutmaster_review_cuts`, and see the `deliver` skill for rendering. Measured traps: `docs/api-limitations.md`.

Deliverable: a named variant timeline, the snapshot path, the largest lifts, and the known limits above.
