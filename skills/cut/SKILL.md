---
name: cut
description: Cut a story from raw footage, or tighten and restructure a timeline, from chat. Use when the user has a folder or bin of clips (an interview, a vlog, a product spot, a talk) or a timeline and wants a rough cut with the editorial calls made for them. You get the footage into one source timeline, read a transcript digest, choose the story, write a cut plan, publish a review the user can comment on, build a new timeline once approved, look at the cuts, and revise. Needs DEEPGRAM_API_KEY; source media and source timelines are never modified.
---

# /cut: from raw footage to a reviewed rough cut

You are the editor. CutMaster supplies facts (a Deepgram transcript with word times, cut-point evidence, what each take shows, a plan validator, the builder, the frames either side of every cut). It makes no editorial decisions and calls no other model: your judgment, on the subscription you already run, replaces the API-key Director of the older panel. This skill is the way to cut with CutMaster; the panel stays for CutMaster Studio.

If a tool refuses, quote the remediation line its error carries. Do not invent menu paths or UI steps.

## Usage

```
/cut [what you want] [from <folder, bin or timeline>] [preset]
```

- `/cut a 90 second ad from ~/Footage/storemingle` : raw clips in, a reviewed cut out.
- `/cut tighten this interview` : fillers, false starts and dead air out, order kept.
- `/cut a 60 second vertical short from the pricing section` : choose moments, vertical format.
- `/cut` : ask what they want, then decide.

## Before you start

- DaVinci Resolve Studio is open on a **saved** project. The build takes a project snapshot first and refuses an unsaved project. Never open or switch a project unless asked.
- `DEEPGRAM_API_KEY` is set for the MCP server. The dialogue audio goes to Deepgram; nothing else leaves the machine. Transcription is Deepgram only: do not offer another engine.
- Say the shape of the job before any call: what it is for, how long, which format (`horizontal`, `vertical_short`, `square`), tighten or restructure, and which preset (table below).

## Stage 0: footage into one source timeline

The cut tools read **one timeline**: the picked video track and one dialogue track. Raw clips must first lie on a source timeline, in the order you want to read them. Skip this stage when the user already has that timeline.

1. **Import.** Make the bin first: `cutmaster_create_bin("<job>", parent_path="Master")` (bin paths start at `Master/`; a nested name that does not exist yet fails, so create each level). Then `cutmaster_import_media(file_paths, bin_path="Master/<job>")` for a folder (list the folder; it imports files, not directories; missing paths come back in `missing`). The `ingest` skill mirrors a folder tree as bins. Source files are never changed.
2. **Probe.** `cutmaster_get_clip_info` per clip for the real `fps` and `start_tc`; `cutmaster_detect_vfr` on phone and screen recordings. A variable frame rate file makes word times drift from the picture and `cutmaster_cut_prepare` refuses it (`VFR_SOURCE`): say so now, not after the transcript was bought.
3. **Order the clips** by shoot order unless the user says otherwise: camera files are named in shoot order, so sort by name (`cutmaster_quick_assembly(sort_by="name")` does; `cutmaster_assembly_from_bin` takes the bin's pool order and does not sort; `cutmaster_create_timeline_from_clips` keeps the order you give). The digest lists takes in timeline order, and `interview`, `podcast` and `presentation` keep source order.
4. **One timeline.** `cutmaster_create_timeline_from_clips(name="<job> source", clip_names=[ids...])` (clip ids, not names: names collide across bins; a clip given twice is placed once and the result warns) or `cutmaster_quick_assembly(timeline_name="<job> source", bin_path="Master/<job>", sort_by="name")` for a whole bin. Linked dialogue lands on A1; that is the track transcribed. Read the result's `video_items` or `appended` against what you asked for. Name it `<job> source` so the cut can be told from it later.
5. **Two-camera or two-mic shoots.** Separate dialogue tracks (host on A1, guest on A2) are transcribed each on their own with `audio_tracks=[1, 2]`; the speaker label is the track. A multicam or compound clip is not cuttable (`UNCUTTABLE_SOURCE`): cut from the flat angle you want to lead with, and treat the other angle as cutaway footage (Stage 7). `cutmaster_auto_sync_audio` syncs double-system sound before the timeline is built. To cut several synced cameras to whoever is talking, stack the angles (V1 camera A, V2 camera B, V3 a wide; `cutmaster_auto_align_clips` or timecode), run `cutmaster_cut_prepare` on the stack for the speaker labels, then `cutmaster_speaker_switch(timeline, run_id)` with no `angles`: it suggests which camera is nearest to which speaker from each camera's own audio (each camera taken relative to its own average, one camera per speaker) and the margin in dB. The run must be prepared on that stack (a different timeline, a changed one or another length is refused unless `ignore_run_mismatch`; a transcript cached before the diarizer was recorded has no `speaker_confidence`: `cutmaster_cut_prepare(refresh_transcript=True)` buys it again, priced against `max_cost_usd`). Confirm by looking at a frame at each speaker's turn (`cutmaster_contact_sheet`), then call it again with `angles={"S1": 1, "S2": 2}` and `wide_track`; `dry_run` first shows every shot and why. The result is a NEW timeline in the `Cuts` bin (the stack is not touched), or `output="markers"` to switch by hand. With no Deepgram run (offline, or no key) `model="pyannote-community-1"` finds the turns locally as a job; it is an explicit choice that needs the `[diarize]` extra and the gated weights from `cutmaster-ai models fetch pyannote-community-1`, and its results carry the CC-BY-4.0 attribution line: say it when the user publishes the diarization. Cross-talk goes to the wide only where the labels show it (Deepgram labels one speaker per word, so word timings show little; the local diarizer reports overlapping speech), so say so rather than promise it; a fast exchange of short turns goes to the wide or alternates no faster than `min_shot_s`. The new timeline is left current. It is a separate tool from `cutmaster_cut_build`: build the dialogue cut and the camera switching as two steps, and say what it did (shots, reasons, any speaker held for lack of an angle).

## Stage 1: know the footage before reading the words

A transcript says what was said, not what was in frame. Before choosing between takes or placing cutaways, build the local picture index once; it costs minutes of machine time and no key, and nothing leaves the machine.

- `cutmaster_index_clips(bin_path="<job>", caption=true)` starts a background job; poll `cutmaster_job_status` until done. With `caption=true` every take row of the digest carries a short description of the clip (Florence-2 or Qwen3.5, local: the sampled frames' sentences, or the clip's shot descriptions, joined with ` | `, cut at a word boundary with an ellipsis at 300 characters), so the digest says "a woman at a counter holding a phone" next to the words. Without it the overview lists "what each take shows" under `unverified`: then look at `cutmaster_contact_sheet(first=<timeline start frame + take start>, last=<timeline start frame + take end>, step=<a frame every few seconds>)` on the source timeline before you prefer one take over another. Frames are absolute: the timeline's start frame is `overview.timeline.start_frame` (86400 on a 01:00:00:00 timeline), and a take's `start_s` times the fps gives its offset.
- `cutmaster_find_duplicate_takes(bin_path="<job>")` groups retakes of one setup from the pictures, with a contact sheet per group. Look at each sheet. The digest's own `take_groups` come from the words (two readings of the same line); the two together tell you which takes are the same line in the same framing.
- `cutmaster_find_shot_cuts(source=<clip id>)` finds the shots inside one long clip (a phone dump, a screen recording, a clip that holds several setups), each with a confidence, so a cutaway can start on a shot change rather than mid-pan. It judges the picture: look at the frames before trusting a low confidence. `kind: "jump"` rows are jump cuts (a piece of one continuous shot was removed): note them, never edit them out.
- `cutmaster_search_clips(query="<a sentence>", content=true, bin_path="<job>", limit=8)` finds the shot that shows a thing ("a customer paying at the till"). The score runs low; the order and the returned `frame_path` are the evidence. Keep it for Stage 7, when the plan says where a cutaway goes.

## Stage 2: prepare the digest

1. **Price it.** `cutmaster_cut_prepare(timeline="<job> source", estimate_only=true)`. Say the figure; a long interview is cents. A repeat of the same audio is cached and free.
2. **Prepare.** `cutmaster_cut_prepare(timeline=..., preset=...)`. Keep the `run_id` and the `source_fingerprint`. The overview names the speakers, the takes, how many candidates of each kind were found, which method found the silences (`silence_method`: `vad` is the speech model, `rms_gate` a level gate that a noisy room can fool, `fixed` a fallback; say which ran), and what could not be verified: tell the user that last part, do not drop it.
3. Dialogue on a second track: `audio_tracks=[1, 2]`. Each track is billed in full.

## Stage 3: read all of it, cheaply

Do not plan from a part you have not read. Read in two passes:

1. **Story pass.** `cutmaster_cut_digest(run_id, start_word=0, detail="story")`, then `start_word=next_start_word` until it is null. Rows are `[first_word, last_word, speaker, text]`: the text alone, smaller than a full page by what the times and candidates cost, so the saving is largest when utterances are short (measured 39% of full on a conversational transcript with short utterances, 51 to 65% on three 20 to 50 minute recordings, 81% on a 549-word narration with long sentences and few candidates). Decide the story here: which stretches, which takes, what order.
2. **Full pass on what you keep.** `cutmaster_cut_digest(run_id, start_word=<first word of a kept stretch>, max_words=<its length>)` for each stretch you will use. A page is at least 50 words and ends on an utterance boundary, so it can run past `max_words`; read `range` for what you got. A full page adds times, the candidates in that range, the takes and the markers:
   - An utterance row is `[first_word, last_word, start_s, end_s, speaker, text]`. **Word indexes are how you address the transcript.**
   - A candidate row is `[id, kind, word_a, word_b, start_s, end_s, confidence, note]`: `filler` and `restart` name words that could go; `pause` names the two words either side of a silence.
   - A take row is `[index, name, start_s, end_s, first_word, last_word, words, fillers, restarts, caption]`: where each clip's words start and end, and what the clip shows when it was captioned.
3. `detail="words"` (`max_words` up to 400) gives per-word times when you need an exact cut inside a sentence.
4. A whole-timeline tighten reads every page in full: the drop filters act on candidates, and a page you did not read holds candidates you did not see.

## Stage 4: choose

Decide the story first, then the tightness.

- Everything you keep, you keep for a reason; write it in the segment's `reason`. A piece with no reason is a piece to drop.
- A **pause** after a full stop is breathing room: keep it unless it is long and `high`. A pause mid-phrase is hesitation: usually go. A pause between speakers is the other person's cue: leave it.
- A **filler** is safe to take out. A **restart** (`medium`) is a repeated phrase: read it; take it out when the second try is the better one, keep it when it is emphasis.
- Where `take_groups` or the duplicate-take sheets show the same line twice, keep one. Fluency figures (`take_evidence`) are evidence of a clean take, not of a good performance: choose by what is said, how it lands, and what the caption or sheet shows. A take's `flags` (last column of the take rows, and in `take_evidence`) name what was measured outside normal: possible clipping (approximate and untimed: it is read off the merged 16 kHz transcription audio, so listen before you say it), a noisy room floor (measured in the gaps between words), a pace far from the other takes, many low-confidence words. Say them to the user ("take 2 may be clipped, about 120 ms; worth a listen"); they can rule a take out for a technical reason, they never pick one.
- Keep question and answer together unless the preset trims the interviewer. Never end a piece mid-thought.
- Mark a spot for cutaway footage with a `markers` entry (`at_s`, `name`, `color`, `note`); put the search sentence for the shot in `note` ("B-roll: customer paying at the till"). Markers are cues, not edits; they are placed in Stage 7.
- Leave `handle_s` at its default (0.1 s either side of each cut) unless asked.

What the common jobs want:

| job | preset | shape |
|---|---|---|
| interview, podcast, talk | `interview`, `podcast`, `presentation` | source order, pauses kept where they carry meaning, question with its answer |
| vlog, day-in-the-life | `vlog` | payoff first, beats tight, reorder inside a chapter |
| product spot, ad | `product_demo` for a demo; `short_generator` for a 45 to 90 s spot | one beat per claim, the product in the first five seconds, end on the call to action; `vertical_short` for social |
| tutorial, screencast | `tutorial` | cut the preamble hard, never rush a step, a pause while the presenter operates the screen is pacing |
| one long take, minus the dead air | `tightener` | one segment, drop filters, order kept (the `tighten` skill is this preset with its own checks) |
| moments for shorts | `clip_hunter` | self-contained moments, each one segment, `allow_reuse` when a cold open repeats |

## Stage 5: write the plan (JSON)

Playback order. A tighten of the whole timeline is one segment with drop filters; a story cut is a list of word ranges.

```json
{
  "fingerprint": "<source_fingerprint>",
  "preset": "interview",
  "format": "horizontal",
  "name": "Interview, first cut",
  "segments": [
    {"words": [412, 611], "reason": "the hook: why she opened the shop", "role": "hook"},
    {"words": [0, 211],
     "drop": [{"kind": "filler"}, {"kind": "pause", "min_confidence": "high"}, "c14", [90, 92]],
     "reason": "the first job, fillers out"}
  ],
  "markers": [{"at_s": 301.2, "name": "B-roll", "color": "Blue", "note": "the shop front, people walking past"}]
}
```

`drop` takes a candidate id, an inclusive word range, or a filter `{kind, min_confidence}` over every candidate inside the segment. A piece can instead be `{"start_s": ..., "end_s": ...}` if both land on word edges. `allow_reuse: true` lets one source play twice (a cold open). `captions: true` writes an SRT beside the project snapshot (the subtitle track is not filled on Resolve 21).

## Stage 6: validate, review, stop

1. `cutmaster_cut_validate_plan(run_id, plan)`. Fix every error and rerun. Warnings (short handles, near-duplicate takes, a retimed clip) go to the user. An empty plan returns the schema and an example. Note the `plan_id`.
2. `cutmaster_cut_review(run_id, plan)`:
   - If you can publish an artifact from a file, publish the file at `path`; the page is self-contained and the user can comment on it. If you can publish an artifact but only from text, call again with `inline=true`. Otherwise call with `format="markdown"` and show it in the chat.
   - The reply's `history` lists every build of this run (plan id, time, timeline): say which revision this is.
3. Say in your own words what the cut keeps, what it takes out, and what needs a human. **Stop and ask.** Do not build on silence. Comments on the review page are revision notes: read them before you change the plan.

## Stage 7: build, then look

1. Only after a clear yes: `cutmaster_cut_build(run_id, plan, approved_plan_id=plan_id)`. The plan id changes with the plan, so an old approval never builds a new plan. The build makes a **new** timeline; the source is never touched. Name it for the revision (`<job> v1`, `v2`), not a default.
2. **Look at the cut.** The reply carries a sheet of frames either side of the first cuts. Look at it: a jump in framing, a cut through a gesture, a flash of the wrong shot. Continue with `cutmaster_review_cuts(timeline=<new id>, first_cut=next_first_cut)` until you have seen every cut or the user says enough. Report what you saw and what you did not look at.
3. **Cutaways (b-roll): what is said, matched to what to show.** A proposal first, then one agreed write per pick:
   - Go through the kept stretches and write a search sentence for each one that wants picture over it: what the viewer should see, not the words said ("bank" in "the bank turned us down" is a building with a counter, not a river). The plan's `markers` notes are a start; a sentence per kept utterance is the full pass. Four to six seconds a cutaway; leave the speaker on screen for the first line and the last.
   - `cutmaster_cut_broll(run_id, requests=[{"words": [412, 440], "query": "a woman signing papers at a bank counter"}, ...], bin_path="<job>", limit=3)`. It reads the V1 items of the timeline the run last built, maps each stretch to the frame where it plays there (`record_frame`, `duration_frames`; a passage that plays twice lists its other places under `also_plays_at`) and ranks the indexed clips against the sentence; a stretch the cut does not keep comes back with a note instead. The first call after install loads the search model (downloaded once by `cutmaster_index_clips`). Scores are cosines when the index is EmbeddingGemma 2 (compare them within one stretch only); a candidate's `description` and `shot` (when the index was captioned with a Qwen3.5 model) let you screen before opening frames, and `reused_in` lists the other stretches the same clip tops: pick something else for one of them. It places nothing.
   - Look at each candidate's `frame_path` before you pick: the score is an ordering, and a literal match is the common miss. Reject the stretch when nothing fits; a talking head is better than the wrong shot. A candidate's `start_frame` / `end_frame` are the clip's own frames, already scaled to the clip's rate and shifted to fit; `too_short` in its `note` means the clip cannot fill the stretch.
   - `cutmaster_add_track("video", timeline=<new id>)` once for V2, then per pick `cutmaster_add_clips_to_track([<unique_id>], track_type="video", track_index=2, record_frame=<record_frame>, record_frame_mode="relative", start_frames=[<start_frame>], end_frames=[<end_frame>], timeline=<new id>)`. Read back `added`; a clip at another frame rate can place a frame shorter and the tool says so; an `end_frames` past the clip's last frame is refused.
   - Picture only: the dialogue under it is V1's and A1's, so do not add the cutaway's audio. Then `cutmaster_contact_sheet(first=<start frame>, last=<start frame + timeline length>, step=<length / 40>)` over the new timeline to see the cutaways in place (frames are absolute; the new timeline's start frame is the source's, `overview.timeline.start_frame`).
4. **Music bed.** When the user names a track: `cutmaster_add_track("audio", timeline=<new id>)` once for A2, `cutmaster_add_clips_to_track([<music clip id>], track_type="audio", track_index=2, record_frame=0, record_frame_mode="relative", start_frames=[0], end_frames=[<cut length in the music's frames>], timeline=<new id>)` so the bed runs the length of the cut and no longer, then `cutmaster_list_timeline_items(timeline=<new id>, track_type="audio", track_index=2)` for the placed item's `unique_id`. Set a bed level under the dialogue (`cutmaster_set_audio_clip_level` on that item, about -18 dB to start, needs Resolve 21.1 or later; the `audio` skill has the loudness checks). `cutmaster_mark_beats(item=<that id>, which="downbeats", color="Green", timeline=<new id>)` marks the bar starts on the timeline; quote its `confidence`; with Beat This! (`model.id` in the result) the bars are the model's, with librosa they are a heuristic (one real track came out one beat off, and the result says so): say which before you lean on them. If the result says the weights are missing, tell the user to run `cutmaster-ai models fetch beat-this-final0`; do not try to download them. Cut points that land within a few frames of a downbeat feel intentional; say which cuts are off a beat and offer to move them in the next revision. It does not move anything itself. For a montage cut to music, `cutmaster_detect_beats` on the music file first and choose segment lengths that fit whole bars. For a montage, `cutmaster_detect_beats(music, sections=true)` also gives the song's sections (experimental, not yet scored on real music): put segment or scene changes on section starts, and say the role names (`role_guess`) are guesses; `cutmaster_mark_beats(item, which="sections")` shows the song form on the timeline.
5. **Hand over.** Name the new timeline, say the source is unchanged, give the snapshot path, list the report's "needs a human" items and what you did not look at.

## Stage 8: revise

A revision is a new plan, a new plan id and a new timeline; the earlier ones stay for comparison. Never edit the built timeline by hand to apply a note: change the plan. A rebuild starts from the source again, so cutaways and music on the earlier timeline are not carried over: do Stage 7.3 and 7.4 last, on the revision the user approved, and redo them after any rebuild (`cutmaster_cut_broll` always targets the timeline the run last built, and refuses when its V1 was edited since). Cutaways and music go only on the timeline this skill just built, never on the source or on someone else's timeline.

1. Collect the notes (chat, review-page comments, what you saw on the cut sheet).
2. Change the plan: a word range moved, a drop added or removed, a segment reordered, a marker moved. Keep the fingerprint. Name the timeline for the revision.
3. Validate, review (the `history` shows the earlier builds), ask, build, look. `cutmaster_cut_review` of an earlier plan shows what that revision built.
4. When the source timeline was changed in the meantime the build refuses (`SOURCE_TIMELINE_CHANGED`): prepare again on the timeline as it is; the cached transcript is free.

## Presets

| key | for |
|---|---|
| auto | anything: generic documentary-editor guidance |
| vlog | retention curve, front-load the payoff, keep beats tight |
| product_demo | one beat per feature, no rambling, demo first |
| wedding | breathing room, let ambient silence and music-led beats land |
| interview | preserve conversational cadence, do not rush the subject's pauses; source order |
| tutorial | aggressive on intro and preamble, never rush the steps |
| podcast | conversation-paced, do not fragment question and answer |
| presentation | deliberate, complete thoughts, keep intentional pauses |
| reaction | light touch, let reactions and pauses breathe |
| tightener | surgical: fillers and dead air out, story order kept (pauses from 0.3 s) |
| clip_hunter | self-contained moments for short-form |
| short_generator | 3 to 8 spans into one 45 to 90 s short, jump cuts welcome |

## When it refuses

| code | what to do |
|---|---|
| `STT_NOT_CONFIGURED` | set `DEEPGRAM_API_KEY` for the MCP server |
| `CONFIRMATION_REQUIRED` (cost) | say the estimate; call again with a higher `max_cost_usd` if the user agrees |
| `VFR_SOURCE` | variable frame rate media: transcode to constant frame rate first |
| `NO_SOURCE_TRACK`, `NO_DIALOGUE_TRACK` | the timeline has no clips on the picked track: do Stage 0, or pass `video_track` / `audio_track` |
| `PLAN_INVALID` | read the errors; fix the plan |
| `PLAN_CHANGED_SINCE_REVIEW` | the plan changed after the user saw it: review it again |
| `SOURCE_TIMELINE_CHANGED` | the timeline was edited after analysis: prepare again |
| `AMBIGUOUS_SOURCE` | two timelines share the name: rename one |
| `BUILD_FAILED` | the half-built timeline was removed and the current timeline restored; read the reason |
| `NOT_BUILT` | `cutmaster_cut_broll` wants a built timeline: build the approved plan first |
| `TIMELINE_CHANGED` | the built timeline is gone or its V1 is not as the build left it (an item trimmed or moved): ask for cutaways on an untouched build, or build again |
| `INDEX_NOT_BUILT`, `VISUAL_INDEX_UNAVAILABLE` | run `cutmaster_index_clips`, or quote the install line (`pip install 'cutmaster-ai[search]'`; `cutmaster-ai doctor` or the `resolve://doctor` resource lists what this machine runs comfortably) |

## Limits, stated plainly

- Fluency is not performance, and relevance is your call, not a score: say so when you rank takes.
- V2 and higher video tracks and A2 and higher audio are not carried into the cut from chat; cutaways and music are second passes on the new timeline (Stage 7).
- A cut is placed at frame precision; word times come from Deepgram and can be a few hundredths of a second off.
- Cuts inside the digest's word times were checked against the transcript, not by ear. Say what you looked at and what you did not.
- Captions describe sampled frames (one per four seconds), not every moment of a clip; the search score is an ordering, not a probability you can quote.
- Multicam and compound clips are not cut from chat; cut the flat angle.
- A `vertical_short` is cut in the format's own frame; to turn a finished landscape cut into a vertical copy that follows the speaker, use the `reframe` skill on the cut timeline.

## What this build cannot do

- If a tool refuses, quote the remediation line its error carries. Do not invent menu paths or UI steps.
- The cut sheet, `cutmaster_review_cuts` and `cutmaster_contact_sheet` use Resolve's native labelled grid, which needs Resolve 21.2 or later; below that they tile frames with ffmpeg and the legend says which frame is in which cell.
- `captions: true` writes an SRT; the subtitle track is not filled on Resolve 21 and later (see `docs/api-limitations.md`).
- `cutmaster_index_clips`, `cutmaster_find_duplicate_takes`, `cutmaster_find_shot_cuts` and `cutmaster_detect_beats` need their optional extras (`[search]`, `[shots]`, `[beats]`) and ffmpeg; the first index run downloads model weights from Hugging Face once. They do not touch Resolve.
- Floors for every skill: `docs/skill-build-floors.md`.
