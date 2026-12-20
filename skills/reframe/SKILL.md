---
name: reframe
description: Turn a landscape timeline into a vertical 9:16 (or 4:5, 1:1) copy that keeps the right person in frame. Use when asked to reframe, make a vertical or Shorts, Reels or TikTok version, crop to portrait, follow a speaker, or keep someone centred. Analyses first (a plan and contact sheets, nothing written), then builds a NEW timeline from the plan with cutmaster_auto_reframe, and proves each framing with an exported frame. Compares it with Resolve's own Smart Reframe.
---

# /reframe: a vertical copy that keeps the subject in frame

`cutmaster_auto_reframe` finds the people in every video item, tracks them cut by cut, keeps the **head** (not the body) inside the vertical crop and builds a new timeline from the result. The source timeline is never written.

If a tool refuses, quote the remediation line its error carries. Do not invent menu paths or UI steps.

## Ours or Smart Reframe

| The footage | Use | Why |
|---|---|---|
| Interview, podcast, talking head, panel, a whole edited timeline | `cutmaster_auto_reframe` | The framing holds still and changes only where the subject really moves or the shot cuts. A preview comes first, and nothing is written until you apply it. |
| Two or more people and you know who matters | `cutmaster_auto_reframe` with `rule="track"` | Pick the person by the number on the sheet. Smart Reframe picks its own. |
| One subject that moves fast (sport, a walk-and-talk, a moving camera) and a smooth move is wanted | `cutmaster_smart_reframe` (needs Resolve 21.1.1 or later) on the vertical timeline this tool made (or a duplicate) | It writes native Inspector keyframes. It changes nothing on an item shown at its fitted size (Resolve still says Complete), so the tool sets such an item to Fill first and reports `applied` from an exported frame before and after. `framing="follow"` here is a slower, smoothed pan for a gentle move, not a fast chase. |
| No install wanted | `cutmaster_smart_reframe` | This tool needs `pip install 'cutmaster-ai[reframe]'` and about 1.1 GB with torch. |

## Before the first run

`cutmaster-ai doctor` says whether the extra is installed. The weights are downloaded once, on purpose, never inside a tool call: `cutmaster-ai models fetch rfdetr-nano` (or `rfdetr-small` on a 16 GB or larger machine) and `cutmaster-ai models fetch yunet`. Each file is checked against a SHA-256 pinned in the register. If the tool says `REFRAME_UNAVAILABLE`, give the user the command it names. Shot cuts inside an item are found with `cutmaster_find_shot_cuts` (the `shots` extra); without it the plan says cuts were not looked for.

## The loop

1. **Analyse.** `cutmaster_auto_reframe(timeline=...)` returns a `job_id` at once. Poll `cutmaster_job_status`. The job never touches Resolve, so Resolve stays free. The start result has `estimate_s` for an idle machine (a model load plus about 0.05 s per analysed frame) and `estimate_busy_s` (four times that, what a review run took while other model jobs shared the GPU).
2. **Look at the sheets.** The result gives the `plan` path, an `overview` sheet and, per item, a `-source.jpg` (every tracked person boxed and labelled `s<shot>:<id>`, the chosen subject drawn thick, the blue rectangle is the crop window) and a `-crops.jpg` (the frames as they will look). Open them. This is the check that matters: a wrong person, a window that cuts the face, a cutaway framed on nothing.
3. **Read the warnings.** Per shot: `no_subject` (nobody found: framed at the centre, usually a title or a cutaway), `too_wide` (the head is wider than the crop: a very close shot, the window centres on it), `ambiguous` (the runner-up scored within 20 per cent: look who was picked), `track N is not in this shot`. A shot with `seen` under 0.5 is a guess.
4. **Adjust if needed.** Re-run with `rule="track"` and `subject_track={"<item_id>": "s1:3"}` (shot 1, id 3; ids restart at every cut, so name the shot, or give a list `["s0:2", "s1:3"]`; a plain id is only for an item that is one shot). The tracks of a run are kept, so a re-plan reuses the same ids and is quick. Also: `rule="center"` or `"group"`, `zoom` up to 3 for a tighter crop (the face sits a third from the top), `framing`, `analysis_fps`. `subject="face"`, `dog`, `cat`, `car`, `horse` or `sports ball` change what is tracked; a subject given in words is not available yet.
5. **Apply.** `cutmaster_auto_reframe(apply_plan="<plan path>")` builds `<source> 9x16` (1080x1920; 4:5 is 1080x1350, 1:1 is 1080x1080). It reads every value back, checks that the source timeline's items read the same afterwards (`source_unchanged`), and exports one frame per hold. Read `warnings`: an item that spans several shots, or whose head is inside the one frame on under 80 per cent of the frames, is flagged on the item route with the better route (`hold` or `follow`); `skipped` lists every clip the analysis could not read (for example a 30 fps clip on a 23.976 timeline) and the warning says whether it is on the new timeline (it is not, on `hold` and `follow`). The item route refuses a missing or relinked file, as the other routes do.
6. **Read the verification.** The result's `verification.job_id` gives a status per exported frame: `verified` (a face is where the plan put it and inside the middle 60 per cent of the width), `body_only` (no face was found, so only the person's box was checked and the head is NOT proved: black-and-white or soft footage, a back turned; the row has a `reason` and `would_be`; look at the frame), `subject_off_centre`, `no_subject_in_export` (look at the frame), `override` (the values read back but the picture did not change: the item already has Inspector keyframes, for example from Smart Reframe) and `no_subject_planned` (the shot had nobody). Say which frames were not `verified` (`body_only` is not a pass), and look at them with the paths given.

## Routes and what each carries

The plan chooses; `framing="auto"` (the default) takes the first that fits.

- **`item`**: a duplicate of the source timeline switched to vertical, one framing per item. Used when no item needs the framing to change inside it. Keeps transitions, titles, effects and all audio. Existing Pan, Tilt or Zoom on an item is replaced on the copy (the result lists them) and an item not set to scale-to-fit is set to fit on the copy only.
- **`hold`**: a new timeline with one item per hold, so the framing jumps where the subject moves. The jumps are listed in `reframe_cuts` with their frames: tell the editor, they are cuts. Carries video and each video item's own audio. It does **not** carry titles, generators, transitions, effects, other audio tracks or other video tracks; the result says what was not carried.
- **`follow`** (explicit, zoom 1): the smoothed pan, run forward and backward so it does not trail the head, written as Inspector keyframes through an FCPXML import, so the editor can edit them. It runs only where it was proved, and refuses before anything is imported when it is not: Resolve 21.2.1 or later; the project, the timeline and every clip at the same rate, one of 23.976, 24, 25, 29.97, 30, 50, 59.94 or 60 fps; non-drop-frame; square pixels; the project's input scaling at scale-to-fit; reframed items on one video track; the clips' files on disk where the media pool now says. Resolve's scripting call cannot be given a timeout, and the one hang seen needed Resolve relaunched, so do not try other combinations. The imported clips go to the bin `CutMaster reframe imports`; the result lists any project setting the import changed (and was put back). Same carried and not carried as `hold`.
- Crop, flip, rotation, anchor, pitch and yaw on an item are reset on the new timeline (the result lists them), because they would move the crop. Items that were not reframed (titles, generators, clips that were skipped) are left as they were: say so, they stay letterboxed or at their old size.
- If anything fails after the new timeline exists, the tool deletes it and says so; if it cannot, the error names the timeline to delete.

## Rules

- Never apply a plan the user has not seen sheets for, and never apply to the source: the tool refuses a plan whose timeline changed ("run the analysis again").
- The numbers are calibrated (`utils/reframe.py`, `crop_to_transform`): do not set Pan or Zoom by hand to "fix" a framing. Re-plan with `rule="track"` or a different `zoom`, or move the window in the Inspector in Resolve.
- Pan and Tilt are in the units of the **current** timeline: the tool makes the new timeline current while it writes. If you set them yourself on another timeline, expect a scaled value.
- Models: RF-DETR (Apache-2.0), ByteTrack (Apache-2.0), YuNet (MIT; trained on WIDER FACE, whose images are for non-commercial research). Nothing leaves the machine. The result lists the licences.
- A vertical deliverable: build the vertical timeline here, then deliver it with the `deliver` skill (a 1080x1920 preset or `instagram`).
