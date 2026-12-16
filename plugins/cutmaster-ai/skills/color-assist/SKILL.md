---
name: color-assist
description: AI-assisted colour correction for the clip under the playhead. Use when asked to correct, balance or warm a shot, give it a look, or match it to a reference image. It looks at an exported frame, suggests CDL values, and applies them only after the user agrees, to the clip it analysed, with a recoverable grade version first and a second frame check after. Needs GEMINI_API_KEY; one frame goes to Google Gemini.
---

# /color-assist: frame-first colour correction

Colour suggestions for the clip at the playhead. One frame (two with a reference) is sent to the Google Gemini API; needs `GEMINI_API_KEY`. Say that before the first call.

If a tool refuses, quote the remediation line its error carries. Do not invent menu paths or UI steps.

## Usage

```
/color-assist [intent]
```

`/color-assist` (neutral), `/color-assist warm cinematic`, `/color-assist match reference.jpg`, `/color-assist cool desaturated`.

## The rules

1. **Frame first.** Look at an exported frame before and after the change. A readback cannot see a render-level failure: one reported case is a CDL that held on rendered frames and was missing from single exported frames. Capture with `cutmaster_capture_frame` (needs Resolve 21.1.2 or later) and look at it yourself; `cutmaster_measure_frame` gives numbers (mean RGB, luma, shadow and highlight ends) for a before and after. Both refuse a log frame: check the frame is display-referred.
2. **Name the clip you are grading.** `cutmaster_get_current_video_item` returns the item under the playhead. Tell the user its name, and pass **that item's `track_index` and `item_index`** to every analyse and apply call. With no item under the playhead, stop and ask. The tools default to the clip under the playhead, but name it anyway so what you told the user is what is written. The result's `target_item` says which clip was written; report it and compare it with the one you named.
3. **Keep a way back.** Before any apply, `cutmaster_grade_version_snapshot` saves the clip's current grade as a new named version and returns the previous one. `cutmaster_grade_version_restore` goes back and reads the active version back. Nothing is reverted for you.
4. **Ask before applying.** Show the analysis and the CDL first.

## Steps

### Standard colour assist
1. Read the clip under the playhead (rule 2). Capture and look at the frame.
2. `cutmaster_color_assist(intent, track_index=..., item_index=...)`. Present the analysis and the slope, offset, power and saturation values.
3. Ask whether to apply. If yes: `cutmaster_grade_version_snapshot`, then `cutmaster_color_assist(apply=True, track_index=..., item_index=...)`. With the `six_node_mode` option the values go to the matching nodes of a 6-node grade (see `grade-log`).
4. Read the result's `verification`: `previous_cdl`, `readback_cdl`, `visible_change` (true, false or inconclusive) and, when the qc extra is installed, flags and `recommend_revert`. Then capture a second frame and look. Report what changed, and offer `cutmaster_grade_version_restore` if it looks wrong.
5. Offer a still: `cutmaster_grab_still` adds it to the Gallery. It is a stored reference and not an export (see `export-stills`).

### Reference matching
1. Read the clip (rule 2). `cutmaster_match_to_reference(reference_path, track_index=..., item_index=...)`. Two images go to Gemini. With the qc extra an end-point match is computed first without a model (`plan`) and the model sees only the residual.
2. Present the comparison and suggested CDL, then snapshot, apply and verify as above. The apply replaces that node's CDL on node 1 of that clip.

### Reading a grade back
`cutmaster_get_cdl` needs Resolve 21.2 or later: it returns slope, offset, power and saturation of a node as Resolve's "ASC CDL equivalent of the primaries", so it may not equal exactly what `cutmaster_set_cdl` wrote. Before 21.2 a CDL can be written but not read, and `verified` is null. `cutmaster_probe_grade` reads nodes, labels, LUTs, groups and versions in one call; a field the build lacks is reported unavailable, never defaulted.

### Spreading a look to more clips
1. Get the look right on one clip first.
2. `cutmaster_copy_grade_to_all` and `cutmaster_copy_grades` **replace each target's whole node graph** and make no version of their own. Without `confirm=true` they list the targets and refuse; with it each target gets a new version named `copied <time>` that receives the copy, and its original grade stays in the version the result reports as `restore_version`; load that with `cutmaster_load_version` to undo. Tell the user the targets before confirming.
3. Or `cutmaster_batch_apply_lut` for a LUT; targets are validated first and one bad index refuses the whole call; titles, generators and transitions are skipped and listed.

## Traps

| Trap | What to do | Confirmed on |
|---|---|---|
| The clip written may not be the clip the user means | Pass `track_index` and `item_index` of the clip you named; compare `target_item` | 21.2.1.7 (tool behaviour; the result reports `target_item`) |
| Resolve answers True for a write that did not take | Read `readback_cdl` and look at a second frame | 21.2.1.7 |
| `CopyGrades` replaces the target graph | Confirm targets with the user; to undo, load each target's `restore_version` (the `copied <time>` version holds the copy, not the original) | 21.2.1.7 |
| A DRX applied to a node-stack layer above 1 reports `unverified` | Say so; do not claim it applied | 21.2.1.7 |
| `GetCDL` cannot read before 21.2 | State that the readback is unavailable | DOC 21.2.1 |
| A grade made in the UI is not in the exported frame | The frame is stale after UI-only Color-page edits; re-capture | 21.2.1.7 |
| Stills: export needs the Gallery panel open on the Color page, `drx` is an export format, and a grab adds the still to the Gallery | See `export-stills` | 21.2.1.7 |

## What this build cannot do

- Reading a CDL back: `cutmaster_get_cdl` needs Resolve 21.2 or later.
- Node creation is not available on any build: `cutmaster_add_node` and `cutmaster_add_group_graph_node` raise; a node structure comes from a saved DRX (`cutmaster_apply_grade_from_drx`, whose node-layer argument needs Resolve 21.1.1 or later) or the 6-node tool in `grade-log`.
- `cutmaster_apply_auto_color` needs Resolve 21.2 or later; it is not the CDL route above.
- Free edition: no scripting. Without `GEMINI_API_KEY` the analysis cannot run: look at the frame yourself and set a CDL by hand with `cutmaster_set_cdl`.
- Measured traps: `docs/api-limitations.md`; floors: `docs/skill-build-floors.md`.

## Requirements

`GEMINI_API_KEY` in the environment, Resolve Studio on the Color or Edit page, a timeline with clips.

Deliverable: the clip named, the CDL applied, the version to go back to, and the before and after frames you looked at.
