---
name: body-track
description: Track the people in a shot and put effects on their bodies. Use when asked to put a glow, trail, skeleton or other effect on a hand, wrist, head or foot, make a Fusion effect follow a body part, draw a skeleton or pose overlay, find gesture peaks, or get a person's joint positions per frame. Runs 2D pose (ViTPose) on every tracked person (cutmaster_track_body), places the overlay clip, and keys a Fusion input to follow one joint (cutmaster_attach_joint), proving each step on exported frames.
---

# /body-track: find the body, then put the effect on it

A pose is only as good as the check you do on it. Say what is being made, run a short range, **look at the contact sheet before saying anything**, read the numbers, then place and prove on exported frames.

If a tool refuses, quote the remediation line its error carries. Do not invent menu paths or UI steps.

## Which route

| The ask | Use | Why |
|---|---|---|
| A glow, trail or skeleton drawn on the body, as a clip | `cutmaster_track_body` with `overlay="glow:right_wrist"`, `"trail:right_wrist,left_wrist"` or `"skeleton"`, then `cutmaster_place_matte` | One call makes the clip, with alpha, the same size, frame rate and timecode as the source. Nothing to build in Fusion. |
| A Fusion tool the editor can restyle (a glow, a mask, a particle emitter) to follow a joint | `cutmaster_track_body` (`overlay="none"` if no clip is wanted), then `cutmaster_attach_joint` | The effect stays a live Fusion tool: change its colour or size afterwards. |
| A title behind a person, or the person cut out | `masking` skill (`cutmaster_segment_object`, `cutmaster_cutout_subject`) | A pose is joints, not an outline. |
| A vertical crop that keeps the person in frame | `cutmaster_auto_reframe` | It shares the same person tracker. |
| 3D body, shadows, motion export | Not built yet | This is slice 1 (2D). Say so; do not improvise. |

## Step by step

1. **Look at a frame first.** `cutmaster_capture_frame` (needs Resolve 21.1.2 or later): how many people, whole body or a close-up (the 17 joints include knees and ankles, which a close-up does not show), is the camera moving, is the light good. A small, dark or cropped person gets a low score.
2. **Say what is being made** before anything runs: "a glow on her right wrist that follows it, as a Fusion tool" or "a skeleton overlay clip".
3. **Run a short range first** (2 to 3 seconds). `cutmaster_track_body(source=<item id>, first_frame=…, last_frame=…, overlay=…)`. It returns a `job_id` and an estimate; poll `cutmaster_job_status`. About 0.06 s a frame plus 0.06 s a person on an M4 Pro (pose reads crops of a decode up to 1920 px), plus 0.03 s a 720p frame for the overlay clip. The job never calls Resolve, so Resolve stays free. Frames are offsets from the first visible frame of the item.
4. **Open the contact sheet** (`contact_sheet.path`). Every person is numbered; a number is a track. If there are several people, ask which numbered one is meant. A person who returns after a cut is a new number, because the tracker restarts at each shot cut.
5. **Read the numbers** and quote them, do not say "looks good": `quality.mean_score` (under 0.5 means the pose is guessing: the result warns), `quality.joints_seen_share`, `quality.jitter_px_per_frame` before and after smoothing, `quality.frames_without_person`, and each track's first and last frame. The first frame of a range, and the first few frames after a cut, have no pose: the tracker needs a few frames to confirm a person.
6. **Place and prove.**
   - Clip: `cutmaster_place_matte(**place_with)`; read `delta_frames` (0 means aligned). Then `cutmaster_capture_frame` at the start, middle and end and **look**: the skeleton or glow must sit on the person.
   - Fusion effect: build the effect in the item's comp first (`cutmaster_add_fusion_comp`, then `cutmaster_fusion_add_tool` for each tool and `cutmaster_fusion_connect`). A round dot that follows a joint is an `EllipseMask` on a `Background`, merged over the plate (`Merge` with the plate on its Background input; MediaOut must come from MediaIn). Then `cutmaster_attach_joint(pose_file=<pose_index>, track=N, joint="right_wrist", timeline_item_id=…, tool_name=…, input_name="Center")`. It keys one PolyPath key per frame in one undo step, reads the keys back, exports three frames and draws a yellow ring where the joint is. Pass `probe_colour=[r, g, b]` (the effect's colour) to have it measure the effect against the ring, then open at least one marked image.
7. **Review loop.** If the pose slides or flips: a shorter range, a different `model` (the choices are listed in `cutmaster_describe_tool`), `analysis_fps=0` (every frame, the default), or say that the shot is too dark or too small for 2D pose. Each change re-runs the job and writes a new sheet; compare the two sheets.
8. **Then the full range**, with the estimate said out loud.
9. **Always say** what ran and its licence line (`licence` and `licence_note` in the result: ViTPose, RF-DETR and ByteTrack are Apache-2.0, YuNet is MIT), that nothing left the machine, and that the source clip was not modified.

## What to know

- **Weights are fetched on purpose.** A tool call never downloads. If it refuses with `POSE_UNAVAILABLE`, give the user the exact `cutmaster-ai models fetch …` commands the error lists (`vitpose-base`, `rfdetr-nano` or `rfdetr-small`, `yunet`), and `pip install 'cutmaster-ai[body]'` if the extra is missing.
- **Joint names** are the COCO 17: nose, left_eye, right_eye, left_ear, right_ear, left_shoulder, right_shoulder, left_elbow, right_elbow, left_wrist, right_wrist, left_hip, right_hip, left_knee, right_knee, left_ankle, right_ankle. Left and right are the person's own, so a person facing the camera has their right wrist on the left of the picture. A bare "wrist" or "hand" is refused: ask which side.
- **A joint that is hidden** (behind the back, out of frame) is interpolated between the frames where it was seen, and the overlay does not draw it where the score is low. A joint at the frame edge is clipped; the frame check says so instead of judging it.
- **Coordinates.** Pose is in source pixels. The Fusion keys are normalised to the source frame (a comp's `MediaIn` delivers the source's own size whatever the timeline), x from the left and y from the bottom, so any Point input such as `Center` takes them as they are. `offset_px=[0, -60]` sits the effect above the wrist.
- **Keys are limited, and why.** The path is one XYPath with a BezierSpline per axis, all keys written in one call: 240 keys take 0.1 s, 1000 keys 0.25 s, 4000 keys about 2 s on this build, so one `cutmaster_attach_joint` call writes at most 4000 keys (the most frames a tracking run holds). For a longer range or fewer keys use `every_n_frames` (3 or 4 is smooth for most motion; the last frame is always keyed). If the XYPath route fails the tool says so (`route` is `polypath`) and writes a PolyPath key by key, which is slow and costs more per key the more keys the input holds (1000 keys about 13 s, 3000 about 12 minutes), so that fallback takes at most 1000 keys.
- **Existing paths.** The tool refuses an input that already has an XYPath or a PolyPath, whatever range it covers, because two animations on one input would mix. `replace=True` removes the whole old path (the modifier and its splines, every key) and reports how many keys it held in `replaced_keys`; it does not remove any other kind of modifier (disconnect that first). An input with an expression is refused. A path made by hand with `comp.XYPath()` and assigned to an input reads back right but renders the default value after the first frame, so never build one that way; this tool uses `AddModifier`.
- **A pose belongs to its picture.** The tool refuses a pose made from another timeline item, another clip or another file, and a retimed item. If the item was re-trimmed since tracking, it shifts the keys to the same picture and says by how many frames. Run `cutmaster_track_body` on a timeline item (not a pool clip) when the result is going on the timeline: a pool clip run has no `place_with`.
- **Hidden joints and gaps.** `hidden` in the result lists the frames where the joint was under the score line (behind the body, off screen, the person lost). Those keys are interpolated guesses; say so, or pass `skip_hidden=True`. A joint never seen on the range is refused. A track's `gaps` are where the tracker lost the person: nothing is drawn or keyed there. `suspected_id_swaps` are frames where the person jumps farther than a body in one frame: look at them on the sheet before trusting the track.
- **Frame checks** use the item's Pan, Tilt and Zoom as read now; rotation, flips, crops and keyframed transforms are not modelled (the result lists `item_transform` and warns). The overlay clip does not inherit the item's Inspector transform: if the item has one, put the same values on the overlay item.
- **Colour and alpha.** The overlay is Rec.709 and straight alpha; after `cutmaster_place_matte`, `matte_clip.alpha_mode` should read Straight.
- **Files Resolve stores rotated** (a phone portrait clip with a rotation tag) are refused by the tracker: rotate the file upright first. Non-square pixels are warned about.
- **Limits.** At most 4000 frames a run (split longer ranges); the overlay's disk size is checked first. Another model job (SAM 3, a cutout) running makes this one wait its turn, and the result says how long.
- **Not in this slice:** picking a person by words, 3D, shadows, retiming (a retimed item and a clip at another rate than the timeline are refused, like `cutmaster_segment_object`).
