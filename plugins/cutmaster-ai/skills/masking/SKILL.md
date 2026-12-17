---
name: masking
description: Choose how to cut an object out of a shot and carry the matte into Resolve. Use when asked to mask, rotoscope, key, isolate, cut out or separate a person, product, phone screen, hand or background, or to put something behind or in front of a moving subject. Compares Magic Mask, the built-in keyer, SAM 2.1 mattes (cutmaster_segment_object, cutmaster_place_matte), depth clips (cutmaster_estimate_depth) and CorridorKey, and carries the lessons from the validated phone-screen compositing work: one matte per object, check the overlay, keep an occluder on top.
---

# /masking: pick the matte, make it, place it

A matte is only as good as the check you do on it. Choose the cheapest route that holds the edge, look at the result on real frames, then place it.

If a tool refuses, quote the remediation line its error carries. Do not invent menu paths or UI steps.

## Which route

| The shot | Use | Why |
|---|---|---|
| A solid green or blue backdrop | `cutmaster_chroma_key` | A Fusion DeltaKeyer inside Resolve. Nothing to install, every parameter read back. Try it first whenever there is a screen. |
| A subject Resolve can track from a click, and you are at the Color page with the operator | Magic Mask (`cutmaster_create_magic_mask`) | Zero install. It only tracks a mask the operator already seeded in the Magic Mask palette: on an item with no seeded mask it returns `needs_operator` with the steps. Run `cutmaster_find_magic_masks` before a render, because an untracked mask can fail the render. |
| An object that must come out as a matte file (a phone, a product, a hand, a person on a plain-ish background) and Magic Mask did not hold the edge or cannot be seeded from here | SAM 2.1: `cutmaster_segment_object`, then `cutmaster_place_matte` | Prompts by point and box from the API, no operator. Soft mattes, forward and backward over a range. Optional install: `pip install 'cutmaster-ai[sam]'`. Weights download once on first use. |
| Hair, glass or motion blur against a green screen, where the keyer leaves a halo | CorridorKey | **Planned, not built.** It will be an adapter over a user-installed CorridorKey that needs a supported GPU. Until it exists use `cutmaster_chroma_key` and SAM. |
| A depth map | Resolve Studio's own Depth Map effect first; `cutmaster_estimate_depth` when you need the depth as a clip on disk | The effect and Magic Mask are the zero-dependency route. The tool runs Depth Anything V2 Small outside Resolve and writes a depth clip. Optional install: `pip install 'cutmaster-ai[depth]'`. |

Magic Mask and the chroma keyer live in Resolve and need Resolve Studio. SAM runs outside Resolve, on this machine (Apple `mps`, falling back to `cpu`), and sends no frames anywhere. Its first run downloads the model from huggingface.co (`docs/PRIVACY.md`).

## The SAM route, step by step

1. **Look at a frame first.** `cutmaster_capture_frame` (needs Resolve 21.1.2 or later) at the frame you will prompt on. Read the object's pixel position off it. Coordinates are pixels of the source file, not of the timeline.
2. **One object per matte.** Name each object and give it its own prompt. Do not ask one prompt for a thing and what covers it.
   - A **surface** (a phone screen, a pill, a sign): a box round it plus one positive point on it.
   - An **occluder** (a thumb, a hand, a hair strand over the surface): a positive point on it and a negative point (label 0) on the surface behind it, prompted on a frame where it really is over the surface.
3. **Start the job.** `cutmaster_segment_object` with the timeline item id (or media pool clip id), the objects, and the range. It returns a `job_id` at once; poll `cutmaster_job_status`. About 2 minutes per object for 90 frames at 1280 px on an M-series Mac with the default `small` model; `base_plus` and `large` are slower and finer. The job never calls Resolve, so Resolve stays free.
4. **Open the debug sheet before anything else.** It tints every object over evenly spaced frames. Check each object on its own colour. Then read `coverage` and `warnings`: `empty_frames` means the point missed the object, and a mask over 90% of the frame means the prompt took more than the object.
5. **Place it.** `cutmaster_place_matte` imports the matte and puts it on the track above its source, on the same frames, and reads back track, start, end and duration (`delta_frames` 0 means aligned). Pass the `place_with` values the job returned. A `prores4444` matte carries its alpha, so above the source it paints white where the object is; make a `gray` matte when a tool wants the matte as a picture, or attach it as an external matte with `cutmaster_add_clip_mattes`.
6. **Look again** at frames in the motion and at the edge at 3 to 5 times zoom, in Resolve, not only in the sheet.

Frame numbers are offsets from the first visible frame of the item (0 is its first frame on the timeline), the same space `ExportFrame` uses. The tool refuses a retimed item and a clip whose rate differs from the timeline's, because those frames do not map one to one.

## What the validated work taught (StoreMingle b-roll and the ad-production compositing skill)

- **A box prompt often takes the whole object.** A box round a phone screen returned the phone, case and chin. Check the overlay, then narrow the box, add a negative point, or split the lit glass from the body by brightness.
- **A first point can return nothing.** In one shot the finger prompt gave an empty mask until the point moved onto the fingertip. Empty frames in the result are that case.
- **One matte per object, and every layer keyed to the same mattes.** The letters, the flash, the squash and the finger must all use one finger matte and one face shape, moved by one transform, or halos and rings show at the seams.
- **Keep the occluder on top.** Composite the replacement under the hand matte, using the same eroded hand matte everywhere. A wide cut-out leaves a black ring round the finger; a blurred finger edge left in the lower layer rides along as a ghost.
- **Clean to the hull.** SAM leaks onto what is beside the object. Keep the mask inside the object's own convex hull, keep the largest piece, fill the notch a finger cuts. A face is convex, so its hull is the true face.
- **Do not refit to every frame.** SAM's edge flickers by about 1 px. Per-frame refits shake. Keep a smoothed offset on a track, or a median of a frame and its two neighbours (a median keeps a real jolt and drops one-frame flicker).
- **Measure before smoothing.** Decide whether the surface is still, moving rigidly or changing shape, from numbers, not looks. Lock the still stretch; track only the motion.
- **SAM alone did not place a phone screen.** Placing a replacement screen also needs corners read by hand, a tracked quad and an edge refit. That chain is product work (corners, track, refine, UI warp) and lives in the storemingle-ops compositing scripts, not in this package. SAM gives the silhouette and the hand; it does not give the corners.
- **Weak spots to expect:** notch rims, faint dotted edges at 9x zoom and above, and frames where the object is edge-on (fade the replacement in there). A pale halo of screen light on a thumb pulls the matte; pull the hand matte in rather than widening it.
- **Re-rendered files play stale in Resolve.** A matte is written under a new name (`-r2`, `-r3`) when the name is taken, so Resolve never plays its cached decode of the old file. Place the new clip.
- **A model cannot rotoscope for you.** A vision model's corner marks were about 12 px off; use one to grade a result, not to draw it.

## The depth route

Use Resolve Studio's own Depth Map effect (and Magic Mask) when it does the job: no install, no export. Reach for `cutmaster_estimate_depth` when the depth has to exist as a clip on disk, for a Fusion or Color-page matte, a defocus, fog or a relight, or when the built-in effect does not hold the shot.

1. **Start the job.** `cutmaster_estimate_depth` with the timeline item id (or media pool clip id) and the range. It returns a `job_id` at once; poll `cutmaster_job_status`. Same frame-offset rules and refusals as `cutmaster_segment_object` (no retimed item, same rate as the timeline). The default model is Depth Anything V2 Small (Apache-2.0). `model="base"` or `"large"` gives more detail but is CC-BY-NC-4.0 (non commercial); the result's `licence_note` says so, and the choice is the user's. About 0.1 to 0.2 seconds per frame on an M-series Mac once the model is loaded; the first run downloads the weights from huggingface.co.
2. **Open the preview sheet first.** Each cell is the plate over its depth map. The depth should rise smoothly toward the camera, hold its shape from cell to cell and not step in brightness. `mean_frame_change` is the average frame-to-frame change on a 0 to 1 scale; a few thousandths is steady, a few hundredths means flicker.
3. **Read it as relative depth.** There is no metric scale: near is white (set `invert` for near black), and one range for the whole clip (the 1st to 99th percentile over every frame) keeps it from pumping. Far detail is compressed when a near subject fills the frame; thin edges and glass are soft.
4. **Place it.** `cutmaster_place_matte` takes the depth clip unchanged: the `place_with` values the job returned, the same track-above, same-frames placement and readback (`delta_frames` 0). The default `gray` output is a picture of depth with 16-bit samples into ProRes luma; `prores4444` puts the depth in the alpha channel, in 8-bit steps.

## Traps

- Do not render a video-only timeline to check a matte; it can stall Resolve's background renderer. Check frames with `cutmaster_capture_frame`.
- Matte clips are written at the source's own frame rate. A timeline at another rate is refused rather than conformed silently.
- SAM is an optional extra. Without it `cutmaster_segment_object` refuses with a remediation naming `cutmaster-ai[sam]`; quote it. Depth is another: `cutmaster_estimate_depth` names `cutmaster-ai[depth]`.
- Source media is never modified. Mattes are new files under `~/Documents/resolve-exports/mattes`, and `cutmaster_place_matte` adds a track item, nothing else.
