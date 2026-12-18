---
name: masking
description: Choose how to cut an object out of a shot and carry the matte into Resolve. Use when asked to mask, rotoscope, key, isolate, cut out or separate a person, product, phone screen, hand or background, or to put something behind or in front of a moving subject. Compares Magic Mask, the built-in keyer, SAM 2.1 mattes by words, box or point (cutmaster_segment_object, cutmaster_place_matte), one-call subject cutouts (cutmaster_cutout_subject), depth clips (cutmaster_estimate_depth) and CorridorKey, and carries the lessons from the validated phone-screen compositing work: one matte per object, check the overlay, keep an occluder on top.
---

# /masking: pick the matte, make it, place it

A matte is only as good as the check you do on it. Choose the cheapest route that holds the edge, look at the result on real frames, then place it.

If a tool refuses, quote the remediation line its error carries. Do not invent menu paths or UI steps.

## Which route

| The shot | Use | Why |
|---|---|---|
| A solid green or blue backdrop | `cutmaster_chroma_key` | A Fusion DeltaKeyer inside Resolve. Nothing to install, every parameter read back. Try it first whenever there is a screen. |
| A subject Resolve can track from a click, and you are at the Color page with the operator | Magic Mask (`cutmaster_create_magic_mask`) | Zero install. It only tracks a mask the operator already seeded in the Magic Mask palette: on an item with no seeded mask it returns `needs_operator` with the steps. Run `cutmaster_find_magic_masks` before a render, because an untracked mask can fail the render. |
| One named object that must come out as a matte file (a phone, a product, a hand) and Magic Mask did not hold the edge or cannot be seeded from here | SAM 2.1: `cutmaster_segment_object` with `text` ("a hand"), then `cutmaster_place_matte` | Say what it is; a detector boxes it and SAM follows it, with no operator and no pixel coordinates. A box or points still work when you know them. Soft mattes, forward and backward over a range. Optional install: `pip install 'cutmaster-ai[sam]'`. Weights download once on first use. |
| The whole foreground subject (a person, an animal, a product on a plain backdrop), no prompt, hair that must stay soft | `cutmaster_cutout_subject`, then `cutmaster_place_matte` | BiRefNet cuts out whatever is salient in front, one call, a soft edge that keeps hair. It takes everything in front (the man, the phone and the hand together), so for one thing among several use SAM. Optional install: `pip install 'cutmaster-ai[cutout]'`. About 1 GB of weights on first use. |
| Hair, glass or motion blur against a green screen, where the keyer leaves a halo | CorridorKey | **Planned, not built.** It will be an adapter over a user-installed CorridorKey that needs a supported GPU. Until it exists use `cutmaster_chroma_key` and SAM. |
| A depth map | Resolve Studio's own Depth Map effect first; `cutmaster_estimate_depth` when you need the depth as a clip on disk | The effect and Magic Mask are the zero-dependency route. The tool runs Depth Anything V2 Small outside Resolve and writes a depth clip. Optional install: `pip install 'cutmaster-ai[depth]'`. |

Magic Mask and the chroma keyer live in Resolve and need Resolve Studio. SAM and the detector run outside Resolve, on this machine (Apple `mps`, falling back to `cpu`), and BiRefNet runs on the CPU through ONNX Runtime; none of them sends frames anywhere. Their first run downloads the model from huggingface.co (`docs/PRIVACY.md`).

## The SAM route, step by step

1. **Look at a frame first.** `cutmaster_capture_frame` (needs Resolve 21.1.2 or later) at the frame you will prompt on. Read the object's pixel position off it. Coordinates are pixels of the source file, not of the timeline.
2. **One object per matte.** Name each object and give it its own prompt. Do not ask one prompt for a thing and what covers it. Prefer words: `{"name": "hand", "text": "a hand"}` (see "Masks from words" below). Where you need to place the prompt yourself:
   - A **surface** (a phone screen, a pill, a sign): a box round it plus one positive point on it.
   - An **occluder** (a thumb, a hand, a hair strand over the surface): a positive point on it and a negative point (label 0) on the surface behind it, prompted on a frame where it really is over the surface.
3. **Start the job.** `cutmaster_segment_object` with the timeline item id (or media pool clip id), the objects, and the range. It returns a `job_id` at once; poll `cutmaster_job_status`. About 0.5 s a frame per object on an M-series Mac with the default `small` model (measured 0.45 to 0.65 s on `mps`, so about a minute per object for 90 frames); `base_plus` and `large` are slower and finer. The job never calls Resolve, so Resolve stays free.
4. **Open the debug sheet before anything else** (and, for a `text` object, the detection overlay first; see below). It tints every object over evenly spaced frames. Check each object on its own colour. Then read `coverage` and `warnings`: `empty_frames` means the point missed the object, and a mask over 90% of the frame means the prompt took more than the object.
5. **Place it.** `cutmaster_place_matte` imports the matte and puts it on the track above its source, on the same frames, and reads back track, start, end and duration (`delta_frames` 0 means aligned). Pass the `place_with` values the job returned. A `prores4444` matte carries its alpha, so above the source it paints white where the object is; make a `gray` matte when a tool wants the matte as a picture, or attach it as an external matte with `cutmaster_add_clip_mattes`.
6. **Look again** at frames in the motion and at the edge at 3 to 5 times zoom, in Resolve, not only in the sheet.

Frame numbers are offsets from the first visible frame of the item (0 is its first frame on the timeline), the same space `ExportFrame` uses. The tool refuses a retimed item and a clip whose rate differs from the timeline's, because those frames do not map one to one.

## Masks from words

Give an object as `text` instead of a box or points: `cutmaster_segment_object(source, objects=[{"name": "phone", "text": "a phone"}, {"name": "hand", "text": "a hand"}])`. An open-vocabulary detector (OWLv2 by default, Apache-2.0) boxes each phrase on the prompt frame; the box prompts SAM, which tracks it through the shot. The detector reads the prompt frame only.

- **Use a plain noun phrase.** "a phone", "a hand", "a coffee cup". Put the prompt frame (`frame`) where the object is fully in view.
- **Look at the detection overlay first.** The job result's `detections` lists, per object, the box used, its score, any other boxes found and the near misses, and `overlay` is a PNG of the prompt frame with every box labelled and scored (the one used drawn thick). If the box is on the wrong thing, fix the phrase or give a box; do not trust the matte.
- **Nothing is guessed.** No match: that object is skipped, the warning says how close the best box came, and when nothing matches no SAM pass runs. Several matches: `matches="best"` (the default) uses the top box and lists the rest in `also_found` with a warning; `matches="all"` makes one matte per box (`hand-1`, `hand-2`). A best score under the detector's low line (0.20 for OWLv2, 0.60 for Grounding DINO) is warned about, as it should be: OWLv2 scores a clearly visible hand at 0.2 to 0.3 and a phone at 0.8, so a low score is a reason to look, not a failure. `min_score` moves the cut.
- **Refine, do not replace.** `text` may carry `points`: a negative point on what the box must not take. With `matches="all"` each point goes only with the box that holds it. Names must stay unique: `matches="all"` names its mattes `name-1`, `name-2`, so do not name another object like that.
- **When a detector misses.** Try the other one (`detector="grounding-dino-tiny"` or `"grounding-dino-base"`): it finds rarer nouns but also reports objects that are not there (it scored "a dog" at about 0.35 on a frame with no dog), so its default cut is 0.40 and its `no_match` is less reliable than OWLv2's.
- **What it fixed.** On the StoreMingle phone insert the earlier single-point prompt on the hand left out the right-hand fingers on every frame (about 11% of their skin pixels inside the matte); the same hand prompted as "a hand" took them on every frame (about 78%, the rest being shadow and the classifier). A box gives SAM the whole object's extent, which one point cannot.

## The one-call cutout route

`cutmaster_cutout_subject` takes the item (or clip) id and a range, no prompt. BiRefNet decides the foreground subject on every frame and writes one matte clip, in the same form as the SAM mattes, so `cutmaster_place_matte` takes it unchanged.

1. **Start the job.** It returns a `job_id`; poll `cutmaster_job_status`. It runs on the CPU through ONNX Runtime and is slow: seconds per frame, not frames per second (the start response gives an estimate and the result reports `model_per_frame`), so cut a short range first: the full model took 4.3 to 4.9 s a frame on an M4 Pro (`lite` about 2.3). It also needs a lot of RAM: the peak is about 13 GB for `birefnet` and 11 GB for `lite` however short the range (the activations at 1024 by 1024, not the weights), and the start response warns on a machine with under 24 GB. A range over `max_frames` (240) is refused with its estimated time; pass a larger `max_frames`, or 0, only when you mean to wait. Frames stream through in chunks, so a long range costs time, not memory, and one cutout runs at a time. `model="lite"` is smaller and faster. Both are MIT and the result names the licence of the model that ran; a Hugging Face id you pass is yours to check. It uses the community ONNX export, not the model repository's own code, so no `trust_remote_code` runs on your machine.
2. **Open the preview sheet first.** Each cell is the cutout over flat magenta with its matte beneath: halos, holes and lost strands of hair show there. The result warns when the matte looks wrong (a large partial-coverage share, which means part of the subject is semi-transparent, seen with the full model on a two-person shot; or an edge that jumps between frames): then use `lite` or SAM. A second cutout started while one runs waits, and `waited_for_another_cutout` reports that, not `total`. Then read the numbers: `coverage` (`empty_frames` means there was no clear subject), `mean_frame_change` (whole-frame flicker), `edge_change` (flicker on the edge pixels only, the number that matters) and `soft_share` (how much of the edge is partial coverage: near zero is a hard cut-out) and `soft_area` (partial coverage as a share of the whole matte: 4 to 8% is normal).
3. **Know what it takes.** It cuts everything salient in front, squashed to 1024 by 1024 before the model sees it, so a thin object at a distance or a busy scene may come out as one blob. For one thing among several use SAM with `text`.
4. **Place it** with the `place_with` values the job returned, as for any matte.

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
- SAM is an optional extra. Without it `cutmaster_segment_object` refuses with a remediation naming `cutmaster-ai[sam]`; quote it. Depth is another: `cutmaster_estimate_depth` names `cutmaster-ai[depth]`. The subject cutout is a third: `cutmaster_cutout_subject` names `cutmaster-ai[cutout]`. Before suggesting an install, run `cutmaster-ai doctor` (or read `resolve://doctor`): its Models section says which of these this machine runs comfortably, which only with a warning (the cutout peaks at 11 to 13 GB of memory), and gives the install line.
- Source media is never modified. Mattes are new files under `~/Documents/resolve-exports/mattes`, and `cutmaster_place_matte` adds a track item, nothing else.
