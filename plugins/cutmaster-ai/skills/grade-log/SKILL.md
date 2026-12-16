---
name: grade-log
description: >
  Set up and guide the 6-node log footage colour grade (WB, EXP, SAT, CURVES, CST, LUT)
  on one clip or a whole track. Use when asked to grade log footage, set up a log
  workflow, apply a camera's log-to-Rec.709 transform and a film look LUT, or walk
  through the grade step by step. Node structure comes from a saved template, never
  from node creation, and the skill reports only what the tool read back.
---

# /grade-log — 6-Node Log Footage Color Grading

A structured, step-by-step color grading workflow for Log footage (Sony S-Log3,
ARRI LogC, BRAW, RED Log3G10, DJI D-Log, Panasonic V-Log, and more).

If a tool refuses, quote the remediation line its error carries. Do not invent menu paths or UI steps.

**Frame first.** Look at an exported frame (`cutmaster_capture_frame`, needs Resolve 21.1.2 or later) before and after the setup. A node count and a labels list cannot show a render-level failure.

## Why 6 Nodes?

Nodes process left-to-right. By placing corrections (WB, EXP, SAT, CURVES) **before**
the Color Space Transform, you work in the uncompressed Log space with maximum dynamic
range. The CST then converts to Rec.709, and the LUT adds a subtle film look on top.

```
[WB] → [EXP] → [SAT] → [CURVES] → [CST] → [LUT]
 Log space corrections          Rec.709   Film look
```

## Usage

```
/grade-log
/grade-log camera=sony-slog3
/grade-log camera=arri-logc lut=fuji3513-d60
/grade-log camera=bmpcc6k lut=decsfilm lut_gain=0.15
/grade-log camera=sony-slog3 all        ← apply to every clip on V1
```

## Step-by-Step Instructions

### Step 1 — Project Settings (do once per project)
- Go to **Project Settings → Color Management**
- Set both **Timeline color space** and **Output color space** to `Rec.709-A`
- On Mac this prevents color shift on export
- Save as a preset

### Step 2 — Setup (template route)
Run `cutmaster_setup_log_grade` with your camera format. **Node creation is not available on any build**: Resolve's `Graph.AddNode` does not exist, 21.2.1 included, so the tool cannot add nodes one by one. It builds the structure by applying a template saved from Resolve (a `.drx` with the six nodes WB, EXP, SAT, CURVES, CST, LUT), then reads the graph back.

Report only what the readback says:
- `structure_built` is true only when six nodes were read; `nodes_actual` is the count read.
- `strategy` says which route ran. With no template installed the existing nodes are kept (and labelled, which needs Resolve 21.1.2 or later) and the tool says the structure is missing. Then say plainly that the six-node structure was **not** built, and give the manual route: build the six nodes in the Color page yourself, or save a six-node grade as a PowerGrade and apply it with `cutmaster_apply_grade_from_drx` (a saved DRX is the template route). Never say "created 6 nodes" from the call alone.
- The CST LUT applied (or the manual instruction), the look LUT applied, `new_version` (the `log6 <time>` version the structure was built on) and `restore_version` (the grade as it was; load it with `cutmaster_load_version` to undo), and `ok`. `ok` is false when the structure or a requested LUT is missing.
- After a DRX apply Resolve invalidates the graph object it ran on, so the tool re-reads it with a fresh `GetNodeGraph()` before reporting; do the same if you read it yourself (`cutmaster_get_node_graph`, `cutmaster_probe_grade`).
- Switches to the Color page for the call and puts the page back (`stay_on_color_page` to stay).

### Step 3 — CST Node (Node 5)
If a built-in LUT was applied, verify it matches your camera's log profile.
If no LUT was available, manually drag **Color Space Transform** from Effects onto node 5 and set:
- **Input Color Space** → your camera's gamut (e.g. S-Gamut3.Cine)
- **Input Gamma** → your camera's log (e.g. S-Log3)

Your flat log footage will now look like standard Rec.709.

### Step 4 — White Balance (Node 1)
- Open the **Vectorscope** (2x Zoom, Show Skin Tone Indicator)
- Use the **Offset** wheel to center the blob
- Creative tip: leave slightly cool for overcast, warm for sunny

### Step 5 — Exposure (Node 2)
- Open the **Waveform** (Y mode): 0 = pure black, 100 = pure white
- Use **Lift** (shadows), **Gamma** (midtones), **Gain** (highlights)
- Softer than the Log wheels — avoids crushing shadows / clipping highlights
- Use **Offset** to uniformly lift underexposed footage (night shots)

### Step 6 — Saturation (Node 3)
- Bump global **Sat** from 50 → 60–70
- For specific colors (sky, foliage): **Curves → Hue vs Sat** → click color → drag up

### Step 7 — Curves / Contrast (Node 4)
- Draw a subtle **S-curve**: top-right anchor up (highlights), bottom-left anchor down (shadows)
- Optional: **Hue vs Hue** to shift foliage from yellow-green to richer teal-green

### Step 8 — The LUT (Node 6)
- The look LUT is on node 6. Its **Key Output Gain comes from the template (0.20)**, because the scripting API cannot set it on any build.
- A `lut_gain` other than 0.20 is **not applied** as a Key-tab value: up to 0.20 the tool approximates by blending a `.cube` look toward identity and applying that copy (`lut_gain_route` is `attenuated_lut`), and reports `lut_gain_applied: false`. A larger value, or a look that is not a `.cube`, keeps the template gain and says so. Pass that on honestly.
- If the user wants an exact gain, they set it: node 6, Key tab, Key Output Gain. The LUT should be barely visible but add warmth and texture.

## Available LUTs

| Key | LUT |
|-----|-----|
| `decsfilm` | DECSFILM.cube (custom, installed) |
| `kodak2383` | Rec.709 Kodak 2383 D65 (classic film) |
| `fuji3513-d55` | Rec.709 Fujifilm 3513DI D55 |
| `fuji3513-d60` | Rec.709 Fujifilm 3513DI D60 |
| `fuji3513-d65` | Rec.709 Fujifilm 3513DI D65 |

## Camera Formats

The `camera` parameter is **not Sony-only** — it works with any camera that shoots log.
Natural names and common model names all work as aliases.

### Cameras with automatic CST (built-in Resolve LUTs applied automatically)

| Key / Alias | Camera |
|-------------|--------|
| `slog3`, `sony fx3`, `sony a7s`, `zv-e1` | Sony FX3/FX6/FX9/A7S III/A1/ZV-E1 (S-Log3) |
| `arri-logc`, `alexa` | ARRI Alexa (LogC) |
| `bmpcc4k`, `pocket 4k` | Blackmagic Pocket 4K |
| `bmpcc6k`, `pocket 6k` | Blackmagic Pocket 6K |
| `braw-4k`, `braw-46k`, `braw-gen5` | Blackmagic 4K / 4.6K / Gen 5 |
| `red`, `red komodo`, `red monstro` | RED cameras (Log3G10) |
| `dji`, `dji phantom4`, `dji x7` | DJI legacy D-Log (Phantom 4, X7) |
| `vlog`, `gh5`, `gh6`, `s5`, `lumix` | Panasonic V-Log |
| `olympus`, `om system`, `omlog` | Olympus / OM System (OM-Log400) |
| `samsung`, `samsung-log` | Samsung Log |

### Cameras requiring manual CST (node 5 created + instructions provided)

These cameras use log formats **not** in Resolve's built-in LUT library. The tool creates node 5 labeled "CST" and returns exact instructions on what to do.

| Alias | Camera | What to do |
|-------|--------|------------|
| `osmo pocket 3`, `dji mini 4`, `mavic 3`, `air 3` | DJI D-Log M | Apply CST OFX: Input → DJI D-Gamut / D-Log M. Or download [DJI D-Log M LUT](https://www.dji.com/downloads/video/D-Log-M-LUT) |
| `insta360`, `x4`, `x3`, `insta360 ace` | Insta360 X4/X3/Ace/GO | Download [Insta360 LUT pack](https://www.insta360.com/download), pass path via `cst_lut_path` |
| `gopro`, `gopro hero`, `protune` | GoPro (Protune Flat) | Apply CST OFX: Input → GoPro Protune Flat |
| `iphone`, `iphone 16 pro`, `apple log` | iPhone 15/16 Pro (ProRes Log) | Apply CST OFX: Input → Apple Log |

### Custom CST LUT override

If you have a manufacturer LUT (e.g. downloaded DJI D-Log M LUT), pass it directly:

```
cutmaster_setup_log_grade(
  camera="osmo pocket 3",
  cst_lut_path="/path/to/DJI_DLog_M_to_Rec709.cube"
)
```

## Workflow Execution

When the user runs `/grade-log`, perform these steps in order:

1. Ask (or infer from context):
   - What camera/log format? (default: sony-slog3)
   - Apply to current clip or all clips? (default: current clip)
   - Which look LUT? (default: decsfilm)
   - LUT gain? (default: 0.20)

2. Call `cutmaster_setup_log_grade` with the resolved parameters

3. Report back, from the readback only:
   - The node count and labels read (`nodes_actual`, `structure_built`) and the strategy; if the structure was not built, say so and give the manual route
   - Which CST LUT was applied (or what to do manually)
   - Which look LUT was applied, and whether the gain was applied (`lut_gain_applied`)
   - Colour management: the `color_management` readback (Rec.709-A is accepted on 21.2.1.7)
   - The next-steps checklist
   - A frame you looked at after the setup

4. Offer to use `cutmaster_color_assist` for AI-powered CDL suggestions on the active clip.

## Tips

- **Less is more**: If it looks obviously color-graded, you've gone too far
- **LUT gain 0.10–0.25**: The exact number matters less than "barely visible"
- **Copy grades**: After grading one clip, use `cutmaster_copy_grade_to_all`. It **replaces each target's whole node graph**; without `confirm=true` it lists targets and refuses, and each target's original grade stays in its `restore_version` (the copy lands on a new `copied <time>` version)
- **Grab stills**: Use `cutmaster_grab_still` to snapshot grades for reference (it adds a still to the Gallery; see `export-stills`)
- **AI assist**: Use `cutmaster_color_assist` after setting up nodes for Gemini CDL suggestions

## Traps

| Trap | What to do | Confirmed on |
|---|---|---|
| No template installed: only one node exists | Report `structure_built: false`; give the manual route | 21.2.1.7 |
| Node labels | `cutmaster_set_node_label` needs Resolve 21.1.2 or later; labels are cleared by `ResetAllGrades` | DOC 21.2.1; tool readback on 21.2.1.7 |
| Key Output Gain cannot be set | It comes from the template (0.20); other values are reported `lut_gain_applied: false` | 21.2.1.7 |
| Graph object dead after a DRX apply | Re-read with `GetNodeGraph()` | DOC 21.2.1 |
| A DRX applied to a node-stack layer above 1 reports `unverified` | Say so | 21.2.1.7 |
| Look LUT resolves only against Resolve's master LUT folder | Built-in names work; the tool stages the file there; an absolute path outside is refused | 21.2.1.7 |
| `set_color_science_mode` after the Fusion page has loaded | Refused: such a write froze Resolve in 4 of 9 runs. Restart Resolve or change it in the UI | 21.2.1.7 |
| Colour management key names | `colorSpaceTimeline` and `colorSpaceOutput` are the keys; `Rec.709-A` reads back | 21.2.1.7 |

## What this build cannot do

- Node creation: `cutmaster_add_node`, `cutmaster_add_group_graph_node` and the node-building part of `cutmaster_setup_log_grade` are not available on any build. The structure comes from the template route only.
- Node labels (`cutmaster_set_node_label`) and node colour (`cutmaster_get_node_color`, `cutmaster_set_node_color`) need Resolve 21.1.2 or later.
- Reading a CDL back: `cutmaster_get_cdl` needs Resolve 21.2 or later. On a build below 21.2 a CDL can be written but the value cannot be read, so `verified` is null; say so.
- Applying a DRX to a node-stack layer (`cutmaster_apply_grade_from_drx`) needs Resolve 21.1.1 or later for the layer argument; above layer 1 the result is `unverified`.
- `Graph.SetNodeKeyOutputGain` does not exist on any build.
- Free edition: no scripting. Measured traps: `docs/api-limitations.md`; floors: `docs/skill-build-floors.md`.
