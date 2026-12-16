---
name: fusion-templates
description: Author and install a Fusion .setting template (a title, generator, transition or effect that appears in Resolve's Effects library), or a Fuse, DCTL or script. Use when asked to make a custom title, lower third, wipe or look, to install one of the bundled templates, or when an installed template does not show up. Covers the mandatory category folder, the gotchas that make a template load but not work, install then verify, and what needs a restart.
---

# /fusion-templates: author a `.setting`, install it, find it

A `.setting` template is a macro saved from the Fusion page. Resolve indexes a folder tree of them and lists them in the Effects library. This skill is the authoring workflow; the tools install and check files. Editing a live Fusion comp is the `vfx` agent's job, not this skill's.

If a tool refuses, quote the remediation line its error carries. Do not invent menu paths or UI steps.

Adapted in part from the setting-file authoring docs of davinci-resolve-mcp (MIT, https://github.com/samuelgursky/davinci-resolve-mcp, `docs/authoring/`); the lifecycle facts below were measured here on 21.2.1.7.

## Choose the kind first

| Kind | Edit-page category folder | Shape |
|---|---|---|
| Title | `Titles` | a generator with `StyledText`: no image input, one output |
| Generator | `Generators` | no image input, one output |
| Transition | `Transitions` | two image inputs, one output |
| Effect | `Effects` | one image input, one output |
| Fusion macro | `Tools`, `Backgrounds`, ... | any (installed with `page` Fusion) |

**The category subfolder is mandatory.** `Templates/Edit/MyEffect.setting` (loose in `Edit/`) is invisible to the Edit page and silently appears in the Fusion page's library instead, so it looks installed in the wrong place. The install tool writes `<Templates>/<page>/<category>/<name>.setting` for you, and with `page` Edit accepts only the four Edit categories.

## Steps

1. **Start from a bundled template.** `cutmaster_list_fuse_templates` lists the bundled `.setting` files under `settings` (a title, a fade title, a lower third, a wipe, a cross dissolve, an iris, a glow, a vignette, a gradient, noise, a solid colour and a colour tint). Copy the nearest one and change it; do not write one from nothing. The bundle is adapted from davinci-resolve-mcp (MIT; its notice ships beside the files).
2. **Write the file.** Top level is `{ Tools = ordered() { MyEffect = GroupOperator { Inputs = ordered() {...}, Outputs = { MainOutput1 = InstanceOutput {...} }, Tools = ordered() {...} } }, ActiveTool = "MyEffect" }`. Exposed controls are `InstanceInput`s of internal nodes; `MainOutput1` is what Resolve reads. Prefix your group id (`CMMyTitle`) so it does not collide with stock ones. Check every item of the gotchas table below.
3. **Install.** `cutmaster_install_fusion_template(source_path=..., page="Edit", category="Titles", name=...)`, or `template_id=...` for a bundled one. An existing file is refused unless `overwrite`. The tool runs a static check (braces, the `Tools = ordered()` header); it cannot verify ports, so step 5 is the real test. Embedded render scripts are listed in `embedded_scripts`, and the install is refused when `CUTMASTER_DISABLE_CODE_EXECUTION` is set (a text scan, not a sandbox).
4. **Read `lifecycle` in the result.** Measured on 21.2.1.7:
   - titles, generators and transitions are found within about a minute of install, with no restart (a lookup made before the file existed may fail until then);
   - effects were not in `Resolve.GetEffectsList()` until Resolve restarted, if installed after the list was first read.
   When in doubt tell the user to restart Resolve; Resolve indexes the Templates folder at launch.
5. **Verify by placing it, then look at a frame.**
   - Title: `cutmaster_insert_fusion_title` (lands on V1; no track or frame argument; the result is structural only). For a title on V2 or above use `cutmaster_place_title_on_track`.
   - Generator: `cutmaster_insert_fusion_generator`. Transition: `cutmaster_add_transition` with category `fusion` (the clips need handles on that side; a result of none means no handle or a wrong name).
   - Effect: `cutmaster_list_available_effects` (Resolve 21.1.2 or later) then `cutmaster_add_effect`.
   - Set text with `cutmaster_set_title_text`; read it back with `cutmaster_get_title_text`.
   - Then `cutmaster_capture_frame` (needs Resolve 21.1.2 or later) at the template's start, middle and end and look. A template that loads can still draw nothing.
6. **If it does not show up:** move your file out of its folder and see whether the rest of the category reappears (a dangling reference can make a whole folder look empty), then check the gotchas.

## The gotchas

| # | Rule |
|---|---|
| 1 | Use `ordered()` for `GroupOperator.Inputs`, its `Tools` and `UserControls`; plain `{}` can reorder and scramble the inspector. |
| 2 | `ActiveTool` must name an entry in the outermost `Tools`. |
| 3 | Every `SourceOp = "Name"` must name a node in the same `Tools` list; you cannot reach across groups. A typo loads and does nothing. |
| 4 | `Source` names are case-sensitive and exact; copy them from a saved file. |
| 5 | A transition has no `Progress` parameter: internal `LUTLookup` nodes reading `Duration` give the 0 to 1 ramp. Feeding a static value plays in one frame. |
| 6 | A title with baked animation needs a `KeyStretcher` or it freezes after its native length. |
| 7 | A title's `MainOutput1.Source` is `"Result"` (stretched), not `"Output"`. |
| 8 | Generator nodes set `UseFrameFormatSettings = 1` or they lock to 1920x1080 and break on 4K. |
| 9 | A parameter name with a dot is written `["Gamut.SLogVersion"] = ...`. |
| 10 | `FuID` enum values must be exact; a wrong one silently falls back to the default. |
| 11 | Internal node names are unique within a group; duplicates are last one wins. |
| 12 | `Instance_X` with `SourceOp = "X"` at node level makes a live clone. |
| 13 | `CustomData` blocks are optional; strip them. |
| 14 | Resolve indexes Templates at launch; see step 4 for what measured otherwise. |
| 15 | Malformed Lua skips the file; a parseable file with a dangling reference can empty a category. |
| 16 | `Dissolve.Map` shapes a luma-ramp wipe; bright reveals first. |
| 17 | `Fuse.Wireless` only carries `UserControls`; it has no pixel output. |
| 18 | A file loose in `Templates/Edit/` falls through to the Fusion library (the category rule above). |
| 19 | `.alut3` files are LUTs, not compositions. They go to the LUT folder. |
| 20 | `ControlGroup = N` must equal the `InputN` number of the anchor row, not a free group id. |
| 21 | `Width` on an `InstanceInput` is inspector column width; on a mask it is the mask size. |
| 22 | Generator and text nodes with baked animation carry the same `GlobalOut` value across the group. |
| 23 | An Edit template must be wrapped in a `GroupOperator` with `InstanceInput`s; a bare node tree loads with a blank inspector. |
| 24 | Transition easing is `LUTLookup` with `LUTBezier`, not `BezierSpline` frame keys. A bare `LUTLookup` is a linear ramp. |
| 25 | `BTNCS_Execute` calls `tool:SetInput` with the exposed `InputN` key, not the internal parameter name. |
| 26 | Every OFX node needs the seven-field boilerplate block (`blendGroup`, `blendIn`, `blend`, `ignoreContentShape`, `legacyIsProcessRGBOnly`, `refreshTrigger`, `resolvefxVersion`); copy it from a working node. |

Found here: a title that exposes the Text+ `Red`, `Green`, `Blue`, `Alpha` controls changes the **background**; the text colour is `Red1`, `Green1`, `Blue1`, `Alpha1`. A title that did this rendered a solid colour frame. Upstream measured the numbered rules; the text colour fact and the lifecycle in step 4 were measured here.

## Fuses, DCTL and scripts are different installs

They are code or GPU kernels, not templates, and each has its own tool and lifecycle. Keep them apart from `.setting` files.

| Kind | Install | After install |
|---|---|---|
| Fuse (Lua) | `cutmaster_validate_fuse_source`, then `cutmaster_install_fuse` | a new Fuse needs a Resolve restart; add it with the id `Fuse.<registered id>` (`tool_id` in the result), not the bare id; an edited Fuse needs Reload in the Inspector |
| DCTL | `cutmaster_render_dctl_template`, then `cutmaster_install_dctl` | a new file: refresh the LUT list; a replaced file: Reset on the DCTL combo; ACES IDT and ODT need a restart |
| Script | `cutmaster_install_script` into `Fusion/Scripts/<category>/` | restart Resolve, then it is under Workspace > Scripts; `Utility` lists on all pages, `Comp` and `Tool` on Fusion, `Edit`, `Color`, `Deliver` on their page |

`cutmaster_list_fuse_templates` also lists the bundled Fuse scaffolds; `cutmaster_render_fuse_template` fills one in and syntax-checks it. A Fuse and a script run Lua with `os` and `io` in scope, so `cutmaster_install_fuse` and `cutmaster_install_script` are refused when `CUTMASTER_DISABLE_CODE_EXECUTION` is set; a DCTL has no operating-system access and is not gated. Upstream's reference examples `controls_demo` (inspector layout) and `notifychanged_demo` (dynamic controls) are in its `docs/authoring/fuse-dctl-authoring.md`: start there for control layout.

## What this build cannot do

- The lifecycle facts in step 4 were measured only on 21.2.1.7; on another build, tell the user to restart Resolve after installing.
- `cutmaster_add_transition` is live-checked only for the simple Cross Dissolve; a `fusion` category transition is measured for installed templates (21.2.1.7) and no further.
- A template that needs side files (`Setting:` assets, `.drfx` packages) needs another route; the tool installs the one file.
- Node creation in the Color page graph is not available on any build; that is the grade skills' business, not this one's.
- The Fusion page is not scriptable on every action; `docs/api-limitations.md` lists measured limits, and a colour-science write after the Fusion page has loaded freezes Resolve (the tool refuses; see the `grade-log` skill).

Deliverable: the installed file's path, the lifecycle the tool reported, and a frame you looked at showing the template drawing.
