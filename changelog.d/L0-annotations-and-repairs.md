### Added

- Every tool now carries MCP annotations (read-only, destructive, idempotent, open-world hints), a sentence-case title and `safety:*` tags, applied when the tool registers; `tools/list` grows by about 46 KB (budget raised). The surface snapshot lists them.
- `CUTMASTER_SAFE_MODE` and `CUTMASTER_DISABLE_CODE_EXECUTION` now take effect at server start (`safety.install`).
- The MCP handshake reports the package version; the server instructions lead with a task-category map and describe Studio-only scripting from 21.1.
- `resolve://doctor`; `resolve://version` adds `build` and `scripting_preference`. Resources hold the Resolve call gate when it is on and return a JSON error with a `code`.
- `resolve.api_constant`, `named_constant`, `export_spec`, `resolve_version`; `constants.EXPORT_SPECS`, `NODE_CACHE_NAMES`, `RETIME_PROCESS_NAMES`, `MOTION_ESTIMATION_NAMES`, `COMPOSITE_MODE_NAMES`, `KEYFRAME_MODE_NAMES`, `VERSION_TYPE_IDS`, `ALL_SENTINEL`, `FLAG_COLORS`: constants are read from the live handle by name.
- A plugin that registers tools without annotations gets one startup warning naming them.
- `scripts/verify_render_presets.py` (read-only check of the render presets against the connected Resolve).

### Fixed

- Render presets `dnxhd`, `dnxhr`, `exr`, `proxylt` and `tiff` named codec ids that do not exist on 21.2.1; they now use `DNxHD1080p145`, `DNxHRHQ`, `RGBHalf`, `ProRes422P` and `RGB16`.
- `constants.KEYFRAME_MODES` no longer lists the undocumented `Composite: 3`.
- Finding the scripting module, library and app: both Support-folder spellings, the per-user copy, every installed bundle and the running one; a directory that holds `DaVinciResolveScript.py` beats an empty one; `RESOLVE_SCRIPT_LIB` is honoured.
- Media-pool lookups (`_collect_clips_recursive`, `_find_clip_by_name`, `_find_bin`) no longer overwrite on a name collision (`A001.mov` and `A001.wav`) and log the other matches; `_find_bin` accepts the printed `Master/...` path and refuses the bare root.
- Connecting to the free edition raises `StudioRequired` instead of failing on the first Studio-gated call.
- `scripts/install.py` no longer overwrites a client config it cannot parse (it refuses and exits non-zero), reads JSON with comments and trailing commas, writes atomically and drops empty environment values.
- `scripts/audit_api_surface.py` counts a bound method used as a value and `compat._try(obj, "Method")` as wrapping; `KNOWN_PHANTOMS` is empty and the phase-2 phantom gate test is no longer `xfail`.
