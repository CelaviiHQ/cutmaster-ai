### BREAKING
- Node tools (`cutmaster_get_node_graph`, `cutmaster_set_node_label`, `cutmaster_set_node_enabled`, `cutmaster_set_lut`, `cutmaster_get_lut`, `cutmaster_set_node_cache_mode`): `clip_level` is deprecated and ignored (it was passed to `GetNodeGraph` as a bool, which Resolve answers with False, so every default call failed). New `layer_index` (1-based), `timeline_graph` and `timeline_item_id`; the default target is the clip's own graph (L4-R-001).
- `cutmaster_add_node` and `cutmaster_add_group_graph_node` now raise `NOT_SUPPORTED_BY_API`: `Graph.AddNode` exists on no Resolve build. Use `cutmaster_apply_grade_from_drx` or `cutmaster_setup_log_grade`. Both tools are removed in the next release (L4-R-003).
- `cutmaster_apply_grade_from_drx`: calls `Graph.ApplyGradeFromDRX` (the old `Timeline.ApplyGradeFromDRX` does not exist). `grade_index` is a deprecated alias of `grade_mode`; new `item_ids`, `target`, `layer_index`, `group_name`, `reset_first`, `preserve_previous_version`, `all_layers`, `apply_type` (L4-R-010).
- `cutmaster_copy_grades` and `cutmaster_copy_grade_to_all` refuse without `confirm=True` and add a backup version on every target first (L4-R-009).
- `cutmaster_delete_stills` refuses without `confirm=True`; one invalid or negative index refuses the whole stills call (L4-R-021).
- `cutmaster_set_cdl` reports `{requested, applied, verified, readback, diagnosis}` and fails with the diagnosis instead of "Failed to set CDL values." (L4-R-005).
### Added
- `cutmaster_get_cdl` takes `node_index` and works on Resolve 21.2+ (it passed no node index before); on earlier builds it says CDL is write-only (L4-R-004).
- `cutmaster_get_node_graph` reports `enabled` (21.2+) and `color` (21.1.2+) where the build has them and the cache mode as the live constant name; `include_tools` is opt-in (L4-R-002).
- `cutmaster_reset_clip_grade` reports node records before and after, the labels that Resolve cleared, and can restore them (`restore_labels`) (L4-R-045).
- `cutmaster_list_gallery_albums`, `cutmaster_get_current_album`, `cutmaster_list_power_grade_albums` return `[{index, name, still_count}]`; the stills tools take `album_index` and `power_grade` (L4-R-018, L4-R-019, L4-R-020).
- `cutmaster_export_stills` accepts `drx`, writes through a private staging folder and names the closed Gallery panel when Resolve writes nothing (L4-R-022).
- LUT helper `set_lut_staged`: path as given, `RefreshLUTList()`, then a byte copy under the master LUT folder `MCP/`, with the form that worked reported. `cutmaster_install_lut_file` takes `overwrite`, accepts `.3dl .cube .dat .lut .olut`, mirrors into `MCP/`; `cutmaster_scan_lut_folder` scans the master folder and reports each LUT's `set_lut_path` (L4-R-026, L4-R-027, L4-R-028).
### Changed
- `cutmaster_setup_log_grade` builds the six nodes from a node-structure template (when installed), reads the node count and labels back, reports `strategy`, `structure_built` and `ok`, no longer claims "Created 6 nodes" unread, and no longer calls the nonexistent `SetNodeKeyOutputGain` (L4-R-034, L4-R-035, L4-R-036).
- `cutmaster_set_node_cache_mode` uses Resolve's `CACHE_*` constants (`Smart` is `CACHE_AUTO_ENABLED`, `On` is `CACHE_ENABLED`); the old table sent an invalid value for `On` (L4-R-007).
- The Osmo Pocket 3 uses the D-Log M LUT that ships in Resolve's master LUT folder (L4-R-029). Camera and look tables are master-relative (L4-R-039).
### Fixed
- `cutmaster_grab_still`, color group create/delete, `cutmaster_import_stills`, `cutmaster_set_node_label`, `cutmaster_set_node_enabled`, `cutmaster_set_lut` report what Resolve read back instead of the bool it returned.
- `cutmaster_apply_grade_from_drx` no longer reports "changed nothing" for a `.drx` that moves only the primaries: the item fingerprint now includes each node's CDL (measured on 21.2.1.7). A timeline or group target whose change cannot be read back is `status: "unverified"` instead of an error, and a refused group-graph apply says so (L4-R-010).
- `cutmaster_grab_still` puts the starting page back: `GrabStill` works from any page and itself switches Resolve to the Color page (L4-R-011).
- `cutmaster_copy_grade_to_all` and `cutmaster_copy_grades` refuse a source with no node graph (a generator answered `copied: []` as success).
- `cutmaster_reset_clip_grade` names the cache mode by constant in `before` and `after`; the docstring now says what a reset does on 21.2.1.7 (labels cleared, nodes reduced to one, cache mode back to `CACHE_AUTO_ENABLED`) (L4-R-045).
