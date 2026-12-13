### Added

- Fusion animation and graph tools: `cutmaster_fusion_add_modifier` (spline, path, Follower; display names accepted), `cutmaster_fusion_add_keyframe`, `cutmaster_fusion_get_keyframes`, `cutmaster_fusion_delete_keyframe`, `cutmaster_fusion_bulk_set_inputs`, `cutmaster_fusion_bulk_set_expressions` (Lua; refused when `CUTMASTER_DISABLE_CODE_EXECUTION` is set), `cutmaster_fusion_disconnect`, `cutmaster_fusion_get_inputs`, `cutmaster_fusion_get_outputs`, `cutmaster_fusion_set_attrs`, `cutmaster_fusion_copy_tool`, `cutmaster_fusion_add_mask`. Every write is one undo step, never under a lock, and read back.
- `cutmaster_set_title_text` and `cutmaster_get_title_text` write and read a title's or Text+ clip's text through its Fusion comp (`SetProperty` cannot).
- `cutmaster_install_fusion_template` installs a `.setting` template into `Fusion/Templates/<Edit|Fusion>/<category>/`, with twelve bundled templates (effects, transitions, titles, generators) listed under `settings` by `cutmaster_list_fuse_templates`. New templates need a Resolve restart.
- `cutmaster_search_api` and `cutmaster_describe_api` answer "does Resolve have X?" from the packaged per-build surface files and the trap table, with no Resolve connection.
- Every Fusion tool that takes a comp now takes `comp_name`, `scope` (`item`, `page` for the comp open on the Fusion page, `effect` for a clip's Fusion effect, with `effect_index`) next to `comp_index`.

### Changed

- A refused `AddModifier` (a NestControl header, a bad id) leaves an orphan modifier tool in Fusion's comp; the new tools remove it.
