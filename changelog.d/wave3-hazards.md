### Changed

- `cutmaster_remove_motion_blur` refuses before it calls Resolve when the frames in scope would block the scripting bridge for more than `max_blocking_seconds` (default 120): measured on 21.2.1.7 at about 3.3 s per frame for the default 1920x1080 output and 0.35 s per frame with `RenderAtSourceRes`. The result still lands in `~/DaVinci Resolve Media/<project>/Renders`.
- `cutmaster_set_color_science_mode`, `cutmaster_set_project_setting('colorScienceMode')` and `set_color_space_keys` refuse once Resolve's log shows the Fusion page was loaded in the session (such a write froze Resolve for good in 4 of 9 runs); `acknowledge_trap=true` on `cutmaster_set_color_science_mode` writes anyway.
- `cutmaster_monitor_growing_file` says in its result that Resolve's watcher cannot be stopped from the API (it logs every 2 s until the project is closed and reopened) and that a clip follows a growing file without it.
