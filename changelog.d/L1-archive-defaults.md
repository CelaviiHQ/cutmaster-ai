### BREAKING
- `cutmaster_archive_project`: `archive_src_media` now defaults to False; source/proxy media are refused unless `acknowledge_trap=True`; refuses the open project; saves first.
### Changed
- `cutmaster_save_project` now calls `ProjectManager.SaveProject`, refuses "Untitled Project", and returns JSON `{saved, project}`.
