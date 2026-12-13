### Fixed

- `resolve_gate.released()` no longer corrupts the gate when it cannot re-acquire: the enclosing `hold` exits cleanly (it raised `RuntimeError: cannot release un-acquired lock`), and the body's own exception is never replaced by `ResolveBusy`. `released(strict=False)` returns the body's result instead of raising (used for the two ffmpeg segments in `utils/media.py`, which lost finished results).

### Added

- `hold(label, exclusive=True)` keeps the gate through `released()` and through `utils.jobwait` polling, for callers that must not be interleaved.
- Ledger: `DeleteGaps` follows the current timeline; `SetStartTimecode` acts on its handle and makes it current; `GetIsEnabled`, `SetIsEnabled`, `ClearMarkInOut` act on the handle (a disabled timeline cannot be made current); `GrabAllStills` and `Gallery.SetCurrentStillAlbum` leave Resolve on the Color page (`MOVES_PAGE`). New trap rows: DCTL compile error, unrenderable render jobs, `MonitorGrowingFile`, `Folder.Export`, `AddTool` on a Fuse, `Timeline.SetIsEnabled`.
