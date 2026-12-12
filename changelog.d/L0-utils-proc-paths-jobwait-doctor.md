### Added
- Platform: `utils/proc.py` is one subprocess helper with stdin closed, a hard timeout that kills the whole process tree, detached launch for Resolve, and `which_tool` that finds Homebrew tools under launchd and GUI clients (L0-F-020).
- Platform: `utils/paths.py` provides `is_within` and output-path confinement (warn by default, `CUTMASTER_OUTPUT_POLICY=enforce` to refuse), safe file names and atomic writes (L0-F-021).
- Platform: `utils/jobwait.py` starts and polls the six non-blocking Resolve calls (transcribe, slate, subtitles, scene cuts, smart reframe, quick export) and returns a status record instead of trusting the start call (L0-F-050).
- Platform: a background-job table (`utils/jobs.py`) with `cutmaster_job_status` and `cutmaster_list_jobs` tools for operations that outlast the client's tool timeout (L0-F-043).
- Platform: `cutmaster-ai doctor [--json]` diagnoses why Resolve will not connect, with a `Fix:` line per problem (L0-F-038).
