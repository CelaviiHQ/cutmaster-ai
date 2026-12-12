"""Background-job status tools (L0-F-043)."""

import json

from ..config import mcp
from ..utils import jobs


@mcp.tool
def cutmaster_job_status(job_id: str) -> str:
    """Get the state and result of a background job started by a long-running tool.

    Args:
        job_id: Id returned by the tool that started the job.
    """
    snap = jobs.job_status(job_id)
    if snap is None:
        return json.dumps({"error": f"Unknown job id: {job_id}"})
    return json.dumps(snap, indent=2, default=str)


@mcp.tool
def cutmaster_list_jobs() -> str:
    """List background jobs (newest first) with their state and elapsed time."""
    return json.dumps(jobs.list_jobs(), indent=2, default=str)
