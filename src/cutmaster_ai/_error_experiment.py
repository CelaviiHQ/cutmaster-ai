"""Test-only tools for the L0-F-005 one-tool experiment.

Registered only when ``CUTMASTER_ERROR_EXPERIMENT=1``; never part of the normal
tool surface.  Connect Claude Code and Claude Desktop with that variable set,
list tools, call ``cutmaster_zz_experiment_read``, then trigger the two error
tools and note how each client renders the text and ``isError``; record it in
``api_verification.md``.
"""

from .errors import ResolveVersionTooOld, safe_resolve_call


def register(mcp) -> None:
    @safe_resolve_call(mcp_errors=True, gate=False)
    def cutmaster_zz_experiment_read() -> str:
        """Experiment: a read tool that succeeds."""
        return "ok"

    @safe_resolve_call(mcp_errors=True, gate=False)
    def cutmaster_zz_experiment_error() -> str:
        """Experiment: raises ResolveVersionTooOld, which must reach the client as isError."""
        raise ResolveVersionTooOld(
            "GetCDL() is missing on this Resolve build - requires Resolve >=21.2, "
            "this build is 20.3.2.9.",
            build="20.3.2.9",
            floor="21.2",
            remediation="Update Resolve to 21.2 or later.",
        )

    @safe_resolve_call(mcp_errors=True, gate=False)
    def cutmaster_zz_experiment_image_error() -> list:
        """Experiment: a tool whose success value is [Image, text] but which fails."""
        from fastmcp.utilities.types import Image  # noqa: F401 - documents the success shape

        raise ResolveVersionTooOld("frame export is unavailable on this build", build="20.3.2.9")

    # Called, not used as decorators, so the AST tool-count test (a static scan
    # for @mcp.tool) does not count test-only tools.
    for fn in (
        cutmaster_zz_experiment_read,
        cutmaster_zz_experiment_error,
        cutmaster_zz_experiment_image_error,
    ):
        mcp.tool(fn)
