"""Pin the FastMCP behaviours the foundations rely on (L0-F-001, F-044; D5: stay on 3.4.x).

Each test uses a private in-memory server and the in-memory ``Client``, so a FastMCP bump that
changes any of (a)-(g) fails here and not in a user's client.
"""

from __future__ import annotations

import asyncio
import json
import threading

import fastmcp
from fastmcp import Client, FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.utilities.types import Image


def _server() -> FastMCP:
    mcp = FastMCP("contract")

    @mcp.tool
    def typed(a: int, flag: bool = False) -> str:
        return f"{a}|{flag}"

    @mcp.tool
    def fails() -> str:
        raise ToolError("RESOLVE_VERSION_TOO_OLD: needs 21.2\nUpdate Resolve.")

    @mcp.tool
    def where() -> str:
        return threading.current_thread().name

    @mcp.tool
    def takes_dict(d: dict) -> str:
        return json.dumps(d)

    @mcp.tool(
        title="Annotated", annotations={"readOnlyHint": True}, meta={"cutmaster": {"c": "read"}}
    )
    def annotated() -> str:
        return "ok"

    @mcp.tool(output_schema=None)
    def image_and_text() -> list:
        return ["caption", Image(data=b"\x89PNG\r\n", format="png")]

    return mcp


async def _call(name: str, args: dict | None = None):
    async with Client(_server()) as client:
        return await client.call_tool(name, args or {}, raise_on_error=False)


def run(coro):
    return asyncio.run(coro)


def test_version_is_the_pinned_series():
    major, minor = (int(p) for p in fastmcp.__version__.split(".")[:2])
    assert (major, minor) == (3, 4), f"D5: stay on FastMCP 3.4.x, found {fastmcp.__version__}"


def test_a_unknown_argument_is_an_error_not_dropped():
    res = run(_call("typed", {"a": 1, "bogus": 2}))
    assert res.is_error
    assert "Unexpected keyword argument" in res.content[0].text


def test_b_tool_error_text_reaches_the_client_unmasked():
    res = run(_call("fails"))
    assert res.is_error
    text = res.content[0].text
    assert text.startswith("RESOLVE_VERSION_TOO_OLD: needs 21.2")
    assert "Update Resolve." in text


def test_c_string_booleans_and_ints_are_coerced():
    res = run(_call("typed", {"a": "24", "flag": "false"}))
    assert not res.is_error
    assert res.content[0].text == "24|False"


def test_d_dict_sent_as_a_json_string_is_rejected():
    """True today; F-026 turns the generic message into a helpful one."""
    res = run(_call("takes_dict", {"d": '{"a": 1}'}))
    assert res.is_error
    assert "valid dictionary" in res.content[0].text


def test_e_sync_tools_run_off_the_event_loop_thread():
    async def go():
        loop_thread = threading.current_thread().name
        res = await _call("where")
        return loop_thread, res.content[0].text

    loop_thread, tool_thread = run(go())
    assert tool_thread != loop_thread, "sync tools must not run on the event-loop thread"


def test_f_title_annotations_and_meta_round_trip_through_list_tools():
    async def go():
        async with Client(_server()) as client:
            return {t.name: t for t in await client.list_tools()}

    tool = run(go())["annotated"]
    assert tool.title == "Annotated"
    assert tool.annotations.readOnlyHint is True
    assert tool.meta["cutmaster"] == {"c": "read"}


def test_g_list_tools_order_is_deterministic():
    async def names():
        async with Client(_server()) as client:
            return [t.name for t in await client.list_tools()]

    first, second = run(names()), run(names())
    assert first == second


def test_image_plus_text_round_trips_through_call_tool():
    res = run(_call("image_and_text"))
    assert not res.is_error
    assert [type(c).__name__ for c in res.content] == ["TextContent", "ImageContent"]
    assert res.content[0].text == "caption"


def test_the_real_server_default_does_not_mask_errors():
    from cutmaster_ai.config import mcp

    assert getattr(mcp, "_mask_error_details", False) in (False, None)
