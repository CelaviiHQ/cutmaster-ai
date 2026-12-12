"""L0-F-026: JSON-string arguments and deterministic tools/list order."""

import asyncio

from fastmcp import Client, FastMCP

from cutmaster_ai.config import JsonStringArguments, SortedToolList


def server():
    s = FastMCP("t")

    @s.tool
    def zeta(d: dict, names: list[str], text: str = "", opt: dict | None = None) -> str:
        return f"{sorted(d.items())}|{names}|{text}|{opt}"

    @s.tool
    def alpha() -> str:
        return "a"

    @s.tool
    def mid() -> str:
        return "m"

    s.add_middleware(JsonStringArguments())
    s.add_middleware(SortedToolList())
    return s


def run(coro):
    return asyncio.run(coro)


def test_json_strings_are_parsed_for_object_and_array_params():
    async def go():
        async with Client(server()) as c:
            r = await c.call_tool(
                "zeta", {"d": '{"a": 1}', "names": '["x","y"]', "opt": '{"k": 2}'}
            )
            return r.content[0].text

    assert run(go()) == "[('a', 1)]|['x', 'y']||{'k': 2}"


def test_real_objects_and_string_params_untouched():
    async def go():
        async with Client(server()) as c:
            r = await c.call_tool(
                "zeta", {"d": {"a": 1}, "names": ["x"], "text": '{"not": "parsed"}'}
            )
            return r.content[0].text

    assert run(go()) == """[('a', 1)]|['x']|{"not": "parsed"}|None"""


def test_unparseable_string_still_names_the_bad_key():
    async def go():
        async with Client(server()) as c:
            r = await c.call_tool("zeta", {"d": "not json", "names": []}, raise_on_error=False)
            return r.is_error, r.content[0].text

    err, text = run(go())
    assert err and "d" in text


def test_wrong_json_type_is_not_coerced():
    async def go():
        async with Client(server()) as c:
            r = await c.call_tool("zeta", {"d": "[1]", "names": []}, raise_on_error=False)
            return r.is_error

    assert run(go()) is True


def test_tools_list_sorted_by_name():
    async def go():
        async with Client(server()) as c:
            return [t.name for t in await c.list_tools()]

    assert run(go()) == ["alpha", "mid", "zeta"]


def test_real_server_has_both_middlewares_and_sorted_listing():
    from cutmaster_ai.config import mcp

    kinds = {type(m).__name__ for m in mcp.middleware}
    assert {"JsonStringArguments", "SortedToolList"} <= kinds
