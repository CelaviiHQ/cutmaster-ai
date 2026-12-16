"""The worked example every lane copies (L0-F-040).

A deliberately small tool that shows the whole v7 pattern in one place. Read it top to bottom
before writing a tool; ``tests/test_canonical_example.py`` proves it still follows every rule.

1. **Addressing.** Take ids or names, never a position that can shift: ``addressing.use_timeline``
   resolves the timeline without switching Resolve's current one unless a call needs it, and
   ``addressing.resolve_item`` raises ``AddressNotFound`` / ``AmbiguousAddress`` instead of
   guessing.
2. **The gate.** ``@safe_resolve_call`` holds the Resolve call gate for the body (one Resolve call
   at a time across the process) and turns exceptions into the typed MCP error.
3. **Restore what you touch.** ``context.restoring_page`` puts the page back; the timeline restore is
   done by ``use_timeline``.
4. **Write, then read back.** ``readback.verify_by_readback`` returns ``{requested, readback,
   verified}``; a write Resolve acknowledged but did not apply raises ``WriteNotApplied`` rather than
   reporting success.
5. **Typed errors.** Raise the classes in ``errors.py``; never ``return "Error: ..."`` (ratchet in
   ``tests/ratchets.json``).
6. **Safety class.** The name decides the class (``safety/classes.py``): ``cutmaster_rename_...``
   is a write. A tool that deletes needs the destructive registry (``safety/destructive.py``).
7. **Strings in, JSON out.** The tool returns ``str``: ``json.dumps`` of the result record.
8. **Positional arguments** on every Resolve method call; no discarded return values; no
   ``hasattr`` on Resolve objects (``errors.api_has`` instead); nothing on stdout.

The core function takes handles so it is testable with fakes; the registered tool is a thin
adapter that fetches the handles.
"""

from __future__ import annotations

import json

from cutmaster_ai import addressing, context, readback
from cutmaster_ai.errors import InvalidAddress, WriteNotApplied, safe_resolve_call


def rename_item_core(resolve, project, timeline_ref: str, item_ref, new_name: str) -> dict:
    """Rename one timeline item and prove it."""
    if not isinstance(new_name, str) or not new_name.strip():
        raise InvalidAddress("new_name must be a non-empty string")
    with (
        context.restoring_page(resolve),
        addressing.use_timeline(project, timeline_ref, calls=["GetItemListInTrack"]) as timeline,
    ):
        item = addressing.resolve_item(timeline, item_ref)
        result = readback.verify_by_readback(lambda: item.SetName(new_name), item.GetName, new_name)
    if result["verified"] is False:
        raise WriteNotApplied(
            f"SetName returned {result['write_result']!r} but the item is named "
            f"{result['readback']!r}, not {new_name!r}"
        )
    return {
        "requested": result["requested"],
        "readback": result["readback"],
        "verified": result["verified"],
    }


@safe_resolve_call
def cutmaster_rename_example_item(timeline: str, item: str, new_name: str) -> str:
    """Rename a timeline item (worked example; not registered on the real server).

    Args:
        timeline: Timeline unique id or name.
        item: Timeline item unique id.
        new_name: The new item name.
    """
    from cutmaster_ai.resolve import _boilerplate

    resolve, project, _ = _boilerplate()
    return json.dumps(rename_item_core(resolve, project, timeline, item, new_name))


def build_server():
    """A private FastMCP server carrying the example, for tests; the real one never sees it."""
    from fastmcp import FastMCP

    server = FastMCP("canonical-example")
    server.tool(cutmaster_rename_example_item)
    return server
