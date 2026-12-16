"""Every tool-facing timeline-item index is 1-based, whichever lane owns the tool.

``item_index=1`` is the first item on the track; ``0`` is refused with one message
(``addressing.item_index_below_one``).  The sweep reads the registered tools, so a new
tool with an item-index parameter is checked without being listed here.
"""

import asyncio
import re

import pytest

import cutmaster_ai  # noqa: F401  (registers every tool)
from cutmaster_ai import addressing
from cutmaster_ai.config import mcp
from cutmaster_ai.errors import AddressNotFound

SINGLE = re.compile(r"(^|_)item_index$")
MANY = re.compile(r"(^|_)item_indices$")


def _tools():
    return asyncio.run(mcp.list_tools())


def _item_index_params(tool):
    props = (tool.parameters or {}).get("properties", {})
    return {n: p for n, p in props.items() if SINGLE.search(n) or MANY.search(n)}


SWEPT = [(t, n, p) for t in _tools() for n, p in _item_index_params(t).items()]


def test_the_sweep_finds_the_item_tools_of_every_lane():
    names = {t.name for t, _, _ in SWEPT}
    for expected in (
        "cutmaster_set_item_property",  # timeline
        "cutmaster_create_magic_mask",  # media pool / clip AI
        "cutmaster_get_node_graph",  # colour
        "cutmaster_copy_grades",
        "cutmaster_fusion_add_tool",  # Fusion
        "cutmaster_apply_dctl_to_node",
        "cutmaster_chroma_key",
        "cutmaster_batch_apply_lut",  # grade workflow
        "cutmaster_color_assist",  # intelligence
    ):
        assert expected in names
    assert len(SWEPT) >= 60


@pytest.mark.parametrize(
    ("tool", "param", "schema"), SWEPT, ids=[f"{t.name}.{n}" for t, n, _ in SWEPT]
)
def test_item_index_parameters_are_one_based(tool, param, schema):
    if SINGLE.search(param):
        # unset (None) means "the clip under the playhead" on the tools that offer it
        assert schema.get("default") in (1, None), f"{tool.name}.{param} default is not 1"
    # the Args entry of the docstring becomes the parameter's schema description
    text = schema.get("description") or ""
    assert "1-based" in text, f"{tool.name}: say that {param} is 1-based"
    assert "0-based" not in text, f"{tool.name}: {param} is documented as 0-based"


def test_no_tool_describes_an_item_index_as_zero_based():
    for tool in _tools():
        for line in (tool.description or "").splitlines():
            if re.search(r"item_ind(ex|ices)", line):
                assert "0-based" not in line and "zero-based" not in line, tool.name


def test_the_zero_refusal_message_is_the_one_every_tool_uses():
    msg = addressing.item_index_below_one(0)
    assert "1-based" in msg and "timeline_item_id" in msg
    from tests.resolve_fakes import FakeItem, FakeTimeline

    tl = FakeTimeline(tracks={"video": [[FakeItem("a", "a", 0, 10)]], "audio": [], "subtitle": []})
    with pytest.raises(AddressNotFound) as exc:
        addressing.resolve_item(tl, ("video", 1, 0))
    assert str(exc.value) == msg
