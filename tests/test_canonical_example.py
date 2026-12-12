"""The worked example follows every convention it demonstrates (L0-F-040)."""

from __future__ import annotations

import ast
import asyncio
import json
from pathlib import Path

import pytest
from _static_scan import SCANNERS, VISITORS
from examples import canonical_tool as ex

from cutmaster_ai.errors import AddressNotFound, InvalidAddress, WriteNotApplied
from cutmaster_ai.safety import classes

SOURCE = Path(ex.__file__).read_text()


class FakeItem:
    def __init__(self, uid, name="old", applies=True):
        self._uid, self._name, self._applies = uid, name, applies

    def GetUniqueId(self):
        return self._uid

    def GetName(self):
        return self._name

    def SetName(self, name):
        if self._applies:
            self._name = name
        return True  # Resolve answers True even when it did not apply


class FakeTimeline:
    def __init__(self, uid, items):
        self._uid, self._items = uid, items

    def GetUniqueId(self):
        return self._uid

    def GetName(self):
        return f"name-{self._uid}"

    def GetTrackCount(self, kind):
        return 1 if kind == "video" else 0

    def GetItemListInTrack(self, kind, idx):
        return self._items if (kind, idx) == ("video", 1) else []


class FakeProject:
    def __init__(self, timelines):
        self._tls = timelines
        self.current = timelines[0]

    def GetTimelineCount(self):
        return len(self._tls)

    def GetTimelineByIndex(self, i):
        return self._tls[i - 1]

    def GetCurrentTimeline(self):
        return self.current

    def SetCurrentTimeline(self, tl):
        self.current = tl
        return True


class FakeResolve:
    def GetCurrentPage(self):
        return "edit"

    def OpenPage(self, page):
        return True


@pytest.fixture
def world():
    item = FakeItem("i1")
    tl_a = FakeTimeline("tlA", [])
    tl_b = FakeTimeline("tlB", [item])
    return FakeResolve(), FakeProject([tl_a, tl_b]), item


def test_core_writes_and_reports_the_readback_record(world):
    resolve, project, item = world
    out = ex.rename_item_core(resolve, project, "tlB", "i1", "new")
    assert out == {"requested": "new", "readback": "new", "verified": True}
    assert item.GetName() == "new"


def test_core_does_not_leave_a_different_timeline_current(world):
    resolve, project, _ = world
    ex.rename_item_core(resolve, project, "tlB", ("video", 1, 0), "new")
    assert project.current.GetUniqueId() == "tlA"


def test_a_write_resolve_acknowledged_but_did_not_apply_raises(world):
    resolve, project, item = world
    item._applies = False
    with pytest.raises(WriteNotApplied):
        ex.rename_item_core(resolve, project, "tlB", ("video", 1, 0), "new")


def test_bad_arguments_raise_typed_errors(world):
    resolve, project, _ = world
    with pytest.raises(InvalidAddress):
        ex.rename_item_core(resolve, project, "tlB", ("video", 1, 0), "   ")
    with pytest.raises(AddressNotFound):
        ex.rename_item_core(resolve, project, "no-such-timeline", ("video", 1, 0), "x")


def test_tool_runs_through_the_mcp_client_and_returns_json_str(world, monkeypatch):
    from fastmcp import Client

    resolve, project, _ = world
    monkeypatch.setattr("cutmaster_ai.resolve._boilerplate", lambda: (resolve, project, None))
    monkeypatch.setenv("CUTMASTER_GATE", "0")

    async def go():
        async with Client(ex.build_server()) as client:
            return await client.call_tool(
                "cutmaster_rename_example_item",
                {"timeline": "tlB", "item": "i1", "new_name": "z"},
                raise_on_error=False,
            )

    res = asyncio.run(go())
    assert not res.is_error, res.content[0].text
    assert json.loads(res.content[0].text) == {"requested": "z", "readback": "z", "verified": True}


def test_the_example_is_classified_as_a_write():
    assert classes.class_of("cutmaster_rename_example_item") == classes.WRITE


@pytest.mark.parametrize("name", sorted(VISITORS))
def test_the_example_passes_every_static_rule(name):
    tree = ast.parse(SOURCE)
    assert VISITORS[name](tree, "tools/canonical_tool.py") == 0, name


def test_every_static_rule_has_a_ratchet():
    assert set(SCANNERS) <= set(json.loads((Path(__file__).parent / "ratchets.json").read_text()))
