"""cutmaster_smart_reframe tells the truth about a result (review of #8): Smart Reframe leaves an
item shown at its fitted size letterboxed while Resolve reports Complete, so the tool fits the item
first, compares the exported frames and says whether the picture changed."""

from __future__ import annotations

import json

import numpy as np
import pytest
from resolve_fakes import FakeTimeline
from test_v7_l2_ai_ingest import AIItem, AIProject, FakeResolveUI

from cutmaster_ai.tools import clip_ai
from cutmaster_ai.tools import media_pool as mpt

DONE = [
    {"JobStatus": "Inactive"},
    {"JobStatus": "Analyzing", "CompletionPercentage": 30},
    {"JobStatus": "Complete"},
]


class FitItem(AIItem):
    """An item with a Scaling property, as the real one reads (0 default, 2 fit, 3 fill)."""

    def __init__(self, *a, scaling=0, **k):
        super().__init__(*a, **k)
        self.props["Scaling"] = scaling
        self.sets = []

    def GetDuration(self):
        return self._end - self._start

    def SetProperties(self, values):
        self.sets.append(dict(values))
        self.props.update(values)
        return True


class MismatchTimeline(FakeTimeline):
    behaviour = "scaleToFit"

    def GetSetting(self, key=None):
        if key == "timelineInputResMismatchBehavior":
            return self.behaviour
        return super().GetSetting(key) if key else dict(self.settings)


@pytest.fixture
def sr(monkeypatch):
    monkeypatch.setenv("CUTMASTER_MCP_ERRORS", "1")
    monkeypatch.setattr(mpt, "STATUS_POLL_SECONDS", 0.01)
    monkeypatch.setattr(mpt, "STATUS_GRACE_SECONDS", 0.05)
    monkeypatch.setattr(clip_ai, "_require_studio", lambda feature: None)
    holder = {"frames": [], "reasons": []}

    def build(scaling=0, readings=DONE):
        item = FitItem("a", "A", 0, 100, scaling=scaling)
        tl = MismatchTimeline(tracks={"video": [[item]], "audio": [[]]})
        project = AIProject(tl, readings)
        monkeypatch.setattr(clip_ai, "_boilerplate", lambda: (FakeResolveUI(), project, object()))
        holder["item"] = item
        return item

    def middle(item, tl):
        frames = holder["frames"]
        return (frames.pop(0), None) if frames else (None, "no frame")

    monkeypatch.setattr(clip_ai, "_middle_frame", middle)
    holder["build"] = build
    return holder


def _same():
    return np.zeros((8, 4, 3), int)


def _other():
    return np.full((8, 4, 3), 40, int)


def _call(**kw):
    return json.loads(clip_ai.cutmaster_smart_reframe(timeline_item_id="a", **kw))


def test_a_fitted_item_is_filled_first_and_the_change_is_reported(sr):
    item = sr["build"](scaling=0)  # project default at scale-to-fit
    sr["frames"] += [_same(), _other()]
    out = _call()
    assert item.sets == [{"Scaling": 3}] and item.props["Scaling"] == 3
    assert out["done"] is True and out["applied"] is True and out["picture_change"] == 40.0
    assert out["scaling"] == {"was": 0, "set_to": 3, "restored": False} and out["warnings"] == []


def test_an_explicit_fit_item_is_filled_too(sr):
    item = sr["build"](scaling=2)
    sr["frames"] += [_same(), _other()]
    assert _call()["scaling"]["was"] == 2 and item.props["Scaling"] == 3


def test_done_without_a_change_is_reported_as_not_applied_and_the_scaling_is_put_back(sr):
    item = sr["build"](scaling=0)
    sr["frames"] += [_same(), _same()]
    out = _call()
    assert out["done"] is True and out["applied"] is False and out["picture_change"] == 0.0
    assert any("did not change" in w and "narrower than the clip" in w for w in out["warnings"])
    assert item.props["Scaling"] == 0 and out["scaling"]["restored"] is True


def test_fill_first_off_leaves_the_item_and_says_why_nothing_happened(sr):
    item = sr["build"](scaling=0)
    sr["frames"] += [_same(), _same()]
    out = _call(fill_first=False)
    assert item.sets == [] and out["scaling"] is None and out["applied"] is False
    assert any("fitted size" in w and "fill_first" in w for w in out["warnings"])


@pytest.mark.parametrize("scaling", [1, 3, 4])
def test_an_item_that_is_not_fitted_is_not_touched(sr, scaling):
    item = sr["build"](scaling=scaling)
    sr["frames"] += [_same(), _other()]
    out = _call()
    assert item.sets == [] and out["scaling"] is None and out["applied"] is True


def test_the_project_default_is_only_fit_when_the_project_scales_to_fit():
    item = FitItem("a", "A", 0, 100, scaling=0)
    assert clip_ai._scaled_to_fit(item, MismatchTimeline()) is True
    other = MismatchTimeline()
    other.behaviour = "scaleToCrop"
    assert clip_ai._scaled_to_fit(item, other) is False
    item.props["Scaling"] = "unreadable"
    assert clip_ai._scaled_to_fit(item, MismatchTimeline()) is False


def test_the_wait_running_out_gives_applied_null_not_a_claim(sr):
    sr["build"](readings=[{"JobStatus": "Inactive"}, {"JobStatus": "Initializing"}])
    sr["frames"] += [_same(), _other()]
    out = _call(wait_seconds=0.1)
    assert out["done"] is False and out["applied"] is None and out["picture_change"] is None
    assert any("status_only" in w for w in out["warnings"])


def test_a_frame_that_cannot_be_exported_gives_applied_null_and_the_reason(sr):
    sr["build"]()
    out = _call()  # no frames queued: the helper answers "no frame"
    assert out["done"] is True and out["applied"] is None
    assert any("not checked on the picture: no frame" in w for w in out["warnings"])


def test_an_unwritable_scaling_is_an_error_not_a_silent_skip(sr):
    item = sr["build"](scaling=0)
    item.SetProperties = lambda values: True  # takes the call, changes nothing
    from fastmcp.exceptions import ToolError

    with pytest.raises(ToolError, match="Fill"):
        clip_ai.cutmaster_smart_reframe(timeline_item_id="a")


def test_the_middle_frame_needs_export_frame_and_names_what_is_missing():
    pixels, why = clip_ai._middle_frame(FitItem("a", "A", 0, 100), FakeTimeline())
    assert pixels is None and "ExportFrame" in why


def test_the_middle_frame_is_the_one_in_the_middle_of_the_item(monkeypatch, tmp_path):
    from contextlib import contextmanager

    from PIL import Image

    asked = []
    png = tmp_path / "f.png"
    Image.fromarray(np.full((6, 3, 3), 9, np.uint8)).save(png)

    @contextmanager
    def fake(frames, **kw):
        asked.append((list(frames), kw["format"]))
        yield [{"path": str(png)}]

    class WithExport(FakeTimeline):
        def ExportFrame(self, *a):
            return True

    monkeypatch.setattr(clip_ai.media, "captured_frames", fake)
    pixels, why = clip_ai._middle_frame(FitItem("a", "A", 1000, 1100), WithExport())
    assert why is None and pixels.shape == (6, 3, 3) and pixels.max() == 9
    assert asked == [([1050], "png")]
    monkeypatch.setattr(
        clip_ai.media, "captured_frames", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x"))
    )
    pixels, why = clip_ai._middle_frame(FitItem("a", "A", 0, 100), WithExport())
    assert pixels is None and "could not be compared" in why  # a check that cannot run says so
