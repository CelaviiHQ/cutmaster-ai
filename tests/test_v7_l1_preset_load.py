"""L1: ``load_render_preset_checked`` against what 21.2.1.7 does (measured 2026-12-15).

``LoadRenderPreset`` of the preset loaded last returns True and changes nothing, even after
``SetCurrentRenderFormatAndCodec`` pinned another format; loading any other preset first makes
the load take.  An audio-only preset reads back ``{'format': 'unknown', 'codec': ''}``.
"""

from __future__ import annotations

import json

import pytest

from cutmaster_ai.errors import WriteNotApplied
from cutmaster_ai.tools import render as R

PRESETS = {
    "H.264 Master": ("mov", "H264"),
    "YouTube - 1080p": ("mp4", "H264"),
    "Audio Only": ("unknown", ""),
}


class Project:
    def __init__(self):
        self.pair = ("mp4", "H264")
        self.last = None
        self.loads: list[str] = []

    def GetRenderPresetList(self):
        return list(PRESETS)

    def GetCurrentRenderFormatAndCodec(self):
        return {"format": self.pair[0], "codec": self.pair[1]}

    def SetCurrentRenderFormatAndCodec(self, fmt, codec):
        self.pair = (fmt, codec)
        return True

    def LoadRenderPreset(self, name):
        self.loads.append(name)
        if name not in PRESETS:
            return False
        if name != self.last:  # the measured no-op: the same preset as the last load
            self.pair = PRESETS[name]
        self.last = name
        return True


def test_a_plain_load_reads_the_format_back():
    project = Project()
    out = R.load_render_preset_checked(project, "Audio Only")
    assert (out["format"], out["codec"], out["reloaded_through"]) == ("unknown", "", None)
    assert project.loads == ["Audio Only"]


def test_a_load_that_changed_nothing_goes_through_another_preset():
    project = Project()
    R.load_render_preset_checked(project, "Audio Only")
    project.SetCurrentRenderFormatAndCodec("mp4", "H264")  # a script pins a video format
    out = R.load_render_preset_checked(project, "Audio Only")
    assert (out["format"], out["codec"]) == ("unknown", "")
    assert out["reloaded_through"] == "H.264 Master"
    assert project.pair == ("unknown", "")


def test_a_preset_that_really_has_the_current_format_is_left_loaded():
    project = Project()
    R.load_render_preset_checked(project, "YouTube - 1080p")
    out = R.load_render_preset_checked(project, "YouTube - 1080p")
    assert (out["format"], out["codec"]) == ("mp4", "H264")
    assert project.last == "YouTube - 1080p"


def test_a_refused_load_raises():
    with pytest.raises(WriteNotApplied):
        R.load_render_preset_checked(Project(), "Nope")


def test_the_tool_returns_the_readback(monkeypatch):
    project = Project()
    monkeypatch.setattr(R, "_boilerplate", lambda: (object(), project, None))
    monkeypatch.setattr(R, "restoring_page", lambda resolve: __import__("contextlib").nullcontext())
    out = json.loads(R.cutmaster_load_render_preset.__wrapped__("Audio Only"))
    assert out == {
        "loaded": "Audio Only",
        "format": "unknown",
        "codec": "",
        "reloaded_through": None,
    }
