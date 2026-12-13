"""L8-E-027: safe-zone guides. Geometry, image and placement arithmetic offline; the Resolve half
against fakes that model the calls the plan relies on (no live Resolve was available)."""

from __future__ import annotations

import struct
import zlib

import pytest

from cutmaster_ai.cutmaster.core import safe_zones
from cutmaster_ai.cutmaster.media.formats import HORIZONTAL, SQUARE, VERTICAL_SHORT


def decode_png(path):
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat, ihdr = 8, b"", None
    while pos < len(data):
        (n,) = struct.unpack(">I", data[pos : pos + 4])
        kind, body = data[pos + 4 : pos + 8], data[pos + 8 : pos + 8 + n]
        crc = struct.unpack(">I", data[pos + 8 + n : pos + 12 + n])[0]
        assert crc == zlib.crc32(kind + body) & 0xFFFFFFFF
        if kind == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            idat += body
        pos += 12 + n
    w, h, depth, ctype, *_ = ihdr
    assert (depth, ctype) == (8, 6)
    raw = zlib.decompress(idat)
    stride = 1 + 4 * w
    assert len(raw) == stride * h
    rows = []
    for y in range(h):
        row = raw[y * stride : (y + 1) * stride]
        assert row[0] == 0
        rows.append(row[1:])
    return w, h, rows


def px(rows, x, y):
    return tuple(rows[y][4 * x : 4 * x + 4])


# --- geometry and image --------------------------------------------------------------------


def test_a_format_without_zones_has_none():
    assert not safe_zones.has_zones(HORIZONTAL) and safe_zones.zone_rects(HORIZONTAL) == []
    assert not safe_zones.has_zones(SQUARE)


def test_vertical_short_zones_in_pixels():
    rects = {r.edge: r for r in safe_zones.zone_rects(VERTICAL_SHORT)}
    assert set(rects) == {"top", "bottom", "right"}  # TikTok and Reels: no left band
    assert (rects["top"].y, rects["top"].h, rects["top"].w) == (0, round(1920 * 0.08), 1080)
    assert rects["bottom"].h == round(1920 * 0.18)
    assert rects["bottom"].y + rects["bottom"].h == 1920
    assert rects["right"].w == round(1080 * 0.12) and rects["right"].x + rects["right"].w == 1080
    assert rects["right"].y == rects["top"].h
    assert rects["right"].h == 1920 - rects["top"].h - rects["bottom"].h


def test_the_guide_png_tints_only_the_unsafe_bands(tmp_path):
    path = safe_zones.render_guide_png(VERTICAL_SHORT, tmp_path / "g" / "guide.png")
    w, h, rows = decode_png(path)
    assert (w, h) == (1080, 1920)
    tint = safe_zones.GUIDE_RGBA
    assert px(rows, 540, 10) == tint  # top band
    assert px(rows, 540, 1900) == tint  # bottom band
    assert px(rows, 1075, 960) == tint  # right band
    assert px(rows, 540, 960) == (0, 0, 0, 0)  # the safe middle is transparent
    assert px(rows, 5, 960) == (0, 0, 0, 0)  # no left band
    top, bottom = round(1920 * 0.08), round(1920 * 0.18)
    assert px(rows, 540, top - 1) == tint and px(rows, 540, top) == (0, 0, 0, 0)
    assert px(rows, 540, 1920 - bottom) == tint and px(rows, 540, 1920 - bottom - 1) == (0, 0, 0, 0)


def test_the_guide_timeline_name_is_per_format_and_size():
    assert (
        safe_zones.guide_timeline_name(VERTICAL_SHORT) == "CM Safe Zones vertical_short 1080x1920"
    )


@pytest.mark.parametrize(
    ("guide", "cut", "start", "expected"),
    [
        (240, 100, 86400, [(0, 100, 86400)]),
        (240, 240, 86400, [(0, 240, 86400)]),
        (240, 600, 86400, [(0, 240, 86400), (0, 240, 86640), (0, 120, 86880)]),
        (0, 100, 0, []),
        (100, 0, 0, []),
    ],
)
def test_pieces_cover_the_cut_end_to_end(guide, cut, start, expected):
    pieces = safe_zones.plan_pieces(guide, cut, start)
    assert [(p["start_frame"], p["end_frame"], p["record_frame"]) for p in pieces] == expected


# --- the Resolve half, against fakes --------------------------------------------------------


class Pool:
    def __init__(self, uid="pool-guide"):
        self.uid = uid

    def GetUniqueId(self):
        return self.uid


class GuideTl:
    def __init__(self, name, frames, pool=None):
        self.name, self.frames, self.pool = name, frames, pool

    def GetName(self):
        return self.name

    def GetStartFrame(self):
        return 0

    def GetEndFrame(self):
        return self.frames

    def GetMediaPoolItem(self):
        return self.pool


class Placed:
    def __init__(self, start, end):
        self.s, self.e = start, end

    def GetStart(self):
        return self.s

    def GetEnd(self):
        return self.e


class CutTl:
    def __init__(self, start=86400, frames=500, videos=2, add_track_works=True):
        self.start, self.frames, self.videos, self.add_ok = start, frames, videos, add_track_works
        self.names, self.items = {}, {}

    def GetStartFrame(self):
        return self.start

    def GetEndFrame(self):
        return self.start + self.frames

    def GetTrackCount(self, kind):
        return self.videos

    def AddTrack(self, kind):
        if self.add_ok:
            self.videos += 1
        return self.add_ok

    def SetTrackName(self, kind, idx, name):
        self.names[idx] = name
        return True

    def GetItemListInTrack(self, kind, idx):
        return self.items.get(idx, [])


class World:
    """Project and media pool: timelines by name, an import that returns one item."""

    def __init__(self, existing=None, import_works=True):
        self.timelines = list(existing or [])
        self.import_works = import_works
        self.imports = []
        self.created = []

    # addressing.resolve_timeline walks the project
    def GetTimelineCount(self):
        return len(self.timelines)

    def GetTimelineByIndex(self, i):
        return self.timelines[i - 1]

    def GetTimelineFromUniqueId(self, uid):
        return None

    def GetCurrentTimeline(self):
        return None

    # media pool
    def GetCurrentFolder(self):
        return None

    def ImportMedia(self, paths):
        self.imports.append(paths)
        return ["still-item"] if self.import_works else None

    def CreateTimelineFromClips(self, name, clips):
        tl = GuideTl(name, 120, Pool())
        tl.GetUniqueId = lambda: f"tl-{name}"
        self.timelines.append(tl)
        self.created.append(name)
        return tl


@pytest.fixture
def recorder(monkeypatch):
    """Replace the checked append with a recorder that 'places' items on the cut's track."""
    calls = []

    def fake_append(project, media_pool, segments, *, timeline=None, build=None):
        calls.append({"segments": segments, "timeline": timeline, "build": build})
        timeline.items[segments[0]["track_index"]] = [
            Placed(s["record_frame"], s["record_frame"] + s["end_frame"] - s["start_frame"])
            for s in segments
        ]
        return {"appended": len(segments), "errors": [], "items": []}

    from cutmaster_ai.cutmaster.resolve_ops import subclips

    monkeypatch.setattr(subclips, "append_subclips_with_ranges", fake_append)
    return calls


def named(tl, name):
    tl.GetUniqueId = lambda: f"tl-{name}"
    return tl


def test_no_zones_means_nothing_to_place(tmp_path):
    out = safe_zones.drop_safe_zones(World(), World(), CutTl(), HORIZONTAL, work_dir=tmp_path)
    assert out == {"added": 0, "reason": "format declares no safe zones"}


def test_the_guide_is_built_once_and_placed_on_a_new_top_track(tmp_path, recorder):
    world = World()
    cut = CutTl(start=86400, frames=500, videos=2)
    out = safe_zones.drop_safe_zones(
        world, world, cut, VERTICAL_SHORT, work_dir=tmp_path, build="21.2.1.7"
    )
    assert out["added"] == 5 and out["pieces"] == 5  # 120-frame guide, 500-frame cut
    assert out["track"] == 3 and cut.videos == 3 and cut.names[3] == safe_zones.TRACK_NAME
    assert out["verified"] is True and out["guide_timeline_created"] is True
    assert world.created == ["CM Safe Zones vertical_short 1080x1920"]
    assert world.imports and world.imports[0][0].endswith(
        "CM Safe Zones vertical_short 1080x1920.png"
    )
    [call] = recorder
    assert call["timeline"] is cut and call["build"] == "21.2.1.7"
    segs = call["segments"]
    assert {s["track_index"] for s in segs} == {3} and {s["media_type"] for s in segs} == {"video"}
    assert [s["record_frame"] for s in segs] == [86400, 86520, 86640, 86760, 86880]
    assert segs[-1]["end_frame"] == 20  # the last piece ends with the cut
    assert segs[0]["source_item_id"] == "pool-guide"
    assert (tmp_path / "cutmaster-guides" / "CM Safe Zones vertical_short 1080x1920.png").exists()


def test_an_existing_guide_timeline_is_reused_not_rebuilt(tmp_path, recorder):
    guide = named(GuideTl("CM Safe Zones vertical_short 1080x1920", 2000, Pool("existing")), "g")
    world = World(existing=[guide])
    out = safe_zones.drop_safe_zones(
        world, world, CutTl(frames=500), VERTICAL_SHORT, work_dir=tmp_path
    )
    assert out["guide_timeline_created"] is False and out["pieces"] == 1
    assert world.imports == [] and world.created == []
    assert recorder[0]["segments"][0]["source_item_id"] == "existing"


def test_a_failure_is_a_result_not_an_exception(tmp_path, recorder):
    world = World(import_works=False)
    out = safe_zones.drop_safe_zones(world, world, CutTl(), VERTICAL_SHORT, work_dir=tmp_path)
    assert out["added"] == 0 and "did not import the guide image" in out["reason"]
    assert recorder == []


def test_a_track_that_does_not_appear_is_a_failure_and_nothing_is_placed(tmp_path, recorder):
    world = World()
    out = safe_zones.drop_safe_zones(
        world, world, CutTl(add_track_works=False), VERTICAL_SHORT, work_dir=tmp_path
    )
    assert out["added"] == 0 and "AddTrack('video')" in out["reason"]
    assert recorder == []


def test_a_refused_placement_is_reported_with_its_reason(tmp_path, monkeypatch):
    from cutmaster_ai.cutmaster.resolve_ops import subclips

    monkeypatch.setattr(
        subclips,
        "append_subclips_with_ranges",
        lambda *a, **k: {"errors": ["segment[0]: source_item_id x not found"], "items": []},
    )
    world = World()
    out = safe_zones.drop_safe_zones(world, world, CutTl(), VERTICAL_SHORT, work_dir=tmp_path)
    assert out["added"] == 0 and "not found" in out["reason"] and out["track"] == 3


def test_a_placement_that_does_not_read_back_is_not_verified(tmp_path, monkeypatch):
    from cutmaster_ai.cutmaster.resolve_ops import subclips

    monkeypatch.setattr(
        subclips,
        "append_subclips_with_ranges",
        lambda *a, **k: {"errors": [], "items": []},  # claims success, places nothing
    )
    world = World()
    out = safe_zones.drop_safe_zones(world, world, CutTl(), VERTICAL_SHORT, work_dir=tmp_path)
    assert out["added"] == 0 and out["verified"] is False
