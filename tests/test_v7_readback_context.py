"""L0-F-019/018/041: readback helpers, context managers, seek_verified."""

import pytest
from tests.resolve_fakes import (
    FakeFolder,
    FakeItem,
    FakeMediaPool,
    FakeProject,
    FakeTimeline,
)

from cutmaster_ai import context, readback
from cutmaster_ai.errors import (
    PlaybackActive,
    TimelineSwitchFailed,
    WriteNotApplied,
)

NOSLEEP = lambda _s: None  # noqa: E731


# --- verify_by_readback -----------------------------------------------------


def test_verified_tri_state():
    box = {}
    ok = readback.verify_by_readback(lambda: box.update(v=3), lambda: box["v"], 3)
    assert ok["verified"] is True and ok["readback"] == 3
    assert readback.verify_by_readback(None, lambda: 4, 3)["verified"] is False
    assert readback.verify_by_readback(None, lambda: None, 3)["verified"] is None
    assert readback.verify_by_readback(None, lambda: 1 / 0, 3)["verified"] is None


def test_empty_expectation_is_no_evidence_not_a_pass():
    for empty in ([], {}, (), set()):
        assert readback.verify_by_readback(None, lambda: ["x"], empty)["verified"] is None


def test_dict_expectation_all_keys_must_match_and_numbers_compare_loosely():
    r = readback.verify_by_readback(None, lambda: {"a": "24", "b": 2}, {"a": 24, "b": 2})
    assert r["verified"] is True
    assert readback.verify_by_readback(None, lambda: {"a": "25"}, {"a": 24})["verified"] is False
    assert readback.verify_by_readback(None, lambda: {}, {"a": 24})["verified"] is False


def test_retries_until_it_lands():
    reads = iter([1, 1, 5])
    r = readback.verify_by_readback(
        None, lambda: next(reads), 5, retries=3, interval=0, sleep=NOSLEEP
    )
    assert r["verified"] is True


def test_set_current_timeline_checked():
    a, b = FakeTimeline("a"), FakeTimeline("b")
    p = FakeProject([a, b])
    assert readback.set_current_timeline_checked(p, b) is b and p.current is b
    p.switch_refused = True
    with pytest.raises(TimelineSwitchFailed):
        readback.set_current_timeline_checked(p, a, interval=0)


class FakeResolve:
    def __init__(self, page="edit", sticky=False):
        self.page, self.sticky, self.opened = page, sticky, []

    def GetCurrentPage(self):
        return self.page

    def OpenPage(self, p):
        self.opened.append(p)
        if not self.sticky:
            self.page = p
        return True


def test_open_page_checked():
    r = FakeResolve()
    assert readback.open_page_checked(r, "color")
    with pytest.raises(WriteNotApplied):
        readback.open_page_checked(FakeResolve(sticky=True), "color", interval=0)


def test_set_clip_color_checked_flags_non_persisting_items():
    ok = FakeItem("x")
    assert readback.set_clip_color_checked(ok, "Orange")["verified"] is True

    class Gen(FakeItem):
        def GetClipColor(self):
            return ""  # generators accept the name but do not keep it

    r = readback.set_clip_color_checked(Gen("g"), "Orange")
    assert r["write_result"] is True and r["verified"] is False


def test_ai_result_string_is_the_failure_reason_never_bool():
    r = readback.ai_result("Transcription failed: no audio")
    assert not r and r.reason == "Transcription failed: no audio"
    assert not readback.ai_result("")  # an empty string is still a failure
    assert readback.ai_result(True) and readback.ai_result(["x"]) and readback.ai_result({"a": 1})
    assert not readback.ai_result(None) and not readback.ai_result(False)


def test_save_project_if_safe():
    class PM:
        saved = 0

        def SaveProject(self):
            self.saved += 1
            return True

    pm = PM()
    assert readback.save_project_if_safe(pm, FakeProject(name="Untitled Project")) == {
        "saved": False,
        "skipped": "untitled project",
    }
    assert pm.saved == 0
    assert readback.save_project_if_safe(pm, FakeProject(name="Real"))["saved"] is True


# --- playback guard and context managers ------------------------------------


class Playing(FakeTimeline):
    def __init__(self):
        super().__init__("p", fps="24")
        self.n = 0

    def GetCurrentTimecode(self):
        self.n += 1
        return f"00:00:00:{self.n:02d}"


def test_playback_guard():
    assert context.playback_guard(FakeTimeline(), sleep=NOSLEEP) is True
    with pytest.raises(PlaybackActive):
        context.playback_guard(Playing(), sleep=NOSLEEP)
    assert context.playback_guard(Playing(), allow_during_playback=True, sleep=NOSLEEP) is False


def test_restoring_page_reads_before_and_restores_even_on_error():
    r = FakeResolve("edit")
    with pytest.raises(RuntimeError), context.restoring_page(r):
        r.page = "deliver"  # a render getter switched pages
        raise RuntimeError
    assert r.page == "edit"
    r2 = FakeResolve("edit")
    with context.restoring_page(r2, "color"):
        assert r2.page == "color"
    assert r2.page == "edit"


def test_restoring_page_refuses_switch_during_playback():
    r = FakeResolve("edit")
    with pytest.raises(PlaybackActive), context.restoring_page(r, "color", timeline=Playing()):
        pass
    assert r.opened == []


def test_restoring_page_restore_failure_does_not_mask_body_error():
    r = FakeResolve("edit", sticky=True)
    with pytest.raises(KeyError), context.restoring_page(r):
        r.page = "deliver"
        raise KeyError("body")


def test_restoring_timeline_by_name_and_id_and_on_error():
    a, b = FakeTimeline("a", "A"), FakeTimeline("b", "B")
    p = FakeProject([a, b])
    with context.restoring_timeline(p, "B") as tl:
        assert tl is b and p.current is b
    assert p.current is a
    with pytest.raises(ValueError), context.restoring_timeline(p, "b"):
        raise ValueError
    assert p.current is a
    with context.restoring_timeline(p):  # no target: body may switch
        p.current = b
    assert p.current is a


def test_restoring_folder():
    sub = FakeFolder("Sub")
    root = FakeFolder("Master", subs=[sub])
    mp = FakeMediaPool(root)
    with context.restoring_folder(mp):
        mp.SetCurrentFolder(sub)
    assert mp.current is root


def test_capture_and_restore_ui_state_all_four():
    a, b = FakeTimeline("a", "A"), FakeTimeline("b", "B")
    a.tc = "01:00:00:10"
    p = FakeProject([a, b])
    r = FakeResolve("edit")
    sub = FakeFolder("Sub")
    mp = FakeMediaPool(FakeFolder("Master", subs=[sub]))
    start_folder = mp.current
    with context.restoring_ui_state(r, p, mp) as st:
        assert st["page"] == "edit" and st["timeline_id"] == "a" and st["playhead"] == "01:00:00:10"
        r.page, p.current, mp.current = "deliver", b, sub
        a.tc = "09:00:00:00"
    assert (r.page, p.current, mp.current, a.tc) == ("edit", a, start_folder, "01:00:00:10")


def test_capture_playhead_is_none_while_playing():
    p = FakeProject([Playing()])
    st = context.capture_ui_state(FakeResolve(), p, FakeMediaPool(FakeFolder("Master")))
    assert st["playhead"] is None


# --- seek_verified / restoring_playhead -------------------------------------


class Lazy(FakeTimeline):
    """The playhead only lands after ``delay`` reads (a True return without moving is measured)."""

    def __init__(self, delay, **kw):
        super().__init__(**kw)
        self.delay, self.pending, self.reads = delay, None, 0

    def SetCurrentTimecode(self, tc):
        self.pending = tc
        return True

    def GetCurrentTimecode(self):
        self.reads += 1
        if self.pending is not None and self.reads > self.delay:
            self.tc, self.pending = self.pending, None
        return self.tc


def test_seek_verified_waits_for_the_playhead():
    t = Lazy(3, fps="24")
    assert readback.seek_verified(t, "01:00:00:00", interval=0, sleep=NOSLEEP) == "01:00:00:00"
    assert t.reads >= 4


def test_seek_verified_by_frame_number_and_separator_insensitive():
    t = Lazy(0, fps="29.97")
    t.settings["timelineDropFrameTimecode"] = "1"
    got = readback.seek_verified(t, 107892, interval=0, sleep=NOSLEEP)
    assert got == "01:00:00;00"


def test_seek_verified_raises_when_it_never_lands():
    t = Lazy(99, fps="24")
    with pytest.raises(WriteNotApplied, match="did not move"):
        readback.seek_verified(t, "01:00:00:00", tries=3, interval=0, sleep=NOSLEEP)
    assert t.reads == 3


def test_seek_verified_needs_a_frame_rate():
    t = FakeTimeline(fps="x")
    with pytest.raises(WriteNotApplied):
        readback.seek_verified(t, "00:00:01:00", sleep=NOSLEEP)


def test_restoring_playhead_restores_and_skips_when_moving():
    t = FakeTimeline(fps="24")
    t.tc = "01:00:00:05"
    with context.restoring_playhead(t):
        t.tc = "02:00:00:00"
    assert t.tc == "01:00:00:05"
    moving = Playing()
    with context.restoring_playhead(moving):  # skipped, not an error
        pass
