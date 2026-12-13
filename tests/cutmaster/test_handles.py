"""L8-E-016: handle accounting."""

from __future__ import annotations

from tests.cutmaster._l8_fakes import clip

from cutmaster_ai.cutmaster.resolve_ops.handles import check_handles


def _seg(uid, src_in, src_out, name=None):
    return {
        "source_item_id": uid,
        "source_item_name": name or uid,
        "source_in_frame": src_in,
        "source_out_frame": src_out,
    }


def test_picture_and_audio_floors_head_tail_and_both():
    clips = {"A": clip("A", Frames="1000")}
    out = check_handles(
        [
            _seg("A", 200, 400),  # 200 head, 600 tail: fine
            _seg("A", 3, 400),  # head under 8: picture
            _seg("A", 200, 960),  # tail 40: under 48 only: audio
            _seg("A", 10, 995),  # head 10 (audio floor), tail 5 (picture): both, picture
        ],
        clips,
    )
    assert out["checked"] == 4 and out["unverified"] == []
    got = {
        f["index"]: (f["side"], f["floor"], f["head_frames"], f["tail_frames"])
        for f in out["findings"]
    }
    assert got == {
        1: ("head", "picture", 3, 600),
        2: ("tail", "audio", 200, 40),
        3: ("both", "picture", 10, 5),
    }


def test_exactly_at_the_floor_is_not_a_finding():
    clips = {"A": clip("A", Frames="1000")}
    out = check_handles([_seg("A", 48, 952)], clips)
    assert out["findings"] == []


def test_unknown_length_is_unverified_not_clean():
    clips = {"A": clip("A"), "B": clip("B", Frames="n/a"), "C": clip("C", Frames="0")}
    out = check_handles(
        [_seg("A", 0, 10), _seg("B", 0, 10), _seg("C", 0, 10), _seg("GONE", 0, 10)], clips
    )
    assert out["checked"] == 0 and out["findings"] == []
    assert len(out["unverified"]) == 4
    assert "Frames" in out["unverified"][0]["why"]


def test_frames_is_read_as_the_whole_dict_form():
    seen = []

    class C:
        def GetClipProperty(self, *args):
            seen.append(args)
            return {"Frames": "500"}

    out = check_handles([_seg("A", 100, 200)], {"A": C()})
    assert out["checked"] == 1 and seen == [()]  # GetClipProperty() then index, never a key
