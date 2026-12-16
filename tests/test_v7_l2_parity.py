"""L2 Phase 3 (parity) tools, fakes only (V1): media_pool, native_transcription, clip_ai, multicam."""

from __future__ import annotations

import json
import os

import pytest
from _l2p3_fakes import _FakeResolve, all_clips, p3_pool
from fastmcp.exceptions import ToolError
from resolve_fakes import FakeItem, FakeTimeline

from cutmaster_ai.tools import clip_ai
from cutmaster_ai.tools import media_pool as mpt
from cutmaster_ai.tools import native_transcription as nt
from cutmaster_ai.workflows import multicam


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("CUTMASTER_MCP_ERRORS", "1")
    monkeypatch.setattr(mpt, "resolve_safe_dir_ex", lambda d: (d, None))
    monkeypatch.setattr(mpt, "known_build_string", lambda: "21.2.1.7")
    monkeypatch.setattr(mpt, "STATUS_POLL_SECONDS", 0.01)
    monkeypatch.setattr(mpt, "STATUS_GRACE_SECONDS", 0.05)


@pytest.fixture
def pool(monkeypatch):
    p, root, footage, day1, audio = p3_pool()
    resolve = _FakeResolve()
    for mod in (mpt, nt, clip_ai):
        monkeypatch.setattr(mod, "_boilerplate", lambda p=p, r=resolve: (r, object(), p))
    for mod in (nt, clip_ai):
        monkeypatch.setattr(mod, "_require_studio", lambda feature: None)
    monkeypatch.setattr(nt, "build_at_least", lambda floor: True)
    monkeypatch.setattr(nt, "is_studio", lambda: True)
    monkeypatch.setattr(nt, "resolve_build", lambda: type("B", (), {"version": "21.2.1.7"})())
    monkeypatch.setattr(clip_ai, "build_at_least", lambda floor: True)
    return p


def err(fn, *a, **k) -> str:
    with pytest.raises(ToolError) as exc:
        fn(*a, **k)
    return str(exc.value)


def clip(pool, uid):
    return next(c for c in all_clips(pool.root) if c.GetUniqueId() == uid)


def run(fn, *a, **k) -> dict:
    return json.loads(fn(*a, **k))


# ---- P-026 bin_path_of ---------------------------------------------------------------------


def test_bin_path_of_walks_up_parents_for_clips_and_bins(pool):
    assert mpt.bin_path_of(pool, clip(pool, "c-mov")) == "Master/Footage/Day1"
    assert mpt.bin_path_of(pool, pool.root) == "Master"
    day1 = pool.root.subs[0].subs[0]
    assert mpt.bin_path_of(pool, day1) == "Master/Footage/Day1"


def test_bin_path_of_falls_back_to_the_downward_walk(pool):
    mov = clip(pool, "c-mov")
    mov.hide("GetParentFolder")  # a build below 21.1.2 has no such method
    assert mpt.bin_path_of(pool, mov) == "Master/Footage/Day1"


# ---- P-001 selection ---------------------------------------------------------------------------


def test_selected_clips_come_from_any_bin_with_paths(pool):
    assert run(mpt.cutmaster_get_selected_clips)["count"] == 0
    pool.selected = [clip(pool, "c-wav"), clip(pool, "c-mov")]
    rows = run(mpt.cutmaster_get_selected_clips)["clips"]
    assert [(r["unique_id"], r["bin_path"]) for r in rows] == [
        ("c-wav", "Master/Audio"),
        ("c-mov", "Master/Footage/Day1"),
    ]


def test_set_selected_clip_reads_back_and_reports_the_bin_change(pool):
    out = run(mpt.cutmaster_set_selected_clip, clip_id="c-wav")
    assert out["selected"][0]["unique_id"] == "c-wav"
    assert out["current_bin"] == "Master/Audio" and out["previous_bin"] == "Master"
    assert (
        pool.GetCurrentFolder().GetName() == "Audio"
    )  # left there: restoring clears the selection


def test_set_selected_clip_not_applied_is_an_error(pool):
    pool.SetSelectedClip = lambda c: True  # Resolve says True and selects nothing
    assert "WRITE_NOT_APPLIED" in err(mpt.cutmaster_set_selected_clip, clip_id="c-wav")


def test_selected_true_feeds_the_batch_tools(pool, tmp_path):
    pool.selected = [clip(pool, "c-mov")]
    out = run(mpt.cutmaster_move_clips, target_bin="Audio", selected=True)
    assert out["moved"][0]["unique_id"] == "c-mov"
    pool.selected = [clip(pool, "c-wav")]
    out = run(mpt.cutmaster_export_metadata, str(tmp_path / "m.csv"), selected=True)
    assert out["rows"] == 1
    pool.selected = [clip(pool, "c-wav")]
    assert run(mpt.cutmaster_delete_clips, selected=True)["deleted"][0]["unique_id"] == "c-wav"


def test_selected_true_needs_a_selection_and_excludes_references(pool):
    assert "INVALID_ADDRESS" in err(mpt.cutmaster_delete_clips, selected=True)
    pool.selected = [clip(pool, "c-mov")]
    assert "INVALID_ADDRESS" in err(mpt.cutmaster_delete_clips, clip_ids=["c-wav"], selected=True)
    assert len(all_clips(pool.root)) == 4


# ---- P-002 / P-003 / P-004 -----------------------------------------------------------------------


def test_third_party_metadata_round_trip_and_key_filter(pool):
    out = run(
        mpt.cutmaster_set_clip_third_party_metadata, clip_id="c-mov", metadata={"A": "1", "B": 2}
    )
    assert out["verified"] and out["readback"] == {"A": "1", "B": "2"}
    got = run(mpt.cutmaster_get_clip_third_party_metadata, clip_id="c-mov", keys=["A", "Z"])
    assert got["metadata"] == {"A": "1", "Z": None}
    assert run(mpt.cutmaster_get_clip_third_party_metadata, clip_id="c-mov")["metadata"]["B"] == "2"


def test_third_party_metadata_a_dropped_write_is_an_error(pool):
    clip(pool, "c-mov").drop_keys = {"A"}
    assert "WRITE_NOT_APPLIED" in err(
        mpt.cutmaster_set_clip_third_party_metadata, clip_id="c-mov", key="A", value="1"
    )


def test_get_clip_color(pool):
    clip(pool, "c-mov").color = "Teal"
    assert run(mpt.cutmaster_get_clip_color, clip_id="c-mov")["color"] == "Teal"
    assert run(mpt.cutmaster_get_clip_color, clip_id="c-wav")["color"] == ""


def test_rename_clip_reads_the_name_back(pool):
    out = run(mpt.cutmaster_rename_clip, "hero", clip_id="c-wav")
    assert (out["old_name"], out["new_name"]) == ("A001.wav", "hero")
    assert clip(pool, "c-wav").GetName() == "hero"
    assert "INVALID_ADDRESS" in err(mpt.cutmaster_rename_clip, " ", clip_id="c-wav")


# ---- P-005 marks -----------------------------------------------------------------------------------


def test_marks_set_get_clear(pool):
    assert run(mpt.cutmaster_get_clip_marks, clip_id="c-mov")["marks"] == {"video": {}}
    out = run(mpt.cutmaster_set_clip_marks, 10, 40, clip_id="c-mov")
    assert out["marks"] == {"video": {"in": 10, "out": 40}} and out["verified"]
    assert run(mpt.cutmaster_clear_clip_marks, clip_id="c-mov")["marks"] == {"video": {}}


def test_marks_refuse_bad_ranges_before_resolve_is_called(pool):
    mov = clip(pool, "c-mov")
    for args in ((40, 10), (-1, 5)):
        assert "INVALID_ADDRESS" in err(mpt.cutmaster_set_clip_marks, *args, clip_id="c-mov")
    assert "INVALID_ADDRESS" in err(mpt.cutmaster_set_clip_marks, 0, 5, "both", clip_id="c-mov")
    assert "INVALID_ADDRESS" in err(
        mpt.cutmaster_set_clip_marks, 0, 100, clip_id="c-mov"
    )  # 100 frames: 0-99
    assert mov.marks == {}


def test_marks_a_refused_write_is_an_error(pool):
    # Resolve returns False for an audio range on a video-only clip
    assert "WRITE_NOT_APPLIED" in err(
        mpt.cutmaster_set_clip_marks, 1, 5, "audio", clip_id="c-take2"
    )


# ---- P-007 ---------------------------------------------------------------------------------------------


def test_audio_mapping_is_parsed_next_to_the_raw_string(pool):
    out = run(mpt.cutmaster_get_clip_audio_mapping, clip_id="c-wav")
    assert out["mapping"]["track_mapping"]["1"]["type"] == "stereo"
    assert json.loads(out["raw"]) == out["mapping"]


def test_audio_mapping_that_is_not_json_is_an_error(pool):
    clip(pool, "c-wav").audio_mapping = "nope"
    assert "WRITE_NOT_APPLIED" in err(mpt.cutmaster_get_clip_audio_mapping, clip_id="c-wav")


# ---- P-008 -----------------------------------------------------------------------------------------------


def test_clip_info_skips_empty_properties_by_default_and_filters_keys(pool):
    full = run(mpt.cutmaster_get_clip_info, clip_id="c-mov", skip_empty=False)["properties"]
    assert "Proxy Media Path" in full and full["Proxy Media Path"] == ""
    lean = run(mpt.cutmaster_get_clip_info, clip_id="c-mov")["properties"]
    assert "Proxy Media Path" not in lean and lean["Type"] == "Video"
    some = run(
        mpt.cutmaster_get_clip_info, clip_id="c-mov", properties=["Type", "Nope"], metadata=["X"]
    )
    assert some["properties"] == {"Type": "Video", "Nope": None} and some["metadata"] == {"X": None}


def test_clip_info_ignores_skip_empty_below_21_2_1(pool, monkeypatch):
    monkeypatch.setattr(mpt, "known_build_string", lambda: "21.1.0.14")
    assert "Proxy Media Path" in run(mpt.cutmaster_get_clip_info, clip_id="c-mov")["properties"]


def test_clip_info_keys_must_be_a_list(pool):
    assert "INVALID_ADDRESS" in err(mpt.cutmaster_get_clip_info, clip_id="c-mov", properties="Type")


# ---- P-009 --------------------------------------------------------------------------------------------------


def test_link_full_resolution_media_records_before_and_after(pool, tmp_path):
    full = tmp_path / "full.mov"
    full.write_bytes(b"x")
    out = run(mpt.cutmaster_link_full_resolution_media, str(full), clip_id="c-mov")["linked"]
    assert out["verified"] and out["after"]["file_path"] == str(full)
    assert out["after"]["proxy_path"] == "/media/day1/A001.mov"  # the old file became the proxy


def test_link_full_resolution_media_false_is_an_error(pool, tmp_path):
    bad = tmp_path / "nomatch.mov"
    bad.write_bytes(b"x")
    assert "WRITE_NOT_APPLIED" in err(
        mpt.cutmaster_link_full_resolution_media, str(bad), clip_id="c-mov"
    )
    assert "INVALID_ADDRESS" in err(
        mpt.cutmaster_link_full_resolution_media, "rel.mov", clip_id="c-mov"
    )


def test_replace_preserve_sub_clip_reports_extents(pool, tmp_path):
    new = tmp_path / "new.mov"
    new.write_bytes(b"x")
    out = run(mpt.cutmaster_replace_clip_preserve_sub_clip, str(new), clip_id="c-mov")
    assert out["replaced"]["verified"]
    assert out["extents"]["before"] == out["extents"]["after"] == {"start": "0", "end": "99"}


def test_monitor_growing_file_reports_the_bool_and_size(pool, tmp_path):
    f = tmp_path / "grow.mov"
    f.write_bytes(b"12345")
    clip(pool, "c-mov").props["File Path"] = str(f)
    out = run(mpt.cutmaster_monitor_growing_file, clip_id="c-mov")
    assert out["resolve_returned"] is True and out["size"] == 5
    # measured 21.2.1.7: the watcher cannot be stopped from the API; the result says so
    assert "closed and reopened" in out["note"] and "does not stop it" in out["note"]


def test_relink_variants_are_destructive_in_the_registry():
    from cutmaster_ai.safety import destructive

    for name in ("replace_clip_preserve_sub_clip", "link_full_resolution_media"):
        assert f"cutmaster_{name}" in destructive.REGISTRY


# ---- P-010 sequences -----------------------------------------------------------------------------------------


def _seq(tmp_path, first=1, last=3, make=(1, 2, 3)):
    for n in make:
        (tmp_path / f"f_{n:03d}.png").write_bytes(b"x")
    return {"pattern": str(tmp_path / "f_%03d.png"), "start": first, "end": last}


def test_sequence_import_sends_the_clipinfo_with_start_and_end(pool, tmp_path):
    out = run(mpt.cutmaster_import_media, sequences=[_seq(tmp_path)])
    assert out["imported"] == 1 and out["requested"] == 1 and out["missing"] == []
    sent = pool.import_forms[-1][0]
    assert sent == {"FilePath": str(tmp_path / "f_%03d.png"), "StartIndex": 1, "EndIndex": 3}


def test_sequence_with_a_missing_last_frame_is_named_and_not_sent(pool, tmp_path):
    seq = _seq(tmp_path, 1, 5, make=(1, 2, 3))
    plain = tmp_path / "a.mov"
    plain.write_bytes(b"x")
    out = run(mpt.cutmaster_import_media, [str(plain)], sequences=[seq])
    assert out["missing"] == [str(tmp_path / "f_005.png")] and out["imported"] == 1
    assert all(not isinstance(e, dict) for form in pool.import_forms for e in form)


def test_sequence_with_nothing_importable_is_an_error(pool, tmp_path):
    assert "ADDRESS_NOT_FOUND" in err(
        mpt.cutmaster_import_media, sequences=[_seq(tmp_path, 1, 9, make=())]
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"pattern": "/x/no_number.png", "start": 1, "end": 2},
        {"pattern": "/x/f_%03d.png", "start": 5, "end": 2},
        {"pattern": "/x/f_%03d.png", "start": "1", "end": 2},
        "frames",
    ],
)
def test_sequence_rows_are_validated(pool, bad):
    assert "INVALID_ADDRESS" in err(mpt.cutmaster_import_media, sequences=[bad])


def test_import_needs_paths_or_sequences(pool):
    assert "INVALID_ADDRESS" in err(mpt.cutmaster_import_media)


# ---- P-011 bins as DRB files -----------------------------------------------------------------------------------


def test_export_bin_exports_the_current_bin_so_the_target_is_made_current(pool, tmp_path):
    day1 = pool.root.subs[0].subs[0]
    out = run(mpt.cutmaster_export_bin, str(tmp_path / "day1"), folder_id="f-day1")
    assert out["path"].endswith("day1.drb") and out["clip_count"] == 2 and out["size"] > 0
    assert day1.calls[-1][2] == "f-day1"  # Export saw the target as the current bin
    assert pool.GetCurrentFolder() is pool.root  # and the previous bin is back


def test_export_bin_without_a_file_is_an_error(pool, tmp_path):
    pool.root.subs[0].subs[0].export_result = False
    assert "WRITE_NOT_APPLIED" in err(
        mpt.cutmaster_export_bin, str(tmp_path / "x.drb"), folder_id="f-day1"
    )


def test_import_bin_file_reports_the_new_bins_and_restores_the_bin(pool, tmp_path):
    f = tmp_path / "in.drb"
    f.write_bytes(b"x")
    out = run(mpt.cutmaster_import_bin_file, str(f), bin_path="Audio")
    assert out["target"] == "Master/Audio" and out["imported_bins"][0]["path"].startswith(
        "Master/Audio/"
    )
    assert pool.GetCurrentFolder() is pool.root
    assert pool.imported_bins == [(str(f), None)]  # no empty sourceClipsPath


def test_import_bin_file_passes_source_clips_path_only_when_given(pool, tmp_path):
    f = tmp_path / "in.drb"
    f.write_bytes(b"x")
    run(mpt.cutmaster_import_bin_file, str(f), source_clips_path=str(tmp_path))
    assert pool.imported_bins[-1] == (str(f), str(tmp_path))


def test_import_bin_file_failures(pool, tmp_path):
    f = tmp_path / "in.drb"
    f.write_bytes(b"x")
    pool.import_bin_result = False
    assert "WRITE_NOT_APPLIED" in err(mpt.cutmaster_import_bin_file, str(f))
    assert "ADDRESS_NOT_FOUND" in err(mpt.cutmaster_import_bin_file, str(tmp_path / "none.drb"))
    assert "INVALID_ADDRESS" in err(mpt.cutmaster_import_bin_file, "rel.drb")


# ---- P-012 proxy checks -----------------------------------------------------------------------------------------


@pytest.fixture
def proxy(tmp_path, monkeypatch):
    f = tmp_path / "proxy.mov"
    f.write_bytes(b"x")
    state = {
        "probe": {"width": 960, "height": 540, "fps": 24.0, "frames": 100, "sample_rate": 48000}
    }
    monkeypatch.setattr(mpt, "_ffprobe", lambda path: state["probe"])
    return f, state


def test_a_smaller_same_aspect_proxy_is_compatible(pool, proxy):
    f, _ = proxy
    out = run(
        mpt.cutmaster_link_proxy_media, proxy_path=str(f), clip_id="c-mov", require_compatible=True
    )
    assert out["warnings"] == [] and {c["check"] for c in out["checks"]} == {
        "aspect",
        "frame_rate",
        "frame_count",
        "sample_rate",
    }
    assert out["linked"]["after"]["proxy_path"] == str(f)


def test_a_wrong_rate_proxy_warns_and_links(pool, proxy):
    f, state = proxy
    state["probe"] = {**state["probe"], "fps": 30.0}
    out = run(mpt.cutmaster_link_proxy_media, proxy_path=str(f), clip_id="c-mov")
    assert any("frame_rate" in w for w in out["warnings"]) and out["linked"]["verified"]


def test_require_compatible_refuses_before_linking(pool, proxy):
    f, state = proxy
    state["probe"] = {**state["probe"], "frames": 90, "height": 1080}
    text = err(
        mpt.cutmaster_link_proxy_media, proxy_path=str(f), clip_id="c-mov", require_compatible=True
    )
    assert "frame_count" in text and "aspect" in text
    assert clip(pool, "c-mov").props["Proxy Media Path"] == ""


def test_check_false_and_missing_ffprobe(pool, proxy, monkeypatch):
    f, state = proxy
    assert (
        run(mpt.cutmaster_link_proxy_media, proxy_path=str(f), clip_id="c-mov", check=False)[
            "checks"
        ]
        == []
    )
    monkeypatch.setattr(mpt, "_ffprobe", lambda path: None)
    out = run(mpt.cutmaster_link_proxy_media, proxy_path=str(f), clip_id="c-wav")
    assert "ffprobe" in out["warnings"][0]


# ---- P-013 multicam ---------------------------------------------------------------------------------------------------


def test_multicam_sends_only_what_was_asked_and_keeps_source_clips_in_place(pool):
    out = run(
        mpt.cutmaster_create_multicam_clip,
        clip_ids=["c-mov", "c-take2"],
        name="MC",
        angle_sync_mode="timecode",
    )
    clips, options = pool.multicam_calls[0]
    assert [c.GetUniqueId() for c in clips] == ["c-mov", "c-take2"]
    assert options == {"createBinForSourceClips": False, "name": "MC", "angleSyncMode": 2.0}
    assert out["created"][0]["type"] == "Multicam" and out["created"][0]["bin_path"] == "Master"


def test_multicam_options_map_to_constants(pool):
    run(
        mpt.cutmaster_create_multicam_clip,
        clip_ids=["c-mov", "c-take2"],
        angle_sync_mode="audio",
        channel_config=2,
        audio_mode="adaptive",
        angle_name_mode="file",
        detect_same_camera="none",
        split_at_gaps=True,
        use_full_clip_extents=False,
        start_timecode="01:00:00:00",
        frame_rate=24,
        create_bin_for_source_clips=True,
    )
    options = pool.multicam_calls[0][1]
    assert options["angleSyncMode"] == 3.0 and options["multicamAudioMode"] == 0.0
    assert options["angleNameMode"] == 4.0 and options["detectSameCameraClipsMode"] == 5.0
    assert options["channelConfig"] == 2 and options["splitAtGaps"] is True
    assert options["useFullClipExtents"] is False and options["createBinForSourceClips"] is True


def test_multicam_refusals(pool):
    two = {"clip_ids": ["c-mov", "c-take2"]}
    assert "INVALID_ADDRESS" in err(mpt.cutmaster_create_multicam_clip, clip_ids=["c-mov"])
    assert "INVALID_ADDRESS" in err(mpt.cutmaster_create_multicam_clip, clip_ids=["c-mov", "c-mov"])
    assert "INVALID_ADDRESS" in err(
        mpt.cutmaster_create_multicam_clip, **two, angle_sync_mode="sideways"
    )
    assert "INVALID_ADDRESS" in err(mpt.cutmaster_create_multicam_clip, **two, channel_config=9)
    assert "ADDRESS_NOT_FOUND" in err(
        mpt.cutmaster_create_multicam_clip, clip_ids=["c-mov", "ghost"]
    )
    assert pool.multicam_calls == []


def test_multicam_result_must_be_multicam(pool):
    pool.multicam_type = "Video"
    assert "WRITE_NOT_APPLIED" in err(
        mpt.cutmaster_create_multicam_clip, clip_ids=["c-mov", "c-take2"]
    )


def test_multicam_below_21_1_says_so(pool):
    pool.hide("CreateMulticamClip")
    assert "VERSION_TOO_OLD" in err(
        mpt.cutmaster_create_multicam_clip, clip_ids=["c-mov", "c-take2"]
    )


# ---- P-025 export frame / thumbnails --------------------------------------------------------------------------------


def test_export_frame_writes_a_file_in_a_private_folder(pool, tmp_path, monkeypatch):
    monkeypatch.setattr(mpt.tempfile, "gettempdir", lambda: str(tmp_path))
    out = run(mpt.cutmaster_export_clip_frame, 50, clip_id="c-mov")
    assert out["path"].endswith("frame_50.png") and out["size"] == 3 and out["frame_offset"] == 50
    assert os.path.dirname(out["path"]).startswith(str(tmp_path / "cutmaster-frames"))
    call = clip(pool, "c-mov").calls[-1]
    assert call[1] == 50 and call[2] == {"outputType": "file", "filePath": out["path"]}


def test_export_frame_to_a_chosen_path_fixes_the_extension(pool, tmp_path):
    out = run(
        mpt.cutmaster_export_clip_frame,
        0,
        clip_id="c-mov",
        file_path=str(tmp_path / "x.png"),
        image_format="jpg",
        quality=80,
    )
    assert out["path"] == str(tmp_path / "x.jpg")
    assert clip(pool, "c-mov").calls[-1][2]["quality"] == 80


def test_export_frame_inline_is_capped(pool):
    out = run(mpt.cutmaster_export_clip_frame, 0, clip_id="c-mov", inline=True)
    assert out["data_base64"] == "QUJD"
    options = clip(pool, "c-mov").calls[-1][2]
    assert options["outputType"] == "encodedString" and options["maxDimension"] == 512
    assert "INVALID_ADDRESS" in err(
        mpt.cutmaster_export_clip_frame, 0, clip_id="c-mov", inline=True, max_dimension=4000
    )


def test_export_frame_failure_carries_resolves_text(pool, tmp_path):
    clip(pool, "c-mov").frame_result = {
        "success": False,
        "error": "frameOffset is out of range for the clip",
    }
    text = err(
        mpt.cutmaster_export_clip_frame, 9999, clip_id="c-mov", file_path=str(tmp_path / "f.png")
    )
    assert "WRITE_NOT_APPLIED" in text and "out of range" in text


def test_export_frame_region_is_sent_as_roi_and_gated_at_21_2(pool, tmp_path, monkeypatch):
    run(
        mpt.cutmaster_export_clip_frame,
        0,
        clip_id="c-mov",
        file_path=str(tmp_path / "r.png"),
        region=[0, 0, 0.5, 0.5],
    )
    options = clip(pool, "c-mov").calls[-1][2]
    assert (options["roiX"], options["roiWidth"], options["roiHeight"]) == (0.0, 0.5, 0.5)
    monkeypatch.setattr(mpt, "known_build_string", lambda: "21.1.2.0")
    assert "VERSION_TOO_OLD" in err(
        mpt.cutmaster_export_clip_frame,
        0,
        clip_id="c-mov",
        file_path=str(tmp_path / "q.png"),
        region=[0, 0, 1, 1],
    )
    assert "INVALID_ADDRESS" in err(
        mpt.cutmaster_export_clip_frame, 0, clip_id="c-mov", region=[0, 0, 2, 1]
    )


def test_export_frame_validation(pool):
    assert "INVALID_ADDRESS" in err(mpt.cutmaster_export_clip_frame, -1, clip_id="c-mov")
    assert "INVALID_ADDRESS" in err(
        mpt.cutmaster_export_clip_frame, 0, clip_id="c-mov", image_format="gif"
    )


def test_thumbnails_sheet(pool, tmp_path):
    frames = [0, {"frameOffset": 30, "label": "thirty"}]
    out = run(
        mpt.cutmaster_export_clip_thumbnails,
        frames,
        clip_id="c-mov",
        file_path=str(tmp_path / "s.png"),
    )
    assert out["path"] == str(tmp_path / "s.jpg") and out["columns"] == 2 and out["frames"] == 2
    call = clip(pool, "c-mov").calls[-1]
    assert call[1] == frames and call[2]["outputType"] == "file"


def test_thumbnails_validation_and_inline(pool):
    assert "INVALID_ADDRESS" in err(mpt.cutmaster_export_clip_thumbnails, [], clip_id="c-mov")
    assert "INVALID_ADDRESS" in err(
        mpt.cutmaster_export_clip_thumbnails, [{"label": "x"}], clip_id="c-mov"
    )
    out = run(mpt.cutmaster_export_clip_thumbnails, [0], clip_id="c-mov", inline=True)
    assert out["data_base64"] == "QUJD" and clip(pool, "c-mov").calls[-1][2]["maxDimension"] == 1024


# ---- P-028 rename_bin ---------------------------------------------------------------------------------------------------


def test_rename_bin_reports_old_and_new_paths(pool):
    out = run(mpt.cutmaster_rename_bin, "Day-1", bin_path="Footage/Day1")
    assert out == {
        "folder_id": "f-day1",
        "old_name": "Day1",
        "new_name": "Day-1",
        "old_path": "Master/Footage/Day1",
        "new_path": "Master/Footage/Day-1",
    }
    # a clip inside answers to its id, not to the old path
    assert "ADDRESS_NOT_FOUND" in err(mpt.cutmaster_list_clips, "Footage/Day1")
    assert run(mpt.cutmaster_get_clip_info, clip_id="c-mov")["unique_id"] == "c-mov"


def test_rename_bin_refusals(pool):
    assert "INVALID_ADDRESS" in err(
        mpt.cutmaster_rename_bin, "Audio", folder_id="f-footage"
    )  # a sibling
    assert "INVALID_ADDRESS" in err(mpt.cutmaster_rename_bin, "X", bin_path="Master")  # the root
    assert "INVALID_ADDRESS" in err(mpt.cutmaster_rename_bin, " ", folder_id="f-day1")
    assert "INVALID_ADDRESS" in err(mpt.cutmaster_rename_bin, "a/b", folder_id="f-day1")
    assert (
        run(mpt.cutmaster_rename_bin, "Audio", folder_id="f-footage", allow_duplicate=True)[
            "new_name"
        ]
        == "Audio"
    )


def test_rename_bin_needs_21_2_1(pool):
    day1 = pool.root.subs[0].subs[0]
    day1.hide("SetName")
    assert "VERSION_TOO_OLD" in err(mpt.cutmaster_rename_bin, "X", folder_id="f-day1")
    assert day1.GetName() == "Day1" if "SetName" not in dir(day1) else True


# ---- native_transcription (P-014, P-015, P-023, P-027) ----------------------------------------------------------------------

TRANSCRIPT = {
    "language": "English",
    "segments": [
        {
            "start": "01:00:01:00",
            "end": "01:00:02:00",
            "text": "hello world",
            "speaker": "Speaker 1",
            "words": [
                {"start": "01:00:01:00", "end": "01:00:01:12", "text": "hello "},
                {"start": "01:00:01:12", "end": "01:00:02:00", "text": "world"},
            ],
        },
        {
            "start": "01:00:02:00",
            "end": "01:00:03:00",
            "text": "(...)",
            "speaker": None,
            "words": [],
        },
    ],
}


def test_get_transcription_shape_words_and_frames(pool):
    c = clip(pool, "c-mov")
    c.transcript = TRANSCRIPT
    c.props["Transcription Status"] = "Transcribed"
    out = run(nt.cutmaster_get_clip_transcription, clip_id="c-mov", include_words=True, frames=True)
    assert out["language"] == "English" and out["status"] == "Transcribed"
    first = out["segments"][0]
    assert first["speaker"] == "Speaker 1" and first["words"][1]["text"] == "world"
    assert (first["start_frame"], first["end_frame"]) == (
        24,
        48,
    )  # 01:00:01:00 minus Start TC 01:00:00:00
    assert "words" not in run(nt.cutmaster_get_clip_transcription, clip_id="c-mov")["segments"][0]


def test_get_transcription_nested_flag_and_empty(pool):
    c = clip(pool, "c-mov")
    out = run(
        nt.cutmaster_get_clip_transcription, clip_id="c-mov", use_nested_clip_transcription=True
    )
    assert out["segments"] == [] and "no transcript" in out["note"]
    assert ("GetTranscription", True) in c.calls


def test_get_transcription_below_21_1_falls_back_to_the_preview(pool):
    c = clip(pool, "c-mov")
    c.metadata["Transcription"] = "so it begins and then\u2026"
    c.hide("GetTranscription")
    out = run(nt.cutmaster_get_clip_transcription, clip_id="c-mov")
    assert out["truncated"] is True and out["segments"] == [] and "21.1" in out["note"]


def test_clear_folder_transcription_reads_the_status_back(pool):
    for uid in ("c-mov", "c-wav"):
        clip(pool, uid).props["Transcription Status"] = "Transcribed"
    out = run(nt.cutmaster_clear_folder_transcription, folder_name="Footage")
    assert out["clips_in_scope"] == 2 and out["cleared"] == 1 and out["still_transcribed"] == 0
    assert clip(pool, "c-wav").props["Transcription Status"] == "Transcribed"  # outside the folder
    assert run(nt.cutmaster_clear_folder_transcription)["cleared"] == 1


def test_clear_folder_transcription_that_leaves_clips_is_an_error(pool):
    clip(pool, "c-mov").props["Transcription Status"] = "Transcribed"
    footage = pool.root.subs[0]
    footage.ClearTranscription = lambda: True  # Resolve says True and clears nothing
    assert "WRITE_NOT_APPLIED" in err(
        nt.cutmaster_clear_folder_transcription, folder_name="Footage"
    )


def test_capabilities_reports_each_method_and_the_extras(pool, monkeypatch):
    resolve = _FakeResolve(extras=[{"name": "AI Slate ID", "status": "notInstalled"}])
    monkeypatch.setattr(nt, "_boilerplate", lambda: (resolve, object(), pool))
    monkeypatch.setattr(nt, "is_studio", lambda: True)
    monkeypatch.setattr(nt, "build_at_least", lambda floor: floor != "21.2.1")
    monkeypatch.setattr(nt, "resolve_build", lambda: type("B", (), {"version": "21.2.0.5"})())
    out = run(nt.cutmaster_transcription_capabilities)
    rows = {(r["object"], r["method"]): r for r in out["methods"]}
    assert out["studio"] is True and out["build"] == "21.2.0.5"
    assert rows[("MediaPoolItem", "GetTranscription")]["present"] is True
    assert (
        rows[("Project", "GetTranscribeAudioStatus")]["present"] is False
    )  # the fake project is a bare object
    assert rows[("Folder", "SetName")]["meets_floor"] is False
    assert out["extras_packages"] == [{"name": "AI Slate ID", "status": "notInstalled"}]
    assert out["first_clip_transcription_status"] == ""


def test_capabilities_below_21_2_cannot_list_extras(pool):
    out = run(nt.cutmaster_transcription_capabilities)
    assert out["extras_packages"] is None and "21.2" in out["extras_note"]


def test_validate_transcription_rules():
    good = nt.validate_transcription(TRANSCRIPT | {"segments": TRANSCRIPT["segments"][:1]})
    assert good["segments"][0]["speaker"] == "Speaker 1"
    seg = {"start": "00:00:00:00", "end": "00:00:01:00", "words": [{"text": "a"}]}
    cases = {
        "not an object": [],
        "empty segments": {"segments": []},
        "no words": {"segments": [{**seg, "words": []}]},
        "word without text": {"segments": [{**seg, "words": [{"start": "00:00:00:00"}]}]},
        "missing start": {"segments": [{"end": "00:00:01:00", "words": [{"text": "a"}]}]},
        "bad timecode": {"segments": [{**seg, "start": "1.5"}]},
        "end before start": {"segments": [{**seg, "start": "00:00:02:00"}]},
        "overlap": {"segments": [seg, {**seg, "start": "00:00:00:12"}]},
        "words out of order": {
            "segments": [
                {
                    **seg,
                    "words": [
                        {"text": "a", "start": "00:00:00:20"},
                        {"text": "b", "start": "00:00:00:10"},
                    ],
                }
            ]
        },
    }
    for label, bad in cases.items():
        with pytest.raises(Exception) as exc:
            nt.validate_transcription(bad)
        assert exc.value.code == "INVALID_ADDRESS", label
    # times may come from the words alone
    nt.validate_transcription(
        {"segments": [{"words": [{"text": "a", "start": "00:00:00:00", "end": "00:00:01:00"}]}]}
    )


SET_BODY = {
    "language": "English",
    "segments": [
        {
            "speaker": "Alice",
            "words": [
                {"text": "hello ", "start": "00:00:00:00", "end": "00:00:00:12"},
                {"text": "world", "start": "00:00:00:12", "end": "00:00:01:00"},
            ],
        },
        {
            "speaker": "Bob",
            "words": [{"text": "again", "start": "00:00:01:12", "end": "00:00:02:00"}],
        },
    ],
}


def test_set_transcription_writes_reads_back_and_names_new_speakers(pool):
    out = run(nt.cutmaster_set_clip_transcription, SET_BODY, clip_id="c-wav")
    assert out["segments"] == 2 and out["verified"] and out["status"] == "Transcribed"
    assert out["new_speakers"] == ["Alice", "Bob"] and out["previous"] is None
    assert clip(pool, "c-wav").transcript["segments"][0]["text"] == "hello world"


def test_set_transcription_replacing_needs_confirm_and_returns_the_old_one(pool):
    clip(pool, "c-wav").transcript = TRANSCRIPT
    text = err(nt.cutmaster_set_clip_transcription, SET_BODY, clip_id="c-wav")
    assert "CONFIRMATION_REQUIRED" in text
    assert clip(pool, "c-wav").transcript is TRANSCRIPT  # untouched
    out = run(nt.cutmaster_set_clip_transcription, SET_BODY, clip_id="c-wav", confirm=True)
    assert out["previous"]["language"] == "English" and out["new_speakers"] == ["Alice", "Bob"]


def test_set_transcription_a_failed_or_lossy_write_is_an_error(pool):
    c = clip(pool, "c-wav")
    c.set_transcription_result = False
    assert "WRITE_NOT_APPLIED" in err(
        nt.cutmaster_set_clip_transcription, SET_BODY, clip_id="c-wav"
    )
    c.set_transcription_result = True
    c.SetTranscription = lambda data: True  # returns True and stores nothing
    assert "WRITE_NOT_APPLIED" in err(
        nt.cutmaster_set_clip_transcription, SET_BODY, clip_id="c-wav"
    )


def test_set_transcription_refuses_a_timeline_and_bad_input_before_resolve(pool):
    clip(pool, "c-wav").props["Type"] = "Timeline"
    assert "INVALID_ADDRESS" in err(nt.cutmaster_set_clip_transcription, SET_BODY, clip_id="c-wav")
    assert "INVALID_ADDRESS" in err(
        nt.cutmaster_set_clip_transcription, {"segments": []}, clip_id="c-mov"
    )
    assert not [c for c in clip(pool, "c-mov").calls if c[0] == "SetTranscription"]


def test_set_transcription_below_21_1_2_is_refused(pool, monkeypatch):
    monkeypatch.setattr(nt, "build_at_least", lambda floor: False)
    monkeypatch.setattr(nt, "resolve_build", lambda: type("B", (), {"version": "21.1.0.14"})())
    assert "VERSION_TOO_OLD" in err(nt.cutmaster_set_clip_transcription, SET_BODY, clip_id="c-wav")


# ---- clip_ai (P-016 to P-020, P-024) ------------------------------------------------------------------------------------------

PACKS = [
    {"name": "AI Slate ID", "status": "notInstalled"},
    {"name": "AI IntelliSearch - Faster", "status": "downloading"},
    {"name": "AI IntelliSearch - Better", "status": "installed"},
    {"name": "Extended AI Transcription Language Support 2", "status": "notInstalled"},
]


def test_extras_packages_and_explain_missing_extra():
    resolve = _FakeResolve(extras=PACKS)
    assert [p["name"] for p in clip_ai.extras_packages(resolve)][0] == "AI Slate ID"
    assert clip_ai.extras_packages(_FakeResolve()) is None
    text = clip_ai.explain_missing_extra(
        resolve, "slate", "Required package 'AI Intellisearch - Faster' is not installed."
    )
    assert (
        "AI Slate ID (notInstalled)" in text and "AI IntelliSearch - Faster (downloading)" in text
    )
    assert "Better" in clip_ai.explain_missing_extra(resolve, "intellisearch_better")
    assert "No Extras package" in clip_ai.explain_missing_extra(resolve, "speech", "no")
    assert "cannot list" in clip_ai.explain_missing_extra(_FakeResolve(), "slate", "no")


def test_classify_audio_reads_the_category_before_and_after(pool):
    out = run(clip_ai.cutmaster_classify_audio, "c-wav")
    assert out["clips"][0]["before"] == "" and out["clips"][0]["after"] == "Dialogue"
    assert (
        run(clip_ai.cutmaster_clear_audio_classification, "c-wav")["clips"][0]["after"]
        == "Uncategorized"
    )


def test_classify_audio_for_a_bin_reports_each_clip(pool):
    out = run(clip_ai.cutmaster_classify_audio, "Master/Audio", scope="bin")
    assert [r["after"] for r in out["clips"]] == ["Dialogue", ""] and out["changed"] == 1


def test_classify_audio_refusal_is_an_error(pool):
    clip(pool, "c-wav").classify_result = False
    assert "no audio" in err(clip_ai.cutmaster_classify_audio, "c-wav")
    clip(pool, "c-wav").classify_result = "Required package 'x' is not installed."
    assert "not installed" in err(clip_ai.cutmaster_classify_audio, "c-wav")


def test_scope_and_target_validation(pool):
    assert "INVALID_ADDRESS" in err(clip_ai.cutmaster_classify_audio, "c-wav", scope="folder")
    assert "INVALID_ADDRESS" in err(clip_ai.cutmaster_classify_audio, "")
    assert "ADDRESS_NOT_FOUND" in err(clip_ai.cutmaster_classify_audio, "ghost")


def test_intellisearch_passes_both_arguments_and_names_a_missing_pack(pool, monkeypatch):
    monkeypatch.setattr(
        clip_ai, "_boilerplate", lambda: (_FakeResolve(extras=PACKS), object(), pool)
    )
    assert run(clip_ai.cutmaster_analyze_intellisearch, "c-mov")["analyzed"] == 1
    assert clip(pool, "c-mov").calls[-1] == ("AnalyzeForIntellisearch", False, False)
    run(clip_ai.cutmaster_analyze_intellisearch, "c-mov", identify_faces=True, better_mode=True)
    assert clip(pool, "c-mov").calls[-1] == ("AnalyzeForIntellisearch", True, True)
    clip(
        pool, "c-mov"
    ).analyze_result = "Required package 'AI Intellisearch - Better' is not installed."
    text = err(clip_ai.cutmaster_analyze_intellisearch, "c-mov", better_mode=True)
    assert "AI IntelliSearch - Better (installed)" in text


@pytest.fixture
def slate(pool, monkeypatch):
    class Project:
        def __init__(self):
            self.readings = [
                {"JobStatus": "Inactive"},
                {"JobStatus": "Analyzing", "CompletionPercentage": 40},
                {"JobStatus": "Complete"},
            ]
            self.reads = 0

        def GetAnalyzeForSlateStatus(self):
            self.reads += 1
            return self.readings[min(self.reads - 1, len(self.readings) - 1)]

    project = Project()
    resolve = _FakeResolve(extras=PACKS)
    monkeypatch.setattr(clip_ai, "_boilerplate", lambda: (resolve, project, pool))
    return project


def test_slate_sends_the_live_marker_constant_and_returns_the_markers(pool, slate):
    clip(pool, "c-mov").markers = {12: {"color": "Blue", "duration": 24, "name": "Detected Slate"}}
    out = run(clip_ai.cutmaster_analyze_slate, "c-mov", marker_color="blue")
    assert clip(pool, "c-mov").calls[-1] == ("AnalyzeForSlate", 1.0)  # not the string 'Blue'
    assert (
        out["done"] is True
        and out["markers"][0]["frame"] == 12
        and out["markers"][0]["duration"] == 24
    )


def test_slate_missing_pack_is_named(pool, slate):
    clip(
        pool, "c-mov"
    ).analyze_result = "Required package 'AI Intellisearch - Faster' is not installed."
    text = err(clip_ai.cutmaster_analyze_slate, "c-mov")
    assert "AI Slate ID (notInstalled)" in text


def test_slate_colour_is_validated(pool, slate):
    assert "INVALID_ADDRESS" in err(clip_ai.cutmaster_analyze_slate, "c-mov", marker_color="none")
    assert "INVALID_ADDRESS" in err(clip_ai.cutmaster_analyze_slate, "c-mov", marker_color="Beige")


def test_remove_motion_blur_needs_confirm_and_renders_a_new_item(pool):
    assert "CONFIRMATION_REQUIRED" in err(clip_ai.cutmaster_remove_motion_blur, "c-mov")
    assert clip(pool, "c-mov").calls == []
    new = clip(pool, "c-wav")
    clip(pool, "c-mov").blur_result = new
    out = run(
        clip_ai.cutmaster_remove_motion_blur,
        "c-mov",
        confirm=True,
        options={"UseExtremeMode": False},
        max_blocking_seconds=900,  # the fake clip reports 100 frames at 1920x1080
    )
    assert out == [{"source_id": "c-mov", "new_id": "c-wav", "new_name": "A001.wav"}]
    assert clip(pool, "c-mov").calls[-1] == ("RemoveMotionBlur", {"UseExtremeMode": False})


def _blur_clip(pool, frames, resolution="640x360"):
    c = clip(pool, "c-mov")
    c.props.update({"Frames": str(frames), "Resolution": resolution})
    c.blur_result = clip(pool, "c-wav")
    return c


def test_remove_motion_blur_refuses_a_long_block_before_calling_resolve(pool):
    # measured 21.2.1.7: about 3.3 s per frame at the default 1920x1080 output, bridge blocked
    c = _blur_clip(pool, 144)
    text = err(clip_ai.cutmaster_remove_motion_blur, "c-mov", confirm=True)
    assert "TRAP_REFUSED" in text and "RenderAtSourceRes" in text and "3.3 s per frame" in text
    assert c.calls == []


def test_remove_motion_blur_runs_when_the_measured_estimate_fits(pool):
    c = _blur_clip(pool, 144)  # 144 frames at source resolution: measured 47.2 s
    out = run(
        clip_ai.cutmaster_remove_motion_blur,
        "c-mov",
        confirm=True,
        options={"RenderAtSourceRes": True},
    )
    assert out[0]["new_id"] == "c-wav"
    assert c.calls[-1] == ("RemoveMotionBlur", {"RenderAtSourceRes": True})


def test_remove_motion_blur_counts_only_the_mark_range_and_honours_the_limit(pool):
    c = _blur_clip(pool, 144)
    c.marks = {"video": {"in": 10, "out": 39}}  # 30 frames: 4 + 30 * 3.3 = 103 s
    run(clip_ai.cutmaster_remove_motion_blur, "c-mov", confirm=True)
    assert len(c.calls) == 1
    c.calls.clear()
    # the same clip without the mark range being used is 144 frames again
    text = err(
        clip_ai.cutmaster_remove_motion_blur,
        "c-mov",
        confirm=True,
        options={"UseMarkInMarkOut": False},
    )
    assert "TRAP_REFUSED" in text and c.calls == []
    run(
        clip_ai.cutmaster_remove_motion_blur,
        "c-mov",
        confirm=True,
        options={"UseMarkInMarkOut": False},
        max_blocking_seconds=900,
    )
    assert len(c.calls) == 1


def test_blur_estimate_matches_the_measured_runs():
    class C:
        def __init__(self, frames, res):
            self.p = {"Frames": str(frames), "Resolution": res}

        def GetClipProperty(self, name=None):
            return dict(self.p) if name is None else self.p.get(name)

    est = clip_ai.blur_blocking_estimate
    # measured 21.2.1.7 (320x180): 12 frames 43.0 s, 36 frames 119 to 127 s at 1920x1080 output
    assert 40 <= est([C(12, "320x180")], None) <= 50
    assert 115 <= est([C(36, "320x180")], {}) <= 135
    # at source resolution: 12 frames 6.0 s, 36 frames 14.3 s, 144 frames of 640x360 47.2 s
    opts = {"RenderAtSourceRes": True}
    assert 6 <= est([C(12, "320x180")], opts) <= 12
    assert 14 <= est([C(36, "320x180")], opts) <= 25
    assert 47 <= est([C(144, "640x360")], opts) <= 65
    assert est([C(0, "640x360")], None) == 0.0  # unreported frame count is not estimated


def test_remove_motion_blur_folder_form_pairs_and_failures(pool):
    day1 = pool.root.subs[0].subs[0]
    day1.RemoveMotionBlur = lambda options=None: [[clip(pool, "c-mov"), clip(pool, "c-take1")]]
    out = run(
        clip_ai.cutmaster_remove_motion_blur,
        "Footage/Day1",
        scope="bin",
        confirm=True,
        max_blocking_seconds=900,
    )
    assert out[0]["source_id"] == "c-mov" and out[0]["new_id"] == "c-take1"
    clip(pool, "c-wav").blur_result = "Required package is not installed."
    assert "not installed" in err(
        clip_ai.cutmaster_remove_motion_blur, "c-wav", confirm=True, max_blocking_seconds=900
    )
    assert "INVALID_ADDRESS" in err(
        clip_ai.cutmaster_remove_motion_blur, "c-wav", confirm=True, options={"Nope": 1}
    )


class Graph:
    def __init__(self, labels_tools):
        self.nodes = labels_tools

    def GetNumNodes(self):
        return len(self.nodes)

    def GetNodeLabel(self, i):
        return self.nodes[i - 1][0]

    def GetToolsInNode(self, i):
        return self.nodes[i - 1][1]


class MaskItem(FakeItem):
    def __init__(self, name, graph, group=None):
        super().__init__(name, name)
        self._graph, self._group = graph, group

    def GetNodeGraph(self):
        return self._graph

    def GetColorGroup(self):
        return self._group


class Group:
    def __init__(self, pre, post):
        self.pre, self.post = pre, post

    def GetName(self):
        return "G1"

    def GetPreClipNodeGraph(self):
        return self.pre

    def GetPostClipNodeGraph(self):
        return self.post


def _mask_timeline(monkeypatch, items):
    tl = FakeTimeline("T")
    tl.tracks = {"video": [items]}
    project = type("P", (), {"GetCurrentTimeline": lambda self: tl})()
    monkeypatch.setattr(clip_ai, "_boilerplate", lambda: (object(), project, object()))
    monkeypatch.setattr(clip_ai, "build_at_least", lambda floor: True)
    return tl


def test_find_magic_masks_reports_clip_and_group_graphs(monkeypatch):
    plain = Graph([("", ["Primary Balance"])])
    masked = Graph([("Sky", ["Primary Balance"]), ("", ["Magic Mask"])])
    group = Group(Graph([("Pre", ["Magic Mask 2"])]), plain)
    _mask_timeline(
        monkeypatch,
        [
            MaskItem("a", plain),
            MaskItem("b", masked),
            MaskItem("c", plain, group),
            MaskItem("d", plain, group),
        ],
    )
    out = run(clip_ai.cutmaster_find_magic_masks)
    found = {(m["name"], m["graph"], m["node_index"]) for m in out["masks"]}
    assert found == {("b", "clip", 2), ("c", "group_pre", 1)}  # a group is read once
    assert out["items_scanned"] == 4 and out["unreadable"] == 0


def test_find_magic_masks_below_21_needs_opt_in(monkeypatch):
    _mask_timeline(monkeypatch, [])
    monkeypatch.setattr(clip_ai, "build_at_least", lambda floor: False)
    assert "INVALID_ADDRESS" in err(clip_ai.cutmaster_find_magic_masks)
    assert run(clip_ai.cutmaster_find_magic_masks, allow_node_scan=True)["items_scanned"] == 0


# ---- multicam.py sync modes (P-022) --------------------------------------------------------------------------------------------------


def test_sync_modes_include_in_out_marker():
    assert multicam._SYNC_MODES["in"] == "AUDIO_SYNC_IN"
    assert multicam._SYNC_MODES["out"] == "AUDIO_SYNC_OUT"
    assert multicam._SYNC_MODES["marker"] == "AUDIO_SYNC_MARKER"


def test_auto_sync_sends_the_in_mode_constant(pool, monkeypatch):
    monkeypatch.setattr(multicam, "_boilerplate", lambda: (_SyncResolve(), object(), pool))
    monkeypatch.setattr(multicam, "_require_studio", lambda feature: None)
    run(
        multicam.cutmaster_auto_sync_audio,
        clip_ids=["c-mov", "c-wav"],
        sync_mode="in",
        dry_run=True,
    )
    out = run(multicam.cutmaster_auto_sync_audio, clip_ids=["c-mov", "c-wav"], sync_mode="in")
    assert out["sync_mode"] == "in"
    assert pool.calls[-1][2][0.0] == 2.0  # AUDIO_SYNC_MODE -> AUDIO_SYNC_IN
    assert "Allowed" in err(
        multicam.cutmaster_auto_sync_audio, clip_ids=["c-mov", "c-wav"], sync_mode="foo"
    )


class _SyncResolve:
    AUDIO_SYNC_MODE = 0.0
    AUDIO_SYNC_IN = 2.0
    AUDIO_SYNC_RETAIN_EMBEDDED_AUDIO = 6.0
    AUDIO_SYNC_RETAIN_VIDEO_METADATA = 7.0
    AUDIO_SYNC_CHANNEL_NUMBER = 1.0
    AUDIO_SYNC_CHANNEL_AUTOMATIC = -1.0
    AUDIO_SYNC_CHANNEL_MIX = -2.0
