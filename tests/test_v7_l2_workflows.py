"""L2 Phase 4 (L2-W-001 to W-006): refresh, multicam build, organise, copy metadata, dry runs, jobs.

Fakes only (V1).  The fakes model what was measured on 21.2.1.7: ``AddSubFolder`` makes the new bin
current, ``ImportMedia`` takes plain paths, ``Folder`` and ``MediaPoolItem`` carry ``GetParentFolder``,
the transcription status stays ``Complete`` after a job.  The live checks are listed in the lane file.
"""

from __future__ import annotations

import json
import threading
import time

import pytest
from _l2_fakes import all_clips, sample_pool
from _l2p3_fakes import p3_pool
from fastmcp.exceptions import ToolError
from resolve_fakes import FakeItem, FakeTimeline

from cutmaster_ai import resolve_gate
from cutmaster_ai.errors import ResolveBusy
from cutmaster_ai.tools import clip_ai
from cutmaster_ai.tools import media_pool as mpt
from cutmaster_ai.tools import native_transcription as nt
from cutmaster_ai.utils import jobs
from cutmaster_ai.workflows import ingest, multicam


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("CUTMASTER_MCP_ERRORS", "1")
    monkeypatch.setattr(mpt, "STATUS_POLL_SECONDS", 0.01)
    monkeypatch.setattr(mpt, "STATUS_GRACE_SECONDS", 0.05)
    jobs.clear_jobs()


def err(fn, *a, **k) -> str:
    with pytest.raises(ToolError) as exc:
        fn(*a, **k)
    return str(exc.value)


def run(fn, *a, **k) -> dict:
    return json.loads(fn(*a, **k))


def clip_of(pool, uid):
    return next(c for c in all_clips(pool.root) if c.GetUniqueId() == uid)


def wait_job(job_id, timeout=5.0) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        snap = jobs.job_status(job_id)
        if snap["state"] != "running":
            return snap
        time.sleep(0.01)
    raise AssertionError("job did not finish")


class StatusProject:
    """``Project`` with one status getter that walks a script (the last reading repeats)."""

    def __init__(self, getter, readings):
        self.readings = list(readings)
        self.reads = 0
        setattr(self, getter, self._get)

    def _get(self):
        i = min(self.reads, len(self.readings) - 1)
        self.reads += 1
        return self.readings[i]


# ---- L2-W-001 refresh_clip ----------------------------------------------------------------------


@pytest.fixture
def media(monkeypatch, tmp_path):
    """Sample pool whose video clips point at real files in ``tmp_path``."""
    pool, root, footage, day1, audio = sample_pool()
    monkeypatch.setattr(mpt, "_boilerplate", lambda: (object(), object(), pool))
    files = {}
    for uid, name, body in (("c-mov", "stem.mov", b"new render"), ("c-wav", "mix.wav", b"wav")):
        f = tmp_path / name
        f.write_bytes(body)
        clip_of(pool, uid).props["File Path"] = str(f)
        files[uid] = f
    return pool, root, files, tmp_path


def test_refresh_copies_to_a_versioned_name_and_imports_into_the_same_bin(media):
    pool, root, files, tmp = media
    out = run(mpt.cutmaster_refresh_clip, clip_id="c-mov")
    dest = tmp / "stem_v01.mov"
    assert dest.read_bytes() == b"new render" and files["c-mov"].read_bytes() == b"new render"
    assert out["refreshed"] is True and out["method"] == "versioned_import"
    assert out["in_place"] is False and out["timeline_items_swapped"] is False
    assert out["copy"] == {
        "source": str(files["c-mov"]),
        "path": str(dest),
        "version": 1,
        "size": 10,
    }
    assert out["before"]["unique_id"] == "c-mov" and out["before"]["file_path"] == str(
        files["c-mov"]
    )
    assert out["before"]["bin_path"] == "Master/Footage/Day1"
    assert (
        out["after"]["file_path"] == str(dest) and out["after"]["bin_path"] == "Master/Footage/Day1"
    )
    assert out["after"]["unique_id"] != "c-mov"
    assert clip_of(pool, out["after"]["unique_id"]).folder.GetName() == "Day1"
    assert clip_of(pool, "c-mov").props["File Path"] == str(files["c-mov"])  # old item untouched
    assert pool.current is root  # the current bin is put back


def test_refresh_calls_no_in_place_relink_call(media):
    pool, *_ = media
    run(mpt.cutmaster_refresh_clip, clip_id="c-mov")
    assert not [c for c in pool.calls if c[0] in ("RelinkClips", "UnlinkClips")]
    assert clip_of(pool, "c-mov").calls == []  # no ReplaceClip, no MonitorGrowingFile


def test_each_refresh_takes_the_next_free_version_and_never_overwrites(media):
    pool, root, files, tmp = media
    (tmp / "stem_v05.mov").write_bytes(b"older")
    first = run(mpt.cutmaster_refresh_clip, clip_id="c-mov")
    second = run(mpt.cutmaster_refresh_clip, clip_id="c-mov")
    assert first["copy"]["version"] == 6 and second["copy"]["version"] == 7
    assert (tmp / "stem_v05.mov").read_bytes() == b"older"
    assert (tmp / "stem_v06.mov").exists() and (tmp / "stem_v07.mov").exists()


def test_refresh_by_file_path(media):
    pool, root, files, tmp = media
    out = run(mpt.cutmaster_refresh_clip, path=str(files["c-wav"]))
    assert out["before"]["unique_id"] == "c-wav" and (tmp / "mix_v01.wav").exists()
    assert out["after"]["bin_path"] == "Master/Audio"


def test_refresh_needs_exactly_one_reference_and_a_known_fallback(media):
    pool, root, files, tmp = media
    assert "INVALID_ADDRESS" in err(mpt.cutmaster_refresh_clip)
    assert "INVALID_ADDRESS" in err(mpt.cutmaster_refresh_clip, clip_id="c-mov", path="/x")
    text = err(mpt.cutmaster_refresh_clip, clip_id="c-mov", fallback="replace_clip")
    assert "INVALID_ADDRESS" in text and "versioned_import" in text
    assert not list(tmp.glob("*_v*"))


def test_an_ambiguous_path_lists_both_clips_and_copies_nothing(media):
    pool, root, files, tmp = media
    clip_of(pool, "c-take1").props["File Path"] = str(files["c-mov"])  # same file, two pool items
    text = err(mpt.cutmaster_refresh_clip, path=str(files["c-mov"]))
    assert "AMBIGUOUS_ADDRESS" in text and "c-mov" in text and "c-take1" in text
    assert not list(tmp.glob("*_v*"))


def test_a_clip_whose_file_is_gone_is_refused_before_anything_is_written(media):
    pool, root, files, tmp = media
    files["c-wav"].unlink()
    assert "ADDRESS_NOT_FOUND" in err(mpt.cutmaster_refresh_clip, clip_id="c-wav")
    assert "ADDRESS_NOT_FOUND" in err(mpt.cutmaster_refresh_clip, clip_id="ghost")
    assert not list(tmp.glob("*_v*"))


def test_a_refused_import_removes_the_copy_and_says_so(media):
    pool, root, files, tmp = media
    pool.refuse = {"stem_v01.mov"}
    assert "WRITE_NOT_APPLIED" in err(mpt.cutmaster_refresh_clip, clip_id="c-mov")
    assert not (tmp / "stem_v01.mov").exists()
    assert pool.current is root


def test_refresh_clips_is_all_or_nothing_across_refs(media):
    pool, root, files, tmp = media
    files["c-wav"].unlink()
    with pytest.raises(Exception, match="no media file on disk"):
        mpt.refresh_clips(pool, ["c-mov", "c-wav"])
    assert not list(tmp.glob("*_v*"))
    files["c-wav"].write_bytes(b"wav")
    rows = mpt.refresh_clips(pool, ["c-mov", "c-wav", "c-mov"])  # a repeat is one refresh
    assert [r["before"]["unique_id"] for r in rows] == ["c-mov", "c-wav"]


def test_bin_is_found_by_a_walk_below_21_1_2(monkeypatch, tmp_path):
    pool, root, footage, day1, audio = p3_pool()
    f = tmp_path / "stem.mov"
    f.write_bytes(b"x")
    clip = clip_of(pool, "c-mov")
    clip.props["File Path"] = str(f)
    clip.hide("GetParentFolder")
    monkeypatch.setattr(mpt, "_boilerplate", lambda: (object(), object(), pool))
    out = run(mpt.cutmaster_refresh_clip, clip_id="c-mov")
    assert out["before"]["bin_path"] == "Master/Footage/Day1" == out["after"]["bin_path"]


# ---- L2-W-002 build_multicam --------------------------------------------------------------------------


class Consts:
    """Constants the way the bridge exposes them (``getattr`` only)."""

    AUDIO_SYNC_MODE = 0.0
    AUDIO_SYNC_WAVEFORM = 0.0
    AUDIO_SYNC_TIMECODE = 1.0
    AUDIO_SYNC_CHANNEL_NUMBER = 1.0
    AUDIO_SYNC_RETAIN_EMBEDDED_AUDIO = 2.0
    AUDIO_SYNC_RETAIN_VIDEO_METADATA = 3.0
    AUDIO_SYNC_CHANNEL_AUTOMATIC = -1.0
    AUDIO_SYNC_CHANNEL_MIX = -2.0
    MULTICAM_ANGLE_SYNC_TIMECODE = 2.0
    MULTICAM_ANGLE_SYNC_AUDIO = 3.0


@pytest.fixture
def mc(monkeypatch):
    pool, root, footage, day1, audio = p3_pool()

    def sync(self, clips, settings):  # the video clips get the audio file linked (measured)
        self.calls.append(("AutoSyncAudio", list(clips), settings))
        for c in clips:
            if "Video" in c.props["Type"]:
                c.props["Synced Audio"] = "lav.wav"
        return True

    monkeypatch.setattr(type(pool), "AutoSyncAudio", sync, raising=False)
    boilerplate = lambda: (Consts(), object(), pool)  # noqa: E731
    for mod in (multicam, mpt):
        monkeypatch.setattr(mod, "_boilerplate", boilerplate)
    monkeypatch.setattr(multicam, "_require_studio", lambda feature: None)
    # two cameras (c-mov, c-take2: Video) and one lavalier (c-wav: Audio)
    return pool, root


def test_build_multicam_syncs_then_stacks_only_the_video_angles(mc):
    pool, root = mc
    out = run(
        multicam.cutmaster_build_multicam,
        clip_ids=["c-mov", "c-take2", "c-wav"],
        name="Interview",
        auto_sync_audio=True,
        sync_mode="timecode",
    )
    assert [c[0] for c in pool.calls] == ["AutoSyncAudio"]
    assert [c.GetUniqueId() for c in pool.calls[0][1]] == ["c-mov", "c-take2", "c-wav"]
    angles, options = pool.multicam_calls[0]
    assert [c.GetUniqueId() for c in angles] == ["c-mov", "c-take2"]
    assert options["name"] == "Interview" and options["createBinForSourceClips"] is False
    assert out["created"][0]["type"] == "Multicam" and out["created"][0]["bin_path"] == "Master"
    assert [r["unique_id"] for r in out["sync_only"]] == ["c-wav"]
    assert out["sync"]["synced"] is True and sorted(out["sync"]["newly_linked"]) == [
        "A001.mov",
        "take.mov",
    ]
    assert out["unlinked_angles"] == []


def test_build_multicam_without_sync_stacks_every_clip_it_is_given(mc):
    pool, root = mc
    out = run(
        multicam.cutmaster_build_multicam, clip_ids=["c-mov", "c-take2"], angle_sync_mode="audio"
    )
    assert pool.calls == [] and out["sync"] is None
    assert [c.GetUniqueId() for c in pool.multicam_calls[0][0]] == ["c-mov", "c-take2"]
    assert pool.multicam_calls[0][1]["angleSyncMode"] == 3.0


def test_build_multicam_dry_run_changes_nothing(mc):
    pool, root = mc
    out = run(
        multicam.cutmaster_build_multicam,
        clip_ids=["c-mov", "c-take2", "c-wav"],
        auto_sync_audio=True,
        dry_run=True,
    )
    assert out["dry_run"] is True and out["placement"] == "Master"
    assert [r["unique_id"] for r in out["angles"]] == ["c-mov", "c-take2"]
    assert [r["unique_id"] for r in out["sync_only"]] == ["c-wav"]
    assert out["sync"]["dry_run"] is True
    assert pool.calls == [] and pool.multicam_calls == []


def test_build_multicam_refuses_before_resolve_is_touched(mc):
    pool, root = mc
    # one angle left once the audio file is set aside
    assert "INVALID_ADDRESS" in err(
        multicam.cutmaster_build_multicam, clip_ids=["c-mov", "c-wav"], auto_sync_audio=True
    )
    # sync needs one audio clip
    assert "INVALID_ADDRESS" in err(
        multicam.cutmaster_build_multicam, clip_ids=["c-mov", "c-take2"], auto_sync_audio=True
    )
    assert "ADDRESS_NOT_FOUND" in err(
        multicam.cutmaster_build_multicam, clip_ids=["c-mov", "ghost"]
    )
    assert "AMBIGUOUS_ADDRESS" in err(
        multicam.cutmaster_build_multicam, clip_names=["take.mov", "A001.mov"]
    )
    assert "Invalid sync_mode" in err(
        multicam.cutmaster_build_multicam,
        clip_ids=["c-mov", "c-take2", "c-wav"],
        auto_sync_audio=True,
        sync_mode="cosmic",
    )
    assert pool.calls == [] and pool.multicam_calls == []


def test_a_sync_that_links_nothing_stops_before_the_multicam_is_made(mc, monkeypatch):
    pool, root = mc
    monkeypatch.setattr(type(pool), "AutoSyncAudio", lambda self, c, s: False)
    assert "WRITE_NOT_APPLIED" in err(
        multicam.cutmaster_build_multicam,
        clip_ids=["c-mov", "c-take2", "c-wav"],
        auto_sync_audio=True,
    )
    assert pool.multicam_calls == []


def test_build_multicam_below_21_1_says_so_and_is_registered_destructive(mc):
    pool, root = mc
    pool.hide("CreateMulticamClip")
    assert "VERSION_TOO_OLD" in err(
        multicam.cutmaster_build_multicam, clip_ids=["c-mov", "c-take2"]
    )
    from cutmaster_ai.safety import destructive

    assert destructive.REGISTRY["cutmaster_build_multicam"].snapshot == "project"


# ---- L2-W-003 organize_clips --------------------------------------------------------------------------


@pytest.fixture
def pool3(monkeypatch):
    """Day1 holds A001.mov (24), take.mov (25); Audio holds A001.wav (48000 Hz audio), take.mov (24)."""
    pool, root, footage, day1, audio = p3_pool()
    for uid, fps in (("c-mov", "24.0"), ("c-take1", "25.0"), ("c-take2", "24.0")):
        clip_of(pool, uid).props["FPS"] = fps
    clip_of(pool, "c-wav").props["FPS"] = ""
    monkeypatch.setattr(ingest, "_boilerplate", lambda: (object(), object(), pool))
    monkeypatch.setattr(mpt, "_boilerplate", lambda: (object(), object(), pool))
    return pool, root, footage, day1, audio


def bins_of(folder):
    return {
        s.GetName(): [c.GetUniqueId() for c in s.GetClipList()] for s in folder.GetSubFolderList()
    }


def test_organize_dry_run_returns_the_plan_and_changes_nothing(pool3):
    pool, root, footage, day1, audio = pool3
    out = run(ingest.cutmaster_organize_clips, by="FPS", folder_id="f-day1", dry_run=True)
    assert out["dry_run"] is True and out["parent"] == "Master/Footage/Day1"
    assert out["would_create_bins"] == ["Master/Footage/Day1/24.0", "Master/Footage/Day1/25.0"]
    assert [(b["bin"], [c["unique_id"] for c in b["clips"]]) for b in out["bins"]] == [
        ("Master/Footage/Day1/24.0", ["c-mov"]),
        ("Master/Footage/Day1/25.0", ["c-take1"]),
    ]
    assert day1.subs == [] and pool._n == 0 and pool.calls == []


def test_organize_moves_clips_into_new_bins_reads_back_and_restores_the_bin(pool3):
    pool, root, footage, day1, audio = pool3
    out = run(ingest.cutmaster_organize_clips, by="FPS", folder_id="f-day1")
    assert out["verified"] is True and out["created_bins"] == [
        "Master/Footage/Day1/24.0",
        "Master/Footage/Day1/25.0",
    ]
    assert bins_of(day1) == {"24.0": ["c-mov"], "25.0": ["c-take1"]}
    assert day1.GetClipList() == []
    assert {m["unique_id"]: (m["from"], m["to"]) for m in out["moved"]}["c-take1"] == (
        "Master/Footage/Day1",
        "Master/Footage/Day1/25.0",
    )
    assert pool.current is root


def test_organizing_twice_moves_nothing_the_second_time(pool3):
    pool, root, footage, day1, audio = pool3
    run(ingest.cutmaster_organize_clips, by="FPS", folder_id="f-day1")
    n_calls = len([c for c in pool.calls if c[0] == "MoveClips"])
    again = run(ingest.cutmaster_organize_clips, by="FPS", folder_id="f-day1")
    assert again["moved"] == [] and again["created_bins"] == []
    assert again["clips_considered"] == 0  # the source bin no longer holds them directly
    assert len([c for c in pool.calls if c[0] == "MoveClips"]) == n_calls
    assert len(day1.subs) == 2


def test_organize_by_explicit_clips_reuses_bins_and_skips_clips_already_there(pool3):
    pool, root, footage, day1, audio = pool3
    run(ingest.cutmaster_organize_clips, by="FPS", folder_id="f-day1")
    out = run(
        ingest.cutmaster_organize_clips,
        by="FPS",
        clip_ids=["c-mov", "c-take2"],
        parent_id="f-day1",
    )
    assert [a["unique_id"] for a in out["already_in_place"]] == ["c-mov"]
    assert [m["unique_id"] for m in out["moved"]] == ["c-take2"]
    assert out["created_bins"] == [] and bins_of(day1)["24.0"] == ["c-mov", "c-take2"]
    assert len(day1.subs) == 2  # reused, not doubled


def test_organize_mapping_renames_bins_and_a_path_nests(pool3):
    pool, root, footage, day1, audio = pool3
    run(
        ingest.cutmaster_organize_clips,
        by="FPS",
        folder_id="f-day1",
        mapping={"24.0": "Film", "25.0": "Video/PAL"},
    )
    assert [s.GetName() for s in day1.subs] == ["Film", "Video"]
    assert bins_of(day1.subs[1]) == {"PAL": ["c-take1"]}


def test_organize_values_with_a_slash_do_not_make_nested_bins(pool3):
    pool, root, footage, day1, audio = pool3
    clip_of(pool, "c-mov").props["Resolution"] = "1920/1080"
    run(ingest.cutmaster_organize_clips, by="Resolution", clip_ids=["c-mov"], parent_id="f-day1")
    assert [s.GetName() for s in day1.subs] == ["1920-1080"]


def test_organize_falls_back_to_metadata_and_lists_clips_without_a_value(pool3):
    pool, root, footage, day1, audio = pool3
    clip_of(pool, "c-mov").metadata["Scene"] = "12"
    out = run(ingest.cutmaster_organize_clips, by="Scene", folder_id="f-day1")
    assert bins_of(day1) == {"12": ["c-mov"]}
    assert [u["unique_id"] for u in out["unmatched"]] == ["c-take1"]
    assert [c.GetUniqueId() for c in day1.GetClipList()] == ["c-take1"]  # left where it was


def test_organize_unmatched_bin_takes_the_clips_without_a_value(pool3):
    pool, root, footage, day1, audio = pool3
    clip_of(pool, "c-mov").metadata["Scene"] = "12"
    out = run(
        ingest.cutmaster_organize_clips, by="Scene", folder_id="f-day1", unmatched_bin="No scene"
    )
    assert out["unmatched"] == [] and bins_of(day1) == {"12": ["c-mov"], "No scene": ["c-take1"]}


def test_create_missing_false_refuses_a_plan_that_needs_a_new_bin(pool3):
    pool, root, footage, day1, audio = pool3
    text = err(ingest.cutmaster_organize_clips, by="FPS", folder_id="f-day1", create_missing=False)
    assert "ADDRESS_NOT_FOUND" in text and "24.0" in text
    assert day1.subs == [] and pool.calls == []
    err(
        ingest.cutmaster_organize_clips,
        by="FPS",
        folder_id="f-day1",
        create_missing=False,
        dry_run=True,
    )


def test_organize_refusals_change_nothing(pool3):
    pool, root, footage, day1, audio = pool3
    assert "INVALID_ADDRESS" in err(ingest.cutmaster_organize_clips, by="")
    assert "ADDRESS_NOT_FOUND" in err(
        ingest.cutmaster_organize_clips, by="FPS", clip_ids=["c-mov", "ghost"]
    )
    assert "INVALID_ADDRESS" in err(
        ingest.cutmaster_organize_clips, by="FPS", clip_ids=["c-mov"], folder_id="f-day1"
    )
    assert "INVALID_ADDRESS" in err(ingest.cutmaster_organize_clips, by="FPS", mapping=["x"])
    assert "ADDRESS_NOT_FOUND" in err(ingest.cutmaster_organize_clips, by="FPS", folder_id="nope")
    assert day1.subs == [] and pool.calls == [] and pool._n == 0


def test_a_move_that_did_not_happen_is_an_error_with_the_report(pool3, monkeypatch):
    pool, root, footage, day1, audio = pool3
    monkeypatch.setattr(type(pool), "MoveClips", lambda self, clips, target: True)
    text = err(ingest.cutmaster_organize_clips, by="FPS", folder_id="f-day1")
    assert "WRITE_NOT_APPLIED" in text and "did not put 2 of 2" in text
    assert pool.current is root


def test_a_failed_add_sub_folder_moves_nothing_into_the_wrong_bin(pool3):
    pool, root, footage, day1, audio = pool3
    pool.fail_add = True
    assert "WRITE_NOT_APPLIED" in err(ingest.cutmaster_organize_clips, by="FPS", folder_id="f-day1")
    assert [c.GetUniqueId() for c in day1.GetClipList()] == ["c-mov", "c-take1"]


# ---- L2-W-004 copy_clip_metadata ----------------------------------------------------------------------


@pytest.fixture
def meta(monkeypatch):
    pool, root, footage, day1, audio = p3_pool()
    monkeypatch.setattr(ingest, "_boilerplate", lambda: (object(), object(), pool))
    src = clip_of(pool, "c-mov")
    src.metadata.update(
        {"Description": "Interview", "Keywords": "a, b", "Comments": "", "Clip Name": "Hero"}
    )
    src.third_party.update({"Vendor": "Acme"})
    clip_of(pool, "c-take1").metadata["Keywords"] = "mine"
    return pool


def test_copy_fills_only_empty_fields_by_default_and_reads_each_back(meta):
    out = run(
        ingest.cutmaster_copy_clip_metadata,
        source_id="c-mov",
        target_ids=["c-take1", "c-wav"],
    )
    first, second = out["targets"]
    assert first["metadata"]["written"] == {"Description": "Interview"}
    assert first["metadata"]["skipped"] == {"Keywords": "the target already has a value"}
    assert second["metadata"]["written"] == {"Description": "Interview", "Keywords": "a, b"}
    assert first["third_party"]["written"] == {"Vendor": "Acme"}
    assert first["verified"] and second["verified"]
    assert clip_of(meta, "c-take1").metadata["Keywords"] == "mine"
    assert clip_of(meta, "c-wav").metadata["Description"] == "Interview"
    assert clip_of(meta, "c-wav").third_party == {"Vendor": "Acme"}


def test_copy_never_touches_identity_fields_unless_named(meta):
    run(ingest.cutmaster_copy_clip_metadata, source_id="c-mov", target_ids=["c-wav"])
    assert "Clip Name" not in clip_of(meta, "c-wav").metadata
    run(
        ingest.cutmaster_copy_clip_metadata,
        source_id="c-mov",
        target_ids=["c-wav"],
        keys=["Clip Name"],
    )
    assert clip_of(meta, "c-wav").metadata["Clip Name"] == "Hero"


def test_overwrite_replaces_and_returns_the_previous_values(meta):
    out = run(
        ingest.cutmaster_copy_clip_metadata,
        source_id="c-mov",
        target_ids=["c-take1"],
        keys=["Keywords", "Nope"],
        overwrite=True,
        include_third_party=False,
    )
    row = out["targets"][0]
    assert row["metadata"]["written"] == {"Keywords": "a, b"}
    assert row["metadata"]["previous"] == {"Keywords": "mine"}
    assert row["third_party"] is None and out["not_on_source"] == ["Nope"]
    assert clip_of(meta, "c-take1").metadata["Keywords"] == "a, b"


def test_a_field_resolve_drops_is_an_error_with_the_full_report(meta):
    clip_of(meta, "c-wav").drop_keys = {"Keywords"}
    text = err(
        ingest.cutmaster_copy_clip_metadata, source_id="c-mov", target_ids=["c-wav", "c-take1"]
    )
    assert "WRITE_NOT_APPLIED" in text and '"failed": [' in text and "Keywords" in text
    assert (
        clip_of(meta, "c-take1").metadata["Description"] == "Interview"
    )  # the other target went on


def test_copy_refusals_write_nothing(meta):
    assert "ADDRESS_NOT_FOUND" in err(
        ingest.cutmaster_copy_clip_metadata, source_id="c-mov", target_ids=["c-wav", "ghost"]
    )
    assert "INVALID_ADDRESS" in err(
        ingest.cutmaster_copy_clip_metadata, source_id="c-mov", target_ids=["c-mov"]
    )
    assert "INVALID_ADDRESS" in err(
        ingest.cutmaster_copy_clip_metadata, source_id="c-mov", target_ids=[]
    )
    assert "INVALID_ADDRESS" in err(
        ingest.cutmaster_copy_clip_metadata, source_id="c-mov", target_ids=["c-wav"], keys=[]
    )
    assert "INVALID_ADDRESS" in err(
        ingest.cutmaster_copy_clip_metadata, source_id="c-wav", target_ids=["c-take1"]
    )  # nothing to copy
    assert clip_of(meta, "c-wav").metadata == {}


# ---- L2-W-005 dry_run on the ingest tools -------------------------------------------------------------


@pytest.fixture
def ing(monkeypatch, tmp_path):
    pool, root, footage, day1, audio = sample_pool()
    monkeypatch.setattr(ingest, "_boilerplate", lambda: (object(), object(), pool))
    src = tmp_path / "shoot"
    src.mkdir()
    for name in ("a.mov", "b.wav", "c.png", "notes.txt"):
        (src / name).write_bytes(b"x")
    return pool, root, src


def make_tree(base):
    top = base / "Rushes"
    for rel, names in (
        ("", ["top.mov", "readme.txt"]),
        ("Day1", ["d1.mov"]),
        ("Day1/CamA", ["x.mov", "y.wav", "x.xmp"]),
        ("Day2", ["d2.wav"]),
        ("Empty", ["only.txt"]),
    ):
        folder = top / rel if rel else top
        folder.mkdir(parents=True, exist_ok=True)
        for n in names:
            (folder / n).write_bytes(b"x")
    return top


def test_ingest_media_dry_run_is_the_plan_of_the_real_run(ing):
    pool, root, src = ing
    kw = dict(target_bin="Master/New/Deep", create_bin=True, set_metadata={"Scene": "1"})
    plan = run(ingest.cutmaster_ingest_media, str(src), dry_run=True, **kw)
    assert pool.import_forms == [] and pool._n == 0 and pool.current is root
    assert plan["dry_run"] is True and plan["scanned"] == 3 == plan["would_import"]
    assert plan["skipped"] == [str(src / "notes.txt")] and plan["skipped_count"] == 1
    assert plan["metadata"] == {"keys": ["Scene"], "values": {"Scene": "1"}, "clips": 3}
    real = run(ingest.cutmaster_ingest_media, str(src), **kw)
    assert plan["would_create_bins"] == real["bins_created"] == ["Master/New", "Master/New/Deep"]
    assert plan["target_bin"] == real["target_bin"]
    assert plan["files"] == [str(src / n) for n in ("a.mov", "b.wav", "c.png")]
    assert real["imported"] == plan["would_import"] and real["metadata_keys"] == ["Scene"]


def test_ingest_media_dry_run_keeps_the_real_refusals(ing):
    pool, root, src = ing
    assert "ADDRESS_NOT_FOUND" in err(
        ingest.cutmaster_ingest_media, str(src), target_bin="Nowhere", dry_run=True
    )
    assert "Invalid media_types" in err(
        ingest.cutmaster_ingest_media, str(src), media_types="vid", dry_run=True
    )
    assert "ADDRESS_NOT_FOUND" in err(ingest.cutmaster_ingest_media, str(src / "no"), dry_run=True)
    assert pool.import_forms == []


def test_ingest_media_dry_run_into_an_existing_bin_and_the_current_bin(ing):
    pool, root, src = ing
    plan = run(ingest.cutmaster_ingest_media, str(src), target_bin="Footage/Day1", dry_run=True)
    assert plan["target_bin"] == "Master/Footage/Day1" and plan["would_create_bins"] == []
    assert run(ingest.cutmaster_ingest_media, str(src), dry_run=True)["target_bin"] == "Master"


def test_ingest_with_bins_dry_run_is_the_plan_of_the_real_run(ing, tmp_path):
    pool, root, _ = ing
    tree = make_tree(tmp_path)
    plan = run(ingest.cutmaster_ingest_with_bins, str(tree), dry_run=True)
    assert pool.import_forms == [] and pool._n == 0
    real = run(ingest.cutmaster_ingest_with_bins, str(tree))
    assert plan["would_create_bins"] == real["bins_created"]
    assert plan["would_import_per_bin"] == real["imported_per_bin"]
    assert plan["total_would_import"] == real["total_imported"] == 5
    assert plan["skipped_count"] == 3  # readme.txt, x.xmp, only.txt
    again = run(ingest.cutmaster_ingest_with_bins, str(tree), dry_run=True)
    assert again["would_create_bins"] == [] and again["total_would_import"] == 5


def test_ingest_dry_run_lists_at_most_a_hundred_skipped_files_and_counts_them_all(ing, tmp_path):
    pool, root, src = ing
    for i in range(130):
        (src / f"n{i:03}.txt").write_bytes(b"x")
    plan = run(ingest.cutmaster_ingest_media, str(src), dry_run=True)
    assert len(plan["skipped"]) == 100 and plan["skipped_count"] == 131


# ---- L2-W-006 status_only and background jobs ---------------------------------------------------------


@pytest.fixture
def tx(monkeypatch):
    pool, root, footage, day1, audio = sample_pool()
    monkeypatch.setattr(nt, "_require_studio", lambda feature: None)
    monkeypatch.setattr(nt, "build_at_least", lambda floor: True)

    def setup(readings, getter="GetTranscribeAudioStatus"):
        project = StatusProject(getter, readings)
        monkeypatch.setattr(nt, "_boilerplate", lambda: (object(), project, pool))
        return project

    return pool, root, setup


def test_transcribe_status_only_starts_nothing_and_checks_the_clip(tx):
    pool, root, setup = tx
    setup([{"JobStatus": "Complete", "CompletionPercentage": 100}])
    clip = clip_of(pool, "c-mov")
    clip.props["Transcription Status"] = "Transcribed"
    clip.transcript = {"segments": [{"text": "hi"}]}
    out = run(nt.cutmaster_transcribe_clip, clip_id="c-mov", status_only=True)
    assert out["state"] == "complete" and out["done"] is True and out["clips_done"] == 1
    assert out["clips_in_scope"] == 1 and clip.calls == []


def test_transcribe_status_only_reports_a_running_job_and_needs_no_clip(tx):
    pool, root, setup = tx
    setup([{"JobStatus": "Analyzing", "CompletionPercentage": 40, "TotalClips": 4}])
    out = run(nt.cutmaster_transcribe_clip, status_only=True)
    assert out["done"] is False and out["status"]["CompletionPercentage"] == 40
    assert out["clips_in_scope"] == 0


def test_transcribe_status_only_cancelled_is_an_error(tx):
    pool, root, setup = tx
    setup([{"JobStatus": "Cancelled"}])
    assert "WRITE_NOT_APPLIED" in err(
        nt.cutmaster_transcribe_clip, clip_id="c-mov", status_only=True
    )


def test_transcribe_folder_status_only_reads_every_clip_and_starts_nothing(tx):
    pool, root, setup = tx
    setup([{"JobStatus": "Complete"}])
    out = run(nt.cutmaster_transcribe_folder, folder_id="f-audio", status_only=True)
    assert out["clips_in_scope"] == 2 and out["clips_done"] == 0 and out["verified"] is False
    assert pool.root.subs[1].calls == []


@pytest.fixture
def ai(monkeypatch):
    a = FakeItem("a", "A", 0, 100)
    a.calls = []
    a.SmartReframe = lambda: a.calls.append("SmartReframe") or True
    a.Stabilize = lambda: True
    tl = FakeTimeline(tracks={"video": [[a]], "audio": [[]]})

    class Proj:
        def GetCurrentTimeline(self):
            return tl

    class UI:
        page = "edit"

        def GetCurrentPage(self):
            return self.page

        def OpenPage(self, page):
            self.page = page
            return True

    def setup(getter=None, readings=None):
        project = Proj()
        if getter:
            status = StatusProject(getter, readings)
            setattr(project, getter, getattr(status, getter))
        monkeypatch.setattr(clip_ai, "_boilerplate", lambda: (UI(), project, object()))
        return project

    monkeypatch.setattr(clip_ai, "_require_studio", lambda feature: None)
    return a, setup


def test_smart_reframe_status_only_reads_the_status_and_starts_nothing(ai):
    item, setup = ai
    setup("GetSmartReframeStatus", [{"JobStatus": "Analyzing", "CompletionPercentage": 10}])
    out = run(clip_ai.cutmaster_smart_reframe, status_only=True)
    assert out["done"] is False and out["state"] == "running" and item.calls == []
    setup("GetSmartReframeStatus", [{"JobStatus": "Complete"}])
    assert run(clip_ai.cutmaster_smart_reframe, status_only=True)["done"] is True
    setup("GetSmartReframeStatus", [{"JobStatus": "Failed", "Error": "no subject"}])
    assert "no subject" in err(clip_ai.cutmaster_smart_reframe, status_only=True)


@pytest.fixture
def slate(monkeypatch):
    pool, root, footage, day1, audio = p3_pool()
    clip = clip_of(pool, "c-mov")
    clip.markers = {12: {"color": "Blue", "duration": 3, "name": "Detected Slate"}}

    def setup(readings):
        project = StatusProject("GetAnalyzeForSlateStatus", readings)
        monkeypatch.setattr(clip_ai, "_boilerplate", lambda: (Consts(), project, pool))

    monkeypatch.setattr(clip_ai, "_require_studio", lambda feature: None)
    return clip, setup


def test_slate_status_only_returns_the_markers_once_complete(slate):
    clip, setup = slate
    setup([{"JobStatus": "Analyzing"}])
    out = run(clip_ai.cutmaster_analyze_slate, "c-mov", status_only=True)
    assert out["done"] is False and out["markers"] is None
    setup([{"JobStatus": "Complete"}])
    out = run(clip_ai.cutmaster_analyze_slate, "c-mov", status_only=True)
    assert out["done"] is True and out["markers"][0]["frame"] == 12
    assert [c for c in clip.calls if c[0] == "AnalyzeForSlate"] == []


def test_stabilize_in_the_background_returns_a_job_and_holds_the_gate(ai, monkeypatch):
    item, setup = ai
    setup()
    started, release = threading.Event(), threading.Event()

    def slow():
        started.set()
        release.wait(5)
        return True

    item.Stabilize = slow
    out = run(clip_ai.cutmaster_stabilize, timeline_item_id="a", background=True)
    assert out["state"] == "running" and out["label"] == "stabilize"
    assert started.wait(5)
    # a second Resolve call meanwhile is told who holds the gate
    with pytest.raises(ResolveBusy), resolve_gate.hold("another-call", timeout=0.2):
        pass
    release.set()
    snap = wait_job(out["job_id"])
    assert snap["state"] == "done" and json.loads(snap["result"])["stabilized"] is True
    with resolve_gate.hold("after", timeout=1):  # and the gate is free again
        pass


def test_a_background_failure_is_the_jobs_error_not_a_crash(ai):
    item, setup = ai
    setup()
    item.Stabilize = lambda: False
    out = run(clip_ai.cutmaster_stabilize, timeline_item_id="a", background=True)
    snap = wait_job(out["job_id"])
    assert snap["state"] == "failed" and "did not stabilize" in snap["error"]


def test_remove_motion_blur_still_needs_confirm_before_a_job_is_started(ai):
    item, setup = ai
    setup()
    assert "CONFIRMATION_REQUIRED" in err(
        clip_ai.cutmaster_remove_motion_blur, "x", background=True
    )
    assert jobs.list_jobs() == []


@pytest.fixture
def pool_ai(monkeypatch):
    pool, root, footage, day1, audio = p3_pool()
    monkeypatch.setattr(clip_ai, "_boilerplate", lambda: (Consts(), object(), pool))
    monkeypatch.setattr(clip_ai, "_require_studio", lambda feature: None)
    return pool


def test_classify_and_intellisearch_and_blur_run_as_jobs_on_request(pool_ai):
    out = run(clip_ai.cutmaster_classify_audio, "c-wav", background=True)
    snap = wait_job(out["job_id"])
    assert snap["state"] == "done"
    assert json.loads(snap["result"])["clips"][0]["after"] == "Dialogue"

    out = run(
        clip_ai.cutmaster_analyze_intellisearch, "c-wav", identify_faces=True, background=True
    )
    assert wait_job(out["job_id"])["state"] == "done"
    assert ("AnalyzeForIntellisearch", True, False) in clip_of(pool_ai, "c-wav").calls

    blur = clip_of(pool_ai, "c-wav")
    blur.blur_result = clip_of(pool_ai, "c-take2")
    out = run(
        clip_ai.cutmaster_remove_motion_blur,
        "c-wav",
        confirm=True,
        background=True,
        max_blocking_seconds=900,
    )
    snap = wait_job(out["job_id"])
    assert snap["state"] == "done" and json.loads(snap["result"])[0]["new_id"] == "c-take2"


def test_blocking_stays_the_default(ai):
    item, setup = ai
    setup()
    out = run(clip_ai.cutmaster_stabilize, timeline_item_id="a")
    assert out["stabilized"] is True and jobs.list_jobs() == []


def test_the_tools_say_what_they_do_not_do_in_their_docstrings():
    assert "status_only" in nt.cutmaster_transcribe_clip.__doc__
    assert "background" in clip_ai.cutmaster_stabilize.__doc__
    assert "Blocks the calling thread" in clip_ai.cutmaster_stabilize.__doc__
