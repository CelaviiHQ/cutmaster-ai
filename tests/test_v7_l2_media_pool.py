"""L2 repairs in tools/media_pool.py (R-001 to R-010): fakes only, no Resolve (V1)."""

from __future__ import annotations

import json

import pytest
from _l2_fakes import FClip, all_clips, sample_pool
from fastmcp.exceptions import ToolError

from cutmaster_ai.tools import media_pool as mpt


@pytest.fixture(autouse=True)
def _mcp_errors(monkeypatch):
    monkeypatch.setenv("CUTMASTER_MCP_ERRORS", "1")


@pytest.fixture(autouse=True)
def _no_redirect_to_home(monkeypatch):
    """pytest's tmp_path is under /private/var, which resolve_safe_dir_ex redirects into ~/Documents."""
    monkeypatch.setattr(mpt, "resolve_safe_dir_ex", lambda d: (d, None))


@pytest.fixture
def pool(monkeypatch):
    p, root, footage, day1, audio = sample_pool()
    monkeypatch.setattr(mpt, "_boilerplate", lambda: (object(), object(), p))
    return p


def err(fn, *a, **k) -> str:
    with pytest.raises(ToolError) as exc:
        fn(*a, **k)
    return str(exc.value)


def by_id(pool, uid):
    return next(c for c in all_clips(pool.root) if c.GetUniqueId() == uid)


# ---- R-001: ids, ambiguity -------------------------------------------------------------


def test_same_stem_name_is_ambiguous_and_lists_rows(pool):
    text = err(mpt.cutmaster_get_clip_info, "A001")
    assert text.startswith("AMBIGUOUS_ADDRESS")
    for row in (
        '"unique_id": "c-mov"',
        '"unique_id": "c-wav"',
        '"bin_path": "Master/Audio"',
        '"file_path": "/media/audio/A001.wav"',
    ):
        assert row in text


def test_same_file_name_in_two_bins_is_ambiguous(pool):
    assert "AMBIGUOUS_ADDRESS" in err(mpt.cutmaster_get_clip_info, "take.mov")


def test_clip_id_addresses_each_clip(pool):
    for uid, path in (("c-mov", "/media/day1/A001.mov"), ("c-wav", "/media/audio/A001.wav")):
        info = json.loads(mpt.cutmaster_get_clip_info(clip_id=uid))
        assert info["unique_id"] == uid and info["properties"]["File Path"] == path


def test_clip_id_is_strict(pool):
    # A name passed as clip_id must not be accepted as an id.
    assert "ADDRESS_NOT_FOUND" in err(mpt.cutmaster_get_clip_info, clip_id="A001.mov")


def test_no_reference_is_refused(pool):
    assert "INVALID_ADDRESS" in err(mpt.cutmaster_get_clip_info)


def test_clip_info_returns_fps_start_tc_and_sample_rate(pool):
    info = json.loads(mpt.cutmaster_get_clip_info(clip_id="c-mov"))
    assert info["fps"] == 24.0 and info["start_tc"] == "01:00:00:00"
    assert info["audio_sample_rate"] == 48000 and info["media_id"] == "media-c-mov"


# ---- R-002: bins -----------------------------------------------------------------------


def test_list_bins_rows_carry_ids_counts_and_parent(pool):
    rows = {r["path"]: r for r in json.loads(mpt.cutmaster_list_bins())}
    day1 = rows["Master/Footage/Day1"]
    assert day1["unique_id"] == "f-day1" and day1["parent_folder_id"] == "f-footage"
    assert day1["clip_count"] == 2 and day1["subfolder_count"] == 0 and day1["is_stale"] is False
    assert rows["Master/Footage"]["subfolder_count"] == 1  # not the count of expanded children
    assert rows["Master"]["parent_folder_id"] is None


def test_every_printed_path_is_accepted_by_set_current_bin(pool):
    for row in json.loads(mpt.cutmaster_list_bins()):
        out = json.loads(mpt.cutmaster_set_current_bin(row["path"]))
        assert out["unique_id"] == row["unique_id"] and out["verified"]
    assert json.loads(mpt.cutmaster_set_current_bin(folder_id="f-day1"))["path"].endswith("Day1")


def test_unresolvable_bin_is_an_error_not_a_fallback(pool):
    before = pool.current
    assert "ADDRESS_NOT_FOUND" in err(mpt.cutmaster_set_current_bin, "Nope")
    assert "ADDRESS_NOT_FOUND" in err(mpt.cutmaster_list_clips, "Nope")
    assert pool.current is before


def test_create_bin_twice_returns_the_existing_bin(pool):
    first = json.loads(mpt.cutmaster_create_bin("Day2", parent_path="Footage"))
    second = json.loads(mpt.cutmaster_create_bin("Day2", parent_path="Footage"))
    assert first["created"] is True and second["created"] is False
    assert first["unique_id"] == second["unique_id"]
    third = json.loads(
        mpt.cutmaster_create_bin("Day2", parent_path="Footage", allow_duplicate=True)
    )
    assert third["created"] is True and third["unique_id"] != first["unique_id"]


def test_create_bin_failure_is_an_error(pool):
    pool.fail_add = True
    assert "WRITE_NOT_APPLIED" in err(mpt.cutmaster_create_bin, "X")


def test_refresh_bins_false_is_not_applicable_outside_collaboration(pool):
    out = json.loads(mpt.cutmaster_refresh_bins())
    assert out["resolve_returned"] is False and out["note"].startswith("Not applicable")
    pool.refresh_result = True
    out = json.loads(mpt.cutmaster_refresh_bins())
    assert out["resolve_returned"] is True and "collaboration" in out["note"]


# ---- R-003: all-or-nothing plurals -----------------------------------------------------


def test_delete_clips_partial_miss_changes_nothing(pool):
    text = err(mpt.cutmaster_delete_clips, clip_ids=["c-mov", "ghost"])
    assert "ADDRESS_NOT_FOUND" in text
    assert 'unresolved=["ghost"]' in text and 'resolved=["c-mov"]' in text
    assert not [c for c in pool.calls if c[0] == "DeleteClips"]
    assert by_id(pool, "c-mov")


def test_empty_list_bare_string_and_no_args_are_refused(pool):
    for kwargs in ({"clip_ids": []}, {"clip_names": "A001.mov"}, {}):
        assert "INVALID_ADDRESS" in err(mpt.cutmaster_delete_clips, **kwargs)
    assert "INVALID_ADDRESS" in err(mpt.cutmaster_move_clips, clip_ids=[], target_bin="Audio")
    assert "INVALID_ADDRESS" in err(mpt.cutmaster_unlink_clips, clip_ids=[])
    assert not pool.calls


def test_root_is_refused_in_delete_and_move_bins(pool):
    assert "root" in err(mpt.cutmaster_delete_bins, ["Master"])
    assert "root" in err(mpt.cutmaster_move_bins, ["Master"], "Audio")
    assert not pool.calls


def test_delete_bins_partial_miss_changes_nothing(pool):
    text = err(mpt.cutmaster_delete_bins, ["Day1", "Ghost"])
    assert "ADDRESS_NOT_FOUND" in text and "Ghost" in text
    assert not pool.calls


def test_delete_bins_reports_clips_inside_and_what_survived(pool):
    out = json.loads(mpt.cutmaster_delete_bins(bin_ids=["f-day1"]))
    assert [b["unique_id"] for b in out["deleted_bins"]] == ["f-day1"]
    assert {c["unique_id"] for c in out["clips_inside"]} == {"c-mov", "c-take1"}
    assert out["verified"] is True


def test_delete_bins_removes_the_clips_inside_and_keeps_the_current_bin(pool):
    """Measured 21.2.1.7: DeleteFolders takes the clips with the bin and makes the parent current."""
    pool.current = pool.root
    out = json.loads(mpt.cutmaster_delete_bins(bin_ids=["f-day1"]))
    assert out["clips_still_in_pool"] == 0
    assert not {"c-mov", "c-take1"} & {c.GetUniqueId() for c in all_clips(pool.root)}
    assert pool.current is pool.root  # Resolve moved it to the parent; the tool put it back


def test_create_bin_keeps_the_current_bin(pool):
    """Measured 21.2.1.7: AddSubFolder makes the new bin current."""
    pool.current = pool.root
    out = json.loads(mpt.cutmaster_create_bin("Day9", parent_path="Footage"))
    assert out["created"] is True
    assert pool.current is pool.root


def test_delete_bins_that_did_not_delete_is_an_error(pool):
    pool.lie_delete = True
    assert "WRITE_NOT_APPLIED" in err(mpt.cutmaster_delete_bins, bin_ids=["f-day1"])


def test_delete_clips_by_id_is_verified(pool):
    out = json.loads(mpt.cutmaster_delete_clips(clip_ids=["c-wav", "c-wav"]))
    assert [d["unique_id"] for d in out["deleted"]] == ["c-wav"]  # deduplicated
    pool.lie_delete = True
    assert "WRITE_NOT_APPLIED" in err(mpt.cutmaster_delete_clips, clip_ids=["c-mov"])


def test_move_clips_and_bins_are_read_back(pool):
    out = json.loads(mpt.cutmaster_move_clips(clip_ids=["c-mov"], target_id="f-audio"))
    assert out["moved"][0]["in_target"] and out["target"] == "Master/Audio"
    out = json.loads(mpt.cutmaster_move_bins(bin_ids=["f-day1"], target_id="f-audio"))
    assert out["verified"] and out["moved"][0]["in_target"]


def test_export_metadata_empty_list_is_not_export_all(pool, tmp_path):
    out = tmp_path / "m.csv"
    assert "INVALID_ADDRESS" in err(mpt.cutmaster_export_metadata, str(out), clip_names=[])
    assert "INVALID_ADDRESS" in err(mpt.cutmaster_export_metadata, str(out))
    assert pool.exported == []


def test_export_all_clips_sends_no_clip_argument_and_counts_rows(pool, tmp_path):
    out = tmp_path / "sub" / "m.csv"
    result = json.loads(mpt.cutmaster_export_metadata(str(out), all_clips=True))
    assert pool.exported == [(str(out), None)]
    assert result["rows"] == 4 and out.is_file()


def test_export_some_clips(pool, tmp_path):
    out = tmp_path / "m.csv"
    result = json.loads(mpt.cutmaster_export_metadata(str(out), clip_ids=["c-mov", "c-wav"]))
    assert result["rows"] == 2 and len(pool.exported[0][1]) == 2


def test_export_that_writes_nothing_is_an_error(pool, tmp_path, monkeypatch):
    monkeypatch.setattr(type(pool), "ExportMetadata", lambda self, p, c=None: True)
    assert "WRITE_NOT_APPLIED" in err(
        mpt.cutmaster_export_metadata, str(tmp_path / "none.csv"), all_clips=True
    )


def test_export_into_tmp_is_redirected(pool, tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setattr(mpt, "resolve_safe_dir_ex", lambda d: (str(home), f"redirected from {d}"))
    result = json.loads(mpt.cutmaster_export_metadata("/tmp/x.csv", all_clips=True))
    assert result["path"] == str(home / "x.csv") and "redirected" in result["note"]
    assert (home / "x.csv").is_file()


# ---- R-004: delete destructive registration -------------------------------------------


def test_unlink_proxy_media_registry_entry_snapshots_the_project():
    from cutmaster_ai.safety import destructive

    entry = destructive.REGISTRY["cutmaster_unlink_proxy_media"]
    assert entry.snapshot == "project"
    for name in ("delete_bins", "delete_clips", "relink_clips", "unlink_clips", "replace_clip"):
        assert destructive.REGISTRY["cutmaster_" + name].snapshot == "project"


# ---- R-005: import ---------------------------------------------------------------------


def test_import_names_the_file_resolve_refused(pool, tmp_path):
    """Live 21.2.1.7: an unreadable .mov is skipped silently; the result names it."""
    good, bad = tmp_path / "ok.mov", tmp_path / "bad.mov"
    good.write_bytes(b"x")
    bad.write_bytes(b"x")
    pool.refuse = {"bad.mov"}
    out = json.loads(mpt.cutmaster_import_media([str(good), str(bad)], bin_path="Footage/Day1"))
    assert out["imported"] == 1 and out["not_imported"] == 1
    assert out["not_imported_files"] == [str(bad)]


def test_import_three_files_and_one_missing(pool, tmp_path):
    files = []
    for n in ("a.mov", "b.mov", "c.mov"):
        f = tmp_path / n
        f.write_bytes(b"x")
        files.append(str(f))
    out = json.loads(
        mpt.cutmaster_import_media([*files, str(tmp_path / "gone.mov")], bin_path="Footage/Day1")
    )
    assert out["requested"] == 4 and out["imported"] == 3
    assert out["missing"] == [str(tmp_path / "gone.mov")]
    assert out["bin"] == "Master/Footage/Day1" and "misplaced" not in out
    # measured 21.2.1.7: the ImportClipInfo dict form returns None for an ordinary file, so
    # compat.import_media sends the plain path list first
    assert pool.import_forms == [files]
    assert pool.current is pool.root  # restored
    assert len(by_id(pool, out["items"][0]["unique_id"]).folder.clips) >= 3


def test_import_when_nothing_exists_is_an_error(pool):
    assert "ADDRESS_NOT_FOUND" in err(mpt.cutmaster_import_media, ["/nope/a.mov"])
    assert pool.import_forms == []


def test_import_reports_items_that_landed_in_another_bin(pool, tmp_path, monkeypatch):
    f = tmp_path / "a.mov"
    f.write_bytes(b"x")
    other = pool.root.subs[1]

    orig = type(pool).ImportMedia

    def lands_elsewhere(self, arg):
        items = orig(self, arg)
        for c in items:
            c.folder.clips.remove(c)
            other.put(c)
        return items

    monkeypatch.setattr(type(pool), "ImportMedia", lands_elsewhere)
    out = json.loads(mpt.cutmaster_import_media([str(f)], bin_path="Day1"))
    assert len(out["misplaced"]) == 1


def test_import_restores_the_current_bin_even_when_resolve_raises(pool, tmp_path, monkeypatch):
    f = tmp_path / "a.mov"
    f.write_bytes(b"x")

    def boom(self, arg):
        raise RuntimeError("bridge dropped")

    monkeypatch.setattr(type(pool), "ImportMedia", boom)
    with pytest.raises(ToolError):
        mpt.cutmaster_import_media([str(f)], bin_path="Day1")
    assert pool.current is pool.root


# ---- R-006: writes are read back -------------------------------------------------------


def test_set_metadata_is_read_back(pool):
    out = json.loads(mpt.cutmaster_set_clip_metadata(clip_id="c-mov", key="Scene", value="12"))
    assert out["verified"] and out["readback"] == {"Scene": "12"}
    out = json.loads(
        mpt.cutmaster_set_clip_metadata(clip_id="c-mov", metadata={"Comments": "x", "Shot": 4})
    )
    assert out["readback"] == {"Comments": "x", "Shot": "4"}
    out = json.loads(mpt.cutmaster_set_clip_metadata(clip_id="c-mov", metadata='{"Day": "1"}'))
    assert out["verified"]


def test_dropped_reel_name_write_is_an_error_with_the_hint(pool):
    by_id(pool, "c-mov").drop_keys = {"Reel Name"}
    text = err(mpt.cutmaster_set_clip_metadata, clip_id="c-mov", key="Reel Name", value="A001")
    assert "WRITE_NOT_APPLIED" in text and "Assist using reel names from the:" in text


def test_set_metadata_input_checks(pool):
    assert "INVALID_ADDRESS" in err(mpt.cutmaster_set_clip_metadata, clip_id="c-mov")
    assert "INVALID_ADDRESS" in err(
        mpt.cutmaster_set_clip_metadata, clip_id="c-mov", metadata=["a"]
    )


def test_set_clip_property_readback(pool):
    out = json.loads(mpt.cutmaster_set_clip_property(clip_id="c-mov", key="PAR", value="Square"))
    assert out["verified"] is True
    assert "INVALID_ADDRESS" in err(mpt.cutmaster_set_clip_property, clip_id="c-mov")


def test_set_clip_color_marker_only_colour_and_non_persisting_item(pool):
    text = err(mpt.cutmaster_set_clip_color, clip_id="c-mov", color="Cyan")
    assert "marker colour" in text
    out = json.loads(mpt.cutmaster_set_clip_color(clip_id="c-mov", color="Orange"))
    assert out["verified"] is True and by_id(pool, "c-mov").color == "Orange"
    by_id(pool, "c-wav").ignore_color = True  # a generator or title: True, nothing kept
    assert "WRITE_NOT_APPLIED" in err(mpt.cutmaster_set_clip_color, clip_id="c-wav", color="Teal")


def test_clear_clip_color_is_read_back(pool):
    clip = by_id(pool, "c-mov")
    clip.color = "Teal"
    out = json.loads(mpt.cutmaster_clear_clip_color(clip_id="c-mov"))
    assert out["verified"] is True and clip.color == ""


# ---- R-007: relink, replace, proxies keep a before/after record -----------------------


def test_relink_records_before_and_after(pool, tmp_path):
    out = json.loads(mpt.cutmaster_relink_clips(clip_ids=["c-mov"], new_path=str(tmp_path)))
    rec = out["relinked"][0]
    assert rec["before"]["file_path"] == "/media/day1/A001.mov"
    assert rec["after"]["file_path"] == str(tmp_path / "A001.mov") and rec["verified"]


def test_relink_needs_an_existing_directory(pool, tmp_path):
    f = tmp_path / "file.txt"
    f.write_text("x")
    assert "INVALID_ADDRESS" in err(mpt.cutmaster_relink_clips, clip_ids=["c-mov"], new_path=str(f))
    assert "INVALID_ADDRESS" in err(mpt.cutmaster_relink_clips, clip_ids=["c-mov"], new_path="x/y")
    assert not pool.calls


def test_relink_that_changes_nothing_is_an_error(pool, tmp_path, monkeypatch):
    monkeypatch.setattr(type(pool), "RelinkClips", lambda self, c, p: True)
    assert "WRITE_NOT_APPLIED" in err(
        mpt.cutmaster_relink_clips, clip_ids=["c-mov"], new_path=str(tmp_path)
    )


def test_unlink_records_the_old_path(pool):
    rec = json.loads(mpt.cutmaster_unlink_clips(clip_ids=["c-mov"]))["unlinked"][0]
    assert rec["before"]["file_path"] == "/media/day1/A001.mov" and rec["verified"]


def test_replace_clip_needs_an_absolute_existing_file(pool, tmp_path):
    assert "INVALID_ADDRESS" in err(mpt.cutmaster_replace_clip, clip_id="c-mov", new_path="rel.mov")
    assert "ADDRESS_NOT_FOUND" in err(
        mpt.cutmaster_replace_clip, clip_id="c-mov", new_path=str(tmp_path / "no.mov")
    )
    new = tmp_path / "new.mov"
    new.write_bytes(b"x")
    rec = json.loads(mpt.cutmaster_replace_clip(clip_id="c-mov", new_path=str(new)))["replaced"]
    assert rec["after"]["file_path"] == str(new) and rec["before"]["file_path"].endswith("A001.mov")


def test_link_and_unlink_proxy_record_the_path(pool, tmp_path):
    proxy = tmp_path / "p.mov"
    proxy.write_bytes(b"x")
    rec = json.loads(mpt.cutmaster_link_proxy_media(clip_id="c-mov", proxy_path=str(proxy)))
    assert rec["linked"]["after"]["proxy_path"] == str(proxy) and rec["linked"]["verified"]
    rec = json.loads(mpt.cutmaster_unlink_proxy_media(clip_id="c-mov"))["unlinked"]
    assert rec["before"]["proxy_path"] == str(proxy) and rec["after"]["proxy_path"] == ""


# ---- R-009: list and search ------------------------------------------------------------


def test_list_clips_rows_have_ids_and_bin_path(pool):
    out = json.loads(mpt.cutmaster_list_clips(bin_path="Audio"))
    assert out["bin_path"] == "Master/Audio" and out["count"] == 2
    row = next(r for r in out["clips"] if r["unique_id"] == "c-wav")
    assert row["file_path"] == "/media/audio/A001.wav" and row["bin_path"] == "Master/Audio"


def test_search_returns_one_row_per_clip_including_same_names(pool):
    out = json.loads(mpt.cutmaster_search_clips("take"))
    assert out["total"] == 2 and not out["truncated"]
    assert {m["bin_path"] for m in out["matches"]} == {"Master/Footage/Day1", "Master/Audio"}
    assert {m["unique_id"] for m in out["matches"]} == {"c-take1", "c-take2"}


def test_search_over_the_limit_says_so(pool):
    day1 = pool.root.subs[0].subs[0]
    for i in range(60):
        day1.put(FClip(f"x{i}", f"shot{i}.mov"))
    out = json.loads(mpt.cutmaster_search_clips("shot"))
    assert out["total"] == 60 and out["truncated"] is True and len(out["matches"]) == 50
    out = json.loads(mpt.cutmaster_search_clips("shot", limit=5, bin_path="Day1"))
    assert len(out["matches"]) == 5 and out["matches"][0]["bin_path"] == "Master/Footage/Day1"
    assert "INVALID_ADDRESS" in err(mpt.cutmaster_search_clips, "x", limit=0)


def test_walk_reads_each_clip_once_per_call(pool):
    """search_clips builds the match list in one pool walk (no whole-pool dict per lookup)."""
    calls = []
    for c in all_clips(pool.root):
        orig = c.GetName

        def counting(orig=orig, c=c):
            calls.append(c.GetUniqueId())
            return orig()

        c.GetName = counting
    mpt.cutmaster_search_clips("zzz")
    assert len(calls) == 4


def test_export_row_count_reads_the_utf16_file_resolve_writes(pool, tmp_path, monkeypatch):
    def utf16(self, path, clips=None):
        with open(path, "wb") as fh:
            fh.write("Clip Name\r\nA001.mov\r\nA001.wav\r\n\r\n".encode("utf-16"))
        return True

    monkeypatch.setattr(type(pool), "ExportMetadata", utf16)
    result = json.loads(mpt.cutmaster_export_metadata(str(tmp_path / "u.csv"), all_clips=True))
    assert result["rows"] == 2


# ---- R-029: canonical forms first, deprecated forms only when the canonical one is absent ----


class OldClip(FClip):
    """A build whose ``SetMetadata`` only knows the two-argument form."""

    def SetMetadata(self, key, value):  # noqa: N802 - Resolve's spelling
        self.metadata[key] = value
        return True


def test_set_metadata_falls_back_to_the_two_argument_form(pool):
    old = OldClip("old", "old.mov", "/m/old.mov")
    pool.root.put(old)
    out = json.loads(mpt.cutmaster_set_clip_metadata(clip_id="old", key="Scene", value="9"))
    assert out["verified"] and old.metadata == {"Scene": "9"}


def test_import_falls_back_to_the_string_list_form(pool, tmp_path, monkeypatch):
    f = tmp_path / "a.mov"
    f.write_bytes(b"x")
    orig = type(pool).ImportMedia

    def strings_only(self, arg):
        if arg and isinstance(arg[0], dict):
            raise TypeError("expected list of str")
        return orig(self, arg)

    monkeypatch.setattr(type(pool), "ImportMedia", strings_only)
    out = json.loads(mpt.cutmaster_import_media([str(f)]))
    assert out["imported"] == 1 and pool.import_forms == [[str(f)]]
