"""L3 Phase 4: the XML pre-flight, the checked import, the conform lint and the pipeline
(L3-W-003, L3-W-004, L3-W-005).  The live checks (V3 on an imported EDL, FCPXML 1.10, V4 on an
exported timeline) are pending: Resolve is not available in this wave.
"""

import json
import os
import urllib.parse
from pathlib import Path

import pytest
from l3_fakes import Clip, Item, Tl, make_world, patch_boilerplate, raw

from cutmaster_ai.errors import InvalidAddress, ResolveError
from cutmaster_ai.tools import interchange as ic
from cutmaster_ai.utils import timeline_xml as tx
from cutmaster_ai.workflows import assembly as asm
from cutmaster_ai.workflows import conform as cf


def call(tool, *a, **k):
    return json.loads(raw(tool)(*a, **k))


def url(path) -> str:
    return "file://localhost" + urllib.parse.quote(str(path))


# --------------------------------------------------------------- xml fixtures


@pytest.fixture
def media(tmp_path):
    ok = tmp_path / "ok clip.mov"
    ok.write_bytes(b"x")
    other = tmp_path / "other.mov"
    other.write_bytes(b"x")
    return {"ok": ok, "other": other, "gone": tmp_path / "gone.mov"}


def xmeml(media, *, name="Premiere Seq", extra_file="") -> str:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE xmeml>
<xmeml version="4"><sequence id="s1"><name>{name}</name><media>
<video><track>
 <clipitem id="c1"><name>ok</name><start>0</start><end>50</end>
  <file id="f1"><name>ok clip.mov</name><pathurl>{url(media["ok"])}</pathurl>{extra_file}</file></clipitem>
 <clipitem id="c2"><name>gone</name><start>50</start><end>90</end>
  <file id="f2"><pathurl>{url(media["gone"])}</pathurl></file></clipitem>
 <clipitem id="c3"><name>bars</name><start>90</start><end>120</end>
  <file id="f3"><name>Bars</name></file></clipitem>
 <clipitem id="c4"><name>nested</name><start>120</start><end>150</end>
  <sequence id="s2"><name>Inner</name></sequence></clipitem>
 <clipitem id="c5"><name>ok again</name><start>150</start><end>170</end><file id="f1"/></clipitem>
 <clipitem id="c6"><name>no file</name><start>170</start><end>180</end></clipitem>
</track></video>
<audio><track><clipitem id="a1"><name>ok audio</name><file id="f1"/></clipitem></track></audio>
</media></sequence></xmeml>"""


def fcpxml(media, *, project="Proj") -> str:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<fcpxml version="1.10"><resources>
<asset id="r1" name="ok"><media-rep kind="original-media" src="{url(media["ok"])}"/></asset>
<asset id="r2" name="gone"><media-rep kind="original-media" src="{url(media["gone"])}"/></asset>
</resources><library><event name="E"><project name="{project}"><sequence><spine>
<asset-clip ref="r1" offset="0s" duration="10s" name="ok"/>
<asset-clip ref="r2" offset="10s" duration="5s" name="gone">
 <asset-clip ref="r2" lane="1" offset="10s" duration="2s" name="connected gone"/></asset-clip>
<asset-clip ref="r1" offset="15s" duration="5s" name="ok2"/>
</spine></sequence></project></event></library></fcpxml>"""


# --------------------------------------------------------------- utils/timeline_xml


class TestTimelineXml:
    def test_pathurl_to_disk(self):
        assert (
            tx.pathurl_to_disk("file://localhost/Users/someone/My%20Clip.mov")
            == "/Users/someone/My Clip.mov"
        )
        assert tx.pathurl_to_disk("file:///Users/someone/b.mov") == "/Users/someone/b.mov"
        assert tx.pathurl_to_disk("") is None and tx.pathurl_to_disk(None) is None

    def test_analyze_xmeml(self, tmp_path, media):
        f = tmp_path / "seq.xml"
        f.write_text(xmeml(media))
        r = tx.analyze_timeline_xml(str(f))
        assert r["format"] == "xmeml" and r["timeline_name"] == "Premiere Seq"
        assert r["clip_total"] == 7 and r["nested_sequences"] == 1
        assert r["missing_media_count"] == 1 and r["missing_media"][0]["path"] == str(media["gone"])
        assert [g["reason"] for g in r["generators"]] == ["no-pathurl", "no-file"]
        assert r["kept"] == 3 and r["needs_sanitize"] is True
        assert r["kept_paths"] == [os.path.normpath(str(media["ok"]))]
        assert r["blocking"] == []

    def test_a_clean_file_needs_nothing(self, tmp_path, media):
        f = tmp_path / "clean.xml"
        f.write_text(
            f"<xmeml><sequence><name>S</name><media><video><track><clipitem><name>a</name>"
            f"<file id='f'><pathurl>{url(media['ok'])}</pathurl></file></clipitem></track></video>"
            "</media></sequence></xmeml>"
        )
        assert tx.analyze_timeline_xml(str(f))["needs_sanitize"] is False

    def test_channelcount_is_reported_as_blocking_and_not_rewritten(self, tmp_path, media):
        f = tmp_path / "cc.xml"
        f.write_text(
            xmeml(
                media,
                extra_file="<media><audio><channelcount>2</channelcount></audio></media>",
            )
        )
        r = tx.analyze_timeline_xml(str(f))
        assert r["blocking"][0]["code"] == "AUDIO_CHANNELCOUNT"
        out = tx.sanitize_timeline_xml(str(f), str(tmp_path / "out"))
        assert "<channelcount>2</channelcount>" in Path(out["output_path"]).read_text()

    def test_sanitize_removes_only_the_offenders_renames_and_leaves_the_original(
        self, tmp_path, media
    ):
        f = tmp_path / "seq.xml"
        f.write_text(xmeml(media))
        before = f.read_bytes()
        r = tx.sanitize_timeline_xml(str(f), str(tmp_path / "out"), timeline_name="Draft 7")
        assert f.read_bytes() == before
        assert r["renamed_from"] == "Premiere Seq"
        assert {x["reason"] for x in r["removed_clipitems"]} == {
            "media-missing",
            "no-pathurl",
            "no-file",
        }
        text = Path(r["output_path"]).read_text()
        assert text.startswith('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>')
        assert "<name>Draft 7</name>" in text and "Premiere Seq" not in text
        for gone in ("c2", "c3", "c6"):
            assert f'id="{gone}"' not in text
        for kept in ("c1", "c4", "c5", "a1"):  # a nested sequence is not a generator
            assert f'id="{kept}"' in text
        again = tx.analyze_timeline_xml(r["output_path"])
        assert again["needs_sanitize"] is False and again["timeline_name"] == "Draft 7"

    def test_fcpxml_missing_media_becomes_a_gap_and_connected_items_go(self, tmp_path, media):
        f = tmp_path / "t.fcpxml"
        f.write_text(fcpxml(media))
        a = tx.analyze_timeline_xml(str(f))
        assert a["format"] == "fcpxml" and a["timeline_name"] == "Proj"
        assert a["missing_media_count"] == 2 and a["kept"] == 2
        r = tx.sanitize_timeline_xml(str(f), str(tmp_path / "out"), timeline_name="New")
        text = Path(r["output_path"]).read_text()
        assert r["output_path"].endswith(".sanitized.fcpxml")
        assert '<gap name="removed: gone" offset="10s" duration="5s"' in text
        assert "connected gone" not in text and 'name="New"' in text
        spine = text[text.index("<spine>") : text.index("</spine>")]
        assert spine.index('name="ok"') < spine.index("<gap") < spine.index('name="ok2"')

    def test_a_bundle_directory_reads_info_fcpxml(self, tmp_path, media):
        bundle = tmp_path / "t.fcpxmld"
        bundle.mkdir()
        (bundle / "Info.fcpxml").write_text(fcpxml(media))
        assert tx.analyze_timeline_xml(str(bundle))["format"] == "fcpxml"
        r = tx.sanitize_timeline_xml(str(bundle), str(tmp_path / "out"))
        assert os.path.basename(r["output_path"]) == "t.sanitized.fcpxml"
        empty = tmp_path / "e.fcpxmld"
        empty.mkdir()
        with pytest.raises(tx.TimelineXMLError, match="Info.fcpxml"):
            tx.analyze_timeline_xml(str(empty))

    @pytest.mark.parametrize(
        ("text", "match"),
        [
            ("<a><b></a>", "not well-formed"),
            ("<xmeml/>", "no <sequence>"),
            ("<other/>", "neither"),
        ],
    )
    def test_unreadable_files(self, tmp_path, text, match):
        f = tmp_path / "x.xml"
        f.write_text(text)
        with pytest.raises(tx.TimelineXMLError, match=match):
            tx.analyze_timeline_xml(str(f))


# --------------------------------------------------------------- the checked import


@pytest.fixture
def world(monkeypatch, tmp_path):
    w = make_world(timelines=[Tl("a", "A")], clips=[Clip("c1", "a.mov", "/m/a.mov")])
    for mod in (ic, cf, asm):
        patch_boilerplate(monkeypatch, mod, w)
    return w


def imported_timeline(media, uid="imp", name="Draft 7"):
    tl = Tl(uid, name)
    tl.tracks["video"][0].items = [
        Item("1", "ok", pool=Clip("p1", "ok clip.mov", str(media["ok"]))),
    ]
    return tl


def spy_import(world, tl):
    """Make the fake import record the text of the file it was handed (the copy is deleted after)."""
    pool = world[2]
    pool.import_return = tl
    seen = {}
    orig = pool.ImportTimelineFromFile

    def wrapper(path, opts=None):
        seen["path"] = path
        seen["text"] = Path(path).read_text()
        seen["opts"] = opts
        return orig(path, opts)

    pool.ImportTimelineFromFile = wrapper
    return seen


class TestImportChecked:
    def test_imports_a_sanitised_copy_under_the_requested_name(self, world, tmp_path, media):
        src = tmp_path / "seq.xml"
        src.write_text(xmeml(media))
        seen = spy_import(world, imported_timeline(media))
        r = ic.import_timeline_checked(str(src), timeline_name="Draft 7")
        assert "<name>Draft 7</name>" in seen["text"] and 'id="c2"' not in seen["text"]
        assert seen["path"] != str(src) and not os.path.exists(
            seen["path"]
        )  # the copy is cleaned up
        assert seen["opts"]["timelineName"] == "Draft 7"
        assert r["sanitized"] is True and r["format"] == "xmeml"
        assert {x["reason"] for x in r["removed_clipitems"]} == {
            "media-missing",
            "no-pathurl",
            "no-file",
        }
        assert r["path_check"] == {
            "expected": 1,
            "linked": 1,
            "missing_expected": [],
            "unexpected": [],
            "verified": True,
        }
        assert world[1].current.GetUniqueId() == "a"  # the caller's timeline is restored

    def test_a_file_that_linked_the_wrong_media_is_reported(self, world, tmp_path, media):
        src = tmp_path / "seq.xml"
        src.write_text(xmeml(media))
        tl = Tl("imp", "Draft 7")
        tl.tracks["video"][0].items = [
            Item("1", "x", pool=Clip("p1", "other.mov", str(media["other"]))),
        ]
        spy_import(world, tl)
        r = ic.import_timeline_checked(str(src), timeline_name="Draft 7")
        assert r["path_check"]["verified"] is False
        assert r["path_check"]["missing_expected"] == [os.path.realpath(media["ok"])]
        assert r["path_check"]["unexpected"] == [os.path.realpath(media["other"])]
        assert any("not linked" in w for w in r["warnings"])

    def test_the_name_inside_the_file_is_checked_against_the_project(self, world, tmp_path, media):
        src = tmp_path / "seq.xml"
        src.write_text(xmeml(media, name="A"))  # "A" is the existing timeline
        with pytest.raises(InvalidAddress, match="already exists"):
            ic.import_timeline_checked(str(src))
        with pytest.raises(InvalidAddress, match="already exists"):
            ic.import_timeline_checked(str(src), timeline_name="A")
        assert world[2].import_calls == []

    def test_a_blocking_finding_refuses_unless_allowed(self, world, tmp_path, media):
        src = tmp_path / "cc.xml"
        src.write_text(
            xmeml(media, extra_file="<media><audio><channelcount>2</channelcount></audio></media>")
        )
        with pytest.raises(InvalidAddress, match="channelcount") as e:
            ic.import_timeline_checked(str(src), timeline_name="X")
        assert e.value.code == "XML_BLOCKING" and world[2].import_calls == []
        spy_import(world, imported_timeline(media, name="X"))
        r = ic.import_timeline_checked(str(src), timeline_name="X", allow_blocking=True)
        assert any("allow_blocking" in w for w in r["warnings"])

    def test_prproj_and_untitled_projects_are_refused(self, world, tmp_path):
        p = tmp_path / "x.prproj"
        p.write_text("x")
        with pytest.raises(InvalidAddress, match="Premiere"):
            ic.import_timeline_checked(str(p))
        world[1].name = "Untitled Project"
        x = tmp_path / "x.xml"
        x.write_text("<xmeml/>")
        with pytest.raises(ResolveError) as e:
            ic.import_timeline_checked(str(x))
        assert e.value.code == "UNTITLED_PROJECT"

    def test_an_unreadable_xml_is_refused_strictly_and_passed_on_leniently(self, world, tmp_path):
        x = tmp_path / "x.xml"
        x.write_text("<xmeml/>")
        with pytest.raises(InvalidAddress) as e:
            ic.import_timeline_checked(str(x))
        assert e.value.code == "XML_UNREADABLE"
        r = ic.import_timeline_checked(str(x), strict=False)
        assert r["timeline"] == "Imported" and "pre-flight skipped" in r["warnings"][0]

    def test_other_formats_go_straight_to_the_shared_helper(self, world, tmp_path):
        edl = tmp_path / "x.edl"
        edl.write_text("TITLE: x")
        r = ic.import_timeline_checked(str(edl))
        assert r["format"] == "edl" and r["sanitized"] is False
        assert world[2].import_calls[0][0] == str(edl)

    def test_sanitize_false_imports_the_original_and_warns(self, world, tmp_path, media):
        src = tmp_path / "seq.xml"
        src.write_text(xmeml(media))
        seen = spy_import(world, imported_timeline(media, name="Premiere Seq"))
        r = ic.import_timeline_checked(str(src), sanitize=False)
        assert seen["path"] == str(src) and r["sanitized"] is False
        assert any("usually returns nothing" in w for w in r["warnings"])

    def test_a_bundle_is_imported_through_the_info_file(self, world, tmp_path, media):
        bundle = tmp_path / "t.fcpxmld"
        bundle.mkdir()
        (bundle / "Info.fcpxml").write_text(fcpxml(media))
        seen = spy_import(world, imported_timeline(media, name="Proj"))
        r = ic.import_timeline_checked(str(bundle), sanitize=False)
        assert seen["path"].endswith("Info.fcpxml") and r["format"] == "fcpxml"

    def test_the_tool_returns_json(self, world, tmp_path, media):
        src = tmp_path / "seq.xml"
        src.write_text(xmeml(media))
        spy_import(world, imported_timeline(media))
        out = call(ic.cutmaster_import_timeline_checked, str(src), timeline_name="Draft 7")
        assert out["timeline"] == "Draft 7" and out["path_check"]["verified"]


# --------------------------------------------------------------- the lint


def clip(i, track=1, start=0, end=100, **kw):
    row = {
        "track_type": "video",
        "track_index": track,
        "item_id": f"i{i}",
        "name": f"clip{i}",
        "kind": "clip",
        "enabled": True,
        "start": start,
        "end": end,
        "start_relative": start,
        "end_relative": end,
        "left_offset": 10,
        "source_start_timecode": f"01:0{i}:00:00",
        "clip_fps": 24.0,
        "media_path": f"/m/{i}.mov",
        "media_state": "online",
        "reel_name": f"R{i}",
        "opacity": 100.0,
        "effects": [],
    }
    row.update(kw)
    return row


def snapshot(*items, fps=24.0, start=0):
    tracks = {
        (r["track_type"], r["track_index"]) for r in items if r["track_type"] in ("video", "audio")
    }
    return {
        "timeline_name": "T",
        "timeline_fps": fps,
        "start_frame": start,
        "tracks": [
            {"track_type": k, "index": i, "enabled": True, "locked": False}
            for k, i in sorted(tracks)
        ],
        "items": list(items),
    }


def codes(result):
    return {f["code"] for f in result["findings"]}


class TestLint:
    def test_a_clean_timeline_is_clean_only_when_every_rule_ran(self):
        r = cf.lint_timeline(snapshot(clip(1, 1, 0, 100), clip(2, 1, 100, 200)))
        assert r["findings"] == [] and r["not_checked"] == [] and r["clean"] is True

    def test_frame_rate_mismatch_is_a_blocker(self):
        r = cf.lint_timeline(snapshot(clip(1, clip_fps=23.976)))
        f = next(x for x in r["findings"] if x["code"] == "FPS_MISMATCH")
        assert f["severity"] == "blocker" and r["counts"]["blocker"] == 1
        assert not cf.lint_timeline(snapshot(clip(1, clip_fps=24.005)))["findings"]  # epsilon

    @pytest.mark.parametrize("state", ["missing", "foreign_os_path", "unlinked", "unreadable"])
    def test_offline_media(self, state):
        r = cf.lint_timeline(snapshot(clip(1, media_state=state)))
        assert "OFFLINE_MEDIA" in codes(r)

    def test_generators_and_transitions_are_never_offline_clips(self):
        gen = clip(2, kind="generator", media_path=None, media_state=None, left_offset=None)
        tr = clip(3, kind="transition", media_path=None, media_state=None)
        r = cf.lint_timeline(snapshot(clip(1), gen, tr))
        assert "OFFLINE_MEDIA" not in codes(r)

    def test_one_reel_and_timecode_on_two_files_is_a_blocker(self):
        a = clip(1, reel_name="A001", source_start_timecode="01:00:00:00")
        b = clip(2, track=2, reel_name="A001", source_start_timecode="01:00:00:00")
        r = cf.lint_timeline(snapshot(a, b))
        f = next(x for x in r["findings"] if x["code"] == "DUPLICATE_SOURCE_TC")
        assert f["severity"] == "blocker" and f["items"][0]["files"] == ["/m/1.mov", "/m/2.mov"]
        same_file = clip(
            2, track=2, reel_name="A001", source_start_timecode="01:00:00:00", media_path="/m/1.mov"
        )
        assert "DUPLICATE_SOURCE_TC" not in codes(cf.lint_timeline(snapshot(a, same_file)))

    def test_reel_names(self):
        r = cf.lint_timeline(
            snapshot(clip(1, reel_name=None), clip(2, start=100, end=200, reel_name="LONGREELNAME"))
        )
        assert {"MISSING_REEL_NAME", "REEL_NAME_TOO_LONG"} <= codes(r)

    def test_many_video_tracks_and_a_buried_item(self):
        rows = [clip(i, track=i, start=0, end=100) for i in range(1, 5)]
        r = cf.lint_timeline(snapshot(*rows))
        assert "MANY_VIDEO_TRACKS" in codes(r)
        buried = [x for x in r["findings"] if x["code"] == "BURIED_ITEM"][0]
        assert {i["track_index"] for i in buried["items"]} == {1, 2, 3}

    def test_a_transparent_or_disabled_layer_above_does_not_bury(self):
        low = clip(1, track=1)
        assert "BURIED_ITEM" not in codes(
            cf.lint_timeline(snapshot(low, clip(2, track=2, opacity=50.0)))
        )
        assert "BURIED_ITEM" not in codes(
            cf.lint_timeline(snapshot(low, clip(2, track=2, enabled=False)))
        )
        assert "BURIED_ITEM" not in codes(
            cf.lint_timeline(snapshot(low, clip(2, track=2, start=10, end=90)))
        )

    def test_video_gaps_include_the_lead_gap_and_union_the_tracks(self):
        snap = snapshot(
            clip(1, 1, 30, 100),  # 0-30 is the lead gap
            clip(2, 2, 100, 150),  # V2 covers the span V1 leaves after 100
            clip(3, 1, 160, 200),  # 150-160 is open on every track
            start=0,
        )
        r = cf.lint_timeline(snap)
        gaps = next(x for x in r["findings"] if x["code"] == "VIDEO_GAP")["items"]
        assert gaps == [
            {"start": 0, "end": 30, "frames": 30, "lead": True},
            {"start": 150, "end": 160, "frames": 10, "lead": False},
        ]

    def test_a_gap_is_measured_from_the_timeline_start_frame(self):
        snap = snapshot(clip(1, 1, 86400, 86500), clip(2, 1, 86500, 86600), start=86400)
        assert "VIDEO_GAP" not in codes(cf.lint_timeline(snap))
        snap = snapshot(clip(1, 1, 86410, 86500), start=86400)
        assert cf.lint_timeline(snap)["findings"][0]["items"][0]["frames"] == 10

    def test_a_disabled_track_does_not_fill_a_gap(self):
        snap = snapshot(clip(1, 1, 0, 50), clip(2, 2, 50, 100), clip(3, 1, 100, 150))
        assert "VIDEO_GAP" not in codes(cf.lint_timeline(snap))
        snap["tracks"][1]["enabled"] = False
        gap = next(f for f in cf.lint_timeline(snap)["findings"] if f["code"] == "VIDEO_GAP")
        assert gap["items"][0]["frames"] == 50

    def test_same_track_overlap(self):
        r = cf.lint_timeline(snapshot(clip(1, 1, 0, 100), clip(2, 1, 90, 200)))
        assert "TRACK_OVERLAP" in codes(r)

    def test_fragile_effects(self):
        r = cf.lint_timeline(snapshot(clip(1, effects=["Lumetri Color", "Blur"])))
        f = next(x for x in r["findings"] if x["code"] == "FRAGILE_EFFECT")
        assert f["items"] == [{"item": "clip1", "item_id": "i1", "effect": "Lumetri Color"}]

    def test_head_handle_and_duplicate_usage_are_info(self):
        r = cf.lint_timeline(
            snapshot(
                clip(1, 1, 0, 100, left_offset=0),
                clip(2, 2, 0, 50, left_offset=20, media_path="/m/1.mov"),
            )
        )
        assert {"NO_HEAD_HANDLE", "DUPLICATE_USAGE"} <= codes(r)
        assert all(
            f["severity"] == "info"
            for f in r["findings"]
            if f["code"] in ("NO_HEAD_HANDLE", "DUPLICATE_USAGE")
        )

    def test_adjacent_pulls_from_one_file_are_not_reuse(self):
        r = cf.lint_timeline(
            snapshot(
                clip(1, 1, 0, 50, left_offset=10, media_path="/m/1.mov"),
                clip(2, 1, 50, 100, left_offset=60, media_path="/m/1.mov", reel_name="R9"),
            )
        )
        assert "DUPLICATE_USAGE" not in codes(r)

    def test_findings_are_sorted_blocker_first(self):
        r = cf.lint_timeline(
            snapshot(clip(1, media_state="missing", left_offset=0), clip(2, start=150, end=200))
        )
        sev = [f["severity"] for f in r["findings"]]
        assert sev == sorted(sev, key={"blocker": 0, "warning": 1, "info": 2}.get)

    def test_a_rule_without_its_data_is_listed_never_passed(self):
        rows = [clip(1, reel_name=None, source_start_timecode=None, effects=None, opacity=None)]
        r = cf.lint_timeline(snapshot(*rows))
        names = {n["rule"] for n in r["not_checked"]}
        assert {
            "duplicate source timecode",
            "fragile effects",
            "stacked and buried layers",
        } <= names
        assert r["clean"] is False

    def test_no_timeline_rate_means_the_rate_rule_did_not_run(self):
        r = cf.lint_timeline(snapshot(clip(1, clip_fps=30.0), fps=None))
        assert "FPS_MISMATCH" not in codes(r)
        assert {
            "rule": "frame-rate mismatch",
            "reason": "no timeline frame rate in the snapshot",
        } in r["not_checked"]

    def test_an_empty_snapshot_checked_nothing(self):
        r = cf.lint_timeline(snapshot())
        assert r["clean"] is False and r["not_checked"][0]["rule"] == "every rule"

    def test_the_tool_lints_a_stored_snapshot_without_resolve(self):
        snap = snapshot(clip(1, media_state="missing"))
        out = call(cf.cutmaster_conform_lint, snapshot=json.dumps(snap))
        assert "OFFLINE_MEDIA" in {f["code"] for f in out["findings"]}
        with pytest.raises(InvalidAddress):
            raw(cf.cutmaster_conform_lint)(snapshot="{}")
        with pytest.raises(InvalidAddress):
            raw(cf.cutmaster_conform_lint)(snapshot="nope")

    def test_the_tool_lints_a_live_timeline(self, world, tmp_path):
        ok = tmp_path / "ok.mov"
        ok.write_bytes(b"x")
        tl = world[1].current
        tl.tracks["video"][0].items = [
            Item("1", "ok", 0, 24, pool=Clip("p1", "ok.mov", str(ok))),
            Item("2", "gone", 24, 48, pool=Clip("p2", "gone.mov", "/nope/gone.mov")),
        ]
        out = call(cf.cutmaster_conform_lint)
        offline = next(f for f in out["findings"] if f["code"] == "OFFLINE_MEDIA")
        assert [i["path"] for i in offline["items"]] == ["/nope/gone.mov"]
        # the plain fake clips carry no reel, no start timecode: those rules say so
        assert "duplicate source timecode" in {n["rule"] for n in out["not_checked"]}


# --------------------------------------------------------------- the pipeline


class TestConformPipeline:
    def test_an_xml_conform_removes_lints_and_restores(self, world, tmp_path, media):
        src = tmp_path / "seq.xml"
        src.write_text(xmeml(media))
        tl = imported_timeline(media, name="Premiere Seq")
        tl.tracks["video"][0].items.append(
            Item("2", "gone", pool=Clip("p2", "gone.mov", str(media["gone"])))
        )
        spy_import(world, tl)
        r = call(cf.cutmaster_conform_timeline, str(src), sanitize_xml=True)
        assert (r["total_clips"], r["online"], r["missing"]) == (2, 1, 1)
        assert r["format"] == "xmeml" and len(r["removed_clipitems"]) == 3
        assert r["path_check"]["verified"] is True
        assert "OFFLINE_MEDIA" in {f["code"] for f in r["lint"]["findings"]}
        assert r["not_checked"] == r["lint"]["not_checked"] and r["not_checked"]
        assert world[1].current.GetUniqueId() == "a"

    def test_lint_and_sanitise_can_be_switched_off(self, world, tmp_path, media):
        src = tmp_path / "seq.xml"
        src.write_text(xmeml(media))
        seen = spy_import(world, imported_timeline(media, name="Premiere Seq"))
        r = call(cf.cutmaster_conform_timeline, str(src), sanitize_xml=False, lint=False)
        assert "lint" not in r and r["removed_clipitems"] == []
        assert seen["path"] == str(src)

    def test_other_formats_keep_their_old_behaviour_and_gain_a_lint(self, world, tmp_path):
        edl = tmp_path / "x.edl"
        edl.write_text("TITLE: x")
        r = call(cf.cutmaster_conform_timeline, str(edl))
        assert r["imported_timelines"] == ["Imported"] and r["format"] == "edl"
        assert r["lint"]["item_count"] == 1
        assert "removed_clipitems" in r and r["removed_clipitems"] == []

    def test_a_blocking_xml_is_refused_before_the_import(self, world, tmp_path, media):
        src = tmp_path / "cc.xml"
        src.write_text(
            xmeml(media, extra_file="<media><audio><channelcount>2</channelcount></audio></media>")
        )
        with pytest.raises(InvalidAddress, match="channelcount"):
            raw(cf.cutmaster_conform_timeline)(str(src))
        r = None
        spy_import(world, imported_timeline(media, name="Premiere Seq"))
        r = call(cf.cutmaster_conform_timeline, str(src), allow_blocking=True)
        assert r["total_clips"] == 1
