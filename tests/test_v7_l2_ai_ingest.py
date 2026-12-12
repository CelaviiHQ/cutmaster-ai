"""L2 repairs in native_transcription, clip_ai, workflows/ingest and workflows/multicam (V1, fakes)."""

from __future__ import annotations

import json

import _l2_fakes
import pytest
from _l2_fakes import all_clips, sample_pool
from fastmcp.exceptions import ToolError
from resolve_fakes import FakeItem, FakeTimeline

from cutmaster_ai.tools import clip_ai
from cutmaster_ai.tools import media_pool as mpt
from cutmaster_ai.tools import native_transcription as nt
from cutmaster_ai.workflows import ingest, multicam


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("CUTMASTER_MCP_ERRORS", "1")
    monkeypatch.setattr(mpt, "STATUS_POLL_SECONDS", 0.01)
    monkeypatch.setattr(mpt, "STATUS_GRACE_SECONDS", 0.05)


def err(fn, *a, **k) -> str:
    with pytest.raises(ToolError) as exc:
        fn(*a, **k)
    return str(exc.value)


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


# ---- native_transcription (R-012, R-013) ---------------------------------------------------


@pytest.fixture
def tx(monkeypatch):
    """Sample pool with transcription wired through a scripted status getter."""
    pool, root, footage, day1, audio = sample_pool()
    holder = {}

    def setup(readings, getter="GetTranscribeAudioStatus", finish=True):
        project = StatusProject(getter, readings) if readings is not None else object()
        holder["project"] = project
        monkeypatch.setattr(nt, "_boilerplate", lambda: (object(), project, pool))
        if finish:
            for c in all_clips(root):
                orig = c.TranscribeAudio

                def run(*args, c=c, orig=orig):
                    orig(*args)
                    c.props["Transcription Status"] = "Transcribed"
                    c.transcript = {"segments": [{"text": "hi"}]}
                    return True

                c.TranscribeAudio = run
        return project

    monkeypatch.setattr(nt, "_require_studio", lambda feature: None)
    monkeypatch.setattr(nt, "build_at_least", lambda floor: True)
    holder["pool"], holder["root"] = pool, root
    holder["setup"] = setup
    return holder


def test_transcribe_waits_for_complete_and_checks_the_clip(tx):
    tx["setup"](
        [
            {"JobStatus": "Inactive"},
            {"JobStatus": "Initializing"},
            {"JobStatus": "Analyzing", "CompletionPercentage": 40, "TotalClips": 1},
            {"JobStatus": "Complete", "CompletionPercentage": 100},
        ]
    )
    out = json.loads(nt.cutmaster_transcribe_clip(clip_id="c-mov"))
    assert out["done"] is True and out["state"] == "complete" and out["clips_done"] == 1
    assert out["clips_in_scope"] == 1 and out["status"]["JobStatus"] == "Complete"
    assert out["verified"] is True and out["unfinished_clips"] == []


def test_wait_zero_returns_right_after_the_start(tx):
    tx["setup"]([{"JobStatus": "Inactive"}, {"JobStatus": "Initializing"}], finish=False)
    out = json.loads(nt.cutmaster_transcribe_clip(clip_id="c-mov", wait_seconds=0))
    assert out["done"] is False and out["state"] == "running"


def test_wait_runs_out_is_not_a_failure(tx):
    tx["setup"]([{"JobStatus": "Inactive"}, {"JobStatus": "Analyzing", "CompletionPercentage": 5}])
    out = json.loads(nt.cutmaster_transcribe_clip(clip_id="c-mov", wait_seconds=0.15))
    assert out["done"] is False and out["status"]["JobStatus"] == "Analyzing"


def test_cancelled_is_an_error(tx):
    tx["setup"]([{"JobStatus": "Inactive"}, {"JobStatus": "Cancelled"}], finish=False)
    assert "WRITE_NOT_APPLIED" in err(nt.cutmaster_transcribe_clip, clip_id="c-mov")


def test_error_key_is_an_error(tx):
    tx["setup"](
        [{"JobStatus": "Inactive"}, {"JobStatus": "Analyzing", "Error": "no model"}], finish=False
    )
    assert "no model" in err(nt.cutmaster_transcribe_clip, clip_id="c-mov")


def test_a_second_job_is_refused_while_one_runs(tx):
    tx["setup"]([{"JobStatus": "Analyzing", "CurrentClipIndex": 2, "TotalClips": 9}])
    clip = [c for c in all_clips(tx["root"]) if c.GetUniqueId() == "c-mov"][0]
    text = err(nt.cutmaster_transcribe_clip, clip_id="c-mov")
    assert text.startswith("RESOLVE_BUSY") and "Analyzing" in text
    assert clip.calls == []


def test_inactive_for_the_whole_grace_falls_back_to_the_clip_check(tx):
    tx["setup"]([{"JobStatus": "Inactive"}], finish=False)
    out = json.loads(nt.cutmaster_transcribe_clip(clip_id="c-mov", wait_seconds=5))
    assert out["state"] == "not-started" and out["done"] is False and out["clips_done"] == 0


def test_resolve_error_string_is_a_failure_carrying_its_text(tx):
    tx["setup"]([{"JobStatus": "Inactive"}], finish=False)
    clip = [c for c in all_clips(tx["root"]) if c.GetUniqueId() == "c-mov"][0]
    clip.TranscribeAudio = lambda *a: "Extras package missing: Transcription"
    text = err(nt.cutmaster_transcribe_clip, clip_id="c-mov")
    assert "WRITE_NOT_APPLIED" in text and "Extras package missing" in text


def test_below_21_1_1_the_call_blocks_and_the_clip_check_decides(tx):
    tx["setup"](None)
    out = json.loads(nt.cutmaster_transcribe_clip(clip_id="c-mov"))
    assert out["state"] == "blocking-build" and out["done"] is True and out["clips_done"] == 1


def test_arguments_are_sent_only_when_supplied(tx):
    tx["setup"]([{"JobStatus": "Inactive"}, {"JobStatus": "Complete"}])
    clip = [c for c in all_clips(tx["root"]) if c.GetUniqueId() == "c-mov"][0]
    seen = []
    clip.TranscribeAudio = lambda *a: seen.append(a) or True
    nt.cutmaster_transcribe_clip(clip_id="c-mov", wait_seconds=0)
    nt.cutmaster_transcribe_clip(clip_id="c-mov", use_speaker_detection=True, wait_seconds=0)
    nt.cutmaster_transcribe_clip(clip_id="c-mov", transcribe_as_nested_clip=True, wait_seconds=0)
    nt.cutmaster_transcribe_clip(
        clip_id="c-mov", use_speaker_detection=False, transcribe_as_nested_clip=True, wait_seconds=0
    )
    assert seen == [(), (True,), (None, True), (False, True)]


def test_argument_below_its_floor_says_which_build_it_needs(tx, monkeypatch):
    tx["setup"]([{"JobStatus": "Inactive"}])
    monkeypatch.setattr(nt, "build_at_least", lambda floor: floor != "21.1")
    monkeypatch.setattr(nt, "resolve_build", lambda: type("B", (), {"version": "21.0.4"})())
    text = err(nt.cutmaster_transcribe_clip, clip_id="c-mov", transcribe_as_nested_clip=True)
    assert text.startswith("VERSION_TOO_OLD") and "21.1" in text
    nt.cutmaster_transcribe_clip(clip_id="c-mov", use_speaker_detection=True, wait_seconds=0)


def test_no_language_argument_exists():
    import inspect

    for fn in (nt.cutmaster_transcribe_clip, nt.cutmaster_transcribe_folder):
        assert "language" not in inspect.signature(fn).parameters


def test_missing_reference_and_ambiguity(tx):
    tx["setup"]([{"JobStatus": "Inactive"}])
    assert "INVALID_ADDRESS" in err(nt.cutmaster_transcribe_clip, "")
    assert "AMBIGUOUS_ADDRESS" in err(nt.cutmaster_transcribe_clip, "take.mov")
    assert "ADDRESS_NOT_FOUND" in err(nt.cutmaster_clear_clip_transcription, clip_id="ghost")


def test_folder_scope_reports_clips_in_scope(tx):
    tx["setup"]([{"JobStatus": "Inactive"}, {"JobStatus": "Complete"}], finish=False)
    out = json.loads(nt.cutmaster_transcribe_folder(folder_id="f-audio"))
    assert out["clips_in_scope"] == 2 and out["clips_done"] == 0
    assert out["verified"] is False and sorted(out["unfinished_clips"]) == ["A001.wav", "take.mov"]
    out = json.loads(nt.cutmaster_transcribe_folder(""))
    assert out["clips_in_scope"] == 4  # the whole pool, said out loud
    assert "ADDRESS_NOT_FOUND" in err(nt.cutmaster_transcribe_folder, "Ghost")


def test_folder_call_passes_both_transcribe_arguments(tx):
    tx["setup"]([{"JobStatus": "Inactive"}, {"JobStatus": "Complete"}], finish=False)
    nt.cutmaster_transcribe_folder(
        folder_id="f-audio", use_speaker_detection=True, transcribe_as_nested_clip=False
    )
    assert tx["root"].subs[1].calls == [("TranscribeAudio", (True, False))]


def test_clear_transcription_reads_the_status_back(tx):
    tx["setup"](None, finish=False)
    clip = [c for c in all_clips(tx["root"]) if c.GetUniqueId() == "c-mov"][0]
    clip.props["Transcription Status"] = "Transcribed"
    out = json.loads(nt.cutmaster_clear_clip_transcription(clip_id="c-mov"))
    assert out["cleared"] and out["verified"] and clip.calls == [("ClearTranscription", ())]
    nt.cutmaster_clear_clip_transcription(clip_id="c-mov", clear_nested_clip_transcription=True)
    assert clip.calls[-1] == ("ClearTranscription", (True,))


# ---- clip_ai (R-016, R-017, R-018, R-028) -------------------------------------------------


class AIItem(FakeItem):
    def __init__(self, *a, mask=True, **k):
        super().__init__(*a, **k)
        self.mask = mask
        self.props = {"Pan": 0.0}
        self.calls = []

    def CreateMagicMask(self, mode):
        self.calls.append(("CreateMagicMask", mode))
        return self.mask

    def RegenerateMagicMask(self):
        return self.mask

    def Stabilize(self):
        return self.mask

    def SmartReframe(self):
        self.calls.append(("SmartReframe",))
        self.props["Pan"] = 12.0
        return True

    def GetProperties(self):
        return dict(self.props)


class FakeResolveUI:
    def __init__(self):
        self.page = "edit"
        self.opened = []

    def GetCurrentPage(self):
        return self.page

    def OpenPage(self, page):
        self.opened.append(page)
        self.page = page
        return True


class AIProject:
    def __init__(self, tl, reframe_readings=None):
        self.tl = tl
        if reframe_readings is not None:
            self.status = StatusProject("GetSmartReframeStatus", reframe_readings)
            self.GetSmartReframeStatus = self.status.GetSmartReframeStatus

    def GetCurrentTimeline(self):
        return self.tl


@pytest.fixture
def ai(monkeypatch):
    clip_a = AIItem("a", "A", 0, 100)
    transition = AIItem("t", "", 90, 110, pool=False, typ="transition")
    clip_b = AIItem("b", "B", 100, 200)
    title = AIItem("g", "Title", 200, 260, pool=False, typ="generator")
    tl = FakeTimeline(tracks={"video": [[clip_a, transition, clip_b, title]], "audio": [[]]})
    resolve = FakeResolveUI()
    holder = {"items": (clip_a, transition, clip_b, title), "resolve": resolve}

    def setup(reframe_readings=None):
        project = AIProject(tl, reframe_readings)
        monkeypatch.setattr(clip_ai, "_boilerplate", lambda: (resolve, project, object()))
        return project

    monkeypatch.setattr(clip_ai, "_require_studio", lambda feature: None)
    holder["setup"] = setup
    return holder


@pytest.mark.parametrize(
    "spelling,code",
    [
        ("F", "F"),
        ("f", "F"),
        ("forward", "F"),
        ("B", "B"),
        ("backward", "B"),
        ("BI", "BI"),
        ("bi", "BI"),
        ("bidirectional", "BI"),
        ("bidir", "BI"),
        (" Forward ", "F"),
    ],
)
def test_every_magic_mask_spelling_reaches_resolve_as_a_code(ai, spelling, code):
    ai["setup"]()
    clip_a = ai["items"][0]
    clip_ai.cutmaster_create_magic_mask(item_index=1, mode=spelling)
    assert clip_a.calls == [("CreateMagicMask", code)]


def test_magic_mask_false_is_the_operator_message_not_an_error(ai):
    ai["setup"]()
    ai["items"][0].mask = False
    out = json.loads(clip_ai.cutmaster_create_magic_mask(item_index=1))
    assert out["created"] is False and out["needs_operator"] is True
    assert any("Magic Mask palette" in s for s in out["steps"])
    assert "Unable to load project" in out["message"]


def test_magic_mask_resolve_text_is_passed_on(ai):
    ai["setup"]()
    ai["items"][0].mask = "Requires the Magic Mask Extras pack"
    out = json.loads(clip_ai.cutmaster_create_magic_mask(item_index=1))
    assert out["created"] is False and "Extras pack" in out["resolve_said"]


def test_item_index_at_a_transition_is_refused_with_the_reason(ai):
    ai["setup"]()
    text = err(clip_ai.cutmaster_create_magic_mask, item_index=2)
    assert "INVALID_ADDRESS" in text and "transition" in text and "not a clip" in text
    assert ai["items"][1].calls == []


def test_generator_by_id_is_refused_and_clip_by_id_works(ai):
    ai["setup"]()
    assert "generator" in err(clip_ai.cutmaster_stabilize, timeline_item_id="g")
    out = json.loads(clip_ai.cutmaster_stabilize(timeline_item_id="b"))
    assert out["stabilized"] and out["timeline_item_id"] == "b"
    assert "ADDRESS_NOT_FOUND" in err(clip_ai.cutmaster_stabilize, timeline_item_id="ghost")
    assert "ADDRESS_NOT_FOUND" in err(clip_ai.cutmaster_stabilize, item_index=9)


def test_stabilize_false_is_an_error_and_the_page_is_restored(ai):
    ai["setup"]()
    ai["items"][0].mask = False
    assert "WRITE_NOT_APPLIED" in err(clip_ai.cutmaster_stabilize, item_index=1)
    assert ai["resolve"].page == "edit"


def test_regenerate_without_a_mask_says_what_to_do(ai):
    ai["setup"]()
    ai["items"][0].mask = False
    out = json.loads(clip_ai.cutmaster_regenerate_magic_mask(item_index=1))
    assert out["needs_operator"] is True


def test_smart_reframe_polls_to_complete_and_reports_changed_properties(ai):
    ai["setup"](
        [
            {"JobStatus": "Inactive"},
            {"JobStatus": "Analyzing", "CompletionPercentage": 30, "AnalysisSpeed": 2},
            {"JobStatus": "Complete", "CompletionPercentage": 100},
        ]
    )
    out = json.loads(clip_ai.cutmaster_smart_reframe(timeline_item_id="a"))
    assert out["done"] is True and out["state"] == "complete"
    assert out["changed_properties"] == {"Pan": {"before": 0.0, "after": 12.0}}


def test_smart_reframe_busy_failed_and_timeout(ai):
    ai["setup"]([{"JobStatus": "Analyzing"}])
    assert err(clip_ai.cutmaster_smart_reframe, item_index=1).startswith("RESOLVE_BUSY")
    ai["setup"]([{"JobStatus": "Inactive"}, {"JobStatus": "Failed"}])
    assert "WRITE_NOT_APPLIED" in err(clip_ai.cutmaster_smart_reframe, item_index=1)
    ai["setup"]([{"JobStatus": "Inactive"}, {"JobStatus": "Initializing"}])
    out = json.loads(clip_ai.cutmaster_smart_reframe(item_index=1, wait_seconds=0.1))
    assert out["done"] is False and out["status"]["JobStatus"] == "Initializing"


def test_smart_reframe_below_21_1_1_blocks_and_is_final(ai):
    ai["setup"](None)
    out = json.loads(clip_ai.cutmaster_smart_reframe(item_index=1))
    assert out["state"] == "blocking-build" and out["done"] is True


# ---- workflows/ingest (R-020, R-021) -------------------------------------------------------


@pytest.fixture
def ing(monkeypatch, tmp_path):
    pool, root, footage, day1, audio = sample_pool()
    monkeypatch.setattr(ingest, "_boilerplate", lambda: (object(), object(), pool))
    src = tmp_path / "shoot"
    src.mkdir()
    for name in ("a.mov", "b.wav", "c.png", "notes.txt"):
        (src / name).write_bytes(b"x")
    return pool, root, src


def test_ingest_media_reports_counts_items_and_restores_the_bin(ing):
    pool, root, src = ing
    out = json.loads(ingest.cutmaster_ingest_media(str(src), target_bin="Footage/Day1"))
    assert out["scanned"] == 3 and out["imported"] == 3 and out["missing"] == []
    assert {i["name"] for i in out["items"]} == {"a.mov", "b.wav", "c.png"}
    assert out["target_bin"] == "Master/Footage/Day1"
    assert pool.current is root
    assert pool.import_forms == [[{"FilePath": str(src / n)} for n in ("a.mov", "b.wav", "c.png")]]


def test_ingest_media_filter_applies_to_a_single_file(ing):
    pool, root, src = ing
    assert "INVALID_ADDRESS" in err(ingest.cutmaster_ingest_media, str(src / "notes.txt"))
    assert "INVALID_ADDRESS" in err(
        ingest.cutmaster_ingest_media, str(src / "a.mov"), media_types="audio"
    )
    out = json.loads(ingest.cutmaster_ingest_media(str(src / "a.mov"), media_types="video"))
    assert out["scanned"] == 1 and out["imported"] == 1


def test_ingest_media_rejects_unknown_media_types_and_missing_source(ing):
    pool, root, src = ing
    assert "Invalid media_types" in err(ingest.cutmaster_ingest_media, str(src), media_types="vid")
    assert "ADDRESS_NOT_FOUND" in err(ingest.cutmaster_ingest_media, str(src / "nope"))
    assert pool.import_forms == []


def test_ingest_media_creates_nested_target_bins_once(ing):
    pool, root, src = ing
    out = json.loads(
        ingest.cutmaster_ingest_media(str(src), target_bin="Master/New/Deep", create_bin=True)
    )
    assert out["bins_created"] == ["Master/New", "Master/New/Deep"]
    again = json.loads(ingest.cutmaster_ingest_media(str(src), target_bin="New/Deep"))
    assert again["bins_created"] == [] and len(pool.root.subs) == 3
    assert "ADDRESS_NOT_FOUND" in err(ingest.cutmaster_ingest_media, str(src), target_bin="Nowhere")


def test_ingest_metadata_dict_and_json_string_are_verified_per_clip(ing):
    pool, root, src = ing
    out = json.loads(
        ingest.cutmaster_ingest_media(str(src), set_metadata={"Scene": "1", "Take": 3})
    )
    assert out["metadata_applied"] == 3 and out["metadata_keys"] == ["Scene", "Take"]
    assert all(v["verified"] for v in out["metadata_verified"])
    out = json.loads(ingest.cutmaster_ingest_media(str(src), set_metadata='{"Scene": "2"}'))
    assert out["metadata_applied"] == 3
    clip = [c for c in all_clips(root) if c.GetName() == "a.mov"][-1]
    assert clip.metadata["Scene"] == "2"


def test_ingest_metadata_that_resolve_drops_is_not_counted(ing, monkeypatch):
    pool, root, src = ing
    orig = _l2_fakes.FClip.SetMetadata

    def drop_reel(self, arg, value=None):
        if isinstance(arg, dict):
            arg = {k: v for k, v in arg.items() if k != "Reel Name"}
        return orig(self, arg, value)

    monkeypatch.setattr(_l2_fakes.FClip, "SetMetadata", drop_reel)
    out = json.loads(ingest.cutmaster_ingest_media(str(src), set_metadata={"Reel Name": "A001"}))
    assert out["metadata_applied"] == 0
    first = out["metadata_verified"][0]
    assert first["verified"] is False and first["mismatched"] == ["Reel Name"]
    assert "Assist using reel names from the:" in first["hint"]


def test_ingest_metadata_input_errors_name_the_key_or_type(ing):
    pool, root, src = ing
    assert "not valid JSON" in err(ingest.cutmaster_ingest_media, str(src), set_metadata="{oops")
    assert "must be an object" in err(ingest.cutmaster_ingest_media, str(src), set_metadata=[1])
    assert "'Scene'" in err(ingest.cutmaster_ingest_media, str(src), set_metadata={"Scene": [1]})
    assert pool.import_forms == []


def make_tree(tmp_path):
    root = tmp_path / "Rushes"
    for d in ("Day1/CamA", "Day1/CamB", "Day2"):
        (root / d).mkdir(parents=True)
    for rel in ("top.mov", "Day1/d1.mov", "Day1/CamA/a1.mov", "Day1/CamA/a2.mov", "Day2/d2.wav"):
        (root / rel).write_bytes(b"x")
    return root


def test_ingest_with_bins_mirrors_the_tree_and_a_second_run_reuses_the_bins(ing, tmp_path):
    pool, root, _ = ing
    tree = make_tree(tmp_path)
    first = json.loads(ingest.cutmaster_ingest_with_bins(str(tree)))
    assert first["total_imported"] == 5 and first["errors"] == []
    assert first["bins_created"] == [
        "Master/Rushes",
        "Master/Rushes/Day1",
        "Master/Rushes/Day1/CamA",
        "Master/Rushes/Day2",
    ]
    assert first["imported_per_bin"]["Master/Rushes/Day1/CamA"] == 2
    assert pool.current is root
    bins_before = len(pool.root.subs)
    second = json.loads(ingest.cutmaster_ingest_with_bins(str(tree)))
    assert second["bins_created"] == [] and len(pool.root.subs) == bins_before
    names = [s.GetName() for s in pool.root.subs]
    assert names.count("Rushes") == 1


def test_a_failed_add_sub_folder_skips_that_directory_only(ing, tmp_path, monkeypatch):
    pool, root, _ = ing
    tree = make_tree(tmp_path)
    orig = type(pool).AddSubFolder
    monkeypatch.setattr(
        type(pool),
        "AddSubFolder",
        lambda self, parent, name: None if name == "Day2" else orig(self, parent, name),
    )
    out = json.loads(ingest.cutmaster_ingest_with_bins(str(tree)))
    assert out["total_imported"] == 4
    assert [e["directory"] for e in out["errors"]] == [str(tree / "Day2")]
    assert "Day2" in out["errors"][0]["error"]
    shoot = [s for s in pool.root.subs if s.GetName() == "Rushes"][0]
    assert not any(c.GetName() == "d2.wav" for c in all_clips(pool.root))
    assert [c.GetName() for c in shoot.clips] == ["top.mov"]  # nothing leaked into the parent


def test_every_directory_failing_is_an_error(ing, tmp_path):
    pool, root, _ = ing
    pool.fail_add = True
    assert "WRITE_NOT_APPLIED" in err(ingest.cutmaster_ingest_with_bins, str(make_tree(tmp_path)))


def test_ingest_with_bins_only_knows_subfolder(ing, tmp_path):
    assert "bin_by" in err(ingest.cutmaster_ingest_with_bins, str(make_tree(tmp_path)), "date")
    assert "not a directory" in err(ingest.cutmaster_ingest_with_bins, str(tmp_path / "nope"))


# ---- workflows/multicam (R-025) ------------------------------------------------------------

CONSTANTS = {
    "AUDIO_SYNC_MODE": 0.0,
    "AUDIO_SYNC_WAVEFORM": 0.0,
    "AUDIO_SYNC_TIMECODE": 1.0,
    "AUDIO_SYNC_CHANNEL_NUMBER": 1.0,
    "AUDIO_SYNC_RETAIN_EMBEDDED_AUDIO": 2.0,
    "AUDIO_SYNC_RETAIN_VIDEO_METADATA": 3.0,
    "AUDIO_SYNC_CHANNEL_AUTOMATIC": -1.0,
    "AUDIO_SYNC_CHANNEL_MIX": -2.0,
}


class LazyResolve:
    """Constants read ``None`` until a media pool was fetched, as on the real bridge."""

    def __init__(self):
        self.ready = False
        self.early_reads = []

    def __getattr__(self, name):
        if name in CONSTANTS:
            if not self.ready:
                self.early_reads.append(name)
                return None
            return CONSTANTS[name]
        raise AttributeError(name)


@pytest.fixture
def mc(monkeypatch):
    pool, root, footage, day1, audio = sample_pool()
    resolve = LazyResolve()

    def boilerplate():
        resolve.ready = True
        return resolve, object(), pool

    monkeypatch.setattr(multicam, "_boilerplate", boilerplate)
    monkeypatch.setattr(multicam, "_require_studio", lambda feature: None)
    monkeypatch.setattr(mpt, "_boilerplate", boilerplate)
    return resolve, pool, root


def test_no_constant_is_read_before_the_media_pool_is_fetched(mc):
    resolve, pool, root = mc
    multicam.cutmaster_auto_sync_audio(clip_ids=["c-mov", "c-wav"], sync_mode="waveform", channel=1)
    assert resolve.early_reads == []
    with pytest.raises(ToolError, match="Invalid sync_mode"):
        multicam.cutmaster_auto_sync_audio(["a", "b"], sync_mode="cosmic")
    assert resolve.early_reads == []


def test_sync_reports_what_changed_not_what_resolve_returned(mc):
    resolve, pool, root = mc
    out = json.loads(multicam.cutmaster_auto_sync_audio(clip_ids=["c-mov", "c-wav"]))
    assert out["synced"] is True and sorted(out["newly_linked"]) == ["A001.mov", "A001.wav"]
    call = [c for c in pool.calls if c[0] == "AutoSyncAudio"][0]
    assert call[2][0.0] == 1.0 and call[2][2.0] is False  # timecode mode, retain flags


def test_a_true_return_with_no_property_change_is_not_synced(mc, monkeypatch):
    resolve, pool, root = mc
    monkeypatch.setattr(type(pool), "AutoSyncAudio", lambda self, c, s: True)
    out = json.loads(multicam.cutmaster_auto_sync_audio(clip_ids=["c-mov", "c-wav"]))
    assert out["synced"] is False and out["resolve_returned"] is True and out["newly_linked"] == []


def test_already_linked_clips_are_reported_separately(mc):
    resolve, pool, root = mc
    [c for c in all_clips(root) if c.GetUniqueId() == "c-mov"][0].props["Synced Audio"] = "x"
    out = json.loads(multicam.cutmaster_auto_sync_audio(clip_ids=["c-mov", "c-wav"], dry_run=True))
    assert out["dry_run"] is True and out["already_linked"] == ["A001.mov"]
    assert not [c for c in pool.calls if c[0] == "AutoSyncAudio"]


def test_dry_run_calls_nothing_and_shows_the_settings(mc):
    resolve, pool, root = mc
    out = json.loads(
        multicam.cutmaster_auto_sync_audio(
            clip_ids=["c-mov", "c-wav"], sync_mode="waveform", dry_run=True
        )
    )
    assert out["sync_mode"] == "waveform" and len(out["clips"]) == 2
    assert pool.calls == []


def test_list_needs_one_video_and_one_audio_clip(mc):
    resolve, pool, root = mc
    text = err(multicam.cutmaster_auto_sync_audio, clip_ids=["c-mov", "c-take2"])
    assert "INVALID_ADDRESS" in text and "video clip and one audio clip" in text
    text = err(multicam.cutmaster_auto_sync_audio, clip_ids=["c-wav", "c-wav"])
    assert "INVALID_ADDRESS" in text
    assert pool.calls == []


def test_ambiguous_or_missing_clip_fails_before_resolve_is_touched(mc):
    resolve, pool, root = mc
    assert "AMBIGUOUS_ADDRESS" in err(multicam.cutmaster_auto_sync_audio, ["take.mov", "A001.wav"])
    assert "ADDRESS_NOT_FOUND" in err(multicam.cutmaster_auto_sync_audio, ["A001.mov", "ghost.wav"])
    assert pool.calls == []


def test_channel_is_validated_against_the_clips(mc):
    resolve, pool, root = mc
    for c in all_clips(root):
        c.props["Audio Ch"] = "2"
    with pytest.raises(ToolError, match="smallest audio channel count"):
        multicam.cutmaster_auto_sync_audio(clip_ids=["c-mov", "c-wav"], channel=3)
    with pytest.raises(ToolError, match=">= 1"):
        multicam.cutmaster_auto_sync_audio(clip_ids=["c-mov", "c-wav"], channel=0)
    multicam.cutmaster_auto_sync_audio(clip_ids=["c-mov", "c-wav"], channel=2)
    multicam.cutmaster_auto_sync_audio(clip_ids=["c-mov", "c-wav"], channel="mix", dry_run=True)


def test_module_docstring_names_the_real_multicam_call():
    doc = multicam.__doc__
    assert "CreateMulticamClip" in doc and "21.1" in doc
    assert "is not in the documented API" not in doc
