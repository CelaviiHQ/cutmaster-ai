"""L8-E-024 (cache signatures) and L8-E-025 (stale-tag check that reads Resolve)."""

from __future__ import annotations

import asyncio
import logging
import os

import pytest

from cutmaster_ai.cutmaster.analysis import boundary_validator, shot_metadata_stamper, shot_tagger
from cutmaster_ai.cutmaster.analysis.shot_tagger import ShotTag, VideoItemSpec
from cutmaster_ai.cutmaster.core import cache_sig
from cutmaster_ai.cutmaster.stt import per_clip
from cutmaster_ai.cutmaster.stt.per_clip import ClipAudioSpec

# --- cache_sig ----------------------------------------------------------------------------


def test_signature_is_stable_and_sensitive_to_every_part():
    base = dict(model="m", prompt_hash="p", language="en", source_size=10, source_mtime_ns=5)
    sig = cache_sig.signature("k", **base)
    assert sig == cache_sig.signature("k", **dict(reversed(list(base.items()))))
    for part, value in [
        ("model", "m2"),
        ("prompt_hash", "p2"),
        ("language", "de"),
        ("source_size", 11),
        ("source_mtime_ns", 6),
    ]:
        assert cache_sig.signature("k", **{**base, part: value}) != sig
    assert cache_sig.signature("other", **base) != sig


def test_a_part_that_is_none_does_not_apply():
    assert cache_sig.signature("k", model="m", language=None) == cache_sig.signature("k", model="m")


def test_miss_reasons_name_what_changed():
    old = cache_sig.build_meta("k", model="a", prompt_hash="p", source_size=1, source_mtime_ns=1)
    same = cache_sig.build_meta("k", model="a", prompt_hash="p", source_size=1, source_mtime_ns=1)
    assert cache_sig.miss_reasons(old, same) == []
    new = cache_sig.build_meta("k", model="b", prompt_hash="q", source_size=2, source_mtime_ns=1)
    assert cache_sig.miss_reasons(old, new) == [
        "model_changed",
        "prompt_changed",
        "source_modified",
    ]
    gate = cache_sig.build_meta(
        "k", model="a", prompt_hash="p", gate_db=-40, source_size=1, source_mtime_ns=1
    )
    assert "gate_changed" in cache_sig.miss_reasons(old, gate)
    assert cache_sig.miss_reasons(None, same) == ["no_signature"]
    assert cache_sig.miss_reasons({"x": 1}, same) == ["no_signature"]


def test_source_parts_read_the_file_and_tolerate_a_missing_one(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"12345")
    assert cache_sig.source_parts(f)["source_size"] == 5
    assert cache_sig.source_parts(tmp_path / "gone.bin") == {}
    two = cache_sig.source_parts(f, f)
    assert two["source_size"] == [5, 5]


# --- shot tags ----------------------------------------------------------------------------


@pytest.fixture
def tag_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(shot_tagger, "CACHE_ROOT", tmp_path / "tags")
    monkeypatch.delenv("CUTMASTER_SHOT_TAGGER_MODEL", raising=False)
    return tmp_path


@pytest.fixture
def source(tmp_path):
    f = tmp_path / "clip.mov"
    f.write_bytes(b"x" * 100)
    return str(f)


def test_an_unchanged_entry_is_a_hit(tag_cache, source):
    shot_tagger._save_cached_tag(source, 1.0, ShotTag(shot_type="closeup"))
    assert shot_tagger._load_cached_tag_strict(source, 1.0).shot_type == "closeup"
    assert shot_tagger._is_current(source, 1.0)


def test_a_new_model_is_a_miss_for_the_tagger_but_the_old_tag_is_still_readable(
    tag_cache, source, monkeypatch, caplog
):
    shot_tagger._save_cached_tag(source, 1.0, ShotTag(shot_type="wide"))
    monkeypatch.setenv("CUTMASTER_SHOT_TAGGER_MODEL", "gemini-9-ultra")
    with caplog.at_level(logging.INFO, logger="cutmaster-ai.cutmaster.cache_sig"):
        assert shot_tagger._load_cached_tag_strict(source, 1.0) is None
    assert "model_changed" in caplog.text
    assert shot_tagger._load_cached_tag(source, 1.0).shot_type == "wide"
    assert not shot_tagger._is_current(source, 1.0)


def test_a_new_prompt_is_a_miss(tag_cache, source, monkeypatch, caplog):
    shot_tagger._save_cached_tag(source, 1.0, ShotTag(shot_type="wide"))
    monkeypatch.setattr(shot_tagger, "_PROMPT", shot_tagger._PROMPT + "\nBe terse.")
    with caplog.at_level(logging.INFO, logger="cutmaster-ai.cutmaster.cache_sig"):
        assert shot_tagger._load_cached_tag_strict(source, 1.0) is None
    assert "prompt_changed" in caplog.text


def test_a_rerendered_source_is_a_miss(tag_cache, source, caplog):
    shot_tagger._save_cached_tag(source, 1.0, ShotTag(shot_type="wide"))
    with open(source, "ab") as fh:
        fh.write(b"more frames")  # same path, new content
    with caplog.at_level(logging.INFO, logger="cutmaster-ai.cutmaster.cache_sig"):
        assert shot_tagger._load_cached_tag_strict(source, 1.0) is None
    assert "source_modified" in caplog.text


def test_same_size_but_touched_source_is_a_miss(tag_cache, source):
    shot_tagger._save_cached_tag(source, 1.0, ShotTag(shot_type="wide"))
    st = os.stat(source)
    os.utime(source, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    assert shot_tagger._load_cached_tag_strict(source, 1.0) is None


def test_an_entry_without_a_signature_is_read_for_display_but_not_trusted(tag_cache, source):
    path = shot_tagger._cache_path(source, 1.0)
    path.parent.mkdir(parents=True)
    path.write_text(ShotTag(shot_type="medium").model_dump_json())
    assert shot_tagger._load_cached_tag(source, 1.0).shot_type == "medium"
    assert shot_tagger._load_cached_tag_strict(source, 1.0) is None
    assert shot_tagger._cached_signature(source, 1.0) is None


def test_the_cache_directory_is_the_new_version():
    assert shot_tagger.CACHE_ROOT.name == "v2"
    assert boundary_validator.CACHE_ROOT.name == "v2"
    assert per_clip.CACHE_ROOT.name == "v2"


def test_the_tagger_calls_the_model_again_after_a_model_change(tag_cache, source, monkeypatch):
    """The point of it all: a changed model re-tags instead of serving the old answer."""
    from cutmaster_ai.cutmaster.media import ffmpeg_frames
    from cutmaster_ai.intelligence import llm

    spec = VideoItemSpec(0, "clip", 0.0, 4.0, [(source, 0.0, 4.0)])
    samples = shot_tagger.plan_samples(spec)
    calls = []

    def fake_call(agent, prompt, schema, images=None, **kw):
        calls.append(len(images))
        return schema(tags=[ShotTag(shot_type="closeup")] * len(images))

    monkeypatch.setattr(llm, "call_structured", fake_call)
    monkeypatch.setattr(ffmpeg_frames, "extract_frames", lambda path, ts: [b"jpg"] * len(ts))

    shot_tagger._tag_item_sync(spec, samples)
    assert len(calls) == 1
    shot_tagger._tag_item_sync(spec, samples)
    assert len(calls) == 1  # all cached
    monkeypatch.setenv("CUTMASTER_SHOT_TAGGER_MODEL", "gemini-9-ultra")
    shot_tagger._tag_item_sync(spec, samples)
    assert len(calls) == 2  # re-tagged


# --- per-clip STT -------------------------------------------------------------------------


def _clip_spec(path):
    return ClipAudioSpec(
        item_index=0,
        source_name="take.mov",
        source_path=str(path),
        source_in_frame=0,
        source_out_frame=48,
        timeline_offset_s=0.0,
        duration_s=2.0,
        segments=[(str(path), 0.0, 2.0)],
    )


def _run(spec, root, **kw):
    calls = []

    def fn(s):
        calls.append(1)
        return [{"word": "hi", "start_time": 0.0, "end_time": 0.4, "speaker_id": "S1"}]

    _, stats = asyncio.run(
        per_clip.transcribe_per_clip([spec], cache_root=root, transcribe_fn=fn, **kw)
    )
    return stats, calls


def test_per_clip_hit_then_a_named_miss_for_each_changed_part(tmp_path, source, caplog):
    spec = _clip_spec(source)
    root = tmp_path / "cache"
    stats, calls = _run(spec, root, provider="deepgram", model="nova-3", language="en")
    assert stats["cache_misses"] == 1 and calls
    stats, calls = _run(spec, root, provider="deepgram", model="nova-3", language="en")
    assert stats["cache_hits"] == 1 and not calls

    for change, reason in [
        ({"language": "de"}, "language_changed"),
        ({"model": "nova-2"}, "model_changed"),
        ({"provider": "gemini"}, "provider_changed"),
    ]:
        kw = {"provider": "deepgram", "model": "nova-3", "language": "en", **change}
        with caplog.at_level(logging.INFO, logger="cutmaster-ai.cutmaster.cache_sig"):
            caplog.clear()
            stats, calls = _run(spec, root, **kw)
        assert stats["cache_misses"] == 1, change
        assert reason in caplog.text, (change, caplog.text)
        # put the original entry back for the next case
        _run(spec, root, provider="deepgram", model="nova-3", language="en")


def test_per_clip_rerendered_source_is_a_miss(tmp_path, source, caplog):
    spec = _clip_spec(source)
    root = tmp_path / "cache"
    _run(spec, root, provider="deepgram", model="nova-3")
    with open(source, "ab") as fh:
        fh.write(b"re-rendered")
    with caplog.at_level(logging.INFO, logger="cutmaster-ai.cutmaster.cache_sig"):
        stats, calls = _run(spec, root, provider="deepgram", model="nova-3")
    assert stats["cache_misses"] == 1 and calls
    assert "source_modified" in caplog.text


def test_per_clip_provider_cache_directories_stay_separate(tmp_path, monkeypatch, source):
    monkeypatch.setattr(per_clip, "CACHE_ROOT", tmp_path / "root")
    spec = _clip_spec(source)
    asyncio.run(
        per_clip.transcribe_per_clip([spec], transcribe_fn=lambda s: [], provider="deepgram")
    )
    assert (tmp_path / "root" / "deepgram").is_dir()


# --- boundary frames ----------------------------------------------------------------------


def test_boundary_frames_are_dropped_when_the_source_is_rerendered(tmp_path, monkeypatch, source):
    monkeypatch.setattr(boundary_validator, "CACHE_ROOT", tmp_path / "frames")
    d = boundary_validator._cache_dir_for(source)
    (d / "0000001000.jpg").write_bytes(b"jpg")
    assert boundary_validator._cache_dir_for(source) == d
    assert (d / "0000001000.jpg").exists()  # unchanged source keeps its frames
    with open(source, "ab") as fh:
        fh.write(b"re-rendered")
    boundary_validator._cache_dir_for(source)
    assert not (d / "0000001000.jpg").exists()
    assert (d / "meta.json").exists()


# --- E-025: the stamp record lives in Resolve ----------------------------------------------


class Pool:
    """A media pool item with the dict forms of the metadata calls."""

    def __init__(self):
        self.meta = {}
        self.third = {}
        self.third_calls = []

    def GetName(self):
        return "A001.mov"

    def GetMetadata(self, key=None):
        return dict(self.meta) if key is None else self.meta.get(key)

    def SetMetadata(self, mapping):
        self.meta.update(mapping)
        return True

    def GetThirdPartyMetadata(self, key=None):
        return dict(self.third) if key is None else self.third.get(key)

    def SetThirdPartyMetadata(self, mapping):
        self.third_calls.append(dict(mapping))
        self.third.update(mapping)
        return True


class TlItem:
    def __init__(self, pool):
        self.pool, self.markers = pool, {}

    def GetMediaPoolItem(self):
        return self.pool

    def GetMarkers(self):
        return dict(self.markers)

    def AddMarker(self, frame, color, name, note, duration, custom):
        self.markers[frame] = {"color": color, "name": name, "note": note, "customData": custom}
        return True

    def DeleteMarkerAtFrame(self, frame):
        return self.markers.pop(frame, None) is not None


class Tl:
    def __init__(self, items):
        self.items = items

    def GetItemListInTrack(self, kind, track):
        return list(self.items)


@pytest.fixture
def stamp_world(tag_cache, source, monkeypatch):
    from cutmaster_ai import resolve as resolve_mod
    from cutmaster_ai.cutmaster.core import pipeline as pipeline_mod

    pool = Pool()
    item = TlItem(pool)
    tl = Tl([item])
    spec = VideoItemSpec(0, "A001", 0.0, 10.0, [(source, 0.0, 10.0)])
    monkeypatch.setattr(resolve_mod, "_boilerplate", lambda: (None, object(), None))
    monkeypatch.setattr(pipeline_mod, "_find_timeline_by_name", lambda project, name: tl)
    monkeypatch.setattr(
        shot_tagger, "build_video_item_specs", lambda tl_, project=None, **k: [spec]
    )
    # the writer's grid: 0.3 s, 5 s and 9.7 s of a 10 s source
    shot_tagger._write_manifest(source, 10.0)
    for ts in (0.3, 5.0, 9.7):
        shot_tagger._save_cached_tag(source, ts, ShotTag(shot_type="closeup"))
    return pool, item


def test_the_second_stamp_is_skipped_and_the_record_is_one_call(stamp_world):
    pool, item = stamp_world
    first = shot_metadata_stamper.stamp_shot_metadata_on_timeline("Cut")
    assert first["stamped"] == 1 and first["rows"][0]["action"] == "stamped"
    assert len(pool.third_calls) == 1  # owned keywords, signature and time: one call
    assert set(pool.third_calls[0]) == {
        "cutmaster.owned_keywords",
        "cutmaster.analysis_signature",
        "cutmaster.analysed_at",
    }

    second = shot_metadata_stamper.stamp_shot_metadata_on_timeline("Cut")
    assert second["stamped"] == 0 and second["skipped_current"] == 1
    assert second["rows"][0]["action"] == "skipped_current"
    assert len(pool.third_calls) == 1  # nothing written
    assert second["markers_removed"] == 0 and 0 in item.markers


def test_a_new_analysis_is_restamped(stamp_world, source, monkeypatch):
    pool, item = stamp_world
    shot_metadata_stamper.stamp_shot_metadata_on_timeline("Cut")
    before = pool.third["cutmaster.analysis_signature"]

    monkeypatch.setenv("CUTMASTER_SHOT_TAGGER_MODEL", "gemini-9-ultra")
    # the old tags are still read, and the row says they are stale
    stale = shot_metadata_stamper.stamp_shot_metadata_on_timeline("Cut")
    assert stale["rows"][0]["action"] == "skipped_current"
    assert stale["rows"][0]["tags_stale"] is True

    for ts in (0.3, 5.0, 9.7):  # re-analysed under the new model
        shot_tagger._save_cached_tag(source, ts, ShotTag(shot_type="closeup"))
    third = shot_metadata_stamper.stamp_shot_metadata_on_timeline("Cut")
    assert third["stamped"] == 1 and third["rows"][0]["tags_stale"] is False
    assert pool.third["cutmaster.analysis_signature"] != before


def test_a_marker_the_editor_removed_is_restored_without_touching_the_pool(stamp_world):
    pool, item = stamp_world
    shot_metadata_stamper.stamp_shot_metadata_on_timeline("Cut")
    item.markers.clear()
    again = shot_metadata_stamper.stamp_shot_metadata_on_timeline("Cut")
    assert again["stamped"] == 1 and 0 in item.markers
    assert again["media_pool_writes"] == 0
    assert len(pool.third_calls) == 1
