"""L6 Phase 2 repairs of ``tools/fairlight.py`` (L6-R-001 .. R-006), against fake Resolve objects."""

from __future__ import annotations

import json

import pytest
from tests.resolve_fakes import FakeItem

from cutmaster_ai.errors import (
    ResolveError,
    ResolveVersionTooOld,
    TimelineNotFound,
    WriteNotApplied,
)
from cutmaster_ai.tools import fairlight

# The undecorated functions raise typed errors; the wrapper turns them into text or ToolError.
voice_isolation = fairlight.cutmaster_voice_isolation.__wrapped__
set_track_volume = fairlight.cutmaster_set_audio_track_volume.__wrapped__
insert_audio = fairlight.cutmaster_insert_audio_at_playhead.__wrapped__
track_info = fairlight.cutmaster_get_audio_track_info.__wrapped__
get_presets = fairlight.cutmaster_get_fairlight_presets.__wrapped__
apply_preset = fairlight.cutmaster_apply_fairlight_preset.__wrapped__


class FakeAudioTimeline:
    """Audio timeline with a settable voice isolation state per track."""

    def __init__(self, tracks=None, vi_lies=False, set_result=True, with_vi=True):
        self.tracks = tracks if tracks is not None else [[], []]
        self.vi = {i: {"isEnabled": False, "amount": 0} for i in range(1, len(self.tracks) + 1)}
        self.vi_lies = vi_lies
        self.set_result = set_result
        self.vi_calls: list[tuple] = []
        if with_vi:
            self.SetVoiceIsolationState = self._set
            self.GetVoiceIsolationState = lambda i: dict(self.vi[i])

    def _set(self, index, state):
        self.vi_calls.append((index, state))
        if self.set_result is True and not self.vi_lies:
            self.vi[index] = {**self.vi[index], **state}
        return self.set_result

    def GetTrackCount(self, kind):
        return len(self.tracks) if kind == "audio" else 0

    def GetTrackName(self, kind, i):
        return f"A{i}"

    def GetIsTrackEnabled(self, kind, i):
        return True

    def GetIsTrackLocked(self, kind, i):
        return False

    def GetTrackSubType(self, kind, i):
        return "stereo"

    def GetItemListInTrack(self, kind, i):
        return list(self.tracks[i - 1])


class FakeProject:
    def __init__(self, tl, insert_result=True, adds_item=True):
        self.tl = tl
        self.insert_result = insert_result
        self.adds_item = adds_item
        self.insert_args = None
        self.preset_result = True
        self.preset_calls: list[str] = []

    def GetCurrentTimeline(self):
        return self.tl

    def InsertAudioToCurrentTrackAtPlayhead(self, path, start, dur):
        self.insert_args = (path, start, dur)
        if self.insert_result and self.adds_item:
            self.tl.tracks[0].append(FakeItem("new", "inserted", 0, 10))
        return self.insert_result

    def ApplyFairlightPresetToCurrentTimeline(self, name):
        self.preset_calls.append(name)
        return self.preset_result


class FakeResolve:
    def __init__(self, page="edit", presets=None):
        self.page = page
        self.pages: list[str] = []
        self.presets = presets if presets is not None else {}

    def GetCurrentPage(self):
        return self.page

    def OpenPage(self, page):
        self.pages.append(page)
        self.page = page
        return True

    def GetFairlightPresets(self):
        return self.presets


@pytest.fixture
def env(monkeypatch):
    """Patch the connection helpers; returns a function that installs a project."""
    state = {}

    def install(tl, **project_kw):
        project = FakeProject(tl, **project_kw)
        resolve = state.get("resolve") or FakeResolve()
        state.update(project=project, resolve=resolve)
        monkeypatch.setattr(fairlight, "_boilerplate", lambda: (resolve, project, None))
        return project, resolve

    monkeypatch.setattr(fairlight, "_require_studio", lambda feature: None)
    monkeypatch.setattr(fairlight, "is_studio", lambda: True)
    state["install"] = install
    return state


# ---------------------------------------------------------------------------
# L6-R-001 voice isolation
# ---------------------------------------------------------------------------


class TestVoiceIsolation:
    def test_sends_exactly_two_keys_and_reads_back(self, env):
        tl = FakeAudioTimeline()
        _, resolve = env["install"](tl)
        out = json.loads(voice_isolation("audio", 2, True, 50))
        assert tl.vi_calls == [(2, {"isEnabled": True, "amount": 50})]
        assert out["verified"] is True
        assert out["readback"] == {"isEnabled": True, "amount": 50}
        assert resolve.pages == []  # no OpenPage

    def test_amount_is_sent_only_when_given(self, env):
        tl = FakeAudioTimeline()
        env["install"](tl)
        voice_isolation("audio", 1, False)
        assert tl.vi_calls == [(1, {"isEnabled": False})]

    def test_disabled_track_reads_back_amount_zero(self, env):
        # Measured on 21.2.1.7: an amount sent with isEnabled False is not stored and a
        # disabled track reads back amount 0, so only isEnabled is verified then.
        tl = FakeAudioTimeline()
        env["install"](tl)

        def set_state(index, state):
            tl.vi_calls.append((index, state))
            tl.vi[index] = {
                "isEnabled": state["isEnabled"],
                "amount": state.get("amount", 0) if state["isEnabled"] else 0,
            }
            return True

        tl.SetVoiceIsolationState = set_state
        out = json.loads(voice_isolation("audio", 1, False, 40))
        assert out["verified"] is True
        assert out["readback"] == {"isEnabled": False, "amount": 0}
        assert "does not store an amount" in out["note"]

    @pytest.mark.parametrize("amount", [101, -1, 50.0, True, "50"])
    def test_bad_amount_refused_before_calling_resolve(self, env, amount):
        tl = FakeAudioTimeline()
        env["install"](tl)
        with pytest.raises(ValueError, match="amount"):
            voice_isolation("audio", 1, True, amount)
        assert tl.vi_calls == []

    @pytest.mark.parametrize(
        ("track_type", "index"), [("video", 1), ("audio", 0), ("audio", 3), ("audio", True)]
    )
    def test_bad_track_refused(self, env, track_type, index):
        tl = FakeAudioTimeline()
        env["install"](tl)
        with pytest.raises(ValueError):
            voice_isolation(track_type, index, True, 10)
        assert tl.vi_calls == []

    def test_false_and_string_returns_raise(self, env):
        for bad in (False, "AI model not installed"):
            tl = FakeAudioTimeline(set_result=bad)
            env["install"](tl)
            with pytest.raises(WriteNotApplied) as exc:
                voice_isolation("audio", 1, True, 10)
            if isinstance(bad, str):
                assert bad in str(exc.value)

    def test_readback_mismatch_raises(self, env):
        tl = FakeAudioTimeline(vi_lies=True)  # returns True but changes nothing
        env["install"](tl)
        with pytest.raises(WriteNotApplied, match="did not take"):
            voice_isolation("audio", 1, True, 10)

    def test_setter_absent_raises_version_error(self, env):
        tl = FakeAudioTimeline(with_vi=False)
        env["install"](tl)
        with pytest.raises(ResolveVersionTooOld):
            voice_isolation("audio", 1, True, 10)

    def test_studio_gate_runs_first(self, env, monkeypatch):
        def refuse(feature):
            raise ValueError(f"'{feature}' requires DaVinci Resolve Studio.")

        monkeypatch.setattr(fairlight, "_require_studio", refuse)
        monkeypatch.setattr(fairlight, "_boilerplate", lambda: pytest.fail("touched Resolve"))
        with pytest.raises(ValueError, match="Studio"):
            voice_isolation()

    def test_no_timeline(self, env):
        env["install"](None)
        with pytest.raises(TimelineNotFound):
            voice_isolation()

    def test_wrapper_returns_validation_text_in_legacy_mode(self, env):
        env["install"](FakeAudioTimeline())
        assert fairlight.cutmaster_voice_isolation("video", 1).startswith("track_type must be")


# ---------------------------------------------------------------------------
# L6-R-002 track volume
# ---------------------------------------------------------------------------


class TestTrackVolume:
    def test_always_raises_and_names_replacements(self, monkeypatch):
        monkeypatch.setattr(fairlight, "_boilerplate", lambda: pytest.fail("touched Resolve"))
        with pytest.raises(ResolveError) as exc:
            set_track_volume(1, 0.5)
        text = str(exc.value)
        for name in (
            "cutmaster_set_audio_clip_level",
            "cutmaster_normalize_audio_level",
            "cutmaster_apply_fairlight_preset",
            "AudioVolume",
        ):
            assert name in text
        assert exc.value.code == "NOT_SUPPORTED"
        assert exc.value.category == "unsupported"

    def test_does_not_call_setsetting(self):
        import inspect

        assert "SetSetting" not in inspect.getsource(fairlight)

    def test_signature_unchanged(self):
        import inspect

        params = list(inspect.signature(fairlight.cutmaster_set_audio_track_volume).parameters)
        assert params == ["track_index", "volume"]


# ---------------------------------------------------------------------------
# L6-R-003 insert audio
# ---------------------------------------------------------------------------


class TestInsertAudio:
    @pytest.fixture
    def wav(self, tmp_path):
        p = tmp_path / "take.wav"
        p.write_bytes(b"RIFF")
        return str(p)

    def test_inserts_on_fairlight_page_and_restores_page(self, env, wav):
        tl = FakeAudioTimeline()
        project, resolve = env["install"](tl)
        out = json.loads(insert_audio(wav, 480, 4800))
        assert project.insert_args == (wav, 480, 4800)
        assert resolve.pages == ["fairlight", "edit"]
        assert out["verified"] is True
        assert (out["audio_items_before"], out["audio_items_after"]) == (0, 1)
        assert out["unit"] == "samples"

    def test_already_on_fairlight_does_not_switch(self, env, wav):
        env["resolve"] = FakeResolve(page="fairlight")
        _, resolve = env["install"](FakeAudioTimeline())
        insert_audio(wav)
        assert resolve.pages == []

    def test_false_return_raises_and_page_is_restored(self, env, wav):
        _, resolve = env["install"](FakeAudioTimeline(), insert_result=False)
        with pytest.raises(WriteNotApplied):
            insert_audio(wav)
        assert resolve.page == "edit"

    def test_true_but_no_new_item_raises(self, env, wav):
        env["install"](FakeAudioTimeline(), adds_item=False)
        with pytest.raises(WriteNotApplied, match="did not rise"):
            insert_audio(wav)

    def test_relative_or_missing_path_refused(self, env, tmp_path):
        env["install"](FakeAudioTimeline())
        with pytest.raises(ValueError, match="absolute"):
            insert_audio("take.wav")
        with pytest.raises(ValueError, match="does not exist"):
            insert_audio(str(tmp_path / "nope.wav"))

    @pytest.mark.parametrize(("start", "dur"), [(-1, 0), (0, -5), (1.5, 0), (True, 0)])
    def test_bad_sample_counts_refused(self, env, wav, start, dur):
        env["install"](FakeAudioTimeline())
        with pytest.raises(ValueError, match="samples"):
            insert_audio(wav, start, dur)

    def test_docstring_says_samples(self):
        doc = fairlight.cutmaster_insert_audio_at_playhead.__doc__
        assert "SAMPLES" in doc and "selected audio track" in doc


# ---------------------------------------------------------------------------
# L6-R-004 track info
# ---------------------------------------------------------------------------


class TestTrackInfo:
    def _timeline(self):
        clip = FakeItem("c1", "dialogue", 0, 100, typ="audio")
        fade = FakeItem("x1", "", 90, 110, pool=False, typ="transition")
        clip2 = FakeItem("c2", "dialogue 2", 100, 200, typ="audio")
        return FakeAudioTimeline(tracks=[[clip, fade, clip2], []])

    def test_clip_count_excludes_transitions(self, env):
        env["install"](self._timeline())
        out = json.loads(track_info())
        a1, a2 = out["audio_tracks"]
        assert out["count"] == 2
        assert (a1["clip_count"], a1["transition_count"]) == (2, 1)
        assert (a2["clip_count"], a2["transition_count"]) == (0, 0)
        assert a1["sub_type"] == "stereo"
        assert a1["voice_isolation"] == {"isEnabled": False, "amount": 0}
        assert "items" not in a1

    def test_include_items_lists_kinds_in_timeline_frames(self, env):
        env["install"](self._timeline())
        items = json.loads(track_info(include_items=True))["audio_tracks"][0]["items"]
        assert [r["unique_id"] for r in items] == ["c1", "x1", "c2"]
        assert [r["kind"] for r in items] == ["clip", "transition", "clip"]
        assert (items[0]["start"], items[0]["end"]) == (0, 100)

    def test_absent_methods_report_null_not_an_error(self, env):
        class Bare:
            def GetTrackCount(self, kind):
                return 1

            def GetTrackName(self, kind, i):
                return "A1"

            def GetItemListInTrack(self, kind, i):
                return []

        env["install"](Bare())
        track = json.loads(track_info())["audio_tracks"][0]
        assert track["enabled"] is None and track["locked"] is None
        assert track["sub_type"] is None and track["voice_isolation"] is None

    def test_voice_isolation_not_read_on_free_edition(self, env, monkeypatch):
        monkeypatch.setattr(fairlight, "is_studio", lambda: False)
        env["install"](self._timeline())
        assert json.loads(track_info())["audio_tracks"][0]["voice_isolation"] is None

    def test_no_timeline(self, env):
        env["install"](None)
        with pytest.raises(TimelineNotFound):
            track_info()


# ---------------------------------------------------------------------------
# L6-R-005 presets
# ---------------------------------------------------------------------------


class TestPresets:
    def test_empty_dict_is_reported_with_note(self, env):
        env["resolve"] = FakeResolve(presets={})
        env["install"](FakeAudioTimeline())
        out = json.loads(get_presets())
        assert out["presets"] == [] and out["count"] == 0
        assert out["returned_type"] == "dict"
        assert "Fairlight UI" in out["note"]

    def test_list_and_dict_both_give_names(self, env):
        for raw in (["Podcast", "Film"], {"Podcast": {}, "Film": {}}):
            env["resolve"] = FakeResolve(presets=raw)
            env["install"](FakeAudioTimeline())
            out = json.loads(get_presets())
            assert out["presets"] == ["Podcast", "Film"]
            assert "note" not in out

    def test_get_gated_when_method_absent(self, env):
        class Old:
            pass

        env["resolve"] = Old()
        env["install"](FakeAudioTimeline())
        with pytest.raises(ResolveVersionTooOld):
            get_presets()

    def test_apply_never_claims_verification(self, env):
        project, _ = env["install"](FakeAudioTimeline())
        out = json.loads(apply_preset("Podcast"))
        assert project.preset_calls == ["Podcast"]
        assert out["applied"] is True and out["verified"] is None

    @pytest.mark.parametrize("bad", [False, None, "preset not found"])
    def test_apply_raises_on_false_none_and_string(self, env, bad):
        project, _ = env["install"](FakeAudioTimeline())
        project.preset_result = bad
        with pytest.raises(WriteNotApplied) as exc:
            apply_preset("Podcast")
        if isinstance(bad, str):
            assert bad in str(exc.value)

    def test_apply_blank_name(self, env):
        env["install"](FakeAudioTimeline())
        with pytest.raises(ValueError):
            apply_preset("  ")

    def test_apply_gated_when_method_absent(self, env, monkeypatch):
        class OldProject:
            pass

        monkeypatch.setattr(fairlight, "_boilerplate", lambda: (None, OldProject(), None))
        with pytest.raises(ResolveVersionTooOld):
            apply_preset("Podcast")

    def test_docstring_warns_it_is_destructive(self):
        assert "DESTRUCTIVE" in fairlight.cutmaster_apply_fairlight_preset.__doc__


# ---------------------------------------------------------------------------
# L6-R-006 shape of the whole module
# ---------------------------------------------------------------------------


class TestModuleShape:
    def test_no_error_strings_are_returned(self):
        import ast
        import inspect

        tree = ast.parse(inspect.getsource(fairlight))
        for node in ast.walk(tree):
            if isinstance(node, ast.Return) and isinstance(node.value, ast.Constant):
                assert not str(node.value.value).startswith(("No current", "Failed")), node.lineno

    def test_wrapper_gives_text_error_in_legacy_mode_and_tool_error_in_mcp_mode(self, monkeypatch):
        from fastmcp.exceptions import ToolError

        monkeypatch.delenv("CUTMASTER_MCP_ERRORS", raising=False)
        assert fairlight.cutmaster_set_audio_track_volume(1, 1.0).startswith("Error: ")
        monkeypatch.setenv("CUTMASTER_MCP_ERRORS", "1")
        with pytest.raises(ToolError, match="NOT_SUPPORTED"):
            fairlight.cutmaster_set_audio_track_volume(1, 1.0)
