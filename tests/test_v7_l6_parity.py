"""L6 Phase 3 (L6-P-001 .. P-012) tools of ``tools/fairlight.py``, against fakes of measured Resolve behaviour.

Measured on 21.2.1.7 and mirrored by the fakes: a disabled voice isolation reads amount 0; an
out-of-range amount is clipped, not refused; ``AudioVolume`` and ``AudioPan`` are clipped; an unknown
property key makes ``SetProperties`` return False and apply nothing; a channel index past the last
source channel is stored as 0; ``NormalizeAudioLevel`` returns False for an unknown mode; a peak mode
makes ``AnalyzeAudioLevels`` return None; ``GenerateSpeech`` adds to the timeline unless told not to.
"""

from __future__ import annotations

import json

import pytest

from cutmaster_ai.errors import (
    AddressNotFound,
    InvalidAddress,
    ResolveError,
    ResolveVersionTooOld,
    WriteNotApplied,
)
from cutmaster_ai.tools import fairlight

MODES = ["Sample Peak Program", "True Peak", "EBU R128", "ITU-R BS.1770-4", "Netflix"]
AUDIO_KEYS = {
    "AudioVolumeEnabled": True,
    "AudioVolume": 0.0,
    "AudioPanEnabled": True,
    "AudioPan": 0.0,
    "AudioPitchEnabled": True,
    "AudioPitchSemiTones": 0,
    "AudioPitchCents": 0,
    "AudioVoiceIsolationEnabled": False,
    "AudioVoiceIsolationAmount": 0,
    "AudioDialogueLevelerEnabled": False,
    "AudioDialogueLevelerReduceLoudDialogue": False,
    "AudioDialogueLevelerLiftSoftDialogue": False,
    "AudioDialogueLevelerBackgroundReduction": False,
    "AudioDialogueLevelerMode": 0,
    "AudioDialogueLevelerOutputGain": 0.0,
}


class AudioItem:
    def __init__(self, uid, name="a.wav", channels=1, props=True):
        self.uid, self.name = uid, name
        self.props = dict(AUDIO_KEYS) if props else {}
        self.vi = {"isEnabled": False, "amount": 0}
        self.vi_set_result = True
        self.mapping = {
            "embedded_audio_channels": channels,
            "linked_audio": {},
            "track_mapping": {
                "1": {
                    "channel_idx": list(range(1, channels + 1)),
                    "mute": False,
                    "type": "mono" if channels == 1 else "stereo",
                }
            },
        }
        self.mapping_sets: list[str] = []
        self.analysis = {"Integrated": -18.2, "TruePeak": -18.05}
        self.analysed: list[str] = []

    def GetUniqueId(self):
        return self.uid

    def GetName(self):
        return self.name

    def GetType(self):
        return "audio"

    def GetTrackTypeAndIndex(self):
        return ["audio", 1]

    def GetMediaPoolItem(self):
        return object()

    def GetProperties(self):
        return dict(self.props)

    def SetProperties(self, mapping):
        if any(k not in self.props for k in mapping):
            return False
        limits = {"AudioVolume": (-100.0, 30.0), "AudioPan": (-100.0, 100.0)}
        for key, value in mapping.items():
            lo, hi = limits.get(key, (None, None))
            self.props[key] = value if lo is None else max(lo, min(hi, value))
        if "AudioVoiceIsolationEnabled" in mapping or "AudioVoiceIsolationAmount" in mapping:
            self.vi = {
                "isEnabled": self.props["AudioVoiceIsolationEnabled"],
                "amount": self.props["AudioVoiceIsolationAmount"]
                if self.props["AudioVoiceIsolationEnabled"]
                else 0,
            }
        return True

    def GetVoiceIsolationState(self):
        return dict(self.vi)

    def SetVoiceIsolationState(self, state):
        if self.vi_set_result is not True:
            return self.vi_set_result
        enabled = state["isEnabled"]
        amount = state.get("amount", self.vi["amount"] or 0)
        self.vi = {"isEnabled": enabled, "amount": min(amount, 100) if enabled else 0}
        self.props["AudioVoiceIsolationEnabled"] = enabled
        self.props["AudioVoiceIsolationAmount"] = self.vi["amount"]
        return True

    def GetSourceAudioChannelMapping(self):
        return json.dumps(self.mapping, separators=(",", ":"))

    def SetSourceAudioChannelMapping(self, raw):
        self.mapping_sets.append(raw)
        try:
            wanted = json.loads(raw)["track_mapping"]
        except (ValueError, KeyError):
            return False
        if len(wanted) != 1:
            return False
        track = dict(next(iter(wanted.values())))
        physical = self.mapping["embedded_audio_channels"]
        track["channel_idx"] = [i if i <= physical else 0 for i in track["channel_idx"]]
        self.mapping["track_mapping"] = {"1": track}
        return True

    def AnalyzeAudioLevels(self, standard):
        self.analysed.append(standard)
        if standard in ("Sample Peak Program", "True Peak") or standard not in MODES:
            return None
        return dict(self.analysis)


class Transition(AudioItem):
    def GetType(self):
        return "transition"

    def GetMediaPoolItem(self):
        return None


class Timeline:
    def __init__(self, items, modes=MODES, normalize_ok=True):
        self.items = items
        self.modes = modes
        self.normalize_ok = normalize_ok
        self.normalize_calls: list[tuple] = []
        self.vi = {1: {"isEnabled": True, "amount": 40}}

    def GetUniqueId(self):
        return "tl1"

    def GetTrackCount(self, kind):
        return 1 if kind == "audio" else 0

    def GetItemListInTrack(self, kind, i):
        return list(self.items) if kind == "audio" and i == 1 else []

    def GetItemsByUniqueIds(self, ids):
        by_id = {it.uid: it for it in self.items}
        return [by_id.get(i) for i in ids]

    def GetNormalizeAudioModes(self):
        return list(self.modes)

    def GetVoiceIsolationState(self, index):
        return dict(self.vi[index])

    def GetTrackSubType(self, kind, i):
        return "stereo"

    def GetTrackName(self, kind, i):
        return f"Audio {i}"

    def GetIsTrackEnabled(self, kind, i):
        return True

    def GetIsTrackLocked(self, kind, i):
        return False

    def NormalizeAudioLevel(self, items, options):
        self.normalize_calls.append((list(items), dict(options)))
        if not self.normalize_ok or options.get("normalizationMode") not in self.modes:
            return False
        for it in items:
            it.props["AudioVolume"] = -4.1
        return True


class Speech:
    """A media pool item returned by GenerateSpeech."""

    def GetName(self):
        return "speech-Female 1-G1-001.wav"

    def GetUniqueId(self):
        return "mpi1"

    def GetClipProperty(self, name=None):
        return {"File Path": "/media/speech.wav"} if name is None else "/media/speech.wav"


class Project:
    def __init__(self, tl, speech_result="clip", default_adds=True):
        self.tl = tl
        self.speech_result = speech_result
        self.speech_calls: list[tuple] = []

    def GetCurrentTimeline(self):
        return self.tl

    def GetName(self):
        return "P"

    def GenerateSpeech(self, settings, timecode=None):
        self.speech_calls.append((dict(settings), timecode))
        if self.speech_result != "clip":
            return self.speech_result
        if settings.get("AddToTimeline"):
            self.tl.items.append(AudioItem("gen", "speech.wav"))
        return Speech()


class Resolve:
    NORMALIZE_AUDIO_SET_LEVEL_RELATIVE = 0.0
    NORMALIZE_AUDIO_SET_LEVEL_INDEPENDENT = 1.0

    def __init__(self, status="installed"):
        self.status = status

    def GetExtrasPackages(self):
        return [
            {"name": "AI Slate ID", "status": "notInstalled"},
            {"name": "AI Speech Generator", "status": self.status},
        ]

    def GetVersionString(self):
        return "21.2.1.7"


@pytest.fixture
def env(monkeypatch):
    state = {}

    def install(items=None, resolve=None, **tl_kw):
        items = items if items is not None else [AudioItem("a1"), AudioItem("a2", "b.wav")]
        tl = Timeline(items, **tl_kw)
        project = Project(tl)
        res = resolve or Resolve()
        monkeypatch.setattr(fairlight, "_boilerplate", lambda: (res, project, None))
        state.update(tl=tl, project=project, resolve=res)
        return tl, project

    monkeypatch.setattr(fairlight, "_require_studio", lambda feature: None)
    monkeypatch.setattr(fairlight, "is_studio", lambda: True)
    state["install"] = install
    return state


def call(name, *args, **kwargs):
    return json.loads(getattr(fairlight, f"cutmaster_{name}").__wrapped__(*args, **kwargs))


# ---------------------------------------------------------------------------
# P-001 / P-002 / P-003 voice isolation
# ---------------------------------------------------------------------------


class TestVoiceIsolationReads:
    def test_track_state(self, env):
        env["install"]()
        assert call("get_voice_isolation_state", 1) == {
            "track_index": 1,
            "isEnabled": True,
            "amount": 40,
        }

    @pytest.mark.parametrize("bad", [0, 2, True, 1.0])
    def test_track_index_checked(self, env, bad):
        env["install"]()
        with pytest.raises(ValueError):
            call("get_voice_isolation_state", bad)

    def test_item_state_and_properties_agree(self, env):
        tl, _ = env["install"]()
        tl.items[0].SetVoiceIsolationState({"isEnabled": True, "amount": 50})
        out = call("get_item_voice_isolation_state", "a1")
        assert out["state"] == {"isEnabled": True, "amount": 50}
        assert out["agree"] is True

    def test_missing_properties_are_null_with_a_reason(self, env):
        tl, _ = env["install"](items=[AudioItem("a1", props=False)])
        out = call("get_item_voice_isolation_state", "a1")
        assert out["properties"] == {"isEnabled": None, "amount": None}
        assert out["agree"] is None and "reason" in out

    def test_transition_and_missing_id_refused(self, env):
        env["install"](items=[Transition("x1", "")])
        with pytest.raises(InvalidAddress, match="transition"):
            call("get_item_voice_isolation_state", "x1")
        with pytest.raises(AddressNotFound):
            call("get_item_voice_isolation_state", "nope")


class TestItemVoiceIsolationSet:
    def test_set_reads_back_and_reports_previous(self, env):
        env["install"]()
        out = call("set_item_voice_isolation_state", "a1", True, 50)
        assert out["route"] == "SetVoiceIsolationState"
        assert out["readback"] == {"isEnabled": True, "amount": 50}
        assert out["previous"] == {"isEnabled": False, "amount": 0}
        assert out["verified"] is True

    def test_disabled_clip_stores_no_amount_and_says_so(self, env):
        env["install"]()
        out = call("set_item_voice_isolation_state", "a1", False, 20)
        assert out["readback"] == {"isEnabled": False, "amount": 0}
        assert "note" in out

    @pytest.mark.parametrize("amount", [101, -1, 30.5, True])
    def test_out_of_range_amount_refused_before_resolve(self, env, amount):
        tl, _ = env["install"]()
        with pytest.raises(ValueError, match="amount"):
            call("set_item_voice_isolation_state", "a1", True, amount)
        assert tl.items[0].vi == {"isEnabled": False, "amount": 0}

    def test_property_route_used_when_setter_refuses(self, env):
        tl, _ = env["install"]()
        tl.items[0].vi_set_result = False
        out = call("set_item_voice_isolation_state", "a1", True, 70)
        assert out["route"] == "SetProperties"
        assert out["readback"] == {"isEnabled": True, "amount": 70}

    def test_nothing_takes_raises_with_both_routes(self, env):
        tl, _ = env["install"]()
        item = tl.items[0]
        item.vi_set_result = False
        item.SetProperties = lambda mapping: False
        with pytest.raises(WriteNotApplied, match="SetVoiceIsolationState.*SetProperties"):
            call("set_item_voice_isolation_state", "a1", True, 70)

    def test_enabled_must_be_bool(self, env):
        env["install"]()
        with pytest.raises(ValueError, match="enabled"):
            call("set_item_voice_isolation_state", "a1", 1)


# ---------------------------------------------------------------------------
# P-004 / P-005 normalisation
# ---------------------------------------------------------------------------


class TestNormalizeModes:
    def test_modes_tagged(self, env):
        env["install"]()
        out = call("get_normalize_audio_modes")
        kinds = {m["name"]: m["kind"] for m in out["modes"]}
        assert kinds["Sample Peak Program"] == kinds["True Peak"] == "peak_only"
        assert kinds["EBU R128"] == kinds["Netflix"] == "loudness"

    def test_old_build_refused(self, env):
        tl, _ = env["install"]()
        del Timeline.GetNormalizeAudioModes
        try:
            with pytest.raises(ResolveVersionTooOld):
                call("get_normalize_audio_modes")
        finally:
            Timeline.GetNormalizeAudioModes = lambda self: list(self.modes)


class TestNormalize:
    def test_peak_options_sent_exactly_and_volumes_read_back(self, env):
        tl, _ = env["install"]()
        out = call("normalize_audio_level", ["a1", "a2"], target_level=-6.0)
        _, options = tl.normalize_calls[0]
        assert options == {
            "normalizationMode": "Sample Peak Program",
            "targetLevel": -6.0,
            "setLevelMode": 0.0,
        }
        assert [r["volume_db"] for r in out["items"]] == [-4.1, -4.1]
        assert [r["previous_db"] for r in out["items"]] == [0.0, 0.0]
        assert "analysis" not in out["items"][0]  # peak modes cannot be analysed

    def test_independent_uses_the_constant(self, env):
        tl, _ = env["install"]()
        call("normalize_audio_level", ["a1"], set_level_mode="independent")
        assert tl.normalize_calls[0][1]["setLevelMode"] == 1.0

    def test_loudness_mode_reports_resolves_analysis(self, env):
        tl, _ = env["install"]()
        out = call("normalize_audio_level", ["a1"], mode="EBU R128")
        assert tl.normalize_calls[0][1] == {"normalizationMode": "EBU R128", "setLevelMode": 0.0}
        assert out["items"][0]["analysis"]["integrated_lufs"] == -18.2

    def test_custom_loudness_target_only_where_resolve_honours_it(self, env):
        tl, _ = env["install"]()
        call("normalize_audio_level", ["a1"], mode="ITU-R BS.1770-4", target_loudness=-16.0)
        assert tl.normalize_calls[0][1]["targetLoudness"] == -16.0
        with pytest.raises(ValueError, match="fixed target"):
            call("normalize_audio_level", ["a1"], mode="EBU R128", target_loudness=-16.0)
        assert len(tl.normalize_calls) == 1

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"item_ids": []}, "non-empty"),
            ({"item_ids": ["a1", "a1"]}, "twice"),
            ({"item_ids": ["a1"], "mode": "nope"}, "mode must be one of"),
            ({"item_ids": ["a1"], "target_loudness": -23.0}, "peak modes|loudness modes"),
            ({"item_ids": ["a1"], "mode": "EBU R128", "target_level": -6.0}, "peak modes"),
            ({"item_ids": ["a1"], "target_level": float("nan")}, "finite"),
            ({"item_ids": ["a1"], "target_level": True}, "finite"),
            ({"item_ids": ["a1"], "target_level": 3.0}, "between"),
            ({"item_ids": ["a1"], "set_level_mode": "x"}, "relative"),
            ({"item_ids": "a1"}, "list"),
        ],
    )
    def test_refused_before_resolve(self, env, kwargs, match):
        tl, _ = env["install"]()
        with pytest.raises((ValueError, InvalidAddress), match=match):
            call("normalize_audio_level", **kwargs)
        assert tl.normalize_calls == []

    def test_unknown_id_fails_before_resolve(self, env):
        tl, _ = env["install"]()
        with pytest.raises(AddressNotFound):
            call("normalize_audio_level", ["a1", "zzz"])
        assert tl.normalize_calls == []

    def test_false_return_raises(self, env):
        env["install"](normalize_ok=False)
        with pytest.raises(WriteNotApplied):
            call("normalize_audio_level", ["a1"])


# ---------------------------------------------------------------------------
# P-006 / P-007 clip level and properties
# ---------------------------------------------------------------------------


class TestClipLevel:
    def test_enabled_flags_travel_with_the_values(self, env):
        tl, _ = env["install"]()
        tl.items[0].props["AudioVolumeEnabled"] = False  # a stored value is bypassed
        sent = []
        original = tl.items[0].SetProperties
        tl.items[0].SetProperties = lambda m: (sent.append(dict(m)), original(m))[1]
        out = call("set_audio_clip_level", "a1", volume_db=-6.0)
        assert sent == [{"AudioVolume": -6.0, "AudioVolumeEnabled": True}]
        assert out["readback"] == {"AudioVolume": -6.0, "AudioVolumeEnabled": True}
        assert out["previous"]["AudioVolumeEnabled"] is False

    def test_volume_and_pan_in_one_call(self, env):
        tl, _ = env["install"]()
        call("set_audio_clip_level", "a1", volume_db=-3, pan=25)
        assert tl.items[0].props["AudioVolume"] == -3.0
        assert tl.items[0].props["AudioPan"] == 25.0

    @pytest.mark.parametrize(
        "kwargs",
        [{"volume_db": 31}, {"volume_db": -100.5}, {"pan": 101}, {"pan": float("inf")}, {}],
    )
    def test_out_of_range_refused_not_clamped(self, env, kwargs):
        tl, _ = env["install"]()
        with pytest.raises(ValueError):
            call("set_audio_clip_level", "a1", **kwargs)
        assert tl.items[0].props["AudioVolume"] == 0.0

    def test_refusal_names_the_failed_key(self, env):
        tl, _ = env["install"]()
        tl.items[0].props.pop("AudioPan")
        with pytest.raises(WriteNotApplied, match="AudioPan"):
            call("set_audio_clip_level", "a1", pan=10)

    def test_readback_mismatch_raises(self, env):
        tl, _ = env["install"]()
        item = tl.items[0]
        item.SetProperties = lambda m: True  # accepted, never stored
        with pytest.raises(WriteNotApplied, match="read back"):
            call("set_audio_clip_level", "a1", volume_db=-6.0)

    def test_pre_21_1_item_refused(self, env):
        env["install"](items=[AudioItem("a1", props=False)])
        with pytest.raises(ResolveError, match="21.1"):
            call("set_audio_clip_level", "a1", volume_db=-6.0)


class TestClipProperties:
    def test_all_keys_present(self, env):
        env["install"]()
        out = call("get_audio_clip_properties", "a1")
        assert set(out["properties"]) == set(fairlight._AUDIO_PROPERTY_KEYS)
        assert out["properties"]["AudioVolume"] == 0.0

    def test_unlisted_key_is_null_not_omitted(self, env):
        tl, _ = env["install"]()
        del tl.items[0].props["AudioPitchCents"]
        out = call("get_audio_clip_properties", "a1")
        assert out["properties"]["AudioPitchCents"] is None

    def test_pre_21_1_refused(self, env):
        env["install"](items=[AudioItem("a1", props=False)])
        with pytest.raises(ResolveError, match="21.1"):
            call("get_audio_clip_properties", "a1")


# ---------------------------------------------------------------------------
# P-012 analysis
# ---------------------------------------------------------------------------


class TestAnalyze:
    def test_per_item_rows(self, env):
        tl, _ = env["install"]()
        tl.items[1].analysis = {"Integrated": -14.1, "TruePeak": -1.86}
        out = call("analyze_audio_levels", ["a1", "a2"], "EBU R128")
        assert out["source"] == "Resolve AnalyzeAudioLevels"
        assert [r["integrated_lufs"] for r in out["items"]] == [-18.2, -14.1]
        assert out["items"][1]["true_peak_dbfs"] == -1.86
        assert all(r["measured"] for r in out["items"])

    def test_minus_100_is_not_a_loudness(self, env):
        tl, _ = env["install"]()
        tl.items[0].analysis = {"Integrated": -100.0, "TruePeak": -100.0}
        row = call("analyze_audio_levels", ["a1"], "EBU R128")["items"][0]
        assert row["integrated_lufs"] is None and row["true_peak_dbfs"] is None
        assert row["measured"] is False

    @pytest.mark.parametrize("standard", ["Sample Peak Program", "True Peak", "nope", ""])
    def test_peak_modes_and_unknown_names_refused_before_resolve(self, env, standard):
        tl, _ = env["install"]()
        with pytest.raises(ValueError, match="EBU R128"):
            call("analyze_audio_levels", ["a1"], standard)
        assert tl.items[0].analysed == []

    def test_non_dict_return_raises(self, env):
        tl, _ = env["install"]()
        tl.items[0].AnalyzeAudioLevels = lambda s: None
        with pytest.raises(ResolveError, match="returned None"):
            call("analyze_audio_levels", ["a1"], "EBU R128")

    def test_transition_and_empty_refused(self, env):
        env["install"](items=[Transition("x1", "")])
        with pytest.raises(InvalidAddress):
            call("analyze_audio_levels", ["x1"], "EBU R128")
        with pytest.raises(ValueError):
            call("analyze_audio_levels", [], "EBU R128")


# ---------------------------------------------------------------------------
# P-010 / P-011 source channel mapping
# ---------------------------------------------------------------------------


def stereo_item():
    return AudioItem("s1", "lr.wav", channels=2)


def mapping(idx, mute=False, kind="stereo"):
    return {"track_mapping": {"1": {"channel_idx": idx, "mute": mute, "type": kind}}}


class TestChannelMapping:
    def test_get_returns_parsed_and_raw(self, env):
        env["install"](items=[stereo_item()])
        out = call("get_source_audio_channel_mapping", "s1")
        assert out["mapping"]["track_mapping"]["1"]["channel_idx"] == [1, 2]
        assert json.loads(out["raw"]) == out["mapping"]

    def test_raw_string_round_trips_unchanged(self, env):
        tl, _ = env["install"](items=[stereo_item()])
        raw = call("get_source_audio_channel_mapping", "s1")["raw"]
        out = call("set_source_audio_channel_mapping", "s1", raw)
        assert out["verified"] is True and out["previous"] == raw
        sent = json.loads(tl.items[0].mapping_sets[0])
        assert set(sent) == {"track_mapping"}  # the ignored sections are not sent

    def test_swap_and_mute(self, env):
        env["install"](items=[stereo_item()])
        out = call("set_source_audio_channel_mapping", "s1", mapping([2, 1]))
        assert out["readback"]["1"]["channel_idx"] == [2, 1]
        out = call("set_source_audio_channel_mapping", "s1", json.dumps(mapping([1, 2], mute=True)))
        assert out["readback"]["1"]["mute"] is True

    @pytest.mark.parametrize(
        "bad, match",
        [
            (mapping([1, 5]), "1..2"),  # Resolve would store 0
            (mapping([1]), "needs 2"),
            (mapping([1, 2], kind="bogus"), "valid channel type"),
            (mapping([1, "2"]), "whole numbers"),
            (mapping([1, -1]), "1..2"),
            (mapping([1, 2], mute="no"), "mute"),
            ({"track_mapping": {}}, "exactly one"),
            (
                {
                    "track_mapping": {
                        "1": {"channel_idx": [1, 2], "mute": False, "type": "stereo"},
                        "2": {"channel_idx": [1, 2], "mute": False, "type": "stereo"},
                    }
                },
                "exactly one",
            ),
            ({"embedded_audio_channels": 2}, "track_mapping"),
            ("{nope", "JSON"),
            ([], "track_mapping"),
        ],
    )
    def test_refused_before_resolve(self, env, bad, match):
        tl, _ = env["install"](items=[stereo_item()])
        with pytest.raises(ValueError, match=match):
            call("set_source_audio_channel_mapping", "s1", bad)
        assert tl.items[0].mapping_sets == []

    def test_unconnected_channel_allowed(self, env):
        env["install"](items=[stereo_item()])
        out = call("set_source_audio_channel_mapping", "s1", mapping([1, 0]))
        assert out["readback"]["1"]["channel_idx"] == [1, 0]

    def test_mono_type_on_stereo_source(self, env):
        env["install"](items=[stereo_item()])
        out = call("set_source_audio_channel_mapping", "s1", mapping([2], kind="mono"))
        assert out["readback"]["1"]["type"] == "mono"

    def test_false_return_raises(self, env):
        tl, _ = env["install"](items=[stereo_item()])
        tl.items[0].SetSourceAudioChannelMapping = lambda raw: False
        with pytest.raises(WriteNotApplied):
            call("set_source_audio_channel_mapping", "s1", mapping([2, 1]))

    def test_readback_mismatch_raises(self, env):
        tl, _ = env["install"](items=[stereo_item()])
        tl.items[0].SetSourceAudioChannelMapping = lambda raw: True
        with pytest.raises(WriteNotApplied, match="read back"):
            call("set_source_audio_channel_mapping", "s1", mapping([2, 1]))

    def test_linked_audio_channels_count_as_source_channels(self, env):
        item = stereo_item()
        item.mapping["linked_audio"] = {"1": {"channels": 2, "offset": 0, "path": "/x.wav"}}
        item.mapping["embedded_audio_channels"] = 2
        env["install"](items=[item])
        # the fake clamps to embedded channels; the validator alone must accept 1..4
        fairlight._validate_mapping(mapping([3, 4]), item.mapping)
        with pytest.raises(ValueError):
            fairlight._validate_mapping(mapping([3, 5]), item.mapping)

    def test_adaptive_types_have_their_channel_count(self):
        assert fairlight._MAPPING_CHANNELS["adaptive_12"] == 12
        assert fairlight._MAPPING_CHANNELS["5.1_film"] == 6
        assert fairlight._MAPPING_CHANNELS["lcrs"] == 4


# ---------------------------------------------------------------------------
# P-008 speech generation
# ---------------------------------------------------------------------------


class TestGenerateSpeech:
    def test_always_sends_addtotimeline_false(self, env):
        # Measured on 21.2.1.7: Resolve adds the clip to the timeline when the key is absent.
        tl, project = env["install"]()
        out = call("generate_speech", "Hello there.")
        settings, timecode = project.speech_calls[0]
        assert settings == {
            "TextInput": "Hello there.",
            "VoiceModel": "Female 1",
            "AddToTimeline": False,
        }
        assert timecode is None
        assert out["clip"].endswith(".wav") and out["added_to_timeline"] is False
        assert len(tl.items) == 2

    def test_optional_keys_only_when_given(self, env):
        _, project = env["install"]()
        call(
            "generate_speech",
            "Hi",
            "Male 1",
            speed=1.5,
            variation=0.2,
            pitch=-1,
            generation_id=7,
            filename="take",
        )
        settings, _ = project.speech_calls[0]
        assert (
            settings["Speed"] == 1.5 and settings["Variation"] == 0.2 and settings["Pitch"] == -1.0
        )
        assert settings["GenerationID"] == 7 and settings["Filename"] == "take"
        assert "AudioTrack" not in settings and "CustomVoiceFile" not in settings

    def test_add_to_timeline_with_track_and_timecode(self, env):
        tl, project = env["install"]()
        out = call(
            "generate_speech", "Hi", add_to_timeline=True, audio_track=2, timecode="01:00:12:00"
        )
        settings, timecode = project.speech_calls[0]
        assert settings["AddToTimeline"] is True and settings["AudioTrack"] == 2
        assert timecode == "01:00:12:00"
        assert out["added_to_timeline"] is True and len(tl.items) == 3

    def test_placement_that_did_not_happen_raises(self, env):
        _, project = env["install"]()
        project.GenerateSpeech = lambda s, tc=None: Speech()  # returns a clip, places nothing
        with pytest.raises(WriteNotApplied, match="expected 1"):
            call("generate_speech", "Hi", add_to_timeline=True)

    def test_clip_added_when_not_asked_raises(self, env):
        tl, project = env["install"]()

        def generate(settings, tc=None):
            tl.items.append(AudioItem("gen"))
            return Speech()

        project.GenerateSpeech = generate
        with pytest.raises(WriteNotApplied, match="expected 0"):
            call("generate_speech", "Hi")

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"text": ""}, "350"),
            ({"text": "x" * 351}, "350"),
            ({"text": "Hi", "speed": 10.5}, "speed"),
            ({"text": "Hi", "variation": 1.5}, "variation"),
            ({"text": "Hi", "pitch": -2.5}, "pitch"),
            ({"text": "Hi", "speed": True}, "finite"),
            ({"text": "Hi", "generation_id": 0}, "generation_id"),
            ({"text": "Hi", "voice_model": " "}, "voice_model"),
            ({"text": "Hi", "voice_model": "Custom Voice"}, "custom_voice_file"),
            (
                {"text": "Hi", "voice_model": "Custom Voice", "custom_voice_file": "/no/such.wav"},
                "does not exist",
            ),
            ({"text": "Hi", "custom_voice_file": "/x.wav"}, "Custom Voice"),
            ({"text": "Hi", "timecode": "01:00:00:00"}, "add_to_timeline"),
            ({"text": "Hi", "filename": "a/b"}, "filename"),
            ({"text": "Hi", "audio_track": -1}, "audio_track"),
            ({"text": "Hi", "add_to_timeline": "yes"}, "add_to_timeline"),
        ],
    )
    def test_refused_before_resolve(self, env, kwargs, match):
        _, project = env["install"]()
        with pytest.raises(ValueError, match=match):
            call("generate_speech", **kwargs)
        assert project.speech_calls == []

    def test_custom_voice_file_passed_through(self, env, tmp_path):
        _, project = env["install"]()
        sample = tmp_path / "me.wav"
        sample.write_bytes(b"RIFF")
        call("generate_speech", "Hi", "Custom Voice", custom_voice_file=str(sample))
        assert project.speech_calls[0][0]["CustomVoiceFile"] == str(sample)

    def test_none_return_raises_with_the_usual_causes(self, env):
        env["install"]()[1].speech_result = None
        with pytest.raises(WriteNotApplied, match="350"):
            call("generate_speech", "Hi")

    def test_string_return_is_the_reason(self, env):
        env["install"]()[1].speech_result = "model not ready"
        with pytest.raises(WriteNotApplied, match="model not ready"):
            call("generate_speech", "Hi")

    def test_extra_not_installed_refused_before_the_call(self, env):
        _, project = env["install"](resolve=Resolve(status="notInstalled"))
        with pytest.raises(ResolveError, match="notInstalled"):
            call("generate_speech", "Hi")
        assert project.speech_calls == []

    def test_timeline_change_raises(self, env):
        tl, project = env["install"]()
        other = Timeline([])
        other.GetUniqueId = lambda: "tl2"

        def generate(settings, tc=None):
            project.tl = other
            return Speech()

        project.GenerateSpeech = generate
        with pytest.raises(WriteNotApplied, match="current project or timeline"):
            call("generate_speech", "Hi")


# ---------------------------------------------------------------------------
# P-009 boundary report
# ---------------------------------------------------------------------------


class TestBoundaryReport:
    def test_shape(self, env):
        env["install"]()
        out = call("audio_boundary_report")
        assert out["build"] == "21.2.1.7" and out["studio"] is True
        assert out["methods"]["Timeline.NormalizeAudioLevel"] is True
        assert out["methods"]["TimelineItem.AnalyzeAudioLevels"] is True
        assert out["methods"]["Resolve.GetExtrasPackages"] is True
        assert out["speech_generator_extra"] == {
            "name": "AI Speech Generator",
            "status": "installed",
        }
        assert out["audio_tracks"][0]["items_by_kind"] == {"clip": 2}
        assert out["audio_tracks"][0]["voice_isolation"] == {"isEnabled": True, "amount": 40}
        assert any("track volume" in limit for limit in out["limits"])

    def test_item_methods_are_null_without_an_audio_clip(self, env):
        env["install"](items=[])
        out = call("audio_boundary_report")
        assert out["methods"]["TimelineItem.AnalyzeAudioLevels"] is None
        assert out["methods"]["Timeline.NormalizeAudioLevel"] is True

    def test_missing_method_reported_false(self, env):
        tl, _ = env["install"]()
        tl.items[0].AnalyzeAudioLevels = None
        out = call("audio_boundary_report")
        assert out["methods"]["TimelineItem.AnalyzeAudioLevels"] is False
