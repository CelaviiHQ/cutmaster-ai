"""L7-O-011 and L7-O-013 with fakes: the image-model call, and the version / node / export sequence.

No Resolve and no Gemini.  The fitted numbers themselves are tested in ``test_v7_l7_lookfit``.
"""

from __future__ import annotations

import contextlib
import json
import os
import pathlib
import shutil
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from test_v7_l7_lookfit import (
    KNOWN_OFFSET,
    KNOWN_POWER,
    KNOWN_SLOPE,
    _gradient,
    _vf,
    known_cdl_filter,
)

from cutmaster_ai.errors import AddressNotFound, InvalidAddress
from cutmaster_ai.intelligence import llm, look_reference
from cutmaster_ai.safety import classes
from cutmaster_ai.utils import lookfit
from cutmaster_ai.workflows import look_match

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None, reason="ffmpeg makes and reads the test frames"
)

ITEM_ID = "item-0001"
TIMELINE_ID = "tl-0001"


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeGraph:
    def __init__(self, luts=None):
        self.luts = dict(luts or {})
        self.set_calls = []

    def GetNumNodes(self):
        return 1

    def GetLUT(self, node):
        return self.luts.get(node, "")

    def SetLUT(self, node, path):
        self.set_calls.append((node, path))
        self.luts[node] = path
        return True


class FakeItem:
    def __init__(self, start=86400, end=86500, graph=None):
        self.start, self.end = start, end
        self.graph = graph or FakeGraph()
        self.cdl = {"Slope": "1 1 1", "Offset": "0 0 0", "Power": "1 1 1", "Saturation": 1.0}
        self.cdl_writes = []

    def GetStart(self):
        return self.start

    def GetEnd(self):
        return self.end

    def GetUniqueId(self):
        return ITEM_ID

    def GetName(self):
        return "shot A"

    def GetNodeGraph(self, layer=1):
        return self.graph

    def SetCDL(self, payload):
        self.cdl_writes.append(dict(payload))
        self.cdl = {
            "Slope": payload["Slope"],
            "Offset": payload["Offset"],
            "Power": payload["Power"],
            "Saturation": float(payload["Saturation"]),
        }
        return True

    def GetCDL(self, node):
        return {"NodeIndex": node, **self.cdl}


class FakeTimeline:
    def GetUniqueId(self):
        return TIMELINE_ID

    def GetName(self):
        return "L7-LOOK"


class FakeProject:
    def __init__(self):
        self.tl = FakeTimeline()

    def GetCurrentTimeline(self):
        return self.tl

    def RefreshLUTList(self):
        return True


@pytest.fixture(scope="module")
def pictures(tmp_path_factory):
    d = tmp_path_factory.mktemp("look-match")
    raw = d / "raw.png"
    _gradient(raw, 3)
    ref = d / "ref.png"
    _vf(raw, ref, known_cdl_filter())
    return d, raw, ref


@pytest.fixture
def resolve(monkeypatch, pictures, tmp_path):
    """A fake project, item and version list wired into ``look_match``; records every write."""
    _, raw, ref = pictures
    project, item = FakeProject(), FakeItem()
    log = SimpleNamespace(versions=["Version 1"], current="Version 1", events=[], item=item)

    def add_version(name, timeline_item_id=""):
        log.versions.append(name)
        log.current = name
        log.events.append(("add_version", name))
        return json.dumps({"status": "added", "versions": log.versions, "current": name})

    def list_versions(timeline_item_id=""):
        return json.dumps({"versions": log.versions, "current": log.current})

    def export_frame(tl, frame, dest):
        # "pre" frames show the clip with the node cleared (= raw); "graded" ones are perfect
        shutil.copyfile(raw if os.path.basename(dest).startswith("pre-") else ref, dest)
        log.events.append(("export", os.path.basename(dest), frame))
        return dest

    def install(path, overwrite=False, project=None):
        log.events.append(("install_lut", os.path.basename(path)))
        return {"set_lut_path": f"MCP/{os.path.basename(path)}"}

    monkeypatch.setattr(look_match, "_boilerplate", lambda: (None, project, None))
    monkeypatch.setattr(look_match, "pick_gradeable_item", lambda *a, **k: (project.tl, item, None))
    monkeypatch.setattr(look_match, "resolve_graph", lambda *a, **k: item.graph)
    monkeypatch.setattr(look_match, "cutmaster_add_version", add_version)
    monkeypatch.setattr(look_match, "cutmaster_list_versions", list_versions)
    monkeypatch.setattr(look_match, "_export_frame", export_frame)
    monkeypatch.setattr(look_match, "install_lut_checked", install)
    return log


def manifest_dir(tmp_path, pictures, **extra):
    _, raw, ref = pictures
    folder = tmp_path / "look"
    folder.mkdir()
    shutil.copyfile(raw, folder / "raw.png")
    shutil.copyfile(ref, folder / "reference.png")
    manifest = {
        "raw_path": str(folder / "raw.png"),
        "reference_path": str(folder / "reference.png"),
        "timeline_id": TIMELINE_ID,
        "timeline": "L7-LOOK",
        "item_id": ITEM_ID,
        "frame": 86450,
        **extra,
    }
    (folder / look_match.MANIFEST).write_text(json.dumps(manifest))
    return str(folder)


# ---------------------------------------------------------------------------
# match_look
# ---------------------------------------------------------------------------


def test_cdl_mode_clears_the_node_then_writes_the_fitted_cdl_on_a_new_version(
    resolve, pictures, tmp_path
):
    folder = manifest_dir(tmp_path, pictures)
    result = look_match.match_look(folder, mode="cdl")

    assert resolve.events[0] == ("add_version", result["version"])
    assert result["previous_version"] == "Version 1"
    assert result["mode"] == "cdl" and result["applied"] is True
    first, second = resolve.item.cdl_writes  # the identity reset, then the fitted CDL
    assert first["Slope"].split() == ["1.0", "1.0", "1.0"] and first["Saturation"] == "1.0"
    fitted = [float(x) for x in second["Slope"].split()]
    assert all(abs(a - b) < 0.03 for a, b in zip(fitted, KNOWN_SLOPE, strict=True))
    assert all(
        abs(float(a) - b) < 0.05
        for a, b in zip(second["Offset"].split(), KNOWN_OFFSET, strict=True)
    )
    assert all(
        abs(float(a) - b) < 0.05 for a, b in zip(second["Power"].split(), KNOWN_POWER, strict=True)
    )
    stage = result["passes"][0]
    assert stage["written"]["kind"] == "cdl" and stage["written"]["verified"] is True
    assert (
        result["after_vs_reference"]["rms_8bit"] < 1.0 < result["baseline_vs_reference"]["rms_8bit"]
    )
    # the export is at the frame the look was made on
    assert ("export", "graded-cdl-p1.png", 86450) in resolve.events
    assert os.path.isfile(os.path.join(folder, f"match-{result['version']}.json"))
    assert os.path.isfile(os.path.join(folder, "fit.cube"))


def test_lut_mode_clears_a_previous_lut_and_applies_the_installed_cube(resolve, pictures, tmp_path):
    resolve.item.graph.luts[1] = "MCP/earlier.cube"
    folder = manifest_dir(tmp_path, pictures)
    result = look_match.match_look(folder, mode="lut", version_name="CM-test")

    assert result["version"] == "CM-test"
    assert resolve.item.graph.set_calls[0] == (1, "")  # cleared before the new LUT
    node, path = resolve.item.graph.set_calls[-1]
    assert node == 1 and path.startswith("MCP/cm-look-") and path.endswith("-p1.cube")
    stage = result["passes"][0]
    assert stage["node_cleared"] == {"lut": "MCP/earlier.cube"}
    assert stage["written"]["kind"] == "lut" and stage["written"]["verified"] is True
    assert os.path.isfile(stage["written"]["cube"])
    lookfit.parse_cube(pathlib.Path(stage["written"]["cube"]).read_text())  # a valid 17-point cube


def test_second_pass_adds_a_second_version_with_a_composed_lut(resolve, pictures, tmp_path):
    folder = manifest_dir(tmp_path, pictures)
    result = look_match.match_look(folder, mode="auto", second_pass=True, version_name="CM-two")

    assert [s["version"] for s in result["passes"]] == ["CM-two", "CM-two-p2"]
    assert [e for e in resolve.events if e[0] == "add_version"] == [
        ("add_version", "CM-two"),
        ("add_version", "CM-two-p2"),
    ]
    assert all(s["written"]["kind"] == "lut" for s in result["passes"])
    assert result["version"] == "CM-two-p2"


def test_apply_false_fits_and_reports_without_touching_resolve(resolve, pictures, tmp_path):
    folder = manifest_dir(tmp_path, pictures)
    result = look_match.match_look(folder, mode="cdl", apply=False)
    assert result["applied"] is False and "passes" not in result
    assert resolve.events == [] and resolve.item.cdl_writes == []
    assert result["fit"]["cdl"]["rms_8bit_flat"] < 1.0


def test_a_reference_of_another_timeline_or_a_bad_request_is_refused(resolve, pictures, tmp_path):
    (tmp_path / "other").mkdir()
    folder = manifest_dir(tmp_path / "other", pictures, timeline_id="some-other-timeline")
    with pytest.raises(AddressNotFound, match="not the current one"):
        look_match.match_look(folder)
    good = manifest_dir(tmp_path, pictures)
    with pytest.raises(InvalidAddress, match="mode must be"):
        look_match.match_look(good, mode="curves")
    with pytest.raises(InvalidAddress, match="second_pass"):
        look_match.match_look(good, mode="cdl", second_pass=True)
    with pytest.raises(AddressNotFound, match="No look.json"):
        look_match.match_look(str(tmp_path / "nothing-here"))
    assert resolve.events == []


def test_a_clip_that_does_not_match_the_raw_frame_is_warned_about(
    resolve, pictures, tmp_path, monkeypatch
):
    _, _, ref = pictures
    # the clip, with the node cleared, shows something else: the "pre" export is the reference

    def export_reference(tl, frame, dest):
        shutil.copyfile(ref, dest)
        return dest

    monkeypatch.setattr(look_match, "_export_frame", export_reference)
    folder = manifest_dir(tmp_path, pictures)
    result = look_match.match_look(folder, mode="cdl")
    assert any("differs from the raw frame" in w for w in result["warnings"])


def test_choose_mode_prefers_the_lut_only_when_it_wins_held_out():
    def report(cdl, lut):
        return {"holdout": {"cdl": {"delta_e_mean": cdl}, "lut": {"delta_e_mean": lut}}}

    assert look_match.choose_mode("cdl", report(5, 1)) == "cdl"
    assert look_match.choose_mode("lut", report(1, 5)) == "lut"
    assert look_match.choose_mode("auto", report(4.0, 2.0)) == "lut"
    assert look_match.choose_mode("auto", report(2.0, 1.9)) == "cdl"
    assert look_match.choose_mode("auto", {}) == "cdl"


def test_the_new_tools_have_a_safety_class():
    assert "generate_look_reference" in classes.WRITE_EXACT
    assert "generate_look_reference" in classes.OPEN_WORLD
    assert "match_look" in classes.WRITE_EXACT
    assert "match_look" not in classes.OPEN_WORLD  # the fit is local


# ---------------------------------------------------------------------------
# call_image and generate_look_reference
# ---------------------------------------------------------------------------


def _png(path):
    with open(path, "rb") as fh:
        return fh.read()


def _image_response(png: bytes, words="Regraded.", tokens=(1300, 1290)):
    resp = MagicMock()
    resp.candidates = [
        SimpleNamespace(
            content=SimpleNamespace(
                parts=[
                    SimpleNamespace(text=words, inline_data=None),
                    SimpleNamespace(
                        text=None, inline_data=SimpleNamespace(data=png, mime_type="image/png")
                    ),
                ]
            )
        )
    ]
    resp.usage_metadata = SimpleNamespace(
        prompt_token_count=tokens[0], candidates_token_count=tokens[1]
    )
    return resp


@pytest.fixture
def gemini(monkeypatch, pictures):
    _, _, ref = pictures
    client = MagicMock()
    client.models.generate_content.return_value = _image_response(_png(ref))
    monkeypatch.setattr(llm, "get_gemini_client", lambda: client)
    monkeypatch.delenv("CUTMASTER_LOOK_REFERENCE_MODEL", raising=False)
    llm.reset_usage()
    yield client
    llm.reset_usage()


def test_call_image_returns_the_picture_counts_the_call_and_asks_for_an_aspect(gemini, pictures):
    _, raw, _ = pictures
    out = llm.call_image(
        "look_reference", "regrade", [(_png(raw), "image/png")], aspect_ratio="16:9"
    )
    assert out.images[0][1] == "image/png" and out.text == "Regraded."
    call = gemini.models.generate_content.call_args.kwargs
    assert call["model"] == "gemini-nano-banana-3"  # the id the API lists as "Nano Banana 3"
    assert call["config"].image_config.aspect_ratio == "16:9"
    assert list(call["config"].response_modalities) == ["TEXT", "IMAGE"]
    snap = llm.usage_snapshot()["by_agent"]["look_reference"]
    assert snap == {"calls": 1, "tokens_in": 1300, "tokens_out": 1290, "images": 1}


def test_the_model_id_is_configurable_and_a_reply_without_an_image_is_an_error(
    gemini, pictures, monkeypatch
):
    _, raw, _ = pictures
    monkeypatch.setenv("CUTMASTER_LOOK_REFERENCE_MODEL", "gemini-nano-banana-2.1")
    refusal = MagicMock()
    refusal.candidates = [
        SimpleNamespace(
            content=SimpleNamespace(
                parts=[SimpleNamespace(text="I can't edit that.", inline_data=None)]
            )
        )
    ]
    refusal.usage_metadata = None
    gemini.models.generate_content.return_value = refusal
    with pytest.raises(llm.AgentError, match="no image.*I can't edit that"):
        llm.call_image("look_reference", "regrade", [(_png(raw), "image/png")])
    assert gemini.models.generate_content.call_args.kwargs["model"] == "gemini-nano-banana-2.1"
    assert llm.usage_snapshot()["total"]["calls"] == 1  # a refusal still cost a call


def test_aspect_choice_is_the_nearest_supported_ratio():
    assert look_reference.nearest_aspect(1920, 1080) == "16:9"
    assert look_reference.nearest_aspect(1080, 1920) == "9:16"
    assert look_reference.nearest_aspect(1000, 1000) == "1:1"
    assert look_reference.nearest_aspect(2048, 858) == "21:9"


@pytest.fixture
def look_world(monkeypatch, pictures, tmp_path):
    _, raw, _ = pictures
    item = FakeItem()
    project = FakeProject()
    monkeypatch.setattr(look_reference, "_boilerplate", lambda: (None, project, None))
    monkeypatch.setattr(look_reference, "resolve_item", lambda tl, ref: item)

    @contextlib.contextmanager
    def captured(frames, **kw):
        assert list(frames) == [86450] and kw["format"] == "png"
        yield [
            {
                "path": str(raw),
                "frame": 86450,
                "timecode": "01:00:00:10",
                "width": 480,
                "height": 270,
            }
        ]

    monkeypatch.setattr(look_reference.media, "captured_frames", captured)
    return item, project


def test_generate_look_reference_saves_both_images_and_a_manifest_bound_to_the_clip(
    gemini, look_world, tmp_path
):
    result = look_reference.generate_look_reference(
        "faded 90s film, warm highlights",
        timeline_item_id=ITEM_ID,
        frame=86450,
        output_dir=str(tmp_path / "looks"),
    )
    assert os.path.isfile(result["raw_path"]) and os.path.isfile(result["reference_path"])
    assert result["item_id"] == ITEM_ID and result["timeline_id"] == TIMELINE_ID
    assert result["frame"] == 86450 and result["model"] == "gemini-nano-banana-3"
    assert result["aspect_ratio_requested"] == "16:9"
    assert result["usage"] == {
        "calls": 1, "tokens_in": 1300, "tokens_out": 1290, "images_in": 1, "images_out": 1
    }  # fmt: skip
    assert result["data_sent"]["images"] == 1
    assert result["structure"]["colour_only"] is True  # the fake "model" only regraded the frame
    saved = json.loads(pathlib.Path(result["dir"], look_reference.MANIFEST).read_text())
    assert saved["reference_path"] == result["reference_path"]
    sent = gemini.models.generate_content.call_args.kwargs["contents"]
    assert "faded 90s film, warm highlights" in sent[0] and "Change colour only" in sent[0]
    assert len(sent) == 2  # the prompt and one frame


def test_generate_look_reference_checks_before_it_spends(gemini, look_world, tmp_path):
    with pytest.raises(ValueError, match="describe the aesthetic"):
        look_reference.generate_look_reference("  ", output_dir=str(tmp_path))
    with pytest.raises(AddressNotFound, match="outside the clip"):
        look_reference.generate_look_reference(
            "teal", timeline_item_id=ITEM_ID, frame=1, output_dir=str(tmp_path)
        )
    assert gemini.models.generate_content.call_count == 0
