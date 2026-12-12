"""L5-R-026..R-029: chroma key workflow (fakes, no Resolve)."""

from __future__ import annotations

import json

import pytest
from l5_fakes import (
    FakeComp,
    FakeFusionItem,
    FakeResolveApp,
    patch_project,
    project_with,
    rooted_clip_comp,
)

from cutmaster_ai.errors import ResolveError
from cutmaster_ai.tools import fusion
from cutmaster_ai.workflows import chroma_key


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setattr(fusion, "READBACK_INTERVAL", 0.0)
    comp = FakeComp()
    mi = comp.add("MediaIn", "MediaIn1")
    mo = comp.add("MediaOut", "MediaOut1", {"Input": ("Image", None)})
    mo.inputs["Input"].source = mi
    item = FakeFusionItem("item1", "Green clip", {"Composition 1": comp})
    project, tl = project_with(item)
    app = FakeResolveApp()
    patch_project(monkeypatch, project)
    monkeypatch.setattr(chroma_key, "_boilerplate", lambda: (app, project, None))
    return type("E", (), {"comp": comp, "item": item, "project": project, "app": app, "tl": tl})


def run(**kw):
    return json.loads(chroma_key.cutmaster_chroma_key(**kw))


def keyers(comp):
    return [t for t in comp.tools if t.reg_id == "DeltaKeyer"]


def test_key_is_built_between_media_in_and_out_with_documented_ids(env):
    out = run(key_color="green")
    assert out["succeeded"] == 1 and out["failed"] == 0
    (keyer,) = keyers(env.comp)
    assert keyer.name == "CM_DeltaKeyer"
    assert keyer.inputs["Input"].source.name == "MediaIn1"
    assert env.comp.FindTool("MediaOut1").inputs["Input"].source is keyer
    written = out["results"][0]["written"]
    assert {"BackgroundRed", "BackgroundGreen", "BackgroundBlue", "Gain", "Balance"} <= set(written)
    assert written["BackgroundGreen"]["readback"] == 1.0
    assert all(w["verified"] for w in written.values())
    # the spill method is the string, not an index
    assert keyer.inputs["SpillMethod"].value == "Medium"
    assert keyer.inputs["ErodeDilate"].value == 0.001
    assert (
        "SpillStrength" not in written and "KeyColor" not in written and "BlurAlpha" not in written
    )


def test_blue_key_uses_welldone(env):
    run(key_color="blue")
    assert keyers(env.comp)[0].inputs["SpillMethod"].value == "WellDone"
    assert keyers(env.comp)[0].inputs["BackgroundBlue"].value == 1.0


def test_rerun_reuses_the_keyer(env):
    run()
    run(gain=1.5)
    assert len(keyers(env.comp)) == 1
    assert keyers(env.comp)[0].inputs["Gain"].value == 1.5
    assert env.comp.undo_depth == 0


def test_existing_chain_is_extended_not_cut(env):
    cc = env.comp.add("ColorCorrector", "CC1", {"Input": ("Image", None)})
    cc.inputs["Input"].source = env.comp.FindTool("MediaIn1")
    env.comp.FindTool("MediaOut1").inputs["Input"].source = cc
    run()
    (keyer,) = keyers(env.comp)
    assert keyer.inputs["Input"].source is cc
    assert cc.inputs["Input"].source.name == "MediaIn1"
    assert env.comp.FindTool("MediaOut1").inputs["Input"].source is keyer


def test_no_lock_and_unlocked_writes(env):
    run()
    assert all(not locked for (_n, _v, locked) in keyers(env.comp)[0].set_log)


def test_page_is_not_changed(env):
    # Measured on 21.2.1.7: the Fusion page is not needed, so the tool leaves the page alone.
    env.app.page = "edit"
    run()
    assert env.app.page == "edit"
    assert "fusion" not in env.app.calls


def test_missing_media_in_is_a_failure_not_unbound_local(env):
    env.comp.tools.remove(env.comp.FindTool("MediaIn1"))
    result = chroma_key._setup_chroma_key_comp(
        env.item, {"Red": 0, "Green": 1, "Blue": 0}, 1, 0, 0, 0, 0, 0, "green", 1
    )
    assert "No MediaIn" in result["error"]
    with pytest.raises(ResolveError, match="every clip"):
        chroma_key.cutmaster_chroma_key.__wrapped__()


def test_setup_exception_is_a_failure(env):
    env.comp.specs = {
        "DeltaKeyer": {k: v for k, v in env.comp.specs["DeltaKeyer"].items() if k != "Blur"}
    }
    result = chroma_key._setup_chroma_key_comp(
        env.item, {"Red": 0, "Green": 1, "Blue": 0}, 1, 0, 0.005, 0.005, 0.001, 0.002, "green", 1
    )
    assert "error" in result and "Blur" in result["error"]
    assert env.comp.undo_depth == 0


def test_write_that_does_not_read_back_is_a_failure(env):
    assert run()["succeeded"] == 1
    keyers(env.comp)[0].pending_reads = 99  # every read still shows the old value
    result = chroma_key._setup_chroma_key_comp(
        env.item, {"Red": 0, "Green": 1, "Blue": 0}, 2.0, 0, 0, 0, 0, 0, "green", 1
    )
    assert "did not read back" in result["error"]


def test_unknown_preset_and_spill_method_are_errors(env):
    with pytest.raises(ValueError, match="Unknown key color"):
        chroma_key.cutmaster_chroma_key.__wrapped__(key_color="magenta")
    with pytest.raises(ValueError, match="spill_method"):
        chroma_key.cutmaster_chroma_key.__wrapped__(spill_method="purple")


def test_apply_to_all_skips_non_clips(env):
    comp2 = rooted_clip_comp()
    clip2 = FakeFusionItem("item2", "Second", {"Composition 1": comp2})
    gen = FakeFusionItem("gen", "Gen", {}, media=False)
    env.tl.tracks["video"] = [[env.item, gen, clip2]]
    out = run(apply_to_all=True)
    assert out["clips_processed"] == 2 and out["succeeded"] == 2
    assert [s["item"] for s in out["skipped"]] == ["Gen"]
    assert len(keyers(comp2)) == 1


def test_item_by_id(env):
    out = run(timeline_item_id="item1")
    assert out["succeeded"] == 1


def test_defaults_are_inside_the_documented_ranges(env):
    out = run()
    assert out["results"][0]["warnings"] == []
