"""L5 Phase 3: .setting template install (P-016, P-017) and API surface search (P-040)."""

from __future__ import annotations

import json

import pytest

from cutmaster_ai.errors import AddressNotFound, InvalidAddress, WriteNotApplied
from cutmaster_ai.tools import fuse_plugins, fusion, scripting


@pytest.fixture
def tdir(tmp_path, monkeypatch):
    monkeypatch.setenv("CUTMASTER_FUSION_TEMPLATE_DIR", str(tmp_path / "Templates"))
    monkeypatch.delenv(scripting.CODE_EXEC_ENV, raising=False)
    return tmp_path / "Templates"


def install(**kw):
    return json.loads(fuse_plugins.cutmaster_install_fusion_template(**kw))


def raw(**kw):
    return fuse_plugins.cutmaster_install_fusion_template.__wrapped__(**kw)


# P-017 -----------------------------------------------------------------------


def test_the_bundled_pack_has_twelve_clean_files():
    listing = fuse_plugins.settings_listing()
    assert len(listing) == 12
    assert "blur" not in " ".join(listing)  # the upstream test fixture is left out
    for tid, meta in listing.items():
        text = (fuse_plugins._SETTINGS_DIR / f"{meta['name']}.setting").read_text(encoding="utf-8")
        assert fuse_plugins.check_setting_text(text) == [], tid
        assert fusion.scan_embedded_scripts(text) == [], tid
        assert "MCPTest" not in text
    assert (fuse_plugins._SETTINGS_DIR / "NOTICE").read_text().startswith("These .setting")


def test_each_category_has_its_templates():
    cats = {}
    for meta in fuse_plugins.settings_listing().values():
        cats.setdefault(meta["category"], []).append(meta["name"])
    assert {k: len(v) for k, v in cats.items()} == {
        "Effects": 3,
        "Transitions": 3,
        "Titles": 3,
        "Generators": 3,
    }


def test_list_fuse_templates_names_the_settings():
    out = json.loads(fuse_plugins.cutmaster_list_fuse_templates())
    assert out["settings"]["fade_title"]["category"] == "Titles"
    assert out["count"] == len(out["templates"])


@pytest.mark.parametrize("name", ["Title", "Fade Title", "Lower Third"])
def test_title_colour_controls_drive_the_text_not_the_background(name):
    # Measured 21.2.1.7: on Text+ `Red/Green/Blue/Alpha` are the *Background* colour and the text
    # colour is `Red1/Green1/Blue1/Alpha1`; the exposed "Color" controls wrote the background and a
    # title rendered as a solid white frame.
    text = (fuse_plugins._SETTINGS_DIR / f"{name}.setting").read_text(encoding="utf-8")
    for channel in ("Red", "Green", "Blue", "Alpha"):
        assert f'Source = "{channel}1",' in text
        assert f'Source = "{channel}",' not in text
        assert f"\t{channel} = Input {{ Value = 1, }}," not in text


# P-016 -----------------------------------------------------------------------


def test_install_by_template_id_lands_in_the_edit_category_folder(tdir):
    out = install(template_id="fade_title")
    assert out["lifecycle"] == "available_now" and out["overwritten"] is False
    assert (tdir / "Edit" / "Titles" / "Fade Title.setting").is_file()
    assert install(template_id="glow")["lifecycle"] == "restart_resolve"  # Effects list is static
    assert out["embedded_scripts"] == []


def test_install_refuses_a_repeat_unless_overwrite(tdir):
    install(template_id="glow")
    with pytest.raises(WriteNotApplied, match="already exists"):
        raw(template_id="glow")
    assert install(template_id="glow", overwrite=True)["overwritten"] is True


def test_edit_page_takes_only_the_four_categories(tdir):
    with pytest.raises(InvalidAddress, match="Fusion page only"):
        raw(template_id="glow", category="Tools")
    out = install(template_id="glow", page="Fusion", category="Tools")
    assert out["path"].endswith("Fusion/Tools/Glow.setting")
    with pytest.raises(InvalidAddress, match="page"):
        raw(template_id="glow", page="Color")


def test_install_needs_exactly_one_source_and_a_known_template(tdir):
    with pytest.raises(InvalidAddress, match="exactly one"):
        raw()
    with pytest.raises(InvalidAddress, match="exactly one"):
        raw(template_id="glow", source_path="/x.setting")
    with pytest.raises(AddressNotFound):
        raw(template_id="nope")


def test_install_a_source_file_checks_it_first(tdir, tmp_path):
    good = tmp_path / "Mine.setting"
    good.write_text("{\n\tTools = ordered() {\n\t\tA = Blur {},\n\t}\n}\n")
    out = install(source_path=str(good), category="Effects", name="My Blur")
    assert out["path"].endswith("Edit/Effects/My Blur.setting")
    bad = tmp_path / "Bad.setting"
    bad.write_text("{\n\tTools = ordered() {\n\t\tA = Blur {,\n\t}\n}\n")
    with pytest.raises(InvalidAddress, match="unbalanced"):
        raw(source_path=str(bad), category="Effects")
    notool = tmp_path / "NoTools.setting"
    notool.write_text("hello")
    with pytest.raises(InvalidAddress, match="Tools = ordered"):
        raw(source_path=str(notool), category="Effects")
    with pytest.raises(InvalidAddress, match="category"):
        raw(source_path=str(good))


def test_braces_in_strings_and_comments_do_not_count(tdir, tmp_path):
    f = tmp_path / "Quote.setting"
    f.write_text('{\n\tTools = ordered() {\n\t\tT = TextPlus { Value = "} {{", }, -- {\n\t}\n}\n')
    assert install(source_path=str(f), category="Titles")["installed"] is True


def test_render_scripts_are_listed_and_refused_when_code_execution_is_off(
    tdir, tmp_path, monkeypatch
):
    f = tmp_path / "Script.setting"
    f.write_text(
        '{\n\tTools = ordered() {\n\t\tB = Blur { Inputs = { FrameRenderScript = Input { Value = "x = 1", }, }, },\n\t}\n}\n'
    )
    out = install(source_path=str(f), category="Effects")
    assert out["embedded_scripts"] == ["FrameRenderScript"]
    monkeypatch.setenv(scripting.CODE_EXEC_ENV, "1")
    with pytest.raises(scripting.CodeExecutionDisabled):
        raw(source_path=str(f), category="Effects", name="Other")


def test_destination_cannot_escape_the_templates_folder(tdir):
    for name in ("../x", "a/b", ".hidden"):
        with pytest.raises(InvalidAddress):
            raw(template_id="glow", name=name)
    with pytest.raises(InvalidAddress):
        raw(template_id="glow", page="Fusion", category="../..")


# P-040 -----------------------------------------------------------------------


def call(fn, **kw):
    return json.loads(fn(**kw))


def test_search_lists_known_symbols_with_their_builds():
    out = call(scripting.cutmaster_search_api, query="GetFusionComp", object="TimelineItem")
    syms = {r["symbol"]: r for r in out["results"]}
    assert "TimelineItem.GetFusionCompByName" in syms
    row = syms["TimelineItem.GetFusionCompByName"]
    assert row["verdict"] == "available" and row["wrapped"] is True
    assert any("21.2.1" in b for b in row["available_on"])


def test_an_invented_name_reports_unavailable_with_its_trap():
    out = call(scripting.cutmaster_search_api, query="AddKeyframe")
    row = out["results"][0]
    assert row["symbol"] == "TimelineItem.AddKeyframe"
    assert row["verdict"] == "unavailable" and row["available_on"] == []
    assert row["trap"]["status"] == "absent"


def test_describe_returns_the_whole_trap_record_and_handles_bare_names():
    one = call(scripting.cutmaster_describe_api, symbol="TimelineItem.AddKeyframe")
    assert one["trap"]["recommended"] and one["trap"]["lane_step"]
    many = call(scripting.cutmaster_describe_api, symbol="GetFusionCompByName")
    assert {m["object"] for m in many["matches"]} >= {"TimelineItem"}
    none = call(scripting.cutmaster_describe_api, symbol="Timeline.NoSuchThing")
    assert none["found"] is False


def test_wrapped_is_false_for_a_method_nobody_calls():
    assert "GetFusionCompByName" in scripting._wrapped_methods()
    assert "AddKeyframe" not in scripting._wrapped_methods()


def test_search_requires_a_query_and_limits_results():
    with pytest.raises(ValueError):
        scripting.cutmaster_search_api.__wrapped__(query=" ")
    out = call(scripting.cutmaster_search_api, query="Get", limit=5)
    assert out["shown"] == 5 and out["count"] > 5
