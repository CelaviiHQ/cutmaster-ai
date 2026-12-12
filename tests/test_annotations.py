"""L0-F-010 / F-011: every tool has a safety class; unannotated tools are ratcheted."""

import asyncio
import json
from pathlib import Path

import pytest

import cutmaster_ai  # noqa: F401  (imports every tool module)
from cutmaster_ai.config import mcp
from cutmaster_ai.safety import annotations as ann
from cutmaster_ai.safety import classes as sc

BASELINE = Path(__file__).parent / "safety_unannotated_baseline.json"


@pytest.fixture(scope="module")
def tools():
    return asyncio.run(mcp.list_tools())


def test_every_registered_tool_is_classified(tools):
    names = [t.name for t in tools]
    assert len(names) >= 284
    assert len(sc.classify_all(names)) == len(names)


def test_unclassified_name_fails_with_its_name():
    with pytest.raises(sc.UnclassifiedTool, match="cutmaster_frobnicate_widgets"):
        sc.classify("cutmaster_frobnicate_widgets")


@pytest.mark.parametrize(
    "name,cls",
    [
        ("cutmaster_get_current_project", "read"),
        ("cutmaster_list_clips", "read"),
        ("cutmaster_frame_to_seconds", "read"),
        ("cutmaster_detect_vfr", "read"),
        ("cutmaster_detect_scene_cuts", "write"),
        ("cutmaster_create_subtitles_from_audio", "write"),
        ("cutmaster_export_edl", "write"),
        ("cutmaster_install_fuse", "write"),
        ("cutmaster_snapshot_project", "write"),
        ("cutmaster_append_subclips_with_ranges", "write"),
        ("cutmaster_set_clip_color", "write"),
        ("cutmaster_copy_grades", "destructive"),
        ("cutmaster_copy_grade_to_all", "destructive"),
        ("cutmaster_replace_clip", "destructive"),
        ("cutmaster_relink_clips", "destructive"),
        ("cutmaster_unlink_clips", "destructive"),
        ("cutmaster_restore_project", "destructive"),
        ("cutmaster_close_project", "destructive"),
        ("cutmaster_switch_database", "destructive"),
        ("cutmaster_load_version", "destructive"),
        ("cutmaster_remove_fuse", "destructive"),
        ("cutmaster_remove_dctl", "destructive"),
        ("cutmaster_clear_item_flags", "destructive"),
        ("cutmaster_delete_timeline_markers_by_color", "destructive"),
        ("cutmaster_reset_clip_grade", "destructive"),
        ("cutmaster_fusion_delete_tool", "destructive"),
        ("cutmaster_delete_fusion_comp", "destructive"),
        ("cutmaster_execute_python", "destructive"),
        ("cutmaster_execute_lua", "destructive"),
    ],
)
def test_known_classes(name, cls):
    assert sc.class_of(name) == cls


def test_code_exec_and_open_world():
    for n in (
        "execute_python",
        "execute_lua",
        "install_fuse",
        "install_dctl",
        "fusion_bulk_set_expressions",
    ):
        assert "code-exec" in ann.tool_kwargs("cutmaster_" + n)["tags"], n
    assert "code-exec" not in ann.tool_kwargs("cutmaster_install_lut_file")["tags"]
    for n in ("execute_python", "execute_lua", "analyze_frame", "transcribe_timeline"):
        assert ann.tool_kwargs("cutmaster_" + n)["annotations"]["openWorldHint"] is True, n
    assert ann.tool_kwargs("cutmaster_get_version")["annotations"]["openWorldHint"] is False


def test_annotation_shape():
    r = ann.tool_kwargs("cutmaster_get_current_project")
    assert r["annotations"] == {
        "readOnlyHint": True,
        "idempotentHint": True,
        "openWorldHint": False,
    }
    assert r["title"] == "Get current project"
    assert r["tags"] == {"safety:read"}
    d = ann.tool_kwargs("cutmaster_delete_project")["annotations"]
    assert d["destructiveHint"] is True and d["readOnlyHint"] is False
    w = ann.tool_kwargs("cutmaster_add_track")["annotations"]
    assert w["destructiveHint"] is False
    assert ann.tool_kwargs("cutmaster_execute_python")["meta"] == {
        ann.REQUIRES_USER_INTERACTION: True
    }
    assert ann.tool_kwargs("cutmaster_set_lut")["title"] == "Set LUT"
    assert ann.tool_kwargs("cutmaster_export_edl")["title"] == "Export EDL"


def test_merge_keeps_lane_values():
    out = ann.merge_kwargs(
        "cutmaster_add_track",
        {"annotations": {"idempotentHint": True}, "tags": {"x"}, "title": "Mine"},
    )
    assert out["annotations"]["idempotentHint"] is True
    assert out["annotations"]["readOnlyHint"] is False
    assert out["tags"] == {"x", "safety:write"}
    assert out["title"] == "Mine"


def test_no_read_only_tool_has_a_mutating_verb(tools):
    mutating = (
        "set_",
        "delete_",
        "remove_",
        "clear_",
        "add_",
        "create_",
        "import_",
        "install_",
        "reset_",
        "relink_",
        "unlink_",
    )
    bad = [
        t.name
        for t in tools
        if sc.class_of(t.name) == "read" and sc.bare(t.name).startswith(mutating)
    ]
    assert not bad, bad


def test_class_counts_are_plausible(tools):
    counts = {c: sum(1 for t in tools if sc.class_of(t.name) == c) for c in sc.CLASSES}
    assert counts["read"] > 70 and counts["write"] > 100 and counts["destructive"] > 35, counts


# ---------------------------------------------------------------------------
# Ratchet: a tool must carry explicit annotations, except those in the baseline
# ---------------------------------------------------------------------------


def test_unannotated_tools_only_shrink(tools):
    baseline = set(json.loads(BASELINE.read_text()))
    unannotated = {t.name for t in tools if not ann.is_annotated(t.annotations)}
    new = sorted(unannotated - baseline)
    assert not new, (
        f"tools without annotations that are not in {BASELINE.name}: {new}. "
        "Register them through the annotation wrapper (config.py) or pass "
        "safety.annotations.tool_kwargs(name) on the decorator."
    )
    stale = sorted(baseline - unannotated)
    assert not stale, (
        f"{len(stale)} tools in {BASELINE.name} are annotated now; delete them from the "
        f"baseline so it only shrinks: {stale[:10]}"
    )
