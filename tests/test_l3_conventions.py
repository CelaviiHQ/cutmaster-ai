"""L3 conventions (R-012, R-017, R-029, R-035, R-040, R-044, R-049, R-054, R-057): V0 checks.

The grep half of R-057 and the per-tool signature rules of the lane's files.
"""

import ast
import inspect
from pathlib import Path

import pytest

import cutmaster_ai  # noqa: F401  (registers every tool)
from cutmaster_ai.tools import (
    interchange,
    markers,
    timeline_edit,
    timeline_items,
    timeline_mgmt,
    timeline_native_ai,
)
from cutmaster_ai.workflows import assembly, conform

PKG = Path(__file__).resolve().parent.parent / "src" / "cutmaster_ai"
L3_FILES = [
    "tools/timeline_mgmt.py",
    "tools/timeline_edit.py",
    "tools/timeline_items.py",
    "tools/markers.py",
    "tools/timeline_native_ai.py",
    "tools/interchange.py",
    "workflows/assembly.py",
    "workflows/conform.py",
]
MODULES = [
    timeline_mgmt,
    timeline_edit,
    timeline_items,
    markers,
    timeline_native_ai,
    interchange,
    assembly,
    conform,
]
DEPRECATED = {"GetProperty", "SetProperty", "GetSetting", "SetSetting"}
FORMS_VIA_COMPAT = {"AppendToTimeline", "CreateTimelineFromClips"}


def _tools():
    out = {}
    for mod in MODULES:
        for name, obj in vars(mod).items():
            if name.startswith("cutmaster_") and callable(obj):
                out[name] = inspect.signature(getattr(obj, "__wrapped__", obj))
    return out


TOOLS = _tools()


class TestDeprecatedForms:
    """R-057: the compat helper is the only allowed site."""

    @pytest.mark.parametrize("rel", L3_FILES)
    def test_no_deprecated_call_and_no_direct_list_form_append(self, rel):
        tree = ast.parse((PKG / rel).read_text())
        bad = []
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in DEPRECATED | FORMS_VIA_COMPAT
            ):
                bad.append((node.func.attr, node.lineno))
        assert not bad, f"{rel}: call these through cutmaster_ai.compat: {bad}"


# Tools that address the project or the media pool rather than one timeline.
NOT_TIMELINE_SCOPED = {
    "cutmaster_list_timelines",
    "cutmaster_create_timeline",
    "cutmaster_create_timeline_from_clips",
    "cutmaster_set_current_timeline",
    "cutmaster_delete_timelines",
    "cutmaster_import_timeline",
    "cutmaster_import_timeline_file",
    "cutmaster_list_color_groups",
    "cutmaster_add_clip_marker",
    "cutmaster_get_clip_markers",
    "cutmaster_quick_assembly",
    "cutmaster_assembly_from_bin",
    "cutmaster_conform_timeline",
    "cutmaster_relink_offline_clips",
    # Phase 4: the build makes its own timeline; the checked import creates one
    "cutmaster_build_timeline_from_plan",
    "cutmaster_import_timeline_checked",
    # Phase 3: effects list is Resolve-wide; the pool-clip marker family addresses a pool clip;
    # the job status reads the project's last subtitle / scene-cut job
    "cutmaster_list_available_effects",
    "cutmaster_get_timeline_ai_job_status",
    "cutmaster_get_clip_marker_by_custom_data",
    "cutmaster_get_clip_marker_custom_data",
    "cutmaster_update_clip_marker_custom_data",
    "cutmaster_delete_clip_marker_at_frame",
    "cutmaster_delete_clip_markers_by_color",
    "cutmaster_delete_clip_marker_by_custom_data",
}


class TestSignatures:
    def test_every_timeline_scoped_tool_takes_a_timeline_argument(self):
        missing = [
            n
            for n, sig in TOOLS.items()
            if n not in NOT_TIMELINE_SCOPED
            and "timeline" not in sig.parameters
            and "timeline_name" not in sig.parameters
        ]
        # a handful address a media pool item or the project, not a timeline
        allowed = {"cutmaster_assign_to_color_group"} & set(missing)
        assert set(missing) - allowed == set(), missing

    def test_item_tools_take_ids_and_one_based_positions(self):
        item_tools = [n for n, s in TOOLS.items() if "item_index" in s.parameters]
        assert len(item_tools) >= 25
        for name in item_tools:
            params = TOOLS[name].parameters
            assert params["item_index"].default == 1, f"{name}: item_index must default to 1"
            assert "timeline_item_id" in params, name
            assert "timeline" in params, name
        for name in item_tools:
            fn = getattr(next(m for m in MODULES if hasattr(m, name)), name)
            doc = inspect.getdoc(getattr(fn, "__wrapped__", fn))
            assert "1-based item position" in doc, f"{name}: say that item_index is 1-based"

    def test_track_indexes_are_one_based_by_default(self):
        for name, sig in TOOLS.items():
            if (
                "track_index" in sig.parameters
                and sig.parameters["track_index"].default is not inspect.Parameter.empty
            ):
                assert sig.parameters["track_index"].default == 1, name

    def test_every_tool_has_a_docstring(self):
        for mod in MODULES:
            for name, obj in vars(mod).items():
                if name.startswith("cutmaster_") and callable(obj):
                    assert inspect.getdoc(getattr(obj, "__wrapped__", obj)), name

    def test_legacy_locator_keeps_its_zero_based_default(self):
        """Other lanes import it: it only gained keyword-only arguments (R-019)."""
        sig = inspect.signature(timeline_edit._get_timeline_item)
        assert sig.parameters["one_based"].default is False
