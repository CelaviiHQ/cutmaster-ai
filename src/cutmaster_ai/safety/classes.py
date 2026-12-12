"""Safety classification of every tool: read, write or destructive.

The class of a tool comes from its name (``cutmaster_`` stripped) in this
order: the explicit override tables first, then the longest matching verb
prefix.  A name that matches nothing raises :class:`UnclassifiedTool`, so a new
tool cannot ship unclassified.

This module is data and pure functions only.  It imports nothing from the rest
of the package, so any module (and the hook generator) can read it.

The classification of the 286 tools registered in December 2026 is a first
pass made by reading each tool.  Phase 2 lane agents apply and correct it for
the files they own; a correction is an edit to a table here plus a line in the
lane's changelog fragment.
"""

from __future__ import annotations

from dataclasses import dataclass

PREFIX = "cutmaster_"

READ = "read"
WRITE = "write"
DESTRUCTIVE = "destructive"
CLASSES = (READ, WRITE, DESTRUCTIVE)

# ---------------------------------------------------------------------------
# Verb-prefix tables (longest match wins across the three tables)
# ---------------------------------------------------------------------------

READ_PREFIXES = (
    "get_",
    "list_",
    "is_",
    "search_",
    "browse_",
    "read_",
    "validate_",
    "frame_",
    "fusion_get_",
    "fusion_find_",
    "fusion_list_",
    "fusion_probe_",
    "fusion_boundary_",
    "fusion_check_",
    "job_",
)

WRITE_PREFIXES = (
    "add_",
    "append_",
    "apply_",
    "assembly_",
    "assign_",
    "auto_",
    "batch_",
    "chroma_",
    "create_",
    "duplicate_",
    "export_",
    "extract_",
    "fusion_",
    "goto_",
    "grab_",
    "import_",
    "ingest_",
    "insert_",
    "install_",
    "link_",
    "load_",
    "match_",
    "move_",
    "open_",
    "quick_",
    "refresh_",
    "regenerate_",
    "rename_",
    "render_",
    "reveal_",
    "save_",
    "select_",
    "set_",
    "setup_",
    "smart_",
    "snapshot_",
    "stabilize",
    "start_",
    "switch_page",
    "transcribe_",
    "update_",
    "voice_",
)

DESTRUCTIVE_PREFIXES = (
    "delete_",
    "remove_",
    "clear_",
    "unlink_",
    "relink_",
    "fusion_delete_",
)

# ---------------------------------------------------------------------------
# Explicit overrides for the outliers (checked before any prefix)
# ---------------------------------------------------------------------------

# Reads whose names carry a write-looking verb, or no verb at all.
READ_EXACT = frozenset(
    {
        "frame_to_seconds",
        "seconds_to_frame",
        "resolve_timeline_time_to_source",
        "detect_vfr",
        "render_status",
        "lut_library_status",
        "scan_lut_folder",
        "verify_timeline_media",
        "analyze_frame",
        "compare_frames",
        "describe_shot",
        "ocr_frame",
        "timeline_critique",
        "suggest_markers",
        "visual_continuity_check",
        "refresh_fuses",  # re-lists user Fuses; changes nothing in Resolve
    }
)

# Writes the prefixes would send elsewhere or miss.  Upstream first shipped
# ``detect_`` as read-only and had to reclassify.
WRITE_EXACT = frozenset(
    {
        "clear_clip_color",
        "get_render_settings",
        "color_assist",  # writes only with apply=True, so it is not read-only
        "create_subtitles_from_audio",
        "detect_scene_cuts",
        "fusion_bulk_set_expressions",  # not registered yet (L5)
        "fusion_end_undo",
        "fusion_render",
        "fusion_undo",
        "install_script",  # not registered yet (L5)
        "set_current_timeline",
        "stabilize",
        "switch_page",
        "update_timeline_marker_custom_data",
        "append_subclips_with_ranges",
    }
)

# Mutating tools that the verb tables cannot see (about 35 sit outside the
# hook regex that predates this module).
DESTRUCTIVE_EXACT = frozenset(
    {
        "import_fusion_comp",
        "apply_fairlight_preset",
        "auto_sync_audio",
        "update_layout_preset",
        "batch_apply_lut",
        "setup_log_grade",
        "create_compound_clip",
        "create_fusion_clip",
        "apply_grade_from_drx",
        "archive_project",
        "close_project",
        "conform_timeline",
        "copy_grade_to_all",
        "copy_grades",
        "execute_lua",
        "execute_python",
        "finalize_take",
        "import_project",
        "load_version",
        "replace_clip",
        "reset_clip_grade",
        "restore_project",
        "stop_render",
        "switch_database",
    }
)

# Tools that run caller-supplied code or install code Resolve will run.
CODE_EXEC = frozenset(
    {
        "execute_lua",
        "execute_python",
        "fusion_bulk_set_expressions",
        "install_fuse",
        "install_script",
    }
)

# Tools that call a cloud service (Gemini, Anthropic, Deepgram) or run code of
# unbounded reach.  Everything else is closed-world and says so explicitly,
# because the MCP default for an unannotated tool is open-world.
OPEN_WORLD = frozenset(
    {
        "analyze_frame",
        "color_assist",
        "compare_frames",
        "describe_shot",
        "execute_lua",
        "execute_python",
        "match_to_reference",
        "ocr_frame",
        "suggest_markers",
        "timeline_critique",
        "transcribe_timeline",
        "visual_continuity_check",
    }
)

# Tools a client should always route to the user (``meta``
# ``anthropic/requiresUserInteraction``).
CRITICAL = frozenset(
    {
        "archive_project",
        "delete_project",
        "execute_lua",
        "execute_python",
        "restore_project",
        "switch_database",
    }
)

# Word -> display form for sentence-case titles.
ACRONYMS = {
    "aaf": "AAF",
    "ai": "AI",
    "cdl": "CDL",
    "csv": "CSV",
    "cst": "CST",
    "dctl": "DCTL",
    "dra": "DRA",
    "drp": "DRP",
    "drx": "DRX",
    "edl": "EDL",
    "fcpxml": "FCPXML",
    "lut": "LUT",
    "luts": "LUTs",
    "lua": "Lua",
    "ocr": "OCR",
    "otio": "OTIO",
    "vfr": "VFR",
}

# Idempotent: repeating the call with the same arguments changes nothing more.
_IDEMPOTENT_PREFIXES = (
    "voice_",
    "set_",
    "rename_",
    "select_",
    "load_",
    "switch_",
    "open_",
    "goto_",
    "save_",
    "update_",
    "refresh_",
    "delete_",
    "remove_",
    "clear_",
    "reset_",
    "unlink_",
    "close_",
    "stop_",
    "fusion_set_",
)


class UnclassifiedTool(ValueError):
    """A tool name matched no override and no verb prefix."""

    def __init__(self, name: str):
        super().__init__(
            f"tool {name!r} has no safety class: add it to an override table in "
            "cutmaster_ai/safety/classes.py or give it a verb the prefix tables know"
        )
        self.tool = name


@dataclass(frozen=True)
class ToolClass:
    name: str  # full registered name, with the cutmaster_ prefix
    cls: str  # read | write | destructive
    open_world: bool
    idempotent: bool
    code_exec: bool
    critical: bool
    title: str

    @property
    def read_only(self) -> bool:
        return self.cls == READ

    @property
    def destructive(self) -> bool:
        return self.cls == DESTRUCTIVE


def bare(name: str) -> str:
    return name[len(PREFIX) :] if name.startswith(PREFIX) else name


def _longest(bare_name: str, prefixes: tuple[str, ...]) -> int:
    return max((len(p) for p in prefixes if bare_name.startswith(p)), default=0)


def class_of(name: str) -> str:
    """Return ``read``, ``write`` or ``destructive``; raise if unknown."""
    b = bare(name)
    if b in DESTRUCTIVE_EXACT:
        return DESTRUCTIVE
    if b in WRITE_EXACT:
        return WRITE
    if b in READ_EXACT:
        return READ
    scores = {
        DESTRUCTIVE: _longest(b, DESTRUCTIVE_PREFIXES),
        READ: _longest(b, READ_PREFIXES),
        WRITE: _longest(b, WRITE_PREFIXES),
    }
    best = max(scores, key=lambda k: scores[k])
    if scores[best] == 0:
        raise UnclassifiedTool(name)
    return best


def title_of(name: str) -> str:
    """Sentence-case title with acronyms kept: ``Get current project``."""
    words = bare(name).split("_")
    out = [ACRONYMS.get(w, w) for w in words]
    if out and out[0] == words[0]:
        out[0] = out[0].capitalize()
    return " ".join(out)


def classify(name: str) -> ToolClass:
    b = bare(name)
    cls = class_of(name)
    if cls == READ:
        idem = True
    else:
        idem = b.startswith(_IDEMPOTENT_PREFIXES) and b not in CODE_EXEC
    full = name if name.startswith(PREFIX) else PREFIX + name
    return ToolClass(
        name=full,
        cls=cls,
        open_world=b in OPEN_WORLD,
        idempotent=idem,
        code_exec=b in CODE_EXEC,
        critical=b in CRITICAL,
        title=title_of(name),
    )


def classify_all(names) -> dict[str, ToolClass]:
    """Classify every name, collecting the failures into one error message."""
    out: dict[str, ToolClass] = {}
    missing: list[str] = []
    for n in sorted(names):
        try:
            out[n] = classify(n)
        except UnclassifiedTool:
            missing.append(n)
    if missing:
        raise UnclassifiedTool(", ".join(missing))
    return out
