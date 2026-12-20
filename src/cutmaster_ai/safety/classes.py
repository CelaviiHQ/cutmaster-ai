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
        "describe_api",  # L5-P-040: answers from the packaged surface files, no Resolve call
        "describe_tool",  # L0-S-004: serves the registry's own text, no Resolve call
        "run_read",  # L0-S-006: proxy for a read tool; refuses any other class
        "ocr_frame",
        "timeline_critique",
        "suggest_markers",
        "visual_continuity_check",
        "refresh_fuses",  # re-lists user Fuses; changes nothing in Resolve
        "find_magic_masks",  # L2 Phase 3
        "transcription_capabilities",  # L2 Phase 3
        "capture_frame",  # L7-P-002: returns an image; nothing persists
        "contact_sheet",  # L7-P-004: Resolve unchanged; saves the sheet under resolve-exports
        "find_duplicate_takes",  # L7-O-017: Resolve unchanged; saves one contact sheet per group under resolve-exports
        "review_cuts",  # L7-P-005: as contact_sheet
        "find_shot_cuts",  # L7-O-018: reads a media file; Resolve unchanged, nothing written
        "detect_beats",  # L7-O-019: ffmpeg decode and librosa on a media file; Resolve unchanged, nothing written
        "cut_digest",  # L8-E-033: pages of the stored digest
        "cut_validate_plan",  # L8-E-034: pure check of a plan against the digest
        "cut_review",  # L8-E-036: writes one HTML file under the run folder, no Resolve
        "cut_broll",  # L8 cut skill: reads the pool and the local index; proposes, places nothing
        "plan_report",  # L8-E-017: renders a run record to Markdown or JSON, no Resolve
        "check_version_support",  # L1-P-007
        "check_render_progress",  # L1-P-017
        "runtime_status",  # L1-P-008
        "verify_render_output",  # L1-P-018
        "wait_for_render",  # L1-W-002: polls the queue and checks the finished file
        "quick_export_status",  # L1-W-012
        "resolve_delivery_target",  # L1-W-007: a table lookup
        "verify_deliverable",  # L1-W-009: ffprobe and loudness of a file
        "project_lint",  # L1-W-010
        "analyze_audio_levels",  # L6-P-012: Resolve's own analysis, writes nothing
        "measure_loudness",  # L6-W-002: ffmpeg on a local file, no Resolve
        "measure_loudness_sections",  # L6-W-003
        "measure_level_under_events",  # L6-W-004
        "plan_mix",  # L6-W-006: measures stems, writes nothing
        "audio_boundary_report",  # L6-P-009
        "probe_grade",  # L4-W-001: reads graphs and versions, writes nothing
        "assess_grade",  # L4-W-002: decodes image files with ffmpeg
        "measure_frame",  # L4-W-007
        "plan_prebalance",  # L4-W-004: a plan; exports frames from the timeline, changes no grade
        "plan_reference_match",  # L4-W-005: as plan_prebalance
        "snapshot_timeline",  # L3-W-002: reads every track, changes nothing
        "compare_timeline_to_plan",  # L3-W-002
        "conform_lint",  # L3-W-003: a pure function over a snapshot
    }
)

# Writes the prefixes would send elsewhere or miss.  Upstream first shipped
# ``detect_`` as read-only and had to reclassify.
WRITE_EXACT = frozenset(
    {
        "clear_clip_color",
        "get_render_settings",
        "run_write",  # L0-S-006: proxy for a write tool; refuses any other class
        "color_assist",  # writes only with apply=True, so it is not read-only
        "generate_look_reference",  # L7-O-011: writes a folder of images; costs money per call
        "match_look",  # L7-O-013: adds a grade version and writes one node on it
        "grade_loop",  # L4-W-003: reads only while dry_run; dry_run=False sets one node's LUT
        "place_title_on_track",  # L5-W-001: makes a nested timeline and appends it on the chosen track
        "place_matte",  # L7-O-009: imports a matte clip and appends it on the track above its source
        "track_body",  # rotomation 1: background job; writes pose JSON, an overlay clip and a contact sheet to disk
        "attach_joint",  # rotomation 1: writes Fusion Point keyframes on one tool input in one undo step, read back
        "segment_object",  # L7-O-006: background job; writes matte clips and a debug sheet to disk
        "estimate_depth",  # L7-O-008: background job; writes a depth clip and a preview sheet to disk
        "cutout_subject",  # L7-O-015: background job; writes a matte clip and a preview sheet to disk
        "index_clips",  # L7-O-016: background job; writes the local frame index and thumbnails to the cache folder
        "mark_beats",  # L7-O-019: adds timeline markers on the beats of a music item, read back
        "speaker_switch",  # D4: writes a NEW timeline in the Cuts bin (or switch markers); never edits the stack
        "auto_reframe",  # #8: analysis job writes a plan and sheets; the apply call writes a NEW vertical timeline (never the source), read back and checked with an exported frame
        "separate_stems",  # D5: background job; writes stem WAVs and imports them (and adds audio tracks); never downloads
        "create_subtitles_from_audio",
        "attenuate_lut",  # L4-P-019: writes a new file under <master>/MCP/
        "detect_scene_cuts",
        "encrypt_dctl",
        "generate_speech",  # L6-P-008: adds a WAV to the media pool, optionally to the timeline
        "normalize_audio_level",  # L6-P-005: writes clip gain; previous values are returned
        "fusion_bulk_set_expressions",
        "fusion_end_undo",
        "fusion_render",
        "reset_node_colors",  # L4-P-008: clears colour tags only
        "fusion_undo",
        "install_script",
        "set_current_timeline",
        "stabilize",
        # L2 Phase 3: verbs the tables send elsewhere or miss
        "clear_clip_marks",  # a mark in/out range, reversible by setting it again
        "clear_audio_classification",
        "classify_audio",
        "analyze_intellisearch",
        "analyze_slate",
        "remove_motion_blur",  # renders new media beside the source and keeps the original
        "monitor_growing_file",
        "switch_page",
        "update_timeline_marker_custom_data",
        "append_subclips_with_ranges",
        "build_timeline_from_plan",  # L3-W-001: new bin, new timeline, imports missing media
        "cut_prepare",  # L8-E-033: writes a run record and a WAV; sends the audio to Deepgram
        "cut_build",  # L8-E-035: a new timeline through execute_plan; the source is never touched
        # L2 Phase 4
        "organize_clips",  # L2-W-003: moves clips between bins, creates bins
        "copy_clip_metadata",  # L2-W-004: writes metadata fields, previous values returned
        # L1 Phase 4
        "prepare_render_job",  # L1-W-001: sets render settings and queues a job (dry_run: nothing)
        "deliver_outputs",  # L1-W-003: temporary Super Scale overrides, restored; renders files
        "restore_clip_overrides",  # L1-W-004: puts Super Scale back from a ledger
        "prepare_delivery_job",  # L1-W-008
        # L3 Phase 3: verbs the tables send to destructive but that only reset a setting
        "clear_mark_in_out",
        "clear_item_clip_color",
        "grade_version_snapshot",
        "grade_version_restore",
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
        "update_render_preset",  # L1-P-012: overwrites a preset
        "reset_intellisearch_analysis",  # L1-P-006
        "uninstall_extras_package",  # L1-P-027
        "apply_arri_cdl_lut",  # L4-P-011: rewrites the node graph
        "apply_auto_color",  # L4-P-022: replaces the grade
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
        "run_destructive",  # L0-S-006: proxy for a destructive tool; the target's own gate applies
        "finalize_take",
        "import_project",
        "load_version",
        "replace_clip",
        "replace_clip_preserve_sub_clip",  # L2 Phase 3
        "link_full_resolution_media",  # L2 Phase 3
        "build_multicam",  # L2-W-002: may run AutoSyncAudio, which moves audio links
        "reset_clip_grade",
        "restore_project",
        "stop_render",
        "switch_database",
        # L3 Phase 3
        "copy_item_attributes",  # L3-P-037: overwrites the targets' attributes
        "decompose_compound_clip",  # L3-P-039
        "flatten_multicam",  # L3-P-020
        "ripple_delete_silence",  # L3-P-038: cuts and ripples audio and linked picture
    }
)

# Tools that run caller-supplied code or install code Resolve will run.
CODE_EXEC = frozenset(
    {
        "execute_lua",
        "execute_python",
        "fusion_bulk_set_expressions",
        "install_dctl",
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
        "cut_prepare",  # L8-E-033: the dialogue audio goes to Deepgram
        "describe_shot",
        "generate_look_reference",  # L7-O-011: sends a frame to the Gemini image model
        "execute_lua",
        "execute_python",
        "install_extras_package",  # L1-P-026: downloads from Blackmagic
        "match_to_reference",
        "ocr_frame",
        "run_destructive",  # the three proxies can reach the cloud tools above
        "run_read",
        "run_write",
        "segment_object",  # L7-O-006: the first run downloads the SAM 2.1 weights from huggingface.co
        "find_shot_cuts",  # #1: the first OmniShotCut run downloads its weights (211 MB) from huggingface.co
        "estimate_depth",  # L7-O-008: the first run downloads Depth Anything V2 Small from huggingface.co
        "cutout_subject",  # L7-O-015, #10: the first run downloads the BiRefNet weights (ZhengPeng7/BiRefNet_lite 0.18 GB, or BiRefNet 0.44 GB; ONNX 0.2 to 1 GB on the CPU route) from huggingface.co
        "index_clips",  # L7-O-016: the first run downloads SigLIP 2 (and Florence-2 for captions) from huggingface.co; no frame is sent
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
        "run_destructive",  # L0-S-006: it can reach the critical tools below, so the client asks the user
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


# Named like an idempotent verb but not: each call adds something new.
NOT_IDEMPOTENT = frozenset(
    {
        "refresh_clip",  # L2-W-001: every call copies the file to the next _vNN name
    }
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
        idem = b.startswith(_IDEMPOTENT_PREFIXES) and b not in CODE_EXEC | NOT_IDEMPOTENT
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
