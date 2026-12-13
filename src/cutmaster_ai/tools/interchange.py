"""Interchange format tools — timeline import/export via OTIO, EDL, XML, FCPXML.

These tools provide higher-level interchange operations beyond the basic
timeline export tool in timeline_mgmt.py.  Every export goes through
``timeline_mgmt._export_timeline_file`` (the one exporter); every import goes
through ``_import_timeline`` below (also used by ``cutmaster_import_timeline`` and
``cutmaster_conform_timeline``).
"""

import json
import os
import shutil
import tempfile

from .. import addressing, compat, readback
from ..config import mcp
from ..errors import (
    InvalidAddress,
    OutputPathRefused,
    ResolveError,
    WriteNotApplied,
    _requires_method,
    compare_builds,
    safe_resolve_call,
)
from ..resolve import _boilerplate, resolve_safe_dir_ex
from ..utils import paths as _paths
from ..utils import timeline_xml as _txml
from .timeline_edit import _option_dict, _timeline_scope
from .timeline_mgmt import _count_items, _export_timeline_file

#: ``ImportOptions`` keys (21.2.1 stub); ``timelineName`` and ``importSourceClips``
#: are not valid for DRT.
IMPORT_KEYS = (
    "timelineName",
    "importSourceClips",
    "sourceClipsPath",
    "sourceClipsFolders",
    "interlaceProcessing",
    "setProjectSettings",
)
_SETTINGS_FLOOR = "21.2.1"
_FORMAT_KEYS = (
    "timelineFrameRate",
    "timelineResolutionWidth",
    "timelineResolutionHeight",
    "timelinePixelAspectRatio",
    "timelineDropFrameTimecode",
)


def _timeline_format(project) -> dict:
    settings = compat.get_settings(project)
    return {k: settings.get(k) for k in _FORMAT_KEYS}


def _import_timeline(
    resolve,
    project,
    mp,
    path: str,
    options: dict | None = None,
    *,
    make_current: bool = False,
    set_project_settings: bool = False,
) -> dict:
    """``MediaPool.ImportTimelineFromFile`` with every guard (L3-R-014).

    The 21.2.1 stub types the return as a single ``Timeline`` (``None`` on failure);
    a list is tolerated.  Refuses an Untitled Project (imports silently no-op), an
    existing ``timelineName`` and unknown option keys.  ``set_project_settings``
    defaults to False here (Resolve's own default is True and silently changes the
    project's frame rate and resolution); the key is sent only on 21.2.1 or later,
    and when True the result carries a before/after diff of the project's timeline
    format.  Resolve makes the imported timeline current: the caller's is put back
    unless ``make_current``.  Returns ``{timeline, unique_id, item_count, ...}``.
    """
    opts = dict(options or {})
    unknown = sorted(k for k in opts if k not in IMPORT_KEYS)
    if unknown:
        raise InvalidAddress(
            f"unknown import option(s) {unknown}; valid keys: {', '.join(IMPORT_KEYS)}"
        )
    try:
        full = _paths.confine_output_path(path)
    except _paths.OutputPathRefused as exc:
        raise OutputPathRefused(str(exc)) from exc
    if not os.path.exists(full):
        raise InvalidAddress(f"timeline file {full!r} does not exist")
    if project.GetName() == readback.UNTITLED_PROJECT:
        raise ResolveError(
            "the project is the never-saved 'Untitled Project'; timeline imports silently do "
            "nothing there. Save or open a named project first",
            code="UNTITLED_PROJECT",
            category="refused",
        )
    warnings: list[str] = []
    if full.lower().endswith(".drt"):
        dropped = sorted(k for k in ("timelineName", "importSourceClips") if k in opts)
        for key in dropped:
            opts.pop(key)
        if dropped:
            warnings.append(
                f"a .drt import ignores {dropped} (measured on 21.2.1.7): the timeline keeps the "
                "name stored in the file, and Resolve appends ' 2' when that name is taken"
            )
    before_ids = {t.GetUniqueId(): t.GetName() for t in addressing.list_timelines(project)}
    wanted = opts.get("timelineName")
    if wanted and wanted in before_ids.values():
        raise InvalidAddress(
            f"a timeline named {wanted!r} already exists; ImportTimelineFromFile "
            "returns None for it"
        )
    build = None
    try:
        build = resolve.GetVersionString()
    except Exception:
        pass
    can_set = bool(build) and compare_builds(build, _SETTINGS_FLOOR) >= 0
    if can_set and "setProjectSettings" not in opts:
        opts["setProjectSettings"] = bool(set_project_settings)
    if not can_set:
        opts.pop("setProjectSettings", None)
    applies = can_set and bool(opts.get("setProjectSettings"))
    fmt_before = _timeline_format(project) if applies else None

    current = project.GetCurrentTimeline()
    result = mp.ImportTimelineFromFile(full, opts) if opts else mp.ImportTimelineFromFile(full)
    if isinstance(result, list | tuple):
        warnings.append("ImportTimelineFromFile returned a list; the first timeline is used")
        result = next((t for t in result if t), None)
    if not result:
        raise WriteNotApplied(
            f"ImportTimelineFromFile returned nothing for {full}. Common causes: the file's "
            "source media paths do not resolve (retry with import_source_clips=False), the "
            "timeline name already exists, or the project is untitled"
        )
    new_id = result.GetUniqueId()
    if new_id in before_ids:
        raise WriteNotApplied(
            f"the import returned the existing timeline {before_ids[new_id]!r}: the file's own "
            "sequence name collided with a timeline in the project (an FCP7 XML sequence name "
            "overrides timelineName); rename or delete the existing one and import again"
        )
    # The imported timeline is current right now: count its items before restoring.
    now = project.GetCurrentTimeline()
    if not now or now.GetUniqueId() != new_id:
        readback.set_current_timeline_checked(project, result)
    item_count = _count_items(result)
    out: dict = {
        "timeline": result.GetName(),
        "unique_id": new_id,
        "item_count": item_count,
        "is_current": make_current,
        "warnings": warnings,
    }
    if applies:
        after = _timeline_format(project)
        out["project_settings_diff"] = {
            k: {"before": fmt_before.get(k), "after": after.get(k)}
            for k in _FORMAT_KEYS
            if fmt_before.get(k) != after.get(k)
        }
    if not make_current and current is not None and current.GetUniqueId() != new_id:
        readback.set_current_timeline_checked(project, current)
    return out


# ---------------------------------------------------------------------------
# Checked import (L3-W-004)
# ---------------------------------------------------------------------------

_XML_SUFFIXES = (".xml", ".fcpxml")


def _is_xml_input(path: str) -> bool:
    """True for an FCP7 / FCPXML file or an FCPXML bundle directory."""
    low = path.lower().rstrip("/\\")
    return os.path.isdir(path) or low.endswith(_XML_SUFFIXES) or low.endswith(".fcpxmld")


def _work_dir() -> str:
    """A fresh folder Resolve can read (temp folders are redirected, see ``resolve_safe_dir_ex``)."""
    base, _note = resolve_safe_dir_ex(tempfile.gettempdir())
    os.makedirs(base, exist_ok=True)
    return tempfile.mkdtemp(prefix="cutmaster_xml_", dir=base)


def _real(path: str) -> str:
    return os.path.realpath(path) if os.path.exists(path) else os.path.normpath(path)


def _linked_paths(tl) -> set[str]:
    """Every media file path the timeline's items point at (video and audio tracks)."""
    found: set[str] = set()
    for kind in ("video", "audio"):
        for i in range(1, int(tl.GetTrackCount(kind) or 0) + 1):
            for item in tl.GetItemListInTrack(kind, i) or []:
                pool = item.GetMediaPoolItem()
                if not pool:
                    continue
                path = compat.get_clip_property(pool, "File Path")
                if isinstance(path, str) and path:
                    found.add(_real(path))
    return found


def import_timeline_checked(
    path: str,
    *,
    timeline_name: str = "",
    source_clips_path: str = "",
    import_source_clips: bool = True,
    source_clips_folders: list[str] | None = None,
    sanitize: bool = True,
    allow_blocking: bool = False,
    make_current: bool = False,
    set_project_settings: bool = False,
    strict: bool = True,
) -> dict:
    """Import a timeline file, repairing what makes Resolve's scripting import abort (W-004).

    An FCP7 XML or FCPXML is analysed first (``utils.timeline_xml``).  With ``sanitize`` a
    copy is imported in which clip items with missing media and generators are removed and
    the internal timeline name is the requested one; the original is never changed.  A
    ``.prproj``, the never-saved Untitled Project and an existing timeline name are refused
    before anything is sent.  After the import the media files the timeline's items link to
    are compared with the files the XML pointed at.  Other formats go straight to the
    shared import helper.  ``strict=False`` lets an unreadable XML through to Resolve with a
    warning (the conform tool's old behaviour) instead of refusing it.

    Returns the import helper's dict plus ``format``, ``sanitized``, ``removed_clipitems``,
    ``blocking``, ``path_check`` and ``warnings``.
    """
    suffix = os.path.splitext(path.rstrip("/\\"))[1].lower()
    if suffix == ".prproj":
        raise InvalidAddress(
            "a Premiere project (.prproj) cannot be imported; export the sequence from Premiere "
            "as FCP7 XML, FCPXML or AAF and import that"
        )
    resolve, project, mp = _boilerplate()
    if project.GetName() == readback.UNTITLED_PROJECT:
        raise ResolveError(
            "the project is the never-saved 'Untitled Project'; timeline imports silently do "
            "nothing there. Save or open a named project first",
            code="UNTITLED_PROJECT",
            category="refused",
        )
    options: dict = {}
    if source_clips_path:
        options["sourceClipsPath"] = source_clips_path
    if not import_source_clips:
        options["importSourceClips"] = False
    if source_clips_folders:
        options["sourceClipsFolders"] = [
            addressing.resolve_bin(mp, ref, allow_root=True) for ref in source_clips_folders
        ]
    common = {"make_current": make_current, "set_project_settings": set_project_settings}
    if timeline_name:
        options["timelineName"] = timeline_name
    existing = [t.GetName() for t in addressing.list_timelines(project)]
    if timeline_name and timeline_name in existing:
        raise InvalidAddress(f"a timeline named {timeline_name!r} already exists")

    if not os.path.exists(path):
        raise InvalidAddress(f"timeline file {path!r} does not exist")
    if not _is_xml_input(path):
        out = _import_timeline(resolve, project, mp, path, options, **common)
        fmt = os.path.splitext(path)[1].lstrip(".").lower() or "unknown"
        out.update(format=fmt, sanitized=False, removed_clipitems=[], blocking=[])
        return out

    warnings: list[str] = []
    try:
        analysis = _txml.analyze_timeline_xml(path)
    except _txml.TimelineXMLError as exc:
        if strict:
            raise InvalidAddress(f"cannot read {path!r}: {exc}", code="XML_UNREADABLE") from exc
        warnings.append(f"XML pre-flight skipped: {exc}")
        out = _import_timeline(resolve, project, mp, path, options, **common)
        out["warnings"] = [*warnings, *out.get("warnings", [])]
        out.update(format="unknown", sanitized=False, removed_clipitems=[], blocking=[])
        return out

    final_name = timeline_name or analysis["timeline_name"]
    if final_name in existing:
        raise InvalidAddress(
            f"a timeline named {final_name!r} already exists (the file's own timeline name "
            "wins over timelineName in Resolve); pass timeline_name"
        )
    if analysis["blocking"] and not allow_blocking:
        raise InvalidAddress(
            "; ".join(b["message"] for b in analysis["blocking"])
            + ". Resolve imports nothing for this file; fix the XML or pass allow_blocking=True",
            code="XML_BLOCKING",
        )
    for b in analysis["blocking"]:
        warnings.append(f"allow_blocking: {b['message']}")
    if analysis["needs_sanitize"] and not sanitize:
        warnings.append(
            f"{analysis['missing_media_count']} clip item(s) with missing media and "
            f"{analysis['generator_count']} generator(s) are still in the file; "
            "ImportTimelineFromFile usually returns nothing for that"
        )

    work = _work_dir()
    try:
        import_path, removed, renamed_from = _txml.bundle_xml_path(path), [], None
        if sanitize:
            san = _txml.sanitize_timeline_xml(path, work, timeline_name=final_name)
            import_path = san["output_path"]
            removed, renamed_from = san["removed_clipitems"], san["renamed_from"]
        out = _import_timeline(resolve, project, mp, import_path, options, **common)
    finally:
        shutil.rmtree(work, ignore_errors=True)

    tl = addressing.resolve_timeline(project, out["unique_id"])
    linked = _linked_paths(tl)
    expected = {_real(p) for p in analysis["kept_paths"]}
    path_check = {
        "expected": len(expected),
        "linked": len(linked & expected),
        "missing_expected": sorted(expected - linked),
        "unexpected": sorted(linked - expected),
    }
    path_check["verified"] = not path_check["missing_expected"]
    if not path_check["verified"]:
        warnings.append(
            f"{len(path_check['missing_expected'])} media file(s) the XML points at are not "
            "linked on the imported timeline"
        )
    out["warnings"] = [*warnings, *out.get("warnings", [])]
    out.update(
        format=analysis["format"],
        sanitized=sanitize,
        removed_clipitems=removed,
        renamed_from=renamed_from,
        blocking=analysis["blocking"],
        path_check=path_check,
    )
    return out


@mcp.tool
@safe_resolve_call
def cutmaster_import_timeline_checked(
    path: str,
    timeline_name: str = "",
    source_clips_path: str = "",
    import_source_clips: bool = True,
    source_clips_folders: list[str] | None = None,
    sanitize: bool = True,
    allow_blocking: bool = False,
    make_current: bool = False,
    set_project_settings: bool = False,
) -> str:
    """Import an FCP7 XML or FCPXML turnover that Resolve's plain import would silently drop.

    Resolve's scripting import returns nothing for an XML with a clip whose media file is
    missing, a generator without a path, or an audio channel-count block; it also names the
    timeline from inside the file.  This tool reads the XML first, imports a cleaned copy
    (offending clip items removed, the original untouched, FCPXML spine items replaced by
    gaps) under the name you give, and then checks that the files the XML points at are the
    files linked on the imported timeline.  Refuses a Premiere project, the never-saved
    Untitled Project, an existing timeline name and (unless ``allow_blocking``) a file
    Resolve cannot import.  AAF, EDL, OTIO and DRT skip the XML step.  The caller's current
    timeline is restored unless ``make_current``.  Needs the 21.x scripting API.

    Args:
        path: .xml, .fcpxml, an FCPXML bundle folder, or any file ``cutmaster_import_timeline_file`` takes.
        timeline_name: Name for the imported timeline; empty = the name inside the file.
        source_clips_path: Folder searched for source media.
        import_source_clips: Import the sequence's source clips into the media pool.
        source_clips_folders: Media pool bins (names or ids) searched when ``import_source_clips`` is False.
        sanitize: Remove clip items with missing media and generators from the imported copy.
        allow_blocking: Import even when the XML has a problem the cleaner cannot repair.
        make_current: Leave the imported timeline current.
        set_project_settings: Let Resolve change the project's frame rate and resolution (21.2.1+).
    """
    return json.dumps(
        import_timeline_checked(
            path,
            timeline_name=timeline_name,
            source_clips_path=source_clips_path,
            import_source_clips=import_source_clips,
            source_clips_folders=source_clips_folders,
            sanitize=sanitize,
            allow_blocking=allow_blocking,
            make_current=make_current,
            set_project_settings=set_project_settings,
        ),
        indent=2,
    )


# ---------------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------------


def _export(output_path: str, kind: str, subtype: str, timeline: str) -> str:
    resolve, project, _ = _boilerplate()
    with _timeline_scope(project, timeline) as tl:
        result = _export_timeline_file(resolve, project, tl, output_path, kind, subtype)
    return json.dumps(result, indent=2)


@mcp.tool
@safe_resolve_call
def cutmaster_export_edl(output_path: str, edl_mode: str = "none", timeline: str = "") -> str:
    """Export a timeline as an EDL (Edit Decision List).

    EDL is video-only; the reel is AX and clip names are in '* FROM CLIP NAME'
    comments.  The project is saved first and the file is checked.

    Args:
        output_path: Output file path (should end with .edl).
        edl_mode: 'none', 'cdl' (with CDL), 'sdl' (with SDL) or 'missing_clips'.
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    return _export(output_path, "EDL", edl_mode, timeline)


@mcp.tool
@safe_resolve_call
def cutmaster_export_fcpxml(output_path: str, version: str = "1.10", timeline: str = "") -> str:
    """Export a timeline as FCPXML (Final Cut Pro XML).

    FCPXML 1.10 is written as a bundle directory holding ``Info.fcpxml``; the check
    looks inside it.

    Args:
        output_path: Output file path (should end with .fcpxml).
        version: '1.8', '1.9' or '1.10' (1.3 to 1.7 are unsupported since Resolve 18.1).
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    return _export(output_path, "FCPXML", version, timeline)


@mcp.tool
@safe_resolve_call
def cutmaster_export_aaf(output_path: str, aaf_mode: str = "new", timeline: str = "") -> str:
    """Export a timeline as AAF (Advanced Authoring Format).

    AAF writes one slot per audio channel with identical legs.

    Args:
        output_path: Output file path (should end with .aaf).
        aaf_mode: 'new' (embed new essence) or 'existing' (link existing media).
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    return _export(output_path, "AAF", aaf_mode, timeline)


@mcp.tool
@safe_resolve_call
def cutmaster_export_otio(output_path: str, timeline: str = "") -> str:
    """Export a timeline as OTIO (OpenTimelineIO).

    OTIO keeps timeline and item markers (measured on 21.2.1.7), and its source
    frames are timecode-absolute (86400 = 01:00:00:00 at 24 fps).

    Args:
        output_path: Output file path (should end with .otio).
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    return _export(output_path, "OTIO", "", timeline)


@mcp.tool
@safe_resolve_call
def cutmaster_export_csv(output_path: str, timeline: str = "") -> str:
    """Export a timeline as CSV.

    Args:
        output_path: Output file path (should end with .csv).
        timeline: Timeline name or unique id; empty = the current timeline.
    """
    return _export(output_path, "CSV", "", timeline)


# ---------------------------------------------------------------------------
# Import
# ---------------------------------------------------------------------------


@mcp.tool
@safe_resolve_call
def cutmaster_import_timeline_file(
    path: str,
    source_clips_path: str = "",
    import_source_clips: bool = True,
    source_clips_folders: list[str] | None = None,
    timeline_name: str = "",
    interlace_processing: bool = False,
    set_project_settings: bool = False,
    make_current: bool = False,
) -> str:
    """Import a timeline from a file (AAF, EDL, XML, FCPXML, DRT, OTIO).

    When the import fails with ``import_source_clips`` on (the normal state of an AAF
    or XML turnover whose source paths do not resolve), retry with
    ``import_source_clips=False``: Resolve then links to clips in
    ``source_clips_folders`` when given, otherwise lands offline, and
    ``cutmaster_relink_offline_clips`` relinks them.  A ``.otio`` failure is not a
    missing-media problem: Resolve accepts OTIO only in its own document shape.
    Measured on 21.2.1.7: an FCP7 XML exported from this project's own media came back
    as nothing with source clips on and imported with ``import_source_clips=False``;
    ``timeline_name`` is honoured for XML, FCPXML (a ``.fcpxmld`` bundle returned the
    existing timeline of that name instead: pass the ``Info.fcpxml`` inside it), OTIO,
    AAF and EDL, and ignored for DRT.
    Known importer limits: EDL/XML transitions may render inert, B-L dissolves in an
    EDL are dropped, and an XMEML ``<file>`` holding an ``<audio><channelcount>``
    block aborts the import silently.  Resolve merges media across imports by a
    coarse identity, so verify per-item paths after importing into a non-empty
    project.  The caller's current timeline is restored unless ``make_current``.

    Args:
        path: Path to the timeline file.
        source_clips_path: Folder to search for source clips if the media is inaccessible.
        import_source_clips: Import the sequence's source clips into the media pool
            (not valid for DRT).
        source_clips_folders: Media pool bins (names or ids) searched for source clips
            when ``import_source_clips`` is False.
        timeline_name: Name for the imported timeline (not valid for DRT; refused when
            it already exists).
        interlace_processing: Enable interlace processing (AAF only).
        set_project_settings: Let Resolve change the project's frame rate and
            resolution to match the file (21.2.1+; off by default here).
        make_current: Leave the imported timeline current.
    """
    resolve, project, mp = _boilerplate()
    options: dict = {}
    if source_clips_path:
        options["sourceClipsPath"] = source_clips_path
    if not import_source_clips:
        options["importSourceClips"] = False
    if source_clips_folders:
        options["sourceClipsFolders"] = [
            addressing.resolve_bin(mp, ref, allow_root=True) for ref in source_clips_folders
        ]
    if timeline_name:
        options["timelineName"] = timeline_name
    if interlace_processing:
        options["interlaceProcessing"] = True
    result = _import_timeline(
        resolve,
        project,
        mp,
        path,
        options,
        make_current=make_current,
        set_project_settings=set_project_settings,
    )
    return json.dumps(result, indent=2)


#: ``AAFImportOptions`` keys (21.2.1 stub) for ``Timeline.ImportIntoTimeline``.
AAF_INTO_KEYS = (
    "autoImportSourceClipsIntoMediaPool",
    "ignoreFileExtensionsWhenMatching",
    "linkToSourceCameraFiles",
    "useSizingInfo",
    "importMultiChannelAudioTracksAsLinkedGroups",
    "insertAdditionalTracks",
    "insertWithOffset",
    "sourceClipsPath",
    "sourceClipsFolders",
)


@mcp.tool
@safe_resolve_call
def cutmaster_import_into_timeline(
    path: str, options: dict | str | None = None, timeline: str = ""
) -> str:
    """Merge an AAF file's items into an existing timeline (``Timeline.ImportIntoTimeline``).

    AAF only; for a new timeline use ``cutmaster_import_timeline_file``.  ``options`` is an
    object or JSON string with keys from Blackmagic's ``AAFImportOptions``:
    ``autoImportSourceClipsIntoMediaPool``, ``ignoreFileExtensionsWhenMatching``,
    ``linkToSourceCameraFiles``, ``useSizingInfo``,
    ``importMultiChannelAudioTracksAsLinkedGroups``, ``insertAdditionalTracks``,
    ``insertWithOffset`` ('00:00:00:00', used when ``insertAdditionalTracks`` is false),
    ``sourceClipsPath`` and ``sourceClipsFolders`` (bin names or ids).  An unknown key is
    refused (Resolve drops typos silently).  The result gives the item counts before and
    after.  "Link to source camera files" can link most clips and still pick the wrong
    takes: only a frame comparison against a reference catches that.

    Args:
        path: Path to the .aaf file.
        options: AAF import options.
        timeline: Timeline to merge into (name or unique id); empty = the current timeline.
    """
    if not str(path).lower().endswith(".aaf"):
        raise InvalidAddress(
            "ImportIntoTimeline takes an AAF file; use cutmaster_import_timeline_file"
        )
    opts = _option_dict(options, AAF_INTO_KEYS, "options")
    try:
        full = _paths.confine_output_path(path)
    except _paths.OutputPathRefused as exc:
        raise OutputPathRefused(str(exc)) from exc
    if not os.path.exists(full):
        raise InvalidAddress(f"AAF file {full!r} does not exist")
    resolve, project, mp = _boilerplate()
    if "sourceClipsFolders" in opts:
        refs = opts["sourceClipsFolders"]
        if isinstance(refs, str):
            refs = [refs]
        opts["sourceClipsFolders"] = [addressing.resolve_bin(mp, r, allow_root=True) for r in refs]
    with _timeline_scope(project, timeline) as tl:
        _requires_method(tl, "ImportIntoTimeline", "19.1")
        before = _count_items(tl)
        ok = tl.ImportIntoTimeline(full, opts) if opts else tl.ImportIntoTimeline(full)
        after = _count_items(tl)
        name = tl.GetName()
    if not ok:
        raise WriteNotApplied(
            f"ImportIntoTimeline returned {ok!r} for {full}: the file's source media may not "
            "resolve (try autoImportSourceClipsIntoMediaPool false with sourceClipsFolders), or "
            "the file is not a valid AAF"
        )
    warnings = [] if after > before else ["the call succeeded but the item count did not grow"]
    return json.dumps(
        {
            "timeline": name,
            "items_before": before,
            "items_after": after,
            "added": after - before,
            "warnings": warnings,
        },
        indent=2,
    )
