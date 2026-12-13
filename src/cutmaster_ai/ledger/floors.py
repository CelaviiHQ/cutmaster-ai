"""Version floors and the ``availability`` verdict (L0-F-009).

``FLOORS`` is seeded row for row from ground-truth §5 (Blackmagic's 21.2.1 changelog, ``DOC
21.2.1``). A key is ``Class.method``; a parameter-level floor is ``Class.method(param)`` (a name
that has long existed but gained an argument). ``floor: None`` means the name is in the stub but the
changelog does not date it: the verdict is then ``unknown``, never a guess.

``UNDATED`` lists names absent on every build. A live row from the G-003 probe replaces a DOC row
only where the two differ (ruling 15: LIVE outranks DOC).
"""

from __future__ import annotations

from typing import NamedTuple


class Floor(NamedTuple):
    floor: str | None
    evidence: str
    source: str


_DOC = "DOC 21.2.1"


def _rows(floor: str | None, source: str, *names: str) -> dict[str, Floor]:
    return {n: Floor(floor, _DOC, source) for n in names}


FLOORS: dict[str, Floor] = {}
for _group in (
    _rows(
        "20.0",
        "changelog 20.0",
        "MediaPoolItem.LinkFullResolutionMedia",
        "MediaPoolItem.ReplaceClipPreserveSubClip",
        "MediaPoolItem.MonitorGrowingFile",
    ),
    _rows(
        "20.1",
        "changelog 20.1",
        "Timeline.GetVoiceIsolationState",
        "Timeline.SetVoiceIsolationState",
        "TimelineItem.GetVoiceIsolationState",
    ),
    _rows(
        "20.2",
        "changelog 20.2",
        "TimelineItem.SetName",
        "MediaPoolItem.SetName",
        "TimelineItem.ResetAllNodeColors",
    ),
    _rows(
        "20.2.2",
        "changelog 20.2.2",
        "ProjectManager.CreateProject(mediaLocationPath)",
        "Resolve.GetFairlightPresets",
        "Project.ApplyFairlightPresetToCurrentTimeline",
    ),
    _rows(
        "21.0",
        "changelog 21.0",
        "MediaPoolItem.TranscribeAudio(useSpeakerDetection)",
        "Folder.TranscribeAudio(useSpeakerDetection)",
        "MediaPoolItem.PerformAudioClassification",
        "Folder.PerformAudioClassification",
        "MediaPoolItem.ClearAudioClassification",
        "Folder.ClearAudioClassification",
        "MediaPoolItem.RemoveMotionBlur",
        "Folder.RemoveMotionBlur",
        "MediaPoolItem.AnalyzeForIntellisearch",
        "Folder.AnalyzeForIntellisearch",
        "MediaPoolItem.AnalyzeForSlate",
        "Folder.AnalyzeForSlate",
        "Resolve.DisableBackgroundTasksForCurrentResolveSession",
        "Project.GenerateSpeech",
    ),
    _rows(
        "21.0.4",
        "changelog 21.0.4",
        "Timeline.GetSelectedClips",
        "Project.SetRenderSettings(handles)",
    ),
    _rows(
        "21.1",
        "changelog 21.1",
        "Resolve.GetKeyboardPresetList",
        "Resolve.GetCurrentKeyboardPreset",
        "Resolve.LoadKeyboardPreset",
        "Resolve.ImportKeyboardPreset",
        "Resolve.ExportKeyboardPreset",
        "Resolve.DeleteKeyboardPreset",
        "Project.GetProjectSettingsPresetList",
        "Project.SetProjectSettingsPreset",
        "Project.SaveCurrentProjectSettingsAsNewPreset",
        "Project.UpdateProjectSettingsPreset",
        "Project.DeleteProjectSettingsPreset",
        "Project.ImportProjectSettingsPreset",
        "Project.ExportProjectSettingsPreset",
        "Project.UpdateRenderPreset",
        "Project.SetQuickExportEnabledForRenderPreset",
        "Project.GetAudioRenderCodecs",
        "Project.GetAudioRenderFormats",
        "MediaPoolItem.GetTranscription",
        "MediaPool.CreateMulticamClip",
        "TimelineItem.FlattenMulticam",
        "TimelineItem.PerformMulticamSmartSwitch",
        "Timeline.AutoAlignClips",
        "TimelineItem.GetFades",
        "TimelineItem.SetFades",
        "TimelineItem.GetSpeed",
        "TimelineItem.SetSpeed",
        "TimelineItem.GetOutputBlanking",
        "TimelineItem.SetOutputBlanking",
        "TimelineItem.GetType",
        "TimelineItem.AddTransition",
        "Timeline.GetOutputBlanking",
        "Timeline.SetOutputBlanking",
        "Timeline.GetNormalizeAudioModes",
        "Timeline.NormalizeAudioLevel",
        "MediaPoolItem.SetAudioMapping",
        "TimelineItem.SetSourceAudioChannelMapping",
        "MediaStorage.StartCloneMedia",
        "MediaStorage.StopCloneMedia",
        "MediaStorage.GetCloneStatus",
        "MediaStorage.SetCloneToolSettings",
        "Resolve.ValidateDCTL",
        "Resolve.EncryptDCTL",
        "Resolve.GetCurrentProject",
        "Resolve.GetCurrentTimeline",
        "Resolve.GetMediaPool",
        "Resolve.GetGallery",
    ),
    _rows(
        "21.1.1",
        "changelog 21.1.1",
        "Project.GetTranscribeAudioStatus",
        "Project.GetAnalyzeForSlateStatus",
        "Project.GetCreateSubtitlesFromAudioStatus",
        "Project.GetDetectSceneCutsStatus",
        "Project.GetSmartReframeStatus",
        "Project.GetRenderWithQuickExportStatus",
        "Graph.ApplyGradeFromDRX(nodeLayers)",
    ),
    _rows(
        "21.1.2",
        "changelog 21.1.2",
        "Resolve.GetEffectsList",
        "TimelineItem.AddEffect",
        "TimelineItem.DeleteEffects",
        "TimelineItem.GetEffects",
        "Effect.GetInfo",
        "Effect.GetIsEnabled",
        "Effect.SetIsEnabled",
        "Effect.GetIndex",
        "Effect.SetIndex",
        "Effect.GetFusionComp",
        "TimelineItem.CopyAttributes",
        "TimelineItem.SetLeftOffset",
        "TimelineItem.SetRightOffset",
        "TimelineItem.GetPosition",
        "TimelineItem.SetPosition",
        "Timeline.MoveItems",
        "Timeline.DeleteGaps",
        "Timeline.GetIsEnabled",
        "Timeline.SetIsEnabled",
        "TimelineItem.RippleDeleteSilence",
        "TimelineItem.AnalyzeAudioLevels",
        "MediaPoolItem.SetTranscription",
        "Graph.SetNodeLabel",
        "Graph.GetNodeColor",
        "Graph.SetNodeColor",
        "Graph.ApplyGradeFromDRX(applyType)",
        "Timeline.ExportFrame",
        "TimelineItem.ExportFrame",
        "MediaPoolItem.ExportFrame",
        "MediaPoolItem.GetParentFolder",
        "Folder.GetParentFolder",
    ),
    _rows(
        "21.2",
        "changelog 21.2",
        "Resolve.GetExtrasPackages",
        "Resolve.InstallExtrasPackage",
        "Resolve.UninstallExtrasPackage",
        "Timeline.ExportThumbnails",
        "TimelineItem.ExportThumbnails",
        "MediaPoolItem.ExportThumbnails",
        "ExportFrame(regionOfInterest)",
        "TimelineItem.ApplyAutoColor",
        "TimelineItem.GetAutoColorEnabled",
        "TimelineItem.SetAutoColorEnabled",
        "TimelineItem.ClearAutoColor",
        "TimelineItem.GetCDL",
        "Graph.GetNodeEnabled",
    ),
    _rows("21.0.2", "UP-M 21.0.2.4", "Project.ResetIntellisearchAnalysis"),
    _rows(
        "21.0.4",
        "UP-M free 21.0.4.5",
        "ProjectManager.GetProjectAttributesInCurrentFolder",
        "Resolve.GetBurnInPresetList",
        "Resolve.DeleteBurnInPreset",
        "Resolve.GetLayoutPresetList",
    ),
    _rows(
        "21.2.1",
        "changelog 21.2.1",
        "ProjectManager.GetCurrentProjectLibrary",
        "ProjectManager.GetProjectLibraryList",
        "ProjectManager.SetCurrentProjectLibrary",
        "TimelineItem.DecomposeInPlace",
        "TimelineItem.SetStart",
        "TimelineItem.SetEnd",
        "Folder.SetName",
        "MediaPoolItem.GetClipProperty(skipEmpty)",
        "Project.GetRemoteRenderingWorkstations",
        "Project.GetRenderJobRemoteWorkstation",
        "Project.SetRenderJobRemoteWorkstation",
        "MediaPool.ImportTimelineFromFile(setProjectSettings)",
        "Project.GetTimelineFromUniqueId",
        "Timeline.GetItemsByUniqueIds",
    ),
):
    FLOORS.update(_group)

# In the 21.2.1 stub and dated by nothing the changelog says: the verdict is "unknown".
FLOORS["TimelineItem.SetVoiceIsolationState"] = Floor(
    None,
    _DOC,
    "stub only; the 20.1 changelog dates Timeline.Get/SetVoiceIsolationState and "
    "TimelineItem.GetVoiceIsolationState",
)
FLOORS["MediaPoolItem.GetAudioMapping"] = Floor(None, _DOC, "stub only")
FLOORS["TimelineItem.GetSourceAudioChannelMapping"] = Floor(None, _DOC, "stub only")
# L3 Phase 3: the inherit-timeline flag came with the 21.1 output blanking; ImportIntoTimeline is
# in the stub with no changelog date.
FLOORS["TimelineItem.GetUseTimelineForOutputBlanking"] = Floor(
    "21.1", _DOC, "changelog 21.1 (output blanking)"
)
FLOORS["TimelineItem.SetUseTimelineForOutputBlanking"] = Floor(
    "21.1", _DOC, "changelog 21.1 (output blanking)"
)
FLOORS["Timeline.ImportIntoTimeline"] = Floor(None, _DOC, "stub only")

# Names absent on every known build (never dated). ``traps`` carries the matching rows.
UNDATED: dict[str, str] = {
    "Project.GetRenderSettings": "absent; read settings back from a queued job",
    "Graph.AddNode": "absent; template route in lane L4",
    "Graph.SetNodeKeyOutputGain": "absent",
    "Timeline.ApplyGradeFromDRX": "absent on Timeline; only Graph.ApplyGradeFromDRX exists",
    "TimelineItem.ApplyGradeFromStill": "absent",
    "TimelineItem.AddKeyframe": "absent",
    "TimelineItem.GetKeyframes": "absent",
    "Project.SaveProject": "wrong object; the method is on ProjectManager",
    "Project.GetTimelineByName": "absent",
    "Timeline.GetTimelineByName": "absent",
    "TimelineItem.EnableVoiceIsolationState": "absent; the real name is SetVoiceIsolationState",
    "Timeline.AddTransition": "absent; only TimelineItem.AddTransition exists (21.1)",
}


class Verdict(str):
    """``"available"``, ``"unavailable"`` or ``"unknown"``, carrying where the verdict comes from."""

    evidence: str
    floor: str | None
    note: str

    def __new__(cls, verdict: str, evidence: str = "", floor: str | None = None, note: str = ""):
        obj = super().__new__(cls, verdict)
        obj.evidence = evidence
        obj.floor = floor
        obj.note = note
        return obj


def _cmp(a: str, b: str) -> int:
    from ..errors import compare_builds  # lazy: errors may import the ledger for tool notes

    return compare_builds(a, b)


def _is_beta_of(build: str, floor: str) -> bool:
    """A beta of the floor's own release: the floor's number cannot be compared with it."""
    from ..errors import parse_build

    kb, kf = parse_build(build), parse_build(floor)
    return kb[4] == 0 and kb[:3] == kf[:3]


def floor_for(symbol: str) -> Floor | None:
    return FLOORS.get(symbol)


def availability(symbol: str, build: str | None) -> Verdict:
    """Is ``symbol`` (``Class.method``) callable on ``build``? Never guesses.

    Order (ruling 15, LIVE outranks DOC): a live capture for exactly this build; names absent on
    every build; the floor table; the documented surface for the 21.2.1 build; otherwise ``unknown``.
    """
    from . import surface, traps

    if build:
        live = surface.live_listing(symbol, build)
        if live is not None:
            listed, evidence = live
            return Verdict(
                "available" if listed else "unavailable", evidence, None, "live dir() capture"
            )
    for row in traps.effective_traps(symbol):
        if row.status == "absent":
            return Verdict("unavailable", row.evidence, None, row.reality)
    if symbol in UNDATED:
        return Verdict("unavailable", _DOC, None, UNDATED[symbol])
    fl = FLOORS.get(symbol)
    if fl is not None:
        if fl.floor is None or not build:
            return Verdict("unknown", fl.evidence, fl.floor, fl.source)
        if _is_beta_of(build, fl.floor):
            return Verdict("unknown", fl.evidence, fl.floor, f"{build} is a beta of {fl.floor}")
        verdict = "available" if _cmp(build, fl.floor) >= 0 else "unavailable"
        return Verdict(verdict, fl.evidence, fl.floor, fl.source)
    if build and surface.has_doc_listing(symbol, build):
        return Verdict("available", _DOC, None, "listed in the 21.2.1 stub; not measured")
    return Verdict("unknown", "", None, "no row in the ledger")
