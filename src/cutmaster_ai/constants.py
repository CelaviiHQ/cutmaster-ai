"""Canonical constants for the DaVinci Resolve Scripting API.

All colour/type values accepted by the API are defined here so that tools can
validate input without guessing and provide helpful error messages.
"""

# ---------------------------------------------------------------------------
# Marker colours  (Timeline.AddMarker / TimelineItem.AddMarker / MPI.AddMarker)
# ---------------------------------------------------------------------------
MARKER_COLORS = frozenset(
    {
        "Blue",
        "Cyan",
        "Green",
        "Yellow",
        "Red",
        "Pink",
        "Purple",
        "Fuchsia",
        "Rose",
        "Lavender",
        "Sky",
        "Mint",
        "Lemon",
        "Sand",
        "Cocoa",
        "Cream",
    }
)

# ---------------------------------------------------------------------------
# Clip colours  (MediaPoolItem.SetClipColor / TimelineItem.SetClipColor)
# ---------------------------------------------------------------------------
CLIP_COLORS = frozenset(
    {
        "Orange",
        "Apricot",
        "Yellow",
        "Lime",
        "Olive",
        "Green",
        "Teal",
        "Navy",
        "Blue",
        "Purple",
        "Violet",
        "Pink",
        "Tan",
        "Beige",
        "Brown",
        "Chocolate",
    }
)

# ---------------------------------------------------------------------------
# Track types
# ---------------------------------------------------------------------------
TRACK_TYPES = frozenset({"video", "audio", "subtitle"})

# ---------------------------------------------------------------------------
# Resolve pages (OpenPage / GetCurrentPage)
# ---------------------------------------------------------------------------
PAGES = frozenset(
    {
        "media",
        "cut",
        "edit",
        "fusion",
        "color",
        "fairlight",
        "deliver",
    }
)

# ---------------------------------------------------------------------------
# Composite / blend modes  (TimelineItem.SetProperty("CompositeMode", ...))
# ---------------------------------------------------------------------------
COMPOSITE_MODES = frozenset(
    {
        "Normal",
        "Add",
        "Subtract",
        "Difference",
        "Multiply",
        "Screen",
        "Overlay",
        "Hardlight",
        "Softlight",
        "Darken",
        "Lighten",
        "Color Dodge",
        "Color Burn",
        "Linear Dodge",
        "Linear Burn",
        "Linear Light",
        "Vivid Light",
        "Pin Light",
        "Hard Mix",
        "Exclusion",
        "Hue",
        "Saturation",
        "Color",
        "Luminosity",
    }
)

# ---------------------------------------------------------------------------
# Retime process modes
# ---------------------------------------------------------------------------
RETIME_PROCESSES = frozenset(
    {
        "NearestFrame",
        "FrameBlend",
        "OpticalFlow",
    }
)

# ---------------------------------------------------------------------------
# Timeline export types  (Timeline.Export)
# ---------------------------------------------------------------------------
EXPORT_TYPES = {
    "AAF": 0,  # EXPORT_AAF
    "DRT": 1,  # EXPORT_DRT  (DaVinci Resolve Timeline)
    "EDL": 2,  # EXPORT_EDL
    "FCP7XML": 3,  # EXPORT_FCP_7_XML
    "FCPXML": 4,  # EXPORT_FCPXML_1_8 / 1_9 / 1_10 / 1_11
    "HDR10": 5,  # EXPORT_HDR_10_PROFILE_A / B
    "CSV": 6,  # EXPORT_TEXT_CSV
    "TAB": 7,  # EXPORT_TEXT_TAB
    "OTIO": 8,  # EXPORT_OTIO
}

# ---------------------------------------------------------------------------
# Render format shorthands (commonly used).  Every row was checked against
# GetRenderFormats()/GetRenderCodecs() on 21.2.1.7 (scripts/verify_render_presets.py,
# L0-R-010); the ids are the codec *values*, not their descriptions.
# ---------------------------------------------------------------------------
RENDER_PRESETS = {
    "h264": {"format": "mp4", "codec": "H264"},
    "h265": {"format": "mp4", "codec": "H265"},
    "prores422": {"format": "mov", "codec": "ProRes422"},
    "prores422hq": {"format": "mov", "codec": "ProRes422HQ"},
    "prores4444": {"format": "mov", "codec": "ProRes4444"},
    "proxylt": {"format": "mov", "codec": "ProRes422P"},
    "dnxhd": {"format": "mxf", "codec": "DNxHD1080p145"},
    "dnxhr": {"format": "mxf", "codec": "DNxHRHQ"},
    "tiff": {"format": "tif", "codec": "RGB16"},
    "dpx": {"format": "dpx", "codec": "RGB10"},
    "exr": {"format": "exr", "codec": "RGBHalf"},
}

# ---------------------------------------------------------------------------
# Features that require DaVinci Resolve Studio
# ---------------------------------------------------------------------------
STUDIO_ONLY_FEATURES = frozenset(
    {
        "TranscribeAudio",
        "ClearTranscription",
        "AnalyzeDolbyVision",
        "OptimizeDolbyVision",
        "ConvertTimelineToStereo",
        "VoiceIsolation",
        "SmartReframe",
        "SpeedWarp",
        "SceneCutDetection",
        "DetectSceneCuts",
        "NoiseReduction",
        "MagicMask",
        "AddSubtitlesFromAudio",
        "CreateStereoClip",
        "AutoSyncAudio",
    }
)

# ---------------------------------------------------------------------------
# Keyframe modes  (Resolve.GetKeyframeMode / SetKeyframeMode)
# ---------------------------------------------------------------------------
KEYFRAME_MODES = {
    "All": 0,
    "Color": 1,
    "Sizing": 2,
}  # three modes only (DOC 21.2.1); L0-R-005 removed the undocumented Composite: 3

# The same three, as constants read from the live handle (resolve.named_constant).
KEYFRAME_MODE_NAMES = {
    "all": "KEYFRAME_MODE_ALL",
    "color": "KEYFRAME_MODE_COLOR",
    "sizing": "KEYFRAME_MODE_SIZING",
}

# ---------------------------------------------------------------------------
# Version types  (TimelineItem.AddVersion / LoadVersionByName)
# ---------------------------------------------------------------------------
VERSION_TYPES = frozenset({"local", "remote"})

# ---------------------------------------------------------------------------
# Node cache modes  (Graph.SetNodeCacheMode)
# ---------------------------------------------------------------------------
NODE_CACHE_MODES = {
    "None": 0,
    "Smart": 1,
    "On": 2,
}


# ===========================================================================
# v7 tables (L0-R-003 to R-009).  Each maps a lower-case word to the *name* of a
# constant on the live Resolve handle; read the value with
# ``resolve.named_constant(handle, TABLE, word)``.  Values are never hard-coded:
# Resolve registers some of them lazily and returns floats.  The old tables above
# stay until their consumers have migrated (L0-R-011).
# ===========================================================================

# ---------------------------------------------------------------------------
# Timeline export  (Timeline.Export(path, type, subtype))
# key -> (type constant, subtype constant or None).  Live 21.2.1.7: AAF 0, DRT 1,
# EDL 2, FCP_7_XML 3, FCPXML_1_8/9/10 4/5/6, HDR_10_PROFILE_A/B 8/9, TEXT_CSV 10,
# TEXT_TAB 11, DOLBY 12-14, OTIO 15, ALE 16, ALE_CDL 17.  There is no
# EXPORT_FCPXML_1_11.  The old EXPORT_TYPES sent 8 for OTIO (that is HDR10 A) and
# 6 for CSV (that is FCPXML 1.10).
# ---------------------------------------------------------------------------
EXPORT_SPECS = {
    "AAF": ("EXPORT_AAF", "EXPORT_AAF_NEW"),
    "AAF_EXISTING": ("EXPORT_AAF", "EXPORT_AAF_EXISTING"),
    "EDL": ("EXPORT_EDL", "EXPORT_NONE"),
    "EDL_CDL": ("EXPORT_EDL", "EXPORT_CDL"),
    "EDL_SDL": ("EXPORT_EDL", "EXPORT_SDL"),
    "EDL_MISSING_CLIPS": ("EXPORT_EDL", "EXPORT_MISSING_CLIPS"),
    "DRT": ("EXPORT_DRT", None),
    "FCPXML": ("EXPORT_FCPXML_1_10", None),
    "FCPXML_1_10": ("EXPORT_FCPXML_1_10", None),
    "FCPXML_1_9": ("EXPORT_FCPXML_1_9", None),
    "FCPXML_1_8": ("EXPORT_FCPXML_1_8", None),
    "FCP7XML": ("EXPORT_FCP_7_XML", None),
    "OTIO": ("EXPORT_OTIO", None),
    "CSV": ("EXPORT_TEXT_CSV", None),
    "TAB": ("EXPORT_TEXT_TAB", None),
    "HDR10_A": ("EXPORT_HDR_10_PROFILE_A", None),
    "HDR10_B": ("EXPORT_HDR_10_PROFILE_B", None),
    "ALE": ("EXPORT_ALE", None),
    "ALE_CDL": ("EXPORT_ALE_CDL", None),
    "DOLBY_2_9": ("EXPORT_DOLBY_VISION_VER_2_9", None),
    "DOLBY_4_0": ("EXPORT_DOLBY_VISION_VER_4_0", None),
    "DOLBY_5_1": ("EXPORT_DOLBY_VISION_VER_5_1", None),
}

# ---------------------------------------------------------------------------
# Node cache  (Graph.SetNodeCacheMode).  The old table said None 0, Smart 1, On 2;
# the constants are CACHE_AUTO_ENABLED -1, CACHE_DISABLED 0, CACHE_ENABLED 1, so
# 'On' sent an invalid 2 and 'Smart' actually enabled.  The old words stay as
# aliases for one release.
# ---------------------------------------------------------------------------
NODE_CACHE_NAMES = {
    "auto": "CACHE_AUTO_ENABLED",
    "disabled": "CACHE_DISABLED",
    "enabled": "CACHE_ENABLED",
    # deprecated aliases
    "smart": "CACHE_AUTO_ENABLED",
    "none": "CACHE_DISABLED",
    "on": "CACHE_ENABLED",
}

# ---------------------------------------------------------------------------
# Version type  (AddVersion, LoadVersionByName, DeleteVersionByName,
# RenameVersionByName, GetVersionNameList): an integer, 0 local, 1 remote.
# ---------------------------------------------------------------------------
VERSION_TYPE_IDS = {"local": 0, "remote": 1}

# ---------------------------------------------------------------------------
# Retime and motion estimation  (SetProperty "RetimeProcess" / "MotionEstimation")
# ---------------------------------------------------------------------------
RETIME_PROCESS_NAMES = {
    "use_project": "RETIME_USE_PROJECT",
    "nearest": "RETIME_NEAREST",
    "frame_blend": "RETIME_FRAME_BLEND",
    "optical_flow": "RETIME_OPTICAL_FLOW",
    # deprecated aliases (the old RETIME_PROCESSES words)
    "nearestframe": "RETIME_NEAREST",
    "frameblend": "RETIME_FRAME_BLEND",
    "opticalflow": "RETIME_OPTICAL_FLOW",
}
MOTION_ESTIMATION_NAMES = {
    "use_project": "MOTION_EST_USE_PROJECT",
    "standard_faster": "MOTION_EST_STANDARD_FASTER",
    "standard_better": "MOTION_EST_STANDARD_BETTER",
    "enhanced_faster": "MOTION_EST_ENHANCED_FASTER",
    "enhanced_better": "MOTION_EST_ENHANCED_BETTER",
    "speed_warp_better": "MOTION_EST_SPEED_WARP_BETTER",
    "speed_warp_faster": "MOTION_EST_SPEED_WARP_FASTER",
    "metal": "MOTION_EST_METAL",
}

# ---------------------------------------------------------------------------
# Composite mode  (SetProperty "CompositeMode"): the 32 COMPOSITE_* constants by
# their suffix, plus our older display words where they differ from the README's.
# ---------------------------------------------------------------------------
COMPOSITE_MODE_NAMES = {
    suffix.lower(): f"COMPOSITE_{suffix}"
    for suffix in [
        "NORMAL",
        "ADD",
        "SUBTRACT",
        "DIFF",
        "MULTIPLY",
        "SCREEN",
        "OVERLAY",
        "HARDLIGHT",
        "SOFTLIGHT",
        "DARKEN",
        "LIGHTEN",
        "COLOR_DODGE",
        "COLOR_BURN",
        "EXCLUSION",
        "HUE",
        "SATURATE",
        "COLORIZE",
        "LUMA_MASK",
        "DIVIDE",
        "LINEAR_DODGE",
        "LINEAR_BURN",
        "LINEAR_LIGHT",
        "VIVID_LIGHT",
        "PIN_LIGHT",
        "HARD_MIX",
        "LIGHTER_COLOR",
        "DARKER_COLOR",
        "FOREGROUND",
        "ALPHA",
        "INVERTED_ALPHA",
        "LUM",
        "INVERTED_LUM",
    ]
}
COMPOSITE_MODE_NAMES.update(  # deprecated aliases: our display names that are not the README's
    {
        "difference": "COMPOSITE_DIFF",
        "saturation": "COMPOSITE_SATURATE",
        "color": "COMPOSITE_COLORIZE",
        "luminosity": "COMPOSITE_LUM",
    }
)

# ---------------------------------------------------------------------------
# 'All' sentinel and the flag palette  (ClearFlags('All'), DeleteMarkersByColor('All')).
# The Photo page is out of scope for v7 (ruling 14): 'photo' is deliberately not in PAGES.
# The flag palette is the marker palette, not the clip colours.
# ---------------------------------------------------------------------------
ALL_SENTINEL = "All"
FLAG_COLORS = MARKER_COLORS
