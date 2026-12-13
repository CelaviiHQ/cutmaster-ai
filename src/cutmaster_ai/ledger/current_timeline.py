"""Which calls act on the project's *current* timeline (L0-G-005, measured on 21.2.1.7).

``addressing.use_timeline(project, ref, calls)`` consults :data:`FOLLOWS_CURRENT`: if any of the
calls it is about to make acts on (or needs) the current timeline instead of the handle it is
given, the addressed timeline is made current for the duration and restored after.  Names are
bare method names.

Measured by ``scripts/probe_current_timeline.py`` (two timelines that differ in markers, items,
tracks, playhead and start timecode; current = A, handle = B; 2026-12-12, build 21.2.1.7); the
raw rows are in ``api_verification.md`` and ``ledger/data/current_timeline.json``.  What the
measurement showed, against what research had inferred:

* Most ``Timeline`` calls are **handle-bound**: ``GetMarkers``, ``AddMarker``,
  ``DeleteMarkerAtFrame``, ``GetItemListInTrack``, ``GetItemsByUniqueIds``, ``AddTrack``,
  ``GetTrackCount``, ``GetTrackName``, ``SetTrackName``, ``SetName``, ``GetName``,
  ``GetStartFrame``, ``GetEndFrame``, ``GetStartTimecode``, ``GetMarkInOut``, ``SetMarkInOut``,
  ``SetClipsLinked``, ``CreateCompoundClip``, ``GetCurrentVideoItem``, ``GetMediaPoolItem``,
  ``Export``.  Research had put ``SetClipsLinked`` and ``GetCurrentVideoItem`` in the other set.
* Some calls are **refused (``False``) unless their timeline is current**, and succeed with the
  same arguments once it is: ``DeleteClips``, ``DeleteTrack``, ``SetCurrentTimecode``,
  ``SetTrackEnable``, ``SetTrackLock``.  ``GetCurrentTimecode`` reads the *current* timeline's
  playhead whatever handle it is called on.  ``InsertTitleIntoTimeline`` and
  ``InsertGeneratorIntoTimeline`` insert into the current timeline, not the handle's.
* ``MediaPool.AppendToTimeline`` lands on the current timeline (no handle).
* ``CreateEmptyTimeline``, ``CreateTimelineFromClips``, ``DuplicateTimeline`` and
  ``ImportTimelineFromFile`` make the new timeline current.  ``GrabStill`` makes the grabbed
  timeline current **and opens the Color page**.  ``DeleteTimelines`` changes the current
  timeline only when it deletes the current one.
* A name that already exists is refused by ``DuplicateTimeline`` and ``CreateEmptyTimeline``
  (``None``, no second timeline, no dialog) on 21.2.1.7.
* Measured in the live-verification wave (same probe, 2026-12-12 evening): ``DeleteGaps`` is
  refused (``False``) on a non-current handle and works once its timeline is current;
  ``SetStartTimecode`` moves the *handle's* start and also makes that timeline current;
  ``GetIsEnabled``, ``SetIsEnabled``, ``ClearMarkInOut`` act on the handle (a disabled timeline
  cannot be made current: ``SetCurrentTimeline`` returns False and nothing moves);
  ``GrabAllStills`` moves the current timeline and opens the Color page like ``GrabStill``;
  ``Gallery.SetCurrentStillAlbum`` leaves Resolve on the Color page.  Lane measurements of
  ``MonitorGrowingFile`` (starts a watcher no call can stop) and ``Folder.Export`` (exports the
  current bin whatever the receiver) are in ``our_traps.json``.
* ``Project.GetTimelineFromUniqueId`` and ``Project.SetCurrentTimeline`` return the timeline
  without side effects other than the latter's switch; the readback matches.

:data:`UNMEASURED_FOLLOWS` keeps the calls the probe did not reach (they sit in the same family
as measured ones); they stay in :data:`FOLLOWS_CURRENT` because a needless switch costs a restore
and a missed one edits the wrong timeline.
"""

from __future__ import annotations

EVIDENCE = "LIVE 21.2.1.7"
MEASURED = True

MEASURED_FOLLOWS = frozenset(
    {
        "AppendToTimeline",  # MediaPool: no handle at all
        "DeleteClips",
        "DeleteGaps",
        "DeleteTrack",
        "GetCurrentTimecode",
        "InsertGeneratorIntoTimeline",
        "InsertTitleIntoTimeline",
        "SetCurrentTimecode",
        "SetTrackEnable",
        "SetTrackLock",
    }
)

#: Same family as measured calls, not reached by the probe.
UNMEASURED_FOLLOWS = frozenset(
    {
        "ImportIntoTimeline",  # the FCPXML bundle was refused with and without a target
        "InsertFusionTitleIntoTimeline",
        "InsertFusionGeneratorIntoTimeline",
        "InsertFusionCompositionIntoTimeline",
        "InsertOFXGeneratorIntoTimeline",
    }
)

FOLLOWS_CURRENT = MEASURED_FOLLOWS | UNMEASURED_FOLLOWS

#: Measured to act on the handle they are given; ``use_timeline`` need not switch for these.
HANDLE_BOUND = frozenset(
    {
        "AddMarker",
        "AddTrack",
        "ClearMarkInOut",
        "CreateCompoundClip",
        "DeleteMarkerAtFrame",
        "Export",
        "GetCurrentVideoItem",
        "GetEndFrame",
        "GetIsEnabled",
        "GetItemListInTrack",
        "GetItemsByUniqueIds",
        "GetMarkInOut",
        "GetMarkers",
        "GetMediaPoolItem",
        "GetName",
        "GetStartFrame",
        "GetStartTimecode",
        "GetTrackCount",
        "GetTrackName",
        "GetUniqueId",
        "SetClipsLinked",
        "SetIsEnabled",
        "SetMarkInOut",
        "SetName",
        "SetStartTimecode",
        "SetTrackName",
    }
)

MOVES_CURRENT = frozenset(
    {
        "SetCurrentTimeline",
        "DuplicateTimeline",
        "ImportTimelineFromFile",
        "CreateEmptyTimeline",
        "CreateTimelineFromClips",
        "GrabAllStills",
        "GrabStill",
        "SetStartTimecode",  # also acts on its handle: the handle's start moved AND it became current
    }
)

#: Moves the current timeline only in one case (deleting the current timeline).
MOVES_CURRENT_WHEN_TARGET_IS_CURRENT = frozenset({"DeleteTimelines"})

#: Calls that also change the page: name -> page they leave Resolve on.
MOVES_PAGE = {"GrabStill": "color", "GrabAllStills": "color", "SetCurrentStillAlbum": "color"}
