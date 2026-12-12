"""Which calls act on the project's *current* timeline (L0-F-009 item 4, from G-005).

``addressing.use_timeline(project, ref, calls)`` consults :data:`FOLLOWS_CURRENT`: if any of the
calls it is about to make acts on the current timeline instead of the handle it is given, the
addressed timeline is made current for the duration (and restored after). Names are bare method
names.

:data:`MEASURED` is False: G-005 (a scratch-project run with current=A and handle=B for each call)
has not been run yet, so both sets are inference (INF) from research notes. The safe direction is
to over-include in ``FOLLOWS_CURRENT``: a needless switch costs a restore, a missed one edits the
wrong timeline. Replace the sets with the measured table when G-005 lands, and flip ``MEASURED``.
"""

from __future__ import annotations

EVIDENCE = "INF"
MEASURED = False

FOLLOWS_CURRENT = frozenset(
    {
        # MediaPool.* write to whichever timeline is current when they run (research/05, L0-F-049)
        "AppendToTimeline",
        "ImportIntoTimeline",
        "InsertTitleIntoTimeline",
        "InsertGeneratorIntoTimeline",
        "InsertFusionTitleIntoTimeline",
        "InsertFusionGeneratorIntoTimeline",
        "InsertFusionCompositionIntoTimeline",
        "InsertOFXGeneratorIntoTimeline",
        # playhead- and page-bound Timeline calls
        "GetCurrentTimecode",
        "SetCurrentTimecode",
        "GetCurrentVideoItem",
        "GrabStill",
        "GrabAllStills",
        "DeleteClips",
        "SetClipsLinked",
    }
)

MOVES_CURRENT = frozenset(
    {
        "SetCurrentTimeline",
        "DuplicateTimeline",
        "ImportTimelineFromFile",
        "CreateEmptyTimeline",
        "CreateTimelineFromClips",
        "DeleteTimelines",
    }
)
