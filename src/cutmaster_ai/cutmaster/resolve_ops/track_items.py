"""Track item lists without transitions.

``Timeline.GetItemListInTrack`` lists transitions as items (a video cross dissolve
has a name and an audio cross-fade an empty one; neither has a ``MediaPoolItem``).
Counting them as cuts makes one interview clip with a fade-in look like an
assembled timeline (``clip_count == 1`` means "raw capture" in auto-detect Tier 0),
and hands the Director a 24-frame transition as a take.

The rule that tells a transition from a clip has one owner: ``addressing.classify_item``
(L0, ruling 3), which L3's ``describe_track_items`` is built on. This module only filters.
Generators and unknown items keep their old behaviour (counted, flagged).
"""

from __future__ import annotations

from ... import addressing


def non_transition_items(tl, track_type: str, index: int) -> list:
    """The ``GetItemListInTrack(track_type, index)`` items whose kind is not ``transition``."""
    items = tl.GetItemListInTrack(track_type, index) or []
    kinds = addressing.classify_items(items, track_type)
    return [item for item, kind in zip(items, kinds, strict=True) if kind != "transition"]
