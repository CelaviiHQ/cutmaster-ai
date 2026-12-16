"""The stamper rewrites only CutMaster-owned metadata text (L8-R-015)."""

from __future__ import annotations

import json

from cutmaster_ai.cutmaster.analysis.shot_metadata_stamper import (
    DESCRIPTION_PREFIX,
    OWNED_KEYWORDS_KEY,
    _merge_description,
    _merge_keywords,
    _stamp_media_pool,
)


class Item:
    """A media pool item with the canonical metadata calls only."""

    def __init__(self, keywords="", description="", third=None, accept=True):
        self.meta = {"Keywords": keywords, "Description": description, "Comments": "keep me"}
        self.third = dict(third or {})
        self.accept = accept
        self.set_calls = []

    def GetName(self):
        return "A001.mov"

    def GetMetadata(self):
        return dict(self.meta)

    def SetMetadata(self, mapping):
        self.set_calls.append(dict(mapping))
        if self.accept:
            self.meta.update(mapping)
        return True  # True even when it did not take

    def GetThirdPartyMetadata(self):
        return dict(self.third)

    def SetThirdPartyMetadata(self, mapping):
        self.third.update(mapping)
        return True


def _summary(shot="closeup", framing="tight"):
    return {
        "shot_type": shot,
        "framing": framing,
        "gesture_intensity": "unknown",
        "visual_energy": 4,
        "notable": None,
    }


def test_editor_keywords_and_description_survive_the_first_stamp():
    item = Item(keywords="interview, cam A", description="Take 3, good energy")
    updated, name = _stamp_media_pool(item, _summary())
    assert updated and name == "A001.mov"
    assert item.meta["Keywords"] == "interview, cam A, closeup, tight"
    assert item.meta["Description"].splitlines()[0] == "Take 3, good energy"
    assert item.meta["Description"].splitlines()[-1].startswith(DESCRIPTION_PREFIX)
    assert item.meta["Comments"] == "keep me"
    assert json.loads(item.third[OWNED_KEYWORDS_KEY]) == ["closeup", "tight"]


def test_both_keys_go_in_one_canonical_call():
    item = Item()
    _stamp_media_pool(item, _summary())
    assert len(item.set_calls) == 1 and set(item.set_calls[0]) == {"Keywords", "Description"}


def test_restamp_with_another_shot_type_removes_only_our_old_tokens():
    item = Item(keywords="interview, cam A", description="Take 3")
    _stamp_media_pool(item, _summary("closeup", "tight"))
    _stamp_media_pool(item, _summary("wide", "loose"))
    assert item.meta["Keywords"] == "interview, cam A, wide, loose"
    desc = item.meta["Description"].splitlines()
    assert desc[0] == "Take 3"
    assert len([ln for ln in desc if ln.startswith(DESCRIPTION_PREFIX)]) == 1
    assert "wide" in desc[-1] and "closeup" not in desc[-1]


def test_a_token_the_editor_already_had_is_theirs_and_survives_a_restamp():
    item = Item(keywords="closeup, cam A")
    _stamp_media_pool(item, _summary("closeup", "tight"))
    assert json.loads(item.third[OWNED_KEYWORDS_KEY]) == ["tight"]  # not "closeup"
    _stamp_media_pool(item, _summary("wide", "loose"))
    assert item.meta["Keywords"].split(", ")[:2] == ["closeup", "cam A"]


def test_keywords_dedupe_case_insensitively_with_editor_tokens_first():
    kw, owned = _merge_keywords("Closeup, b-roll", [], ["closeup", "tight", "TIGHT"])
    assert kw == "Closeup, b-roll, tight" and owned == ["tight"]


def test_description_replaces_only_the_cutmaster_line():
    existing = f"intro\n{DESCRIPTION_PREFIX} old\noutro"
    assert _merge_description(existing, f"{DESCRIPTION_PREFIX} new") == (
        f"intro\noutro\n{DESCRIPTION_PREFIX} new"
    )
    assert _merge_description("", f"{DESCRIPTION_PREFIX} new") == f"{DESCRIPTION_PREFIX} new"


def test_a_write_that_does_not_read_back_is_not_reported_as_updated():
    item = Item(keywords="interview", accept=False)
    updated, _ = _stamp_media_pool(item, _summary())
    assert updated is False
    assert OWNED_KEYWORDS_KEY not in item.third  # nothing recorded for a write that failed


def test_no_media_pool_item_is_a_no_op():
    assert _stamp_media_pool(None, _summary()) == (False, None)
