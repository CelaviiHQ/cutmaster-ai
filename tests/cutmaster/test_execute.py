"""Unit tests for cutmaster.execute — marker mapping + name collision, no Resolve."""

from unittest.mock import MagicMock

import pytest

from cutmaster_ai.cutmaster.core.execute import (
    _ensure_tracks,
    _populate_subtitle_track,
    _subtitle_append_blocked,
    _unique_timeline_name,
)
from cutmaster_ai.cutmaster.media.time_mapping import (
    map_source_to_new_timeline as _map_marker_to_new_timeline,
)


def _piece(start_s, end_s):
    return {"start_s": start_s, "end_s": end_s}


def test_marker_in_first_piece():
    resolved = [_piece(1.71, 5.81), _piece(11.24, 15.34)]
    # Marker @2.46s — offset 0.75s into piece 0, which starts at 0 on new timeline
    assert _map_marker_to_new_timeline(resolved, 2.46) == 2.46 - 1.71


def test_marker_in_second_piece_accumulates_prior_durations():
    resolved = [_piece(1.71, 5.81), _piece(11.24, 15.34)]
    # Piece 0 duration = 4.10. Marker @13.64s offset 2.40s into piece 1.
    # New timeline position = 4.10 + 2.40 = 6.50s
    expected = (5.81 - 1.71) + (13.64 - 11.24)
    actual = _map_marker_to_new_timeline(resolved, 13.64)
    assert abs(actual - expected) < 1e-9


def test_marker_in_gap_returns_none():
    resolved = [_piece(1.71, 5.81), _piece(11.24, 15.34)]
    # 8.0s is between pieces — editor cut it out
    assert _map_marker_to_new_timeline(resolved, 8.0) is None


def test_marker_past_end_returns_none():
    resolved = [_piece(0.0, 5.0)]
    assert _map_marker_to_new_timeline(resolved, 100.0) is None


def test_marker_exactly_on_boundary():
    # Marker lands right at piece end — should map to piece[0] end.
    resolved = [_piece(0.0, 4.0), _piece(10.0, 15.0)]
    # at_s=4.0 is <= piece[0].end_s, so maps to 4.0 on new timeline
    assert _map_marker_to_new_timeline(resolved, 4.0) == 4.0


def test_three_piece_marker_mapping():
    resolved = [_piece(0.0, 2.0), _piece(5.0, 8.0), _piece(12.0, 15.0)]
    # Marker @13.5s is in piece 2. Prior durations: 2.0 + 3.0 = 5.0
    # Offset into piece 2: 1.5. New position: 5.0 + 1.5 = 6.5
    assert _map_marker_to_new_timeline(resolved, 13.5) == 6.5


# --- unique name collision ---


def _fake_project(names):
    class T:
        def __init__(self, n):
            self.n = n

        def GetName(self):
            return self.n

    class P:
        def GetTimelineCount(self):
            return len(names)

        def GetTimelineByIndex(self, i):
            return T(names[i - 1])

    return P()


def test_unique_name_no_collision():
    assert _unique_timeline_name(_fake_project(["Timeline 1"]), "Vlog_AI_Cut") == "Vlog_AI_Cut"


def test_unique_name_one_collision():
    assert _unique_timeline_name(_fake_project(["Vlog_AI_Cut"]), "Vlog_AI_Cut") == "Vlog_AI_Cut_2"


def test_unique_name_multiple_collisions():
    names = ["Vlog_AI_Cut", "Vlog_AI_Cut_2", "Vlog_AI_Cut_3"]
    assert _unique_timeline_name(_fake_project(names), "Vlog_AI_Cut") == "Vlog_AI_Cut_4"


# --- L8-G-001: subtitle append gate ----------------------------------------


def _resolve(version):
    r = MagicMock()
    r.GetVersionString.return_value = version
    return r


@pytest.mark.parametrize("version", ["21.0.0b.20", "21.0.4.5", "21.2.1.7", None, "", "garbage"])
def test_subtitle_gate_blocks(version):
    assert _subtitle_append_blocked(_resolve(version))


@pytest.mark.parametrize("version", ["20.2.2.0", "19.1.3.7"])
def test_subtitle_gate_allows_older(version):
    assert _subtitle_append_blocked(_resolve(version)) is None


def test_subtitle_gate_blocks_when_version_call_raises():
    r = MagicMock()
    r.GetVersionString.side_effect = RuntimeError("boom")
    assert _subtitle_append_blocked(r)


def test_gated_run_touches_nothing():
    media_pool, new_tl = MagicMock(), MagicMock()
    out = _populate_subtitle_track(_resolve("21.2.1.7"), media_pool, new_tl, "/tmp/x.srt")
    assert out["ok"] is False and out["gated"] is True
    assert out["resolve_version"] == "21.2.1.7"
    assert "/tmp/x.srt" in out["reason"]
    new_tl.AddTrack.assert_not_called()
    media_pool.ImportMedia.assert_not_called()
    media_pool.AppendToTimeline.assert_not_called()


def test_older_build_keeps_existing_path():
    media_pool, new_tl = MagicMock(), MagicMock(spec=["AddTrack", "GetTrackCount"])
    new_tl.AddTrack.return_value = True
    new_tl.GetTrackCount.return_value = 1
    media_pool.ImportMedia.return_value = ["item"]
    media_pool.AppendToTimeline.return_value = ["appended"]
    out = _populate_subtitle_track(_resolve("20.2.2.0"), media_pool, new_tl, "/tmp/x.srt")
    assert out["ok"] is True
    media_pool.ImportMedia.assert_called_once_with(["/tmp/x.srt"])  # string-list form (21.2.1.7)


# --- L8-R-004: bounded track creation --------------------------------------


def test_ensure_tracks_gives_up_when_add_track_fails():
    tl = MagicMock()
    tl.GetTrackCount.return_value = 1
    tl.AddTrack.return_value = False
    ok, reason = _ensure_tracks(tl, "video", 5)
    assert ok is False and reason
    assert tl.AddTrack.call_count == 1


def test_ensure_tracks_gives_up_when_count_does_not_move():
    tl = MagicMock()
    tl.GetTrackCount.return_value = 1
    tl.AddTrack.return_value = True
    ok, _ = _ensure_tracks(tl, "audio", 3)
    assert ok is False
    assert tl.AddTrack.call_count == 1


def test_ensure_tracks_adds_missing():
    counts = {"video": 1}
    tl = MagicMock()
    tl.GetTrackCount.side_effect = lambda t: counts[t]

    def add(t, *a):
        counts[t] += 1
        return True

    tl.AddTrack.side_effect = add
    assert _ensure_tracks(tl, "video", 3) == (True, None)
    assert counts["video"] == 3
    assert _ensure_tracks(tl, "video", 2) == (True, None)
