"""L8-E-015: B-roll marker window validation (pure)."""

from __future__ import annotations

import pytest

from cutmaster_ai.cutmaster.analysis.marker_agent import MarkerSuggestion, validate_markers

FPS = 24.0
# Two kept pieces: source 10-14 s lands at 0-4 s of the cut, source 30-36 s at 4-10 s.
RESOLVED = [{"start_s": 10.0, "end_s": 14.0}, {"start_s": 30.0, "end_s": 36.0}]


def _m(at_s, frames=1, name="m"):
    return {"at_s": at_s, "duration_frames": frames, "color": "Blue", "name": name, "note": ""}


def test_window_straddling_a_cut_is_clipped_to_its_piece():
    # starts 1 s before the end of piece 1 and asks for 3 s: gets 1 s less the 0.15 s inset
    out = validate_markers([_m(13.0, frames=72)], RESOLVED, fps=FPS)
    (k,) = out["kept"]
    assert k["duration_frames"] == 24 - round(0.15 * FPS)
    (a,) = out["adjusted"]
    assert a["from_frames"] == 72 and a["to_frames"] == k["duration_frames"]
    assert "end of its piece" in a["reason"]
    assert out["dropped"] == []


def test_window_that_fits_is_untouched():
    out = validate_markers([_m(11.0, frames=48)], RESOLVED, fps=FPS)
    assert out["kept"][0]["duration_frames"] == 48
    assert out["adjusted"] == [] and out["dropped"] == []


def test_a_clipped_window_under_the_minimum_is_dropped_rather_than_placed_poorly():
    # 0.4 s left of the piece, 0.8 s minimum, asked for 2 s
    out = validate_markers([_m(13.6, frames=48)], RESOLVED, fps=FPS)
    assert out["kept"] == []
    (d,) = out["dropped"]
    assert "under the 0.8 s minimum" in d["reason"] and d["original_at_s"] == 13.6


def test_point_markers_are_kept_unless_they_start_on_the_last_frame_of_a_piece():
    assert len(validate_markers([_m(13.9)], RESOLVED, fps=FPS)["kept"]) == 1
    out = validate_markers([_m(14.0)], RESOLVED, fps=FPS)
    assert out["kept"] == []
    assert "last frame" in out["dropped"][0]["reason"]


def test_marker_in_a_cut_out_stretch_is_dropped_as_before():
    out = validate_markers([_m(20.0)], RESOLVED, fps=FPS)
    assert out["dropped"][0]["reason"] == "falls between selected segments (cut out)"


def test_clustered_markers_are_thinned_by_the_minimum_spacing():
    ms = [_m(10.5, name="a"), _m(10.9, name="b"), _m(11.4, name="c"), _m(12.6, name="d")]
    out = validate_markers(ms, RESOLVED, fps=FPS)
    assert [k["name"] for k in out["kept"]] == ["a", "d"]
    assert {d["name"] for d in out["dropped"]} == {"b", "c"}
    assert "within 1 s of marker 'a'" in out["dropped"][0]["reason"]


def test_spacing_is_measured_on_the_cut_timeline_not_the_source():
    # 14.0 -> 30.0 is a 16 s gap in the source but the two markers are 0.5 s apart in the cut
    out = validate_markers([_m(13.8, name="a"), _m(30.2, name="b")], RESOLVED, fps=FPS)
    assert [k["name"] for k in out["kept"]] == ["a"]


def test_adjusted_list_only_names_markers_that_survive():
    ms = [_m(10.5, name="a"), _m(10.6, frames=500, name="b")]
    out = validate_markers(ms, RESOLVED, fps=FPS)
    assert [k["name"] for k in out["kept"]] == ["a"]
    assert out["adjusted"] == []


def test_accepts_marker_suggestion_objects_and_returns_dicts():
    out = validate_markers([MarkerSuggestion(at_s=11.0, name="x")], RESOLVED, fps=FPS)
    assert out["kept"][0]["name"] == "x"
    assert isinstance(out["kept"][0], dict)


def test_input_markers_are_not_mutated():
    m = _m(13.0, frames=72)
    validate_markers([m], RESOLVED, fps=FPS)
    assert m["duration_frames"] == 72


def test_second_piece_positions_use_the_running_offset():
    out = validate_markers([_m(35.0, frames=100)], RESOLVED, fps=FPS)
    (k,) = out["kept"]
    # position 4 + 5 = 9 s of a piece ending at 10 s: 1 s less the inset
    assert k["duration_frames"] == pytest.approx(24 - round(0.15 * FPS), abs=1)
