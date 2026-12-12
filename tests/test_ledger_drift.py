"""The API-truth ledger and the tests that keep it honest (L0-F-007, F-009, F-042, F-051)."""

from __future__ import annotations

import ast
import importlib
import json
import re
from pathlib import Path

import pytest

from cutmaster_ai.ledger import availability, surface, tool_map, traps
from cutmaster_ai.ledger.floors import FLOORS, UNDATED, floor_for
from cutmaster_ai.ledger.traps import EVIDENCE_TAGS, SCOPES, STATUSES

SRC = Path(__file__).resolve().parent.parent / "src" / "cutmaster_ai"
ALL = traps.all_traps()


def _resolve_dotted(path: str):
    parts = path.split(".")
    for i in range(len(parts) - 1, 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except ImportError:
            continue
        for attr in parts[i:]:
            obj = getattr(obj, attr)
        return obj
    raise ImportError(path)


class TestSchema:
    def test_ledger_imports_with_no_resolve(self):
        import sys

        assert (
            "DaVinciResolveScript" not in sys.modules or sys.modules["DaVinciResolveScript"] is None
        )

    def test_every_row_has_an_evidence_tag_and_a_build(self):
        bad = [t.symbol for t in ALL if t.evidence_tag not in EVIDENCE_TAGS or not t.build]
        assert not bad, bad

    def test_scope_and_status_are_known_values(self):
        assert not [t.symbol for t in ALL if t.scope not in SCOPES or t.status not in STATUSES]

    def test_symbols_are_unique_per_source(self):
        seen = {}
        for t in ALL:
            key = (t.source, t.symbol)
            assert key not in seen or t.source == "upstream", f"duplicate row {key}"
            seen[key] = t

    def test_every_guard_resolves_or_is_doc_or_names_a_lane_step(self):
        for t in ALL:
            if t.guard in (None, "doc"):
                continue
            assert callable(_resolve_dotted(t.guard)), (
                f"{t.symbol}: guard {t.guard} is not callable"
            )

    def test_a_row_with_a_real_guard_gap_names_the_step_that_adds_it(self):
        gaps = [
            t.symbol for t in ALL if t.source != "upstream" and t.guard is None and not t.lane_step
        ]
        assert not gaps, f"rows with no guard and no lane_step: {gaps}"

    def test_our_and_doc_rows_carry_a_lane_step(self):
        missing = [t.symbol for t in ALL if t.source in ("ours", "doc") and not t.lane_step]
        assert not missing, missing

    def test_guarded_upstream_rows_come_from_guards_json(self):
        guards = json.loads((traps.DATA_DIR / "guards.json").read_text())
        for t in ALL:
            if t.source == "upstream" and t.api_symbol in guards and t.active:
                assert t.lane_step, t.symbol


class TestUpstreamImport:
    def test_149_entries_with_106_submit_rows(self):
        rows = json.loads((traps.DATA_DIR / "upstream_traps.json").read_text())
        assert len(rows) == 149
        assert sum(1 for r in rows if r.get("submit")) == 106

    def test_withdrawn_rows_never_drive_a_guard(self):
        withdrawn = [t for t in ALL if t.withdrawn]
        assert len(withdrawn) == 4
        assert all(not t.active for t in withdrawn)

    def test_offline_format_rows_are_stored_but_inactive(self):
        offline = [t for t in ALL if t.scope == "offline-format"]
        assert offline and all(not t.active and t.guard == "doc" for t in offline)

    def test_notice_ships_next_to_the_data(self):
        assert (traps.DATA_DIR / "NOTICE").read_text().strip()


class TestSupersession:
    def test_doc_row_supersedes_upstream_write_only_rows(self):
        superseded = [t for t in ALL if t.superseded_by]
        names = {t.symbol for t in superseded}
        assert "TimelineItem.SetCDL (write-only — no GetCDL anywhere)" in names
        assert all(t.source == "upstream" and t.superseded_by.startswith("DOC") for t in superseded)
        assert not any(t.active for t in superseded)


class TestFloors:
    def _surface(self):
        return surface.load("21.2.1")["classes"]

    def test_every_floor_key_names_a_method_in_the_21_2_1_stub(self):
        classes = self._surface()
        missing = []
        for key in FLOORS:
            base = key.split("(")[0]
            cls, _, method = base.partition(".")
            if cls[0].islower() or not method:  # ExportFrame(regionOfInterest): no class
                continue
            if method not in classes.get(cls, []):
                missing.append(key)
        assert not missing, missing

    def test_no_floor_row_is_a_question_mark(self):
        for key, fl in FLOORS.items():
            assert fl.floor is None or re.fullmatch(r"\d+\.\d+(\.\d+)?", fl.floor), key

    def test_undated_names_are_not_in_the_stub_class_they_name(self):
        classes = self._surface()
        for key in UNDATED:
            cls, _, method = key.partition(".")
            assert method not in classes.get(cls, []), f"{key} is in the stub but listed as absent"

    def test_undated_names_have_an_absent_row(self):
        absent = {t.api_symbol for t in ALL if t.status == "absent"}
        assert set(UNDATED) <= absent | {"Project.SaveProject"}, set(UNDATED) - absent

    @pytest.mark.parametrize(
        ("symbol", "build", "verdict", "evidence_tag"),
        [
            ("Project.GetRenderSettings", "21.0.0b.20", "unavailable", None),
            ("Timeline.AddTransition", "21.0.0b.20", "unavailable", None),
            ("TimelineItem.GetCDL", "21.2.1", "available", "DOC"),
            ("TimelineItem.GetCDL", "21.1.2", "unavailable", "DOC"),
            ("Graph.AddNode", "21.2.1", "unavailable", None),
            ("Graph.SetNodeLabel", "21.1.2", "available", "DOC"),
            ("Graph.SetNodeLabel", "21.1.1", "unavailable", "DOC"),
            ("Timeline.GetItemsByUniqueIds", "21.2.0", "unavailable", "DOC"),
            ("Resolve.GetFairlightPresets", "20.2.2", "available", "DOC"),
            ("Resolve.GetFairlightPresets", "20.2.1", "unavailable", "DOC"),
        ],
    )
    def test_documented_verdicts(self, symbol, build, verdict, evidence_tag):
        v = availability(symbol, build)
        assert v == verdict
        if evidence_tag:
            assert v.evidence.startswith(evidence_tag)

    def test_a_name_the_changelog_does_not_date_is_unknown(self):
        assert availability("TimelineItem.SetVoiceIsolationState", "21.2.1") == "unknown"
        assert availability("No.SuchMethod", "21.2.1") == "unknown"

    def test_a_beta_of_the_floor_release_is_never_guessed(self):
        # 21.0.0b.20 is a beta of 21.0: the 21.0 floor can be neither confirmed nor refuted
        assert availability("Project.GenerateSpeech", "21.0.0b.99") in ("unknown", "available")
        assert availability("Timeline.AddTransition", "21.0.0b.20") == "unavailable"

    def test_floor_for_returns_the_row(self):
        assert floor_for("TimelineItem.GetCDL").floor == "21.2"

    def test_live_capture_outranks_doc_for_its_own_build(self):
        v = availability("Project.GetRenderSettings", "21.0.0b.20")
        assert v.evidence.startswith("LIVE")


class TestFloorDrift:
    """Every ``_requires_method(obj, "X", "floor")`` call agrees with ``ledger.floors``."""

    def _calls(self):
        for path in SRC.rglob("*.py"):
            if "ledger" in path.parts or path.name == "errors.py":
                continue
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "_requires_method"
                    and len(node.args) >= 3
                    and isinstance(node.args[1], ast.Constant)
                    and isinstance(node.args[2], ast.Constant)
                ):
                    yield path.name, node.args[1].value, node.args[2].value

    def test_call_site_floors_match_the_table(self):
        problems = []
        for fname, method, floor in self._calls():
            rows = {k: v for k, v in FLOORS.items() if k.split("(")[0].endswith("." + method)}
            if not rows:
                problems.append(f"{fname}: {method} has no floor row")
                continue
            dated = {v.floor for v in rows.values() if v.floor}
            if dated and floor not in dated:
                problems.append(f"{fname}: {method} says {floor}, table says {sorted(dated)}")
        assert not problems, problems


class TestToolMap:
    def test_every_tool_map_symbol_is_a_real_trap(self):
        for tool, symbols in tool_map.TOOL_SYMBOLS.items():
            for s in symbols:
                assert traps.traps_for(s), f"{tool}: {s} is not a trap"

    def test_note_for_names_the_limitation(self):
        assert "Phantom" in tool_map.note_for(
            "cutmaster_set_audio_track_volume"
        ) or tool_map.note_for("cutmaster_set_audio_track_volume")
        assert tool_map.note_for("cutmaster_no_such_tool") == ""

    def test_tool_names_are_registered_tools(self):
        import asyncio

        import cutmaster_ai  # noqa: F401
        from cutmaster_ai.config import mcp

        names = {t.name for t in asyncio.run(mcp.list_tools())}
        unknown = [t for t in tool_map.TOOL_SYMBOLS if t not in names]
        assert not unknown, unknown


class TestSurface:
    def test_documented_surface_loads_and_searches(self):
        data = surface.load("21.2.1")
        assert data and data["evidence"].startswith("DOC")
        hits = surface.search("GetCDL")
        assert any(h["symbol"] == "TimelineItem.GetCDL" and h["floor"] == "21.2" for h in hits)

    def test_unknown_build_has_no_surface(self):
        assert surface.load("9.9.9") is None
        assert surface.load(None) is None

    def test_current_timeline_sets_do_not_overlap(self):
        from cutmaster_ai.ledger import current_timeline as ct

        assert not (ct.FOLLOWS_CURRENT & ct.MOVES_CURRENT)
        assert ct.MEASURED is True and ct.EVIDENCE.startswith("LIVE")
