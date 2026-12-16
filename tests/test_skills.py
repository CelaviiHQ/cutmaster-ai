"""Shipped skills are well formed, name only real tools and state build floors (L10-S-030, S-084).

* every `skills/*/SKILL.md` has portable frontmatter and a useful description;
* every `cutmaster_*` token in a skill or agent is a tool in the full registry;
* a skill that names a tool listed in `docs/skill-build-floors.md` carries that tool's wording;
* a skill that names any tool tells the agent to quote the remediation a refusal carries.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SKILLS = sorted((ROOT / "skills").glob("*/SKILL.md"), key=lambda p: p.parent.name)
AGENTS = sorted((ROOT / "agents").glob("*.md"))
FLOORS_DOC = ROOT / "docs" / "skill-build-floors.md"

#: The six fields the Agent Skills standard allows, so one file also uploads to claude.ai.
PORTABLE_KEYS = {"name", "description", "license", "compatibility", "metadata", "allowed-tools"}
#: Claude Code's guidance for a skill body; the listing truncates a description near 1,536.
MAX_LINES = 500
MAX_DESCRIPTION = 1024
MIN_DESCRIPTION = 80

#: Words that look like tool names but are the package or a placeholder.
NOT_TOOLS = {"cutmaster_ai"}
TOKEN = re.compile(r"(?<![A-Za-z0-9])cutmaster_[a-z0-9_]+")

EXPECTED_NEW = [
    "cutmaster",
    "session",
    "tighten",
    "media-analysis",
    "audio",
    "fusion-templates",
]


def _live_tools() -> set[str]:
    import asyncio

    import cutmaster_ai  # noqa: F401  (registers tools)
    from cutmaster_ai.config import mcp

    return {t.name for t in asyncio.run(mcp.list_tools())}


def _frontmatter(path: Path) -> dict[str, str]:
    """Top-level keys of the YAML block, with folded or literal values joined by spaces."""
    text = path.read_text()
    m = re.match(r"---\n(.*?)\n---\n", text, re.S)
    assert m, f"{path.parent.name}: no frontmatter block"
    out: dict[str, str] = {}
    key = None
    for line in m.group(1).splitlines():
        top = re.match(r"^([A-Za-z][\w-]*):\s*(.*)$", line)
        if top and not line.startswith((" ", "\t")):
            key = top.group(1)
            val = top.group(2).strip()
            out[key] = "" if val in (">", "|", ">-", "|-") else val.strip("\"'")
        elif key:
            out[key] = (out[key] + " " + line.strip()).strip()
    return out


def _floor_rows() -> dict[str, str]:
    rows: dict[str, str] = {}
    for line in FLOORS_DOC.read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 3 and re.fullmatch(r"`cutmaster_[a-z0-9_]+`", cells[0]):
            rows[cells[0].strip("`")] = cells[2]
    return rows


def _tokens(path: Path) -> set[str]:
    """Tool names in a file; a trailing underscore is a wildcard prefix, not a name."""
    found = {t for t in TOKEN.findall(path.read_text()) if not t.endswith("_")}
    return found - NOT_TOOLS


@pytest.fixture(scope="module")
def live() -> set[str]:
    return _live_tools()


def test_new_skills_exist():
    names = {p.parent.name for p in SKILLS}
    assert set(EXPECTED_NEW) <= names, f"missing skills: {sorted(set(EXPECTED_NEW) - names)}"


@pytest.mark.parametrize("skill", SKILLS, ids=lambda p: p.parent.name)
def test_frontmatter(skill):
    fm = _frontmatter(skill)
    assert fm.get("name") == skill.parent.name, "name must equal the directory"
    extra = set(fm) - PORTABLE_KEYS
    assert not extra, f"{skill.parent.name}: keys outside the portable six: {sorted(extra)}"
    desc = fm.get("description", "")
    assert MIN_DESCRIPTION <= len(desc) <= MAX_DESCRIPTION, (
        f"{skill.parent.name}: description is {len(desc)} characters; "
        f"say what it does and when to use it ({MIN_DESCRIPTION}-{MAX_DESCRIPTION})"
    )
    assert re.search(r"\b[Uu]se\b|\b[Ww]hen\b|\b[Aa]pply\b", desc), (
        f"{skill.parent.name}: the description must say when to use the skill"
    )


@pytest.mark.parametrize("skill", SKILLS, ids=lambda p: p.parent.name)
def test_body_length(skill):
    n = len(skill.read_text().splitlines())
    assert n < MAX_LINES, f"{skill.parent.name}: {n} lines (limit {MAX_LINES})"


@pytest.mark.parametrize("skill", SKILLS, ids=lambda p: p.parent.name)
def test_skill_tools_exist(skill, live):
    phantom = sorted(_tokens(skill) - live)
    assert not phantom, f"{skill.parent.name}: tools not in the registry: {phantom}"


@pytest.mark.parametrize("agent", AGENTS, ids=lambda p: p.stem)
def test_agent_tools_exist(agent, live):
    phantom = sorted(_tokens(agent) - live)
    assert not phantom, f"{agent.name}: tools not in the registry: {phantom}"


def test_floor_table_names_live_tools(live):
    rows = _floor_rows()
    assert len(rows) >= 40, "the floor table did not parse"
    assert not sorted(set(rows) - live), f"floor rows for unknown tools: {sorted(set(rows) - live)}"
    for tool, wording in rows.items():
        assert re.fullmatch(
            r"needs Resolve \d+(\.\d+)* or later|not available on any build|read back from a queued job",
            wording,
        ), f"{tool}: unexpected wording {wording!r}"


@pytest.mark.parametrize("skill", SKILLS, ids=lambda p: p.parent.name)
def test_skill_states_floors(skill):
    text = skill.read_text()
    missing = [
        f"{tool}: {wording!r}"
        for tool, wording in _floor_rows().items()
        if tool in _tokens(skill) and wording not in text
    ]
    assert not missing, f"{skill.parent.name} names tools without their floor: {missing}"


@pytest.mark.parametrize("skill", SKILLS, ids=lambda p: p.parent.name)
def test_skill_quotes_refusals(skill):
    if not _tokens(skill):
        pytest.skip("names no tool")
    assert "remediation" in skill.read_text(), (
        f"{skill.parent.name}: add the line telling the agent to quote the remediation a "
        "refused tool returns, and not to invent menu paths"
    )


def _body(path: Path) -> str:
    text = path.read_text()
    return text.split("\n---\n", 1)[1] if text.startswith("---") else text


@pytest.mark.xfail(
    reason="agent bodies get their floors in L10-S-022; remove this marker when they do",
    strict=False,
)
@pytest.mark.parametrize("agent", AGENTS, ids=lambda p: p.stem)
def test_agent_body_states_floors(agent):
    """An agent whose body names a floor-listed tool states the floor (L10-S-084)."""
    body = _body(agent)
    named = {t for t in TOKEN.findall(body) if not t.endswith("_")}
    missing = [
        f"{tool}: {wording!r}"
        for tool, wording in _floor_rows().items()
        if tool in named and wording not in agent.read_text()
    ]
    assert not missing, f"{agent.name} names tools without their floor: {missing}"


def test_floor_test_catches_a_missing_floor(tmp_path):
    """The check itself: a skill naming `cutmaster_get_cdl` without 21.2 is flagged."""
    rows = _floor_rows()
    text = "Use cutmaster_get_cdl to read the CDL back."
    names = set(TOKEN.findall(text))
    flagged = [t for t in names if t in rows and rows[t] not in text]
    assert flagged == ["cutmaster_get_cdl"]
