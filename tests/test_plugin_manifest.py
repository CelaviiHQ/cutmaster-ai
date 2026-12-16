"""The plugin manifest, the marketplace file and the MCP registration cannot drift (L10-S-001 to S-004).

The version is read from ``pyproject.toml`` so a bump (``scripts/bump_version.py``) stays in sync.
Field names are from the Claude Code plugin reference (code.claude.com/docs/en/plugins/manifest-reference
and /marketplace-reference); ``claude plugin validate`` is the authoritative check and runs in
``tests/test_plugin_bundle.py`` when the CLI is installed.
"""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PLUGIN = json.loads((ROOT / ".claude-plugin" / "plugin.json").read_text())
MARKET = json.loads((ROOT / ".claude-plugin" / "marketplace.json").read_text())
PYPROJECT = (ROOT / "pyproject.toml").read_text()
VERSION = re.search(r'^version\s*=\s*"([^"]+)"', PYPROJECT, re.M).group(1)
SERVER_KEY = "cutmaster-ai"
HOME_PATH = re.compile(r"/(Users|home)/[A-Za-z0-9_.-]+/")


def _frontmatter(path: Path) -> dict:
    head = re.match(r"---\n(.*?)\n---", path.read_text(), re.S).group(1)
    out = {}
    for line in head.splitlines():
        m = re.match(r"^([A-Za-z_]+):\s*(.*)$", line)
        if m:
            out[m.group(1)] = m.group(2).strip().strip('"')
    return out


# --- versions ------------------------------------------------------------------


def test_plugin_version_is_the_package_version():
    init = (ROOT / "src" / "cutmaster_ai" / "__init__.py").read_text()
    assert re.search(r'^__version__\s*=\s*"([^"]+)"', init, re.M).group(1) == VERSION
    assert PLUGIN["version"] == VERSION


def test_marketplace_entry_versions_agree():
    for entry in MARKET["plugins"]:
        assert entry.get("version", VERSION) == VERSION


def test_the_server_is_pinned_to_the_release():
    args = PLUGIN["mcpServers"][SERVER_KEY]["args"]
    pins = [a for a in args if re.fullmatch(r"cutmaster-ai(\[[a-z,]+\])?==[\w.]+", a)]
    assert len(pins) == 1, args
    assert pins[0].rsplit("==", 1)[1] == VERSION


# --- names and fields ----------------------------------------------------------


def test_names_are_installable_and_not_reserved():
    name = PLUGIN["name"]
    assert re.fullmatch(r"[a-z0-9][a-z0-9-]*", name)
    assert not re.match(r"(claude|anthropic|anthropics|cc-plugin)[-_]", name, re.I)
    assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", MARKET["name"])
    assert not re.match(r"(claude|anthropic)", MARKET["name"], re.I)
    assert MARKET["owner"]["name"]
    assert [p["name"] for p in MARKET["plugins"]] == [name]  # entry name == manifest name


def test_marketplace_source_is_the_plugin_folder_and_has_no_directory_only_fields():
    entry = MARKET["plugins"][0]
    assert entry["source"] == "./plugins/cutmaster-ai"  # generated, see test_plugin_folder.py
    # the directory-listing fields are set in plugin.json only (the validator flags them in an entry)
    assert not {"icon", "documentationUrl", "supportUrl", "privacyPolicyUrl"} & set(entry)


def test_description_has_no_tool_count():
    for text in (PLUGIN["description"], MARKET["plugins"][0]["description"], MARKET["description"]):
        assert not re.search(r"\b\d{2,3}\+? tools\b", text), text


def test_directory_listing_fields_are_https_urls():
    for key in ("documentationUrl", "supportUrl", "privacyPolicyUrl", "homepage"):
        assert PLUGIN[key].startswith("https://"), key
    if "icon" in PLUGIN:
        assert (ROOT / PLUGIN["icon"]).is_file()


def test_engines_is_a_range_and_not_below_the_field_itself():
    rng = PLUGIN["engines"]["claude-code"]
    m = re.fullmatch(r">=2\.1\.(\d+)", rng)
    assert m and int(m.group(1)) >= 328  # `network` (2.1.328) and `engines` (2.1.323) need it


# --- MCP registration ----------------------------------------------------------


def test_server_launch_has_no_machine_path_and_no_unpinned_npx():
    server = PLUGIN["mcpServers"][SERVER_KEY]
    assert server["command"] == "uvx"
    text = json.dumps(PLUGIN) + (ROOT / ".mcp.json").read_text() + json.dumps(MARKET)
    assert not HOME_PATH.search(text)
    root_mcp = json.loads((ROOT / ".mcp.json").read_text())
    for srv in root_mcp["mcpServers"].values():
        assert srv["command"] != "npx", (
            "the repo-root .mcp.json is the plugin's too: no unpinned npx"
        )
    assert set(root_mcp["mcpServers"]) == {SERVER_KEY}


def test_code_execution_is_off_by_default_and_the_user_can_change_it():
    server = PLUGIN["mcpServers"][SERVER_KEY]
    assert (
        server["env"]["CUTMASTER_DISABLE_CODE_EXECUTION"] == "${user_config.disable_code_execution}"
    )
    opt = PLUGIN["userConfig"]["disable_code_execution"]
    assert opt["default"] == "1" and opt["type"] == "string"
    assert "0" in opt["description"]


def test_keys_are_sensitive_optional_and_every_reference_is_declared():
    cfg = PLUGIN["userConfig"]
    for key in ("gemini_api_key", "deepgram_api_key"):
        assert cfg[key]["sensitive"] is True and not cfg[key].get("required")
        assert "optional" in cfg[key]["title"].lower()
    for option in cfg.values():
        assert {"type", "title", "description"} <= set(option)
    refs = set(re.findall(r"\$\{user_config\.(\w+)\}", json.dumps(PLUGIN["mcpServers"])))
    assert refs and refs <= set(cfg)


def test_data_flow_is_named_in_the_key_descriptions():
    cfg = PLUGIN["userConfig"]
    assert "Google Gemini" in cfg["gemini_api_key"]["description"]
    assert "Deepgram" in cfg["deepgram_api_key"]["description"]
    hosts = PLUGIN["network"]["hosts"]
    assert "generativelanguage.googleapis.com" in hosts and "api.deepgram.com" in hosts


def test_agent_tool_prefix_matches_the_registered_server():
    from_manifest = f"mcp__plugin_{PLUGIN['name']}_{SERVER_KEY}__"
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import gen_agent_tools

    assert from_manifest == gen_agent_tools.TOOL_PREFIX


def test_shipped_hooks_resolve_through_the_plugin_root():
    cfg = json.loads((ROOT / "hooks" / "hooks.json").read_text())
    for entries in cfg["hooks"].values():
        for entry in entries:
            for hook in entry["hooks"]:
                m = re.search(r'"\$\{CLAUDE_PLUGIN_ROOT\}/([^"]+)"', hook["command"])
                assert m, hook["command"]  # quoted, as `claude plugin validate` wants
                assert (ROOT / m.group(1)).is_file()
    assert not HOME_PATH.search(json.dumps(cfg))


# --- skills and agents ---------------------------------------------------------


def test_skill_names_match_their_directories():
    dirs = sorted(p for p in (ROOT / "skills").iterdir() if p.is_dir())
    assert dirs
    for d in dirs:
        assert (d / "SKILL.md").is_file(), d.name
        assert _frontmatter(d / "SKILL.md")["name"] == d.name


def test_agent_frontmatter_has_the_five_keys():
    files = sorted((ROOT / "agents").glob("*.md"))
    assert files
    for f in files:
        fm = _frontmatter(f)
        assert {"name", "description", "when_to_use", "tools"} <= set(fm), f.name
        assert fm["name"] == f.stem


def test_readme_counts_of_skills_and_agents_match_the_files():
    readme = (ROOT / "README.md").read_text()
    skills = len([p for p in (ROOT / "skills").iterdir() if p.is_dir()])
    agents = len(list((ROOT / "agents").glob("*.md")))
    for count, kind in re.findall(r"\b(\d+)\s+(skills|agents)\b", readme, re.I):
        want = skills if kind.lower() == "skills" else agents
        assert int(count) == want, f"README says {count} {kind}; there are {want}"


@pytest.mark.parametrize("name", ["plugin.json", "marketplace.json"])
def test_manifests_are_valid_json_with_a_final_newline(name):
    text = (ROOT / ".claude-plugin" / name).read_text()
    json.loads(text)
    assert text.endswith("\n")
