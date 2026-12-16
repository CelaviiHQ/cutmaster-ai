"""The plugin ZIP carries everything it promises and nothing machine-specific (L10-S-005, L0-S-001)."""

import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "scripts" / "build-plugin.sh"
PACKAGE = ROOT / "scripts" / "package.sh"
VERSION = re.search(r'^version\s*=\s*"([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.M).group(
    1
)
HOME_PATH = re.compile(rb"/(Users|home)/[A-Za-z0-9_.-]+/")

pytestmark = pytest.mark.skipif(
    not all(shutil.which(t) for t in ("bash", "rsync", "zip")), reason="needs bash, rsync and zip"
)


def build(out: Path, *flags):
    return subprocess.run(
        ["bash", str(BUILD), "--output", str(out), *flags],
        capture_output=True,
        text=True,
        timeout=180,
    )


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    out = tmp_path_factory.mktemp("bundle")
    r = build(out)
    assert r.returncode == 0, r.stdout + r.stderr
    path = out / f"cutmaster-ai-plugin-v{VERSION}.zip"
    assert path.is_file()
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        files = {n: z.read(n) for n in names if not n.endswith("/")}
    return {"path": path, "names": names, "files": files}


def test_the_four_parts_are_in_the_zip(bundle):
    files = bundle["files"]
    assert len([n for n in files if re.fullmatch(r"skills/[^/]+/SKILL\.md", n)]) >= 9
    assert len([n for n in files if re.fullmatch(r"agents/[^/]+\.md", n)]) >= 7
    for need in (".claude-plugin/plugin.json", "hooks/hooks.json", "hooks/guard.py"):
        assert need in files, need


def test_every_file_a_hook_names_is_in_the_zip(bundle):
    hooks = json.loads(bundle["files"]["hooks/hooks.json"])
    scripts = set()
    for entries in hooks["hooks"].values():
        for entry in entries:
            for hook in entry["hooks"]:
                scripts |= set(re.findall(r"\$\{CLAUDE_PLUGIN_ROOT\}/([^\"\s]+)", hook["command"]))
    assert scripts
    for s in scripts:
        assert s in bundle["files"], s
    # the helpers and the list guard.py imports or reads
    for helper in ("_runtime.py", "_frames.py", "_media.py", "destructive_tools.json"):
        assert f"hooks/{helper}" in bundle["files"], helper


def test_no_absolute_path_no_env_file_no_cache_files(bundle):
    for name, data in bundle["files"].items():
        assert not HOME_PATH.search(data), f"{name} holds a home-directory path"
        base = name.rsplit("/", 1)[-1]
        assert not (base == ".env" or (base.startswith(".env.") and base != ".env.example")), name
        assert "__pycache__" not in name and not name.endswith((".pyc", ".DS_Store")), name


def test_the_zip_is_the_committed_plugin_folder(bundle):
    folder = ROOT / "plugins" / "cutmaster-ai"
    committed = {
        p.relative_to(folder).as_posix(): p.read_bytes()
        for p in folder.rglob("*")
        if p.is_file() and p.name != ".DS_Store"
    }
    assert bundle["files"] == committed
    manifest = json.loads(bundle["files"][".claude-plugin/plugin.json"])
    assert manifest["version"] == VERSION
    assert manifest["mcpServers"]["cutmaster-ai"]["command"] == "uv"
    assert ".mcp.json" not in bundle["files"]  # the repo-root file is a dev config


def test_the_zip_is_small(bundle):
    assert bundle["path"].stat().st_size < 2_000_000


def test_skills_only_drops_the_server_and_the_hooks(tmp_path):
    r = build(tmp_path, "--skills-only")
    assert r.returncode == 0, r.stdout + r.stderr
    with zipfile.ZipFile(tmp_path / f"cutmaster-ai-plugin-v{VERSION}.zip") as z:
        names = z.namelist()
        manifest = json.loads(z.read(".claude-plugin/plugin.json"))
    assert "mcpServers" not in manifest and "userConfig" not in manifest
    assert not [n for n in names if n.startswith("hooks/")]
    assert not {"pyproject.toml", "uv.lock", "server.py"} & set(names)
    assert [n for n in names if n.startswith("agents/")]


def test_a_repo_with_a_home_path_in_a_skill_is_refused(tmp_path):
    """The check step fails the build; copy the scripts and a minimal tree to prove it."""
    tree = tmp_path / "tree"
    for d in ("skills", "agents", "hooks", ".claude-plugin", "scripts", "plugins"):
        shutil.copytree(ROOT / d, tree / d, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(ROOT / "pyproject.toml", tree / "pyproject.toml")
    skill = next((tree / "skills").glob("*/SKILL.md"))
    skill.write_text(skill.read_text() + "\nSee /Users/someone/Projects/x/notes.md\n")
    r = subprocess.run(
        ["bash", str(tree / "scripts" / "build-plugin.sh"), "--output", str(tmp_path / "out")],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert r.returncode != 0 and "absolute path" in (r.stdout + r.stderr)
    assert not list((tmp_path / "out").glob("*.zip"))


def test_package_script_ships_agents_and_hooks_and_no_private_plans(tmp_path):
    r = subprocess.run(
        ["bash", str(PACKAGE), "--output", str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    with zipfile.ZipFile(tmp_path / f"cutmaster-ai-v{VERSION}.zip") as z:
        names = z.namelist()
    assert any(n.endswith("agents/cut-reviewer.md") for n in names)
    assert any(n.endswith("hooks/guard.py") for n in names)
    assert not [n for n in names if "/Implementation/" in n or "/.probe/" in n]
    bad_env = [n for n in names if re.search(r"/\.env($|\.)", n) and not n.endswith(".env.example")]
    assert not bad_env
