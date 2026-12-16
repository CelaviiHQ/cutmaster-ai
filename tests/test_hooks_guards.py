"""The frame-evidence guard, the source-media guard and the generated hook list (L10-S-010, S-011).

Hooks run the way Claude Code runs them: event JSON on stdin, decision JSON on stdout.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
GUARD = ROOT / "hooks" / "guard.py"
P = "mcp__cutmaster-ai__"
PLUGIN_P = "mcp__plugin_cutmaster-ai_cutmaster-ai__"


def run(event, *args, env=None, cwd=None):
    full = {k: v for k, v in os.environ.items() if k != "CUTMASTER_BLIND_GRADE"}
    full.update(env or {})
    r = subprocess.run(
        [sys.executable, str(GUARD), *args],
        input=json.dumps(event),
        capture_output=True,
        text=True,
        timeout=30,
        env=full,
        cwd=cwd,
    )
    return r.returncode, r.stdout, r.stderr


def pre(tool, session="s1", **tool_input):
    return {
        "hook_event_name": "PreToolUse",
        "session_id": session,
        "tool_name": tool,
        "tool_input": tool_input,
    }


def post(tool, session="s1", **tool_input):
    return {
        "hook_event_name": "PostToolUse",
        "session_id": session,
        "tool_name": tool,
        "tool_input": tool_input,
        "tool_response": {},
    }


def decision(out):
    hso = json.loads(out)["hookSpecificOutput"]
    assert hso["hookEventName"] == "PreToolUse"
    return hso["permissionDecision"], hso["permissionDecisionReason"]


# --- generated list ------------------------------------------------------------


def test_destructive_list_is_the_registry_export():
    sys.path.insert(0, str(ROOT / "scripts"))
    import gen_hook_lists

    on_disk = json.loads((ROOT / "hooks" / "destructive_tools.json").read_text())
    assert on_disk == gen_hook_lists.build()
    classes = json.loads((ROOT / "src" / "cutmaster_ai" / "safety" / "classes.json").read_text())
    assert set(on_disk["destructive"]) == {
        n for n, v in classes.items() if v["destructive"] and not n.startswith("cutmaster_run_")
    }


def test_hook_lists_name_live_tools():
    import asyncio

    import cutmaster_ai  # noqa: F401
    from cutmaster_ai.config import mcp

    live = {t.name for t in asyncio.run(mcp.list_tools(run_middleware=False))}
    data = json.loads((ROOT / "hooks" / "destructive_tools.json").read_text())
    for n in data["destructive"] + data["writes_code"]:
        assert n in live, n


def test_frame_tables_name_live_tools():
    import asyncio

    import cutmaster_ai  # noqa: F401
    from cutmaster_ai.config import mcp

    sys.path.insert(0, str(ROOT / "hooks"))
    import _frames

    live = {t.name for t in asyncio.run(mcp.list_tools(run_middleware=False))}
    # add_node is a live refusal on every build; it is listed so a future repair is covered
    for n in set(_frames.EVIDENCE_TOOLS) | set(_frames.GRADE_WRITERS) | set(_frames.BULK_WRITERS):
        assert n in live, n


# --- frame evidence --------------------------------------------------------------


@pytest.fixture
def data(tmp_path):
    return {"CLAUDE_PLUGIN_DATA": str(tmp_path / "plugin-data")}


def test_grade_without_frame_asks(data):
    code, out, _ = run(pre(P + "cutmaster_set_cdl", slope=[1, 1, 1]), env=data)
    kind, reason = decision(out)
    assert code == 0 and kind == "ask"
    assert "no frame has been captured or viewed" in reason and "CUTMASTER_BLIND_GRADE" in reason


def test_grade_after_frame_tool_is_silent(data):
    assert run(post(P + "cutmaster_capture_frame"), env=data) == (0, "", "")
    assert run(pre(P + "cutmaster_set_cdl"), env=data) == (0, "", "")


def test_evidence_is_per_session(data):
    run(post(P + "cutmaster_contact_sheet", session="a"), env=data)
    assert run(pre(P + "cutmaster_set_lut", session="a"), env=data)[1] == ""
    assert run(pre(P + "cutmaster_set_lut", session="b"), env=data)[1] != ""


def test_plugin_prefixed_names_count(data):
    run(post(PLUGIN_P + "cutmaster_review_cuts"), env=data)
    assert run(pre(PLUGIN_P + "cutmaster_set_cdl"), env=data)[1] == ""


def test_read_of_an_image_counts_and_of_a_script_does_not(data):
    run(post("Read", file_path="/x/script.py"), env=data)
    assert run(pre(P + "cutmaster_set_cdl"), env=data)[1] != ""
    run(post("Read", file_path="/x/frame_0001.PNG"), env=data)
    assert run(pre(P + "cutmaster_set_cdl"), env=data)[1] == ""


def test_evidence_lands_under_the_plugin_data_dir(data, tmp_path):
    run(post(P + "cutmaster_capture_frame"), env=data)
    files = list((tmp_path / "plugin-data" / "frame_evidence").glob("*.json"))
    assert len(files) == 1
    rec = json.loads(files[0].read_text())
    assert rec["session_id"] == "s1" and rec["tool"] == "cutmaster_capture_frame" and rec["time"]


def test_bulk_writers_ask_even_with_evidence(data):
    run(post(P + "cutmaster_capture_frame"), env=data)
    for tool in ("cutmaster_batch_apply_lut", "cutmaster_copy_grade_to_all"):
        kind, reason = decision(run(pre(P + tool), env=data)[1])
        assert kind == "ask" and "many clips" in reason
    kind, reason = decision(
        run(pre(P + "cutmaster_setup_log_grade", apply_to_all=True), env=data)[1]
    )
    assert "many clips" in reason


def test_blind_switch_turns_the_frame_check_off(data):
    env = {**data, "CUTMASTER_BLIND_GRADE": "1"}
    assert run(pre(P + "cutmaster_set_cdl"), env=env) == (0, "", "")
    assert run(pre(P + "cutmaster_quick_grade"), env=env) == (0, "", "")


def test_blind_switch_keeps_the_destructive_prompt(data):
    env = {**data, "CUTMASTER_BLIND_GRADE": "1"}
    kind, reason = decision(run(pre(P + "cutmaster_copy_grades"), env=env)[1])
    assert kind == "ask" and "destructive" in reason and "frame" not in reason


def test_destructive_grade_tool_gets_one_prompt_naming_both(data):
    kind, reason = decision(run(pre(P + "cutmaster_copy_grades", source="x"), env=data)[1])
    assert "destructive" in reason and "no frame" in reason


@pytest.mark.parametrize(
    ("tool", "args", "asks"),
    [
        ("cutmaster_color_assist", {}, False),
        ("cutmaster_color_assist", {"apply": False}, False),
        ("cutmaster_color_assist", {"apply": True}, True),
        ("cutmaster_match_to_reference", {"reference_path": "r.png"}, False),
        ("cutmaster_match_to_reference", {"apply": True}, True),
        ("cutmaster_match_look", {"apply": False}, False),
        ("cutmaster_match_look", {}, True),
        ("cutmaster_grade_loop", {}, False),
        ("cutmaster_grade_loop", {"dry_run": False}, True),
        ("cutmaster_list_versions", {}, False),
        ("cutmaster_get_cdl", {}, False),
        ("cutmaster_capture_frame", {}, False),
    ],
)
def test_which_calls_count_as_grade_writes(data, tool, args, asks):
    out = run(pre(P + tool, **args), env=data)[1]
    assert bool(out) is asks, (tool, args, out)


def test_color_assist_apply_after_its_own_preview_is_silent(data):
    run(post(P + "cutmaster_color_assist"), env=data)
    assert run(pre(P + "cutmaster_color_assist", apply=True), env=data)[1] == ""


def test_run_write_proxy_is_judged_by_its_target(data):
    out = run(
        pre(P + "cutmaster_run_write", name="set_cdl", arguments={"slope": [1, 1, 1]}), env=data
    )[1]
    kind, reason = decision(out)
    assert "cutmaster_set_cdl (through cutmaster_run_write)" in reason
    run(post(P + "cutmaster_run_read", name="capture_frame", arguments={}), env=data)
    assert run(pre(P + "cutmaster_run_write", name="set_cdl", arguments={}), env=data)[1] == ""


def test_post_hook_never_prints(data):
    assert run(post(P + "cutmaster_set_cdl"), env=data) == (0, "", "")
    assert run({"hook_event_name": "PostToolUse"}, env=data) == (0, "", "")


def test_unwritable_data_dir_fails_open(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    env = {"CLAUDE_PLUGIN_DATA": str(blocker / "sub")}
    assert run(post(P + "cutmaster_capture_frame"), env=env) == (0, "", "")


# --- source media ----------------------------------------------------------------

SCRATCH = {"TMPDIR": "/private/tmp"}


@pytest.fixture
def media_dir():
    """A folder outside every scratch root. ``tmp_path`` is under ``/tmp`` on Linux, which the
    guard treats as scratch, so tests that expect a question cannot use it."""
    d = Path(tempfile.mkdtemp(prefix=".cm-guard-test-", dir=Path.home()))
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.mark.parametrize(
    "command",
    [
        "rm clip.mov",
        "rm -rf /Volumes/CARD/A001.braw",
        "mv /Volumes/CARD/A001.mxf /Volumes/BACKUP/",
        "mkdir x\nrm clip.mov",
        "ls; rm clip.mov",
        "cd /Volumes/CARD && rm clip.wav",
        "ffprobe clip.mov && rm clip.mov",
        "ffmpeg -i clip.mov clip.mov",
        "ffmpeg -y -i clip.mov -c copy clip.mov",
        "truncate -s 0 take.aif",
        "dd if=/dev/zero of=take.wav bs=1m",
        "sed -i '' s/a/b/ grade.drx",
        "sed --in-place s/a/b/ grade.drx",
        "rsync -a --delete /Volumes/CARD/clip.mov /Volumes/B/",
        "sudo rm clip.mov",
        "FOO=1 rm clip.mov",
        "rm *.mov",
        "unlink A001.r3d",
    ],
)
def test_mutating_media_commands_ask(command):
    code, out, _ = run(pre("Bash", command=command), "--no-env-guard", env=SCRATCH)
    kind, reason = decision(out)
    assert code == 0 and kind == "ask" and "tripwire" in reason


@pytest.mark.parametrize(
    "command",
    [
        "ls -la /Volumes/CARD",
        "ffprobe clip.mov",
        "ffmpeg -i clip.mov",
        "ffmpeg -i clip.mov out.wav.txt",
        "cp clip.mov /private/tmp/clip.mov",
        "rm /private/tmp/x/clip.mov",
        "rm /tmp/clip.mov",
        "mv /tmp/a.mov /tmp/b.mov",
        "ffmpeg -i clip.mov /private/tmp/proxy.mov",
        "rm notes.txt",
        "echo hi > notes.txt",
        "cat clip.mov | wc -c",
        "git status",
    ],
)
def test_reads_and_scratch_writes_pass(command):
    assert run(pre("Bash", command=command), "--no-env-guard", env=SCRATCH) == (0, "", "")


def test_scratch_roots_from_cutmaster_output_dir_and_home(media_dir):
    env = {**SCRATCH, "CUTMASTER_OUTPUT_DIR": str(media_dir / "out")}
    cmd = f"rm {media_dir}/out/render.mov"
    assert run(pre("Bash", command=cmd), "--no-env-guard", env=env)[1] == ""
    assert run(pre("Bash", command=f"rm {media_dir}/other/render.mov"), "--no-env-guard", env=env)[
        1
    ]
    home_scratch = "rm ~/.cutmaster/cache/x.wav"
    assert run(pre("Bash", command=home_scratch), "--no-env-guard", env=SCRATCH)[1] == ""


def test_copy_and_redirect_onto_an_existing_media_file_ask(media_dir):
    existing = media_dir / "clip.mov"
    existing.write_bytes(b"x")
    for cmd in (f"cp new.mov {existing}", f"echo x > {existing}", f"cat a >> {existing}"):
        assert run(pre("Bash", command=cmd), "--no-env-guard", env=SCRATCH)[1], cmd
    # onto a file that does not exist yet is a new derivative, not a rewrite
    fresh = media_dir / "fresh.mov"
    assert run(pre("Bash", command=f"cp a.mov {fresh}"), "--no-env-guard", env=SCRATCH)[1] == ""
    assert run(pre("Bash", command=f"echo x > {fresh}"), "--no-env-guard", env=SCRATCH)[1] == ""


def test_ffmpeg_into_an_existing_media_file_asks(media_dir):
    existing = media_dir / "master.mp4"
    existing.write_bytes(b"x")
    cmd = f"ffmpeg -i other.mov {existing}"
    assert run(pre("Bash", command=cmd), "--no-env-guard", env=SCRATCH)[1]
    assert (
        run(
            pre("Bash", command=f"ffmpeg -i other.mov {media_dir}/new.mp4"),
            "--no-env-guard",
            env=SCRATCH,
        )[1]
        == ""
    )


def test_exiftool_write_asks_and_read_does_not():
    assert run(pre("Bash", command="exiftool -Title=x clip.mov"), "--no-env-guard", env=SCRATCH)[1]
    assert run(pre("Bash", command="exiftool clip.mov"), "--no-env-guard", env=SCRATCH)[1] == ""


def test_media_guard_runs_with_and_without_the_dotenv_guard():
    cmd = "rm clip.mov"
    assert run(pre("Bash", command=cmd), env=SCRATCH)[1]
    # the shipped plugin does not block a user's own .env commands, only dev sessions do
    code, out, err = run(pre("Bash", command="cat .env"), "--no-env-guard", env=SCRATCH)
    assert (code, out, err) == (0, "", "")
    assert run(pre("Bash", command="cat .env"), env=SCRATCH)[0] == 2


def test_relative_paths_resolve_against_the_event_cwd(tmp_path):
    ev = pre("Bash", command="rm clip.mov")
    ev["cwd"] = "/private/tmp/work"
    assert run(ev, "--no-env-guard", env=SCRATCH) == (0, "", "")
    ev["cwd"] = "/Volumes/CARD"
    assert run(ev, "--no-env-guard", env=SCRATCH)[1]


def test_tmpdir_that_covers_everything_is_not_trusted():
    env = {"TMPDIR": "/"}
    assert run(pre("Bash", command="rm /Volumes/CARD/clip.mov"), "--no-env-guard", env=env)[1]
