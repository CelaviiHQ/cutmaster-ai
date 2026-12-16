#!/usr/bin/env python3
"""Measure what each tool surface costs and whether a model still finds the right tool (L0-S-007).

Runs ``claude -p`` once per (surface, prompt) against this server in ``CUTMASTER_SAFE_MODE=readonly`` (a session-start probe may use ``--safe-mode off`` to see every tool; it calls none)
and records, from the stream-json usage numbers: input-side tokens of the first request (session
start), tokens over the whole task, turns, tool calls, wall time, cost, and whether the model
reached an accepted tool (directly or through ``cutmaster_run_read``).

    python scripts/eval_surface.py run --surface slim --out results.jsonl            # all prompts
    python scripts/eval_surface.py run --surface search --prompts markers,multi --out results.jsonl
    python scripts/eval_surface.py run --surface slim --mode upfront --prompts start --out results.jsonl
    python scripts/eval_surface.py report results.jsonl

``--mode deferred`` is Claude Code's default (tool search on); ``--mode upfront`` sets
``ENABLE_TOOL_SEARCH=false`` so every listed definition is sent on every turn, the way a client
without deferred loading behaves.  The runs bill the user's Claude subscription and use the
live Resolve session read-only: run them one at a time (the scripting bridge is single-threaded).
Nothing here switches projects or timelines.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SERVER = "cutmaster-ai"
PREFIX = f"mcp__{SERVER}__"
FRAME = (
    "You have DaVinci Resolve tools from the cutmaster-ai server. Use them to answer from the "
    "live Resolve session; do not guess and do not change anything. Answer in two sentences or "
    "fewer.\n\nRequest: "
)

# name -> (prompt, [group, ...]); a group is a set of acceptable tools, every group must be hit.
TASKS: dict[str, tuple[str, list[set[str]]]] = {
    "start": ("Reply with the single word: ok", []),  # session-start probe, no tool wanted
    "project_info": (
        "What project is open in Resolve right now, and what are its frame rate and resolution?",
        [{"get_current_project", "get_project_setting", "get_timeline_setting"}],
    ),
    "list_timelines": ("List every timeline in the current project.", [{"list_timelines"}]),
    "markers": (
        "Show me the markers on the current timeline.",
        [{"get_timeline_markers"}],
    ),
    "render_settings": (
        "What are the current render settings on the Deliver page (format, codec, resolution)?",
        [{"get_render_settings", "get_render_format_and_codec", "get_render_resolutions"}],
    ),
    "node_graph": (
        "Show me the colour node graph of the first clip on video track 1 of the current timeline.",
        [{"get_node_graph", "get_pre_clip_graph", "get_post_clip_graph"}],
    ),
    "fusion": (
        "Get the Fusion composition info for the first clip on video track 1.",
        [{"fusion_get_comp_info", "get_fusion_comp_count", "fusion_probe_comp"}],
    ),
    "audio_tracks": (
        "What audio tracks does the current timeline have, and are any of them locked or disabled?",
        [{"get_audio_track_info", "get_track_info", "get_track_count"}],
    ),
    "pool_search": (
        "Find clips in the media pool whose name contains 'ncd'.",
        [{"search_clips"}],
    ),
    "delivery_targets": (
        "Which delivery targets can I render to? List their names.",
        [{"list_delivery_targets"}],
    ),
    "transcript": (
        "Read the transcript Resolve already holds for the media pool clip named 'RD-real'. "
        "Do not generate one.",
        [{"get_clip_transcription"}],
    ),
    "cut_digest": (
        "Read the first page of the cut digest for cut run 'eval-run-1'.",
        [{"cut_digest"}],
    ),
    "multi": (
        "Give me a status line: the open project's name, how many timelines it has, and for the "
        "current timeline its video and audio track counts and its marker count.",
        [
            {"get_current_project"},
            {"list_timelines"},
            {"get_timeline_markers"},
            {"get_current_timeline", "get_track_count", "get_track_info", "get_audio_track_info"},
        ],
    ),
}


def _mcp_config(surface: str, tmp: Path, safe_mode: str) -> Path:
    cfg = {
        "mcpServers": {
            SERVER: {
                "command": "uv",
                "args": ["run", "--directory", str(REPO), "python", "-m", "cutmaster_ai"],
                "env": {"CUTMASTER_SURFACE": surface, "CUTMASTER_SAFE_MODE": safe_mode},
            }
        }
    }
    path = tmp / f"mcp-{surface}-{safe_mode}.json"
    path.write_text(json.dumps(cfg))
    return path


def _short(name: str) -> str:
    n = name.removeprefix(PREFIX)
    return n.removeprefix("cutmaster_")


def parse_stream(lines: list[str]) -> dict:
    """Reduce stream-json output to one record."""
    turns: dict[str, dict] = {}
    order: list[str] = []
    calls: dict[str, dict] = {}
    init: dict = {}
    result: dict = {}
    for line in lines:
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        kind = ev.get("type")
        if kind == "system" and ev.get("subtype") == "init":
            init = ev
        elif kind == "assistant":
            msg = ev.get("message", {})
            mid = msg.get("id") or f"anon{len(order)}"
            if mid not in turns:
                turns[mid] = {}
                order.append(mid)
            turns[mid]["usage"] = msg.get("usage", {})  # later chunks carry the final output count
            for block in msg.get("content", []):
                if block.get("type") == "tool_use":
                    name, inp = block["name"], block.get("input") or {}
                    target = name
                    if name.endswith("cutmaster_run_read"):
                        target = str(inp.get("name", "")) or name
                    calls[block["id"]] = {"tool": name, "target": _short(target), "error": None}
        elif kind == "user":
            content = ev.get("message", {}).get("content")
            if isinstance(content, list):
                for block in content:
                    if block.get("type") == "tool_result" and block.get("tool_use_id") in calls:
                        calls[block["tool_use_id"]]["error"] = bool(block.get("is_error"))
        elif kind == "result":
            result = ev

    def ctx(u: dict) -> int:
        return (
            u.get("input_tokens", 0)
            + u.get("cache_creation_input_tokens", 0)
            + u.get("cache_read_input_tokens", 0)
        )

    usages = [turns[m]["usage"] for m in order]
    return {
        "mcp_status": [(s["name"], s["status"]) for s in init.get("mcp_servers", [])],
        "listed_tools": len([t for t in init.get("tools", []) if t.startswith(PREFIX)]),
        "turns": len(usages),
        "first_ctx": ctx(usages[0]) if usages else None,
        "ctx_tokens": sum(ctx(u) for u in usages),
        "out_tokens": sum(u.get("output_tokens", 0) for u in usages),
        "calls": list(calls.values()),
        "cost_usd": result.get("total_cost_usd"),
        "duration_ms": result.get("duration_ms"),
        "is_error": result.get("is_error"),
        "denials": len(result.get("permission_denials", []) or []),
        "answer": (result.get("result") or "")[:300],
    }


def grade(task: str, rec: dict) -> dict:
    groups = TASKS[task][1]
    hit = {c["target"] for c in rec["calls"] if c["error"] is not True}
    reached = {c["target"] for c in rec["calls"]}
    ok = all(g & hit for g in groups)
    reached_all = all(g & reached for g in groups)
    return {"success": ok if groups else None, "reached": reached_all if groups else None}


def run_one(surface: str, mode: str, task: str, tmp: Path, model: str, safe_mode: str) -> dict:
    cfg = _mcp_config(surface, tmp, safe_mode) if surface != "none" else None
    cmd = [
        "claude", "-p", FRAME + TASKS[task][0] if task != "start" else TASKS[task][0],
        "--model", model,
        "--strict-mcp-config",
        "--tools", "ToolSearch",
        "--allowedTools", f"mcp__{SERVER}",
        "--setting-sources", "project",
        "--disable-slash-commands",
        "--no-session-persistence",
        "--output-format", "stream-json", "--verbose",
    ]  # fmt: skip
    if cfg:
        cmd += ["--mcp-config", str(cfg)]
    else:
        cmd += ["--mcp-config", str(tmp / "empty.json")]
    env = dict(os.environ)
    env.pop("ENABLE_TOOL_SEARCH", None)
    if mode == "upfront":
        env["ENABLE_TOOL_SEARCH"] = "false"
    cwd = tmp / "cwd"
    cwd.mkdir(exist_ok=True)
    (tmp / "empty.json").write_text('{"mcpServers":{}}')
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=600)
    wall = time.time() - t0
    rec = parse_stream(proc.stdout.splitlines())
    rec.update(
        surface=surface,
        mode=mode,
        safe_mode=safe_mode,
        task=task,
        wall_s=round(wall, 1),
        model=model,
    )
    rec.update(grade(task, rec))
    if proc.returncode != 0:
        rec["stderr"] = proc.stderr[-300:]
    return rec


def cmd_run(args: argparse.Namespace) -> int:
    names = list(TASKS) if args.prompts == "all" else args.prompts.split(",")
    names = [n for n in names if n != "start"] if args.prompts == "all" else names
    bad = [n for n in names if n not in TASKS]
    if bad:
        print(f"unknown prompts: {bad}", file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory(prefix="eval-surface-") as d:
        for name in names:
            rec = run_one(args.surface, args.mode, name, Path(d), args.model, args.safe_mode)
            with open(args.out, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(
                f"{args.surface:6} {args.mode:8} {name:16} turns={rec['turns']} "
                f"first={rec['first_ctx']} total={rec['ctx_tokens']} ok={rec['success']} "
                f"calls={[c['target'] for c in rec['calls']]}"
            )
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    rows = [
        json.loads(line) for line in Path(args.results).read_text().splitlines() if line.strip()
    ]
    base = {r["mode"]: r["first_ctx"] for r in rows if r["surface"] == "none"}
    print("Session start: input-side tokens of the first request (a prompt that calls no tool)\n")
    print("| mode | surface | safe mode | tools listed | session start | over no-MCP baseline |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        if r["task"] == "start" and r["surface"] != "none":
            over = r["first_ctx"] - base.get(r["mode"], 0)
            print(
                f"| {r['mode']} | {r['surface']} | {r.get('safe_mode') or 'readonly'} | {r['listed_tools']} | {r['first_ctx']:,} | {over:,} |"
            )
    print(f"\nNo-MCP baseline: {base}\n")
    # first run of each (mode, surface, task) feeds the means; later runs are repeats
    first: dict[tuple, dict] = {}
    repeats = []
    for r in rows:
        if r["task"] == "start":
            continue
        k = (r["mode"], r["surface"], r["task"])
        if k in first:
            repeats.append(r)
        else:
            first[k] = r
    print(
        "| mode | surface | tasks | mean tokens/task | mean out | success | mean turns | mean tool calls | mean wall s | mean cost USD |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for mode, surface in sorted({(k[0], k[1]) for k in first}):
        tasks = [v for k, v in first.items() if k[:2] == (mode, surface)]
        succ = [t for t in tasks if t["success"]]

        def mean(key: str, tasks: list[dict] = tasks) -> float:
            return statistics.mean(t[key] for t in tasks)

        print(
            f"| {mode} | {surface} | {len(tasks)} | {mean('ctx_tokens'):,.0f} | {mean('out_tokens'):,.0f} | "
            f"{len(succ)}/{len(tasks)} | {mean('turns'):.1f} | "
            f"{statistics.mean(len(t['calls']) for t in tasks):.1f} | {mean('wall_s'):.0f} | "
            f"{statistics.mean(t['cost_usd'] or 0 for t in tasks):.3f} |"
        )
    print(
        "\n| mode | surface | task | turns | tool calls (! = error) | first request | all requests | reached right tool | wall s |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for r in list(first.values()) + repeats:
        calls = ", ".join(f"{c['target']}{'!' if c['error'] else ''}" for c in r["calls"])
        tag = " (repeat)" if r in repeats else ""
        print(
            f"| {r['mode']} | {r['surface']} | {r['task']}{tag} | {r['turns']} | {calls} | "
            f"{r['first_ctx']:,} | {r['ctx_tokens']:,} | {r['success']} | {r['wall_s']} |"
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--surface", choices=["full", "slim", "search", "none"], required=True)
    r.add_argument("--mode", choices=["deferred", "upfront"], default="deferred")
    r.add_argument("--prompts", default="all", help="comma list of: " + ", ".join(TASKS))
    r.add_argument("--model", default="sonnet")
    r.add_argument(
        "--safe-mode",
        default="readonly",
        choices=["readonly", "off"],
        help="off only for a session-start probe that calls no tool",
    )
    r.add_argument("--out", required=True)
    r.set_defaults(fn=cmd_run)
    p = sub.add_parser("report")
    p.add_argument("results")
    p.set_defaults(fn=cmd_report)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
