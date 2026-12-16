"""The review page (L8-E-036): plan plus report as one self-contained HTML page, and a plain-chat form.

The server cannot publish an artifact; a host that can (Claude Code, Claude Desktop) publishes
the HTML this returns.  The page makes no network call, loads nothing and runs no script: inline
CSS only, light and dark themes by the viewer's setting, a layout that holds at phone width.
Every string that came from the transcript or the plan is escaped.  A client without artifacts
reads :func:`render_review_markdown` in the chat instead.
"""

from __future__ import annotations

from html import escape

from .schema import SOURCE_NOTE

#: Rows shown per table: the page is a review, not an archive.  What is cut off is counted.
MAX_ROWS = 150


def _t(s: float) -> str:
    s = max(0.0, float(s))
    m, sec = divmod(s, 60)
    return f"{int(m)}:{sec:05.2f}"


def _dur(s: float) -> str:
    return f"{s:.1f}s" if s < 60 else f"{int(s // 60)}m {s % 60:04.1f}s"


def _e(x) -> str:
    return escape("" if x is None else str(x), quote=True)


_CSS = """
:root{--bg:#fbfaf7;--fg:#1d1c1a;--mute:#6b6862;--line:#e2dfd8;--card:#fff;--keep:#2f7d4f;--cut:#b4472f;--warn:#9a6a00;--info:#2d5f9a;--chip:#efece5}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#171614;--fg:#ecebe6;--mute:#a09d95;--line:#33312d;--card:#201f1c;--keep:#5fbf86;--cut:#e07c63;--warn:#e0b04a;--info:#7fb0e6;--chip:#2b2926}}
:root[data-theme="dark"]{--bg:#171614;--fg:#ecebe6;--mute:#a09d95;--line:#33312d;--card:#201f1c;--keep:#5fbf86;--cut:#e07c63;--warn:#e0b04a;--info:#7fb0e6;--chip:#2b2926}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:980px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:1.4rem;margin:0 0 4px}
h2{font-size:1.05rem;margin:28px 0 8px}
p.sub{color:var(--mute);margin:0 0 16px}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:8px;margin:12px 0}
.stat{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px}
.stat b{display:block;font-size:1.25rem}
.stat span{color:var(--mute);font-size:.8rem}
.strip{display:flex;height:22px;border:1px solid var(--line);border-radius:6px;overflow:hidden;background:var(--cut)}
.strip i{display:block;background:var(--keep);height:100%}
.legend{color:var(--mute);font-size:.8rem;margin:4px 0 0}
table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:8px;overflow:hidden}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-size:.75rem;text-transform:uppercase;letter-spacing:.04em;color:var(--mute);background:var(--chip)}
tr:last-child td{border-bottom:0}
td.n{white-space:nowrap;font-variant-numeric:tabular-nums}
td.t{color:var(--mute)}
.chip{display:inline-block;padding:1px 8px;border-radius:99px;background:var(--chip);font-size:.78rem}
.err{color:var(--cut)}.warn{color:var(--warn)}.info{color:var(--info)}
ul.issues{list-style:none;padding:0;margin:0}
ul.issues li{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--info);border-radius:6px;padding:8px 12px;margin:6px 0}
ul.issues li.error{border-left-color:var(--cut)}ul.issues li.warning{border-left-color:var(--warn)}
code{font:.85em ui-monospace,Menlo,monospace;background:var(--chip);padding:1px 5px;border-radius:4px}
.more{color:var(--mute);font-style:italic;margin:6px 0}
.wrap{overflow-x:auto}
footer{margin-top:32px;color:var(--mute);font-size:.82rem}
"""


def _table(head: list[str], rows: list[list[str]], classes: list[str] | None = None) -> str:
    classes = classes or [""] * len(head)
    out = ['<div class="wrap"><table><thead><tr>']
    out += [f"<th>{_e(h)}</th>" for h in head]
    out.append("</tr></thead><tbody>")
    for r in rows:
        out.append(
            "<tr>"
            + "".join(f'<td class="{c}">{cell}</td>' for cell, c in zip(r, classes, strict=True))
            + "</tr>"
        )
    out.append("</tbody></table></div>")
    return "".join(out)


def _more(total: int, shown: int) -> str:
    return f'<p class="more">{total - shown} more not shown.</p>' if total > shown else ""


def render_review_html(result: dict, report: dict, digest: dict, run_id: str) -> str:
    """The review page for a validated plan; ``report`` is :func:`report.build_cut_report`'s return."""
    plan = result["plan"]
    summary = report["summary"]
    sec = report["sections"]
    title = (plan or {}).get("name") or digest["timeline"].get("name") or "Cut review"
    parts: list[str] = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        "<title>Cut review</title>",
        f"<style>{_CSS}</style></head><body><main>",
        f"<h1>{_e(title)}</h1>",
    ]
    ok = result["ok"]
    built = report.get("execution")
    state = "built" if built else ("ready to build" if ok else "blocked: fix the errors first")
    parts.append(
        f'<p class="sub">{_e(digest["timeline"].get("name"))} &middot; {_e((plan or {}).get("format") or "")} '
        f'&middot; <b class="{"info" if ok else "err"}">{_e(state)}</b></p>'
    )
    if plan and plan["segments"]:
        kept, src = float(summary["kept_s"]), float(summary["source_s"]) or 1.0
        parts.append('<div class="stats">')
        for big, small in (
            (_dur(kept), "kept"),
            (_dur(src), "source"),
            (f"{100 * kept / src:.0f}%", "of the source"),
            (str(summary["segments"]), "pieces"),
            (str(summary["lift_count"]), "cuts inside"),
            (_dur(summary["estimated_seconds_removed"]), "lifted out"),
        ):
            parts.append(f'<div class="stat"><b>{_e(big)}</b><span>{_e(small)}</span></div>')
        parts.append("</div>")
        # strip: kept ranges against the source, in source order
        edge = 100.0 / src
        marks = "".join(
            f'<i style="margin-left:{max(0.0, s["start_s"] * edge - prev):.3f}%;width:{max(0.1, s["duration_s"] * edge):.3f}%"></i>'
            for s, prev in _strip_offsets(plan["segments"], edge)
        )
        parts.append(
            f'<div class="strip" role="img" aria-label="kept time against the source">{marks}</div>'
        )
        parts.append('<p class="legend">Green is kept, red is taken out, in source order.</p>')

    # issues
    issues = result["issues"]
    parts.append("<h2>Problems</h2>")
    if issues:
        parts.append('<ul class="issues">')
        for i in issues[:60]:
            seg = f" ({_e(i['segment'])})" if i.get("segment") else ""
            parts.append(
                f'<li class="{_e(i["level"])}"><b>{_e(i["code"])}</b>{seg}: {_e(i["message"])}</li>'
            )
        parts.append("</ul>" + _more(len(issues), 60))
    else:
        parts.append("<p>None.</p>")

    if plan and plan["segments"]:
        rows = [
            [
                _e(s["id"]),
                f"{_t(s['start_s'])} &ndash; {_t(s['end_s'])}",
                _e(f"{s['duration_s']:.1f}s"),
                _e(s.get("speaker") or ""),
                f"<b>{_e(s['reason'])}</b><br>{_e(s['text'])}" if s["reason"] else _e(s["text"]),
            ]
            for s in plan["segments"][:MAX_ROWS]
        ]
        parts.append("<h2>What plays, in order</h2>")
        parts.append(
            _table(
                ["#", "Source time", "Length", "Who", "Why and what is said"],
                rows,
                ["n", "n", "n", "n", ""],
            )
        )
        parts.append(_more(len(plan["segments"]), MAX_ROWS))

        lifts = sec["what_changes"]
        parts.append("<h2>What is taken out</h2>")
        if lifts:
            lrows = [
                [
                    f"{_t(x['start_s'])}",
                    _e(f"{x['seconds']:.1f}s"),
                    f'<span class="chip">{_e(x["kind"])}</span>'
                    + (
                        f' <span class="chip">{_e(x["confidence"])}</span>'
                        if x["confidence"]
                        else ""
                    ),
                    f"{_e(x['why'])}"
                    + (f'<br><span class="t">{_e(x["text"])}</span>' if x["text"] else ""),
                ]
                for x in sorted(lifts, key=lambda x: x["start_s"])[:MAX_ROWS]
            ]
            parts.append(_table(["At", "Length", "Kind", "What"], lrows, ["n", "n", "", ""]))
            parts.append(_more(len(lifts), MAX_ROWS))
        else:
            parts.append("<p>No cuts inside the kept span.</p>")
        parts.append(
            f'<p class="more">Before the first piece: {_dur(summary["head_trim_s"])}. After the last: {_dur(summary["tail_trim_s"])}.</p>'
        )

        parts.append("<h2>Needs a human</h2>")
        parts.append(
            _bullets(
                [f"<b>{_e(x['what'])}</b>: {_e(x['why'])}" for x in sec["needs_a_human"]],
                "Nothing flagged.",
            )
        )
        parts.append("<h2>Left alone on purpose</h2>")
        left = sec["left_alone"]
        parts.append(
            _bullets(
                [
                    f'{_t(x["start_s"])} <span class="chip">{_e(x["kind"])}</span> {_e(x["why"])}'
                    for x in left[:40]
                ],
                "No filler, pause or false start was left in.",
            )
            + _more(len(left), 40)
        )
        parts.append("<h2>Not verified</h2>")
        parts.append(
            _bullets(
                [f"<b>{_e(x['what'])}</b>: {_e(x['why'])}" for x in sec["not_verified"]],
                "Everything the checks cover was checked.",
            )
        )

        if plan["markers"]:
            parts.append("<h2>Markers</h2>")
            parts.append(
                _table(
                    ["At", "Name", "Colour", "Note"],
                    [
                        [
                            _t(m["at_s"]),
                            _e(m["name"]),
                            _e(m["color"]),
                            _e(m["note"]) + (" (cut out)" if m.get("cut_out") else ""),
                        ]
                        for m in plan["markers"][:MAX_ROWS]
                    ],
                    ["n", "", "", ""],
                )
            )
    if built:
        parts.append("<h2>Built</h2>")
        parts.append(
            f"<p>New timeline <code>{_e(built.get('new_timeline_name'))}</code>: {_e(built.get('appended'))} pieces placed, "
            f"{_e(built.get('markers_added'))} markers. Snapshot: <code>{_e(built.get('snapshot_path'))}</code>.</p>"
        )
    parts.append("<h2>Honesty notes</h2>" + _bullets([_e(a) for a in report["abstentions"]], ""))
    parts.append(
        f"<footer>{_e(SOURCE_NOTE)}. Run <code>{_e(run_id)}</code>, plan <code>{_e(result.get('plan_id') or '-')}</code>. "
        "Approve a build by passing that plan id to the build tool.</footer></main></body></html>"
    )
    return "".join(parts)


def _strip_offsets(segments: list[dict], edge: float):
    """``(segment, end of the previous bar in %)`` for kept ranges merged and in source order."""
    merged: list[dict] = []
    for s in sorted(segments, key=lambda s: s["start_s"]):
        if merged and s["start_s"] <= merged[-1]["end_s"] + 1e-6:
            merged[-1] = {**merged[-1], "end_s": max(merged[-1]["end_s"], s["end_s"])}
            merged[-1]["duration_s"] = merged[-1]["end_s"] - merged[-1]["start_s"]
        else:
            merged.append(dict(s))
    prev = 0.0
    for s in merged:
        yield s, prev
        prev = s["end_s"] * edge


def _bullets(items: list[str], empty: str) -> str:
    if not items:
        return f"<p>{_e(empty)}</p>" if empty else ""
    return '<ul class="issues">' + "".join(f"<li>{i}</li>" for i in items) + "</ul>"


# ---------------------------------------------------------------------------
# Plain chat
# ---------------------------------------------------------------------------


def render_review_markdown(
    result: dict, report: dict, digest: dict, run_id: str, max_rows: int = 30
) -> str:
    """The same review for a client with no artifacts: short enough to read in the chat."""
    plan = result["plan"]
    s = report["summary"]
    sec = report["sections"]
    lines = [f"## Cut review: {(plan or {}).get('name') or digest['timeline'].get('name')}"]
    if not plan or not plan["segments"]:
        lines.append("No usable plan.")
    else:
        lines.append(
            f"Keeps **{_dur(s['kept_s'])}** of {_dur(s['source_s'])} in **{s['segments']} pieces** "
            f"({s['lift_count']} cuts inside, {_dur(s['estimated_seconds_removed'])} lifted out, "
            f"head trim {_dur(s['head_trim_s'])}, tail trim {_dur(s['tail_trim_s'])}). Format: {plan['format']}."
        )
    errs = [i for i in result["issues"] if i["level"] == "error"]
    warns = [i for i in result["issues"] if i["level"] == "warning"]
    if errs:
        lines.append("\n**Blocked by:**")
        lines += [
            f"- {i['code']}"
            + (f" ({i['segment']})" if i.get("segment") else "")
            + f": {i['message']}"
            for i in errs
        ]
    if warns:
        lines.append("\n**Warnings:**")
        lines += [f"- {i['code']}: {i['message']}" for i in warns[:15]]
    if plan and plan["segments"]:
        lines.append("\n**Plays, in order:**")
        for seg in plan["segments"][:max_rows]:
            lines.append(
                f"- {seg['id']} {_t(seg['start_s'])}-{_t(seg['end_s'])} ({seg['duration_s']:.1f}s, {seg.get('speaker') or '?'}): {seg['text'] or seg['reason']}"
            )
        if len(plan["segments"]) > max_rows:
            lines.append(f"- ... {len(plan['segments']) - max_rows} more pieces")
        big = sorted(sec["what_changes"], key=lambda x: -x["seconds"])[:10]
        if big:
            lines.append("\n**Largest cuts:**")
            lines += [
                f"- {_t(x['start_s'])} {x['seconds']:.1f}s [{x['kind']}] {x['why']}" for x in big
            ]
    if sec["needs_a_human"]:
        lines.append("\n**Needs a human:**")
        lines += [f"- {x['what']}: {x['why']}" for x in sec["needs_a_human"][:10]]
    if sec["not_verified"]:
        lines.append("\n**Not verified:**")
        lines += [f"- {x['what']}: {x['why']}" for x in sec["not_verified"][:10]]
    lines.append(f"\n_{SOURCE_NOTE}. Run `{run_id}`, plan id `{result.get('plan_id') or '-'}`._")
    return "\n".join(lines)
