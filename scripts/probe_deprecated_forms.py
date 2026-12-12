#!/usr/bin/env python3
"""Are the deprecated calling conventions still callable on this build? (L0-G-013)

Per form records: callable, return value, same as the canonical form, raises,
and what a refusal looks like (False versus None).

  default       reads only, on whatever project is open (getters, nothing is written)
  --writes      also the write forms; refuses unless ``CutMaster-v7-Test`` is the open project

Index-based render forms and ``SetCurrentDatabase`` / ``SetCurrentProjectLibrary``
(which close the open project) are checked for callability only, never invoked.
Result: ``.probe/deprecated_forms-<build>.json`` (``--commit`` copies it to
``src/cutmaster_ai/ledger/data/deprecated_forms.json`` for F-048).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _resolve_conn import DATA_DIR, PROBE_DIR, connect, lane_session, safe  # noqa: E402


def row(form: str, canonical: str, call, expected=None) -> dict:
    r = safe(call)
    out = {"form": form, "canonical": canonical, "callable": True, **r}
    if r["ok"]:
        out["type"] = type(r["value"]).__name__
        if expected is not None:
            out["same_as_canonical"] = r["value"] == expected
        if r["value"] is False or r["value"] is None or r["value"] == "" or r["value"] in ({}, []):
            out["refusal_shape"] = repr(r["value"])
    return out


def has(obj, name) -> bool:
    return callable(getattr(obj, name, None))


def reads(resolve) -> list[dict]:
    rows = []
    pm = resolve.GetProjectManager()
    project = pm.GetCurrentProject()
    if not project:
        return [{"form": "(no project open)", "ok": False}]
    s = project.GetSettings()
    key = "timelineFrameRate" if "timelineFrameRate" in s else next(iter(s))
    rows.append(
        row(
            f"Project.GetSetting({key!r})",
            f"GetSettings()[{key!r}]",
            lambda: project.GetSetting(key),
            s.get(key),
        )
    )
    tl = project.GetCurrentTimeline()
    if tl:
        ts = tl.GetSettings()
        tkey = next(iter(ts))
        rows.append(
            row(
                f"Timeline.GetSetting({tkey!r})",
                f"Timeline.GetSettings()[{tkey!r}]",
                lambda: tl.GetSetting(tkey),
                ts.get(tkey),
            )
        )
        items = tl.GetItemListInTrack("video", 1) or []
        if items:
            props = items[0].GetProperties()
            pkey = next(iter(props))
            rows.append(
                row(
                    f"TimelineItem.GetProperty({pkey!r})",
                    f"GetProperties()[{pkey!r}]",
                    lambda: items[0].GetProperty(pkey),
                    props.get(pkey),
                )
            )
    pool = project.GetMediaPool()

    def first_clip(f, d=0):
        c = f.GetClipList() or []
        if c:
            return c[0]
        for sub in (f.GetSubFolderList() or []) if d < 5 else []:
            r = first_clip(sub, d + 1)
            if r:
                return r

    clip = first_clip(pool.GetRootFolder())
    if clip:
        allp = clip.GetClipProperty()
        rows.append(
            row(
                "MediaPoolItem.GetClipProperty('Clip Name')",
                "GetClipProperty()['Clip Name']",
                lambda: clip.GetClipProperty("Clip Name"),
                allp.get("Clip Name"),
            )
        )
        rows.append(
            row(
                "GetClipProperty(None, {'skipEmpty': True})",
                "GetClipProperty()",
                lambda: clip.GetClipProperty(None, {"skipEmpty": True}),
            )
        )
        md = clip.GetMetadata()
        mkey = next(iter(md), "Comments")
        rows.append(
            row(
                f"MediaPoolItem.GetMetadata({mkey!r})",
                f"GetMetadata()[{mkey!r}]",
                lambda: clip.GetMetadata(mkey),
                md.get(mkey),
            )
        )
    # Database vs project-library names
    if has(pm, "GetCurrentProjectLibrary") and has(pm, "GetCurrentDatabase"):
        new, old = pm.GetCurrentProjectLibrary(), pm.GetCurrentDatabase()
        rows.append(
            {
                "form": "ProjectManager.GetCurrentDatabase()",
                "canonical": "GetCurrentProjectLibrary()",
                "callable": True,
                "ok": True,
                "value": old,
                "canonical_value": new,
                "key_rename": {"DbType": "ProjectLibraryType", "DbName": "ProjectLibraryName"},
                "same_values_modulo_key_rename": (
                    {
                        "DbType": new.get("ProjectLibraryType"),
                        "DbName": new.get("ProjectLibraryName"),
                    }
                    == old
                    if isinstance(old, dict) and isinstance(new, dict)
                    else None
                ),
            }
        )
    if has(pm, "GetDatabaseList") and has(pm, "GetProjectLibraryList"):
        rows.append(
            {
                "form": "ProjectManager.GetDatabaseList()",
                "canonical": "GetProjectLibraryList()",
                "callable": True,
                "ok": True,
                "value": pm.GetDatabaseList(),
                "canonical_value": pm.GetProjectLibraryList(),
            }
        )
    for label, owner, name in [
        ("ProjectManager", pm, "SetCurrentDatabase"),
        ("ProjectManager", pm, "SetCurrentProjectLibrary"),
        ("Project", project, "StartRendering"),
        ("Project", project, "DeleteRenderJobByIndex"),
        ("Project", project, "GetRenderJobStatus"),
    ]:
        rows.append(
            {
                "form": f"{label}.{name}",
                "callable": has(owner, name),
                "invoked": False,
                "note": "callability only (closes the project, or index form against a real job)",
            }
        )
    return rows


def _same(a, b) -> bool:
    try:
        return str(a) == str(b) or bool(a == b)
    except Exception:  # noqa: BLE001
        return False


def wrow(form: str, canonical: str, call, readback=None, expected=None) -> dict:
    """Like :func:`row`, plus the value read back afterwards (the write may not have taken)."""
    r = row(form, canonical, call)
    if "value" in r and not isinstance(r["value"], str | int | float | bool | type(None)):
        r["value"] = f"<{type(r['value']).__name__}>"
    if readback is not None:
        got = safe(readback)
        r["readback"] = got.get("value", got.get("error"))
        if expected is not None:
            r["took_effect"] = _same(r["readback"], expected)
    return r


def writes(resolve, project, pool) -> list[dict]:
    """Every write form, in the caller's gate session, on probe-owned objects only."""
    from _resolve_conn import delete_timelines_named, find_clip, timelines_by_name

    rows: list[dict] = []
    fx = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "scratch"
    red = find_clip(pool, "Footage", "red_24.mov")
    blue = find_clip(pool, "Footage", "blue_24.mov")
    if not (red and blue):
        return [
            {"form": "(scratch project has no fixtures: run make_scratch_project.py)", "ok": False}
        ]
    root = pool.GetRootFolder()
    bin_ = next((f for f in root.GetSubFolderList() or [] if f.GetName() == "L0-G013"), None) or (
        pool.AddSubFolder(root, "L0-G013")
    )

    # Project settings: a string and an int, canonical dict, and the 4-argument super scale form
    # superScale is an int and refuses a string (measured), so restore it in its own type
    orig = project.GetSettings().get("superScale")
    try:
        rows.append(
            wrow(
                "SetSetting('superScale', str)",
                "SetSettings({'superScale': str})",
                lambda: project.SetSetting("superScale", "2"),
                lambda: project.GetSetting("superScale"),
                "2",
            )
        )
        rows.append(
            wrow(
                "SetSetting('superScale', int)",
                "SetSettings({'superScale': int})",
                lambda: project.SetSetting("superScale", 3),
                lambda: project.GetSetting("superScale"),
                "3",
            )
        )
        rows.append(
            wrow(
                "SetSettings({'superScale': '2'})",
                "canonical",
                lambda: project.SetSettings({"superScale": "2"}),
                lambda: project.GetSettings().get("superScale"),
                "2",
            )
        )
        rows.append(
            wrow(
                "SetSettings({'superScale': 3}) (int value in the dict)",
                "canonical (str)",
                lambda: project.SetSettings({"superScale": 3}),
                lambda: project.GetSettings().get("superScale"),
                "3",
            )
        )
        rows.append(
            wrow(
                "SetSetting('superScale', 2, 0.5, 0.5)",
                "(README: not deprecated)",
                lambda: project.SetSetting("superScale", 2, 0.5, 0.5),
                lambda: (
                    project.GetSetting("superScale"),
                    project.GetSetting("superScaleSharpness"),
                ),
            )
        )
    finally:
        project.SetSettings({"superScale": orig})

    # Clip metadata (restored after)
    md0 = red.GetMetadata("Comments") if red else ""
    for label, call, canon in [
        (
            "SetMetadata('Comments', v)",
            lambda: red.SetMetadata("Comments", "g013-a"),
            "SetMetadata({'Comments': v})",
        ),
        (
            "SetMetadata({'Comments': v})",
            lambda: red.SetMetadata({"Comments": "g013-b"}),
            "canonical",
        ),
    ]:
        rows.append(
            wrow(
                label,
                canon,
                call,
                lambda: red.GetMetadata().get("Comments"),
                "g013-a" if "'Comments', v" in label else "g013-b",
            )
        )
    red.SetMetadata({"Comments": md0 or ""})
    for label, call, canon, exp in [
        (
            "SetThirdPartyMetadata('k', v)",
            lambda: red.SetThirdPartyMetadata("g013", "v1"),
            "SetThirdPartyMetadata({'k': v})",
            "v1",
        ),
        (
            "SetThirdPartyMetadata({'k': v})",
            lambda: red.SetThirdPartyMetadata({"g013": "v2"}),
            "canonical",
            "v2",
        ),
    ]:
        rows.append(
            wrow(label, canon, call, lambda: (red.GetThirdPartyMetadata() or {}).get("g013"), exp)
        )

    # Timelines (probe-owned)
    delete_timelines_named(project, pool, "L0-G013")
    tl = pool.CreateTimelineFromClips("L0-G013-main", [{"mediaPoolItem": blue}])
    rows.append(
        {
            "form": "CreateTimelineFromClips(name, [{'mediaPoolItem': c}])",
            "canonical": "canonical",
            "callable": True,
            "ok": bool(tl),
            "value": "<Timeline>" if tl else repr(tl),
        }
    )
    project.SetCurrentTimeline(tl)
    rows.append(
        {
            "form": "(current timeline after CreateTimelineFromClips)",
            "ok": True,
            "value": project.GetCurrentTimeline().GetName(),
        }
    )
    base = len(tl.GetItemListInTrack("video", 1) or [])
    for label, call, canon in [
        (
            "AppendToTimeline([clip])",
            lambda: pool.AppendToTimeline([red]),
            "AppendToTimeline([{'mediaPoolItem': c}])",
        ),
        (
            "AppendToTimeline(clip, clip) variadic",
            lambda: pool.AppendToTimeline(red, red),
            "list of dicts",
        ),
        ("AppendToTimeline(clip) bare", lambda: pool.AppendToTimeline(red), "list of dicts"),
        (
            "AppendToTimeline([{'mediaPoolItem': c}])",
            lambda: pool.AppendToTimeline([{"mediaPoolItem": red}]),
            "canonical",
        ),
    ]:
        n0 = len(tl.GetItemListInTrack("video", 1) or [])
        r = wrow(label, canon, call)
        if isinstance(r.get("value"), list):
            r["value"] = f"{len(r['value'])} item(s)"
        r["items_added"] = len(tl.GetItemListInTrack("video", 1) or []) - n0
        rows.append(r)
    rows.append({"form": "(items before the Append forms)", "ok": True, "value": base})
    for label, arg in [
        ("CreateTimelineFromClips(name, [clip])", [red]),
        ("CreateTimelineFromClips(name, [{'mediaPoolItem': c}])", [{"mediaPoolItem": red}]),
    ]:
        name = f"L0-G013-c{len(rows)}"
        r = wrow(label, "dict list", lambda a=arg, n=name: pool.CreateTimelineFromClips(n, a))
        made = timelines_by_name(project).get(name)
        r["timeline_exists_after"] = bool(made)
        r["items_in_it"] = len(made.GetItemListInTrack("video", 1) or []) if made else None
        rows.append(r)

    # TimelineItem properties
    item = (tl.GetItemListInTrack("video", 1) or [None])[0]
    if item:
        pan0 = item.GetProperty("Pan")
        rows.append(
            wrow(
                "SetProperty('Pan', 7.0)",
                "SetProperties({'Pan': 7.0})",
                lambda: item.SetProperty("Pan", 7.0),
                lambda: item.GetProperty("Pan"),
                7.0,
            )
        )
        rows.append(
            wrow(
                "SetProperty({'Pan': 5.0})",
                "SetProperties({'Pan': 5.0})",
                lambda: item.SetProperty({"Pan": 5.0}),
                lambda: item.GetProperties().get("Pan"),
                5.0,
            )
        )
        rows.append(
            wrow(
                "SetProperties({'Pan': 3.0})",
                "canonical",
                lambda: item.SetProperties({"Pan": 3.0}),
                lambda: item.GetProperties().get("Pan"),
                3.0,
            )
        )
        rows.append(
            wrow(
                "SetProperties({'Pan': 2.0, 'Tilt': 4.0}) (two keys)",
                "canonical",
                lambda: item.SetProperties({"Pan": 2.0, "Tilt": 4.0}),
                lambda: (item.GetProperty("Pan"), item.GetProperty("Tilt")),
                (2.0, 4.0),
            )
        )
        item.SetProperties({"Pan": pan0 or 0.0, "Tilt": 0.0})

    # Imports into the probe bin
    pool.SetCurrentFolder(bin_)
    path = str(fx / "film_23976.mov")
    path2 = str(fx / "vfr.mov")
    ms = resolve.GetMediaStorage()
    for label, call in [
        ("ImportMedia([{'FilePath': p}])", lambda: pool.ImportMedia([{"FilePath": path}])),
        ("ImportMedia([p])", lambda: pool.ImportMedia([path])),
        ("ImportMedia([p]) second time, same file", lambda: pool.ImportMedia([path])),
        (
            "AddItemListToMediaPool([{'media': p}])",
            lambda: ms.AddItemListToMediaPool([{"media": path2}]),
        ),
        ("AddItemListToMediaPool([p])", lambda: ms.AddItemListToMediaPool([path2])),
    ]:
        n0 = len(bin_.GetClipList() or [])
        r = wrow(label, "see label", call)
        if isinstance(r.get("value"), list):
            r["value"] = f"{len(r['value'])} item(s)"
        r["clips_added_to_bin"] = len(bin_.GetClipList() or []) - n0
        rows.append(r)

    # cleanup
    delete_timelines_named(project, pool, "L0-G013")
    pool.SetCurrentFolder(root)
    clips = bin_.GetClipList() or []
    if clips:
        pool.DeleteClips(clips)
    pool.DeleteFolders([bin_])
    red.SetThirdPartyMetadata({"g013": ""})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--writes", action="store_true")
    ap.add_argument("--commit", action="store_true")
    args = ap.parse_args()
    if args.writes:
        with lane_session("G-013") as (resolve, project, pool):
            out = {"build": resolve.GetVersionString(), "reads": reads(resolve)}
            out["writes"] = writes(resolve, project, pool)
    else:
        resolve = connect()
        out = {"build": resolve.GetVersionString(), "reads": reads(resolve)}
        out["writes"] = "pending: run with --writes in CutMaster-v7-Test (G-006)"
    text = json.dumps(out, indent=1, default=repr) + "\n"
    PROBE_DIR.mkdir(exist_ok=True)
    (PROBE_DIR / f"deprecated_forms-{out['build']}.json").write_text(text)
    if args.commit and args.writes:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        (DATA_DIR / "deprecated_forms.json").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
