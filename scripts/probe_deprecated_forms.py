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
from _resolve_conn import DATA_DIR, PROBE_DIR, connect, open_scratch, safe  # noqa: E402


def row(form: str, canonical: str, call, expected=None) -> dict:
    r = safe(call)
    out = {"form": form, "canonical": canonical, "callable": True, **r}
    if r["ok"]:
        out["type"] = type(r["value"]).__name__
        if expected is not None:
            out["same_as_canonical"] = r["value"] == expected
        if r["value"] in (False, None, "", {}, []):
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


def writes(resolve) -> list[dict]:
    project = open_scratch(resolve)
    rows = []
    pool = project.GetMediaPool()
    folder = pool.GetRootFolder()
    clips = folder.GetClipList() or []
    for sub in folder.GetSubFolderList() or []:
        if sub.GetName() == "Footage":
            clips = sub.GetClipList() or []
    if not clips:
        return [
            {"form": "(scratch project has no clips: run make_scratch_project.py)", "ok": False}
        ]
    clip = clips[0]
    orig = project.GetSetting("superScale")
    try:
        rows.append(
            row(
                "SetSetting('superScale', str)",
                "SetSettings({'superScale': str})",
                lambda: project.SetSetting("superScale", str(orig)),
            )
        )
        rows.append(
            row(
                "SetSetting('superScale', int)",
                "SetSettings({'superScale': int})",
                lambda: project.SetSetting("superScale", int(orig or 1)),
            )
        )
        rows.append(
            row(
                "SetSetting('superScale', 2, 0.5, 0.5)",
                "(README: not deprecated)",
                lambda: project.SetSetting("superScale", 2, 0.5, 0.5),
            )
        )
        rows.append(
            row(
                "SetSettings({'superScale': orig})",
                "canonical",
                lambda: project.SetSettings({"superScale": orig}),
            )
        )
    finally:
        project.SetSetting("superScale", orig)
    rows.append(
        row(
            "MediaPoolItem.SetMetadata('Comments', v)",
            "SetMetadata({'Comments': v})",
            lambda: clip.SetMetadata("Comments", "g013"),
        )
    )
    rows.append(
        row(
            "MediaPoolItem.SetMetadata({'Comments': v})",
            "canonical",
            lambda: clip.SetMetadata({"Comments": "g013"}),
        )
    )
    rows.append(
        row(
            "SetThirdPartyMetadata('k', v)",
            "SetThirdPartyMetadata({'k': v})",
            lambda: clip.SetThirdPartyMetadata("g013", "v"),
        )
    )
    rows.append(
        row(
            "SetThirdPartyMetadata({'k': v})",
            "canonical",
            lambda: clip.SetThirdPartyMetadata({"g013": "v"}),
        )
    )
    tl = project.GetCurrentTimeline()
    if tl:
        before = len(tl.GetItemListInTrack("video", 1) or [])
        rows.append(
            row(
                "AppendToTimeline([clip])",
                "AppendToTimeline([{'mediaPoolItem': clip}])",
                lambda: pool.AppendToTimeline([clip]),
            )
        )
        rows.append(
            row(
                "AppendToTimeline(clip, clip) variadic",
                "list of dicts",
                lambda: pool.AppendToTimeline(clip, clip),
            )
        )
        rows.append(
            row(
                "AppendToTimeline([{'mediaPoolItem': clip}])",
                "canonical",
                lambda: pool.AppendToTimeline([{"mediaPoolItem": clip}]),
            )
        )
        rows.append(
            {
                "form": "(items appended by the three calls above)",
                "ok": True,
                "value": len(tl.GetItemListInTrack("video", 1) or []) - before,
                "note": "scratch timeline is disposable; expected 3 if all forms worked",
            }
        )
        created = []
        for label, arg in [
            ("CreateTimelineFromClips(name, [clip])", [clip]),
            ("CreateTimelineFromClips(name, [{'mediaPoolItem': clip}])", [{"mediaPoolItem": clip}]),
        ]:
            tl_name = f"g013-{len(created)}"
            r = row(label, "dict list", lambda a=arg, n=tl_name: pool.CreateTimelineFromClips(n, a))
            if r["ok"] and r["value"]:
                created.append(r["value"])
                r["value"] = "<Timeline>"
            rows.append(r)
        project.SetCurrentTimeline(tl)
        if created:
            pool.DeleteTimelines(created)
    fixtures = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "scratch"
    path = str(fixtures / "blue_24.mov")
    imported = []
    for label, arg in [
        ("ImportMedia([path])", [path]),
        ("ImportMedia([{'FilePath': p}])", [{"FilePath": path}]),
    ]:
        r = row(label, "dict list", lambda a=arg: pool.ImportMedia(a))
        if r["ok"] and isinstance(r["value"], list):
            imported += r["value"]
            r["value"] = f"{len(r['value'])} item(s)"
        rows.append(r)
    ms = resolve.GetMediaStorage()
    for label, arg in [
        ("AddItemListToMediaPool([path])", [path]),
        ("AddItemListToMediaPool([{'media': p}])", [{"media": path}]),
    ]:
        r = row(label, "dict list", lambda a=arg: ms.AddItemListToMediaPool(a))
        if r["ok"] and isinstance(r["value"], list):
            imported += r["value"]
            r["value"] = f"{len(r['value'])} item(s)"
        rows.append(r)
    if imported:
        pool.DeleteClips(imported)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--writes", action="store_true")
    ap.add_argument("--commit", action="store_true")
    args = ap.parse_args()
    resolve = connect()
    out = {"build": resolve.GetVersionString(), "reads": reads(resolve)}
    if args.writes:
        out["writes"] = writes(resolve)
    else:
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
