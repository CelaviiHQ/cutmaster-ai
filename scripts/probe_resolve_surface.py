#!/usr/bin/env python3
"""Read-only capture of the DaVinci Resolve scripting surface (L0-G-001, G-010).

Walks ``dir()`` of every reachable Resolve object, records version strings, the
upper-case constants (before and after the media pool and a timeline are
fetched, because some register lazily), and the ``hasattr`` / ``callable`` /
``in dir()`` truth table. Getters only: no call here writes to a project.

Outputs
  src/cutmaster_ai/ledger/surfaces/<build>.json   names only (Q3: no prose)
  .probe/<build>-<utc>.json                       full capture, git-ignored

Modes
  (default)         capture the surface of the running Resolve
  --python-matrix   try ``import DaVinciResolveScript`` + ``scriptapp`` from each
                    installed interpreter (3.11/3.12/3.13, arm64 and Rosetta x86_64)
  --diff FILE       after capturing, diff against FILE (default: the 21.2.1.doc list)
  --no-write        print the summary only
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _resolve_conn import _MAC_API as _API_DEFAULT  # noqa: E402
from _resolve_conn import PROBE_DIR, SCRATCH_PROJECT, SURFACES_DIR, connect, safe  # noqa: E402

CONST_PREFIXES = (
    "EXPORT_",
    "CACHE_",
    "KEYFRAME_MODE_",
    "COMPOSITE_",
    "RETIME_",
    "MOTION_EST_",
    "AUDIO_SYNC_",
    "SUBTITLE_",
    "AUTO_CAPTION_",
    "MARKER_",
    "MULTICAM_",
)


def names(obj) -> list[str]:
    return sorted(n for n in dir(obj) if not n.startswith("_"))


def not_callable(obj, ns: list[str]) -> list[str]:
    return [n for n in ns if not callable(getattr(obj, n, None))]


_README = Path(_API_DEFAULT) / "README.md"
_BASELINE = SURFACES_DIR / "21.0.0b.20.json"


def candidate_constants(resolve) -> list[str]:
    """Constants are not in dir(); names come from dir() (if any), the b.20 baseline and the
    installed README (read in place, never copied: Q3)."""
    found = {n for n in dir(resolve) if n.isupper() and not n.startswith("_")}
    if _BASELINE.exists():
        found |= set(json.loads(_BASELINE.read_text()).get("constants", {}))
    if _README.exists():
        text = _README.read_text(errors="ignore")
        found |= {
            n
            for n in re.findall(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b", text)
            if n.startswith(CONST_PREFIXES)
        }
    return sorted(found)


def constants(resolve) -> dict:
    out = {}
    for n in candidate_constants(resolve):
        if hasattr(resolve, n):
            v = getattr(resolve, n, None)
            if callable(v):
                continue
            out[n] = v if isinstance(v, int | float | str | bool) or v is None else repr(v)
    return out


def first_clip(folder, depth: int = 0):
    clips = folder.GetClipList() or []
    if clips:
        return clips[0]
    if depth < 6:
        for sub in folder.GetSubFolderList() or []:
            c = first_clip(sub, depth + 1)
            if c:
                return c
    return None


def truth_table(objs: dict) -> dict:
    """hasattr / callable(getattr) / in dir() for a real, a foreign and an invented name."""
    table = {}
    for cls, obj in objs.items():
        own = [n for n in dir(obj) if not n.startswith("_") and callable(getattr(obj, n, None))]
        foreign = next(
            (
                n
                for c, o in objs.items()
                if c != cls
                for n in dir(o)
                if not n.startswith("_") and n not in dir(obj)
            ),
            "GetMediaPool",
        )
        probes = {
            "real": own[0] if own else "n/a",
            "other_class": foreign,
            "invented": "CutmasterNoSuchMethod",
        }
        row = {}
        for label, n in probes.items():
            row[label] = {
                "name": n,
                "hasattr": hasattr(obj, n),
                "callable_getattr": callable(getattr(obj, n, None)),
                "in_dir": n in dir(obj),
            }
        table[cls] = row
    return table


def scratch_objects(resolve, project, objs: dict, cap: dict) -> list:
    """Reach the classes that need something to exist: a colour group (and its two graphs) and an
    ``Effect``. Only in ``CutMaster-v7-Test``; everything made here is removed at the end of
    :func:`capture` through the returned cleanup list.
    """
    cleanup: list = []
    pool = project.GetMediaPool()
    if "ColorGroup" not in objs:
        group = project.AddColorGroup("L0-G001")
        if group:
            objs["ColorGroup"] = group
            cleanup.append(lambda group=group: project.DeleteColorGroup(group))
    group = objs.get("ColorGroup")
    if group:
        for which in ("GetPreClipNodeGraph", "GetPostClipNodeGraph"):
            fn = getattr(group, which, None)
            g = fn() if callable(fn) else None
            cap["notes"][f"ColorGroup.{which}"] = (
                f"{type(g).__name__}: {len(names(g))} names" if g else repr(g)
            )
            if g and objs.get("Graph") is not None:
                cap["notes"][f"ColorGroup.{which}_names_equal_Graph"] = names(g) == names(
                    objs["Graph"]
                )
    red = next(
        (
            c
            for f in [pool.GetRootFolder(), *(pool.GetRootFolder().GetSubFolderList() or [])]
            for c in f.GetClipList() or []
            if c.GetName() == "red_24.mov"
        ),
        None,
    )
    if red and "Effect" not in objs:
        tl = pool.CreateTimelineFromClips("L0-G001-tmp", [{"mediaPoolItem": red}])
        if tl:
            cleanup.append(lambda tl=tl: pool.DeleteTimelines([tl]))
            project.SetCurrentTimeline(tl)
            item = (tl.GetItemListInTrack("video", 1) or [None])[0]
            listed = resolve.GetEffectsList() or []
            cap["notes"]["effects_listed"] = len(listed)
            for category in ("fusion", "ofx", "audio"):
                pick = next((e for e in listed if e.get("category") == category), None)
                if pick and item:
                    eff = item.AddEffect(category, pick["id"])
                    cap["notes"][f"AddEffect({category})"] = (
                        type(eff).__name__ if eff else repr(eff),
                        pick.get("name"),
                    )
                    if eff and "Effect" not in objs:
                        objs["Effect"] = eff
                        cleanup.append(lambda item=item, eff=eff: item.DeleteEffects([eff]))
                    break
    return cleanup


def capture(resolve) -> tuple[dict, dict]:
    """Return (full capture, objects walked)."""
    cap: dict = {"classes": {}, "not_callable": {}, "notes": {}}
    objs: dict = {}
    temp: list = []
    cap["constants_before_pool"] = constants(resolve)

    cap["version_list"] = safe(resolve.GetVersion)
    cap["version_string"] = safe(resolve.GetVersionString)
    cap["product"] = safe(resolve.GetProductName)
    cap["is_studio"] = safe(
        lambda: resolve.IsStudio() if callable(resolve.IsStudio) else resolve.IsStudio
    )
    cap["current_page"] = safe(resolve.GetCurrentPage)

    objs["Resolve"] = resolve
    pm = resolve.GetProjectManager()
    objs["ProjectManager"] = pm
    for fn in ("GetCurrentProjectLibrary", "GetCurrentDatabase"):
        if callable(getattr(pm, fn, None)):
            cap["project_library"] = {"via": fn, **safe(getattr(pm, fn))}
            break
    objs["MediaStorage"] = resolve.GetMediaStorage()

    project = pm.GetCurrentProject()
    cap["has_project"] = bool(project)
    if project:
        objs["Project"] = project
        gallery = project.GetGallery()
        if gallery:
            objs["Gallery"] = gallery
            albums = gallery.GetGalleryStillAlbums() or []
            if albums:
                objs["GalleryStillAlbum"] = albums[0]
        pool = project.GetMediaPool()
        objs["MediaPool"] = pool
        cap["constants_after_pool"] = constants(resolve)
        root = pool.GetRootFolder()
        objs["Folder"] = root
        clip = first_clip(root)
        if clip:
            objs["MediaPoolItem"] = clip
        tl = project.GetCurrentTimeline()
        if tl:
            objs["Timeline"] = tl
            g = tl.GetNodeGraph()
            if g:
                objs["Graph"] = g
                cap["notes"]["Graph_source"] = "Timeline.GetNodeGraph()"
            for track_type in ("video", "audio", "subtitle"):
                items = tl.GetItemListInTrack(track_type, 1) or []
                if items and track_type == "video":
                    objs["TimelineItem"] = items[0]
                    ig = items[0].GetNodeGraph()
                    if ig:
                        cap["notes"]["item_graph_names_equal_timeline_graph"] = (
                            "Graph" in objs and names(ig) == names(objs["Graph"])
                        )
            cap["constants_after_timeline"] = constants(resolve)
        groups = project.GetColorGroupsList() or []
        if groups:
            objs["ColorGroup"] = groups[0]
            for which in ("GetPreClipNodeGraph", "GetPostClipNodeGraph"):
                fn = getattr(groups[0], which, None)
                if callable(fn):
                    g = fn()
                    if g and "Graph" not in objs:
                        objs["Graph"] = g
        if project.GetName() == SCRATCH_PROJECT:
            temp = scratch_objects(resolve, project, objs, cap)
        effects = (
            safe(resolve.GetEffectsList)
            if callable(getattr(resolve, "GetEffectsList", None))
            else None
        )
        first = effects["value"][0] if effects and effects["ok"] and effects["value"] else None
        if first is not None and not isinstance(first, str | dict):
            objs["Effect"] = first
        else:
            cap["notes"]["Effect"] = (
                f"no Effect object reachable: GetEffectsList() returned {type(first).__name__ if first is not None else 'nothing'}"
            )
        # Photo classes: only if a photo album already exists; never created here.
        count = (
            safe(project.GetPhotoAlbumCount)
            if callable(getattr(project, "GetPhotoAlbumCount", None))
            else None
        )
        if count and count["ok"] and count["value"]:
            album = project.GetPhotoAlbumByIndex(1)
            if album:
                objs["PhotoAlbum"] = album
                items = album.GetPhotoList() or []
                if items:
                    objs["PhotoAlbumItem"] = items[0]

    for cls, obj in objs.items():
        ns = names(obj)
        cap["classes"][cls] = ns
        nc = not_callable(obj, ns)
        if nc:
            cap["not_callable"][cls] = nc
    cap["classes_missing"] = sorted(
        {
            "Resolve",
            "ProjectManager",
            "Project",
            "MediaStorage",
            "MediaPool",
            "Folder",
            "MediaPoolItem",
            "Timeline",
            "TimelineItem",
            "Graph",
            "ColorGroup",
            "Gallery",
            "GalleryStillAlbum",
            "Effect",
            "PhotoAlbum",
            "PhotoAlbumItem",
        }
        - set(objs)
    )
    cap["truth_table"] = truth_table(objs)
    for undo in reversed(temp):
        safe(undo)
    cap["fusion_dir_incomplete"] = (
        True  # Fusion Tool/Composition dir() omits real methods; not walked.
    )
    return cap, objs


def surface_file(cap: dict, scope: dict) -> dict:
    build = cap["version_string"].get("value") or "unknown"
    consts = {}
    for key in ("constants_before_pool", "constants_after_pool", "constants_after_timeline"):
        consts.update(cap.get(key, {}))
    absent = sorted(k for k, v in consts.items() if v is None)  # named by a doc, getattr gave None
    consts = {k: v for k, v in consts.items() if v is not None}
    return {
        "schema": 1,
        "build": build,
        "source": "live",
        "evidence": f"LIVE {build}",
        "captured_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "version_list": cap["version_list"].get("value"),
        "not_callable": cap["not_callable"],
        "classes_not_reached": cap["classes_missing"],
        "classes": cap["classes"],
        "constants": dict(sorted(consts.items())),
        "constants_absent": absent,
        "scope": scope,
    }


def out_of_scope(classes: dict) -> dict:
    """Ruling 14: the Photo page is out of v7 scope."""
    cls = [c for c in ("PhotoAlbum", "PhotoAlbumItem")]
    methods = sorted(
        f"{c}.{n}" for c, ns in classes.items() if c not in cls for n in ns if "Photo" in n
    )
    return {"out_of_scope_classes": cls, "out_of_scope_methods": methods}


def diff_against(cap: dict, ref_path: Path) -> dict:
    ref = json.loads(ref_path.read_text())
    ref_classes = ref["classes"]
    rows = {}
    for cls in sorted(set(ref_classes) | set(cap["classes"])):
        if cls not in cap["classes"]:
            rows[cls] = {"note": "class not reached live"}
            continue
        live, doc = set(cap["classes"][cls]), set(ref_classes.get(cls, []))
        rows[cls] = {"live_only": sorted(live - doc), "stub_only": sorted(doc - live)}
    return rows


def python_matrix() -> dict:
    code = (
        "import os,sys,platform\n"
        "api=os.environ.get('RESOLVE_SCRIPT_API','/Library/Application Support/Blackmagic Design/DaVinci Resolve/Developer/Scripting')\n"
        "sys.path.append(api+'/Modules')\n"
        "os.environ.setdefault('RESOLVE_SCRIPT_LIB','/Applications/DaVinci Resolve/DaVinci Resolve.app/Contents/Libraries/Fusion/fusionscript.so')\n"
        "import DaVinciResolveScript as d\n"
        "r=d.scriptapp('Resolve')\n"
        "print(platform.machine(), r.GetVersionString() if r else 'scriptapp returned None')\n"
    )
    cands = []
    for v in ("3.11", "3.12", "3.13", "3.14"):
        p = shutil.which(f"python{v}")
        if p:
            cands.append((f"python{v} (native)", [p]))
            if shutil.which("arch"):
                cands.append((f"python{v} (arch -x86_64)", ["arch", "-x86_64", p]))
    uv = shutil.which("uv")
    if uv:
        listed = subprocess.run(
            [uv, "python", "list", "--only-installed", "--output-format", "json"],
            capture_output=True,
            text=True,
        )
        try:
            for e in json.loads(listed.stdout or "[]"):
                if e.get("path"):
                    cands.append(
                        (f"uv {e.get('version')} {e.get('arch') or ''}".strip(), [e["path"]])
                    )
        except json.JSONDecodeError:
            pass
    seen, rows = set(), []
    for label, cmd in cands:
        key = tuple(cmd)
        if key in seen:
            continue
        seen.add(key)
        try:
            res = subprocess.run(
                [*cmd, "-I", "-c", code], capture_output=True, text=True, timeout=60
            )
            ok = res.returncode == 0
            rows.append(
                {
                    "interpreter": label,
                    "cmd": cmd,
                    "pass": ok,
                    "output": (res.stdout if ok else res.stderr).strip()[-400:],
                }
            )
        except subprocess.TimeoutExpired:
            rows.append(
                {"interpreter": label, "cmd": cmd, "pass": False, "output": "timeout after 60 s"}
            )
    return {"matrix": rows}


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--python-matrix", action="store_true")
    ap.add_argument("--diff", type=Path, default=SURFACES_DIR / "21.2.1.doc.json")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()

    if args.python_matrix:
        print(json.dumps(python_matrix(), indent=2))
        return 0

    from cutmaster_ai.resolve_gate import hold

    with hold("probe:G-001", timeout=900, deadline=300):
        resolve = connect()
        project = resolve.GetProjectManager().GetCurrentProject()
        start_tl = project.GetCurrentTimeline() if project else None
        try:
            cap, _ = capture(resolve)
        finally:
            if start_tl:
                safe(project.SetCurrentTimeline, start_tl)
    scope = out_of_scope(cap["classes"])
    surface = surface_file(cap, scope)
    summary = {
        "build": surface["build"],
        "classes": {c: len(n) for c, n in cap["classes"].items()},
        "classes_not_reached": cap["classes_missing"],
        "constants": len(surface["constants"]),
        "truth_table_invented": {c: r["invented"] for c, r in cap["truth_table"].items()},
    }
    if args.diff.exists():
        cap["diff_vs_" + args.diff.name] = diff_against(cap, args.diff)
        summary["diff"] = {
            c: {k: len(v) for k, v in r.items() if isinstance(v, list)}
            for c, r in cap["diff_vs_" + args.diff.name].items()
        }
    if not args.no_write:
        SURFACES_DIR.mkdir(parents=True, exist_ok=True)
        PROBE_DIR.mkdir(exist_ok=True)
        (SURFACES_DIR / f"{surface['build']}.json").write_text(json.dumps(surface, indent=1) + "\n")
        stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
        (PROBE_DIR / f"{surface['build']}-{stamp}.json").write_text(
            json.dumps(cap, indent=1, default=repr) + "\n"
        )
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
