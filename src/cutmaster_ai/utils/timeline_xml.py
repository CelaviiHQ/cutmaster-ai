"""Inspect and repair FCP7 (xmeml) and FCPXML timelines before Resolve imports them (L3-W-004).

``MediaPool.ImportTimelineFromFile`` bails out of a whole import, returns ``None`` and
leaves nothing behind, for an XML that Resolve's own "Load XML" dialog would accept:

* a clip item whose media file is not on disk (the dialog makes an offline placeholder);
* an xmeml clip item that is a generator (a ``<file>`` with no ``<pathurl>``, or no
  ``<file>`` at all: bars, counting leaders, solids);
* an xmeml ``<file>`` that carries an ``<audio><channelcount>`` block aborted the import on
  19.1.3.7.  Not on 21.2.1.7 (measured: Resolve's own exports with such blocks imported with
  source clips off, and a copy with the blocks removed failed and succeeded exactly where the
  original did), so it is reported as an ``advisory``, not ``blocking``.

Resolve also takes the timeline name from inside the file (``<sequence><name>`` in xmeml,
``<project name>`` in FCPXML) and ignores the ``timelineName`` option for it, so
:func:`sanitize_timeline_xml` writes the requested name into the copy.

Everything here is stdlib and touches no Resolve object: :func:`analyze_timeline_xml`
reads a file and reports; :func:`sanitize_timeline_xml` writes a *copy* with only the
offending items removed (the original is never changed).  An xmeml item carries explicit
``<start>`` and ``<end>``, so removing one leaves a gap in the right place.  An FCPXML
spine is sequential, so a removed spine item is replaced by a ``<gap>`` of the same
duration; connected items are simply removed.

Approach after upstream ``samuelgursky/davinci-resolve-mcp`` v5.14.48
(``src/utils/timeline_xml.py``, MIT): reimplemented, with nested-sequence items kept and
FCPXML added.  The Premiere relink machinery is not carried over.
"""

from __future__ import annotations

import os
import re
import urllib.parse
import xml.etree.ElementTree as ET
from typing import Any

__all__ = [
    "analyze_timeline_xml",
    "bundle_xml_path",
    "media_exists",
    "pathurl_to_disk",
    "sanitize_timeline_xml",
]

_WINDOWS = os.name == "nt"
_DRIVE_AFTER_SLASH = re.compile(r"^/[A-Za-z]:(?:[/\\]|$)")
FORMATS = ("xmeml", "fcpxml")


class TimelineXMLError(ValueError):
    """The file is not a timeline this module can read (message says why)."""


def pathurl_to_disk(pathurl: str | None) -> str | None:
    """A ``file://`` URL (xmeml ``<pathurl>``, FCPXML ``src``) as a local path."""
    if not pathurl or not pathurl.strip():
        return None
    p = pathurl.strip()
    for prefix in ("file://localhost", "file://"):
        if p.startswith(prefix):
            p = p[len(prefix) :]
            break
    p = urllib.parse.unquote(p)
    if _WINDOWS and _DRIVE_AFTER_SLASH.match(p):
        p = p[1:]  # "/C:/dir/clip.mov" -> "C:/dir/clip.mov"
    return p or None


def media_exists(pathurl: str | None) -> bool:
    disk = pathurl_to_disk(pathurl)
    return bool(disk) and os.path.exists(disk)


def bundle_xml_path(path: str) -> str:
    """``Info.fcpxml`` for an FCPXML bundle directory, ``path`` itself for a file."""
    if os.path.isdir(path):
        inner = os.path.join(path, "Info.fcpxml")
        if not os.path.isfile(inner):
            raise TimelineXMLError(f"{path!r} is a directory without an Info.fcpxml inside it")
        return inner
    return path


def _parse(path: str) -> tuple[ET.ElementTree, ET.Element, str]:
    real = bundle_xml_path(path)
    try:
        with open(real, encoding="utf-8-sig") as fh:
            root = ET.fromstring(fh.read())
    except ET.ParseError as exc:
        raise TimelineXMLError(f"{real!r} is not well-formed XML: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise TimelineXMLError(f"{real!r} is not UTF-8 text: {exc}") from exc
    tag = root.tag
    if tag == "xmeml":
        if root.find("sequence") is None:
            raise TimelineXMLError("no <sequence> element found; not an FCP7 xmeml timeline")
    elif tag != "fcpxml":
        raise TimelineXMLError(f"root element <{tag}> is neither <xmeml> nor <fcpxml>")
    return ET.ElementTree(root), root, tag


# ---------------------------------------------------------------------------
# xmeml
# ---------------------------------------------------------------------------


def _file_map(seq: ET.Element) -> dict[str, str]:
    """``file id`` -> ``pathurl`` from the full ``<file>`` definitions.

    A file is defined in full on first use and referenced by id after that
    (``<file id="file-37"/>``), so a reference-only clip item gets its path here.
    """
    out: dict[str, str] = {}
    for f in seq.iter("file"):
        fid = f.get("id")
        if fid and len(list(f)) and f.find("pathurl") is not None:
            out.setdefault(fid, f.findtext("pathurl") or "")
    return out


def _clip_pathurl(clipitem: ET.Element, files: dict[str, str]) -> str | None:
    fref = clipitem.find("file")
    if fref is None:
        return None
    inline = fref.findtext("pathurl")
    if inline:
        return inline
    fid = fref.get("id")
    return files.get(fid) or None if fid else None


def _xmeml_clipitems(seq: ET.Element):
    """``(track_element, clipitem, track_type)`` over every video and audio track."""
    for media in seq.findall("media"):
        for av in list(media):
            if av.tag not in ("video", "audio"):
                continue
            for track in av.findall("track"):
                for ci in list(track.findall("clipitem")):
                    yield track, ci, av.tag


def _channelcount_files(seq: ET.Element) -> list[dict[str, str]]:
    found = []
    for f in seq.iter("file"):
        for audio in f.iter("audio"):
            if audio.find("channelcount") is not None:
                found.append(
                    {
                        "file": f.findtext("name") or f.get("id") or "(unnamed)",
                        "path": pathurl_to_disk(f.findtext("pathurl")) or "",
                    }
                )
                break
    return found


def _classify_xmeml(seq: ET.Element) -> dict[str, Any]:
    files = _file_map(seq)
    kept_paths: list[str] = []
    missing: list[dict[str, str]] = []
    generators: list[dict[str, str]] = []
    offenders: list[tuple[ET.Element, ET.Element]] = []
    total = nested = 0
    for track, ci, track_type in _xmeml_clipitems(seq):
        total += 1
        name = ci.findtext("name") or "(unnamed)"
        if ci.find("sequence") is not None and ci.find("file") is None:
            nested += 1  # a nested sequence is not a generator; it is left alone
            continue
        if ci.find("file") is None:
            generators.append({"name": name, "track_type": track_type, "reason": "no-file"})
            offenders.append((track, ci))
            continue
        pathurl = _clip_pathurl(ci, files)
        if pathurl is None:
            generators.append({"name": name, "track_type": track_type, "reason": "no-pathurl"})
            offenders.append((track, ci))
        elif not media_exists(pathurl):
            missing.append(
                {"name": name, "track_type": track_type, "path": pathurl_to_disk(pathurl) or ""}
            )
            offenders.append((track, ci))
        else:
            disk = pathurl_to_disk(pathurl)
            if disk:
                kept_paths.append(os.path.normpath(disk))
    blocking = []
    advisories = []
    chans = _channelcount_files(seq)
    if chans:
        advisories.append(
            {
                "code": "AUDIO_CHANNELCOUNT",
                "message": (
                    f"{len(chans)} <file> element(s) carry an <audio><channelcount> block; "
                    "this aborted the scripting import on 19.1.3.7 but did not on 21.2.1.7"
                ),
                "items": chans,
            }
        )
    return {
        "name": seq.findtext("name"),
        "total": total,
        "nested_sequences": nested,
        "kept_paths": kept_paths,
        "missing": missing,
        "generators": generators,
        "offenders": offenders,
        "blocking": blocking,
        "advisories": advisories,
    }


# ---------------------------------------------------------------------------
# FCPXML
# ---------------------------------------------------------------------------


def _asset_src(asset: ET.Element) -> str | None:
    src = asset.get("src")
    if src:
        return src
    for rep in asset.findall("media-rep"):
        if rep.get("src"):
            return rep.get("src")
    return None


def _parent_map(root: ET.Element) -> dict[ET.Element, ET.Element]:
    return {child: parent for parent in root.iter() for child in parent}


def _classify_fcpxml(root: ET.Element) -> dict[str, Any]:
    assets = {a.get("id"): a for a in root.iter("asset") if a.get("id")}
    parents = _parent_map(root)
    kept_paths: list[str] = []
    missing: list[dict[str, str]] = []
    offenders: list[tuple[ET.Element, ET.Element]] = []
    total = 0
    candidates: list[tuple[ET.Element, str]] = []
    for ac in root.iter("asset-clip"):
        candidates.append((ac, ac.get("ref") or ""))
    for clip in root.iter("clip"):
        for media in list(clip.iter("video")) + list(clip.iter("audio")):
            ref = media.get("ref") or ""
            if ref in assets:
                candidates.append((clip, ref))
                break
    for el, ref in candidates:
        asset = assets.get(ref)
        if asset is None:
            continue  # a generator or effect reference: not analysed
        total += 1
        src = _asset_src(asset)
        name = el.get("name") or asset.get("name") or "(unnamed)"
        if src is None or not media_exists(src):
            missing.append(
                {"name": name, "track_type": "video", "path": pathurl_to_disk(src) or ""}
            )
            offenders.append((parents.get(el, root), el))
        else:
            disk = pathurl_to_disk(src)
            if disk:
                kept_paths.append(os.path.normpath(disk))
    projects = list(root.iter("project"))
    return {
        "name": projects[0].get("name") if projects else None,
        "total": total,
        "nested_sequences": 0,
        "kept_paths": kept_paths,
        "missing": missing,
        "generators": [],
        "offenders": offenders,
        "blocking": [],
        "advisories": [],
        "projects": projects,
    }


# ---------------------------------------------------------------------------
# Public
# ---------------------------------------------------------------------------


def _report(path: str, fmt: str, found: dict[str, Any]) -> dict[str, Any]:
    removable = len(found["missing"]) + len(found["generators"])
    return {
        "format": fmt,
        "timeline_name": found["name"] or os.path.splitext(os.path.basename(path.rstrip("/")))[0],
        "clip_total": found["total"],
        "kept": found["total"] - removable - found["nested_sequences"],
        "nested_sequences": found["nested_sequences"],
        "missing_media": found["missing"],
        "missing_media_count": len(found["missing"]),
        "generators": found["generators"],
        "generator_count": len(found["generators"]),
        "blocking": found["blocking"],
        "advisories": found.get("advisories", []),
        "kept_paths": sorted(set(found["kept_paths"])),
        "needs_sanitize": bool(removable),
    }


def analyze_timeline_xml(path: str) -> dict[str, Any]:
    """Describe what a timeline XML holds, without changing anything.

    Raises :class:`TimelineXMLError` for a file that is not a readable xmeml or FCPXML.
    ``blocking`` lists problems the sanitiser does not repair; ``kept_paths`` is every
    media file the importable items point at (what the import should link).
    """
    _, root, fmt = _parse(path)
    found = _classify_xmeml(root.find("sequence")) if fmt == "xmeml" else _classify_fcpxml(root)
    return _report(path, fmt, found)


def _gap_for(item: ET.Element) -> ET.Element:
    gap = ET.Element("gap")
    gap.set("name", f"removed: {item.get('name') or 'media missing'}")
    for key in ("offset", "duration"):
        if item.get(key) is not None:
            gap.set(key, item.get(key))
    return gap


def sanitize_timeline_xml(
    path: str, out_dir: str, *, timeline_name: str | None = None
) -> dict[str, Any]:
    """Write a sanitised copy of the XML under ``out_dir`` and report what changed.

    Removes clip items whose media is missing and xmeml generators; renames the internal
    timeline to ``timeline_name`` when given.  Returns the :func:`analyze_timeline_xml`
    report plus ``output_path``, ``removed_clipitems`` (every removed item, with the
    reason) and ``renamed_from``.  The source file is only read.
    """
    tree, root, fmt = _parse(path)
    if fmt == "xmeml":
        seq = root.find("sequence")
        found = _classify_xmeml(seq)
        for track, ci in found["offenders"]:
            track.remove(ci)
        renamed_from = found["name"]
        if timeline_name:
            name_el = seq.find("name")
            if name_el is None:
                name_el = ET.SubElement(seq, "name")
            name_el.text = timeline_name
    else:
        found = _classify_fcpxml(root)
        parents = _parent_map(root)
        for _parent, el in found["offenders"]:
            parent = parents.get(el)
            if parent is None:
                continue
            if parent.tag == "spine" and el.get("lane") is None:
                parent.insert(list(parent).index(el), _gap_for(el))
            parent.remove(el)
        renamed_from = found["name"]
        projects = found["projects"]
        if timeline_name and len(projects) == 1:
            projects[0].set("name", timeline_name)
    report = _report(path, fmt, found)
    base = os.path.splitext(os.path.basename(path.rstrip("/\\")))[0]
    ext = ".sanitized.xml" if fmt == "xmeml" else ".sanitized.fcpxml"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, base + ext)
    body = ET.tostring(root, encoding="unicode")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(f'<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE {fmt}>\n{body}\n')
    report.update(
        output_path=out_path,
        renamed_from=renamed_from,
        removed_clipitems=[
            *({**m, "reason": "media-missing"} for m in found["missing"]),
            *found["generators"],
        ],
    )
    return report
