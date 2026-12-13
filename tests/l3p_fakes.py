"""Behavioural fakes for the L3 Phase 3 tests (timeline edit verbs).

``l3_fakes`` fakes return what a test sets; these fakes *do* what Resolve 21.2.1.7 was
measured to do (``api_verification.md``, L3 Phase 3 rows), so a tool's guard against the
real behaviour can be tested offline:

* ``MoveItems`` / ``SetPosition`` / ``SetStart`` / ``SetEnd`` overwrite what they land on and
  split it, without an error; a bare number for a position returns False; a destination
  track past the count appends tracks.
* ``DeleteGaps`` removes spans where no unlocked track holds an item (lead gap included).
* ``DeleteClips`` leaves a gap unless ``ripple``; linked items are not deleted with it.
* ``SetStart`` / ``SetEnd`` on a media item return False beyond the file's handles; on a
  generator they extend freely.
* ``AddTransition`` returns ``None`` without a handle on that side.
* ``CopyAttributes`` returns True for an empty or unknown option set.
"""

from __future__ import annotations

from l3_fakes import Clip, Item, Res, Tl, Track, make_world, patch_boilerplate, raw  # noqa: F401

FPS = 24


def tc_to_frames(tc: str, fps: int = FPS) -> int:
    h, m, s, f = (int(x) for x in tc.replace(";", ":").split(":"))
    return ((h * 60 + m) * 60 + s) * fps + f


class PClip(Clip):
    """A media pool clip with the marker-by-custom-data calls."""

    def __init__(self, uid, name, path="", props=None):
        super().__init__(uid, name, path, props)
        self.props.setdefault("Type", "Video")

    def DeleteMarkerAtFrame(self, frame):
        return self.markers.pop(frame, None) is not None

    def DeleteMarkersByColor(self, color):
        before = len(self.markers)
        self.markers = {
            f: m for f, m in self.markers.items() if color != "All" and m["color"] != color
        }
        return len(self.markers) != before

    def UpdateMarkerCustomData(self, frame, data):
        if frame not in self.markers:
            return False
        self.markers[frame]["customData"] = data
        return True

    def GetMarkerByCustomData(self, data):
        for f in sorted(self.markers):
            if self.markers[f]["customData"] == data:
                return {k: v for k, v in self.markers[f].items()}
        return None

    def GetMarkerCustomData(self, frame):
        return self.markers.get(frame, {}).get("customData")

    def DeleteMarkerByCustomData(self, data):
        for f in sorted(self.markers):
            if self.markers[f]["customData"] == data:
                del self.markers[f]
                return True
        return False


class Effect:
    def __init__(self, owner, cat, eid, name):
        self.owner, self.cat, self.eid, self.name = owner, cat, eid, name
        self.enabled = True

    def GetInfo(self):
        return {"category": self.cat, "id": self.eid, "name": self.name}

    def GetIndex(self):
        lst = self.owner.effects[self.cat]
        return lst.index(self) + 1 if self in lst else None

    def SetIndex(self, i):
        lst = self.owner.effects[self.cat]
        if self not in lst or not 1 <= i <= len(lst):
            return False
        lst.remove(self)
        lst.insert(i - 1, self)
        return True

    def GetIsEnabled(self):
        return self.enabled

    def SetIsEnabled(self, flag):
        self.enabled = bool(flag)
        return True


class PRes(Res):
    EFFECTS = {
        "video": [
            {"category": "fusion", "id": "Fusion/Effects/Zoom", "name": "Zoom"},
            {"category": "fusion", "id": "Fusion/Effects/Warp", "name": "Warp"},
            {"category": "ofx", "id": "Resolve FX/Blur/Box Blur", "name": "Box Blur"},
        ],
        "audio": [{"category": "audio", "id": "Audio FX/Chorus", "name": "Chorus"}],
    }

    EXTRA = {
        "AUTO_ALIGN_CLIPS_USING_WAVEFORM": 0.0,
        "AUTO_ALIGN_CLIPS_USING_TIMECODE": 1.0,
        "AUTO_ALIGN_CLIPS_WAVEFORM_TRACK_MIX": -2.0,
        "AUTO_ALIGN_CLIPS_WAVEFORM_TRACK_AUTOMATIC": -1.0,
        "KEYFRAME_TIMING_MAINTAIN": 0.0,
        "KEYFRAME_TIMING_STRETCH_TO_FIT": 1.0,
        "FLATTEN_MULTICAM_COPY_GRADE": 0.0,
        "FLATTEN_MULTICAM_RETAIN_GRADE_FROM_ANGLE": 1.0,
    }

    def __init__(self, version="21.2.1.7", constants=None):
        from l3_fakes import CONSTANTS

        super().__init__(version, {**(CONSTANTS if constants is None else constants), **self.EXTRA})

    def GetEffectsList(self, media="video"):
        return [dict(e) for e in self.EFFECTS[media]]


class PItem(Item):
    """A timeline item that knows its source range, links and neighbours."""

    def __init__(
        self,
        uid,
        name="clip",
        start=100,
        end=200,
        *,
        kind="video",
        track=("video", 1),
        src_start=0,
        media_len=None,
        pool="auto",
    ):
        if pool == "auto":
            pool = None if media_len is None else PClip(f"p-{uid}", name, f"/m/{name}")
        super().__init__(uid, name, start, end, pool, kind)
        self.kind = kind
        self.track = track
        self.src_start = src_start
        self.media_len = media_len
        self.linked: list = []
        self.tl = None
        self.fades = {"FadeIn": 0.0, "FadeOut": 0.0}
        self.effects = {"fusion": [], "ofx": [], "audio": []}
        self.blanking: dict = {}
        self.use_timeline_blanking = True
        self.take_list: list = []
        self.silence: list[tuple[int, int]] = []  # frame ranges inside the item that are silent
        self.children: list = []  # what DecomposeInPlace gives back
        self.copy_log: list = []
        self.props.update({"Opacity": 100.0, "ZoomX": 1.0, "ZoomY": 1.0, "Pan": 0.0, "Tilt": 0.0})

    # geometry
    def GetLeftOffset(self, *a):
        return None if self.media_len is None else self.src_start

    def GetRightOffset(self, *a):
        if self.media_len is None:
            return None
        return self.media_len - self.src_start - (self._end - self._start)

    def GetSourceStartFrame(self):
        return self.src_start

    def GetSourceEndFrame(self):
        return self.src_start + (self._end - self._start)

    def GetSourceStartTime(self):
        return self.src_start / FPS

    def GetSourceEndTime(self):
        return (self.src_start + self._end - self._start) / FPS

    def GetLinkedItems(self):
        return list(self.linked)

    def GetPosition(self, *a):
        return {"trackType": self.track[0], "trackIndex": self.track[1], "startFrame": self._start}

    def _resize(self, new_start, new_end, update_linked):
        if new_end <= new_start:
            return False
        shift = new_start - self._start
        if self.media_len is not None:
            if self.src_start + shift < 0:
                return False
            if (self.src_start + shift) + (new_end - new_start) > self.media_len:
                return False
        group = [self] + (list(self.linked) if update_linked else [])
        for it in group:
            if it.media_len is not None and (
                it.src_start + (new_start - it._start) < 0
                or it.src_start + (new_start - it._start) + (new_end - new_start) > it.media_len
            ):
                return False
        for it in group:
            it.tl._overwrite(it, new_start, new_end)
            if it.media_len is not None:
                it.src_start += new_start - it._start
            it._start, it._end = new_start, new_end
        return True

    def SetStart(self, frame, sub=False, update_linked=True):
        self.calls.append(("SetStart", frame, update_linked))
        if frame >= self._end:
            return False
        return self._resize(int(frame), self._end, update_linked)

    def SetEnd(self, frame, sub=False, update_linked=True):
        self.calls.append(("SetEnd", frame, update_linked))
        if frame <= self._start:
            return False
        return self._resize(self._start, int(frame), update_linked)

    def SetLeftOffset(self, n, sub=False, update_linked=True):
        if self.media_len is None or n < 0:
            return False
        return self._resize(self._start + (n - self.src_start), self._end, update_linked)

    def SetRightOffset(self, n, sub=False, update_linked=True):
        if self.media_len is None or n < 0:
            return False
        return self._resize(self._start, self._end - (n - self.GetRightOffset()), update_linked)

    def SetPosition(self, pos, move_linked=True, sub=False):
        self.calls.append(("SetPosition", dict(pos) if isinstance(pos, dict) else pos))
        if not isinstance(pos, dict):
            return False
        return self.tl._move([self], pos, move_linked)

    def SetName(self, name):
        self._name = name
        return True

    def ClearClipColor(self):
        self.color = ""
        return True

    # fades
    def GetFades(self):
        return dict(self.fades)

    def SetFades(self, fades):
        if not isinstance(fades, dict) or set(fades) - {"FadeIn", "FadeOut"}:
            return False
        if any(not isinstance(v, int) or v < 0 for v in fades.values()):
            return False
        for k, v in fades.items():
            self.fades[k] = float(v)
        return True

    # transitions
    def AddTransition(self, opts):
        self.calls.append(("AddTransition", dict(opts)))
        if opts.get("type") != "Cross Dissolve" or opts.get("category") not in {"simple"}:
            return None
        handle = self.GetRightOffset() if opts["position"] == "end" else self.GetLeftOffset()
        if not handle:
            return None
        dur = opts.get("duration") or 12
        cut = self._end if opts["position"] == "end" else self._start
        tr = PItem(
            f"tr-{self._uid}",
            "Cross Dissolve",
            cut - dur // 2,
            cut + dur - dur // 2,
            kind="transition",
            track=self.track,
        )
        tr.props.update(
            {
                "TransitionType": opts["type"],
                "TransitionCategory": opts["category"],
                "TransitionDuration": dur,
                "TransitionAlignment": opts["alignment"],
            }
        )
        self.tl.tracks[self.track[0]][self.track[1] - 1].items.append(tr)
        tr.tl = self.tl
        return tr

    # takes
    def GetTakesCount(self):
        return len(self.take_list)

    def GetSelectedTakeIndex(self):
        return 1 if self.take_list else 0

    def AddTake(self, clip, start=None, end=None):
        if not self.take_list:
            self.take_list.append(("orig", None, None))
        self.take_list.append((clip, start, end))
        return True

    def DeleteTakeByIndex(self, i):
        if not 1 <= i <= len(self.take_list):
            return False
        del self.take_list[i - 1]
        return True

    # effects
    def AddEffect(self, cat, eid):
        for e in PRes.EFFECTS["audio" if cat == "audio" else "video"]:
            if e["id"] == eid and e["category"] == cat:
                if (cat == "audio") != (self.track[0] == "audio"):
                    return None
                fx = Effect(self, cat, eid, e["name"])
                self.effects[cat].append(fx)
                return fx
        return None

    def GetEffects(self, cat):
        return list(self.effects.get(cat, []))

    def DeleteEffects(self, fxs):
        for fx in fxs:
            if fx not in self.effects[fx.cat]:
                return False
        for fx in fxs:
            self.effects[fx.cat].remove(fx)
        return True

    # blanking
    def GetUseTimelineForOutputBlanking(self):
        return self.use_timeline_blanking

    def SetUseTimelineForOutputBlanking(self, flag):
        self.use_timeline_blanking = bool(flag)
        return True

    def GetOutputBlanking(self):
        return {} if self.use_timeline_blanking else dict(self.blanking)

    def SetOutputBlanking(self, vals):
        if self.use_timeline_blanking or set(vals) - {"Top", "Bottom", "Left", "Right"}:
            return False
        self.blanking.update({k: float(v) for k, v in vals.items()})
        return True

    # custom-data markers
    def UpdateMarkerCustomData(self, frame, data):
        if frame not in self.markers:
            return False
        self.markers[frame]["customData"] = data
        return True

    def GetMarkerByCustomData(self, data):
        for f in sorted(self.markers):
            if self.markers[f]["customData"] == data:
                return dict(self.markers[f])
        return None

    def GetMarkerCustomData(self, frame):
        return self.markers.get(frame, {}).get("customData")

    def DeleteMarkerByCustomData(self, data):
        for f in sorted(self.markers):
            if self.markers[f]["customData"] == data:
                del self.markers[f]
                return True
        return False

    # compound / multicam / silence / attributes
    def DecomposeInPlace(self, decompose_linked=False):
        pool_type = self.pool.props.get("Type") if self.pool else None
        if pool_type != "Compound":
            return False
        trk = self.tl.tracks[self.track[0]][self.track[1] - 1]
        trk.items.remove(self)
        for ch in self.children:
            ch.tl, ch.track = self.tl, self.track
            trk.items.append(ch)
        return True

    def FlattenMulticam(self, grade):
        pool_type = self.pool.props.get("Type") if self.pool else None
        if pool_type != "Multicam":
            return False
        trk = self.tl.tracks[self.track[0]][self.track[1] - 1]
        new = PItem(f"{self._uid}-flat", "angle", self._start, self._end, media_len=500)
        new.tl, new.track = self.tl, self.track
        trk.items.remove(self)
        trk.items.append(new)
        return True

    def RippleDeleteSilence(self, opts=None):
        group = [self] + [o for o in self.linked]
        for it in group:
            it._cut_ranges(self.silence)
        return True

    def _cut_ranges(self, ranges):
        """Remove ``ranges`` (item-relative frame spans) and ripple the remainder together."""
        trk = self.tl.tracks[self.track[0]][self.track[1] - 1]
        trk.items.remove(self)
        cursor, pieces, last = self._start, [], 0
        for a, b in sorted(ranges) + [(self._end - self._start, self._end - self._start)]:
            if a > last:
                p = PItem(
                    f"{self._uid}-{len(pieces)}",
                    self._name,
                    cursor,
                    cursor + (a - last),
                    kind=self.kind,
                    track=self.track,
                    src_start=self.src_start + last,
                    media_len=self.media_len,
                )
                cursor += a - last
                pieces.append(p)
            last = b
        for p in pieces:
            p.tl = self.tl
            trk.items.append(p)

    def CopyAttributes(self, targets, opts):
        self.copy_log.append((list(targets), dict(opts)))
        if not isinstance(opts, dict):
            return False
        flags = {k for k, v in opts.items() if v is True}
        for t in targets:
            if flags & {"opacity", "allVideoAttributes"}:
                t.props["Opacity"] = self.props["Opacity"]
            if flags & {"clipColor", "allClipAttributes"}:
                t.color = self.color
            if flags & {"flags", "allClipAttributes"}:
                t.flags = list(self.flags)
            if flags & {"markers", "allClipAttributes"}:
                t.markers = {k: dict(v) for k, v in self.markers.items()}
        return True


class PTl(Tl):
    """A timeline whose edit calls behave like the measured ones."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.marks = {"video": {}, "audio": {}}
        self.enabled = True
        self.selected: list = []
        self.blanking = {"Top": 0.0, "Bottom": 1080.0, "Left": 0.0, "Right": 1920.0}
        self.custom = "0"
        self.import_ok = True
        self.imported = []
        self.settings.pop("useCustomSettings", None)

    # --- helpers
    def put(self, item, kind=None, index=None):
        kind = kind or item.track[0]
        index = index or item.track[1]
        item.track = (kind, index)
        item.tl = self
        while len(self.tracks[kind]) < index:
            self.tracks[kind].append(Track(name=f"{kind} {len(self.tracks[kind]) + 1}"))
        self.tracks[kind][index - 1].items.append(item)
        return item

    def link(self, *items):
        for it in items:
            it.linked = [o for o in items if o is not it]

    def _all(self):
        return [it for kind in self.tracks for t in self.tracks[kind] for it in t.items]

    def _overwrite(self, mover, start, end):
        trk = self.tracks[mover.track[0]][mover.track[1] - 1]
        for it in list(trk.items):
            if it is mover:
                continue
            s, e = it._start, it._end
            if s >= start and e <= end:
                trk.items.remove(it)
            elif s < start < e <= end:
                it._end = start
            elif start <= s < end < e:
                it._start = end
            elif s < start and e > end:
                tail = PItem(
                    it._uid + "-tail",
                    it._name,
                    end,
                    e,
                    kind=it.kind,
                    track=it.track,
                    media_len=it.media_len,
                )
                tail.tl = self
                it._end = start
                trk.items.append(tail)

    def GetItemListInTrack(self, t, i):
        try:
            return sorted(self.tracks[t][i - 1].items, key=lambda x: x._start)
        except IndexError:
            return []

    # --- calls
    def GetTrackSubType(self, kind, index):
        return "stereo" if kind == "audio" else ""

    def GetIsEnabled(self):
        return self.enabled

    def SetIsEnabled(self, flag):
        self.enabled = bool(flag)
        return True

    def GetSelectedClips(self):
        return list(self.selected)

    def SetStartTimecode(self, tc):
        import re

        if not re.match(r"^\d\d:\d\d:\d\d[:;]\d\d$", tc):
            return False
        old = self._start
        self._start = tc_to_frames(tc)
        shift = self._start - old
        self._end += shift
        for it in self._all():
            it._start += shift
            it._end += shift
        self._tc = tc
        return True

    def GetStartTimecode(self):
        return getattr(self, "_tc", super().GetStartTimecode())

    def GetMarkInOut(self):
        return {k: dict(v) for k, v in self.marks.items()}

    def SetMarkInOut(self, a, b, kind="all"):
        if a < 0:
            return False
        for k in ("video", "audio") if kind == "all" else (kind,):
            self.marks[k] = {"in": a, "out": b}
        return True

    def ClearMarkInOut(self, kind="all"):
        for k in ("video", "audio") if kind == "all" else (kind,):
            self.marks[k] = {}
        return True

    def GetSetting(self, key):
        if key == "useCustomSettings":
            return self.custom
        return self.settings.get(key)

    def SetSettings(self, values):
        for k, v in values.items():
            if k == "useCustomSettings":
                self.custom = str(v)
            elif self.custom != "1" or k not in self.settings:
                return False
            else:
                self.settings[k] = v
        return True

    def DeleteClips(self, items, ripple=False):
        found = [it for it in items if it in self._all()]
        if len(found) != len(items):
            return False
        for it in found:
            trk = self.tracks[it.track[0]][it.track[1] - 1]
            trk.items.remove(it)
            if ripple:
                dur = it._end - it._start
                for o in trk.items:
                    if o._start >= it._end:
                        o._start -= dur
                        o._end -= dur
            for o in it.linked:
                o.linked = [x for x in o.linked if x is not it]
        return True

    def DeleteGaps(self):
        unlocked = [
            (k, i)
            for k in ("video", "audio", "subtitle")
            for i in range(1, len(self.tracks[k]) + 1)
            if not self.tracks[k][i - 1].locked
        ]
        items = [it for k, i in unlocked for it in self.tracks[k][i - 1].items]
        spans = sorted((it._start, it._end) for it in items)
        gaps, cursor = [], self._start
        for s, e in spans:
            if s > cursor:
                gaps.append((cursor, s))
            cursor = max(cursor, e)
        for a, b in reversed(gaps):
            for it in items:
                if it._start >= b:
                    it._start -= b - a
                    it._end -= b - a
        return True

    def _move(self, items, pos, move_linked=True):
        if not isinstance(pos, dict) or set(pos) - {"startFrame", "trackIndex", "trackType"}:
            return False
        lead = min(items, key=lambda i: (i._start, i.track[1]))
        dstart = pos.get("startFrame", lead._start) - lead._start
        dtrack = pos.get("trackIndex", lead.track[1]) - lead.track[1]
        group = list(items)
        if move_linked:
            for it in items:
                group += [o for o in it.linked if o not in group]
        if any(it._start + dstart < self._start for it in group):
            return False
        for it in group:
            self.tracks[it.track[0]][it.track[1] - 1].items.remove(it)
        for it in group:
            kind, idx = it.track[0], it.track[1] + dtrack
            while len(self.tracks[kind]) < idx:  # Resolve appends tracks
                self.tracks[kind].append(Track(name=f"{kind} {len(self.tracks[kind]) + 1}"))
            it._start += dstart
            it._end += dstart
            it.track = (kind, idx)
            self._overwrite(it, it._start, it._end)
            self.tracks[kind][idx - 1].items.append(it)
        return True

    def MoveItems(self, items, pos, move_linked=True, subframe=False):
        return self._move(list(items), pos, move_linked)

    def SetClipsLinked(self, items, linked):
        for it in items:
            others = [o for o in items if o is not it]
            if linked:
                it.linked = list({id(x): x for x in it.linked + others}.values())
            else:
                it.linked = [x for x in it.linked if x not in others]
        return True

    def AutoAlignClips(self, items, opts=None):
        kinds = {it.track[0] for it in items}
        if {"video", "audio"} - kinds:
            return False
        video = next(i for i in items if i.track[0] == "video")
        for it in items:
            if it.track[0] == "audio":
                shift = video._start - it._start
                it._start += shift
                it._end += shift
        return True

    def GetOutputBlanking(self):
        return dict(self.blanking)

    def SetOutputBlanking(self, vals):
        if set(vals) - {"Top", "Bottom", "Left", "Right"}:
            return False
        self.blanking.update({k: float(v) for k, v in vals.items()})
        return True

    def InsertOFXGeneratorIntoTimeline(self, name):
        return self._insert("ofx generator", name)

    def ImportIntoTimeline(self, path, opts=None):
        self.imported.append((path, opts))
        if not self.import_ok:
            return False
        g = PItem(f"imp{len(self.imported)}", "imported", 0, 24, kind="video")
        self.put(g, "video", 1)
        return True

    # custom-data markers
    def GetMarkerByCustomData(self, data):
        for f in sorted(self.markers):
            if self.markers[f]["customData"] == data:
                return dict(self.markers[f])
        return None

    def GetMarkerCustomData(self, frame):
        return self.markers.get(frame, {}).get("customData")

    def DeleteMarkerByCustomData(self, data):
        for f in sorted(self.markers):
            if self.markers[f]["customData"] == data:
                del self.markers[f]
                return True
        return False


def world(*, video=2, audio=1, items=()):
    """``(world, tl)``: a ``make_world`` tuple around one ``PTl`` starting at frame 100."""
    tl = PTl("a", "A", start=100, end=1000, video=video, audio=audio)
    w = make_world(timelines=[tl])
    for it in items:
        tl.put(it)
    return w, tl
