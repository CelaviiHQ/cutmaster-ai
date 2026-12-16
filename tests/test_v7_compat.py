"""L0-F-048: canonical-first, deprecated-fallback helpers, with fakes that offer one form or both."""

import pytest

from cutmaster_ai import compat
from cutmaster_ai.errors import InvalidAddress, TrapRefused


class Canon:
    """Offers only the canonical forms."""

    def __init__(self):
        self.s = {"timelineFrameRate": "24"}
        self.calls = []

    def GetSettings(self):
        return dict(self.s)

    def SetSettings(self, d):
        self.calls.append(("SetSettings", d))
        self.s.update(d)
        return True

    def GetProperties(self):
        return {"Pan": 1.0}

    def SetProperties(self, d):
        self.calls.append(("SetProperties", d))
        return True


class Legacy:
    """Offers only the deprecated forms."""

    def __init__(self):
        self.s = {"a": "1"}
        self.calls = []

    def GetSetting(self, k):
        return self.s.get(k)

    def SetSetting(self, k, v):
        self.calls.append((k, v))
        return k != "bad"

    def GetProperty(self, k):
        return {"Pan": 2.0}.get(k)

    def SetProperty(self, k, v):
        self.calls.append((k, v))
        return True


class Both(Canon):
    def __init__(self, refuse=False):
        super().__init__()
        self.refuse = refuse
        self.legacy_calls = []

    def SetSettings(self, d):
        return False if self.refuse else super().SetSettings(d)

    def SetSetting(self, k, v):
        self.legacy_calls.append((k, v))
        return True

    def GetSetting(self, k):
        return "legacy"


def test_get_setting_canonical_then_deprecated():
    assert compat.get_setting(Canon(), "timelineFrameRate") == "24"
    assert compat.get_setting(Canon(), "missing") is None
    assert compat.get_setting(Legacy(), "a") == "1"
    assert compat.get_setting(Both(), "timelineFrameRate") == "24"  # canonical wins
    assert compat.get_settings(Canon()) == {"timelineFrameRate": "24"}
    assert compat.get_settings(Legacy()) == {}


def test_set_settings_stringifies_numbers():
    o = Canon()
    assert compat.set_settings(o, {"timelineResolutionWidth": 3840})
    assert o.calls == [("SetSettings", {"timelineResolutionWidth": "3840"})]


def test_set_settings_sends_numbers_where_resolve_reports_numbers():
    """Measured 21.2.1.7: ``superScale`` is an int and ``timelineFrameRate`` a float; a string
    for either is refused (``SetSettings({"superScale": "2"})`` is False)."""

    class Typed(Canon):
        def GetSettings(self):
            return {"superScale": 1, "timelineFrameRate": 23.976, "timelineResolutionWidth": "1920"}

    o = Typed()
    assert compat.set_settings(
        o, {"superScale": "2", "timelineFrameRate": "25", "timelineResolutionWidth": 1280}
    )
    assert o.calls == [
        (
            "SetSettings",
            {"superScale": 2, "timelineFrameRate": 25.0, "timelineResolutionWidth": "1280"},
        )
    ]
    assert isinstance(o.calls[0][1]["superScale"], int)
    with pytest.raises(InvalidAddress, match="not a number"):
        compat.set_settings(Typed(), {"superScale": "two"})
    with pytest.raises(InvalidAddress):
        compat.set_settings(Typed(), {"superScale": True})


def test_set_settings_fallback_stops_at_first_false_and_names_key():
    o = Legacy()
    r = compat.set_settings(o, {"ok": "1", "bad": "2", "never": "3"})
    assert not r and r.failed_key == "bad" and r.form == "deprecated"
    assert o.calls == [("ok", "1"), ("bad", "2")]


def test_false_from_canonical_is_final_not_retried_through_deprecated():
    o = Both(refuse=True)
    r = compat.set_settings(o, {"x": "1"})
    assert not r and r.form == "canonical"
    assert o.legacy_calls == []


def test_set_settings_refuses_bad_values_and_unsupported_names():
    with pytest.raises(InvalidAddress):
        compat.set_settings(Canon(), {"a": [1]})
    with pytest.raises(InvalidAddress):
        compat.set_settings(Canon(), {"a": True})
    with pytest.raises(InvalidAddress):
        compat.set_settings(Canon(), {})
    with pytest.raises(TrapRefused, match="perfProxyMediaMode"):
        compat.set_settings(Canon(), {"perfProxyMediaOn": "1"})
    with pytest.raises(TrapRefused, match="videoMonitorUseMatrixOverrideFor422SDI"):
        compat.set_settings(Canon(), {"videoMonitorUseRec601For422SDI": "1"})


def test_super_scale_uses_four_argument_form():
    got = []

    class P:
        def SetSetting(self, *a):
            got.append(a)
            return True

    assert compat.set_super_scale(P(), 2, 0.5, 0.25)
    assert got == [("superScale", 2, 0.5, 0.25)]


def test_properties():
    assert compat.get_property(Canon(), "Pan") == 1.0
    assert compat.get_property(Legacy(), "Pan") == 2.0
    c = Canon()
    assert compat.set_properties(c, {"Pan": 3})
    assert c.calls == [("SetProperties", {"Pan": 3})]
    leg = Legacy()
    assert compat.set_properties(leg, {"Pan": 3, "Tilt": 4})
    assert leg.calls == [("Pan", 3), ("Tilt", 4)]


def test_properties_dict_form_of_set_property():
    class DictForm:
        def SetProperty(self, d, *rest):
            assert isinstance(d, dict) and not rest
            return True

    assert compat.set_properties(DictForm(), {"Pan": 1})


class Mpi:
    def __init__(self, with_whole=True):
        self.data = {"FPS": "24", "Empty": "", "Type": "Video"}
        if with_whole:
            self.GetClipProperty = self._whole
        else:
            self.GetClipProperty = self._single
        self.meta = {}

    def _whole(self, name=None):
        return dict(self.data)

    def _single(self, name):
        return self.data.get(name)

    def GetMetadata(self, *a):
        return dict(self.meta) if not a else self.meta.get(a[0])

    def SetMetadata(self, *a):
        if len(a) == 1:
            self.meta.update(a[0])
        else:
            self.meta[a[0]] = a[1]
        return True


def test_clip_property_and_skip_empty():
    m = Mpi()
    assert compat.get_clip_property(m, "FPS") == "24"
    assert compat.get_clip_property(m, skip_empty=True) == {"FPS": "24", "Type": "Video"}
    assert compat.get_clip_property(Mpi(with_whole=False), "FPS") == "24"


def test_metadata_canonical():
    m = Mpi()
    assert compat.set_metadata(m, {"Comments": "x", "Scene": "1"})
    assert compat.get_metadata(m, "Scene") == "1"
    assert compat.get_metadata(m) == {"Comments": "x", "Scene": "1"}


def test_import_media_and_storage_forms():
    class Pool:
        def ImportMedia(self, arg):
            self.arg = arg
            return ["clip"]

    p = Pool()
    assert compat.import_media(p, ["/a.mov"]) == ["clip"]
    assert p.arg == ["/a.mov"]  # string list first: the dict form returns None live (21.2.1.7)

    class DictOnlyPool:
        def ImportMedia(self, arg):
            if arg and isinstance(arg[0], str):
                return None
            return ["new"]

    assert compat.import_media(DictOnlyPool(), ["/a.mov"]) == ["new"]

    seq = {"FilePath": "/s/seq_%03d.png", "StartIndex": 1, "EndIndex": 24}
    p = Pool()
    compat.import_media(p, [seq, "/b.mov"])
    assert p.arg == [seq, {"FilePath": "/b.mov"}]  # a dict entry is passed through

    class Storage:
        def AddItemListToMediaPool(self, arg):
            self.arg = arg
            return ["c"]

    s = Storage()
    compat.add_item_list_to_media_pool(s, ["/a"])
    assert s.arg == [{"media": "/a"}]  # both forms work live; dict stays first


def test_append_and_create_convert_to_canonical_dicts():
    class Pool:
        def AppendToTimeline(self, rows):
            self.rows = rows
            return ["i"]

        def CreateTimelineFromClips(self, name, rows):
            self.rows, self.name = rows, name
            return "tl"

    p, clip = Pool(), object()
    compat.append_to_timeline(p, [clip])
    assert p.rows == [{"mediaPoolItem": clip}]
    compat.append_to_timeline(p, clip)  # bare item, variadic-style
    assert p.rows == [{"mediaPoolItem": clip}]
    compat.create_timeline_from_clips(p, "T", [clip])
    assert (p.name, p.rows) == ("T", [{"mediaPoolItem": clip}])


def test_project_library_new_and_old_with_key_translation():
    class New:
        def GetCurrentProjectLibrary(self):
            return {"ProjectLibraryName": "L", "ProjectLibraryType": "Disk"}

        def GetProjectLibraryList(self):
            return [{"ProjectLibraryName": "L"}]

    class Old:
        def GetCurrentDatabase(self):
            return {"DbName": "L", "DbType": "Disk", "IpAddress": "127.0.0.1"}

        def GetDatabaseList(self):
            return [{"DbName": "L"}]

        def SetCurrentDatabase(self, info):
            self.set = info
            return True

    assert compat.current_project_library(New())["ProjectLibraryName"] == "L"
    assert compat.current_project_library(Old()) == {
        "ProjectLibraryName": "L",
        "ProjectLibraryType": "Disk",
        "IpAddress": "127.0.0.1",
    }
    assert compat.project_library_list(Old()) == [{"ProjectLibraryName": "L"}]
    o = Old()
    compat.set_current_project_library(o, {"ProjectLibraryName": "L", "ProjectLibraryType": "Disk"})
    assert o.set == {"DbName": "L", "DbType": "Disk"}
    assert compat.current_project_library(object()) is None
