"""One place for Resolve's deprecated calling conventions (L0-F-048).

Blackmagic lists a set of calling conventions as deprecated in 21.2.1 (README,
"Deprecated Calling Conventions").  They still work, but the 21.2.1 stub types
only the canonical forms.  Every helper here calls the canonical form first
and falls back to the deprecated one only when the canonical call is absent,
raises, or returns ``None``.  A ``False`` from the canonical form is a refusal
and is returned as is: retrying it through the deprecated form could apply a
write twice.

Rule for new code: a ``GetSetting(``, ``SetSetting(``, ``GetProperty(`` or
``SetProperty(`` call, or a bare ``[MediaPoolItem]`` argument, belongs in this
file only (the F-028 lint will fail it elsewhere).

Not wrapped: ``MediaPoolItem.SetClipProperty(name, value)`` (not deprecated);
``TimelineItem.GetNumNodes/SetLUT/GetLUT/GetNodeLabel`` (our code calls them
on the ``Graph`` already); the 4-argument Super Scale form is wrapped by
:func:`set_super_scale` because it is *not* deprecated and has no
``SetSettings`` equivalent.

The index forms ``StartRendering`` with indices, ``DeleteRenderJobByIndex`` and
``GetRenderJobStatus(idx)`` have no fallback: use job id strings.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

from .errors import InvalidAddress, TrapRefused, WriteNotApplied, api_has

log = logging.getLogger("cutmaster-ai")

_logged_fallbacks: set[str] = set()

#: Settings that are no longer supported, with the setting that replaced them.
UNSUPPORTED_SETTINGS = {
    "videoMonitorUseRec601For422SDI": (
        "videoMonitorUseMatrixOverrideFor422SDI / videoMonitorMatrixOverrideFor422SDI"
    ),
    "perfProxyMediaOn": "perfProxyMediaMode (0 disabled, 1 when available, 2 when source not available)",
}


class WriteResult:
    """Outcome of a multi-key write.  Truthy when every key was applied."""

    __slots__ = ("ok", "failed_key", "form")

    def __init__(self, ok: bool, failed_key: str | None = None, form: str = "canonical"):
        self.ok = ok
        self.failed_key = failed_key
        self.form = form

    def __bool__(self) -> bool:
        return self.ok

    def __repr__(self) -> str:
        return f"WriteResult(ok={self.ok}, failed_key={self.failed_key!r}, form={self.form!r})"


def _note_fallback(form: str) -> None:
    if form not in _logged_fallbacks:
        _logged_fallbacks.add(form)
        log.debug("compat: falling back to deprecated form %s", form)


def _try(obj, method: str, *args):
    """Call ``obj.method(*args)`` if it exists.  Returns ``(called, result)``;
    ``called`` is False when the method is absent or raised."""
    if not api_has(obj, method):
        return False, None
    try:
        return True, getattr(obj, method)(*args)
    except Exception as exc:
        log.debug("compat: %s raised %s", method, exc)
        return False, None


def _stringify(key: str, value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, str | int | float):
        raise InvalidAddress(
            f"setting {key!r}: value must be a string or a number, got {type(value).__name__}"
        )
    return value if isinstance(value, str) else str(value)


def _check_settings_names(mapping: Mapping[str, Any]) -> None:
    for key in mapping:
        if key in UNSUPPORTED_SETTINGS:
            raise TrapRefused(
                f"setting {key!r} is no longer supported; use {UNSUPPORTED_SETTINGS[key]}",
                symbol=key,
            )


# ---------------------------------------------------------------------------
# Project / Timeline settings
# ---------------------------------------------------------------------------


def get_settings(obj) -> dict:
    """Whole settings dict of a Project or Timeline (empty when unreadable)."""
    called, res = _try(obj, "GetSettings")
    if called and isinstance(res, dict):
        return res
    return {}


def get_setting(obj, name: str):
    """One setting: ``GetSettings()[name]``, else ``GetSetting(name)``.  Missing key -> None."""
    called, res = _try(obj, "GetSettings")
    if called and isinstance(res, dict):
        if name in res:
            return res[name]
        # Timeline ``useCustomSettings`` is missing from GetSettings() but readable singly (21.2.1.7)
        _, one = _try(obj, "GetSetting", name)
        return None if one in ("", None) else one
    _note_fallback("GetSetting(name)")
    called, res = _try(obj, "GetSetting", name)
    return res if called else None


def _native(key: str, value: Any, current: Any) -> Any:
    """``value`` in the type Resolve reports for ``key`` (measured on 21.2.1.7, L0-G-013).

    ``GetSettings()`` returns every setting as a string except ``superScale`` (an ``int``) and
    ``timelineFrameRate`` (a ``float``), and ``SetSettings`` refuses the wrong type for those two
    (``{"superScale": "2"}`` and ``{"superScale": 2.5}`` come back ``False``; ``{"superScale": 2}``
    and ``{"timelineFrameRate": 25.0}`` take).  A numeric string or a number is converted to the
    reported type; a setting whose current value is unknown, or a string, is sent as a string.
    """
    if isinstance(current, bool) or not isinstance(current, int | float):
        return _stringify(key, value)
    if isinstance(value, bool) or not isinstance(value, str | int | float):
        raise InvalidAddress(f"setting {key!r}: value must be a number, got {type(value).__name__}")
    try:
        number = float(value)
    except ValueError:
        raise InvalidAddress(f"setting {key!r} is numeric; {value!r} is not a number") from None
    if isinstance(current, int):
        return int(number) if number.is_integer() else number
    return number


def set_settings(obj, mapping: Mapping[str, Any]) -> WriteResult:
    """Apply settings.  Values go in the type Resolve reports for each key (see :func:`_native`).

    Most settings are strings, so a number is stringified (an int is refused where ``"3840"``
    works); ``superScale`` and ``timelineFrameRate`` are numbers and are sent as numbers.

    Canonical: ``SetSettings({...})``.  Fallback: one ``SetSetting(k, v)`` per
    key, stopping at the first False and naming it.
    """
    if not mapping:
        raise InvalidAddress("set_settings needs at least one setting")
    _check_settings_names(mapping)
    current = get_settings(obj)
    values = {k: _native(k, v, current.get(k)) for k, v in mapping.items()}
    called, res = _try(obj, "SetSettings", values)
    if called and res is not None:
        return WriteResult(bool(res), None if res else next(iter(values)), "canonical")
    _note_fallback("SetSetting(name, value)")
    for key, value in values.items():
        called, res = _try(obj, "SetSetting", key, value)
        if not called or not res:
            return WriteResult(False, key, "deprecated")
    return WriteResult(True, None, "deprecated")


def set_super_scale(project, multiplier, sharpness, noise_reduction):
    """``SetSetting('superScale', multiplier, sharpness, noise_reduction)``.

    The 4-argument form is not deprecated and has no ``SetSettings`` equivalent.
    """
    return project.SetSetting("superScale", multiplier, sharpness, noise_reduction)


# ---------------------------------------------------------------------------
# TimelineItem properties
# ---------------------------------------------------------------------------


def get_properties(item) -> dict:
    called, res = _try(item, "GetProperties")
    return res if called and isinstance(res, dict) else {}


def get_property(item, key: str):
    """``GetProperties()[key]``, else ``GetProperty(key)``."""
    called, res = _try(item, "GetProperties")
    if called and isinstance(res, dict):
        return res.get(key)
    _note_fallback("GetProperty(key)")
    called, res = _try(item, "GetProperty", key)
    return res if called else None


def set_properties(item, mapping: Mapping[str, Any]) -> WriteResult:
    """``SetProperties({...})``, else ``SetProperty({...})``, else one ``SetProperty(k, v)`` per key."""
    if not mapping:
        raise InvalidAddress("set_properties needs at least one property")
    values = dict(mapping)
    called, res = _try(item, "SetProperties", values)
    if called and res is not None:
        return WriteResult(bool(res), None if res else next(iter(values)), "canonical")
    _note_fallback("SetProperty({...})")
    called, res = _try(item, "SetProperty", values)
    if called and res is not None and not isinstance(res, str):
        return WriteResult(bool(res), None if res else next(iter(values)), "deprecated")
    _note_fallback("SetProperty(key, value)")
    for key, value in values.items():
        called, res = _try(item, "SetProperty", key, value)
        if not called or not res:
            return WriteResult(False, key, "deprecated")
    return WriteResult(True, None, "deprecated")


# ---------------------------------------------------------------------------
# MediaPoolItem clip properties and metadata
# ---------------------------------------------------------------------------


def get_clip_property(mpi, name: str | None = None, skip_empty: bool = False):
    """``GetClipProperty()`` then index; ``name=None`` returns the whole dict.

    ``skip_empty`` asks Resolve for ``GetClipProperty(None, {"skipEmpty": True})``, which
    returns only the non-empty properties (measured on 21.2.1.7: 41 of 263, equal to
    filtering the full dict client-side; the dict as the only argument returns ``None``), and
    filters client-side as well, so a build that ignores the option gives the same answer.
    Falls back to ``GetClipProperty(name)`` when the whole-dict form yields nothing.
    """
    res = None
    if skip_empty:
        called, res = _try(mpi, "GetClipProperty", None, {"skipEmpty": True})
        if not (called and isinstance(res, dict)):
            res = None
    if res is None:
        called, res = _try(mpi, "GetClipProperty")
        if not (called and isinstance(res, dict)):
            res = None
    if res is not None:
        if skip_empty:
            res = {k: v for k, v in res.items() if v not in ("", None)}
        return res if name is None else res.get(name)
    if name is None:
        return {}
    _note_fallback("GetClipProperty(name)")
    called, res = _try(mpi, "GetClipProperty", name)
    return res if called else None


def get_metadata(mpi, key: str | None = None):
    """``GetMetadata()`` then index, else ``GetMetadata(key)``."""
    called, res = _try(mpi, "GetMetadata")
    if called and isinstance(res, dict):
        return res if key is None else res.get(key)
    if key is None:
        return {}
    _note_fallback("GetMetadata(key)")
    called, res = _try(mpi, "GetMetadata", key)
    return res if called else None


def _set_metadata_like(mpi, method: str, mapping: Mapping[str, Any]) -> WriteResult:
    if not mapping:
        raise InvalidAddress(f"{method} needs at least one key")
    values = dict(mapping)
    called, res = _try(mpi, method, values)
    if called and res is not None:
        return WriteResult(bool(res), None if res else next(iter(values)), "canonical")
    _note_fallback(f"{method}(key, value)")
    for key, value in values.items():
        called, res = _try(mpi, method, key, value)
        if not called or not res:
            return WriteResult(False, key, "deprecated")
    return WriteResult(True, None, "deprecated")


def set_metadata(mpi, mapping: Mapping[str, Any]) -> WriteResult:
    return _set_metadata_like(mpi, "SetMetadata", mapping)


def set_third_party_metadata(mpi, mapping: Mapping[str, Any]) -> WriteResult:
    return _set_metadata_like(mpi, "SetThirdPartyMetadata", mapping)


# ---------------------------------------------------------------------------
# Media pool: append / create timeline / import
# ---------------------------------------------------------------------------


def append_to_timeline(media_pool, clips):
    """``AppendToTimeline([{"mediaPoolItem": c, ...}])``.

    ``clips`` may be one MediaPoolItem, a dict, or a list of either; the bare
    list and variadic forms are converted, never passed on.
    """
    from . import clipinfo

    return media_pool.AppendToTimeline(clipinfo.normalize_append(clips))


def create_timeline_from_clips(media_pool, name: str, clips):
    """``CreateTimelineFromClips(name, [{"mediaPoolItem": c, ...}])``."""
    from . import clipinfo

    return media_pool.CreateTimelineFromClips(name, clipinfo.normalize_create(clips))


def import_media(media_pool, paths: Sequence[str | Mapping[str, Any]]):
    """``ImportMedia([path, ...])``; a dict entry is passed through as given.

    Measured on 21.2.1.7 (L0-G-013): the string-list form imports an ordinary file and
    returns the items (a second import of the same file returns the existing item), while
    ``ImportMedia([{"FilePath": p}])`` returns ``None`` for an ordinary file and imports
    nothing.  The dict form is only for entries that need keys of their own, such as an
    image sequence (``FilePath`` pattern with ``StartIndex``/``EndIndex``), so strings go
    first and the dict form is the second try for a build where the list form is refused.
    A call that returned ``None`` imported nothing, so the second try cannot duplicate.
    """
    entries = list(paths)
    if any(isinstance(p, Mapping) for p in entries):
        called, res = _try(media_pool, "ImportMedia", [_as_import_row(p) for p in entries])
        return res if called else None
    called, res = _try(media_pool, "ImportMedia", entries)
    if called and res is not None:
        return res
    _note_fallback("ImportMedia([{'FilePath': p}])")
    called, res = _try(media_pool, "ImportMedia", [{"FilePath": p} for p in entries])
    return res if called else None


def _as_import_row(entry) -> dict:
    return dict(entry) if isinstance(entry, Mapping) else {"FilePath": entry}


def add_item_list_to_media_pool(storage, paths: Sequence[str]):
    """``AddItemListToMediaPool([{"media": p}, ...])``, else the list form."""
    paths = list(paths)
    called, res = _try(storage, "AddItemListToMediaPool", [{"media": p} for p in paths])
    if called and res is not None:
        return res
    _note_fallback("AddItemListToMediaPool([paths])")
    called, res = _try(storage, "AddItemListToMediaPool", paths)
    return res if called else None


# ---------------------------------------------------------------------------
# Project library (21.2.1) / Database (deprecated)
# ---------------------------------------------------------------------------

_LIB_TO_DB = {
    "ProjectLibraryType": "DbType",
    "ProjectLibraryName": "DbName",
    "IpAddress": "IpAddress",
}
_DB_TO_LIB = {v: k for k, v in _LIB_TO_DB.items()}


def _translate(info, table: Mapping[str, str]):
    if not isinstance(info, dict):
        return info
    return {table.get(k, k): v for k, v in info.items()}


def current_project_library(pm):
    """``GetCurrentProjectLibrary()``, else ``GetCurrentDatabase()`` (keys translated to library names)."""
    called, res = _try(pm, "GetCurrentProjectLibrary")
    if called and res is not None:
        return res
    _note_fallback("GetCurrentDatabase")
    called, res = _try(pm, "GetCurrentDatabase")
    return _translate(res, _DB_TO_LIB) if called else None


def project_library_list(pm) -> list:
    """``GetProjectLibraryList()``, else ``GetDatabaseList()`` (keys translated)."""
    called, res = _try(pm, "GetProjectLibraryList")
    if called and res is not None:
        return list(res)
    _note_fallback("GetDatabaseList")
    called, res = _try(pm, "GetDatabaseList")
    return [_translate(r, _DB_TO_LIB) for r in (res or [])] if called else []


def set_current_project_library(pm, info: Mapping[str, Any]):
    """``SetCurrentProjectLibrary(info)``, else ``SetCurrentDatabase(info)`` with keys translated.

    Closes the open project: it is in the destructive registry (F-012).
    """
    called, res = _try(pm, "SetCurrentProjectLibrary", dict(info))
    if called and res is not None:
        return res
    _note_fallback("SetCurrentDatabase")
    called, res = _try(pm, "SetCurrentDatabase", _translate(dict(info), _LIB_TO_DB))
    if not called:
        raise WriteNotApplied("neither SetCurrentProjectLibrary nor SetCurrentDatabase is callable")
    return res
