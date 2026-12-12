"""L0 Phase 2 repair steps: constants tables, path layouts, edition, wrappers, config, plugins."""

import asyncio
import json
import logging
from pathlib import Path

import pytest

import cutmaster_ai
from cutmaster_ai import config, constants, plugins, resolve, resources
from cutmaster_ai.errors import NoDatabaseAttached, ResolveVersionTooOld, StudioRequired

SURFACES = Path(cutmaster_ai.__file__).parent / "ledger" / "surfaces"


# --- constants (R-003 to R-009) ---------------------------------------------


class Handle:
    """A Resolve handle whose constants are the live 21.2.1.7 values."""

    def __init__(self, lazy: tuple = ()):
        self.values = json.loads((SURFACES / "21.2.1.7.json").read_text())["constants"]
        self.lazy = set(lazy)  # names that read None until a media pool was fetched
        self.primed = False

    def __getattr__(self, name):
        if name in self.__dict__.get("lazy", ()) and not self.__dict__.get("primed"):
            return None
        return self.__dict__["values"].get(name)

    def GetProjectManager(self):  # noqa: N802
        outer = self

        class PM:
            def GetCurrentProject(self):
                class P:
                    def GetMediaPool(self):
                        outer.primed = True

                    def GetCurrentTimeline(self):
                        return None

                return P()

        return PM()


def _all_names():
    c = constants
    names = set()
    for table in (
        c.NODE_CACHE_NAMES,
        c.RETIME_PROCESS_NAMES,
        c.MOTION_ESTIMATION_NAMES,
        c.COMPOSITE_MODE_NAMES,
        c.KEYFRAME_MODE_NAMES,
    ):
        names |= set(table.values())
    for type_name, subtype in c.EXPORT_SPECS.values():
        names |= {type_name} | ({subtype} if subtype else set())
    return names


def test_every_table_name_is_a_constant_on_21_2_1_7():
    live = json.loads((SURFACES / "21.2.1.7.json").read_text())["constants"]
    assert sorted(n for n in _all_names() if n not in live) == []


def test_export_specs_send_the_right_constants():
    h = Handle()
    assert resolve.export_spec(h, "otio") == (15.0, None)  # was 8 (HDR10 profile A)
    assert resolve.export_spec(h, "CSV") == (10.0, None)  # was 6 (FCPXML 1.10)
    assert resolve.export_spec(h, "AAF") == (0.0, 0.0)  # EXPORT_AAF is a genuine 0.0
    assert resolve.export_spec(h, "EDL") == (2.0, -1.0)  # needs the EXPORT_NONE subtype
    assert resolve.export_spec(h, "FCPXML")[0] == 6.0
    with pytest.raises(ValueError, match="OTIO"):
        resolve.export_spec(h, "nope")


def test_old_words_are_aliases_and_modes_resolve():
    h = Handle()
    assert resolve.named_constant(h, constants.NODE_CACHE_NAMES, "On") == 1.0
    assert resolve.named_constant(h, constants.NODE_CACHE_NAMES, "Smart") == -1.0
    assert resolve.named_constant(h, constants.NODE_CACHE_NAMES, "none") == 0.0
    assert resolve.named_constant(h, constants.RETIME_PROCESS_NAMES, "NearestFrame") == 1.0
    assert resolve.named_constant(h, constants.RETIME_PROCESS_NAMES, "optical flow") == 3.0
    assert resolve.named_constant(h, constants.MOTION_ESTIMATION_NAMES, "metal") == 7.0
    comp = constants.COMPOSITE_MODE_NAMES
    assert resolve.named_constant(h, comp, "Difference") == 3.0
    assert resolve.named_constant(h, comp, "Color Dodge") == 11.0
    assert resolve.named_constant(h, comp, "Normal") == 0.0
    assert len({v for v in comp.values()}) == 32


def test_keyframe_modes_have_three_and_pages_exclude_photo():
    assert constants.KEYFRAME_MODES == {"All": 0, "Color": 1, "Sizing": 2}
    assert "photo" not in constants.PAGES
    assert constants.ALL_SENTINEL == "All" and constants.FLAG_COLORS == constants.MARKER_COLORS
    assert constants.VERSION_TYPE_IDS == {"local": 0, "remote": 1}


def test_api_constant_primes_lazy_constants_and_keeps_zero():
    h = Handle(lazy=("EXPORT_OTIO",))
    assert resolve.api_constant(h, "EXPORT_OTIO") == 15.0 and h.primed
    assert resolve.api_constant(Handle(), "COMPOSITE_NORMAL") == 0.0  # falsy, not missing


def test_api_constant_missing_raises_version_error():
    with pytest.raises(ResolveVersionTooOld, match="NORMALIZE_AUDIO_SET_LEVEL"):
        resolve.api_constant(Handle(), "NORMALIZE_AUDIO_SET_LEVEL_X")


# --- paths (R-013) -----------------------------------------------------------


@pytest.fixture
def darwin(monkeypatch, tmp_path):
    monkeypatch.setattr(resolve, "_system", lambda: "darwin")
    monkeypatch.setattr(resolve, "_running_bundle", lambda: None)
    monkeypatch.delenv("RESOLVE_SCRIPT_API", raising=False)
    monkeypatch.delenv("RESOLVE_SCRIPT_LIB", raising=False)
    monkeypatch.setattr(
        resolve, "_DARWIN_SUPPORT_BASES", (str(tmp_path / "sys"), str(tmp_path / "user"))
    )
    monkeypatch.setattr(resolve, "_darwin_bundles", lambda: [])
    return tmp_path


def _module(root: Path) -> Path:
    modules = root / "Modules"
    modules.mkdir(parents=True)
    (modules / "DaVinciResolveScript.py").write_text("")
    return modules


def test_module_found_under_both_support_spellings_and_the_user_copy(darwin):
    assert resolve._resolve_module_path() is None
    user = _module(darwin / "user" / "Developer" / "Scripting")
    assert resolve._resolve_module_path() == str(user)
    spelled = _module(darwin / "sys" / "Support" / "Developer" / "Scripting")
    assert resolve._resolve_module_path() == str(spelled)  # system before per-user


def test_empty_directory_loses_to_a_real_module(darwin):
    (darwin / "sys" / "Developer" / "Scripting" / "Modules").mkdir(
        parents=True
    )  # uninstall leftover
    real = _module(darwin / "user" / "Developer" / "Scripting")
    assert resolve._resolve_module_path() == str(real)


def test_module_inside_an_app_bundle(darwin, monkeypatch):
    app = darwin / "DaVinci Resolve Studio.app"
    real = _module(app / "Contents" / "Resources" / "Developer" / "Scripting")
    monkeypatch.setattr(resolve, "_darwin_bundles", lambda: [str(app)])
    assert resolve._resolve_module_path() == str(real)


def test_user_override_wins_and_is_never_overwritten(darwin, monkeypatch):
    _module(darwin / "sys" / "Developer" / "Scripting")
    mine = _module(darwin / "elsewhere")
    monkeypatch.setenv("RESOLVE_SCRIPT_API", str(darwin / "elsewhere"))
    assert resolve._resolve_module_path() == str(mine)
    monkeypatch.setenv("RESOLVE_SCRIPT_API", str(darwin / "does-not-exist"))
    assert resolve._resolve_module_path() != str(mine)  # a missing override is skipped, not forced


def test_lib_prefers_override_then_module_neighbour_then_bundle(darwin, monkeypatch):
    app = darwin / "R.app"
    lib = app / "Contents" / "Libraries" / "Fusion" / "fusionscript.so"
    lib.parent.mkdir(parents=True)
    lib.write_text("")
    monkeypatch.setattr(resolve, "_darwin_bundles", lambda: [str(app)])
    assert resolve._resolve_lib_path() == str(lib)
    modules = _module(darwin / "sys" / "Developer" / "Scripting")
    (modules / "fusionscript.so").write_text("")
    assert resolve._resolve_lib_path() == str(modules / "fusionscript.so")
    other = darwin / "mine.so"
    other.write_text("")
    monkeypatch.setenv("RESOLVE_SCRIPT_LIB", str(other))
    assert resolve._resolve_lib_path() == str(other)


# --- edition and version (R-014) ---------------------------------------------


class Edition:
    def __init__(self, product=None, is_studio=None, version="21.2.1.7"):
        self.product, self.is_studio, self.version = product, is_studio, version

    def GetProductName(self):  # noqa: N802
        if self.product is Exception:
            raise RuntimeError("bridge")
        return self.product

    def GetVersionString(self):  # noqa: N802
        return self.version

    def IsStudio(self):  # noqa: N802
        return self.is_studio


@pytest.mark.parametrize(
    "handle,raises",
    [
        (Edition("DaVinci Resolve", is_studio=False), True),
        (Edition("DaVinci Resolve Studio", is_studio=True), False),
        (Edition("DaVinci Resolve", is_studio=None), True),  # IsStudio silent: product name decides
        (Edition("DaVinci Resolve Studio", is_studio=None), False),
        (Edition(Exception, is_studio=None), False),  # cannot tell is not 'free'
        (Edition("", is_studio=None), False),
    ],
)
def test_check_edition(handle, raises):
    if raises:
        with pytest.raises(StudioRequired):
            resolve._check_edition(handle)
    else:
        resolve._check_edition(handle)


def test_resolve_version_orders_as_tuple(monkeypatch):
    monkeypatch.setattr(resolve, "get_resolve", lambda: Edition("DaVinci Resolve Studio"))
    assert resolve.resolve_version() == (21, 2, 1)
    monkeypatch.setattr(resolve, "get_resolve", lambda: Edition("x", version="21.0.0b.20"))
    assert resolve.resolve_version() == (21, 0, 0)
    assert resolve.resolve_build().key < resolve.parse_build("21.0.0")  # a beta orders below GA
    monkeypatch.setattr(resolve, "get_resolve", lambda: None)
    assert resolve.resolve_version() is None


# --- media pool lookups (R-016) ----------------------------------------------


class Clip:
    def __init__(self, name, uid):
        self.name, self.uid = name, uid

    def GetName(self):  # noqa: N802
        return self.name

    def GetUniqueId(self):  # noqa: N802
        return self.uid


class Folder:
    def __init__(self, name, clips=(), subs=(), uid=None):
        self.name, self.clips, self.subs, self.uid = name, list(clips), list(subs), uid or name

    def GetName(self):  # noqa: N802
        return self.name

    def GetClipList(self):  # noqa: N802
        return self.clips

    def GetSubFolderList(self):  # noqa: N802
        return self.subs

    def GetUniqueId(self):  # noqa: N802
        return self.uid


@pytest.fixture
def pool():
    mov, wav, mov2 = (
        Clip("A001.mov", "id-mov"),
        Clip("A001.wav", "id-wav"),
        Clip("A001.mov", "id-mov2"),
    )
    day1 = Folder("Day1", [mov2], uid="f-day1")
    footage = Folder("Footage", [wav], [day1], uid="f-footage")
    other = Folder("Other", [], [Folder("Day1", uid="f-other-day1")], uid="f-other")
    return Folder("Master", [mov], [footage, other], uid="f-root")


def test_collect_clips_does_not_overwrite_and_warns(pool, caplog):
    with caplog.at_level(logging.WARNING, logger="cutmaster-ai"):
        found = resolve._collect_clips_recursive(pool)
    assert found["A001.mov"].GetUniqueId() == "id-mov"  # first wins, not the last
    assert found["A001.wav"].GetUniqueId() == "id-wav"
    assert found["A001"].GetUniqueId() == "id-mov"
    assert "id-mov2" in caplog.text and "not unique" in caplog.text


def test_find_clip_and_by_name_log_other_matches(pool, caplog):
    class MP:
        def GetRootFolder(self):  # noqa: N802
            return pool

    assert resolve._find_clip(pool, "id-mov2").GetName() == "A001.mov"
    assert resolve._find_clip(pool, "nope") is None
    with caplog.at_level(logging.WARNING, logger="cutmaster-ai"):
        assert resolve._find_clip_by_name(MP(), "A001.mov").GetUniqueId() == "id-mov"
    assert "id-mov2" in caplog.text
    assert resolve._find_clip_by_name(MP(), "A001.wav").GetUniqueId() == "id-wav"
    assert resolve._find_clip_by_name(MP(), "missing") is None


def test_find_bin_accepts_the_printed_path_and_refuses_the_root(pool):
    assert resolve._find_bin(pool, "Footage/Day1").GetUniqueId() == "f-day1"
    assert resolve._find_bin(pool, "Master/Footage/Day1").GetUniqueId() == "f-day1"  # was None
    assert resolve._find_bin(pool, "Master") is None
    assert resolve._find_bin(pool, "Master", allow_root=True) is pool
    assert resolve._find_bin(pool, "Nope") is None
    # a name two bins share: first in depth-first order, as before
    assert resolve._find_bin(pool, "Day1").GetUniqueId() == "f-day1"


def test_enumerate_bins_keeps_its_shape(pool):
    rows = resolve._enumerate_bins(pool)
    assert rows[0] == {"path": "Master", "clip_count": 1}
    assert {"path": "Master/Footage/Day1", "clip_count": 1} in rows
    assert resolve._enumerate_bins(pool, "X")[0]["path"] == "X/Master"


# --- config (R-019, R-020) and plugins (R-023) -------------------------------


def test_handshake_reports_our_version_and_instructions_fit():
    assert config.mcp.version == cutmaster_ai.__version__

    from fastmcp import Client

    async def go():
        async with Client(config.mcp) as client:
            return client.initialize_result

    init = asyncio.run(go())
    assert init.serverInfo.version == cutmaster_ai.__version__
    text = init.instructions
    assert len(text) < 4096
    assert "DaVinci Resolve Studio" in text[:512] and "Fusion" in text
    assert "CUTMASTER_SAFE_MODE" in text and "CUTMASTER_DISABLE_CODE_EXECUTION" in text
    assert "v18.5" not in text and "no scripting API" not in text


def test_registration_wrapper_keeps_lane_values_and_tolerates_unclassified(caplog):
    mcp = config._ClassifiedFastMCP("t")

    @mcp.tool(annotations={"idempotentHint": True}, title="Mine")
    def cutmaster_add_thing() -> str:
        return ""

    @mcp.tool("cutmaster_get_other")
    def other() -> str:
        return ""

    with caplog.at_level(logging.WARNING, logger="cutmaster-ai"):

        @mcp.tool
        def cutmaster_frobnicate_widgets() -> str:
            return ""

    tools = {t.name: t for t in asyncio.run(mcp.list_tools())}
    assert tools["cutmaster_add_thing"].title == "Mine"
    assert tools["cutmaster_add_thing"].annotations.idempotentHint is True
    assert tools["cutmaster_add_thing"].annotations.readOnlyHint is False
    assert tools["cutmaster_get_other"].annotations.readOnlyHint is True
    assert tools["cutmaster_frobnicate_widgets"].annotations is None
    assert "cutmaster_frobnicate_widgets" in caplog.text


def test_plugin_with_unannotated_tool_gets_one_warning(monkeypatch, caplog):
    from dataclasses import dataclass

    @dataclass
    class EP:
        name: str
        target: object

        def load(self):
            return self.target

    def register(mcp):
        @mcp.tool
        def cutmaster_get_plugin_thing() -> str:  # classified by its verb: annotated
            return ""

        @mcp.tool
        def zork() -> str:  # no class: stays bare
            return ""

    monkeypatch.setattr(
        plugins,
        "entry_points",
        lambda group: [EP("p", register)] if group == plugins.TOOLS_GROUP else [],
    )
    server = config._ClassifiedFastMCP("t")
    with caplog.at_level(logging.WARNING):
        assert plugins.discover_tools(server) == ["p"]
    warnings = [r.getMessage() for r in caplog.records if r.name == "cutmaster-ai.plugins"]
    assert (
        len(warnings) == 1
        and "zork" in warnings[0]
        and "cutmaster_get_plugin_thing" not in warnings[0]
    )
    plugins._registered[plugins.TOOLS_GROUP] = []


# --- resources (R-021) -------------------------------------------------------


def test_resource_call_turns_typed_failures_into_json_with_a_code():
    @resources.resource_call
    def boom():
        raise NoDatabaseAttached("no library")

    out = json.loads(boom())
    assert out["code"] == NoDatabaseAttached.code and "no library" in out["error"]


def test_resource_call_holds_the_gate_only_when_it_is_on(monkeypatch):
    held = []

    class Gate:
        def __enter__(self):
            held.append(1)

        def __exit__(self, *a):
            held.append(0)

    monkeypatch.setattr(resources.resolve_gate, "hold", lambda label: Gate())

    @resources.resource_call
    def ok():
        return "x"

    monkeypatch.delenv("CUTMASTER_GATE", raising=False)
    assert ok() == "x" and held == []
    monkeypatch.setenv("CUTMASTER_GATE", "1")
    assert ok() == "x" and held == [1, 0]


def test_doctor_resource_is_registered_and_returns_checks():
    uris = {str(r.uri) for r in asyncio.run(config.mcp.list_resources())}
    assert {"resolve://doctor", "resolve://version"} <= uris
    out = json.loads(resources.resource_doctor())
    assert isinstance(out["checks"], list) and "ok" in out
