"""L0-F-038: doctor with faked probes (no Resolve needed)."""

import json
import struct

from cutmaster_ai import doctor
from cutmaster_ai.utils import proc


class Fake(doctor.Probes):
    def __init__(self, **kw):
        self.kw = kw

    def system(self):
        return "Darwin"

    def python(self):
        return {
            "version": (3, 12, 1),
            "machine": "arm64",
            "bits": 64,
            "executable": "/venv/bin/python",
        }

    def environ(self):
        return self.kw.get("env", {})

    def exists(self, path):
        return path in self.kw.get("files", set())

    def read_text(self, path):
        return self.kw.get("texts", {}).get(path)

    def macho_archs(self, path):
        return self.kw.get("archs", ["x86_64", "arm64"])

    def ps(self):
        return self.kw.get("ps", "")

    def ps_args(self, pid):
        return self.kw.get("args")

    def responsive(self, timeout=8.0):
        return self.kw.get("probe", {"responsive": None})

    def which(self, name):
        return self.kw.get("tools", {}).get(name)

    def run(self, cmd, timeout=15):
        return proc.ProcResult(cmd, 0, "")

    def find_spec(self, m):
        return False

    def pkg_version(self, d):
        return "3.4.0"

    def requirement(self, d):
        return None

    def writable_dir(self, p):
        return True

    def optional(self, d):
        return None

    def client_configs(self):
        return self.kw.get("clients", [])


def by_name(checks):
    return {c.name: c for c in checks}


def test_wrong_architecture_fails_with_fix():
    lib = doctor.LIB_CANDIDATES[0]
    c = by_name(doctor.run_checks(Fake(files={lib}, archs=["x86_64"])))
    assert (
        c["python architecture"].status == doctor.FAIL and "x86_64" in c["python architecture"].fix
    )


def test_no_resolve_installed_and_not_running():
    c = by_name(doctor.run_checks(Fake()))
    assert c["scripting module"].status == doctor.FAIL
    assert c["resolve process"].status == doctor.WARN


def test_process_detection_and_headless():
    ps = "  42 /Applications/DaVinci Resolve/DaVinci Resolve.app/Contents/MacOS/Resolve\n 43 /x/IOXPC"
    c = by_name(doctor.run_checks(Fake(ps=ps, args="/x/Resolve -nogui")))
    assert "headless, -nogui" in c["resolve process"].detail
    c = by_name(doctor.run_checks(Fake(ps=ps, args=None)))
    assert "not readable" in c["resolve process"].detail  # unknown, never False


RUNNING = "  42 /Applications/DaVinci Resolve/DaVinci Resolve.app/Contents/MacOS/Resolve\n"


def test_a_running_resolve_that_never_answers_is_a_fail_with_a_way_out():
    probe = {"responsive": False, "hung": True, "seconds": 8.0, "build": None, "error": "x"}
    c = by_name(doctor.run_checks(Fake(ps=RUNNING, probe=probe)))
    row = c["resolve answers scripting"]
    assert row.status == doctor.FAIL and "force-quit" in row.fix
    probe = {"responsive": True, "hung": False, "seconds": 0.4, "build": "21.2.1.7", "error": None}
    c = by_name(doctor.run_checks(Fake(ps=RUNNING, probe=probe)))
    assert c["resolve answers scripting"].status == doctor.OK
    c = by_name(doctor.run_checks(Fake(ps="")))  # not running: no probe row
    assert "resolve answers scripting" not in c


def test_scripting_mode_zero_fails():
    texts = {doctor.CONFIG_DAT: "System.Scripting.Mode = 0\n"}
    c = by_name(doctor.run_checks(Fake(texts=texts)))
    assert c["external scripting"].status == doctor.FAIL


def test_bare_python3_in_client_config_warns():
    cfg = json.dumps({"mcpServers": {"cutmaster-ai": {"command": "python3"}}})
    f = Fake(clients=[("cursor", "/c.json", "mcpServers")], texts={"/c.json": cfg})
    c = by_name(doctor.run_checks(f))
    assert c["client config: cursor"].status == doctor.WARN


def test_python_313_warns_32bit_fails():
    class P313(Fake):
        def python(self):
            return {"version": (3, 13, 0), "machine": "arm64", "bits": 32, "executable": "/p"}

    c = by_name(doctor.run_checks(P313()))
    assert c["python version"].status == doctor.WARN and c["python bitness"].status == doctor.FAIL


def test_api_key_values_never_in_report():
    checks = doctor.run_checks(Fake(env={"GEMINI_API_KEY": "sekret-value"}))
    assert "sekret-value" not in doctor.format_report(checks)
    assert "GEMINI_API_KEY" in doctor.format_report(checks)


def test_macho_fat_parse(tmp_path):
    fat = struct.pack(">II", 0xCAFEBABE, 2)
    fat += struct.pack(">IIIII", 0x01000007, 3, 0, 0, 0) + struct.pack(
        ">IIIII", 0x0100000C, 0, 0, 0, 0
    )
    p = tmp_path / "lib"
    p.write_bytes(fat)
    assert doctor.macho_archs(str(p)) == ["x86_64", "arm64"]
    q = tmp_path / "thin"
    q.write_bytes(struct.pack("<II", 0xFEEDFACF, 0x0100000C))
    assert doctor.macho_archs(str(q)) == ["arm64"]
    r = tmp_path / "txt"
    r.write_text("hello world")
    assert doctor.macho_archs(str(r)) is None


def test_main_json_offline_and_exit_code(monkeypatch, capsys):
    monkeypatch.setattr(
        doctor,
        "run_checks",
        lambda: [doctor.Check("a", "ok", "x"), doctor.Check("b", "fail", "y", "do z")],
    )
    assert doctor.main(["--json"]) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["ok"] is False and data["checks"][1]["fix"] == "do z"
    monkeypatch.setattr(doctor, "run_checks", lambda: [doctor.Check("a", "warn", "x")])
    assert doctor.main([]) == 0


def test_checks_never_raise_when_probe_crashes():
    class Boom(Fake):
        def ps(self):
            raise RuntimeError("x")

    assert any(c.name == "doctor" for c in doctor.run_checks(Boom()))
