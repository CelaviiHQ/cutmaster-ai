"""L0-F-021: utils.paths (no Resolve needed)."""

import os
from pathlib import Path

import pytest

from cutmaster_ai.utils import paths


def test_is_within_table(tmp_path):
    (tmp_path / "tmp").mkdir()
    (tmp_path / "tmpdata").mkdir()
    assert paths.is_within(tmp_path / "tmp" / "a", tmp_path / "tmp")
    assert paths.is_within(tmp_path / "tmp", tmp_path / "tmp")
    assert not paths.is_within(tmp_path / "tmpdata" / "a", tmp_path / "tmp")  # prefix trap
    assert not paths.is_within(tmp_path / "tmp" / ".." / "tmpdata", tmp_path / "tmp")
    assert paths.is_within("/etc/hosts", "/")  # root: no '//' prefix bug
    assert paths.is_within("/etc/hosts", "/" + "/")
    assert not paths.is_within("a\x00b", "/")


def test_is_within_follows_symlink_escape(tmp_path):
    root = tmp_path / "root"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (root / "link").symlink_to(outside)
    assert not paths.is_within(root / "link" / "f", root)


def test_warn_policy_never_blocks(tmp_path, caplog):
    out = paths.confine_output_path(tmp_path / "x.mov", roots=[tmp_path / "nowhere"], policy="warn")
    assert out == str(tmp_path / "x.mov")
    assert "outside the allowed output roots" in caplog.text


def test_enforce_refuses_outside_and_symlink(tmp_path):
    root = tmp_path / "r"
    root.mkdir()
    with pytest.raises(paths.OutputPathRefused):
        paths.confine_output_path(tmp_path / "x", roots=[root], policy="enforce")
    target = tmp_path / "t"
    target.write_text("x")
    link = root / "l"
    link.symlink_to(target)
    with pytest.raises(paths.OutputPathRefused):
        paths.confine_output_path(root / "l", roots=[tmp_path], policy="enforce")
    assert paths.confine_output_path(root / "ok.mov", roots=[root], policy="enforce")


def test_enforce_refuses_hard_link(tmp_path):
    a = tmp_path / "a"
    a.write_text("x")
    os.link(a, tmp_path / "b")
    with pytest.raises(paths.OutputPathRefused):
        paths.confine_output_path(a, roots=[tmp_path], policy="enforce")


def test_policy_from_env(monkeypatch):
    monkeypatch.delenv("CUTMASTER_OUTPUT_POLICY", raising=False)
    assert paths.output_policy() == "warn"
    monkeypatch.setenv("CUTMASTER_OUTPUT_POLICY", "enforce")
    assert paths.output_policy() == "enforce"


def test_default_roots_include_env_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("CUTMASTER_OUTPUT_DIR", str(tmp_path))
    assert str(tmp_path) in paths.default_output_roots()


@pytest.mark.parametrize("bad", ["", ".", "..", "a/b", "a\\b", "a:b", "a\x00b", "é"])
def test_safe_id_filename_rejects(bad):
    with pytest.raises(ValueError):
        paths.safe_id_filename(bad)


def test_safe_id_filename_accepts():
    assert paths.safe_id_filename("Take 1_a-b.v2") == "Take 1_a-b.v2"


def test_write_atomically(tmp_path):
    p = paths.write_atomically(tmp_path / "d" / "f.txt", "hi", secret=True)
    assert Path(p).read_text() == "hi"
    assert os.stat(p).st_mode & 0o077 == 0
    assert [f for f in os.listdir(tmp_path / "d")] == ["f.txt"]
    paths.write_atomically(p, b"new")
    assert Path(p).read_bytes() == b"new"
