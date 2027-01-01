"""Permissions on visible tests copied from the audit repo to the code repo.

The shared _sync helper checks the audit snapshot and the bytes of each copy.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from tests.test_sync_visible_renames import (
    METADATA,
    RUST,
    SOURCE,
    TYPESCRIPT,
    _suite,
    _sync,
    project as project,
)


def _audit_file(project, cid, name, data, mode):
    path = project.audit_root / "tests" / cid / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    path.chmod(mode)
    return path


@pytest.mark.parametrize("cid,language,name,data,mode,expected", [
    ("fern", "python", SOURCE, b"def test_fern(): assert True\r\n", 0o644, 0o444),
    ("reed", "python", METADATA, _suite("reed").model_dump_json().encode(), 0o660, 0o440),
    ("clay", "python", "emission_test.py", b"def test_emission(): assert True\n", 0o755, 0o555),
    ("sage", "python", "test_suite.json", _suite("sage").model_dump_json().encode(), 0o640, 0o440),
    ("ivy", "typescript", "contract_test.ts", TYPESCRIPT.encode(), 0o666, 0o444),
    ("pine", "rust", "contract_test.rs", RUST, 0o750, 0o550),
    ("birch", "rust", "emission_test.rs", RUST, 0o705, 0o505),
], ids=["fern", "reed", "clay", "sage", "ivy", "pine", "birch"])
def test_code_sync_removes_only_write_bits(project, cid, language, name, data, mode, expected):
    project.config_path.write_text(f"audit_mode: code\nlanguage: {language}\n")
    source = _audit_file(project, cid, name, data, mode)
    _sync(project, {cid: (name,)})
    copy = project.project_dir / "tests" / cid / name
    assert stat.S_IMODE(source.stat().st_mode) == mode
    assert stat.S_IMODE(copy.stat().st_mode) == expected


def test_code_sync_replaces_read_only_copy(project):
    project.config_path.write_text("audit_mode: code\n")
    first = _suite("ash").generated_code.encode()
    source = _audit_file(project, "ash", SOURCE, first, 0o644)
    copy = project.dev_test_code_path("ash")
    _sync(project, {"ash": (SOURCE,)})
    assert stat.S_IMODE(source.stat().st_mode) == 0o644
    first_mode = stat.S_IMODE(copy.stat().st_mode)

    replacement = source.with_name("next.py")
    replacement.write_text(_suite("ash", 2).generated_code)
    replacement.chmod(0o600)
    replacement.replace(source)
    with copy.open("rb") as previous:
        _sync(project, {"ash": (SOURCE,)})
        assert previous.read() == first
    assert stat.S_IMODE(source.stat().st_mode) == 0o600
    assert (first_mode, stat.S_IMODE(copy.stat().st_mode)) == (0o444, 0o400)


def test_code_sync_protects_both_typescript_files(project):
    project.config_path.write_text("audit_mode: code\nlanguage: typescript\n")
    contract = _audit_file(project, "elm", "contract_test.test.ts", TYPESCRIPT.encode(), 0o664)
    emission = project.save_emission_test("elm", 'test("emission", () => {});\n')
    emission.chmod(0o664)
    _sync(project, {"elm": ("contract_test.test.ts", "emission_test.test.ts")})
    for source in (contract, emission):
        copy = project.project_dir / "tests" / "elm" / source.name
        assert stat.S_IMODE(source.stat().st_mode) == 0o664, source
        assert stat.S_IMODE(copy.stat().st_mode) == 0o444, copy


def test_code_sync_removes_all_write_bits_before_publication(project, monkeypatch):
    project.config_path.write_text("audit_mode: code\n")
    source = _audit_file(project, "moss", SOURCE, _suite("moss").generated_code.encode(), 0o766)
    copy = project.dev_test_code_path("moss")
    staged_modes = set()

    def watch(rename):
        def publish(src, dst, **kwargs):
            if Path(dst) == copy:
                staged_modes.add(stat.S_IMODE(Path(src).stat().st_mode))
            return rename(src, dst, **kwargs)

        return publish

    monkeypatch.setattr(os, "replace", watch(os.replace))
    monkeypatch.setattr(os, "rename", watch(os.rename))
    _sync(project, {"moss": (SOURCE,)})
    assert staged_modes == {0o544}
    assert stat.S_IMODE(source.stat().st_mode) == 0o766
    assert stat.S_IMODE(copy.stat().st_mode) == 0o544


def test_unconfigured_sync_keeps_writable_copy_for_retry(project):
    data = _suite("oak").generated_code.encode()
    source = _audit_file(project, "oak", SOURCE, data, 0o664)
    copy = project.dev_test_code_path("oak")
    _sync(project, {"oak": (SOURCE,)})
    assert stat.S_IMODE(copy.stat().st_mode) == 0o664
    copy.write_bytes(b"partial")
    assert source.read_bytes() == data
    _sync(project, {"oak": (SOURCE,)})
    assert stat.S_IMODE(source.stat().st_mode) == 0o664
    assert stat.S_IMODE(copy.stat().st_mode) == 0o664
