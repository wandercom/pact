"""Read-only file evidence for certification of planned components."""

from __future__ import annotations

import hashlib
import os
import stat
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, TypedDict

import yaml

from pact.project import (
    FileFingerprint,
    ImplementationChanged,
    ImplementationFiles,
    ProjectManager,
    _fingerprint,
    implementation_files,
)


_WORKER_FILES = {name.lower(): name for name in (".agent_output.json", "DONE.txt")}
_AUDIT_FILES = ("analysis.json", "checklist.json", "standards.json", "design.json")


class CertificationInventory(TypedDict):
    """SHA-256 digests keyed by path relative to each owning repository."""

    code: dict[str, str]
    audit: dict[str, str]
    missing: dict[str, list[str]]


@contextmanager
def _open_input(root: Path, path: Path, expected: FileFingerprint) -> Iterator[BinaryIO]:
    """Read the indexed file through its owning root without following links."""
    def opener(name: str, flags: int) -> int:
        # A parent can become a link during discovery, before the fingerprint
        # is taken. Open each segment relative to the last pinned directory.
        relative = Path(name).relative_to(root)
        directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        parent = os.open(root, directory_flags)
        try:
            for part in relative.parts[:-1]:
                child = os.open(part, directory_flags, dir_fd=parent)
                os.close(parent)
                parent = child
            return os.open(relative.name, flags | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        finally:
            os.close(parent)

    with open(path, "rb", opener=opener) as source:
        def verify() -> None:
            if _fingerprint(os.fstat(source.fileno())) != expected:
                raise ImplementationChanged(f"Certification input changed: {path}")

        verify()
        try:
            yield source
        finally:
            verify()


def _hash_files(root: Path, files: ImplementationFiles) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for path, expected in sorted(files.items()):
        with _open_input(root, path, expected) as source:
            relative = path.relative_to(root).as_posix()
            hashes[relative] = hashlib.file_digest(source, "sha256").hexdigest()
    return hashes


def _same_entry(path: Path, canonical: Path) -> bool:
    """Match filesystem aliases without folding distinct spellings together."""
    if path == canonical:
        return True
    if len(path.parts) != len(canonical.parts):
        return False
    try:
        return os.path.samestat(path.lstat(), canonical.lstat())
    except (FileNotFoundError, NotADirectoryError):
        return False


def _relative_to(path: Path, root: Path) -> Path | None:
    """Allow the filesystem to preserve a different spelling of the root."""
    if path.is_relative_to(root):
        return path.relative_to(root)
    prefix = Path(*path.parts[:len(root.parts)])
    return path.relative_to(prefix) if _same_entry(prefix, root) else None


def _test_extension(project: ProjectManager) -> str:
    """Match select_test_files without reopening pact.yaml for each suite."""
    if not project.config_path.exists():
        return ".py"
    # Resolve an existing link once, then pin the target through _open_input.
    relative = _relative_to(project.config_path.resolve(strict=True), project.project_dir)
    if relative is None:
        raise ValueError("pact.yaml resolves outside the project directory")
    config = project.project_dir / relative
    info = config.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("pact.yaml must be a regular file inside the project directory")
    with _open_input(project.project_dir, config, _fingerprint(info)) as source:
        raw = yaml.safe_load(source) or {}
    language = raw.get("language")
    if language == "typescript":
        return ".test.ts"
    if language == "rust":
        return ".rs"
    return ".py"


def _implementation_inputs(
    project: ProjectManager, src: Path, component_dirs: set[Path],
) -> ImplementationFiles:
    if not src.is_dir():
        return {}

    # A nested audit checkout owns its subtree. If the roots overlap, only
    # exclude the audit artifacts that ProjectManager places alongside code.
    excluded_dirs: tuple[Path, ...] = ()
    audit = project.audit_root
    shared = _same_entry(src, audit)
    if project.has_audit_repo and _relative_to(audit, project.project_dir / "src") is not None:
        audit_dirs = (
            audit / "tests", audit / "contracts", audit / "decomposition", audit / "certification",
        )
        if shared:
            excluded_dirs = audit_dirs
        elif _relative_to(audit, src) is not None:
            excluded_dirs = (audit,)
        elif any(_relative_to(src, directory) is not None for directory in audit_dirs):
            return {}

    indexed = implementation_files(src, project.project_dir)
    files: ImplementationFiles = {}
    for relative, expected in indexed.items():
        path = src / relative
        if any(_relative_to(path.parent, directory) is not None for directory in excluded_dirs):
            continue
        # Interactive workers write both files directly in their component.
        # Planned IDs can be nested, and a fixture can share a worker filename.
        name = path.name.lower()
        output = _WORKER_FILES.get(name)
        if shared and path.parent == src and name in _AUDIT_FILES:
            output = name
        if output:
            in_component = path.parent in component_dirs or any(
                _same_entry(path.parent, directory) for directory in component_dirs
            )
            # A separately listed hard link still has its own path.
            canonical = relative.with_name(output)
            if in_component and (
                relative == canonical
                or (canonical not in indexed and _same_entry(path, src / canonical))
            ):
                continue
        # A __pycache__ directory can also contain importable source.
        if relative.suffix.lower() in (".pyc", ".pyo"):
            continue
        _, _, size, _, _ = expected
        if size == 0 and name == ".gitkeep":
            continue
        files[path] = expected
    return files


def _test_fingerprint(path: Path) -> FileFingerprint | None:
    """Accept only regular files, with no links in the audit path."""
    try:
        if not path.parent.is_dir() or path.parent.resolve() != path.parent:
            return None
        info = path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    if not stat.S_ISREG(info.st_mode):
        return None
    return _fingerprint(info)


def _index_inputs(
    project: ProjectManager, planned: list[str], test_ext: str,
) -> tuple[ImplementationFiles, ImplementationFiles, dict[str, list[str]]]:
    code: ImplementationFiles = {}
    audit: ImplementationFiles = {}
    missing: dict[str, list[str]] = {}
    components: dict[str, Path] = {}
    for cid in planned:
        component = Path(cid)
        if (
            not component.parts or component.is_absolute()
            or ".." in component.parts or "\0" in cid
        ):
            raise ValueError(f"Invalid component ID: {cid!r}")
        # impl_src_dir() would create a missing implementation directory.
        components[cid] = project.project_dir / "src" / component

    component_dirs = set(components.values())
    for cid, src in components.items():
        absent: list[str] = []
        sources = _implementation_inputs(project, src, component_dirs)
        code.update(sources)
        if not sources:
            absent.append("implementation")

        tests = project.audit_root / "tests" / cid
        for kind, path in (
            ("visible", tests / f"contract_test{test_ext}"),
            ("goodhart", tests / "goodhart" / f"goodhart_test{test_ext}"),
        ):
            expected = _test_fingerprint(path)
            if expected is None:
                absent.append(kind)
            else:
                audit[path] = expected

        if absent:
            missing[cid] = absent

    return code, audit, missing


def build_certification_inventory(
    project: ProjectManager,
    component_ids: Iterable[str],
) -> CertificationInventory:
    """Hash implementation files and the canonical visible and Goodhart tests.

    The code map excludes nested audit repos, Pact worker output, Python
    bytecode and empty .gitkeep placeholders.
    The audit map uses canonical test paths even when a synced copy or suite
    metadata is present in the code repository.

    Only incomplete components appear in ``missing``, with one or more of
    ``implementation``, ``visible`` and ``goodhart``. Read errors propagate.
    A mismatch between the indexes taken before and after hashing raises
    ``ImplementationChanged`` so callers can retry.
    """
    if isinstance(component_ids, str):
        component_ids = (component_ids,)

    planned = sorted(set(component_ids))
    test_ext = _test_extension(project) if planned else ""
    code, audit, missing = _index_inputs(project, planned, test_ext)
    inventory: CertificationInventory = {
        "code": _hash_files(project.project_dir, code),
        "audit": _hash_files(project.audit_root, audit),
        "missing": missing,
    }

    # Descriptor checks alone miss additions and changes after a file was read.
    if _index_inputs(project, planned, test_ext) != (code, audit, missing):
        raise ImplementationChanged("Certification inputs changed during scan")
    return inventory
