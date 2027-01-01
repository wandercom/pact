"""Read-only inventory of implementation source and canonical test executables."""

from __future__ import annotations

import errno
import hashlib
import os
import stat
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Literal

import yaml

from pact.codebase_analyzer import _should_skip_dir
from pact.project import ProjectManager, _fingerprint

FileKind = Literal["implementation", "visible_test", "goodhart_test"]
_KINDS: tuple[FileKind, ...] = ("implementation", "visible_test", "goodhart_test")
_EXTENSIONS = {"typescript": ".ts", "javascript": ".js", "rust": ".rs"}
_AUDIT_DIRS = {"contracts", "tests", "decomposition", "certification"}
_ABSENT = {errno.ENOENT, errno.ENOTDIR, errno.ELOOP, errno.ENAMETOOLONG}
# Only source discovery needs to list directories. Known names need lookup access.
_SEARCH = getattr(os, "O_PATH", getattr(os, "O_SEARCH", os.O_RDONLY))


@dataclass(frozen=True)
class CertificationFile:
    """One regular file, with its full path relative to the owner's root."""
    component_id: str
    owner: Literal["code", "audit"]
    kind: FileKind
    path: str
    sha256: str


@dataclass(frozen=True)
class MissingCertificationFile:
    """One planned input for which no eligible regular file was found."""
    component_id: str
    kind: FileKind


@dataclass(frozen=True)
class CertificationFileInventory:
    """All discovered files and one missing record per absent component and kind."""
    files: tuple[CertificationFile, ...]
    missing: tuple[MissingCertificationFile, ...]


def _is_audit_directory(parent: int, name: str, audit_root: Path) -> bool:
    """Check ownership at descent, including newly published audit artifacts."""
    canonical = name.casefold()
    if canonical not in _AUDIT_DIRS:
        return False
    # The audit root itself can be created during source discovery.
    with _directory(audit_root) as audit:
        if audit is None or not os.path.samestat(os.fstat(parent), os.fstat(audit)):
            return False
        if name == canonical:
            return True
        # Other spellings count only if this volume aliases them.
        try:
            return os.path.samestat(
                os.lstat(name, dir_fd=parent), os.lstat(canonical, dir_fd=audit),
            )
        except FileNotFoundError:
            return False


@contextmanager
def _directory(
    path: Path,
    *,
    dir_fd: int | None = None,
    exclude_audit: Path | None = None,
    scan: bool = False,
) -> Iterator[int | None]:
    """Open one segment at a time so O_NOFOLLOW also covers every parent."""
    flags = os.O_DIRECTORY | os.O_NOFOLLOW
    fd = None
    try:
        for index, part in enumerate(path.parts):
            parent = dir_fd if fd is None else fd
            if parent is not None and exclude_audit is not None:
                if _is_audit_directory(parent, part, exclude_audit):
                    yield None
                    return
            access = os.O_RDONLY if scan and index == len(path.parts) - 1 else _SEARCH
            try:
                previous, fd = fd, os.open(part, access | flags, dir_fd=parent)
            except OSError as exc:
                if exc.errno not in _ABSENT:
                    raise
                yield None
                return
            if previous is not None:
                os.close(previous)
        yield fd
    finally:
        if fd is not None:
            os.close(fd)


@contextmanager
def _regular_file(
    dir_fd: int, path: Path, *, require_regular: bool = False,
) -> Iterator[BinaryIO | None]:
    """Open only the basename under its checked parent. Keep the path for errors."""
    try:
        info = os.lstat(path.name, dir_fd=dir_fd)
    except OSError as exc:
        if exc.errno not in _ABSENT:
            raise
        yield None
        return
    if not stat.S_ISREG(info.st_mode):
        if require_regular:
            raise ValueError(f"{path} must be a regular file (symlinks are unsupported)")
        yield None
        return

    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    try:
        fd = os.open(path.name, flags, dir_fd=dir_fd)
    except OSError as exc:
        if exc.errno not in _ABSENT:
            raise
        if require_regular:
            raise OSError(f"File changed before reading: {path}") from exc
        yield None
        return

    try:
        expected = _fingerprint(info)
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode) or _fingerprint(opened) != expected:
            raise OSError(f"File changed before reading: {path}")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            yield stream
        if _fingerprint(os.fstat(fd)) != expected:
            raise OSError(f"File changed while reading: {path}")
    finally:
        os.close(fd)


def _digest(dir_fd: int, path: Path) -> str | None:
    with _regular_file(dir_fd, path) as stream:
        if stream is None:
            return None
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _language(code_fd: int | None) -> str:
    # ProjectManager.language reopens pact.yaml by path. Take one no-follow
    # snapshot for both source discovery and the two executable names.
    if code_fd is not None:
        with _regular_file(code_fd, Path("pact.yaml"), require_regular=True) as stream:
            if stream is not None:
                language = (yaml.safe_load(stream) or {}).get("language")
                if isinstance(language, str):
                    return language
    return "python"


def _is_source_name(name: str, language: str) -> bool:
    ext = _EXTENSIONS.get(language, ".py")
    if not name.endswith(ext) or name.startswith("test_") or name.endswith(f"_test{ext}"):
        return False
    if language in ("typescript", "javascript"):
        return not name.endswith((f".test{ext}", f".spec{ext}", ".d.ts"))
    return True


def _is_source_directory(name: str, language: str) -> bool:
    if _should_skip_dir(name) or name.startswith("test"):
        return False
    return language != "rust" or name != "target"


def _implementation_files(
    code_fd: int,
    cid: str,
    language: str,
    audit_root: Path,
) -> Iterator[CertificationFile]:
    # Mirror discover_source_files without resolving or walking through links.
    if not all(_is_source_directory(part, language) for part in Path(cid).parts):
        return
    pending = [Path("src") / cid]
    while pending:
        directory = pending.pop()
        with _directory(directory, dir_fd=code_fd, exclude_audit=audit_root, scan=True) as fd:
            if fd is None:
                continue
            with os.scandir(fd) as entries:
                for entry in entries:
                    name = entry.name
                    if entry.is_dir(follow_symlinks=False):
                        if _is_source_directory(name, language):
                            pending.append(directory / name)
                    elif _is_source_name(name, language):
                        path = directory / name
                        digest = _digest(fd, path)
                        if digest is not None:
                            yield CertificationFile(
                                cid, "code", "implementation", path.as_posix(), digest,
                            )


def _test_files(audit_fd: int, cid: str, language: str) -> Iterator[CertificationFile]:
    # ProjectManager.test_code_path and goodhart_test_code_path use .py for
    # every language except TypeScript, including JavaScript and Rust.
    ext = ".test.ts" if language == "typescript" else ".py"
    tests = Path("tests") / cid
    paths: dict[FileKind, Path] = {
        "visible_test": tests / f"contract_test{ext}",
        "goodhart_test": tests / "goodhart" / f"goodhart_test{ext}",
    }
    for kind, path in paths.items():
        with _directory(path.parent, dir_fd=audit_fd) as fd:
            if fd is None:
                continue
            digest = _digest(fd, path)
            if digest is not None:
                yield CertificationFile(cid, "audit", kind, path.as_posix(), digest)


def _safe_component_id(cid: str) -> bool:
    path = Path(cid)
    if not cid.strip() or not path.parts or path.is_absolute() or ".." in path.parts:
        return False
    try:
        return b"\x00" not in os.fsencode(cid)
    except UnicodeEncodeError:
        return False


def collect_certification_files(
    project: ProjectManager,
    planned_component_ids: Iterable[str],
) -> CertificationFileInventory:
    """Inventory each planned component once, without creating or running anything.

    A single string names one component. Blank, absolute or escaping IDs have
    all three inputs missing. Files are ordered by plan, then by relative path.
    A missing pact.yaml defaults to Python. A symlink or other non-regular
    configuration raises ValueError because the language cannot be determined.
    Read errors propagate instead of returning a partial inventory.
    """
    if isinstance(planned_component_ids, str):
        planned_component_ids = (planned_component_ids,)
    plan = dict.fromkeys(planned_component_ids)
    if not plan:
        return CertificationFileInventory((), ())

    files: list[CertificationFile] = []
    missing: list[MissingCertificationFile] = []
    audit_root = project.audit_root
    with _directory(project.project_dir) as code_fd, _directory(audit_root) as audit_fd:
        language = _language(code_fd)
        for cid in plan:
            current: list[CertificationFile] = []
            if _safe_component_id(cid):
                if code_fd is not None:
                    current.extend(_implementation_files(code_fd, cid, language, audit_root))
                if audit_fd is not None:
                    current.extend(_test_files(audit_fd, cid, language))
            files.extend(sorted(current, key=lambda file: file.path))
            present = {file.kind for file in current}
            missing.extend(
                MissingCertificationFile(cid, kind) for kind in _KINDS if kind not in present
            )

    return CertificationFileInventory(tuple(files), tuple(missing))
