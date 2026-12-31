"""Read-only coverage of planned contracts and test sources, independent of test runs."""

from __future__ import annotations

import os
import stat
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from io import TextIOWrapper
from pathlib import Path
from tokenize import detect_encoding
from typing import Literal

import yaml

from pact.project import FileFingerprint, ProjectManager, _fingerprint
from pact.schemas import DecompositionTree
from pact.sync import _VISIBLE_TEST_FILES, _regular_files

_VISIBLE_NAMES = _VISIBLE_TEST_FILES + ("interface.json",)
_Version = tuple[FileFingerprint, int]
_Reason = Literal[
    "missing_plan", "empty_plan", "invalid_component_id", "missing", "not_file",
    "blank", "unreadable", "symlink", "unverified_link", "aliased_directory", "changed",
]


@dataclass(frozen=True)
class PlannedEvidenceFinding:
    """A coverage problem without file contents or exception text."""
    component_id: str | None
    kind: Literal["plan", "config", "contracts", "contract_tests", "goodhart_tests"]
    reason: _Reason


class _Problem(Exception):
    """Only fixed diagnostic codes may leave the reader."""

    def __init__(self, reason: _Reason) -> None:
        super().__init__(reason)
        self.reason = reason


def _identity(info: os.stat_result) -> tuple[int, int]:
    return info.st_dev, info.st_ino


def _version(info: os.stat_result) -> _Version:
    # A link added during the check invalidates an earlier visible-only count.
    return _fingerprint(info), info.st_nlink


@contextmanager
def _open_checked(
    name: str, parent: int | None, *, kind: Literal["file", "directory", "ancestor"] = "file",
) -> Iterator[int]:
    """Pin an entry without following links and check its identity across the read."""
    info = None
    try:
        info = os.lstat(name, dir_fd=parent)
        if stat.S_ISLNK(info.st_mode):
            raise _Problem("symlink")
        expected_type = stat.S_ISREG if kind == "file" else stat.S_ISDIR
        if not expected_type(info.st_mode):
            raise _Problem("not_file")

        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        if kind != "file":
            flags |= os.O_DIRECTORY
        fd = os.open(name, flags, dir_fd=parent)
        try:
            # Unrelated changes in a shared ancestor such as /tmp are harmless.
            stamp = _identity if kind == "ancestor" else _version
            expected = stamp(info)
            if stamp(os.fstat(fd)) != expected:
                raise _Problem("changed")
            yield fd
            if (
                stamp(os.fstat(fd)) != expected
                or stamp(os.lstat(name, dir_fd=parent)) != expected
            ):
                raise _Problem("changed")
        finally:
            os.close(fd)
    except FileNotFoundError as exc:
        raise _Problem("missing" if info is None else "changed") from exc
    except (OSError, UnicodeError) as exc:
        raise _Problem("unreadable") from exc


@contextmanager
def _open_root(path: Path) -> Iterator[int]:
    # O_NOFOLLOW protects only the last segment of each open.
    with ExitStack() as stack:
        parent = None
        for name in path.parts[:-1]:
            parent = stack.enter_context(_open_checked(name, parent, kind="ancestor"))
        with _open_checked(path.parts[-1], parent, kind="directory") as root:
            yield root


class _EvidenceDirectories:
    """Remember every directory entry across components and the verification pass."""

    def __init__(self) -> None:
        self.versions: dict[tuple[int, int, str], _Version] = {}
        self.owners: dict[tuple[int, int], str] = {}

    @contextmanager
    def open(self, root: int, *parts: str, cid: str | None = None) -> Iterator[int]:
        with ExitStack() as stack:
            fd = root
            info = os.fstat(fd)
            for name in parts:
                key = (info.st_dev, info.st_ino, name)
                fd = stack.enter_context(_open_checked(name, fd, kind="directory"))
                info = os.fstat(fd)
                current = _version(info)
                if self.versions.setdefault(key, current) != current:
                    raise _Problem("changed")
            # Check the actual directory, including aliases on case-folding volumes.
            if cid is not None and self.owners.setdefault(_identity(info), cid) != cid:
                raise _Problem("aliased_directory")
            yield fd


@contextmanager
def _test_extension(project: ProjectManager, root: int) -> Iterator[str]:
    """Keep the code project's language selection stable through both passes."""
    with ExitStack() as stack:
        try:
            parent = root
            if project.project_dir != project.audit_root:
                parent = stack.enter_context(_open_root(project.project_dir))
            fd = stack.enter_context(_open_checked(project.config_path.name, parent))
        except _Problem as exc:
            if exc.reason != "missing":
                raise
            yield ".py"
            return

        try:
            with open(fd, encoding="utf-8", closefd=False) as stream:
                raw = yaml.safe_load(stream)
        except (ValueError, yaml.YAMLError, RecursionError) as exc:
            raise _Problem("unreadable") from exc
        if raw is None:
            raw = {}
        if not isinstance(raw, dict) or not isinstance(raw.get("language", "python"), str):
            raise _Problem("unreadable")
        yield ".test.ts" if raw.get("language") == "typescript" else ".py"


def _visible_links(root: int) -> set[_Version]:
    """Require every link to have a known visible name, including archive copies."""
    links: dict[_Version, set[tuple[int, int, str]]] = {}
    # Unreadable subtrees cannot contribute to the count. Independent files
    # whose links are all accounted for elsewhere remain verifiable.
    for _, _, files, fd in os.fwalk(".", dir_fd=root):
        if not files:
            continue
        directory = os.fstat(fd)
        for name, info in _regular_files(fd, _VISIBLE_NAMES, onerror=lambda error: None):
            if info.st_nlink > 1:
                entries = links.setdefault(_version(info), set())
                # A moved directory may be visited twice during one walk.
                entries.add((directory.st_dev, directory.st_ino, name))
    return {
        (stamp, count) for (stamp, count), entries in links.items()
        if len(entries) == count
    }


def _check_components(
    root: int, tree: DecompositionTree, extension: str,
    directories: _EvidenceDirectories, check_file: Callable[[str, int, str], None],
) -> list[PlannedEvidenceFinding]:
    findings = []
    for cid in tree.nodes:
        path = Path(cid)
        if (
            not cid.strip() or not path.parts or path.is_absolute()
            or ".." in path.parts or "\0" in cid
        ):
            findings.append(PlannedEvidenceFinding(cid, "plan", "invalid_component_id"))
            continue

        try:
            with directories.open(root, "contracts", *path.parts, cid=cid) as contracts:
                check_file(cid, contracts, "interface.json")
        except _Problem as exc:
            findings.append(PlannedEvidenceFinding(cid, "contracts", exc.reason))

        visible: _Reason | None = None
        hidden: _Reason | None = None
        try:
            # Both suites must belong to this same open component directory.
            with directories.open(root, "tests", *path.parts, cid=cid) as tests:
                try:
                    check_file(cid, tests, f"contract_test{extension}")
                except _Problem as exc:
                    visible = exc.reason
                try:
                    with directories.open(tests, "goodhart") as goodhart:
                        check_file(cid, goodhart, f"goodhart_test{extension}")
                except _Problem as exc:
                    hidden = exc.reason
        except _Problem as exc:
            visible = hidden = exc.reason
        if visible:
            findings.append(PlannedEvidenceFinding(cid, "contract_tests", visible))
        if hidden:
            findings.append(PlannedEvidenceFinding(cid, "goodhart_tests", hidden))
    return findings


def _check_text(fd: int, name: str) -> None:
    """Decode the entire pinned file, including Python's optional coding declaration."""
    try:
        with open(fd, "rb", closefd=False) as source:
            encoding = "utf-8"
            if name.endswith(".py"):
                encoding, _ = detect_encoding(source.readline)
                source.seek(0)
            blank = True
            with TextIOWrapper(source, encoding=encoding) as stream:
                while chunk := stream.read(64 * 1024):
                    if not chunk.isspace():
                        blank = False
    except (SyntaxError, LookupError, UnicodeError) as exc:
        raise _Problem("unreadable") from exc
    if blank:
        raise _Problem("blank")


def _check_sources(
    project: ProjectManager, root: int, tree: DecompositionTree,
) -> list[PlannedEvidenceFinding]:
    directories = _EvidenceDirectories()
    links: set[_Version] | None = None
    observed: dict[tuple[str, str], _Version] = {}

    def read(cid: str, parent: int, name: str) -> None:
        nonlocal links
        with _open_checked(name, parent) as fd:
            info = os.fstat(fd)
            if info.st_nlink > 1 and name in _VISIBLE_NAMES:
                if links is None:
                    links = _visible_links(root)
                if _version(info) not in links:
                    raise _Problem("unverified_link")
            _check_text(fd, name)
            observed[cid, name] = _version(info)

    # An earlier file can be edited in place during a later read without
    # changing its directory. Recheck metadata before accepting the plan,
    # without keeping a descriptor open per file or rereading the sources.
    def verify(cid: str, parent: int, name: str) -> None:
        try:
            current = os.lstat(name, dir_fd=parent)
        except OSError as exc:
            raise _Problem("changed") from exc
        if _version(current) != observed[cid, name]:
            raise _Problem("changed")

    try:
        with _test_extension(project, root) as extension:
            for check_file in (read, verify):
                findings = _check_components(root, tree, extension, directories, check_file)
                if findings:
                    return findings
    except _Problem as exc:
        return [PlannedEvidenceFinding(None, "config", exc.reason)]
    return []


def check_planned_evidence(project: ProjectManager) -> list[PlannedEvidenceFinding]:
    """Check contracts and both test sources for every tree key in plan order.

    Project-wide plan and config findings have no component ID. A clean list
    establishes file coverage only. The checker never runs tests or returns
    their contents.
    """
    try:
        with (
            _open_root(project.audit_root) as root,
            _open_checked("decomposition", root, kind="directory") as decomposition,
            _open_checked("tree.json", decomposition) as plan,
        ):
            with open(plan, encoding="utf-8", closefd=False) as stream:
                tree = DecompositionTree.model_validate_json(stream.read())
            if not tree.nodes:
                return [PlannedEvidenceFinding(None, "plan", "empty_plan")]
            return _check_sources(project, root, tree)
    except _Problem as exc:
        reason: _Reason = "missing_plan" if exc.reason == "missing" else exc.reason
    except (ValueError, RecursionError):
        reason = "unreadable"
    return [PlannedEvidenceFinding(None, "plan", reason)]
