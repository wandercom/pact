"""Project directory lifecycle — init, load, save, resume.

The project directory is the unit of work. All project knowledge is visible
in the project tree. Only ephemeral per-run state lives in .pact/:

  proj/
  ├── task.md
  ├── sops.md
  ├── pact.yaml
  ├── design.md
  ├── design.json                        # Structured design document
  ├── standards.json                     # Global standards
  ├── tasks.json                         # Task list
  ├── analysis.json                      # Cross-artifact analysis
  ├── checklist.json                     # Requirements checklist
  ├── TASKS.md                           # Rendered task list
  ├── decomposition/                     # Decomposition artifacts
  │   ├── tree.json
  │   ├── decisions.json
  │   ├── interview.json
  │   └── pitch.json
  ├── contracts/<component_id>/          # Interface specs + history
  │   ├── interface.json
  │   ├── interface.py (or .ts)
  │   └── history/<timestamp>.json
  ├── src/<component_id>/                # Implementations + glue
  │   └── <component_id>.py (or .ts)
  ├── tests/<component_id>/              # Contract tests + Goodhart tests
  │   ├── contract_test.py (or .test.ts)
  │   ├── contract_test_suite.json
  │   └── goodhart/
  │       ├── goodhart_test_suite.json
  │       └── goodhart_test.py (or .test.ts)
  ├── learnings/                         # Accumulated learnings
  │   └── learnings.jsonl
  └── .pact/                             # Ephemeral run state only
      ├── state.json
      ├── audit.jsonl
      ├── budget.json
      ├── contracts/<component_id>/
      │   └── research.json
      ├── implementations/<component_id>/
      │   ├── research.json
      │   ├── plan.json
      │   ├── metadata.json
      │   ├── test_results.json
      │   └── attempts/
      └── compositions/<parent_id>/
          └── test_results.json
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import filecmp
import io
import json
import logging
import os
import shutil
import stat
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory, mkstemp
from typing import TYPE_CHECKING, Callable
from uuid import uuid4

import yaml

if TYPE_CHECKING:
    from pact.schemas import ArtifactMetadata

from pact.config import (
    EnvironmentSpec,
    ProjectConfig,
    load_global_config,
    load_project_config,
    resolve_environment,
)
from pact.contracts import ContractMap
from pact.schemas import (
    CertificationArtifact,
    ComponentContract,
    ContractTestSuite,
    DecompositionTree,
    DesignDocument,
    InterviewResult,
    InterviewVersion,
    RunState,
)

logger = logging.getLogger(__name__)

PACT_DIR = ".pact"
STATE_FILE = "state.json"
AUDIT_FILE = "audit.jsonl"

_GITATTRIBUTES_CONTENT = """\
# Pact-generated artifacts — collapsed in GitHub PRs
# Human inputs: task.md, sops.md, pact.yaml, design.md
# Human deliverables: src/**

# Decomposition artifacts
decomposition/*.json linguist-generated=true

# Contracts and interface stubs
contracts/**/interface.json linguist-generated=true
contracts/**/interface.py linguist-generated=true
contracts/**/interface.ts linguist-generated=true
contracts/**/history/*.json linguist-generated=true

# Test suites (generated from contracts)
tests/**/contract_test_suite.json linguist-generated=true
tests/**/contract_test.py linguist-generated=true
tests/**/contract_test.test.ts linguist-generated=true
tests/**/goodhart/goodhart_test_suite.json linguist-generated=true
tests/**/goodhart/goodhart_test.py linguist-generated=true
tests/**/goodhart/goodhart_test.test.ts linguist-generated=true
tests/smoke/test_*.py linguist-generated=true

# Project metadata (auto-generated after decomposition)
standards.json linguist-generated=true
tasks.json linguist-generated=true
TASKS.md linguist-generated=true
design.json linguist-generated=true
analysis.json linguist-generated=true
checklist.json linguist-generated=true
"""


FileFingerprint = tuple[int, int, int, int, int]
ImplementationFiles = dict[Path, FileFingerprint]


class InterviewConflict(RuntimeError):
    """The interview changed after this writer took its snapshot."""

    def __init__(self, message: str = "Interview conflict — the draft changed. Please retry.") -> None:
        super().__init__(message)


class ImplementationChanged(OSError):
    """The opened file no longer matches the implementation we scanned."""


def _fingerprint(info: os.stat_result) -> FileFingerprint:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def implementation_files(
    root: Path, project_dir: Path, *, directories: list[Path] | None = None,
) -> ImplementationFiles:
    """Index only regular files in the project, without traversing links."""
    if not root.is_relative_to(project_dir) or ".." in root.parts:
        raise ValueError(f"Implementation outside project: {root}")

    files: ImplementationFiles = {}
    pending = [root]
    while pending:
        directory = pending.pop()
        if directory.resolve() != directory:
            continue
        try:
            entries = os.scandir(directory)
        except FileNotFoundError:
            # Attempts may lack src, and empty folders can vanish before descent.
            if directory.exists():
                raise
            continue
        if directories is not None and directory != root:
            directories.append(directory)
        with entries:
            for entry in entries:
                path = Path(entry.path)
                if entry.is_dir(follow_symlinks=False):
                    pending.append(path)
                elif entry.is_file(follow_symlinks=False):
                    info = entry.stat(follow_symlinks=False)
                    if stat.S_ISREG(info.st_mode):
                        files[path.relative_to(root)] = _fingerprint(info)
    return files


@contextlib.contextmanager
def open_implementation_file(path: Path, expected: FileFingerprint, mode: str):
    """Check the actual descriptor even if a swapped parent is restored."""
    def opener(name: str, flags: int) -> int:
        return os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK)

    with io.open(path, mode, opener=opener) as stream:
        def verify() -> None:
            if _fingerprint(os.fstat(stream.fileno())) != expected:
                raise ImplementationChanged(f"Implementation file changed: {path}")

        verify()
        try:
            yield stream
        finally:
            verify()


def _copy_implementation(root: Path, destination: Path, files: ImplementationFiles) -> None:
    """Copy only the indexed files and their parent directories."""
    included = set(files)
    for name in files:
        included.update(name.parents)

    def ignore(directory: str, names: list[str]) -> set[str]:
        parent = Path(directory).relative_to(root)
        return {name for name in names if parent / name not in included}

    def copy_file(src: str, dst: str) -> None:
        path = Path(src)
        expected = files[path.relative_to(root)]
        with open_implementation_file(path, expected, "rb") as source:
            with open(dst, "xb") as target:
                shutil.copyfileobj(source, target)
            shutil.copystat(src, dst, follow_symlinks=False)

    shutil.copytree(root, destination, symlinks=True, ignore=ignore, copy_function=copy_file)


def _clear_archived_files(
    root: Path, archived: Path, files: ImplementationFiles, directories: list[Path],
) -> None:
    """Retire only published files, leaving concurrent additions and edits live."""
    retired_links: set[FileFingerprint] = set()
    for name, expected in files.items():
        path = root / name
        # Move the candidate aside before deleting so a replacement at the
        # live name cannot be unlinked between the identity check and removal.
        held = root.parent / f".pact-{uuid4().hex}"
        try:
            if path.resolve() != path:
                continue
            info = path.lstat()
            current = _fingerprint(info)
            # Unlinking a sibling changes ctime on every remaining hard link.
            # Only accept that difference after retiring a matching name.
            if current != expected and (
                expected not in retired_links or current[:-1] != expected[:-1]
            ):
                continue
            path.rename(held)
        except FileNotFoundError:
            continue

        # Renaming can change ctime. Check the remaining identity fields
        # and the published bytes, restoring a raced edit without clobbering
        # another writer's new file at the original name.
        unchanged = False
        try:
            unchanged = (
                _fingerprint(held.lstat())[:-1] == expected[:-1]
                and filecmp.cmp(held, archived / name, shallow=False)
            )
        finally:
            if not unchanged:
                os.link(held, path, follow_symlinks=False)
            held.unlink()
        if unchanged and info.st_nlink > 1:
            retired_links.add(expected)

    # Only prune empty folders seen before publication, children first.
    for directory in reversed(directories):
        try:
            if directory.resolve() == directory:
                directory.rmdir()
        except OSError as exc:
            if exc.errno not in (errno.ENOENT, errno.ENOTEMPTY, errno.EEXIST):
                raise


class ProjectManager:
    """Manages project directory lifecycle."""

    def __init__(self, project_dir: str | Path, audit_dir: str | Path | None = None) -> None:
        self.project_dir = Path(project_dir).resolve()
        self._audit_dir = Path(audit_dir).resolve() if audit_dir else None

        # Audit-owned artifacts redirect to audit_dir when set
        audit_root = self._audit_dir or self.project_dir
        self._visible_contracts_dir = audit_root / "contracts"
        self._visible_tests_dir = audit_root / "tests"
        self._decomp_dir = audit_root / "decomposition"

        # Code-owned artifacts — always in project_dir
        self._visible_src_dir = self.project_dir / "src"
        self._learnings_dir = self.project_dir / "learnings"

        # Synced tests: read-only copy of visible tests in code repo
        self._synced_tests_dir = self.project_dir / "tests" if self._audit_dir else None

        # Ephemeral run state — always in project_dir
        self._pact_dir = self.project_dir / PACT_DIR
        self._contracts_dir = self._pact_dir / "contracts"
        self._impl_dir = self._pact_dir / "implementations"
        self._comp_dir = self._pact_dir / "compositions"

    # ── Language ───────────────────────────────────────────────────

    @property
    def language(self) -> str:
        """Project language from pact.yaml config. Defaults to 'python'."""
        cfg = self.load_config()
        return cfg.language

    # ── Audit Separation ──────────────────────────────────────────

    @property
    def audit_root(self) -> Path:
        """Root for audit-owned artifacts. Falls back to project_dir."""
        return self._audit_dir or self.project_dir

    @property
    def has_audit_repo(self) -> bool:
        """Whether this project uses a separate audit repo."""
        return self._audit_dir is not None

    @property
    def synced_tests_dir(self) -> Path | None:
        """Read-only test copy in code repo. None if no audit separation."""
        return self._synced_tests_dir

    def dev_test_code_path(self, component_id: str) -> Path:
        """Test path for development use by coding agent.

        In audit-separated mode: returns synced copy in code repo.
        In single-repo mode: returns the canonical test path.
        """
        if self._synced_tests_dir:
            ext = ".test.ts" if self.language in ("typescript", "javascript") else ".py"
            return self._synced_tests_dir / component_id / f"contract_test{ext}"
        return self.test_code_path(component_id)

    @property
    def certification_dir(self) -> Path:
        d = self.audit_root / "certification"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save_certification(self, cert: CertificationArtifact) -> Path:
        path = self.certification_dir / "certification.json"
        path.write_text(cert.model_dump_json(indent=2))
        return path

    def load_certification(self) -> CertificationArtifact | None:
        path = self.certification_dir / "certification.json"
        if not path.exists():
            return None
        return CertificationArtifact.model_validate_json(path.read_text())

    # ── Paths ──────────────────────────────────────────────────────

    @property
    def task_path(self) -> Path:
        return self.project_dir / "task.md"

    @property
    def sops_path(self) -> Path:
        return self.project_dir / "sops.md"

    @property
    def config_path(self) -> Path:
        return self.project_dir / "pact.yaml"

    @property
    def design_path(self) -> Path:
        return self.project_dir / "design.md"

    @property
    def state_path(self) -> Path:
        return self._pact_dir / STATE_FILE

    @property
    def audit_path(self) -> Path:
        return self._pact_dir / AUDIT_FILE

    @property
    def tree_path(self) -> Path:
        return self._decomp_dir / "tree.json"

    @property
    def interview_path(self) -> Path:
        return self._decomp_dir / "interview.json"

    @property
    def tasks_json_path(self) -> Path:
        return self.project_dir / "tasks.json"

    @property
    def tasks_md_path(self) -> Path:
        return self.project_dir / "TASKS.md"

    @property
    def analysis_path(self) -> Path:
        return self.audit_root / "analysis.json"

    @property
    def checklist_path(self) -> Path:
        return self.audit_root / "checklist.json"

    @property
    def standards_path(self) -> Path:
        return self.audit_root / "standards.json"

    # ── Archive ────────────────────────────────────────────────────

    # Files that pact writes during init (human inputs + generated metadata).
    _ARCHIVABLE_FILES = [
        "task.md", "sops.md", "pact.yaml", "build_spec.yaml", "design.md",
        "design.json", "tasks.json", "TASKS.md",
        "analysis.json", "checklist.json", "standards.json",
    ]

    @property
    def archive_dir(self) -> Path:
        """Archive directory: .pact/archive/ under the project directory."""
        return self._pact_dir / "archive"

    def archive_existing(self) -> list[tuple[Path, Path]]:
        """Archive existing artifacts into .pact/archive/<slug>/.

        Returns list of (original, archived) path pairs.
        """
        from pact.archive import archive_artifacts

        subdir, archived = archive_artifacts(
            self.project_dir,
            self._ARCHIVABLE_FILES,
            archive_base=self.archive_dir,
            slug_source_priority=["task.md", "pact.yaml"],
        )
        if archived:
            logger.info(
                "Archived %d artifact(s) to %s/",
                len(archived), subdir.name if subdir else "?",
            )
            for orig, dest in archived:
                logger.info("  %s", orig.name)
        return archived

    def load_previous_context(self) -> dict[str, str]:
        """Load artifact contents from the most recent archived session.

        Returns dict mapping filename to content, or empty dict if none.
        """
        from pact.archive import load_archived_artifacts

        return load_archived_artifacts(self.archive_dir)

    # ── Init ───────────────────────────────────────────────────────

    def init(self, budget: float = 10.00) -> None:
        """Scaffold a new project directory.

        If artifacts from a previous session exist, they are archived
        into ``.pact/archive/<slug>/`` before fresh templates are written.
        """
        self.project_dir.mkdir(parents=True, exist_ok=True)

        # Archive existing artifacts before scaffolding fresh templates
        self.archive_existing()

        # Audit-owned directories (in audit_dir when separated, else project_dir)
        self._visible_contracts_dir.mkdir(parents=True, exist_ok=True)
        self._visible_tests_dir.mkdir(parents=True, exist_ok=True)
        self._decomp_dir.mkdir(parents=True, exist_ok=True)

        # Code-owned directories — always in project_dir
        self._visible_src_dir.mkdir(exist_ok=True)
        self._learnings_dir.mkdir(exist_ok=True)

        # Synced tests directory in code repo (when audit-separated)
        if self._synced_tests_dir:
            self._synced_tests_dir.mkdir(exist_ok=True)

        # Certification directory (in audit root)
        if self._audit_dir:
            (self._audit_dir / "certification").mkdir(parents=True, exist_ok=True)

        # Ephemeral run state directories
        self._pact_dir.mkdir(exist_ok=True)
        self._contracts_dir.mkdir(exist_ok=True)
        self._impl_dir.mkdir(exist_ok=True)
        self._comp_dir.mkdir(exist_ok=True)

        # Write fresh templates (files were archived above if they existed)
        self.task_path.write_text(
            "# Task\n\n"
            "Describe your task here.\n\n"
            "## Context\n\n"
            "Any relevant context, constraints, or requirements.\n"
        )

        self.sops_path.write_text(
            "# Operating Procedures\n\n"
            "## Tech Stack\n"
            "- Language: Python 3.12+\n"
            "- Testing: pytest\n\n"
            "## Standards\n"
            "- Type annotations on all public functions\n"
            "- Prefer composition over inheritance\n\n"
            "## Verification\n"
            "- All functions must have at least one test\n"
            "- Tests must be runnable without external services\n"
            "- No task is done until its contract tests pass\n\n"
            "## Preferences\n"
            "- Prefer stdlib over third-party libraries\n"
            "- Keep files under 300 lines\n"
        )

        config = {
            "budget": budget,
            "plan_only": True,
            "readiness": {
                "operational_maturity": {"level": "standard", "controls": []},
                "security": {"level": "standard", "controls": []},
                "privacy": {"level": "basic", "controls": []},
                "compliance": {"level": "none", "controls": []},
                "gating": {"level": "standard", "controls": []},
                "testing": {"level": "standard", "controls": []},
                "monitoring": {"level": "basic", "controls": []},
                "notes": "",
            },
        }
        with open(self.config_path, "w") as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)

        self.design_path.write_text(
            "# Design Document\n\n"
            "*Auto-maintained by pact. Do not edit manually.*\n\n"
            "## Status: Not started\n"
        )

        from pact.readiness import default_build_spec, dump_build_spec

        (self.project_dir / "build_spec.yaml").write_text(
            dump_build_spec(default_build_spec()),
            encoding="utf-8",
        )

        gitattributes = self.project_dir / ".gitattributes"
        if not gitattributes.exists():
            gitattributes.write_text(_GITATTRIBUTES_CONTENT)

        logger.info("Initialized project: %s", self.project_dir)

    # ── Task & Config ──────────────────────────────────────────────

    def load_task(self) -> str:
        if not self.task_path.exists():
            raise FileNotFoundError(f"No task.md found in {self.project_dir}")
        return self.task_path.read_text()

    def load_sops(self) -> str:
        if not self.sops_path.exists():
            return ""
        return self.sops_path.read_text()

    def load_config(self) -> ProjectConfig:
        return load_project_config(self.project_dir)

    def test_environment(self) -> EnvironmentSpec:
        """Environment for contract test runs, from project then global config."""
        return resolve_environment(self.load_config(), load_global_config())

    # ── Cross-process file locking ─────────────────────────────────
    #
    # state.json and audit.jsonl are touched by every CLI invocation and
    # by the long-running daemon. Multiple `pact build`, `pact run`, and
    # `pact daemon` processes against the same project would otherwise
    # race on read-modify-write of state.json (last-write-wins → lost
    # progress) and on append to audit.jsonl (interleaved short writes
    # are atomic via POSIX O_APPEND, but flock makes it bulletproof for
    # larger entries and provides a single mental model).
    #
    # POSIX-only (fcntl). This codebase doesn't claim Windows support.

    def _lock_file(self, name: str) -> Path:
        """Sidecar lock file path used by ``_file_lock``."""
        return self._pact_dir / f".{name}.lock"

    @contextlib.contextmanager
    def _file_lock(
        self, name: str, *, dir_fd: int | None = None, held_fd: int | None = None,
    ):
        """Acquire an exclusive cross-process flock on a sidecar lock file.

        The lock file lives under ``.pact/`` and is created on demand.
        Releases on normal exit or exception. Blocks until acquired —
        callers should not hold the lock across long operations.
        """
        lock_path = self._lock_file(name)
        if dir_fd is None:
            self._pact_dir.mkdir(parents=True, exist_ok=True)
        flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
        path = lock_path if dir_fd is None else lock_path.name
        if dir_fd is not None:
            # A FIFO is run debris, and opening its write end can wait for a reader.
            try:
                if stat.S_ISFIFO(os.lstat(path, dir_fd=dir_fd).st_mode):
                    os.unlink(path, dir_fd=dir_fd)
            except FileNotFoundError:
                pass
        while True:
            with os.fdopen(os.open(path, flags, 0o666, dir_fd=dir_fd), "a") as lockf:
                fd = lockf.fileno()
                # A second open of the same inode would block on our own flock.
                if held_fd is not None and os.path.sameopenfile(held_fd, fd):
                    yield held_fd
                    return
                fcntl.flock(fd, fcntl.LOCK_EX)
                try:
                    # Cleanup may have detached a hardlink while we waited.
                    try:
                        current = os.lstat(path, dir_fd=dir_fd)
                    except FileNotFoundError:
                        continue
                    if not os.path.samestat(os.fstat(fd), current):
                        continue
                    yield fd
                    return
                finally:
                    fcntl.flock(fd, fcntl.LOCK_UN)

    def _atomic_write_text(self, path: Path, text: str) -> None:
        """Whole-file replace via temp + rename. Avoids torn reads.

        ``os.replace`` is atomic on POSIX, so concurrent readers see
        either the old or the new file — never a partial write.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        # Apply the existing access bits at creation, before writing any data.
        try:
            mode = path.stat().st_mode & 0o777
        except FileNotFoundError:
            mode = 0o666
        tmp = path.with_name(f".{uuid4().hex}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
        try:
            with os.fdopen(fd, "w") as f:
                f.write(text)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

    # ── Run State ──────────────────────────────────────────────────

    def has_state(self) -> bool:
        return self.state_path.exists()

    def load_state(self) -> RunState:
        if not self.state_path.exists():
            raise FileNotFoundError(f"No state file: {self.state_path}")
        return RunState.model_validate_json(self.state_path.read_text())

    def save_state(self, state: RunState) -> None:
        """Save state with atomic write under a cross-process flock.

        NOTE: this guards the *single* save against torn writes and makes
        concurrent saves serialize. It does NOT protect a load-modify-save
        sequence from racing a sibling process — for that, use
        ``update_state(updater_fn)``.
        """
        with self._file_lock("state"):
            self._atomic_write_text(
                self.state_path, state.model_dump_json(indent=2),
            )

    def update_state(self, updater: Callable[[RunState], None]) -> RunState:
        """Atomic read-modify-write transaction on state.json.

        Acquires the state flock, loads the current state, calls
        ``updater(state)`` to mutate it in place, then writes and
        releases. Cross-process safe: two concurrent ``update_state``
        calls serialize cleanly with no lost updates.

        Returns the post-update state.
        """
        with self._file_lock("state"):
            state = RunState.model_validate_json(self.state_path.read_text())
            updater(state)
            self._atomic_write_text(
                self.state_path, state.model_dump_json(indent=2),
            )
            return state

    def create_run(self) -> RunState:
        return RunState(
            id=uuid4().hex[:12],
            project_dir=str(self.project_dir),
            status="active",
            phase="interview",
            created_at=datetime.now().isoformat(),
        )

    def clear_state(self, include_deliverables: bool = False) -> None:
        """Remove all run state. Preserves task.md, sops.md, config.

        Args:
            include_deliverables: If True, also remove all project knowledge
                (contracts/, src/, tests/, decomposition/, learnings/,
                standards.json, tasks.json, analysis.json, checklist.json,
                design.json). Default False.
        """
        self._pact_dir.mkdir(parents=True, exist_ok=True)
        # Pin the directory before waiting so a replacement cannot redirect
        # lock creation, deletion, or recreation of the run directories.
        fd = os.open(self._pact_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            with (
                self._file_lock("state", dir_fd=fd) as state_fd,
                self._file_lock("audit", dir_fd=fd, held_fd=state_fd) as audit_fd,
            ):
                if not os.path.samestat(os.fstat(fd), self._pact_dir.lstat()):
                    raise OSError(f"State directory changed: {self._pact_dir}")
                # Match by identity even when the filesystem preserves a
                # different spelling. Never keep a sidecar linked to run data.
                shared = state_fd == audit_fd
                locks = [os.fstat(state_fd), os.fstat(audit_fd)]
                keep = [lock for lock in locks if lock.st_nlink == (2 if shared else 1)]
                for name in os.listdir(fd):
                    entry = os.lstat(name, dir_fd=fd)
                    if any(os.path.samestat(entry, lock) for lock in keep):
                        continue
                    if stat.S_ISDIR(entry.st_mode):
                        shutil.rmtree(name, dir_fd=fd)
                    else:
                        os.unlink(name, dir_fd=fd)
                if shared and keep:
                    # Future update callbacks must be able to lock audit while
                    # holding state. Leave the state inode in place for waiters.
                    os.unlink(self._lock_file("audit").name, dir_fd=fd)
                for directory in (self._contracts_dir, self._impl_dir, self._comp_dir):
                    os.mkdir(directory.name, dir_fd=fd)
        finally:
            os.close(fd)

        if include_deliverables:
            for d in (
                self._visible_contracts_dir, self._visible_src_dir,
                self._visible_tests_dir, self._decomp_dir, self._learnings_dir,
            ):
                if d.exists():
                    shutil.rmtree(d)
                d.mkdir(exist_ok=True)
            # Remove visible JSON files
            for f in (
                self.tasks_json_path, self.analysis_path, self.checklist_path,
                self.standards_path, self.project_dir / "design.json",
            ):
                if f.exists():
                    f.unlink()

    # ── Audit ──────────────────────────────────────────────────────

    def append_audit(self, action: str, detail: str = "", **kwargs: str) -> None:
        """Append an audit entry under a cross-process flock.

        POSIX ``O_APPEND`` already gives atomicity for writes ≤ PIPE_BUF
        (4 KB on macOS/Linux), so audit lines that fit a single line of
        JSON are safe without locking. The flock protects the few entries
        that may exceed PIPE_BUF (rare; structured kwargs are short) and
        gives a single, easy-to-reason-about contract.
        """
        self._pact_dir.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp": datetime.now().isoformat(),
            "action": action,
            "detail": detail,
            **kwargs,
        }
        with self._file_lock("audit"):
            with open(self.audit_path, "a") as f:
                f.write(json.dumps(entry) + "\n")

    def load_audit(self) -> list[dict]:
        if not self.audit_path.exists():
            return []
        entries = []
        with open(self.audit_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    entries.append(json.loads(line))
        return entries

    # ── Decomposition ──────────────────────────────────────────────

    @contextlib.contextmanager
    def _tree_lock(self):
        """Serialize membership changes in the shared decomposition directory."""
        fd = os.open(self._decomp_dir, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)

    @property
    def _component_ids_path(self) -> Path:
        return self._decomp_dir / "component_ids.json"

    def _read_component_ids(self) -> list[str] | None:
        path = self._component_ids_path
        try:
            if path.is_file():
                ids = json.loads(path.read_text())
                if isinstance(ids, list):
                    return [cid for cid in ids if isinstance(cid, str)]
        except (OSError, ValueError):
            pass
        return None

    def _remember_contract_ids(self, ids: set[str]) -> set[str]:
        """Keep published contract names independent of the replaceable tree."""
        path = self._decomp_dir / "contract_ids.json"

        def read() -> set[str] | None:
            if not path.exists():
                return set()
            if path.is_file():
                data = json.loads(path.read_text())
                if isinstance(data, dict) and data.keys() == {"pact_contract_ids"}:
                    names = data["pact_contract_ids"]
                    if isinstance(names, list) and all(isinstance(n, str) for n in names):
                        return set(names)
            return None  # An unrelated artifact must not be overwritten.

        cached: set[str] = set()
        try:
            existing = read()
            if existing is None:
                return cached
            cached = existing
            if ids <= cached or path.is_symlink():
                return cached
            self._decomp_dir.mkdir(parents=True, exist_ok=True)
            with self._tree_lock():
                # Merge with any publisher that finished while we waited.
                current = read()
                if current is None:
                    return cached
                # Case-insensitive saves can reuse an existing spelling.
                # Persist only names the directory scan would actually load.
                cached = current
                additions = (ids - cached).intersection(os.listdir(self._visible_contracts_dir))
                if additions:
                    cached.update(additions)
                    text = json.dumps({"pact_contract_ids": sorted(cached)})
                    self._atomic_write_text(path, text)
                return cached
        except (OSError, ValueError) as exc:
            logger.warning("Could not cache contract IDs for %s: %s", path, exc)
            return cached

    def _tree_component_ids(self) -> list[str] | None:
        try:
            tree = self.load_tree() if self.tree_path.is_file() else None
        except (OSError, ValueError):
            return None
        return list(tree.nodes) if tree is not None else None

    def _load_component_ids(self) -> list[str]:
        """Remember the latest readable tree, including pre-membership projects."""
        if not self._decomp_dir.is_dir():
            return []
        try:
            with self._tree_lock():
                ids = self._tree_component_ids()
                cached = self._read_component_ids()
                if ids is None:
                    return cached or []
                if ids != cached:
                    self._atomic_write_text(self._component_ids_path, json.dumps(ids))
                return ids
        except OSError as exc:
            # Read-only projects can still resolve against the live tree.
            logger.warning("Could not cache component IDs for %s: %s", self.tree_path, exc)
            ids = self._tree_component_ids()
            return ids if ids is not None else (self._read_component_ids() or [])

    def save_tree(self, tree: DecompositionTree) -> None:
        self._decomp_dir.mkdir(parents=True, exist_ok=True)
        document = tree.model_dump(mode="json")
        for component_id, node in tree.nodes.items():
            results = node.test_results
            if results is not None:
                # Keep the owner's actual supplied result fields, rather than
                # serializing model defaults as measurements. The marker also
                # distinguishes a complete explicit observation from the old
                # fully expanded shape, even when every counter is zero.
                observation_fields = {"total", "passed", "failed", "errors", "timestamp"}
                absent = observation_fields - results.model_fields_set
                recorded = results.model_dump(mode="json", exclude=absent)
                recorded["_pact_observation_fields_preserved"] = True
                document["nodes"][component_id]["test_results"] = recorded
        text = json.dumps(document, indent=2, ensure_ascii=False)
        ids = list(tree.nodes)
        with self._tree_lock():
            # Publish membership first so a new tree never lacks its fallback.
            previous = self._read_component_ids()
            try:
                if previous != ids:
                    self._atomic_write_text(self._component_ids_path, json.dumps(ids))
                self._atomic_write_text(self.tree_path.resolve(), text)
            except BaseException:
                # Either rename may already have happened. Match whichever tree
                # is visible, retaining the old fallback if it is unavailable.
                current = self._tree_component_ids()
                restore = previous if current is None else current
                if restore != self._read_component_ids():
                    if restore is None:
                        self._component_ids_path.unlink(missing_ok=True)
                    else:
                        self._atomic_write_text(self._component_ids_path, json.dumps(restore))
                raise

    def load_tree(self) -> DecompositionTree | None:
        if not self.tree_path.exists():
            return None
        raw = self.tree_path.read_text()
        tree = DecompositionTree.model_validate_json(raw)
        document = json.loads(raw)
        for component_id, node in tree.nodes.items():
            results = node.test_results
            if results is None:
                continue
            recorded = document["nodes"][component_id]["test_results"]
            if recorded.get("_pact_observation_fields_preserved") is True:
                continue
            # Older saves filled every field. A timestamp cannot prove which
            # counters were supplied. Retain nonzero values, but remove zero
            # counters from presence metadata (not from runtime model values),
            # so reading and saving that legacy tree cannot manufacture proof.
            if results.model_fields_set == set(type(results).model_fields):
                results.model_fields_set.difference_update(
                    field for field in ("total", "passed", "failed", "errors")
                    if getattr(results, field) == 0
                )
        return tree

    def interview_version(self) -> InterviewVersion:
        """Snapshot the exact destination and bytes, including an absent draft."""
        path = self.interview_path.resolve()
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            data = None
        return path, data

    def save_interview(
        self, result: InterviewResult, *, expected: InterviewVersion | None = None,
    ) -> None:
        """Commit one document if its original version is still current.

        Loaded drafts carry their own snapshot. Generation supplies the one
        taken before calling the agent, even when no interview existed.
        """
        path = self.interview_path.resolve()
        version = expected or result._source
        if version is None:
            # Without a read-time snapshot we can only create a new draft.
            # A detached revision must not resurrect a deleted interview.
            if result.revision:
                raise InterviewConflict()
            version = (path, None)
        destination, original = version
        if path != destination:
            raise InterviewConflict()

        # Stage edits separately so failed writes leave the caller's draft
        # retryable. Only the comparison and publication need the lock.
        saved = result.model_copy(update={
            "revision": uuid4().hex, "audited_answers": list(result.audited_answers),
        })
        saved.bind_questions()
        saved.audited_answers = saved.current_audits()
        data = saved.model_dump_json(indent=2).encode("utf-8")

        if original is None:
            path.parent.mkdir(parents=True, exist_ok=True)
        # The resolved directory survives atomic replacement and is shared
        # even when the writers have different project-local .pact locks.
        try:
            fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        except FileNotFoundError:
            raise InterviewConflict() from None
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            if (
                self.interview_version() != version
                or not os.path.samestat(os.fstat(fd), path.parent.stat())
            ):
                raise InterviewConflict()

            # Publish with the existing mode already set so shared readers
            # never see a private replacement, even briefly.
            temp_fd, name = mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
            try:
                with os.fdopen(temp_fd, "wb") as pending:
                    pending.write(data)
                    pending.flush()
                    if original is not None:
                        os.fchmod(pending.fileno(), stat.S_IMODE(path.stat().st_mode))
                    os.fsync(pending.fileno())
                os.replace(name, path)
            finally:
                Path(name).unlink(missing_ok=True)
        finally:
            os.close(fd)

        result.questions = saved.questions
        result.question_rows = saved.question_rows
        result.audited_answers = saved.audited_answers
        result.revision = saved.revision
        result._source = (path, data)

    def load_interview(self, version: InterviewVersion | None = None) -> InterviewResult | None:
        version = version or self.interview_version()
        _, data = version
        if data is None:
            return None
        result = InterviewResult.model_validate_json(data)
        result.audited_answers = result.current_audits()
        result._source = version
        return result

    def save_decisions(self, decisions: list[dict]) -> None:
        path = self._decomp_dir / "decisions.json"
        path.write_text(json.dumps(decisions, indent=2))

    def save_type_registry(self, registry) -> None:
        path = self._decomp_dir / "type_registry.json"
        path.write_text(registry.model_dump_json(indent=2))

    def load_type_registry(self):
        from pact.schemas import TypeRegistry
        path = self._decomp_dir / "type_registry.json"
        if not path.exists():
            return None
        return TypeRegistry.model_validate_json(path.read_text())

    # ── Contracts ──────────────────────────────────────────────────

    def contract_dir(self, component_id: str) -> Path:
        """Visible contract directory: contracts/<component_id>/."""
        d = self._visible_contracts_dir / component_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _internal_contract_dir(self, component_id: str) -> Path:
        """Ephemeral contract research: .pact/contracts/<component_id>/."""
        d = self._contracts_dir / component_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save_contract(self, contract: ComponentContract) -> Path:
        d = self.contract_dir(contract.component_id)
        path = d / "interface.json"
        self._atomic_write_text(path.resolve(), contract.model_dump_json(indent=2))
        if d.parent == self._visible_contracts_dir:
            self._remember_contract_ids({d.name})
        from pact.interface_stub import render_stub, render_stub_ts, render_stub_js, render_stub_rust
        _stub_ext_map = {"typescript": ".ts", "javascript": ".js", "rust": ".rs"}
        _stub_fn_map = {"typescript": render_stub_ts, "javascript": render_stub_js, "rust": render_stub_rust}
        stub_ext = _stub_ext_map.get(self.language, ".py")
        stub_fn = _stub_fn_map.get(self.language, render_stub)
        stub_path = d / f"interface{stub_ext}"
        stub_path.write_text(stub_fn(contract))
        # History alongside contract
        history = d / "history"
        history.mkdir(exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        (history / f"{ts}.json").write_text(contract.model_dump_json(indent=2))
        return path

    def load_contract(self, component_id: str) -> ComponentContract | None:
        path = self._visible_contracts_dir / component_id / "interface.json"
        try:
            if not path.is_file():
                return None
            return ComponentContract.model_validate_json(path.read_text())
        except Exception:
            # Corrupted (half-written) — treat as missing
            return None

    def load_all_contracts(self) -> dict[str, ComponentContract]:
        contracts = ContractMap()
        contracts.known_ids.update(self._load_component_ids())
        for d in self._visible_contracts_dir.glob("*"):
            if d.is_dir():
                # Certification can create empty directories for unrelated names.
                interface = d / "interface.json"
                if interface.exists(follow_symlinks=False) or any((d / "history").glob("*.json")):
                    contracts.known_ids.add(d.name)
                c = self.load_contract(d.name)
                if c:
                    contracts[d.name] = c
            elif d.is_symlink():
                # An offline legacy link may predate the cache. A corresponding
                # suite distinguishes it from a link unrelated to a component.
                suite = self._visible_tests_dir / d.name / "contract_test_suite.json"
                if suite.is_file():
                    contracts.known_ids.add(d.name)
        contracts.known_ids.update(self._remember_contract_ids(set(contracts)))
        return contracts

    # ── Test Suites ────────────────────────────────────────────────

    def save_test_suite(self, suite: ContractTestSuite) -> Path:
        visible_test_dir = self._visible_tests_dir / suite.component_id
        visible_test_dir.mkdir(parents=True, exist_ok=True)
        # JSON metadata alongside test code
        json_path = visible_test_dir / "contract_test_suite.json"
        json_path.write_text(suite.model_dump_json(indent=2))
        # Test code
        if suite.generated_code:
            test_ext = ".test.ts" if self.language == "typescript" else ".py"
            test_filename = f"contract_test{test_ext}"
            code_path = visible_test_dir / test_filename
            code_path.write_text(suite.generated_code)
        return json_path

    def load_test_suite(self, component_id: str) -> ContractTestSuite | None:
        path = self._visible_tests_dir / component_id / "contract_test_suite.json"
        if not path.exists():
            return None
        try:
            return ContractTestSuite.model_validate_json(path.read_text())
        except Exception:
            # Corrupted (half-written) — treat as missing
            return None

    def load_all_test_suites(self) -> dict[str, ContractTestSuite]:
        suites = {}
        if not self._visible_tests_dir.exists():
            return suites
        for d in self._visible_tests_dir.iterdir():
            if d.is_dir():
                s = self.load_test_suite(d.name)
                if s:
                    suites[d.name] = s
        return suites

    def test_code_path(self, component_id: str) -> Path:
        test_ext = ".test.ts" if self.language == "typescript" else ".py"
        return self._visible_tests_dir / component_id / f"contract_test{test_ext}"

    # ── Goodhart (Hidden) Test Suites ─────────────────────────────

    def save_goodhart_suite(self, suite: ContractTestSuite) -> Path:
        d = self._visible_tests_dir / suite.component_id / "goodhart"
        d.mkdir(parents=True, exist_ok=True)
        json_path = d / "goodhart_test_suite.json"
        json_path.write_text(suite.model_dump_json(indent=2))
        if suite.generated_code:
            test_ext = ".test.ts" if self.language == "typescript" else ".py"
            code_path = d / f"goodhart_test{test_ext}"
            code_path.write_text(suite.generated_code)
        return json_path

    def load_goodhart_suite(self, component_id: str) -> ContractTestSuite | None:
        path = self._visible_tests_dir / component_id / "goodhart" / "goodhart_test_suite.json"
        if not path.exists():
            return None
        return ContractTestSuite.model_validate_json(path.read_text())

    def load_all_goodhart_suites(self) -> dict[str, ContractTestSuite]:
        suites = {}
        if not self._visible_tests_dir.exists():
            return suites
        for d in self._visible_tests_dir.iterdir():
            if d.is_dir():
                s = self.load_goodhart_suite(d.name)
                if s:
                    suites[d.name] = s
        return suites

    def goodhart_test_code_path(self, component_id: str) -> Path:
        test_ext = ".test.ts" if self.language == "typescript" else ".py"
        return self._visible_tests_dir / component_id / "goodhart" / f"goodhart_test{test_ext}"

    # ── Emission Compliance Tests ─────────────────────────────────

    def save_emission_test(self, component_id: str, code: str) -> Path:
        """Save a generated emission compliance test for a component."""
        d = self._visible_tests_dir / component_id
        d.mkdir(parents=True, exist_ok=True)
        test_ext = ".test.ts" if self.language == "typescript" else ".py"
        path = d / f"emission_test{test_ext}"
        path.write_text(code)
        return path

    def emission_test_path(self, component_id: str) -> Path:
        test_ext = ".test.ts" if self.language == "typescript" else ".py"
        return self._visible_tests_dir / component_id / f"emission_test{test_ext}"

    # ── Implementations ────────────────────────────────────────────

    def impl_dir(self, component_id: str) -> Path:
        d = self._impl_dir / component_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def impl_src_dir(self, component_id: str) -> Path:
        """Visible implementation source: src/<component_id>/."""
        d = self._visible_src_dir / component_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save_impl_metadata(self, component_id: str, metadata: dict) -> None:
        path = self.impl_dir(component_id) / "metadata.json"
        path.write_text(json.dumps(metadata, indent=2, default=str))

    def save_impl_research(self, component_id: str, research: object) -> None:
        path = self.impl_dir(component_id) / "research.json"
        if hasattr(research, "model_dump_json"):
            path.write_text(research.model_dump_json(indent=2))
        else:
            path.write_text(json.dumps(research, indent=2, default=str))

    def save_impl_plan(self, component_id: str, plan: object) -> None:
        path = self.impl_dir(component_id) / "plan.json"
        if hasattr(plan, "model_dump_json"):
            path.write_text(plan.model_dump_json(indent=2))
        else:
            path.write_text(json.dumps(plan, indent=2, default=str))

    def save_test_results(self, component_id: str, results: object) -> None:
        path = self.impl_dir(component_id) / "test_results.json"
        if hasattr(results, "model_dump_json"):
            path.write_text(results.model_dump_json(indent=2))
        else:
            path.write_text(json.dumps(results, indent=2, default=str))

    # ── Attempts (Competitive Mode) ──────────────────────────────

    def attempt_dir(self, component_id: str, attempt_id: str) -> Path:
        """Directory for a competitive attempt."""
        d = self._impl_dir / component_id / "attempts" / attempt_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def attempt_src_dir(self, component_id: str, attempt_id: str) -> Path:
        """Source directory within a competitive attempt."""
        d = self.attempt_dir(component_id, attempt_id) / "src"
        d.mkdir(exist_ok=True)
        return d

    def save_attempt_metadata(
        self, component_id: str, attempt_id: str, metadata: dict,
    ) -> None:
        """Save metadata for a competitive attempt."""
        path = self.attempt_dir(component_id, attempt_id) / "metadata.json"
        path.write_text(json.dumps(metadata, indent=2, default=str))

    def save_attempt_test_results(
        self, component_id: str, attempt_id: str, results: object,
    ) -> None:
        """Save test results for a competitive attempt."""
        path = self.attempt_dir(component_id, attempt_id) / "test_results.json"
        if hasattr(results, "model_dump_json"):
            path.write_text(results.model_dump_json(indent=2))
        else:
            path.write_text(json.dumps(results, indent=2, default=str))

    def promote_attempt(self, component_id: str, attempt_id: str) -> None:
        """Copy winning attempt to the main src/ directory."""
        attempt_src = self.attempt_dir(component_id, attempt_id) / "src"
        if not attempt_src.exists():
            return

        main_src = self.impl_src_dir(component_id)
        # Clear existing main src
        if main_src.exists():
            shutil.rmtree(main_src)
        main_src.mkdir(parents=True, exist_ok=True)

        # Copy attempt files to main
        for item in attempt_src.iterdir():
            dest = main_src / item.name
            if item.is_dir():
                shutil.copytree(item, dest)
            else:
                shutil.copy2(item, dest)

        # Copy attempt metadata/results to main impl dir
        attempt_meta = self.attempt_dir(component_id, attempt_id) / "metadata.json"
        if attempt_meta.exists():
            shutil.copy2(attempt_meta, self.impl_dir(component_id) / "metadata.json")
        attempt_results = self.attempt_dir(component_id, attempt_id) / "test_results.json"
        if attempt_results.exists():
            shutil.copy2(attempt_results, self.impl_dir(component_id) / "test_results.json")

    def archive_current_impl(self, component_id: str, reason: str) -> str | None:
        """Archive the current implementation as informational context.

        Used when cf build rebuilds a component — the old impl becomes
        context for the new agent.

        Returns the archive attempt_id, or None if no impl exists.
        """
        with self._file_lock("archive"):
            main_src = self._visible_src_dir / component_id
            files = implementation_files(main_src, self.project_dir)
            if not files:
                return None

            impl_dir = self.impl_dir(component_id)
            now = datetime.now()
            # Stage outside attempts so readers never see an unfinished copy.
            with TemporaryDirectory(dir=impl_dir) as tmp:
                staged = Path(tmp) / "attempt"
                staged.mkdir()
                _copy_implementation(main_src, staged / "src", files)
                metadata = {
                    "archived_at": now.isoformat(),
                    "reason": reason,
                    "type": "archived",
                }
                meta_path = staged / "metadata.json"
                meta_path.write_text(json.dumps(metadata, indent=2, default=str))
                for fname in ("metadata.json", "test_results.json"):
                    existing = impl_dir / fname
                    if existing.exists():
                        shutil.copy2(existing, staged / f"original_{fname}")

                directories: list[Path] = []
                current = implementation_files(
                    main_src, self.project_dir, directories=directories,
                )
                copied = implementation_files(staged / "src", self.project_dir)
                if current != files or copied.keys() != files.keys():
                    raise OSError(f"Implementation changed while archiving: {main_src}")

                attempts = impl_dir / "attempts"
                attempts.mkdir(exist_ok=True)
                ts = now.strftime("%Y%m%d_%H%M%S")
                base = f"archived_{ts}"
                archive_id = base
                suffix = 0
                while os.path.lexists(attempts / archive_id):
                    suffix += 1
                    archive_id = f"{base}_{suffix:04d}"
                staged.rename(attempts / archive_id)

            _clear_archived_files(main_src, attempts / archive_id / "src", files, directories)
            return archive_id

    def list_attempts(self, component_id: str) -> list[dict]:
        """List all attempts for a component (competitive + archived)."""
        attempts_dir = self._impl_dir / component_id / "attempts"
        if not attempts_dir.exists():
            return []

        results = []
        for d in sorted(attempts_dir.iterdir()):
            if not d.is_dir():
                continue
            meta_path = d / "metadata.json"
            meta = {}
            if meta_path.exists():
                meta = json.loads(meta_path.read_text())
            results.append({
                "attempt_id": d.name,
                "path": str(d),
                **meta,
            })
        return results

    # ── Compositions ───────────────────────────────────────────────

    def composition_dir(self, parent_id: str) -> Path:
        """Visible composition source: src/<parent_id>/."""
        d = self._visible_src_dir / parent_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _internal_composition_dir(self, parent_id: str) -> Path:
        """Internal composition metadata: .pact/compositions/<parent_id>/."""
        d = self._comp_dir / parent_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    # ── Learnings ──────────────────────────────────────────────────

    def append_learning(self, entry: dict) -> None:
        path = self._learnings_dir / "learnings.jsonl"
        self._learnings_dir.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as f:
            f.write(json.dumps(entry, default=str) + "\n")

    def load_learnings(self) -> list[dict]:
        path = self._learnings_dir / "learnings.jsonl"
        if not path.exists():
            return []
        entries = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    entries.append(json.loads(line))
        return entries

    # ── Research ───────────────────────────────────────────────────

    def save_research(self, component_id: str, phase: str, research: object) -> None:
        """Save research for a contract or implementation phase."""
        if phase == "contract":
            d = self._internal_contract_dir(component_id)
        else:
            d = self.impl_dir(component_id)
        path = d / "research.json"
        if hasattr(research, "model_dump_json"):
            path.write_text(research.model_dump_json(indent=2))
        else:
            path.write_text(json.dumps(research, indent=2, default=str))

    # ── Task List ──────────────────────────────────────────────────

    def save_task_list(self, task_list: object) -> None:
        """Save a TaskList to tasks.json and TASKS.md."""
        if hasattr(task_list, "model_dump_json"):
            self.tasks_json_path.write_text(task_list.model_dump_json(indent=2))
        else:
            self.tasks_json_path.write_text(json.dumps(task_list, indent=2, default=str))

        # Also render markdown
        from pact.task_list import render_task_list_markdown
        md = render_task_list_markdown(task_list)
        self.tasks_md_path.write_text(md)

    def load_task_list(self) -> object | None:
        """Load a TaskList from tasks.json."""
        if not self.tasks_json_path.exists():
            return None
        from pact.schemas_tasks import TaskList
        return TaskList.model_validate_json(self.tasks_json_path.read_text())

    # ── Analysis ──────────────────────────────────────────────────

    def save_analysis(self, report: object) -> None:
        """Save an AnalysisReport to analysis.json."""
        if hasattr(report, "model_dump_json"):
            self.analysis_path.write_text(report.model_dump_json(indent=2))
        else:
            self.analysis_path.write_text(json.dumps(report, indent=2, default=str))

    def load_analysis(self) -> object | None:
        """Load an AnalysisReport from analysis.json."""
        if not self.analysis_path.exists():
            return None
        from pact.schemas_tasks import AnalysisReport
        return AnalysisReport.model_validate_json(self.analysis_path.read_text())

    # ── Checklist ─────────────────────────────────────────────────

    def save_checklist(self, checklist: object) -> None:
        """Save a RequirementsChecklist to checklist.json."""
        if hasattr(checklist, "model_dump_json"):
            self.checklist_path.write_text(checklist.model_dump_json(indent=2))
        else:
            self.checklist_path.write_text(json.dumps(checklist, indent=2, default=str))

    def load_checklist(self) -> object | None:
        """Load a RequirementsChecklist from checklist.json."""
        if not self.checklist_path.exists():
            return None
        from pact.schemas_tasks import RequirementsChecklist
        return RequirementsChecklist.model_validate_json(self.checklist_path.read_text())

    # ── Shaping Pitch ─────────────────────────────────────────────

    @property
    def pitch_path(self) -> Path:
        return self._decomp_dir / "pitch.json"

    def save_pitch(self, pitch: object) -> None:
        """Save a ShapingPitch."""
        self._decomp_dir.mkdir(parents=True, exist_ok=True)
        if hasattr(pitch, "model_dump_json"):
            self.pitch_path.write_text(pitch.model_dump_json(indent=2))
        else:
            import json
            self.pitch_path.write_text(json.dumps(pitch, indent=2, default=str))

    def load_pitch(self) -> object | None:
        """Load a ShapingPitch from decomposition/pitch.json."""
        if not self.pitch_path.exists():
            return None
        try:
            from pact.schemas_shaping import ShapingPitch
            return ShapingPitch.model_validate_json(self.pitch_path.read_text())
        except Exception:
            return None

    # ── Design Document ────────────────────────────────────────────

    def save_design_doc(self, doc: DesignDocument) -> None:
        path = self.audit_root / "design.json"
        path.write_text(doc.model_dump_json(indent=2))

    def load_design_doc(self) -> DesignDocument | None:
        path = self.audit_root / "design.json"
        if not path.exists():
            return None
        return DesignDocument.model_validate_json(path.read_text())


def write_artifact_metadata(
    artifact_path: Path,
    metadata: "ArtifactMetadata",
) -> None:
    """Write sidecar metadata file alongside generated artifact.

    Sidecar path: artifact_path.with_suffix(artifact_path.suffix + '.meta.json')
    e.g. contract.json -> contract.json.meta.json

    Postconditions:
      - .meta.json exists alongside the artifact
      - Metadata is valid JSON matching ArtifactMetadata schema
    """
    meta_path = Path(str(artifact_path) + ".meta.json")
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(metadata.model_dump_json(indent=2))


def read_artifact_metadata(artifact_path: Path) -> "ArtifactMetadata | None":
    """Read sidecar metadata for an artifact. Returns None if no metadata."""
    from pact.schemas import ArtifactMetadata

    meta_path = Path(str(artifact_path) + ".meta.json")
    if not meta_path.exists():
        return None
    try:
        return ArtifactMetadata.model_validate_json(meta_path.read_text())
    except Exception:
        return None
