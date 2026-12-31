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

import ast
import asyncio
import contextlib
import errno
import fcntl
import filecmp
import hashlib
import io
import json
import logging
import os
import shutil
import stat
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import TYPE_CHECKING, Callable, NamedTuple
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
from pact.schemas import (
    CertificationArtifact,
    ComponentContract,
    ComponentTask,
    ContractTestSuite,
    DecompositionNode,
    DecompositionTree,
    DesignDocument,
    InterviewResult,
    RunState,
    TestResults,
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


class _TestInputs(NamedTuple):
    # File identity catches an edit reverted during execution. Only persist
    # content digests, so restoring a file byte for byte still permits resume.
    manifest: dict
    versions: ImplementationFiles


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


def _regular_file(path: Path) -> os.stat_result:
    """Check checkpoint inputs without following links or blocking on pipes."""
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or path.resolve() != path:
        raise ValueError(f"Expected a regular file: {path}")
    return info


def _read_checkpoint(path: Path, versions: ImplementationFiles | None = None) -> str:
    fingerprint = _fingerprint(_regular_file(path))
    with open_implementation_file(path, fingerprint, "rb") as stream:
        if versions is not None:
            versions[path] = fingerprint
        return stream.read().decode("utf-8")


def _model_digest(model: ComponentContract | ContractTestSuite | TestResults) -> str:
    # Compare validated fields independently of JSON formatting or key order.
    document = json.dumps(model.model_dump(mode="json"), sort_keys=True)
    return hashlib.sha256(document.encode()).hexdigest()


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

    # A helper can reopen the same project. Track reentrant lock ownership
    # by thread and file identity, independently of the manager instance.
    _locks = threading.local()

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
        self._resume_journal = self._pact_dir / ".resume.json"

    def with_audit_config(self, config: ProjectConfig | None = None) -> ProjectManager:
        """Resolve the local audit checkout without cloning or fetching anything."""
        if self.has_audit_repo:
            return self
        if config is None or not (config.audit_dir or config.audit_repo):
            config = self.load_config()
        if config.audit_dir:
            return ProjectManager(self.project_dir, audit_dir=self.project_dir / config.audit_dir)
        if config.audit_repo:
            return ProjectManager(self.project_dir, audit_dir=self._pact_dir / "audit_cache")
        return self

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
        spec = resolve_environment(self.load_config(), load_global_config())
        # An edit can preserve both file size and the second-resolution mtime
        # used by Python's bytecode cache. Test the bytes we fingerprinted.
        spec.env_vars = {
            **spec.env_vars,
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPYCACHEPREFIX": str(self._pact_dir / f"pycache-{uuid4().hex}"),
        }
        return spec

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
                # A transaction may call save_state/append_audit while holding
                # both locks. Only the owning thread can reuse a descriptor.
                held = getattr(self._locks, "held", ())
                for owner in held if held_fd is None else (*held, held_fd):
                    if os.path.sameopenfile(owner, fd):
                        yield owner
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
                    self._locks.held = (*held, fd)
                    yield fd
                    return
                finally:
                    self._locks.held = held
                    fcntl.flock(fd, fcntl.LOCK_UN)

    def _atomic_write_text(self, path: Path, text: str) -> None:
        """Whole-file replace via temp + rename. Avoids torn reads.

        ``os.replace`` is atomic on POSIX, so concurrent readers see
        either the old or the new file — never a partial write.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as stream:
            stream.write(text.encode("utf-8"))
            stream.close()
            os.replace(stream.name, path)

    # ── Run State ──────────────────────────────────────────────────

    @contextlib.contextmanager
    def locked_state(self):
        """Read the latest checkpoint and serialize decisions made from it."""
        if self._pact_dir.is_symlink():
            raise ValueError("Invalid run state directory")
        with self._file_lock("state"):
            self._recover_resume()
            _regular_file(self.state_path)
            yield self.load_state()

    def _active_resume(self) -> dict | None:
        """Reentrant readers see the committed version until the journal is removed."""
        return getattr(self._locks, "committing", {}).get(self._resume_journal)

    def _resume_pending(self) -> bool:
        return self._active_resume() is None and os.path.lexists(self._resume_journal)

    def _recover_resume(self) -> None:
        """Undo an uncommitted activation, including an interrupted JSONL append."""
        if not self._resume_pending():
            return
        with self._file_lock("state"), self._file_lock("audit"):
            if not self._resume_pending():
                return
            original = json.loads(_read_checkpoint(self._resume_journal))
            size = original["audit_size"]
            if size is None:
                self.audit_path.unlink(missing_ok=True)
            elif _regular_file(self.audit_path).st_size > size:
                os.truncate(self.audit_path, size)
            if (
                not os.path.lexists(self.state_path)
                or _read_checkpoint(self.state_path) != original["state"]
            ):
                self._atomic_write_text(self.state_path, original["state"])
            if "tree" in original:
                path = self.with_audit_config().tree_path
                if not os.path.lexists(path) or _read_checkpoint(path) != original["tree"]:
                    self._atomic_write_text(path, original["tree"])
            self._resume_journal.unlink()

    def commit_resume(
        self, state: RunState, detail: str, repaired_tree: DecompositionTree | None,
    ) -> None:
        """Commit under locked_state. Removing the undo record commits both files."""
        with self._file_lock("audit"):
            committing = getattr(self._locks, "committing", {})
            if self._resume_journal in committing:
                raise ValueError("Resume already in progress")
            audit_size = None
            if os.path.lexists(self.audit_path):
                audit = _regular_file(self.audit_path)
                if audit.st_nlink != 1:
                    raise ValueError("Cannot append to a linked audit log")
                audit_size = audit.st_size
            original = {"state": _read_checkpoint(self.state_path), "audit_size": audit_size}
            if repaired_tree is not None:
                original["tree"] = _read_checkpoint(self.tree_path)
            self._atomic_write_text(self._resume_journal, json.dumps(original))
            self._locks.committing = {**committing, self._resume_journal: original}
            try:
                if audit_size:
                    # A final JSONL entry without a newline is still a valid entry.
                    with self.audit_path.open("rb+") as stream:
                        stream.seek(-1, os.SEEK_END)
                        if stream.read(1) != b"\n":
                            stream.write(b"\n")
                self.append_audit("daemon_resume", detail)
                if repaired_tree is not None:
                    self.save_tree(repaired_tree)
                self.save_state(state)
                self._resume_journal.unlink()
            finally:
                self._locks.committing = committing
                self._recover_resume()

    def has_state(self) -> bool:
        self._recover_resume()
        return self.state_path.exists()

    def load_state(self) -> RunState:
        original = self._active_resume()
        if original is not None:
            return RunState.model_validate_json(original["state"])
        # A read-only status query on a legacy project must not create a lock.
        lock = (
            self._file_lock("state") if self._lock_file("state").exists()
            else contextlib.nullcontext()
        )
        with lock:
            self._recover_resume()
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
            self._recover_resume()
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
            state = self.load_state()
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
        while True:
            with self._file_lock("audit"):
                if not self._resume_pending():
                    with open(self.audit_path, "a") as f:
                        f.write(json.dumps(entry) + "\n")
                    return
            # Recovery takes state first. Never wait for it while holding audit.
            self._recover_resume()

    def load_audit(self) -> list[dict]:
        # Keep the same lock order as activation. Checking the journal alone
        # leaves a window to read an append that can still be rolled back.
        if not self._pact_dir.exists():
            return []
        with self._file_lock("state"), self._file_lock("audit"):
            self._recover_resume()
            if not self.audit_path.exists():
                return []
            original = self._active_resume()
            if original is not None:
                with self.audit_path.open("rb") as stream:
                    lines = stream.read(original["audit_size"] or 0).splitlines()
                    return [json.loads(line) for line in lines if line.strip()]
            with open(self.audit_path) as f:
                return [json.loads(line) for line in f if line.strip()]

    # ── Decomposition ──────────────────────────────────────────────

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
        self._atomic_write_text(self.tree_path, json.dumps(document, indent=2, ensure_ascii=False))

    def checkpoint_tree(self, state: RunState | None = None) -> DecompositionTree | None:
        """Read only a real decomposition file from the configured checkout."""
        if not os.path.lexists(self.tree_path):
            return None
        with self._file_lock("state"):
            _regular_file(self.tree_path)
            tree = self.load_tree()
            if tree is None:
                return None
            if self._recover_rebuilds(tree) and state is not None:
                # The caller read state before recovering the task summary.
                state.component_tasks = self.load_state().component_tasks
            return tree

    def start_plan(self, state: RunState) -> DecompositionTree | None:
        """Adopt a validated decomposition without importing a previous run's progress."""
        with self._file_lock("state"):
            tree = self.checkpoint_tree(state)
            if not tree or state.component_tasks:
                return tree
            changed = False
            for node in tree.nodes.values():
                if os.path.lexists(self._result_path(node)):
                    continue
                if node.test_results or node.implementation_status in (
                    "implemented", "tested", "failed",
                ):
                    node.implementation_status = "contracted" if node.contract else "pending"
                    node.test_results = None
                    changed = True
            if changed:
                self.save_tree(tree)
            return tree

    def _recover_rebuilds(self, tree: DecompositionTree) -> bool:
        """Recover only explicitly marked attempts, never an arbitrary old archive."""
        recovered = False
        for cid, node in tree.nodes.items():
            self._check_component_id(cid, node)
            marker = self._impl_dir / cid / ".rebuild.json"
            if os.path.lexists(marker):
                with self._rebuild_lock(cid):
                    self._restore_rebuild(cid, marker)
                    restored = self.load_tree()
                    if restored is None or cid not in restored.nodes:
                        raise ValueError(f"Missing tree node for rebuilt component {cid}")
                    tree.nodes[cid] = restored.nodes[cid]
                    recovered = True
        return recovered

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

    def save_interview(self, result: InterviewResult) -> None:
        self._decomp_dir.mkdir(parents=True, exist_ok=True)
        self.interview_path.write_text(result.model_dump_json(indent=2))

    def load_interview(self) -> InterviewResult | None:
        if not self.interview_path.exists():
            return None
        return InterviewResult.model_validate_json(self.interview_path.read_text())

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
        path.write_text(contract.model_dump_json(indent=2))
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
        if not path.exists():
            return None
        try:
            return ComponentContract.model_validate_json(path.read_text())
        except Exception:
            # Corrupted (half-written) — treat as missing
            return None

    def load_all_contracts(self) -> dict[str, ComponentContract]:
        contracts = {}
        if not self._visible_contracts_dir.exists():
            return contracts
        for d in self._visible_contracts_dir.iterdir():
            if d.is_dir():
                c = self.load_contract(d.name)
                if c:
                    contracts[d.name] = c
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

    @staticmethod
    def check_component_inputs(
        cid: str, contract: ComponentContract, suite: ContractTestSuite,
    ) -> None:
        if contract.component_id != cid or suite.component_id != cid:
            raise ValueError(f"Contract or test suite component ID mismatch for {cid}")
        if contract.version != suite.contract_version:
            raise ValueError(
                f"Stale test suite for {cid}: contract version {suite.contract_version}, "
                f"current version is {contract.version}"
            )

    def _result_path(self, node: DecompositionNode) -> Path:
        cid = node.component_id
        if node.children:
            composition = self._comp_dir / cid / "test_results.json"
            if os.path.lexists(composition):
                return composition
        return self._impl_dir / cid / "test_results.json"

    def _checkpoint_inputs(
        self, cid: str, *, root: Path | None = None, tree: DecompositionTree | None = None,
    ) -> tuple[ComponentContract, _TestInputs]:
        """Identify the inputs of a contract test independently of its outcome."""
        versions: ImplementationFiles = {}
        contract = ComponentContract.model_validate_json(
            _read_checkpoint(self._visible_contracts_dir / cid / "interface.json", versions),
        )
        suite = ContractTestSuite.model_validate_json(
            _read_checkpoint(self._visible_tests_dir / cid / "contract_test_suite.json", versions),
        )
        self.check_component_inputs(cid, contract, suite)

        test_code = _read_checkpoint(self.test_code_path(cid), versions)
        if not test_code.strip() or (suite.generated_code and test_code != suite.generated_code):
            raise ValueError("missing or stale executable contract tests")
        language = self.language
        if language == "python" and suite.test_language == "python":
            try:
                if not ast.parse(test_code).body:
                    raise ValueError("empty executable contract tests")
            except SyntaxError as exc:
                raise ValueError("invalid executable contract tests") from exc
        dev = self.dev_test_code_path(cid) if self.has_audit_repo else None
        if dev is not None and os.path.lexists(dev):
            if _read_checkpoint(dev, versions) != test_code:
                raise ValueError("synced tests differ from the audit suite")

        if tree is None:
            tree = self.load_tree()
        nodes = tree.nodes if tree else {}
        node = nodes.get(cid)
        children = {}
        pending = list(node.children) if node else []
        while pending:
            child_id = pending.pop()
            if child_id in children:
                continue
            child = nodes.get(child_id)
            if not child or child_id == cid:
                raise ValueError(f"Invalid child {child_id!r} of {cid}")
            self._check_component_id(child_id, child)
            path = self._result_path(child)
            children[child_id] = {
                "children": child.children,
                "source": self._source_inputs(self._visible_src_dir / child_id, language, versions),
                "result": (
                    hashlib.sha256(_read_checkpoint(path, versions).encode()).hexdigest()
                    if os.path.lexists(path) else None
                ),
            }
            pending.extend(child.children)

        manifest = {
            "component_id": cid,
            "contract_version": contract.version,
            "contract": _model_digest(contract),
            "suite": _model_digest(suite),
            "tests": hashlib.sha256(test_code.encode()).hexdigest(),
            "source": self._source_inputs(root or self._visible_src_dir / cid, language, versions),
            # Search path order can change which child's module is imported.
            "children": {"order": node.children if node else [], "revisions": children},
        }
        return contract, _TestInputs(manifest, versions)

    def _source_inputs(
        self, root: Path, language: str, versions: ImplementationFiles,
    ) -> dict[str, str]:
        """Include runtime data as well as code, excluding generated caches."""
        files = implementation_files(root, self.project_dir)
        if language in ("typescript", "javascript"):
            extensions = {".ts", ".tsx", ".cts", ".mts", ".js", ".jsx", ".cjs", ".mjs"}
        elif language == "rust":
            extensions = {".rs"}
        else:
            extensions = {".py"}
        source = {}
        has_code = False
        for name, fingerprint in files.items():
            if "__pycache__" in name.parts or ".pytest_cache" in name.parts:
                continue
            digest = hashlib.sha256()
            with open_implementation_file(root / name, fingerprint, "rb") as stream:
                for chunk in iter(lambda: stream.read(65536), b""):
                    if name.suffix.lower() in extensions and chunk.strip():
                        has_code = True
                    digest.update(chunk)
            versions[root / name] = fingerprint
            source[str(name)] = digest.hexdigest()
        if not has_code:
            raise ValueError("missing implementation source")

        return source

    def capture_test_inputs(
        self, cid: str, contract: ComponentContract, suite: ContractTestSuite,
        root: Path, test_file: Path,
    ) -> _TestInputs | None:
        """Capture the worker's inputs before yielding to the test runner."""
        if not self.tree_path.exists() and not self.has_state():
            # Standalone workers can run with just an in-memory contract.
            return None
        current, inputs = self._checkpoint_inputs(cid, root=root)
        if current != contract or inputs.manifest["suite"] != _model_digest(suite):
            raise ValueError(f"Contract or suite changed before testing {cid}")
        if (
            test_file not in inputs.versions
            or test_file not in (self.test_code_path(cid), self.dev_test_code_path(cid))
        ):
            raise ValueError(f"Executable tests changed before testing {cid}")
        return inputs

    def save_test_results(
        self, component_id: str, results: object, *, composition: bool = False,
        inputs: _TestInputs | None = None, attempt_id: str = "",
    ) -> None:
        if attempt_id:
            directory = self.attempt_dir(component_id, attempt_id)
        elif composition:
            directory = self._internal_composition_dir(component_id)
        else:
            directory = self.impl_dir(component_id)
        path = directory / "test_results.json"
        if hasattr(results, "model_dump_json"):
            text = results.model_dump_json(indent=2)
        else:
            text = json.dumps(results, indent=2, default=str)
        try:
            saved = TestResults.model_validate_json(text)
            data = json.loads(text)
            if saved.all_passed and "_pact_checkpoint" not in data:
                root = directory / "src" if attempt_id else None
                _, current = self._checkpoint_inputs(component_id, root=root)
                if inputs is not None:
                    if inputs != current:
                        raise ValueError(f"Inputs changed while testing {component_id}")
                    data["_pact_tested_inputs"] = True
                # A caller without a pre-test snapshot supplies a candidate
                # only. It needs a successful replay before it can be reused.
                data["_pact_checkpoint"] = {**current.manifest, "result": _model_digest(saved)}
                if (
                    self.has_audit_repo
                    and self.dev_test_code_path(component_id) in current.versions
                ):
                    data["_pact_synced_tests"] = True
                text = json.dumps(data, indent=2, ensure_ascii=False)
        except (OSError, ValueError):
            if inputs is not None:
                raise
            # Standalone results can still be recorded without a full project.
        self._atomic_write_text(path, text)

    def _passing_result(
        self, node: DecompositionNode, claimed: bool, tree: DecompositionTree | None = None,
    ) -> TestResults | None:
        cid = node.component_id
        path = self._result_path(node)
        if not os.path.lexists(path):
            if claimed:
                raise ValueError("missing saved test results")
            return None

        raw = _read_checkpoint(path)
        saved = TestResults.model_validate_json(raw)
        if not saved.all_passed:
            if claimed:
                raise ValueError("saved test results failed")
            return None
        if (
            saved.total < 0 or saved.total != saved.passed or saved.failure_details
            or not {"total", "passed"} <= saved.model_fields_set
        ):
            raise ValueError("inconsistent test results")

        contract, snapshot = self._checkpoint_inputs(cid, tree=tree)
        inputs = snapshot.manifest
        inputs["result"] = _model_digest(saved)
        if node.contract is not None and node.contract != contract:
            raise ValueError("stale tree contract")
        recorded = json.loads(raw)
        if recorded.get("_pact_synced_tests") and not self.dev_test_code_path(cid).exists():
            raise ValueError("missing synced executable tests")
        tested_inputs = recorded.get("_pact_tested_inputs") is True
        if "_pact_checkpoint" in recorded:
            checkpoint = recorded["_pact_checkpoint"]
            expected = inputs
            if not tested_inputs and isinstance(checkpoint, dict) and "children" not in checkpoint:
                # Older manifests covered code files only. Check everything
                # they did record, then replay with resources and children.
                expected = inputs.copy()
                del expected["children"]
                prior = checkpoint.get("source")
                if isinstance(prior, dict) and prior:
                    expected["source"] = {name: inputs["source"].get(name) for name in prior}
            if checkpoint != expected:
                raise ValueError("stale result for current source, children, contract or tests")
        if node.test_results is not None and node.test_results != saved:
            # A newly bound result can precede the tree update on a retry.
            if claimed or "_pact_checkpoint" not in recorded:
                raise ValueError("tree and saved test results disagree")

        metadata = path.with_name("metadata.json")
        records = [recorded]
        if os.path.lexists(metadata):
            records.append(json.loads(_read_checkpoint(metadata)))
        for record in records:
            if not isinstance(record, dict) or record.get("component_id", cid) != cid:
                raise ValueError("saved component ID mismatch")
            if record.get("contract_version", contract.version) != contract.version:
                raise ValueError("stale saved contract version")
            if isinstance(record.get("files"), list):
                # Direct agents record their original names before stripping src/.
                for name in record["files"]:
                    if not isinstance(name, str):
                        raise ValueError("invalid implementation filename")
                    relative = Path(name.removeprefix("src/"))
                    if relative.is_absolute() or ".." in relative.parts:
                        raise ValueError("invalid implementation filename")
                    root = self._visible_src_dir / cid
                    if name.startswith(f"src/{cid}/") and not os.path.lexists(root / relative):
                        # Some metadata instead records a full project-relative path.
                        relative = relative.relative_to(cid)
                    _regular_file(root / relative)
        if "_pact_checkpoint" not in recorded or not tested_inputs:
            self._verify_unbound_result(node, path, saved, snapshot)
        return saved

    def _verify_unbound_result(
        self, node: DecompositionNode, path: Path, saved: TestResults, snapshot: _TestInputs,
    ) -> None:
        """Recheck legacy summaries without rewriting the original test results."""
        from pact.test_harness import run_contract_tests

        cid = node.component_id
        inputs = snapshot.manifest
        proof = path.with_name("verified_inputs.json")
        if os.path.lexists(proof) and json.loads(_read_checkpoint(proof)) == inputs:
            return

        # The synchronous resume API is also called inside the daemon's event
        # loop. Run the existing async harness in its own loop in either case.
        replay = run_contract_tests(
            self.test_code_path(cid), self._visible_src_dir / cid,
            extra_paths=[self._visible_src_dir / child for child in node.children],
            language=self.language, project_dir=self.project_dir,
            environment=self.test_environment(),
        )
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(asyncio.run, replay).result()
        if (
            not result.all_passed or result.failure_details
            or result.total != saved.total or result.passed != saved.passed
        ):
            raise ValueError(f"Saved result for {cid} could not be verified by current tests")
        _, current = self._checkpoint_inputs(cid)
        latest = TestResults.model_validate_json(_read_checkpoint(path))
        current.manifest["result"] = _model_digest(latest)
        if snapshot != current:
            raise ValueError(f"Inputs changed while verifying {cid}")
        self._atomic_write_text(proof, json.dumps(inputs, sort_keys=True))

    @staticmethod
    def _check_component_id(cid: str, node: DecompositionNode) -> None:
        if (
            node.component_id != cid or not Path(cid).parts or "\x00" in cid
            or Path(cid).is_absolute() or ".." in Path(cid).parts
        ):
            raise ValueError(f"Invalid tree component ID: {cid!r}")

    def reconcile_progress(
        self, tree: DecompositionTree | None, tasks: list[ComponentTask],
    ) -> tuple[list[str], bool]:
        """Validate all claims first, then reconcile any results ahead of the tree."""
        claimed = {task.component_id for task in tasks if task.status == "completed"}
        nodes = tree.nodes if tree else {}
        missing = claimed.difference(nodes)
        if missing:
            raise ValueError(f"Missing tree node for completed component {min(missing)}")
        completed = {}
        for cid, node in nodes.items():
            self._check_component_id(cid, node)
            tested = node.implementation_status == "tested"
            # A pending node may carry a placeholder with no observed counts.
            passing = (
                node.test_results is not None and node.test_results.all_passed
                and bool({"total", "passed"} & node.test_results.model_fields_set)
            )
            try:
                result = self._passing_result(node, tested or passing or cid in claimed, tree)
            except (OSError, ValueError) as exc:
                raise ValueError(f"Invalid checkpoint for {cid}: {exc}") from exc
            if result is not None:
                completed[cid] = result
        changed = False
        for cid, result in completed.items():
            node = nodes[cid]
            if node.implementation_status != "tested" or node.test_results != result:
                node.implementation_status = "tested"
                node.test_results = result
                changed = True
        return list(completed), changed

    def reusable_components(self, tree: DecompositionTree) -> set[str]:
        """Recheck disk evidence at dispatch, even when invoked without resume."""
        with self._file_lock("state"):
            self._recover_rebuilds(tree)
            tasks = self.load_state().component_tasks if self.has_state() else []
            completed, changed = self.reconcile_progress(tree, tasks)
            if changed:
                self.save_tree(tree)
            return set(completed)

    def checkpoint_component(
        self, tree: DecompositionTree, contract: ComponentContract, results: TestResults,
        *, rebuild: bool = False,
    ) -> None:
        """Publish one component before the next agent or sibling can fail."""
        cid = contract.component_id
        node = tree.nodes[cid].model_copy()
        node.contract = contract
        node.implementation_status = "tested" if results.all_passed else "failed"
        node.test_results = results
        with self._file_lock("state"):
            # The harness normally saved this result already. Do not bind it
            # a second time to possibly changed files after returning to the batch.
            directory = self._comp_dir if node.children else self._impl_dir
            path = directory / cid / "test_results.json"
            if rebuild and node.children and not path.exists():
                # Explicit builds use the implementation worker even for glue.
                worker = self._impl_dir / cid / "test_results.json"
                if worker.exists():
                    self._atomic_write_text(path, _read_checkpoint(worker))
            if (
                not path.exists()
                or TestResults.model_validate_json(_read_checkpoint(path)) != results
            ):
                self.save_test_results(cid, results, composition=bool(node.children))
            current = self.load_tree() or tree
            has_state = self.has_state()
            if results.all_passed and (rebuild or has_state):
                self._passing_result(node, claimed=True, tree=current)
            current.nodes[cid] = node
            self.save_tree(current)
            tree.nodes[cid] = node
            if has_state:
                state = self.load_state()
                tasks = [task for task in state.component_tasks if task.component_id == cid]
                if not tasks:
                    tasks = [ComponentTask(component_id=cid)]
                    state.component_tasks.extend(tasks)
                for task in tasks:
                    task.status = "completed" if results.all_passed else "failed"
                self.save_state(state)
            if rebuild:
                # The archive stays recoverable until the entire replacement is published.
                (self._impl_dir / cid / ".rebuild.json").unlink()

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
        self, component_id: str, attempt_id: str, results: object, *,
        inputs: _TestInputs | None = None,
    ) -> None:
        """Save test results for a competitive attempt."""
        self.save_test_results(component_id, results, inputs=inputs, attempt_id=attempt_id)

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

    @contextlib.contextmanager
    def _rebuild_lock(self, cid: str):
        """Only the builder or a later recovery may own this component."""
        directory = self._impl_dir / cid
        if directory.resolve() != directory:
            raise ValueError(f"Invalid implementation directory for {cid}")
        fd = os.open(self.impl_dir(cid), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError(f"Rebuild in progress for {cid}") from exc
            yield
        finally:
            os.close(fd)

    @contextlib.contextmanager
    def rebuilding(self, node: DecompositionNode):
        """Protect a deliberate rebuild from before archival through publication."""
        cid = node.component_id
        marker = self._impl_dir / cid / ".rebuild.json"
        composition = self._comp_dir / cid / "test_results.json"
        with self._rebuild_lock(cid):
            with self._file_lock("state"):
                original = json.loads(_read_checkpoint(self.tree_path))["nodes"][cid]
                state = self.load_state()
                tasks = [
                    (index, task.model_dump(mode="json"))
                    for index, task in enumerate(state.component_tasks)
                    if task.component_id == cid
                ]
                pending = {"node": original, "run_id": state.id, "tasks": tasks}
                # A worker can save its passing result before the tree or task
                # catches up. Only discard a revision known to be unfinished.
                previous = DecompositionNode.model_validate(original)
                protected = previous.implementation_status == "tested" or any(
                    task["status"] == "completed" for _, task in tasks
                )
                if not protected:
                    try:
                        protected = self._passing_result(previous, claimed=False) is not None
                    except (OSError, ValueError):
                        # Explicit builds can repair stale evidence. Preserve
                        # the original files if the replacement also fails.
                        protected = True
                if node.children:
                    pending["composition"] = (
                        _read_checkpoint(composition) if os.path.lexists(composition) else None
                    )
                self._atomic_write_text(marker, json.dumps(pending))
            try:
                archive_id = self.archive_current_impl(cid, reason="Rebuilt via cf build")
                if archive_id:
                    # These are now in the published archive. An identical count
                    # from a replacement must never inherit the previous result.
                    (marker.parent / "test_results.json").unlink(missing_ok=True)
                    if node.children:
                        composition.unlink(missing_ok=True)
                yield archive_id, protected
            finally:
                # Only checkpoint_component commits a replacement. A killed
                # process leaves the same undo record for checkpoint_tree.
                if marker.exists():
                    with self._file_lock("state"):
                        self._restore_rebuild(cid, marker)

    def _restore_rebuild(self, cid: str, marker: Path) -> None:
        pending = json.loads(_read_checkpoint(marker))
        key = pending.get("archive_id")
        if not key:
            # No source is retired until the published archive is recorded.
            marker.unlink()
            return
        if not key.startswith("archived_") or Path(key).name != key:
            raise ValueError(f"Invalid rebuild archive for {cid}")
        state = self.load_state()
        if pending.get("run_id", state.id) != state.id:
            raise ValueError(f"Run changed while rebuilding {cid}")
        directory = marker.parent
        archive = directory / "attempts" / key
        source = archive / "src"
        files = implementation_files(source, self.project_dir)
        if not files or pending["node"]["component_id"] != cid:
            raise ValueError(f"Cannot recover interrupted rebuild for {cid}")

        # Stage a complete copy so another interruption is itself recoverable.
        # Keep any partial replacement (including concurrent edits) in the attempt.
        live = self._visible_src_dir / cid
        if live.resolve() != live:
            raise ValueError(f"Invalid source directory for {cid}")
        live.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=live.parent) as tmp:
            staged = Path(tmp) / "src"
            _copy_implementation(source, staged, files)
            if live.exists() and any(live.iterdir()):
                live.rename(archive / f"interrupted_{uuid4().hex}")
            staged.replace(live)

        for name in ("metadata.json", "test_results.json"):
            original = archive / f"original_{name}"
            target = directory / name
            if os.path.lexists(original):
                self._atomic_write_text(target, _read_checkpoint(original))
            else:
                target.unlink(missing_ok=True)
        if "composition" in pending:
            composition = self._comp_dir / cid / "test_results.json"
            if pending["composition"] is None:
                composition.unlink(missing_ok=True)
            else:
                self._atomic_write_text(composition, pending["composition"])
        tree = json.loads(_read_checkpoint(self.tree_path))
        if tree["nodes"][cid] != pending["node"]:
            tree["nodes"][cid] = pending["node"]
            self._atomic_write_text(self.tree_path, json.dumps(tree, indent=2, ensure_ascii=False))
        if "tasks" in pending:
            # Roll back only this component. Siblings may have finished while
            # the builder was running, and a first build may have added a task.
            tasks = [task for task in state.component_tasks if task.component_id != cid]
            for index, original_task in pending["tasks"]:
                tasks.insert(index, ComponentTask.model_validate(original_task))
            if tasks != state.component_tasks:
                state.component_tasks = tasks
                self.save_state(state)
        marker.unlink()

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

            marker = impl_dir / ".rebuild.json"
            if marker.exists():
                pending = json.loads(_read_checkpoint(marker))
                pending["archive_id"] = archive_id
                self._atomic_write_text(marker, json.dumps(pending))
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
