"""Test sync — one-way copy of visible tests from audit repo to code repo.

Goodhart tests are NEVER synced. Only contract tests, their JSON metadata
and emission compliance tests are copied. The synced copy is read-only for
the coding agent.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import shutil
import stat
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path

from pact.project import ProjectManager

logger = logging.getLogger(__name__)

# Paths used by ProjectManager, test-gen and select_test_files.
_VISIBLE_TEST_FILES = (
    "contract_test.py",
    "contract_test.test.ts",
    "contract_test.ts",
    "contract_test.rs",
    "contract_test_suite.json",
    "test_suite.json",
    "emission_test.py",
    "emission_test.test.ts",
    "emission_test.rs",
)
_GOODHART_TEST_FILES = (
    "goodhart_test.py",
    "goodhart_test.test.ts",
    "goodhart_test.rs",
    "goodhart_test_suite.json",
)


def _regular_files(
    dir_fd: int,
    names: tuple[str, ...],
    *,
    onerror: Callable[[OSError], None] | None = None,
) -> Iterator[tuple[str, os.stat_result]]:
    # Resolve canonical names relative to the directory. This respects the
    # filesystem's case rules even when a longer absolute path wouldn't fit.
    for name in names:
        try:
            info = os.lstat(name, dir_fd=dir_fd)
        except FileNotFoundError:
            continue
        except OSError as error:
            if onerror is None:
                raise
            onerror(error)
            continue
        if stat.S_ISREG(info.st_mode):
            yield name, info


def _verified_hard_links(audit_tests: Path) -> set[tuple[int, int]]:
    """Exclude hidden aliases, including moved and archived Goodhart files."""
    hidden: set[tuple[int, int]] = set()
    remaining: dict[tuple[int, int], int] = {}
    complete = True

    def scan_error(error: OSError) -> None:
        nonlocal complete
        if complete:
            logger.warning("Could not verify all audit test links: %s", error)
        complete = False

    names = _VISIBLE_TEST_FILES + _GOODHART_TEST_FILES
    try:
        for _, _, _, fd in os.fwalk(audit_tests, onerror=scan_error):
            for name, info in _regular_files(fd, names, onerror=scan_error):
                if info.st_nlink <= 1:
                    continue
                key = (info.st_dev, info.st_ino)
                if name in _GOODHART_TEST_FILES:
                    hidden.add(key)
                else:
                    remaining[key] = remaining.get(key, info.st_nlink) - 1
    except OSError as error:
        scan_error(error)

    # If a directory was unreadable, only trust inodes whose links were all
    # accounted for by visible paths, including archived copies.
    return {
        key for key, count in remaining.items()
        if key not in hidden and (complete or count == 0)
    }


def _copy_test(source: Path, target: Path, *, read_only: bool) -> None:
    # Stage each copy separately so a retry or concurrent sync never writes
    # through a destination link or exposes a partially copied file.
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temp:
        pending = Path(temp.name)
        try:
            shutil.copy2(source, pending, follow_symlinks=False)
            if read_only:
                fd = temp.fileno()
                os.fchmod(fd, stat.S_IMODE(os.fstat(fd).st_mode) & ~0o222)
            pending.replace(target)
        finally:
            pending.unlink(missing_ok=True)


def sync_visible_tests(project: ProjectManager) -> dict[str, str]:
    """Copy visible tests from audit repo to code repo.

    Returns dict of {cid: status} where status is "synced" or "skipped".
    Only direct contract and emission files are visible, regardless of
    the component name.
    """
    if not project.has_audit_repo:
        return {}

    audit_tests = project._visible_tests_dir   # audit_dir/tests/
    synced_tests = project.synced_tests_dir     # project_dir/tests/

    if synced_tests is None or audit_tests.is_symlink() or not audit_tests.is_dir():
        return {}

    read_only = project.load_config().audit_mode == "code"
    results: dict[str, str] = {}
    verified_links: set[tuple[int, int]] | None = None
    blocked = synced_tests.is_symlink() or (
        synced_tests.exists() and synced_tests.samefile(audit_tests)
    )

    for cid_dir in sorted(audit_tests.iterdir()):
        if cid_dir.is_symlink() or not cid_dir.is_dir():
            continue
        cid = cid_dir.name
        results[cid] = "skipped"
        dest = synced_tests / cid
        if blocked or dest.is_symlink():
            continue

        fd = os.open(cid_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            sources = list(_regular_files(fd, _VISIBLE_TEST_FILES))
        finally:
            os.close(fd)
        for name, info in sources:
            if info.st_nlink > 1:
                if verified_links is None:
                    verified_links = _verified_hard_links(audit_tests)
                if (info.st_dev, info.st_ino) not in verified_links:
                    continue
            _copy_test(cid_dir / name, dest / name, read_only=read_only)
            results[cid] = "synced"

    count = sum(status == "synced" for status in results.values())
    logger.info("Synced visible tests for %d components", count)
    return results


def compute_artifact_manifest(project: ProjectManager) -> dict[str, str]:
    """Compute SHA-256 hashes of all audit artifacts.

    Returns dict of {relative_path: sha256_hex}.
    """
    manifest: dict[str, str] = {}
    audit_root = project.audit_root

    for path in sorted(audit_root.rglob("*")):
        if path.is_file() and not path.name.startswith("."):
            rel = str(path.relative_to(audit_root))
            manifest[rel] = hashlib.sha256(path.read_bytes()).hexdigest()

    return manifest


async def clone_or_pull_audit_repo(project_dir: Path, audit_repo_url: str) -> Path:
    """Clone or pull the audit repo to .pact/audit_cache/.

    Returns the local path to the cached audit repo.
    """
    cache_dir = project_dir / ".pact" / "audit_cache"

    if (cache_dir / ".git").exists():
        proc = await asyncio.create_subprocess_exec(
            "git", "pull", "--ff-only",
            cwd=str(cache_dir),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        if proc.returncode != 0:
            logger.warning("git pull failed in audit cache: %s", stderr.decode())
    else:
        cache_dir.parent.mkdir(parents=True, exist_ok=True)
        proc = await asyncio.create_subprocess_exec(
            "git", "clone", audit_repo_url, str(cache_dir),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        if proc.returncode != 0:
            msg = f"git clone failed for audit repo: {stderr.decode()}"
            logger.error(msg)
            raise RuntimeError(msg)

    return cache_dir
