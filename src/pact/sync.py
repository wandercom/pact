"""Test sync — one-way copy of visible tests from audit repo to code repo.

Goodhart tests are NEVER synced. Only contract tests and their JSON metadata
are copied. The synced copy is read-only for the coding agent.
"""

from __future__ import annotations

import asyncio
import errno
import hashlib
import logging
import shutil
import stat
import tempfile
from collections import Counter
from pathlib import Path

from pact.project import ProjectManager

logger = logging.getLogger(__name__)

# Look up the paths used by ProjectManager, test_gen, and the test harness
# directly so the filesystem applies the same case rules as the readers.
_VISIBLE_TEST_FILES = (
    "contract_test.py",
    "contract_test.test.ts",
    "contract_test.ts",
    "contract_test.rs",
    "contract_test_suite.json",
    "test_suite.json",
)


def sync_visible_tests(project: ProjectManager) -> dict[str, str]:
    """Copy visible tests from audit repo to code repo.

    Returns dict of {cid: status} where status is "synced" or "skipped".
    Only direct contract files are visible, regardless of the component name.
    """
    if not project.has_audit_repo:
        return {}

    audit_tests = project._visible_tests_dir   # audit_dir/tests/
    synced_tests = project.synced_tests_dir     # project_dir/tests/

    if synced_tests is None or audit_tests.is_symlink() or not audit_tests.is_dir():
        return {}

    results: dict[str, str] = {}

    candidates = []
    visible_links: Counter[tuple[int, int]] = Counter()
    for cid_dir in sorted(audit_tests.iterdir()):
        if not cid_dir.is_dir():
            continue
        cid = cid_dir.name
        results[cid] = "skipped"
        if cid_dir.is_symlink():
            continue

        for name in _VISIBLE_TEST_FILES:
            source = cid_dir / name
            try:
                info = source.lstat()
            except FileNotFoundError:
                continue
            except OSError as exc:
                # A longer candidate can exceed PATH_MAX even when shorter ones fit.
                if exc.errno == errno.ENAMETOOLONG:
                    continue
                raise
            if not stat.S_ISREG(info.st_mode):
                continue
            identity = (info.st_dev, info.st_ino)
            visible_links[identity] += 1
            candidates.append((source, identity, info.st_nlink))

    for source, identity, link_count in candidates:
        # Any link outside the direct visible paths could belong to a hidden suite.
        if visible_links[identity] != link_count:
            continue
        cid = source.parent.name
        dest = synced_tests / cid
        if synced_tests.is_symlink() or dest.is_symlink():
            continue
        target = dest / source.name
        if target.is_symlink() or (target.exists() and not target.is_file()):
            continue
        dest.mkdir(parents=True, exist_ok=True)
        # Publish only complete files, even if copies overlap or fail.
        # Keep the staging path shorter than even the shortest visible name.
        with tempfile.TemporaryDirectory(dir=dest, prefix=".") as staging:
            staged = Path(staging) / "copy"
            shutil.copy2(source, staged)
            staged.replace(target)
        results[cid] = "synced"

    logger.info("Synced visible tests for %d components", list(results.values()).count("synced"))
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
