"""Archive existing artifacts before writing new ones.

When starting a new project (``pact init``), any artifacts from a previous
session are moved into a slug-named subdirectory under ``.pact/archive/``
to keep the working directory clean.

    .pact/archive/user-login-flow/
        task.md
        sops.md
        pact.yaml
        design.md
        tasks.json
        ...

The slug is derived from file content (e.g., the task title in task.md).
All files from the same session share one slug for coherence. Numeric
suffixes handle collisions.
"""

from __future__ import annotations

import ctypes
import errno
import fcntl
import os
import re
import stat
import sys
from contextlib import ExitStack, suppress
from datetime import datetime
from pathlib import Path
from typing import TypedDict
from uuid import uuid4


def slugify(text: str, max_length: int = 40) -> str:
    """Convert text to a filesystem-friendly slug."""
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s-]", "", text)
    text = re.sub(r"[\s_]+", "-", text)
    text = re.sub(r"-+", "-", text)
    text = text.strip("-")
    if len(text) > max_length:
        text = text[:max_length].rsplit("-", 1)[0]
    return text


def _extract_slug_from_markdown(content: str) -> str:
    """Extract a slug from the first meaningful heading or content line."""
    _SKIP = {"task", "design document", "operating procedures"}

    found_heading = False
    for line in content.splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        if stripped.startswith("#"):
            found_heading = True
            heading = re.sub(r"^#+\s*", "", stripped).strip()
            if ":" in heading:
                before, _, after = heading.partition(":")
                if before.strip().lower() in _SKIP | {"system", "system briefing"}:
                    if after.strip():
                        return slugify(after.strip())
                return slugify(heading)
            if heading.lower() in _SKIP:
                continue
            return slugify(heading)

        elif found_heading:
            if stripped.startswith(("*", "---", "```", "| ")):
                continue
            slug = slugify(stripped[:60])
            if slug and len(slug) >= 3:
                return slug

    return ""


def _extract_slug_from_yaml(content: str) -> str:
    """Extract a slug from YAML by looking for name-like keys."""
    try:
        import yaml

        data = yaml.safe_load(content)
    except Exception:
        return ""
    if not isinstance(data, dict):
        return ""
    for key in ("system", "name", "project", "description"):
        val = data.get(key)
        if isinstance(val, str) and val.strip():
            return slugify(val)
    return ""


def extract_slug(path: Path) -> str:
    """Extract a meaningful slug from a file's content."""
    try:
        content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""
    if not content.strip():
        return ""

    if path.suffix == ".md":
        return _extract_slug_from_markdown(content)
    elif path.suffix in (".yaml", ".yml"):
        return _extract_slug_from_yaml(content)
    return ""


def _ensure_parent(parent: Path) -> None:
    while True:
        try:
            parent.mkdir(parents=True, exist_ok=True)
            return
        except FileExistsError:
            # mkdir saw an existing path, but cleanup may have removed it
            # before pathlib could confirm that it was a directory.
            try:
                mode = parent.lstat().st_mode
            except FileNotFoundError:
                continue
            if stat.S_ISDIR(mode) or parent.is_dir():
                return
            raise
        except FileNotFoundError:
            # An ancestor disappeared during recursive creation.
            continue


def _unique_dir(parent: Path, slug: str) -> Path:
    """Skip occupied names cheaply. Only the exclusive rename claims one."""
    suffix = 1
    while True:
        candidate = parent / (slug if suffix == 1 else f"{slug}-{suffix}")
        try:
            candidate.lstat()
        except FileNotFoundError:
            return candidate
        suffix += 1


def _rename_exclusive(parent_fd: int, source: str, dest: str) -> None:
    """Publish a directory without replacing even an empty reservation."""
    # Python's os.rename can replace an empty directory on POSIX.
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin" and hasattr(libc, "renameatx_np"):
        rename, flag = libc.renameatx_np, 0x04  # RENAME_EXCL
    elif hasattr(libc, "renameat2"):
        rename, flag = libc.renameat2, 0x01  # RENAME_NOREPLACE
    else:
        raise OSError(errno.ENOTSUP, "Archiving requires exclusive directory rename", dest)
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    if rename(parent_fd, os.fsencode(source), parent_fd, os.fsencode(dest), flag):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), dest)


def _rollback(parent_fd: int, name: str, identity: os.stat_result) -> None:
    """Remove only our empty directory, preserving the original exception."""
    with suppress(OSError):
        # The caller closes parent_fd on leaving the failed attempt.
        fcntl.flock(parent_fd, fcntl.LOCK_EX)
        if os.path.samestat(identity, os.lstat(name, dir_fd=parent_fd)):
            os.rmdir(name, dir_fd=parent_fd)


def _claim_dir(name: str, *, dir_fd: int, stack: ExitStack) -> int:
    """Pin our directory before exposing it under a reusable session name."""
    pending = f".pending-{uuid4().hex}"
    os.mkdir(pending, dir_fd=dir_fd)
    identity = os.lstat(pending, dir_fd=dir_fd)
    try:
        fd = os.open(pending, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dir_fd)
        stack.callback(os.close, fd)
        # Serialize publication with the identity check and rmdir in rollback.
        fcntl.flock(dir_fd, fcntl.LOCK_EX)
        try:
            if not os.path.samestat(identity, os.fstat(fd)):
                raise FileNotFoundError(pending)
            _rename_exclusive(dir_fd, pending, name)
        finally:
            fcntl.flock(dir_fd, fcntl.LOCK_UN)
        return fd
    except BaseException:
        _rollback(dir_fd, pending, identity)
        raise


def archive_artifacts(
    directory: Path,
    artifact_names: list[str],
    archive_base: Path,
    slug_source_priority: list[str] | None = None,
) -> tuple[Path | None, list[tuple[Path, Path]]]:
    """Archive existing artifacts into a slug-named subdirectory.

    Moves each existing artifact from *directory* into a new subdirectory
    under *archive_base*, named after the content-derived slug.

    Args:
        directory: Directory containing current artifacts.
        artifact_names: Filenames to check and archive.
        archive_base: Parent for archive subdirectories
            (e.g., ``.pact/archive``).
        slug_source_priority: Ordered filenames to try for slug extraction.
            The first file that yields a non-empty slug wins.
            Defaults to *artifact_names*.

    Returns:
        ``(archive_subdir, [(original, archived), ...])`` for files that
        were moved, or ``(None, [])`` if nothing to archive.
    """
    existing = [directory / name for name in artifact_names if (directory / name).exists()]
    if not existing:
        return None, []

    # Extract slug from the most descriptive file
    slug = ""
    for name in slug_source_priority or artifact_names:
        path = directory / name
        if path.exists():
            slug = extract_slug(path)
            if slug:
                break

    # Fallback: modification timestamp of the newest artifact
    if not slug:
        mtime = max(p.stat().st_mtime for p in existing)
        slug = datetime.fromtimestamp(mtime).strftime("%Y%m%d-%H%M%S")

    while True:
        _ensure_parent(archive_base)
        with ExitStack() as stack:
            # Pin the parent before claiming. A replacement tree at the same
            # path must never redirect our claim, moves, or rollback.
            try:
                parent_fd = os.open(archive_base, os.O_RDONLY | os.O_DIRECTORY)
                stack.callback(os.close, parent_fd)
                subdir = _unique_dir(archive_base, slug)
                fd = _claim_dir(subdir.name, dir_fd=parent_fd, stack=stack)
            except (FileNotFoundError, FileExistsError):
                continue

            identity = os.fstat(fd)
            # clear_state holds this same lock while removing the archive.
            if archive_base.parts[-2:] == (".pact", "archive"):
                from pact.project import ProjectManager

                project = ProjectManager(archive_base.parent.parent)
                try:
                    pact_fd = os.open(archive_base.parent, os.O_RDONLY | os.O_DIRECTORY)
                    stack.callback(os.close, pact_fd)
                    stack.enter_context(project._file_lock("state", dir_fd=pact_fd))
                except FileNotFoundError:
                    # Cleanup or concurrent lock creation raced the open.
                    _rollback(parent_fd, subdir.name, identity)
                    continue
                except OSError:
                    _rollback(parent_fd, subdir.name, identity)
                    raise

            try:
                if not os.path.samestat(identity, subdir.lstat()) or os.listdir(fd):
                    _rollback(parent_fd, subdir.name, identity)
                    continue
            except (FileNotFoundError, NotADirectoryError):
                _rollback(parent_fd, subdir.name, identity)
                continue

            archived: list[tuple[Path, Path]] = []
            for path in existing:
                try:
                    os.rename(path, path.name, dst_dir_fd=fd)
                except OSError:
                    if not archived:
                        _rollback(parent_fd, subdir.name, identity)
                    raise
                archived.append((path, subdir / path.name))

            return subdir, archived


class _ArchivedSession(TypedDict):
    slug: str
    path: Path
    files: list[str]


def _entries(directory: Path) -> list[Path]:
    """Cleanup can remove a directory between discovery and enumeration."""
    try:
        return list(directory.iterdir())
    except FileNotFoundError:
        return []


def _is_file(entry: Path) -> bool:
    try:
        return entry.is_file()
    except OSError:
        # A symlink may point through a directory we cannot traverse.
        return False


def list_archived_sessions(archive_base: Path) -> list[_ArchivedSession]:
    """List all archived sessions with their slug and path.

    Returns a list of dicts with keys ``slug``, ``path``, and ``files``.
    Sorted by directory modification time (newest first).
    """
    sessions: list[tuple[int, _ArchivedSession]] = []
    for d in _entries(archive_base):
        try:
            if not d.is_dir():
                continue
            entries = _entries(d)
            # Even a relative symlink that no longer resolves is an archived entry.
            if not entries:
                continue
            files = [f.name for f in entries if _is_file(f)]
            mtime = d.stat().st_mtime_ns
        except FileNotFoundError:
            continue
        sessions.append((mtime, {"slug": d.name, "path": d, "files": files}))
    sessions.sort(key=lambda item: item[0], reverse=True)
    return [session for _, session in sessions]


def load_archived_artifacts(archive_base: Path, slug: str | None = None) -> dict[str, str]:
    """Load artifact contents from an archived session.

    Args:
        archive_base: Parent archive directory.
        slug: Specific session slug to load. If None, loads the most
            recent archived session.

    Returns:
        Dict mapping filename to file content.
    """
    if not archive_base.exists():
        return {}

    if slug:
        subdir = archive_base / slug
        if not subdir.is_dir():
            return {}
    else:
        sessions = list_archived_sessions(archive_base)
        if not sessions:
            return {}
        subdir = sessions[0]["path"]

    artifacts = {}
    for f in _entries(subdir):
        if _is_file(f):
            try:
                artifacts[f.name] = f.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
    return artifacts
