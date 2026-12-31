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

import fcntl
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import datetime
from pathlib import Path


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


def _unique_dir(parent: Path, slug: str) -> Path:
    """Reserve parent/slug, parent/slug-2, ... exclusively."""
    suffix = 1
    while True:
        candidate = parent / (slug if suffix == 1 else f"{slug}-{suffix}")
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            suffix += 1
        except FileNotFoundError:
            # Cleanup removed the parent. Retry the same name.
            parent.mkdir(parents=True, exist_ok=True)


@contextmanager
def _exclude_cleanup(archive_base: Path) -> Iterator[None]:
    """Share the project state lock with writers, excluding clear_state()."""
    state_dir = archive_base.parent
    if state_dir.name.casefold() != ".pact":
        yield
        return

    state_dir.mkdir(parents=True, exist_ok=True)
    lock = state_dir / ".state.lock"
    flags = os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
    while True:
        fd = os.open(lock, flags, 0o666)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH)
            # Like ProjectManager._file_lock, retry if cleanup detached a
            # hardlinked sidecar while we waited for the lock.
            try:
                current = lock.lstat()
            except FileNotFoundError:
                continue
            if os.path.samestat(os.fstat(fd), current):
                yield
                return
        finally:
            os.close(fd)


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

    with _exclude_cleanup(archive_base):
        archive_base.mkdir(parents=True, exist_ok=True)
        subdir = _unique_dir(archive_base, slug)
        # Pin the destination even for standalone archives without a state
        # lock. A replacement at the same path must never receive our moves.
        fd = os.open(subdir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        archived: list[tuple[Path, Path]] = []
        try:
            for path in existing:
                os.rename(path, path.name, dst_dir_fd=fd)
                archived.append((path, subdir / path.name))
        except OSError:
            if not archived:
                # Never remove populated sessions or mask the move error.
                with suppress(OSError):
                    if os.path.samestat(os.fstat(fd), subdir.lstat()):
                        subdir.rmdir()
            raise
        finally:
            os.close(fd)

    return subdir, archived


def _entries(directory: Path) -> list[Path]:
    """Snapshot names even when cleanup races with enumeration."""
    try:
        return list(directory.iterdir())
    except FileNotFoundError:
        return []


def list_archived_sessions(archive_base: Path) -> list[dict[str, str | Path]]:
    """List all archived sessions with their slug and path.

    Returns a list of dicts with keys ``slug``, ``path``, and ``files``.
    Sorted by directory modification time (newest first).
    """
    if not archive_base.exists():
        return []
    sessions = []
    for d in _entries(archive_base):
        try:
            if not d.is_dir():
                continue
            entries = _entries(d)
            # A moved relative link can be the only entry and no longer resolve.
            if not entries:
                continue
            mtime = d.stat().st_mtime
        except FileNotFoundError:
            continue
        files = [f.name for f in entries if f.is_file()]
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
        if f.is_file():
            try:
                artifacts[f.name] = f.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
    return artifacts
