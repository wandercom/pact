"""Copy existing source into an adoption destination without replacing it."""

from __future__ import annotations

import errno
import os
import shutil
import stat
import tempfile
from pathlib import Path
from typing import Literal


def _existing_status(
    source: Path, destination: Path,
) -> Literal["already_present", "conflict"] | None:
    """Only a regular file with identical bytes can stand in for the source."""
    try:
        info = destination.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode) or info.st_size != source.stat().st_size:
        return "conflict"

    # A link or FIFO could replace the regular file between lstat and open.
    def opener(name: str, flags: int) -> int:
        return os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK)

    try:
        current = open(destination, "rb", opener=opener)
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOENT, errno.EISDIR, errno.EACCES):
            return "conflict"
        raise

    with current, source.open("rb") as original:
        if not os.path.samestat(info, os.fstat(current.fileno())):
            return "conflict"
        while True:
            block = original.read(shutil.COPY_BUFSIZE)
            if block != current.read(shutil.COPY_BUFSIZE):
                return "conflict"
            if not block:
                break

        # The open file can still match after another writer replaces its name.
        try:
            latest = destination.lstat()
        except FileNotFoundError:
            return "conflict"
        if not os.path.samestat(info, latest) or info.st_mtime_ns != latest.st_mtime_ns:
            return "conflict"
        return "already_present"


def copy_source_for_adoption(
    source: str | Path, destination: str | Path,
) -> Literal["copied", "already_present", "conflict"]:
    """Publish an independent copy, preserving any entry at the proposed path.

    Only "copied" and "already_present" permit recording adoption metadata.
    Copy and publication errors other than a name collision propagate.
    """
    source = Path(source)
    destination = Path(destination)
    source_info = source.stat()
    if not stat.S_ISREG(source_info.st_mode) or destination.parent.is_symlink():
        return "conflict"
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
    except (FileExistsError, NotADirectoryError):
        return "conflict"

    status = _existing_status(source, destination)
    if status is not None:
        return status

    # Stage on the same filesystem. Linking the finished copy claims the
    # name atomically, even if another writer arrived after the check.
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".pact-") as directory:
        staged = Path(directory) / "source"
        shutil.copy2(source, staged)
        if staged.stat().st_size != source_info.st_size:
            raise OSError(f"Incomplete copy of {source}")
        try:
            os.link(staged, destination)
        except FileExistsError:
            return _existing_status(staged, destination) or "conflict"
    return "copied"
