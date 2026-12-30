"""Repository-relative names shared by component inputs."""

from contextlib import contextmanager
from contextvars import ContextVar
from os.path import normpath
from pathlib import Path


_entries: ContextVar[dict[Path, dict[str, list[Path]]] | None] = ContextVar(
    "component_entries", default=None,
)


@contextmanager
def component_name_cache():
    """Share directory listings only during a bulk read."""
    token = _entries.set({})
    try:
        yield
    finally:
        _entries.reset(token)


def canonical_component_name(
    component_id: str, project_dir: Path, *, audit_root: Path | None = None,
) -> str:
    """Return the on-disk spelling of a component relative to its project."""
    if not component_id or not str(component_id).strip():
        raise ValueError("Component name cannot be empty")

    root = Path(project_dir).resolve()
    supplied = Path(component_id)
    if not supplied.is_absolute():
        depth = 0
        for part in supplied.parts:
            depth += -1 if part == ".." else 1
            if depth < 0:
                raise ValueError(f"Component path outside repository: {component_id}")
    path = (root / supplied).resolve()
    prefix = Path(*path.parts[:len(root.parts)])
    if prefix != root and not (prefix.is_dir() and prefix.samefile(root)):
        raise ValueError(f"Component path outside repository: {component_id}")
    # Resolve links for containment only. A root link such as meter -> src/meter
    # still names the component meter under each artifact directory.
    logical = Path(normpath(root / supplied))
    relative = (logical if logical.is_relative_to(prefix) else path).relative_to(prefix)
    if path == prefix or not relative.parts:
        raise ValueError("Component name cannot be the repository root")

    # A logical component may exist only in an artifact tree. Use directory
    # entries for case-only renames, but never fold distinct directories.
    audit = audit_root or root
    bases = (
        (root / "src", root),
        (audit / "contracts", audit),
        (root, root),
        (audit / "tests", audit),
    )
    name = Path()
    for part in relative.parts:
        spelling = None
        for base, owner in bases:
            candidate = base / name / part
            if not candidate.resolve().is_relative_to(owner):
                raise ValueError(f"Component path outside repository: {component_id}")
            if spelling is None and candidate.is_dir():
                cache = _entries.get()
                parent = candidate.parent
                if cache is None:
                    entries = parent.iterdir()
                else:
                    if parent not in cache:
                        cache[parent] = {}
                        for entry in parent.iterdir():
                            cache[parent].setdefault(entry.name.casefold(), []).append(entry)
                    entries = cache[parent].get(part.casefold(), [])
                for entry in entries:
                    if entry.name.casefold() == part.casefold() and entry.samefile(candidate):
                        spelling = entry.name
                        break
        name /= spelling or part
    return name.as_posix()
