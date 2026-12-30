"""Repository-relative names shared by component inputs."""

from pathlib import Path


def canonical_component_name(component_id: str, project_dir: Path) -> str:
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
    if not path.is_relative_to(root):
        raise ValueError(f"Component path outside repository: {component_id}")
    relative = path.relative_to(root)
    if not relative.parts:
        raise ValueError("Component name cannot be the repository root")

    # A logical component may exist only in an artifact tree. Use directory
    # entries for case-only renames, but never fold distinct directories.
    name = Path()
    for part in relative.parts:
        spelling = None
        for base in (root / "src", root / "contracts", root, root / "tests"):
            candidate = base / name / part
            if not candidate.resolve().is_relative_to(root):
                raise ValueError(f"Component path outside repository: {component_id}")
            if spelling is None and candidate.is_dir():
                for entry in candidate.parent.iterdir():
                    if entry.name.casefold() == part.casefold() and entry.samefile(candidate):
                        spelling = entry.name
                        break
        name /= spelling or part
    return name.as_posix()
