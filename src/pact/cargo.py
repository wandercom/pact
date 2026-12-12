"""Project-local Rust source and Cargo manifest inputs for offline certification."""

import os
import tomllib
from collections.abc import Iterator
from pathlib import Path


_EXCLUDED = {".git", ".kin", ".pact", ".venv", "node_modules", "__pycache__"}


def rust_inputs(root: Path, *, cargo_project: bool = False) -> Iterator[Path]:
    """Prune build trees before descent, including Cargo's marked custom target dirs."""
    def raise_walk_error(error: OSError) -> None:
        raise error

    for directory, children, names in os.walk(root, onerror=raise_walk_error):
        base = Path(directory)
        children[:] = [name for name in children if name not in _EXCLUDED]
        for name in children.copy():
            child = base / name
            # Cargo's target directory is disposable. A Rust module named
            # target has its own target.rs or target/mod.rs entry point.
            if name == "target" and "target.rs" not in names and (
                child.is_symlink() or not (child / "mod.rs").is_file()
            ):
                children.remove(name)
            elif child.is_symlink():
                if cargo_project:
                    raise ValueError(f"Cannot certify Rust inputs through a directory symlink: {child}")
                children.remove(name)
            elif (child / "CACHEDIR.TAG").is_file():
                children.remove(name)
        for name in names:
            if name.endswith(".rs") or name in ("Cargo.toml", "Cargo.lock"):
                path = base / name
                if cargo_project and path.is_symlink():
                    raise ValueError(f"Cannot certify a symlinked Cargo input: {path}")
                yield path


def manifest_config(text: str, path: Path) -> dict:
    try:
        config = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    library = config.get("lib", {})
    if not isinstance(library, dict) or not isinstance(library.get("path", ""), str):
        raise ValueError(f"{path}: expected a [lib] table with an optional string path")
    return config


def project_cargo_inputs(root: Path) -> set[Path]:
    """Bind the project's Rust files and manifests, including local dependency packages."""
    inputs = set(rust_inputs(root, cargo_project=True))
    for manifest in sorted(path for path in inputs if path.name == "Cargo.toml"):
        config = manifest_config(manifest.read_text(), manifest)

        # A relative path may leave the package (e.g. ../common) but its manifest
        # must be one of the project inputs. This also covers inherited dependencies.
        try:
            tables = [config, config.get("workspace", {}), *config.get("target", {}).values()]
            dependencies = [
                dep for table in tables
                for key in ("dependencies", "dev-dependencies", "build-dependencies",
                            "dev_dependencies", "build_dependencies")
                for dep in table.get(key, {}).values()
            ]
            dependencies.extend(dep for patch in config.get("patch", {}).values() for dep in patch.values())
            dependencies.extend(config.get("replace", {}).values())
            for dependency in dependencies:
                if isinstance(dependency, dict) and "path" in dependency:
                    local = (manifest.parent / dependency["path"] / "Cargo.toml").resolve()
                    if local not in inputs:
                        raise ValueError(f"{manifest}: local dependency {local} is outside the certified source set")
            build = config.get("package", {}).get("build")
        except (TypeError, AttributeError) as exc:
            raise ValueError(f"{manifest}: invalid Cargo package or dependency table") from exc

        library = config.get("lib", {}).get("path")
        for label, source in (("library", library), ("build script", build)):
            if isinstance(source, str) and (manifest.parent / source).resolve() not in inputs:
                raise ValueError(f"{manifest}: {label} {source!r} is outside the certified Rust source set")
    return inputs
