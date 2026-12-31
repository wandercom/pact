"""Check the checkout's ignore rules for metadata and the artifacts beside it."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest


ARTIFACTS = (
    "contracts/maple/interface.json",
    "src/lark/lark.py",
    "tests/fennel/contract_test.py",
    "tests/birch/goodhart/goodhart_test.py",
    "src/plum/glue.py",
    "fixtures/dune.meta.json/notes.json",
    "pebble.json",
    "fixtures/sand",
)
SIDECARS = tuple(f"{path}.meta.json" for path in ARTIFACTS)
TRACKABLE = ARTIFACTS + (
    "tests/fennel/contract_test_suite.json",
    "src/plum/settings.json",
    "fixtures/dune.meta.json/guide.py",
    "pebble.json.meta.json.bak",
)
EXISTING_IGNORES = (
    "__pycache__/stamp", "lark.pyc", "lark.pyo", "lark.pyd", "lark$py.class",
    "lark.egg-info/PKG-INFO", "lark.egg", "dist/package", "build/output", ".eggs/cache",
    ".venv/pyvenv.cfg", "venv/pyvenv.cfg", "env/pyvenv.cfg",
    ".idea/workspace.xml", ".vscode/settings.json", "notes.swp", "notes.swo", "notes~",
    ".pytest_cache/README.md", ".coverage", "htmlcov/index.html",
    ".DS_Store", "Thumbs.db", ".pact/state.json", ".env", "sample.key", "sample.pem",
    "model_pricing.json", ".envrc", ".direnv/cache", "fixtures/dune.meta.json/guide.pyc",
)


@pytest.fixture(scope="module")
def git_status(tmp_path_factory: pytest.TempPathFactory) -> set[str]:
    repo = tmp_path_factory.mktemp("sidecars")
    # Isolate Git from inherited repository settings, global excludes and templates.
    env = {
        "PATH": os.defpath,
        "HOME": str(repo),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
    }
    subprocess.run(["git", "init", "-q", "--template="], cwd=repo, env=env, check=True)
    gitignore = Path(__file__).resolve().parents[1] / ".gitignore"
    shutil.copyfile(gitignore, repo / ".gitignore")
    for path in SIDECARS + TRACKABLE + EXISTING_IGNORES:
        file = repo / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()

    result = subprocess.run(
        ["git", "status", "--porcelain", "--ignored", "--untracked-files=all"],
        cwd=repo, env=env, capture_output=True, text=True, check=True,
    )
    return set(result.stdout.splitlines())


@pytest.mark.parametrize("path", SIDECARS)
def test_git_ignores_metadata_sidecar(git_status: set[str], path: str) -> None:
    assert f"!! {path}" in git_status


@pytest.mark.parametrize("path", TRACKABLE)
def test_git_keeps_artifact_trackable(git_status: set[str], path: str) -> None:
    assert f"?? {path}" in git_status


@pytest.mark.parametrize("path", EXISTING_IGNORES)
def test_git_preserves_existing_ignores(git_status: set[str], path: str) -> None:
    assert f"!! {path}" in git_status
