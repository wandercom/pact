"""Git visibility of Pact artifacts and their generated metadata."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest


ARTIFACTS = (
    "contracts/reed/interface.json",
    "src/fern/fern.py",
    "tests/sprig/contract_test.py",
    "tests/grove/goodhart/goodhart_test.py",
    "src/box/glue.py",
)


@pytest.fixture
def visible_files(tmp_path: Path) -> set[str]:
    git_env = {"PATH": os.defpath, "HOME": str(tmp_path), "GIT_CONFIG_NOSYSTEM": "1"}
    subprocess.run(
        ["git", "init", "--quiet", "--template="], cwd=tmp_path, env=git_env, check=True,
    )
    shutil.copyfile(Path(__file__).resolve().parents[1] / ".gitignore", tmp_path / ".gitignore")

    for name in ARTIFACTS:
        artifact = tmp_path / name
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.touch()
        Path(str(artifact) + ".meta.json").write_text("{}")
    (tmp_path / "src/box/settings.json").write_text("{}")

    result = subprocess.run(
        ["git", "-c", f"core.excludesFile={os.devnull}",
         "ls-files", "--others", "--exclude-standard"],
        cwd=tmp_path, env=git_env, capture_output=True, text=True, check=True,
    )
    return set(result.stdout.splitlines())


@pytest.mark.parametrize("artifact", ARTIFACTS)
def test_generated_sidecar_is_ignored(visible_files, artifact):
    assert f"{artifact}.meta.json" not in visible_files


@pytest.mark.parametrize("artifact", [*ARTIFACTS, "src/box/settings.json"])
def test_artifact_remains_visible(visible_files, artifact):
    assert artifact in visible_files
