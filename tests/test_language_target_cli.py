"""Acceptance checks for the public Pact selectable-language CLI."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


TARGETS = ("python", "typescript", "php", "ruby", "rust", "go", "javascript")
TASK = "Implement twice(n), returning the input integer multiplied by two."


@pytest.fixture
def pact(tmp_path):
    """Use the CLI installed alongside pytest in the candidate environment."""
    executable = Path(sys.executable).with_name("pact")
    home = tmp_path / "home"
    home.mkdir()
    env = {
        "HOME": str(home),
        "PATH": os.pathsep.join([str(executable.parent), os.environ["PATH"]]),
        "PYTHONNOUSERSITE": "1",
    }

    def run(*args):
        return subprocess.run(
            [str(executable), *map(str, args)],
            cwd=tmp_path,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=60,
        )

    return run


def assert_unknown_target(invalid):
    assert invalid.returncode != 0, invalid.stdout
    diagnostic = invalid.stdout.casefold()
    assert "unobtainium" in diagnostic or (
        "language" in diagnostic and "python" in diagnostic
    ), invalid.stdout


def effective_language(project):
    config = yaml.safe_load((project / "pact.yaml").read_text(encoding="utf-8")) or {}
    return config.get("language", "python")


@pytest.mark.parametrize("target", [None, *TARGETS], ids=["default", *TARGETS])
def test_init_accepts_each_project_target(pact, tmp_path, target):
    """A user can create a project with each canonical name or the default."""
    project = tmp_path / "calculation"
    options = [] if target is None else ["--language", target]
    result = pact("init", project, *options)
    assert result.returncode == 0, result.stdout
    assert effective_language(project) == (target or "python")


def test_init_rejects_an_unknown_target(pact, tmp_path):
    """Explicit unknown targets must be diagnosed, never initialized as Python."""
    valid = pact("init", tmp_path / "valid", "--language", "python")
    assert valid.returncode == 0, valid.stdout
    invalid = pact("init", tmp_path / "invalid", "--language", "unobtainium")
    assert_unknown_target(invalid)


def write_spec(path, target):
    # JSON is a YAML input syntax. Keep both controls identical except for the target.
    spec = {
        "version": "1",
        "task": TASK,
        "config": {
            "language": target,
            "shaping": False,
            "processing_register": "pragmatic-implementation",
        },
    }
    path.write_text(json.dumps(spec), encoding="utf-8")


def test_spec_apply_rejects_an_unknown_target(pact, tmp_path):
    """A valid CLI default must not conceal an invalid explicit spec target."""
    project = tmp_path / "calculation"
    created = pact("init", project)
    assert created.returncode == 0, created.stdout

    spec = tmp_path / "build.yaml"
    write_spec(spec, "go")
    accepted = pact("spec", "apply", project, spec)
    assert accepted.returncode == 0, accepted.stdout
    assert effective_language(project) == "go"
    write_spec(spec, "unobtainium")
    assert_unknown_target(pact("spec", "apply", project, spec))
    assert effective_language(project) == "go"


def test_wizard_persists_its_requested_language(pact, tmp_path):
    """Noninteractive wizard projects must retain the operator's explicit choice."""
    project = tmp_path / "calculation"
    config = tmp_path / "wizard.yaml"
    config.write_text(json.dumps({
        "project_name": "demo", "description": TASK, "language": "rust",
        "run_interview": False,
    }), encoding="utf-8")
    result = pact("wizard", project, "--config", config)
    assert result.returncode == 0, result.stdout
    assert effective_language(project) == "rust"
