"""Acceptance checks for the public Pact selectable-language CLI."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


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


def test_init_rejects_an_unknown_target(pact, tmp_path):
    """Explicit unknown targets must be diagnosed, never initialized as Python."""
    valid = pact("init", tmp_path / "valid", "--language", "python")
    assert valid.returncode == 0, valid.stdout

    invalid = pact("init", tmp_path / "invalid", "--language", "unobtainium")
    assert invalid.returncode != 0, invalid.stdout
    diagnostic = invalid.stdout.casefold()
    assert "unobtainium" in diagnostic or (
        "language" in diagnostic and "python" in diagnostic
    ), invalid.stdout
