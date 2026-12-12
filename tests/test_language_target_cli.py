"""Acceptance checks for the public Pact selectable-language CLI."""

import json
import os
import shutil
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import pytest
import yaml


TARGETS = ("python", "typescript", "php", "ruby", "rust", "go", "javascript")
TASK = "Implement twice(n), returning the input integer multiplied by two."


@pytest.fixture
def pact(tmp_path):
    """Run the candidate selected by pytest with an isolated user environment."""
    package = find_spec("pact")
    assert package and package.submodule_search_locations, "Install the candidate and its dependencies"
    package_root = Path(next(iter(package.submodule_search_locations))).parent
    home = tmp_path / "home"
    home.mkdir()
    env = {
        "HOME": str(home),
        "PATH": os.pathsep.join([str(Path(sys.executable).parent), os.environ["PATH"]]),
        "PYTHONPATH": str(package_root),
        "PYTHONNOUSERSITE": "1",
    }

    def run(*args, model_project=None, env_overrides=None):
        backend = Path(__file__).with_name("language_target_backend.py")
        events = tmp_path / "provider-events.jsonl"
        events.unlink(missing_ok=True)
        result = subprocess.run(
            [sys.executable, str(backend), str(model_project or ""), str(events), *map(str, args)],
            cwd=tmp_path,
            env=env | (env_overrides or {}),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=60,
        )
        if model_project is None:
            assert not events.exists(), f"Unexpected model work for {args}: {result.stdout}"
        return result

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


@pytest.mark.parametrize("mode", ["--plan-only", "--implement"])
def test_run_refuses_an_invalid_project_language_before_model_work(pact, tmp_path, mode):
    """An edited project must not start planning or implementation in a fallback language."""
    project = tmp_path / "calculation"
    spec = tmp_path / "build.yaml"
    write_spec(spec, "ruby")
    require_success(pact("init", project, "--spec", spec))
    config_file = project / "pact.yaml"
    config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    config["language"] = "unobtainium"
    config_file.write_text(yaml.safe_dump(config), encoding="utf-8")
    # With no model_project the provider records and fails any inference attempt.
    assert_unknown_target(pact("run", project, "--once", mode))


def require_success(result):
    assert result.returncode == 0, result.stdout


def test_ruby_plan_implementation_and_handoff(pact, tmp_path):
    """A Ruby handoff must accept twice(n) = 2*n and reject the same suite against 2*n+1."""
    if not shutil.which("ruby"):
        pytest.skip("Ruby CLI unavailable for native Minitest execution")
    project = tmp_path / "calculation"
    spec = tmp_path / "build.yaml"
    write_spec(spec, "ruby")
    require_success(pact("init", project, "--spec", spec))
    assert effective_language(project) == "ruby"
    plan = pact("run", project, "--once", "--plan-only", model_project=project)
    require_success(plan)
    contracts = project / "contracts"
    if not list(contracts.glob("*/interface.json")):
        require_success(pact("approve", project))
        plan = pact("run", project, "--once", "--plan-only", model_project=project)
        require_success(plan)

    interfaces = list(contracts.glob("*/interface.json"))
    assert len(interfaces) == 1, f"Expected a contract for the single calculation. {plan.stdout}"
    [interface] = interfaces
    component = interface.parent.name
    assert interface.with_suffix(".rb").is_file()
    tests = project / "tests" / component
    suite = json.loads((tests / "contract_test_suite.json").read_text(encoding="utf-8"))
    assert suite["test_language"] == "ruby"
    visible = {path.name: path.read_bytes() for path in tests.glob("*.rb")}
    assert visible, f"No visible Ruby tests for {component}"

    require_success(pact("run", project, "--once", "--implement", model_project=project))
    implementation = project / "src" / component / "twice.rb"
    correct = implementation.read_bytes()
    require_success(pact("handoff", project, component, "--validate"))
    require_success(pact("certify", project))

    implementation.write_text("def twice(n)\n  n * 2 + 1\nend\n", encoding="utf-8")
    rejected = pact("handoff", project, component, "--validate")
    assert rejected.returncode != 0, rejected.stdout
    assert visible == {path.name: path.read_bytes() for path in tests.glob("*.rb")}
    implementation.write_bytes(correct)
    require_success(pact("handoff", project, component, "--validate"))

    # Remove just the selected interpreter from a known-working PATH.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in ("git", "ruby"):
        path = shutil.which(tool)
        if path:
            (bin_dir / tool).symlink_to(path)
    restricted = {"PATH": str(bin_dir)}
    validate = ("handoff", project, component, "--validate")
    require_success(pact(*validate, env_overrides=restricted))
    (bin_dir / "ruby").unlink()
    missing_tool = pact(*validate, env_overrides=restricted)
    assert missing_tool.returncode != 0, missing_tool.stdout
    assert "ruby" in missing_tool.stdout.casefold(), missing_tool.stdout
    require_success(pact(*validate))
    require_success(pact("certify", project))

    # Certification previously succeeded. Replace the only implementation file
    # with a working calculation in a different language; stale success is unsafe.
    implementation.unlink()
    implementation.with_suffix(".py").write_text("def twice(n):\n    return n * 2\n", encoding="utf-8")
    wrong_language = pact("certify", project)
    assert wrong_language.returncode != 0, wrong_language.stdout
