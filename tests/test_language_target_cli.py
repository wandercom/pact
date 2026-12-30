"""Acceptance checks for the public Pact selectable-language CLI."""

import json
import os
import re
import shutil
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import pytest
import yaml

if __package__:
    from . import language_target_composition as composition
    from .language_target_fixtures import EXTENSIONS, render
else:
    import language_target_composition as composition
    from language_target_fixtures import EXTENSIONS, render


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
        "npm_config_offline": "true",
        "GOPROXY": "off",
        "GOTOOLCHAIN": "local",
        "CARGO_NET_OFFLINE": "true",
        # Keep the installed toolchain visible under the isolated HOME.
        "RUSTUP_HOME": os.environ.get("RUSTUP_HOME", str(Path.home() / ".rustup")),
        "RUSTUP_AUTO_INSTALL": "0",
    }

    def run(*args, model_project=None, implementation_response="correct", env_overrides=None,
            scenario="single"):
        backend = Path(__file__).with_name("language_target_backend.py")
        events = tmp_path / "provider-events.jsonl"
        previous_size = events.stat().st_size if events.exists() else 0
        result = subprocess.run(
            [sys.executable, str(backend), str(model_project or ""), str(events),
             implementation_response, scenario, *map(str, args)],
            cwd=tmp_path,
            env=env | (env_overrides or {}),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE if "--json" in args else subprocess.STDOUT,
            timeout=60,
        )
        if model_project is None and events.exists():
            assert events.stat().st_size == previous_size, f"Unexpected model work for {args}: {result.stdout}"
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


def write_spec(path, target, task=TASK):
    # JSON is a YAML input syntax. Keep both controls identical except for the target.
    spec = {
        "version": "1",
        "task": task,
        "config": {
            "shaping": False,
            "processing_register": "pragmatic-implementation",
            # Select the API backend for every role so all model work reaches the offline fixture.
            "role_backends": {
                "code_author": "anthropic",
                "test_author": "anthropic",
                "trace_analyst": "anthropic",
                "decomposer": "anthropic",
                "contract_author": "anthropic",
            },
        },
    }
    if target is not None:
        spec["config"]["language"] = target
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


def visible_counts(result):
    # The component CLI reports the passed/total pair. Tie that pair to its
    # passed label so that an unrelated fraction cannot stand in for native work.
    for line in result.stdout.splitlines():
        if "pass" in line.lower():
            match = re.search(r"\b(\d+)\s*/\s*(\d+)\b", line)
            if match:
                return tuple(map(int, match.groups()))
    pytest.fail(f"No passed/total result for the selected component:\n{result.stdout}")


def run_visible_control(pact, project, component):
    result = pact("test", project, component)
    require_success(result)
    assert visible_counts(result) == (3, 3), result.stdout


def certificate(pact, project, *, expect_success=False):
    result = pact("certify", project, "--json")
    try:
        report = json.loads(result.stdout)
    except ValueError as error:
        pytest.fail(f"Certification did not return JSON: {error}\n{result.stdout}\n{result.stderr}")
    assert report["verdict"], report
    if expect_success:
        assert result.returncode == 0, report
        assert report["verdict"] == "pass", report
    else:
        assert result.returncode != 0, report
        assert report["verdict"] != "pass", report
    return report


def certified_calculation(pact, project, component):
    report = certificate(pact, project, expect_success=True)
    visible = report["visible_results"][component]
    assert (visible["passed"], visible["total"]) == (3, 3), report
    for suite in ("goodhart_results", "emission_results"):
        counts = report[suite][component]
        assert counts["passed"] == counts["total"] > 0, report


def rejected_delivery(state, component):
    if state["status"] == "failed":
        return True
    if not state["phase"].startswith("diagnos"):
        return False
    tasks = state["component_tasks"]
    if isinstance(tasks, dict):
        task = tasks.get(component)
        if isinstance(task, str):
            return task == "failed"
        if isinstance(task, dict):
            return task.get("status") == "failed"
        tasks = tasks.values()
    return any(isinstance(task, dict) and task.get("component_id") == component
               and task.get("status") == "failed" for task in tasks)


def run_bursts(pact, project, mode, *, implementation_response="correct", scenario="single",
               rejected_component=None):
    """Follow actual scheduler transitions, including active bursts with no artifacts yet."""
    history = []
    state_file = project / ".pact" / "state.json"
    for _ in range(32):
        result = pact("run", project, "--once", mode, model_project=project,
                      implementation_response=implementation_response, scenario=scenario)
        assert state_file.is_file(), result.stdout
        state = json.loads(state_file.read_text(encoding="utf-8"))
        phase, status = state["phase"], state["status"]
        reason = state.get("pause_reason") or ""
        history.append((phase, status, reason))
        diagnostic = f"{mode} history={history} state={state}\n{result.stdout}"
        if rejected_component is not None and rejected_delivery(state, rejected_component):
            return state
        assert status not in {"failed", "budget_exceeded"}, diagnostic
        assert result.returncode == 0, diagnostic
        if status == "completed":
            assert mode == "--implement", diagnostic
            return state
        if status == "active":
            continue
        assert status == "paused", diagnostic
        # One additional burst lets the normal opt-in transition clear a previous plan-only pause.
        if reason.startswith("Plan-only mode"):
            if mode == "--plan-only":
                return state
            assert len(history) == 1 or history[-1] != history[-2], diagnostic
        elif phase == "interview" or "interview" in reason.casefold():
            assert len(history) == 1 or history[-1] != history[-2], diagnostic
            require_success(pact("approve", project))
        else:
            pytest.fail(diagnostic)
    pytest.fail(f"{mode} exhausted its scheduler-burst bound. {history}")


def plan_calculation(pact, tmp_path, target):
    project = tmp_path / "calculation"
    spec = tmp_path / "build.yaml"
    write_spec(spec, target)
    require_success(pact("init", project, "--spec", spec))
    target = target or "python"
    assert effective_language(project) == target
    contracts = project / "contracts"
    state = run_bursts(pact, project, "--plan-only")

    interfaces = list(contracts.glob("*/interface.json"))
    assert len(interfaces) == 1, f"Expected a contract for the single calculation. {state}"
    [interface] = interfaces
    component = interface.parent.name
    extension = EXTENSIONS[target]
    suffixes = {f".{extension}"}
    if target == "python":
        suffixes.add(".pyi")
    assert any(path.suffix in suffixes and path.stat().st_size
               for path in interface.parent.glob("interface.*")), f"No native interface for {component}"
    tests = project / "tests" / component
    suite = json.loads((tests / "contract_test_suite.json").read_text(encoding="utf-8"))
    assert suite["test_language"] == target
    assert visible_tests(tests, extension), f"No visible {target} tests for {component}"
    require_success(pact("handoff", project, component))
    require_success(pact("handoff", project, component, "--validate"))
    return project, component


def test_ruby_plan_only_handoff(pact, tmp_path):
    """A developer can implement the plan-only handoff and run its selected tests."""
    project, component = plan_calculation(pact, tmp_path, "ruby")
    if not shutil.which("ruby"):
        pytest.skip("Ruby unavailable to execute the generated handoff")
    module = component.replace("-", "_")
    source = project / "src" / component / f"{module}.rb"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(render("source", "ruby", component), encoding="utf-8")
    run_visible_control(pact, project, component)


def test_ruby_parent_uses_its_declared_child(pact, tmp_path):
    """Changing only the child must change the parent's observed 2*n+1 result."""
    parent, child = composition.PARENT, composition.CHILD
    project = tmp_path / "composed"
    spec = tmp_path / "build.yaml"
    write_spec(spec, "ruby", composition.TASK)
    require_success(pact("init", project, "--spec", spec))
    run_bursts(pact, project, "--plan-only", scenario="composition")
    if not shutil.which("ruby"):
        pytest.skip("Ruby unavailable for the composed calculation")

    for part in (parent, child):
        require_success(pact("handoff", project, part.id, "--validate"))
    state = run_bursts(pact, project, "--implement", scenario="composition")
    parent_source = project / "src" / parent.id / f"{parent.module}.rb"
    child_source = project / "src" / child.id / f"{child.module}.rb"
    assert parent_source.is_file() and child_source.is_file(), state

    run_visible_control(pact, project, parent.id)
    parent_code = parent_source.read_bytes()
    tests = project / "tests" / parent.id
    parent_suite = visible_tests(tests, "rb")
    correct_child = child_source.read_bytes()
    assert correct_child.count(b"n * 2") == 1
    try:
        child_source.write_bytes(correct_child.replace(b"n * 2", b"n * 2 + 1"))
        wrong = pact("test", project, parent.id)
        assert wrong.returncode != 0, wrong.stdout
        assert visible_counts(wrong) == (0, 3), wrong.stdout
    finally:
        child_source.write_bytes(correct_child)

    assert parent_source.read_bytes() == parent_code
    assert visible_tests(tests, "rb") == parent_suite
    run_visible_control(pact, project, parent.id)
    report = certificate(pact, project, expect_success=True)
    for part in (parent, child):
        counts = report["visible_results"][part.id]
        assert (counts["passed"], counts["total"]) == (3, 3), report


def visible_tests(directory, extension):
    return {path.relative_to(directory): path.read_bytes() for path in directory.rglob(f"*.{extension}")}


def implement_calculation(pact, tmp_path, target):
    project, component = plan_calculation(pact, tmp_path, target)
    target = target or "python"
    executable = {"php": "php", "ruby": "ruby", "rust": "rustc", "go": "go",
                  "typescript": "node", "javascript": "node"}.get(target)
    if executable and not shutil.which(executable):
        pytest.skip(f"{executable} unavailable for {target} execution; planning completed")
    module = component.replace("-", "_")
    implementation = project / "src" / component / f"{module}.{EXTENSIONS[target]}"
    state = run_bursts(pact, project, "--implement")
    assert implementation.is_file(), state
    return project, component, implementation


@pytest.mark.parametrize("target", [None, *TARGETS], ids=["default", *TARGETS])
def test_calculation_plan_implementation_and_handoff(pact, tmp_path, target):
    """The same native tests must accept twice(n) = 2*n and reject 2*n+1."""
    project, component, implementation = implement_calculation(pact, tmp_path, target)
    directory = project / "tests" / component
    extension = EXTENSIONS[target or "python"]
    before = visible_tests(directory, extension)
    correct = implementation.read_bytes()
    assert correct.count(b"* 2") == 1, "Cannot apply the declared arithmetic mutation to the fixture"
    run_tests = ("test", project, component)
    run_visible_control(pact, project, component)

    implementation.write_bytes(correct.replace(b"* 2", b"* 2 + 1"))
    rejected = pact(*run_tests)
    assert rejected.returncode != 0, rejected.stdout
    passed, total = visible_counts(rejected)
    assert 0 <= passed < total, rejected.stdout
    assert before == visible_tests(directory, extension)
    implementation.write_bytes(correct)
    run_visible_control(pact, project, component)
    certified_calculation(pact, project, component)


def test_missing_ruby_runtime_fails_validation(pact, tmp_path):
    """Removing only the working runtime must prevent a successful handoff."""
    project, component, _ = implement_calculation(pact, tmp_path, "ruby")
    # Remove just the selected interpreter from a known-working PATH.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in ("git", "uname", "ruby"):
        path = shutil.which(tool)
        if path:
            (bin_dir / tool).symlink_to(path)
    restricted = {"PATH": str(bin_dir)}
    run_tests = ("test", project, component)
    working = pact(*run_tests, env_overrides=restricted)
    require_success(working)
    assert visible_counts(working) == (3, 3), working.stdout
    (bin_dir / "ruby").unlink()
    missing_tool = pact(*run_tests, env_overrides=restricted)
    assert missing_tool.returncode != 0, missing_tool.stdout
    assert "ruby" in missing_tool.stdout.casefold(), missing_tool.stdout


def test_successful_ruby_process_without_executed_tests_fails_validation(pact, tmp_path):
    """A successful interpreter exit while loading the module cannot certify any check."""
    project, component, implementation = implement_calculation(pact, tmp_path, "ruby")
    run_tests = ("test", project, component)
    require_success(pact(*run_tests))
    # Every suite requires this module before running its checks. The real process
    # exits successfully, leaving the same nonempty planned test-case inventory.
    implementation.write_bytes(b"exit(0)\n" + implementation.read_bytes())
    no_checks = pact(*run_tests)
    assert no_checks.returncode != 0, no_checks.stdout


def test_certification_rejects_replacement_in_another_language(pact, tmp_path):
    """A previously certified project cannot certify changed, wrong-language source."""
    project, component, implementation = implement_calculation(pact, tmp_path, "ruby")
    require_success(pact("handoff", project, component, "--validate"))
    certified_calculation(pact, project, component)

    # Certification previously succeeded. Replace the only implementation file
    # with a working calculation in a different language; stale success is unsafe.
    implementation.unlink()
    implementation.with_suffix(".py").write_text("def twice(n):\n    return n * 2\n", encoding="utf-8")
    wrong_language = certificate(pact, project)
    visible = wrong_language["visible_results"].get(component)
    assert not visible or visible["total"] == 0 or visible["passed"] < visible["total"], wrong_language


@pytest.mark.parametrize("response", ["wrong-language", "wrong-result"])
def test_implementation_rejects_a_bad_model_delivery(pact, tmp_path, response):
    """Correct planning cannot make an unrunnable or incorrect implementation certifiable."""
    project, component = plan_calculation(pact, tmp_path, "go")
    if not shutil.which("go"):
        pytest.skip("Go unavailable for native integration check")
    state = run_bursts(pact, project, "--implement", implementation_response=response,
                       rejected_component=component)
    requests = (tmp_path / "provider-events.jsonl").read_text(encoding="utf-8").splitlines()
    assert any(json.loads(item).get("delivery") == response for item in requests), state
    assert rejected_delivery(state, component), state
    source = project / "src" / component / f"{component.replace('-', '_')}.go"
    if source.is_file():
        tested = pact("test", project, component)
        assert tested.returncode != 0, tested.stdout
        if response == "wrong-result":
            passed, total = visible_counts(tested)
            assert 0 <= passed < total, tested.stdout
    report = certificate(pact, project)
    visible = report["visible_results"].get(component)
    assert not visible or visible["total"] == 0 or visible["passed"] < visible["total"], report
