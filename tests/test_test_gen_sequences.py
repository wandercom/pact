"""Saved test-gen outputs across source splits, coverage changes and retries."""

from __future__ import annotations

import ast
import asyncio
import json
import random
from pathlib import Path
from unittest.mock import patch

import pytest

from pact.schemas import (
    ComponentContract,
    ContractTestSuite,
    FunctionContract,
    PlanEvaluation,
    ResearchReport,
)
from pact.schemas_testgen import TestGenResult, ToolIndex
from pact.test_gen import run_test_gen
from tests.test_adopt import _stub_agent_factory


OUTPUT = Path(".pact") / "test-gen"
CUE = "def cue(): return 1\n"
BOW = "def bow(): return 2\n"
OLD_PLAY = b"def cue():\r\n    return 3\r\n"
OLD_CONSUMER = b"import old.play\n\ndef test_opening():\n    assert old.play.cue() == 3\n"


async def _contract(agent, source_code, module_path, function_names, tool_index=None):
    agent._budget.record_tokens(1000, 0)
    return ComponentContract(
        component_id=module_path.replace(".", "_"),
        name=module_path,
        description=f"Functions in {module_path}",
        functions=[
            FunctionContract(name=name, description=name, inputs=[], output_type="int")
            for name in function_names
        ],
    )


async def _author_tests(agent, contract, language="python"):
    agent._budget.record_tokens(1000, 0)
    if language == "typescript":
        code = 'import { ring } from "./bell";\ntest("ring", () => expect(ring()).toBe(1));\n'
    else:
        # Leave the rewrite from component ID to dotted module name to test-gen.
        code = "".join(
            f"from {contract.component_id} import {fn.name}\n"
            f"def test_{fn.name}(): assert isinstance({fn.name}(), int)\n"
            for fn in contract.functions
        )
    suite = ContractTestSuite(
        component_id=contract.component_id, contract_version=contract.version,
        test_language=language, generated_code=code,
    )
    research = ResearchReport(task_summary=contract.name)
    plan = PlanEvaluation(plan_summary=contract.name)
    return suite, research, plan


@pytest.fixture
def project(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.setattr("pact.tool_index.build_tool_index", lambda *args, **kwargs: ToolIndex())
    monkeypatch.setattr("pact.test_gen.AgentBase", _stub_agent_factory(budget_attached=True))
    monkeypatch.setattr("pact.test_gen.reverse_engineer_contract", _contract)
    monkeypatch.setattr("pact.agents.test_author.author_tests", _author_tests)
    return tmp_path


def _plan(project: Path) -> dict[str, set[str]]:
    saved = json.loads((project / OUTPUT / "plan.json").read_text())
    plan: dict[str, set[str]] = {}
    for entry in saved["entries"]:
        plan.setdefault(entry["module_name"], set()).add(entry["function_name"])
    return plan


def _imports(path: Path) -> set[tuple[str, str | None]]:
    imports: set[tuple[str, str | None]] = set()
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            imports.update((alias.name, None) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = "." * node.level + (node.module or "")
            imports.update((module, alias.name) for alias in node.names)
    return imports


def _check_saved(project: Path, result: TestGenResult, expected: dict[str, set[str]]):
    output = project / OUTPUT
    plan = _plan(project)
    assert plan == expected
    assert not result.dry_run
    assert result.contracts_generated == result.tests_generated == len(plan)
    contracts = {
        path.parent.name: json.loads(path.read_text())
        for path in (output / "contracts").glob("*/interface.json")
    }
    suites = {
        path.parent.name: json.loads(path.read_text())
        for path in (output / "tests").glob("*/test_suite.json")
    }
    code = {path.parent.name: path for path in (output / "tests").glob("*/contract_test.py")}
    imports = {module: _imports(path) for module, path in code.items()}
    assert contracts.keys() == plan.keys()
    assert suites.keys() == plan.keys()
    assert imports == {
        module: {(module, name) for name in names} for module, names in plan.items()
    }
    for module, names in plan.items():
        assert {fn["name"] for fn in contracts[module]["functions"]} == names
        assert contracts[module]["component_id"] == module.replace(".", "_")
        assert suites[module]["component_id"] == contracts[module]["component_id"]
        assert suites[module]["generated_code"] == code[module].read_text()


def _generate(project, expected):
    result = asyncio.run(run_test_gen(project))
    _check_saved(project, result, expected)
    return result


def _outputs(project, module):
    output = project / OUTPUT
    return (
        output / "contracts" / module / "interface.json",
        output / "tests" / module / "test_suite.json",
        output / "tests" / module / "contract_test.py",
    )


def _check_unchanged(before):
    assert {path: path.read_bytes() for path in before} == before


def _interrupt(project, phase):
    before = {
        path: path.read_bytes()
        for folder in ("contracts", "tests")
        for path in (project / OUTPUT / folder).glob("*/*") if path.is_file()
    }
    error = RuntimeError("generation interrupted")
    with patch(f"pact.test_gen.{phase}", side_effect=error):
        with pytest.raises(RuntimeError, match="generation interrupted"):
            asyncio.run(run_test_gen(project))
    _check_unchanged(before)


def _bow_consumer(project, layout):
    module = "whole" if layout == "whole" else "new.end"
    (project / "test_finale.py").write_text(
        f"import {module}\n\ndef test_finale():\n    assert {module}.bow() == 2\n"
    )


def _layout(project, layout):
    for name in ("whole.py", "new/play.py", "new/start.py", "new/end.py"):
        (project / name).unlink(missing_ok=True)
    if layout == "whole":
        (project / "whole.py").write_text(CUE + BOW)
    else:
        (project / "new").mkdir(exist_ok=True)
        (project / "new" / f"{layout}.py").write_text(CUE)
        (project / "new" / "end.py").write_text(BOW)
    _bow_consumer(project, layout)


def _check_original(project):
    assert (project / "old" / "play.py").read_bytes() == OLD_PLAY
    assert (project / "test_opening.py").read_bytes() == OLD_CONSUMER


def _whole(project):
    (project / "old").mkdir()
    (project / "old" / "play.py").write_bytes(OLD_PLAY)
    (project / "test_opening.py").write_bytes(OLD_CONSUMER)
    _layout(project, "whole")
    result = _generate(project, {"whole": {"cue"}})
    _check_original(project)
    return result


def test_split_with_matching_play_name_empties_plan(project):
    _whole(project)
    # The old.play consumer also covers new.play.cue by the existing suffix rule.
    _layout(project, "play")
    _generate(project, {})
    _check_original(project)


def test_split_with_uncovered_start_replaces_whole_import(project):
    _whole(project)
    _layout(project, "start")
    for _ in range(2):
        _generate(project, {"new.start": {"cue"}})
        _check_original(project)


@pytest.fixture
def bell_outputs(project):
    (project / "bell.py").write_text("def ring(): return 1\n")
    _generate(project, {"bell": {"ring"}})
    return {path: path.read_bytes() for path in _outputs(project, "bell")}


def test_dry_run_preserves_bell_until_full_generation(project, bell_outputs):
    contract, suite, code = _outputs(project, "bell")
    unrelated = [
        contract.with_name("notes.txt"), suite.with_name("notes.txt"), code.with_suffix(".bak"),
    ]
    for path in unrelated:
        path.write_bytes(b"Handwritten notes\r\n")

    (project / "test_bell.py").write_text("def test_ring(): pass\n")
    result = asyncio.run(run_test_gen(project, dry_run=True))
    assert result.dry_run
    assert result.contracts_generated == result.tests_generated == 0
    assert _plan(project) == {}
    _check_unchanged(bell_outputs)
    _generate(project, {})
    for path in unrelated:
        assert path.read_bytes() == b"Handwritten notes\r\n"


def test_cleanup_preserves_handwritten_files_with_generated_names(project, bell_outputs):
    contract, suite, code = _outputs(project, "manual")
    handwritten = {
        contract: b'{"name": "notes"}\n',
        suite: b'{"tests": []}\n',
        code: b"def test_manual(): assert True\n",
        code.with_suffix(".ts"): b"// Handwritten test\n",
    }
    for path, content in handwritten.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    (project / "bell.py").unlink()
    result = asyncio.run(run_test_gen(project))
    assert _plan(project) == {}
    assert result.contracts_generated == result.tests_generated == 0
    assert not any(path.exists() for path in bell_outputs)
    _check_unchanged(handwritten)


def test_cleanup_checks_each_file_even_in_a_generated_directory(project, bell_outputs):
    contract, suite, code = _outputs(project, "bell")
    handwritten = b"def test_handwritten(): assert True\n"
    code.write_bytes(handwritten)
    (project / "bell.py").unlink()
    asyncio.run(run_test_gen(project))
    assert not contract.exists()
    assert not suite.exists()
    assert code.read_bytes() == handwritten


def test_cleanup_recognizes_legacy_outputs_after_a_dry_run(project, bell_outputs):
    # Recreate the old writer's plan and three artifacts, without any new metadata.
    legacy = project / "legacy"
    for path in [project / OUTPUT / "plan.json", *bell_outputs]:
        destination = legacy / path.relative_to(project)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(path.read_bytes())

    # A regular Pact contract can also live in this audit directory.
    contract, _, code = _outputs(legacy, "manual")
    manual = ComponentContract(component_id="manual", name="Manual", description="Notes")
    contract.parent.mkdir()
    contract.write_text(manual.model_dump_json(indent=2))
    code.parent.mkdir()
    code.write_text("def test_manual(): assert True\n")
    before = {path: path.read_bytes() for path in (contract, code)}

    asyncio.run(run_test_gen(legacy, dry_run=True))
    assert _plan(legacy) == {}
    asyncio.run(run_test_gen(legacy))
    assert not any(path.exists() for path in _outputs(legacy, "bell"))
    _check_unchanged(before)


def test_current_module_does_not_overwrite_a_handwritten_test(project):
    (project / "bell.py").write_text("def ring(): return 1\n")
    _, _, code = _outputs(project, "bell")
    code.parent.mkdir(parents=True)
    handwritten = b"def test_handwritten(): assert True\n"
    code.write_bytes(handwritten)
    with pytest.raises(FileExistsError, match="contract_test.py"):
        asyncio.run(run_test_gen(project))
    assert code.read_bytes() == handwritten


def test_handwritten_edit_during_publication_survives_cleanup(project, bell_outputs):
    (project / "bell.py").unlink()
    contract, suite, code = _outputs(project, "bell")
    handwritten = b"def test_edited(): assert True\n"

    def edit_during_report(report):
        code.write_bytes(handwritten)
        return "# Audit\n"

    with patch("pact.test_gen.render_security_audit", edit_during_report):
        asyncio.run(run_test_gen(project))
    assert not contract.exists()
    assert not suite.exists()
    assert code.read_bytes() == handwritten


def test_retry_after_partial_write_removes_only_generated_files(project, bell_outputs):
    (project / "bell.py").rename(project / "chime.py")
    contract, suite, _ = _outputs(project, "chime")
    replace = Path.replace

    def interrupt(path, target):
        if target == suite:
            raise OSError("interrupted write")
        return replace(path, target)

    with patch.object(Path, "replace", interrupt):
        with pytest.raises(OSError, match="interrupted write"):
            asyncio.run(run_test_gen(project))
    _check_unchanged(bell_outputs)
    assert contract.is_file()
    (project / "chime.py").unlink()
    _generate(project, {})


def test_syntax_error_preserves_outputs_until_valid_empty_module(project, bell_outputs):
    source = project / "bell.py"
    source.write_text("def ring(\n")
    result = asyncio.run(run_test_gen(project))
    assert result.contracts_generated == result.tests_generated == 0
    _check_unchanged(bell_outputs)

    source.write_text("SILENT = True\n")
    _generate(project, {})


def test_source_repaired_during_indexing_preserves_outputs(project, bell_outputs):
    source = project / "bell.py"
    source.write_text("def ring(\n")

    def finish_edit(*args, **kwargs):
        source.write_text("def ring(): return 2\n")
        return ToolIndex()

    with patch("pact.tool_index.build_tool_index", finish_edit):
        asyncio.run(run_test_gen(project))
    _check_unchanged(bell_outputs)
    _generate(project, {"bell": {"ring"}})


@pytest.mark.parametrize("code", ["", "  \n"])
def test_missing_generated_code_preserves_previous_outputs(project, bell_outputs, code):
    (project / "bell.py").write_text("def chime(): return 2\n")
    suite = ContractTestSuite(component_id="bell", contract_version=1, generated_code=code)
    with patch("pact.test_gen.generate_tests_for_contract", return_value=suite):
        result = asyncio.run(run_test_gen(project))
    assert result.tests_generated == 0
    _check_unchanged(bell_outputs)
    _generate(project, {"bell": {"chime"}})


def test_slower_generation_cannot_publish_over_newer_run(project):
    (project / "bell.py").write_text("def ring(): return 1\n")
    saved = {}

    async def author_with_overlap(agent, contract, language="python"):
        if contract.name == "bell":
            (project / "bell.py").rename(project / "chime.py")
            newer = await run_test_gen(project)
            _check_saved(project, newer, {"chime": {"ring"}})
            for path in (project / OUTPUT).rglob("*"):
                if path.is_file():
                    saved[path] = path.read_bytes()
        return await _author_tests(agent, contract, language)

    with patch("pact.agents.test_author.author_tests", author_with_overlap):
        with pytest.raises(RuntimeError, match="superseded"):
            asyncio.run(run_test_gen(project))
    assert saved
    _check_unchanged(saved)
    assert not any(path.exists() for path in _outputs(project, "bell"))


@pytest.mark.parametrize("phase", ["reverse_engineer_contract", "generate_tests_for_contract"])
def test_retry_removes_flute_even_without_saved_suite(project, phase):
    (project / "flute.py").write_text("def trill(): return 1\n")
    (project / "drum.py").write_text("def tap(): return 2\n")
    _generate(project, {"flute": {"trill"}, "drum": {"tap"}})
    (project / "flute.py").unlink()
    contract, suite, code = _outputs(project, "flute")
    suite.unlink()
    _interrupt(project, phase)
    assert contract.is_file() and code.is_file()
    assert not suite.exists()
    _generate(project, {"drum": {"tap"}})


@pytest.mark.parametrize("budget,modules,counts", [
    (0.001, 1, (1, 0)), (0.001, 2, (1, 0)), (0.005, 2, (1, 1)),
])
def test_budget_stop_preserves_previous_outputs(project, bell_outputs, budget, modules, counts):
    (project / "bell.py").unlink()
    (project / "drum.py").write_text("def tap(): return 2\n")
    if modules == 2:
        (project / "flute.py").write_text("def trill(): return 3\n")

    # Each stub charges $0.003. Stop after a contract or after one complete module.
    with patch("pact.budget.pricing_for_model", return_value=(3.0, 15.0)):
        result = asyncio.run(run_test_gen(project, budget=budget))
    assert (result.contracts_generated, result.tests_generated) == counts
    _check_unchanged(bell_outputs)


def test_source_disappears_after_analysis_without_triggering_cleanup(project, bell_outputs):
    drum = (project / "bell.py").rename(project / "drum.py")

    def remove_source(*args, **kwargs):
        drum.unlink()
        return ToolIndex()

    with patch("pact.tool_index.build_tool_index", remove_source):
        result = asyncio.run(run_test_gen(project))
    assert _plan(project) == {"drum": {"ring"}}
    assert result.contracts_generated == result.tests_generated == 0
    _check_unchanged(bell_outputs)


def test_empty_plan_removes_generated_typescript_test(project):
    source = project / "bell.ts"
    source.write_text("export function ring() { return 1; }\n")
    result = asyncio.run(run_test_gen(project, language="typescript"))
    assert _plan(project) == {"bell": {"ring"}}
    assert result.contracts_generated == result.tests_generated == 1
    contract, suite, code = _outputs(project, "bell")
    files = (contract, suite, code.with_suffix(".ts"))
    assert all(path.is_file() for path in files)
    source.unlink()
    result = asyncio.run(run_test_gen(project, language="typescript"))
    assert _plan(project) == {}
    assert result.contracts_generated == result.tests_generated == 0
    assert not any(path.exists() for path in files)


@pytest.mark.parametrize("seed", range(10))
def test_generation_sequence(project, seed):
    rng = random.Random(seed)
    actions = ["play", "start", "restore", "consumer", "interrupt", "regenerate", "reload"]
    sequence = rng.choices(actions, weights=[4, 4, 5, 5, 3, 4, 3], k=50)
    assert set(sequence) == set(actions)
    layout = "whole"
    consumer = project / "test_finale.py"
    covered = True
    result = _whole(project)
    failures = []
    for step, action in enumerate(sequence):
        if action in ("play", "start", "restore"):
            layout = "whole" if action == "restore" else action
            _layout(project, layout)
            covered = True
        elif action == "consumer":
            if covered:
                consumer.unlink()
            else:
                _bow_consumer(project, layout)
            covered = not covered
        elif action == "interrupt":
            # Change layout with one old output missing and a half-written consumer.
            previous = sorted(_plan(project))
            if previous:
                rng.choice(_outputs(project, rng.choice(previous))).unlink()
            layout = "start" if layout == "whole" else "whole"
            _layout(project, layout)
            consumer.write_text("def test_finale(")
            covered = False
            _interrupt(project, "generate_tests_for_contract")
            _check_original(project)

        expected: dict[str, set[str]] = {}
        if layout != "play":
            expected["whole" if layout == "whole" else "new.start"] = {"cue"}
        if not covered:
            expected.setdefault("whole" if layout == "whole" else "new.end", set()).add("bow")
        if action != "reload":
            result = asyncio.run(run_test_gen(project))
        _check_original(project)
        # Finish the sequence even if an earlier generation left stale files.
        try:
            _check_saved(project, result, expected)
        except AssertionError as exc:
            failures.append(f"step {step} ({action}) {exc}")
    assert not failures, failures[0]
