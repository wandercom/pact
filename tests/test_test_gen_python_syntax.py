"""Only publish generated Python tests that compile after import rewriting."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import patch

from pact.test_gen import run_test_gen
from tests.test_test_gen_sequences import (
    OUTPUT,
    _author_tests,
    _check_unchanged,
    _generate,
    _outputs,
    _plan,
    project as project,
)


def _run_with_code(project, **code_by_component):
    async def author_tests(agent, contract, language="python"):
        suite, research, plan = await _author_tests(agent, contract, language)
        suite.generated_code = code_by_component[contract.component_id]
        return suite, research, plan

    with patch("pact.agents.test_author.author_tests", author_tests):
        return asyncio.run(run_test_gen(project))


def _module_files(project):
    return {
        path
        for folder in ("contracts", "tests")
        for path in (project / OUTPUT / folder).rglob("*") if path.is_file()
    }


def _check_syntax_report(caplog, module, detail):
    messages = [message.lower() for message in caplog.messages if module in message]
    assert any("syntax" in message or detail in message for message in messages), caplog.text


def test_unclosed_parenthesis_publishes_no_module_files(project, caplog):
    (project / "ripple.py").write_text("def wave(): return 1\n")
    result = _run_with_code(
        project, ripple="from ripple import wave\ndef test_wave(): assert wave(\n",
    )

    assert result.tests_generated == 0
    assert not _module_files(project)
    _check_syntax_report(caplog, "ripple", "never closed")


def test_missing_indented_body_preserves_previous_outputs(project, caplog):
    source = project / "shell.py"
    source.write_text("def open_shell(): return 1\n")
    _generate(project, {"shell": {"open_shell"}})
    before = {path: path.read_bytes() for path in _outputs(project, "shell")}

    # Change the contract too, so even publishing just the new contract is visible.
    source.write_text("def close_shell(): return 2\n")
    result = _run_with_code(
        project,
        shell="from shell import close_shell\ndef test_close_shell():\nassert close_shell() == 2\n",
    )

    assert _module_files(project) == before.keys()
    _check_unchanged(before)
    assert result.tests_generated == 0
    _check_syntax_report(caplog, "shell", "indented block")


def test_return_outside_function_preserves_outputs_after_rename(project, caplog):
    source = project / "lane.py"
    source.write_text("def turn(): return 1\n")
    _generate(project, {"lane": {"turn"}})
    before = {path: path.read_bytes() for path in _outputs(project, "lane")}

    source.rename(project / "bend.py")
    # A top-level return parses into an AST but cannot compile as a module.
    result = _run_with_code(
        project, bend="from bend import turn\ndef test_turn(): assert turn() == 1\nreturn\n",
    )

    assert _module_files(project) == before.keys()
    _check_unchanged(before)
    assert result.tests_generated == 0
    _check_syntax_report(caplog, "bend", "outside function")


def test_broken_suite_does_not_block_or_execute_valid_suite(project, caplog):
    (project / "reef.py").write_text("def grow(): return 1\n")
    # Give sand higher complexity so the broken suite comes first.
    (project / "sand.py").write_text("def sift(n=1): return n if n > 0 else 0\n")
    marker = project / "executed"
    valid = (
        "from pathlib import Path\n"
        f"Path({str(marker)!r}).touch()\n"
        "from reef import grow\n"
        "def test_grow(): assert grow() == 1\n"
    )
    result = _run_with_code(
        project,
        reef=valid,
        sand="from sand import sift\ndef test_sift()\n    assert sift() == 1\n",
    )

    assert not marker.exists()
    assert result.tests_generated == 1
    contract, suite, code = _outputs(project, "reef")
    assert _module_files(project) == {contract, suite, code}
    assert json.loads(contract.read_text())["component_id"] == "reef"
    assert json.loads(suite.read_text())["generated_code"] == code.read_text() == valid
    _check_syntax_report(caplog, "sand", "expected ':'")


def test_valid_import_becomes_invalid_after_dotted_rewrite(project, caplog):
    (project / "class").mkdir()
    (project / "class" / "spray.py").write_text("def mist(): return 1\n")
    authored = "from class_spray import mist\ndef test_mist(): assert mist() == 1\n"
    compile(authored, "contract_test.py", "exec")
    result = _run_with_code(project, class_spray=authored)

    assert _plan(project) == {"class.spray": {"mist"}}
    assert result.tests_generated == 0
    assert not _module_files(project)
    _check_syntax_report(caplog, "class.spray", "invalid syntax")
