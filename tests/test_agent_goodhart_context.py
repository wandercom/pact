"""Goodhart acceptance inputs must stay out of constrained agent requests."""

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from pact import agent
from tests.test_agent import _args, _env, _load_report, _request_agent_payload, _successful_openai

INTERFACE = "pact/loom/contracts/loom/interface.json"
CONTRACT = '{"component_id":"loom","name":"Loom","description":"Weave thread."}\n'
GOODHART = "pact/loom/tests/loom/goodhart"


@pytest.fixture
def write_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def write(relative, content):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    return write


def _capture(command, component="loom", *, source_root=None):
    roots = [source_root or f"src/{component}"] if command is agent.run_agent_repair else []
    args = _args(source_root=roots, output="report.json")
    env = _env(
        PACT_AGENT_COMPONENT=component,
        PACT_AGENT_COMPONENT_ID=component,
        PACT_AGENT_PROJECT=f"pact/{component}",
    )
    captured: dict[str, object] = {}
    fake_post = _successful_openai(captured, {
        "status": "no_change",
        "summary": "No changes needed",
        "changes": [],
    })
    with patch.object(agent, "_post_openai_response", side_effect=fake_post) as post:
        result = command(args, env=env)

    report = _load_report(Path("report.json"))
    assert result == 0, report["policy"]
    assert report["accepted"] is True
    post.assert_called_once()
    request = captured["request"]
    assert isinstance(request, dict)
    files = _request_agent_payload(request)["files"]
    assert isinstance(files, list)
    context = report["context"]
    assert isinstance(context, dict)
    assert context["files"] == len(files)
    return {item["path"]: item["content"] for item in files}, json.dumps(request), context


def test_repair_keeps_visible_tests_and_source_but_hides_goodhart_code(write_file):
    visible = {
        "pact/loom/tests/loom/contract_test.py": "def test_weave(): assert weave() == 'cloth'\n",
        "src/loom/weave.py": "def weave(): return 'cloth'\n",
        "src/loom/goodhart/pattern.py": "PATTERN = 'plain'\n",
    }
    for path, content in visible.items():
        write_file(path, content)
    write_file(f"{GOODHART}/goodhart_test.py", "def test_hidden(): assert weave() != 'HIDDEN-71'\n")

    files, request, _ = _capture(agent.run_agent_repair)

    assert files == visible
    assert "goodhart_test.py" not in request
    assert "HIDDEN-71" not in request


@pytest.mark.parametrize("source_root", ["services/api", "services/api/tests/scoring/goodhart/fixtures"])
def test_repair_keeps_goodhart_lookalikes_outside_pact_tests(write_file, source_root):
    visible = {
        "services/api/tests/scoring/goodhart/fixtures/card.txt": "blue\n",
        "pact/loom/examples/tests/scoring/goodhart/fixtures/card.txt": "green\n",
    }
    for path, content in visible.items():
        write_file(path, content)
    write_file("pact/loom/tests/scoring/goodhart/fixtures/card.txt", "HIDDEN-57\n")

    files, request, _ = _capture(agent.run_agent_repair, source_root=source_root)

    assert files == visible
    assert "HIDDEN-57" not in request


@pytest.mark.parametrize("command", [agent.run_agent_repair, agent.run_agent_spec_author])
def test_mixed_case_goodhart_directory_is_hidden(write_file, command):
    visible = "pact/loom/TeStS/loom/contract_test.py"
    write_file(visible, "def test_weave(): assert weave()\n")
    write_file("src/loom/weave.py", "def weave(): return 'cloth'\n")
    write_file("pact/loom/TeStS/loom/GoOdHaRt/fixtures/card.txt", "CARD-67\n")

    files, request, _ = _capture(command)

    assert visible in files
    assert "fixtures/card.txt" not in request
    assert "CARD-67" not in request


def test_repair_distinguishes_project_aliases_from_case_distinct_sources(write_file):
    write_file(INTERFACE, CONTRACT)
    # The second spelling may already refer to the project on this filesystem.
    aliases_project = Path("Pact/Loom").is_dir()
    source_root = "Pact/Loom/tests/loom/goodhart/fixtures"
    fixture = f"{source_root}/card.txt"
    write_file(fixture, "CARD-84\n")

    files, request, _ = _capture(agent.run_agent_repair, source_root=source_root)

    if aliases_project:
        assert files == {INTERFACE: CONTRACT}
        assert "CARD-84" not in request
    else:
        assert files == {INTERFACE: CONTRACT, fixture: "CARD-84\n"}


def test_spec_author_hides_goodhart_suite_and_digest(write_file):
    write_file(INTERFACE, CONTRACT)
    suite = write_file(
        f"{GOODHART}/goodhart_test_suite.json",
        json.dumps({"component_id": "loom", "contract_version": 1, "generated_code": "# MOON-41\n"}),
    )
    digest = hashlib.sha256(suite.read_bytes()).hexdigest()

    files, request, _ = _capture(agent.run_agent_spec_author)

    assert files == {INTERFACE: CONTRACT}
    assert "goodhart_test_suite.json" not in request
    assert "MOON-41" not in request
    assert digest not in request


def test_typescript_repair_hides_goodhart_code_and_nested_fixtures(write_file):
    visible = "pact/thread/tests/thread/contract_test.test.ts"
    test_code = 'test("spin", () => expect(spin()).toBe("yarn"));\n'
    write_file(visible, test_code)
    write_file("src/thread/spin.ts", 'export function spin() { return "yarn"; }\n')
    hidden = "pact/thread/tests/thread/goodhart"
    write_file(f"{hidden}/goodhart_test.test.ts", 'test("TWIST-52", () => expect(spin()).toBeTruthy());\n')
    write_file(f"{hidden}/fixtures/card.txt", "CARD-83\n")

    files, request, _ = _capture(agent.run_agent_repair, "thread")

    assert files[visible] == test_code
    assert "goodhart_test.test.ts" not in request
    assert "TWIST-52" not in request
    assert "fixtures/card.txt" not in request
    assert "CARD-83" not in request


def test_oversized_goodhart_test_does_not_change_repair_context(write_file):
    write_file("pact/loom/tests/loom/contract_test.py", "def test_weave(): assert weave()\n")
    write_file("src/loom/weave.py", "def weave(): return 'cloth'\n")
    visible, _, before = _capture(agent.run_agent_repair)

    write_file(f"{GOODHART}/goodhart_test.py", "#" * 60_001)
    files, _, after = _capture(agent.run_agent_repair)

    assert files == visible
    assert after["files"] == before["files"] == 2
    assert after["bytes"] == before["bytes"] == sum(len(text.encode("utf-8")) for text in visible.values())


def test_goodhart_files_do_not_consume_spec_author_candidate_limit(write_file):
    write_file(INTERFACE, CONTRACT)
    for index in range(81):
        write_file(f"{GOODHART}/case-{index:03}.txt", f"case {index}\n")

    files, _, context = _capture(agent.run_agent_spec_author)

    assert files == {INTERFACE: CONTRACT}
    assert context["files"] == 1
    assert context["bytes"] == len(CONTRACT.encode("utf-8"))


@pytest.mark.parametrize("command", [agent.run_agent_repair, agent.run_agent_spec_author])
def test_goodhart_files_are_never_opened(write_file, command):
    write_file(INTERFACE, CONTRACT)
    write_file("src/loom/weave.py", "def weave(): return 'cloth'\n")
    hidden_dir = write_file(f"{GOODHART}/goodhart_test.py", "# Hidden test\n").parent
    write_file(f"{GOODHART}/fixtures/card.txt", "CARD-29\n")
    write_file(f"{GOODHART}/goodhart_test_suite.json", '{"component_id":"loom","contract_version":1}\n')
    original_open = Path.open

    def guarded_open(path, *args, **kwargs):
        assert not path.resolve().is_relative_to(hidden_dir)
        return original_open(path, *args, **kwargs)

    with patch.object(Path, "open", guarded_open):
        _capture(command)


@pytest.mark.parametrize(("count", "size"), [
    pytest.param(1, 60_001, id="file-bytes"),
    pytest.param(81, 1, id="candidates"),
    pytest.param(4, 45_001, id="total-bytes"),
])
def test_visible_test_files_still_enforce_context_limits(write_file, count, size):
    for index in range(count):
        write_file(f"pact/api/tests/api/case-{index:03}.txt", "x" * size)

    with patch.object(agent, "_post_openai_response") as post:
        result = agent.run_agent_spec_author(_args(output="report.json"), env=_env())

    assert result == 2
    post.assert_not_called()
    policy = _load_report(Path("report.json"))["policy"]
    assert isinstance(policy, dict)
    assert any(item["name"] == "context" for item in policy["violations"])
