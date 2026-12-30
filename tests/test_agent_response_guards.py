"""Rejected repairs must explain the failure and leave the source untouched."""

import json
from unittest.mock import patch

import pytest

from pact import agent
from tests.test_agent import _args, _env, _response, _workspace

TARGET = "services/api/handler.py"
REPLACEMENT = "def handler():\n    return False\n"


@pytest.fixture
def completed():
    response = _response({
        "status": "changed",
        "summary": "Change the handler result",
        "changes": [{"path": TARGET, "content": REPLACEMENT}],
    })
    response["status"] = "completed"
    return response


@pytest.fixture
def repair(tmp_path, monkeypatch):
    monkeypatch.chdir(_workspace(tmp_path))

    def run(response, output="report.json"):
        args = _args(source_root=["services/api"], apply=True, output=output)
        with patch.object(agent, "_post_openai_response", return_value=response) as post:
            code = agent.run_agent_repair(args, env=_env())
        post.assert_called_once()
        return code

    return run


def assert_rejected(repair, tmp_path, response, message, name="agent"):
    target = tmp_path / TARGET
    original = target.read_bytes()
    assert repair(response) == 1
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["accepted"] is False
    assert report["agent"]["applied_paths"] == []
    assert target.read_bytes() == original
    assert any(
        item["name"] == name and message in item["message"]
        for item in report["policy"]["violations"]
    ), report["policy"]


@pytest.mark.parametrize(("field", "details", "diagnostic"), [
    ("error", {"message": "request failed"}, "OpenAI response returned error"),
    ("incomplete_details", {"reason": "max_output_tokens"}, "OpenAI response is incomplete"),
])
def test_completed_response_with_failure_metadata(repair, tmp_path, completed, field, details, diagnostic):
    completed[field] = details
    assert_rejected(repair, tmp_path, completed, diagnostic, name="openai-response")


def test_blocked_repair_preserves_reason(repair, tmp_path):
    reason = "Missing handler return type"
    response = _response({"status": "blocked", "summary": reason, "changes": []})
    assert_rejected(repair, tmp_path, response, reason)


@pytest.mark.parametrize(("fields", "diagnostic"), [
    ({"content": "bad\x00content"}, f"agent content for {TARGET} contains NUL"),
    ({"append": True}, "agent change 0 has unsupported keys: append"),
])
def test_unsafe_change(repair, tmp_path, completed, fields, diagnostic):
    content = completed["output"][0]["content"][0]
    payload = json.loads(content["text"])
    payload["changes"][0].update(fields)
    content["text"] = json.dumps(payload)
    assert_rejected(repair, tmp_path, completed, diagnostic)


def test_malformed_agent_json(repair, tmp_path, completed):
    completed["output"][0]["content"][0]["text"] = '{"status":'
    assert_rejected(repair, tmp_path, completed, "agent returned invalid JSON:")


def test_valid_repair_reports_to_stdout_by_default(repair, tmp_path, completed, capsys):
    assert repair(completed, output="") == 0
    report = json.loads(capsys.readouterr().out)
    assert report["schema_version"] == agent.REPORT_SCHEMA_VERSION
    assert report["mode"] == "repair"
    assert report["accepted"] is True
    assert report["status"] == "passed"
    assert report["policy"] == {"passed": True, "violations": []}
    assert report["agent"]["applied_paths"] == [TARGET]
    assert (tmp_path / TARGET).read_text(encoding="utf-8") == REPLACEMENT
