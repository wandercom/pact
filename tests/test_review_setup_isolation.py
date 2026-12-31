"""A reviewer's setup failure must preserve the other reviewer's evidence."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from pact import cli
from pact.review import find_simulacrum_command, run_reviews, select_advocate_provider
from tests.test_review_runs_independent import _CLEAN, _answer, _check, _reviewers, _saved


_BAD_PROVIDER = {"PACT_ADVOCATE_PROVIDER": "mist"}
_BAD_COMMAND = {"PACT_SIMULACRUM_CMD": "simulacrum '"}
_RESPONSE = "Check the fern boundary"


def _run(output, settings, *, advocate=_CLEAN):
    started = []

    def fake_run(command, **kwargs):
        started.append(command[0])
        return _answer(command, (0, advocate, ""), (0, _RESPONSE, ""))

    with _reviewers(fake_run), patch.dict("os.environ", settings):
        report = run_reviews(output, claim="Ready", output_dir=output)

    assert report["ok"] is False
    assert _saved(output) == report
    return report, started


def _check_provider_failure(report):
    message = _check(report, "advocate", "failed", None)["message"]
    assert "provider" in message.lower()
    assert "mist" in message or "PACT_ADVOCATE_PROVIDER" in message


def _check_command_failure(report):
    message = _check(report, "simulacrum", "failed", None)["message"]
    assert "quot" in message.lower() or "PACT_SIMULACRUM_CMD" in message


def test_invalid_advocate_provider_preserves_simulacrum_response(tmp_path):
    report, started = _run(tmp_path, _BAD_PROVIDER)
    assert started == ["simulacrum"]
    _check_provider_failure(report)
    result = _check(report, "simulacrum", "completed", 0)
    assert Path(result["artifact"]).read_text(encoding="utf-8") == _RESPONSE
    assert (tmp_path / "simulacrum.md").read_text(encoding="utf-8") == _RESPONSE


def test_malformed_simulacrum_command_preserves_clean_advocate_review(tmp_path):
    report, started = _run(tmp_path, _BAD_COMMAND)
    assert started == ["advocate"]
    result = _check(report, "advocate", "passed", 0)
    assert Path(result["artifact"]).read_text(encoding="utf-8") == _CLEAN
    _check_command_failure(report)


def test_malformed_simulacrum_command_preserves_advocate_blocker(tmp_path):
    payload = '{"findings":[{"severity":"high","title":"Missing reed check"}]}'
    report, started = _run(tmp_path, _BAD_COMMAND, advocate=payload)
    assert started == ["advocate"]
    result = _check(report, "advocate", "failed", 0)
    assert result["finding_titles"] == ["Missing reed check"]
    _check_command_failure(report)


def test_both_setup_failures_are_reported_without_launching_reviewers(tmp_path):
    report, started = _run(tmp_path, {**_BAD_PROVIDER, **_BAD_COMMAND})
    assert started == []
    _check_provider_failure(report)
    _check_command_failure(report)


def test_sim_only_cli_prints_failed_json_for_malformed_command(tmp_path, capsys):
    argv = [
        "pact", "review", str(tmp_path), "--output-dir", str(tmp_path),
        "--sim-only", "--claim", "Ready", "--json",
    ]
    with patch.dict("os.environ", _BAD_COMMAND, clear=True), patch.object(sys, "argv", argv), \
         patch("pact.review.subprocess.run") as run, pytest.raises(SystemExit) as exc:
        cli.main()

    assert exc.value.code == 1
    run.assert_not_called()
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False
    assert _saved(tmp_path) == report
    _check(report, "advocate", "not_requested", None)
    _check_command_failure(report)


def test_select_advocate_provider_still_rejects_invalid_configuration():
    with patch.dict("os.environ", _BAD_PROVIDER, clear=True), pytest.raises(ValueError):
        select_advocate_provider()


def test_find_simulacrum_command_still_rejects_unmatched_quote():
    with patch.dict("os.environ", _BAD_COMMAND, clear=True), pytest.raises(ValueError):
        find_simulacrum_command()
