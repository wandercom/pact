"""Regression tests for review decisions, diagnostics, and saved reports."""

from __future__ import annotations

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import patch

import pytest

from pact.review import render_review_summary, run_reviews


@pytest.fixture
def reviewer_processes():
    with patch.dict("os.environ", {}, clear=True), \
         patch("pact.review.shutil.which", return_value="/usr/local/bin/advocate"), \
         patch("pact.review.find_simulacrum_command", return_value=["/tmp/sim.py"]), \
         patch("pact.review.subprocess.run") as run:
        yield run


@pytest.mark.parametrize(
    ("contents", "diagnostic"),
    [
        pytest.param(None, "did not write a JSON report", id="missing"),
        pytest.param('{"findings":', "unreadable JSON report", id="malformed"),
        pytest.param("[]", "must be an object", id="non-object"),
        pytest.param(
            '{"persona_reports":[{"persona":"sage","ok":false,"error":"",'
            '"summary":"FAILED: "}]}',
            "sage",
            id="failed-persona",
        ),
        pytest.param(
            '{"findings":[{"severity":" critical ","title":"Missing validation"}]}',
            "Missing validation",
            id="top-level-critical",
        ),
        pytest.param(
            '{"findings":[{"severity":"critical","title":"Missing validation"}],'
            '"persona_reports":[{"findings":[{"severity":"critical",'
            '"title":"Missing validation"}]}]}',
            "1 blocking Advocate finding(s): Missing validation",
            id="mirrored-finding",
        ),
        pytest.param(
            '{"persona_reports": [{"persona": "boundary_check", '
            '"summary": "Review finished", "error": "Input unavailable"}]}',
            "boundary_check",
            id="explicit-persona-error",
        ),
        pytest.param(
            '{"persona_reports": [{"summary": "Reviewed", "findings": ['
            '{"severity": "critical", "title": "Missing validation"}]}]}',
            "Missing validation",
            id="critical-finding",
        ),
    ],
)
def test_advocate_rejects_report_after_zero_exit(
    tmp_path: Path, reviewer_processes, contents, diagnostic
):
    _assert_rejected_report(tmp_path, reviewer_processes, contents, diagnostic)


@pytest.mark.parametrize("limit", [None, 5000, 0], ids=["current", "raised", "unlimited"])
def test_advocate_rejects_oversized_integer(tmp_path: Path, reviewer_processes, limit):
    original = sys.get_int_max_str_digits()
    try:
        if limit is not None:
            sys.set_int_max_str_digits(limit)
        if limit == 5000:
            _assert_rejected_report(
                tmp_path, reviewer_processes, "9" * 4301, "must be an object"
            )
        if sys.get_int_max_str_digits() == 0:
            sys.set_int_max_str_digits(sys.int_info.default_max_str_digits)
        contents = "9" * (sys.get_int_max_str_digits() + 1)
        _assert_rejected_report(
            tmp_path, reviewer_processes, contents, "unreadable JSON report"
        )
    finally:
        sys.set_int_max_str_digits(original)


def _assert_rejected_report(tmp_path: Path, reviewer_processes, contents, diagnostic):
    def fake_run(command, **kwargs):
        if contents is not None:
            artifact = Path(command[command.index("--output") + 1])
            artifact.write_text(contents)
        return subprocess.CompletedProcess(command, 0, "reviewed", "")

    reviewer_processes.side_effect = fake_run
    report = run_reviews(
        tmp_path,
        run_simulacrum=False,
        output_dir=tmp_path / "reviews",
    )

    assert report["ok"] is False
    assert report["advocate"]["status"] == "failed"
    assert report["advocate"]["returncode"] == 0
    assert diagnostic in report["advocate"]["message"]


@pytest.mark.parametrize("name", ["advocate.json", "input.json"])
def test_failed_review_preserves_target(tmp_path: Path, reviewer_processes, name):
    target = tmp_path / name
    contents = '{"example":1}'
    target.write_text(contents)
    at_launch = []

    def fake_run(command, **kwargs):
        at_launch.append(target.read_text() if target.exists() else None)
        return subprocess.CompletedProcess(command, 17, "", "Input failed")

    reviewer_processes.side_effect = fake_run
    report = run_reviews(target, run_simulacrum=False, output_dir=tmp_path)

    assert report["ok"] is False
    assert report["advocate"]["returncode"] == 17
    assert at_launch == [contents]
    assert target.read_text() == contents


@pytest.mark.parametrize("blocked", [False, True], ids=["available", "directory"])
def test_failed_review_keeps_exit_diagnostics(tmp_path: Path, reviewer_processes, blocked):
    output = tmp_path / "reviews"
    destination = output / "advocate.json"
    if blocked:
        destination.mkdir(parents=True)

    def fake_run(command, **kwargs):
        artifact = Path(command[command.index("--output") + 1])
        try:
            artifact.write_text('{"findings":[]}')
        except IsADirectoryError:
            pass
        return subprocess.CompletedProcess(command, 17, "", "Input failed")

    reviewer_processes.side_effect = fake_run
    report = run_reviews(tmp_path, output_dir=output, run_simulacrum=False)

    assert json.loads((output / "review.json").read_text()) == report
    assert report["ok"] is False
    assert report["advocate"]["status"] == "failed"
    assert report["advocate"]["returncode"] == 17
    assert report["advocate"]["message"] == "Input failed"
    assert Path(report["advocate"]["artifact"]).read_text() == '{"findings":[]}'
    assert destination.is_dir() if blocked else destination.is_file()


@pytest.mark.parametrize("timeout", [False, True])
def test_written_report_stays_separate_from_target(
    tmp_path: Path, reviewer_processes, timeout
):
    target = tmp_path / "advocate.json"
    target.write_text('{"example":1}')

    def fake_run(command, **kwargs):
        artifact = Path(command[command.index("--output") + 1])
        artifact.write_text('{"findings":[]}')
        if timeout:
            raise subprocess.TimeoutExpired(command, 1)
        return subprocess.CompletedProcess(command, 0, "", "")

    reviewer_processes.side_effect = fake_run
    report = run_reviews(target, run_simulacrum=False, output_dir=tmp_path)

    assert report["ok"] is (not timeout)
    assert target.read_text() == '{"example":1}'
    assert Path(report["advocate"]["artifact"]).read_text() == '{"findings":[]}'


@pytest.mark.parametrize("overlap", [False, True], ids=["sequential", "overlap"])
def test_saved_review_references_its_own_report(tmp_path: Path, reviewer_processes, overlap):
    output = tmp_path / "reviews"
    first_written = Event()
    second_validated = Event()
    critical = '{"persona_reports":[{"findings":[{"severity":"critical","title":"A"}]}]}'
    clean = '{"findings":[]}'

    def fake_run(command, **kwargs):
        if "--output" in command:
            artifact = Path(command[command.index("--output") + 1])
            if not first_written.is_set():
                artifact.write_text(critical)
                first_written.set()
                if overlap:
                    assert second_validated.wait(10)
                return subprocess.CompletedProcess(command, 17, "", "Input failed")
            artifact.write_text(clean)
        else:
            second_validated.set()
            first.result(timeout=10)
        return subprocess.CompletedProcess(command, 0, "", "")

    reviewer_processes.side_effect = fake_run
    with ThreadPoolExecutor(max_workers=1) as executor:
        first = executor.submit(
            run_reviews, tmp_path, output_dir=output, run_simulacrum=False
        )
        assert first_written.wait(10)
        if not overlap:
            first.result(timeout=10)
        second = run_reviews(tmp_path, claim="Ready", output_dir=output)

    assert first.result()["ok"] is False
    assert first.result()["advocate"]["returncode"] == 17
    assert second["ok"] is True
    saved = json.loads((output / "review.json").read_text())
    assert saved == second
    assert Path(saved["advocate"]["artifact"]).read_text() == clean


@pytest.mark.parametrize("write_retry", [False, True], ids=["missing", "fresh"])
def test_retry_requires_new_report(tmp_path: Path, reviewer_processes, write_retry):
    writes = iter([True, write_retry])
    codes = iter([23, 0])

    def fake_run(command, **kwargs):
        if "--output" in command:
            if next(writes):
                artifact = Path(command[command.index("--output") + 1])
                artifact.write_text('{"findings":[]}')
            return subprocess.CompletedProcess(command, 0, "", "")
        return subprocess.CompletedProcess(command, next(codes), "", "")

    reviewer_processes.side_effect = fake_run
    output = tmp_path / "reviews"
    first = run_reviews(tmp_path, claim="Ready", output_dir=output)
    assert first["advocate"]["status"] == "passed"
    assert first["simulacrum"]["returncode"] == 23
    assert first["ok"] is False

    retry = run_reviews(tmp_path, claim="Ready", output_dir=output)
    assert retry["simulacrum"]["status"] == "completed"
    assert retry["advocate"]["returncode"] == 0
    assert retry["ok"] is write_retry
    assert json.loads((output / "review.json").read_text()) == retry
    if write_retry:
        assert retry["advocate"]["status"] == "passed"
    else:
        assert retry["advocate"]["status"] == "failed"
        assert "did not write a JSON report" in retry["advocate"]["message"]


@pytest.mark.parametrize(
    ("reviewer", "code"),
    [("advocate", 17), ("simulacrum", 23)],
)
def test_nonzero_exit_preserves_code_and_stderr(
    tmp_path: Path, reviewer_processes, reviewer, code
):
    def fake_run(command, **kwargs):
        if reviewer == "advocate":
            artifact = Path(command[command.index("--output") + 1])
            artifact.write_text('{"persona_reports": []}')
        return subprocess.CompletedProcess(command, code, "reviewed", "Input failed")

    reviewer_processes.side_effect = fake_run
    report = run_reviews(
        tmp_path,
        claim="All inputs are checked.",
        run_advocate=reviewer == "advocate",
        run_simulacrum=reviewer == "simulacrum",
        output_dir=tmp_path / "reviews",
    )

    assert report["ok"] is False
    assert report[reviewer]["status"] == "failed"
    assert report[reviewer]["returncode"] == code
    assert "Input failed" in report[reviewer]["message"]


def test_blank_claim_prevents_simulacrum_launch(tmp_path: Path, reviewer_processes):
    report = run_reviews(
        tmp_path,
        claim=" \t\n ",
        run_advocate=False,
        output_dir=tmp_path / "reviews",
    )

    reviewer_processes.assert_not_called()
    assert report["ok"] is False
    assert report["simulacrum"]["status"] == "failed"
    assert "--claim is required" in report["simulacrum"]["message"]


@pytest.mark.parametrize(
    ("advocate_code", "simulacrum_code", "advocate_status", "simulacrum_status"),
    [
        (0, 23, "passed", "failed"),
        (17, 0, "failed", "completed"),
    ],
)
def test_one_success_cannot_approve_both_reviews(
    tmp_path: Path,
    reviewer_processes,
    advocate_code,
    simulacrum_code,
    advocate_status,
    simulacrum_status,
):
    def fake_run(command, **kwargs):
        if command[0] == "/usr/local/bin/advocate":
            artifact = Path(command[command.index("--output") + 1])
            artifact.write_text('{"persona_reports": []}')
            return subprocess.CompletedProcess(command, advocate_code, "", "")
        return subprocess.CompletedProcess(command, simulacrum_code, "reviewed", "")

    reviewer_processes.side_effect = fake_run
    report = run_reviews(
        tmp_path,
        claim="All inputs are checked.",
        output_dir=tmp_path / "reviews",
    )

    assert report["advocate"]["status"] == advocate_status
    assert report["simulacrum"]["status"] == simulacrum_status
    assert report["ok"] is False


def test_no_requested_reviewers_cannot_approve(tmp_path: Path, reviewer_processes):
    report = run_reviews(
        tmp_path,
        run_advocate=False,
        run_simulacrum=False,
        output_dir=tmp_path / "reviews",
    )

    reviewer_processes.assert_not_called()
    assert report["advocate"]["status"] == "not_requested"
    assert report["simulacrum"]["status"] == "not_requested"
    assert report["ok"] is False


def test_saved_report_and_summary_include_both_failures(
    tmp_path: Path, reviewer_processes
):
    def fake_run(command, **kwargs):
        if command[0] == "/usr/local/bin/advocate":
            return subprocess.CompletedProcess(command, 17, "", "Cannot read target")
        return subprocess.CompletedProcess(command, 23, "", "Cannot evaluate claim")

    reviewer_processes.side_effect = fake_run
    output = tmp_path / "reviews"
    report = run_reviews(tmp_path, claim="All inputs are checked.", output_dir=output)

    assert report["ok"] is False
    assert json.loads((output / "review.json").read_text()) == report
    lines = render_review_summary(report).splitlines()
    assert "  Advocate: failed - Cannot read target" in lines
    assert "  Simulacrum: failed - Cannot evaluate claim" in lines
