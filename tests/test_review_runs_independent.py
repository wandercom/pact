"""Review gate failures, publication, and isolation in a shared output folder."""

from __future__ import annotations

import argparse
import builtins
import io
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, local
from unittest.mock import patch

import pytest

from pact.cli import cmd_review
from pact.review import render_review_summary, run_reviews


CLEAN = '{"findings":[]}'
CRITICAL = '{"persona_reports":[{"findings":[{"severity":"critical","title":"A"}]}]}'


@pytest.fixture(autouse=True)
def reviewers():
    with patch("pact.review.shutil.which", return_value="/usr/local/bin/advocate"), \
         patch("pact.review.find_simulacrum_command", return_value=["/tmp/sim.py"]), \
         patch("pact.review.select_advocate_provider", return_value=""), \
         patch("pact.review.subprocess.run") as run:
        yield run


def _output(command):
    return Path(command[command.index("--output") + 1])


def _saved(output):
    return json.loads((output / "review.json").read_text(encoding="utf-8"))


def _check_report(report):
    assert _saved(Path(report["output_dir"])) == report
    summary = render_review_summary(report)
    for name in ("advocate", "simulacrum"):
        result = report[name]
        assert f"{name.capitalize()}: {result['status']}" in summary
        if result["message"]:
            assert result["message"] in summary


def _reviewers_with(body, advocate_code=0, sim_code=0, sim_output="Checked"):
    def fake_run(command, **kwargs):
        if "--output" in command:
            if body is not None:
                _output(command).write_text(body, encoding="utf-8")
            return subprocess.CompletedProcess(command, advocate_code, "", "Input failed")
        return subprocess.CompletedProcess(command, sim_code, sim_output, "Claim failed")

    return fake_run


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(None, id="missing"),
        pytest.param("{", id="malformed"),
        pytest.param("[]", id="non-object"),
        pytest.param('{"persona_reports":[{"error":"Input failed"}]}', id="persona-error"),
        pytest.param(CRITICAL, id="critical"),
    ],
)
def test_invalid_advocate_report(tmp_path, reviewers, body):
    reviewers.side_effect = _reviewers_with(body)
    report = run_reviews(tmp_path, run_simulacrum=False)
    assert report["ok"] is False
    assert report["advocate"]["status"] == "failed"
    assert report["advocate"]["returncode"] == 0
    assert report["advocate"]["message"]
    _check_report(report)


@pytest.mark.parametrize("limit", [640, 0])
@pytest.mark.parametrize("template", ['"A"', CRITICAL], ids=["number", "critical"])
def test_long_integer_in_invalid_report(tmp_path, reviewers, limit, template):
    body = template.replace('"A"', "9" * 5000)
    reviewers.side_effect = _reviewers_with(body)
    previous = sys.get_int_max_str_digits()
    try:
        sys.set_int_max_str_digits(limit)
        report = run_reviews(tmp_path, run_simulacrum=False)
    finally:
        sys.set_int_max_str_digits(previous)
    assert report["ok"] is False
    assert report["advocate"]["status"] == "failed"
    assert report["advocate"]["returncode"] == 0
    assert report["advocate"]["message"]
    _check_report(report)


@pytest.mark.parametrize("advocate_code, sim_code", [(17, 0), (0, 23), (17, 23), (0, 0)])
def test_every_requested_reviewer_must_succeed(tmp_path, reviewers, advocate_code, sim_code):
    reviewers.side_effect = _reviewers_with(CLEAN, advocate_code, sim_code)
    report = run_reviews(tmp_path, claim="Ready")
    assert report["ok"] is (advocate_code == sim_code == 0)
    assert report["advocate"]["returncode"] == advocate_code
    assert report["simulacrum"]["returncode"] == sim_code
    assert report["advocate"]["status"] == ("failed" if advocate_code else "passed")
    assert report["simulacrum"]["status"] == ("failed" if sim_code else "completed")
    if advocate_code:
        assert report["advocate"]["message"] == "Input failed"
    if sim_code:
        assert report["simulacrum"]["message"] == "Claim failed"
    _check_report(report)


def test_whitespace_claim(tmp_path, reviewers):
    reviewers.side_effect = _reviewers_with(CLEAN)
    report = run_reviews(tmp_path, claim=" \t\n ")
    assert report["ok"] is False
    assert report["advocate"]["status"] == "passed"
    assert report["simulacrum"]["status"] == "failed"
    assert "--claim" in report["simulacrum"]["message"]
    reviewers.assert_called_once()
    _check_report(report)


def test_neither_requested(tmp_path, reviewers):
    report = run_reviews(tmp_path, run_advocate=False, run_simulacrum=False)
    reviewers.assert_not_called()
    assert report["ok"] is False
    assert report["advocate"]["status"] == "not_requested"
    assert report["simulacrum"]["status"] == "not_requested"
    _check_report(report)


def test_retry_cannot_reuse_previous_success(tmp_path, reviewers):
    output = tmp_path / "reviews"
    reviewers.side_effect = _reviewers_with(CLEAN, sim_code=23)
    first = run_reviews(tmp_path, claim="Ready", output_dir=output)
    assert first["ok"] is False
    assert first["advocate"]["status"] == "passed"
    assert first["simulacrum"]["returncode"] == 23
    _check_report(first)

    reviewers.side_effect = _reviewers_with(None)
    retry = run_reviews(tmp_path, claim="Ready", output_dir=output)
    assert retry["ok"] is False
    assert retry["advocate"]["status"] == "failed"
    assert retry["advocate"]["returncode"] == 0
    assert retry["advocate"]["message"]
    assert retry["simulacrum"]["status"] == "completed"
    _check_report(retry)


@pytest.mark.parametrize("limit", [16384, 4096])
def test_simulacrum_artifact_size_limit(tmp_path, limit):
    # Isolate the process-wide file limit and run the configured reviewer for real.
    script = """
import json
import os
import resource
import shlex
import sys
from pathlib import Path

from pact.review import run_reviews

d = Path(sys.argv[1])
_, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
resource.setrlimit(resource.RLIMIT_FSIZE, (int(sys.argv[2]), hard))
os.environ["PACT_SIMULACRUM_CMD"] = shlex.join([
    sys.executable, "-c", "print('x'*8192); print('Reject')",
])
print(json.dumps(run_reviews(d, claim="Ready", output_dir=d, run_advocate=False)))
"""
    with subprocess.Popen(
        [sys.executable, "-c", script, str(tmp_path), str(limit)],
        stdout=subprocess.PIPE,
        text=True,
    ) as process:
        stdout, _ = process.communicate(timeout=30)
        assert process.returncode == 0
    report = json.loads(stdout)
    _check_report(report)
    result = report["simulacrum"]
    assert result["returncode"] == 0
    if limit == 4096:
        assert report["ok"] is False
        assert result["status"] == "failed"
        assert "Errno 27" in result["message"]
    else:
        assert report["ok"] is True
        assert result["status"] == "completed"
        assert Path(result["artifact"]).read_text() == "x" * 8192 + "\nReject\n"


def test_failed_retry_refreshes_both_artifacts(tmp_path, reviewers):
    output = tmp_path / "reviews"
    reviewers.side_effect = _reviewers_with(CLEAN)
    assert run_reviews(tmp_path, claim="Ready", output_dir=output)["ok"] is True
    reviewers.side_effect = _reviewers_with(CRITICAL, 17, 23, "Retry failed")
    retry = run_reviews(tmp_path, claim="Ready", output_dir=output)
    assert retry["ok"] is False
    assert (output / "advocate.json").read_text(encoding="utf-8") == CRITICAL
    assert (output / "simulacrum.md").read_text(encoding="utf-8") == "Retry failed"
    _check_report(retry)


def _check_input_failure(report):
    assert report["ok"] is False
    assert report["advocate"]["status"] == "failed"
    assert report["advocate"]["returncode"] == 17
    assert report["advocate"]["message"] == "Input failed"
    _check_report(report)


def test_target_named_like_artifact_is_preserved(tmp_path, reviewers):
    target = tmp_path / "advocate.json"
    target.write_text('{"example":1}', encoding="utf-8")

    def fake_run(command, **kwargs):
        assert target.read_text(encoding="utf-8") == '{"example":1}'
        return subprocess.CompletedProcess(command, 17, "", "Input failed")

    reviewers.side_effect = fake_run
    report = run_reviews(target, run_simulacrum=False, output_dir=tmp_path)
    reviewers.assert_called_once()
    assert target.read_text(encoding="utf-8") == '{"example":1}'
    _check_input_failure(report)


def test_directory_at_artifact_path_preserves_exit(tmp_path, reviewers):
    output = tmp_path / "reviews"
    (output / "advocate.json").mkdir(parents=True)

    def fake_run(command, **kwargs):
        try:
            _output(command).write_text(CLEAN, encoding="utf-8")
        except IsADirectoryError:
            pass
        return subprocess.CompletedProcess(command, 17, "", "Input failed")

    reviewers.side_effect = fake_run
    report = run_reviews(tmp_path, run_simulacrum=False, output_dir=output)
    _check_input_failure(report)


def test_long_absolute_output_path_preserves_exit(tmp_path, reviewers):
    output = tmp_path.resolve()
    while len(os.fsencode(output)) < 991:
        remaining = 991 - len(os.fsencode(output))
        output /= "d" * (100 if remaining > 102 else remaining - 1)
    output.mkdir(parents=True)
    assert len(os.fsencode(output)) == 991
    reviewers.return_value = subprocess.CompletedProcess([], 17, "", "Input failed")
    report = run_reviews(tmp_path, run_simulacrum=False, output_dir=output)
    reviewers.assert_called_once()
    _check_input_failure(report)


@pytest.fixture
def bounded_output(tmp_path, monkeypatch):
    """Exercise the 1024-byte path limit even on hosts with a larger limit."""
    write_text = Path.write_text

    def limited_write(path, *args, **kwargs):
        if len(os.fsencode(path)) >= 1024:
            raise OSError("File name too long")
        return write_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", limited_write)

    def make_output(size):
        output = tmp_path.resolve()
        while len(os.fsencode(output)) < size:
            remaining = size - len(os.fsencode(output))
            output /= "d" * (100 if remaining > 102 else remaining - 1)
        output.mkdir(parents=True)
        assert len(os.fsencode(output)) == size
        return output

    return make_output


@pytest.mark.parametrize("size", [991, 1001])
def test_long_output_keeps_both_artifacts(tmp_path, reviewers, bounded_output, size):
    output = bounded_output(size)
    artifacts = []
    for text in ("Checked", "Other"):
        reviewers.return_value = subprocess.CompletedProcess([], 0, text, "")
        report = run_reviews(tmp_path, claim="Ready", run_advocate=False, output_dir=output)
        _check_report(report)
        assert report["ok"] is True
        result = report["simulacrum"]
        assert result["status"] == "completed"
        assert result["returncode"] == 0
        assert result["artifact"] in render_review_summary(report)
        artifacts.append(Path(result["artifact"]))
        assert (output / "simulacrum.md").read_text(encoding="utf-8") == text
    assert [path.read_text(encoding="utf-8") for path in artifacts] == ["Checked", "Other"]


def test_long_output_saves_empty_review(tmp_path, reviewers, bounded_output):
    report = run_reviews(
        tmp_path, run_advocate=False, run_simulacrum=False, output_dir=bounded_output(1008),
    )
    reviewers.assert_not_called()
    assert report["ok"] is False
    _check_report(report)


def test_log_path_too_long_preserves_exit(tmp_path, reviewers, monkeypatch):
    write_text = Path.write_text

    def limited_write(path, *args, **kwargs):
        if path.name.endswith(".txt"):
            raise OSError("File name too long")
        return write_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", limited_write)
    reviewers.side_effect = _reviewers_with(None, 17, 23)
    report = run_reviews(tmp_path, claim="Ready")
    _check_input_failure(report)
    assert report["simulacrum"]["returncode"] == 23
    assert report["simulacrum"]["message"] == "Claim failed"


def test_distinct_titles_in_blocking_message(tmp_path, reviewers):
    reviewers.side_effect = _reviewers_with(
        '{"findings":[{"severity":"critical","title":"Missing input"},'
        '{"title":"input"}]}'
    )
    report = run_reviews(tmp_path, run_simulacrum=False)
    assert "    - input" in render_review_summary(report).splitlines()


@pytest.mark.parametrize("title", ["café", "cafe"])
def test_reviewer_report_with_ascii_default(tmp_path, reviewers, monkeypatch, title):
    def ascii_default(encoding, stacklevel=2):
        return encoding or "ascii"

    monkeypatch.setattr(io, "text_encoding", ascii_default)
    reviewers.side_effect = _reviewers_with('{"findings":[{"title":"' + title + '"}]}')
    report = run_reviews(tmp_path, run_simulacrum=False)
    assert report["advocate"]["finding_titles"] == [title]
    _check_report(report)


def test_ascii_stdout_escapes_unicode_finding(tmp_path, reviewers, monkeypatch):
    reviewers.side_effect = _reviewers_with('{"findings":[{"title":"café"}]}')
    stream = io.TextIOWrapper(io.BytesIO(), encoding="ascii")
    monkeypatch.setattr(sys, "stdout", stream)
    cmd_review(argparse.Namespace(
        target=str(tmp_path), claim="", output_dir=str(tmp_path),
        sim_only=False, advocate_only=True, provider="", timeout=600,
        json_output=False,
    ))
    stream.flush()
    assert br"caf\xe9" in stream.buffer.getvalue()
    assert _saved(tmp_path)["advocate"]["finding_titles"] == ["café"]


@pytest.fixture
def review_cli(tmp_path):
    """Capture each concurrent command's return value and JSON independently."""
    current = local()
    output = tmp_path / "reviews"

    def capture_report(*args, **kwargs):
        current.report = run_reviews(*args, **kwargs)
        return current.report

    def capture_print(text):
        current.printed = json.loads(text)

    def invoke(label, both=False, body_a=CRITICAL):
        current.label = label
        args = argparse.Namespace(
            target=str(tmp_path), claim="Ready", output_dir=str(output),
            sim_only=False, advocate_only=not both, provider="", timeout=600,
            json_output=True,
        )
        try:
            cmd_review(args)
        except SystemExit as exc:
            assert exc.code == 1
            assert current.report["ok"] is False
        else:
            assert current.report["ok"] is True
        assert current.printed == current.report
        summary = render_review_summary(current.report)
        for name in ("advocate", "simulacrum"):
            artifact = current.printed[name]["artifact"]
            if artifact:
                assert Path(artifact).parent != output.resolve()
                assert artifact in summary
        titles = ["A"] if label == "A" and body_a == CRITICAL else []
        assert current.printed["advocate"].get("finding_titles", []) == titles
        assert ("    - A" in summary.splitlines()) == bool(titles)
        return current.report

    with patch("pact.review.run_reviews", side_effect=capture_report), \
         patch("pact.cli.print", capture_print, create=True):
        yield invoke, current, output


def _check_artifact(report, body):
    artifact = Path(report["advocate"]["artifact"])
    assert json.loads(artifact.read_text(encoding="utf-8")) == json.loads(body)


@pytest.mark.parametrize("first", ["A", "B"])
def test_overlap_keeps_findings_in_both_orders(reviewers, review_cli, first):
    invoke, current, output = review_cli
    a_wrote = Event()
    b_started_sim = Event()
    release = {"A": Event(), "B": Event()}

    def fake_run(command, **kwargs):
        if current.label == "A":
            _output(command).write_text(CRITICAL, encoding="utf-8")
            a_wrote.set()
            assert release["A"].wait(10)
            return subprocess.CompletedProcess(command, 17, "Output A", "Cannot read A")
        if "--output" in command:
            _output(command).write_text(CLEAN, encoding="utf-8")
            return subprocess.CompletedProcess(command, 0, "Output B", "")
        b_started_sim.set()
        assert release["B"].wait(10)
        return subprocess.CompletedProcess(command, 0, "Checked B", "")

    reviewers.side_effect = fake_run
    last = "B" if first == "A" else "A"
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {"A": pool.submit(invoke, "A")}
        try:
            assert a_wrote.wait(10)
            futures["B"] = pool.submit(invoke, "B", True)
            assert b_started_sim.wait(10)
            release[first].set()
            earlier = futures[first].result(timeout=10)
            assert _saved(output) == earlier
            _check_artifact(earlier, CRITICAL if first == "A" else CLEAN)
        finally:
            release["A"].set()
            release["B"].set()
        later = futures[last].result(timeout=10)
        assert _saved(output) == later
        a = futures["A"].result()
        b = futures["B"].result()

    assert a["ok"] is False
    assert a["advocate"]["returncode"] == 17
    assert a["advocate"]["message"] == "Cannot read A"
    assert b["ok"] is True
    assert b["advocate"]["returncode"] == 0
    assert b["simulacrum"]["status"] == "completed"
    assert Path(b["simulacrum"]["artifact"]).read_text(encoding="utf-8") == "Checked B"
    _check_artifact(a, CRITICAL)
    _check_artifact(b, CLEAN)
    for label, report in (("A", a), ("B", b)):
        assert Path(report["advocate"]["stdout"]).read_text(encoding="utf-8") == f"Output {label}"


@pytest.mark.parametrize("first", ["A", "B"])
@pytest.mark.parametrize("body_a", [CLEAN, CRITICAL], ids=["clean", "distinct"])
@pytest.mark.parametrize("both", [False, True], ids=["advocate", "both"])
def test_diagnostics_during_publication(
    reviewers, review_cli, monkeypatch, first, body_a, both,
):
    invoke, current, output = review_cli
    publishing = Event()
    resume = Event()
    last = "B" if first == "A" else "A"
    codes = {"A": 17, "B": 23}

    def fake_run(command, **kwargs):
        label = current.label
        if "--output" not in command:
            return subprocess.CompletedProcess(
                command, codes[label] + 1, f"Checked {label}", f"Claim failed {label}",
            )
        _output(command).write_text(body_a if label == "A" else CLEAN, encoding="utf-8")
        return subprocess.CompletedProcess(command, codes[label], "", f"Cannot read {label}")

    def pause():
        if getattr(current, "label", None) == last and not publishing.is_set():
            publishing.set()
            assert resume.wait(10)

    def intercept(operation):
        def wrapped(src, dst, *args, **kwargs):
            if Path(dst).name == "review.json" or (
                not both and Path(dst).name == "advocate.json"
            ):
                pause()
            return operation(src, dst, *args, **kwargs)

        return wrapped

    write_text = Path.write_text

    def direct_write(path, *args, **kwargs):
        if path == output / "review.json":
            pause()
        return write_text(path, *args, **kwargs)

    reviewers.side_effect = fake_run
    monkeypatch.setattr(os, "replace", intercept(os.replace))
    monkeypatch.setattr(os, "rename", intercept(os.rename))
    monkeypatch.setattr(Path, "write_text", direct_write)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(invoke, last, both, body_a)
        try:
            assert publishing.wait(10)
            reports = {first: invoke(first, both, body_a)}
            _check_report(reports[first])
        finally:
            resume.set()
        reports[last] = pending.result(timeout=10)
    _check_report(reports[last])
    for label, report in reports.items():
        result = report["advocate"]
        assert report["ok"] is False
        assert result["status"] == "failed"
        assert result["returncode"] == codes[label]
        assert result["message"] == f"Cannot read {label}"
        assert result["message"] in render_review_summary(report)
        assert Path(result["stderr"]).read_text(encoding="utf-8") == result["message"]
        _check_artifact(report, body_a if label == "A" else CLEAN)
        if both:
            sim = report["simulacrum"]
            assert sim["returncode"] == codes[label] + 1
            assert sim["message"] == f"Claim failed {label}"
            assert Path(sim["artifact"]).read_text(encoding="utf-8") == f"Checked {label}"
            assert Path(sim["stderr"]).read_text(encoding="utf-8") == sim["message"]


@pytest.mark.parametrize("code", [0, 17])
def test_shared_report_replaced_once_without_reopening(tmp_path, reviewers, monkeypatch, code):
    shared = tmp_path.resolve() / "review.json"
    shared.write_text('{"previous":true}', encoding="utf-8")
    publications = []
    accesses = []

    def observe_open(operation):
        def wrapped(file, *args, **kwargs):
            if isinstance(file, (str, Path)) and Path(file) == shared:
                accesses.append(file)
            return operation(file, *args, **kwargs)

        return wrapped

    def observe_replace(operation):
        def wrapped(src, dst, *args, **kwargs):
            if Path(dst) == shared:
                publications.append(json.loads(Path(src).read_text(encoding="utf-8")))
            return operation(src, dst, *args, **kwargs)

        return wrapped

    reviewers.side_effect = _reviewers_with(CLEAN, code)
    with monkeypatch.context() as watch:
        watch.setattr(io, "open", observe_open(io.open))
        watch.setattr(builtins, "open", observe_open(builtins.open))
        watch.setattr(os, "replace", observe_replace(os.replace))
        watch.setattr(os, "rename", observe_replace(os.rename))
        report = run_reviews(tmp_path, claim="Ready", output_dir=tmp_path)
    assert accesses == []
    assert publications == [report]
    _check_report(report)
