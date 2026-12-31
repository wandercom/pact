"""A review must keep its own evidence through retries and overlapping publication."""

from __future__ import annotations

import argparse
import builtins
import errno
import io
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Event, local
from unittest.mock import patch

import pytest

from pact import cli, review
from pact.review import render_review_summary, run_reviews


_CLEAN = '{"findings":[]}'
_BLOCKER = '{"persona_reports":[{"findings":[{"severity":"critical","title":"A"}]}]}'
_RESPONSE = "x" * 8192 + "\nReject\n"


def _saved(output: Path):
    return json.loads((output / "review.json").read_text(encoding="utf-8"))


@contextmanager
def _reviewers(fake_run):
    with patch.dict("os.environ", {"PACT_SIMULACRUM_CMD": "simulacrum"}, clear=True), \
         patch("pact.review.shutil.which", return_value="advocate"), \
         patch("pact.review.subprocess.run", side_effect=fake_run):
        yield


def _answer(command, advocate, simulacrum, advocate_stdout=""):
    if command[0] == "advocate":
        code, payload, stderr = advocate
        path = Path(command[command.index("--output") + 1])
        if isinstance(payload, bytes):
            path.write_bytes(payload)
        elif payload is not None:
            path.write_text(payload, encoding="utf-8")
        return subprocess.CompletedProcess(command, code, advocate_stdout, stderr)
    assert command[0] == "simulacrum"
    code, stdout, stderr = simulacrum
    return subprocess.CompletedProcess(command, code, stdout, stderr)


def _run(
    output, *, target=None, advocate=None, simulacrum=None, claim="Ready", advocate_stdout="",
):
    def fake_run(command, **kwargs):
        if command[0] == "simulacrum":
            assert claim.strip(), "Simulacrum started without a claim"
        return _answer(command, advocate, simulacrum, advocate_stdout)

    with _reviewers(fake_run):
        return run_reviews(
            target or output,
            output_dir=output,
            claim=claim,
            run_advocate=advocate is not None,
            run_simulacrum=simulacrum is not None,
        )


def _check(report, name, status, code, diagnostic=""):
    result = report[name]
    assert result["status"] == status
    assert result["returncode"] == code
    if code is not None:
        assert type(result["returncode"]) is int
    assert isinstance(result["message"], str)
    if status == "failed":
        assert result["message"].strip()
        assert "could not start" not in result["message"].lower()
    if diagnostic:
        assert diagnostic in result["message"]
    if status == "not_requested":
        assert result["message"] == ""
        summary = render_review_summary(report)
        assert name.capitalize() in summary
        assert "not requested" in summary.lower().replace("_", " ")
    return result


def _without_paths(report, text):
    # A random filename or pytest's directory name must not count as evidence.
    paths = {report["target"], report["output_dir"]}
    for name in ("advocate", "simulacrum"):
        paths.update(report[name][key] for key in ("artifact", "stdout", "stderr"))
    for path in sorted(paths, key=len, reverse=True):
        if path:
            text = text.replace(path, "")
    return text


def _check_titles(report, *titles):
    # A title can be part of another title or of a process diagnostic.
    for text in (json.dumps(report, ensure_ascii=False), render_review_summary(report)):
        text = _without_paths(report, text)
        text = text.replace("Cannot read A", "")
        for title in titles:
            assert re.search(rf"(?<!\w){re.escape(title)}(?!\w)", text), title
            text = text.replace(title, "")


@contextmanager
def _opened_paths():
    opened = []

    def watch_open(original):
        def checked(path, *args, **kwargs):
            if not isinstance(path, int):
                opened.append(Path(os.fsdecode(path)))
            return original(path, *args, **kwargs)

        return checked

    with patch.object(io, "open", watch_open(io.open)), \
         patch.object(builtins, "open", watch_open(builtins.open)), \
         patch.object(os, "open", watch_open(os.open)):
        yield opened


@contextmanager
def _publications(output, pause=None):
    """Observe complete snapshots at the filesystem boundary, before any retry."""
    shared = output / "review.json"
    published = []

    def watch_replace(original):
        def replace(src, dst, *args, **kwargs):
            if Path(os.fsdecode(dst)) != shared:
                return original(src, dst, *args, **kwargs)
            if pause:
                pause()
            snapshot = json.loads(Path(os.fsdecode(src)).read_text(encoding="utf-8"))
            result = original(src, dst, *args, **kwargs)
            published.append(snapshot)
            return result

        return replace

    with _opened_paths() as opened, \
         patch.object(os, "replace", watch_replace(os.replace)), \
         patch.object(os, "rename", watch_replace(os.rename)):
        yield published
    assert shared not in opened, "review.json was opened directly for writing or readback"


def _atomic_run(output, **kwargs):
    with _publications(output) as published:
        report = _run(output, **kwargs)
    assert published == [report]
    assert _saved(output) == report
    return report


def _isolated(output, *, limit=None, ascii_terminal=False, **kwargs):
    """Keep the file size limit, locale and signal disposition out of pytest."""
    child_env = {
        "HOME": str(output),
        "PATH": os.defpath,
        "PYTHONPATH": str(Path(review.__file__).resolve().parents[1]),
    }
    if ascii_terminal:
        child_env.update(
            LC_ALL="C", PYTHONCOERCECLOCALE="0", PYTHONUTF8="0",
            PYTHONIOENCODING="ascii:strict",
        )
    result = subprocess.run(
        [sys.executable, "-B", str(Path(__file__).resolve())],
        input=json.dumps([limit, kwargs]).encode("ascii"),
        cwd=output,
        env=child_env,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", errors="replace")
    report, _, summary = result.stdout.partition(b"\n")
    encoding = "ascii" if ascii_terminal else "utf-8"
    return json.loads(report.decode("ascii")), summary.decode(encoding)


def _forty_findings():
    titles = [f"Missing validation for ‘postal_code’ in address form {i:02d}" for i in range(40)]
    findings = [{"severity": "critical", "title": title} for title in titles]
    payload = json.dumps(
        {"persona_reports": [{"findings": findings}]},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    assert len(payload.encode("utf-8")) <= 4096
    return titles, payload


def test_failed_retry_replaces_approval_with_all_forty_findings():
    titles, payload = _forty_findings()
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="") as folder:
        output = Path(folder).resolve()
        first, _ = _isolated(output, limit=4096, advocate=(0, _CLEAN, ""), claim="")
        assert first["ok"] is True
        _check(first, "advocate", "passed", 0)
        assert _saved(output) == first
        retry, _ = _isolated(output, limit=4096, advocate=(17, payload, "Input failed"), claim="")
        assert retry["ok"] is False
        _check(retry, "advocate", "failed", 17, "Input failed")
        _check_titles(retry, *titles)
        assert _saved(output) == retry
        assert Path(first["advocate"]["artifact"]).read_text(encoding="utf-8") == _CLEAN
        raw = (output / "review.json").read_bytes()
        assert len(raw) <= 4096
        for title in titles:
            assert title.encode("utf-8") in raw
        compact = json.dumps(_saved(output), ensure_ascii=False, separators=(",", ":"))
        assert raw.strip() == compact.encode("utf-8")


@pytest.mark.parametrize("encoding", ["ascii", "utf-8"])
def test_redirected_cli_json_keeps_the_complete_retry(encoding):
    titles, payload = _forty_findings()

    def fake_run(command, **kwargs):
        return _answer(command, (17, payload, "Input failed"), None)

    with tempfile.TemporaryDirectory(dir="/tmp", prefix="") as folder:
        output = _long_folder(Path(folder), 90)
        argv = [
            "pact", "review", str(output), "--advocate-only", "--output-dir", str(output), "--json",
        ]
        destination = output / "cli.json"
        with destination.open("w", encoding=encoding) as stream, \
             patch.object(sys, "stdout", stream), patch.object(sys, "argv", argv), \
             _reviewers(fake_run), pytest.raises(SystemExit) as exc:
            cli.main()
        assert exc.value.code == 1
        raw = destination.read_bytes()
        report = _saved(output)
        assert json.loads(raw.decode(encoding)) == report
        _check(report, "advocate", "failed", 17, "Input failed")
        assert report["advocate"]["finding_titles"] == titles
        if encoding == "utf-8":
            assert len(raw) <= 4096
            assert raw.strip() == (output / "review.json").read_bytes()


@pytest.mark.parametrize("terminal", [False, True], ids=["redirected", "terminal"])
def test_cli_json_can_fill_the_last_byte(tmp_path, terminal):
    def fake_run(command, **kwargs):
        return _answer(command, (17, None, "Input failed"), None)

    _atomic_run(tmp_path, advocate=(17, None, "Input failed"), claim="")
    shared = tmp_path / "review.json"
    claim = "x" * (4096 - shared.stat().st_size)
    argv = [
        "pact", "review", str(tmp_path), "--advocate-only", "--claim", claim,
        "--output-dir", str(tmp_path), "--json",
    ]
    destination = tmp_path / "cli.json"
    with destination.open("w", encoding="utf-8") as stream, \
         patch.object(stream, "isatty", return_value=terminal), \
         patch.object(sys, "stdout", stream), patch.object(sys, "argv", argv), \
         _reviewers(fake_run), pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1
    assert shared.stat().st_size == 4096
    assert _saved(tmp_path)["claim"] == claim
    assert destination.read_bytes() == shared.read_bytes() + (b"\n" if terminal else b"")


def test_partial_simulacrum_response_is_not_evidence(tmp_path):
    report, _ = _isolated(tmp_path, limit=4096, simulacrum=(0, _RESPONSE, ""))
    assert report["ok"] is False
    assert _saved(tmp_path) == report
    result = _check(report, "simulacrum", "failed", 0)
    assert re.search(r"sav|writ|persist|stor", result["message"], re.I)
    for path in (result["artifact"], result["stdout"], tmp_path / "simulacrum.md"):
        if path and Path(path).exists():
            assert Path(path).read_bytes() == _RESPONSE.encode("utf-8")


def test_complete_simulacrum_response_is_for_the_reader_to_judge(tmp_path):
    report, _ = _isolated(tmp_path, limit=16384, simulacrum=(0, _RESPONSE, ""))
    assert report["ok"] is True
    assert _saved(tmp_path) == report
    result = _check(report, "simulacrum", "completed", 0)
    artifact = Path(result["artifact"])
    assert artifact != tmp_path / "simulacrum.md"
    assert artifact.read_bytes() == _RESPONSE.encode("utf-8")


@pytest.mark.parametrize("tool,code", [("advocate", 17), ("simulacrum", 23)])
def test_optional_log_failure_preserves_process_diagnostic(tmp_path, tool, code):
    error = "\n" * 8192 + "Cannot read input\n"
    payload = _CLEAN if tool == "advocate" else "Checked"
    report, _ = _isolated(tmp_path, limit=4096, **{tool: (code, payload, error)})
    assert report["ok"] is False
    _check(report, tool, "failed", code, "Cannot read input")
    assert _saved(tmp_path) == report


def test_advocate_stdout_log_failure_keeps_the_report_and_exit(tmp_path):
    report, _ = _isolated(
        tmp_path, limit=4096, advocate=(17, _BLOCKER, "Cannot read A"), advocate_stdout="x" * 8192,
    )
    assert report["ok"] is False
    _check(report, "advocate", "failed", 17, "Cannot read A")
    _check_titles(report, "A")
    assert _saved(tmp_path) == report


def test_response_save_failure_keeps_simulacrum_error(tmp_path):
    report, _ = _isolated(tmp_path, limit=4096, simulacrum=(23, _RESPONSE, "Cannot check"))
    assert report["ok"] is False
    _check(report, "simulacrum", "failed", 23, "Cannot check")
    assert _saved(tmp_path) == report


def test_optional_log_failure_does_not_reject_a_saved_response(tmp_path):
    report, _ = _isolated(tmp_path, limit=4096, simulacrum=(0, "Checked", "x" * 8192))
    assert report["ok"] is True
    result = _check(report, "simulacrum", "completed", 0)
    assert Path(result["artifact"]).read_text(encoding="utf-8") == "Checked"
    assert _saved(tmp_path) == report


def _publication_failed(report):
    assert report["ok"] is False
    assert report["simulacrum"]["returncode"] == 0
    for text in (json.dumps(report), render_review_summary(report)):
        diagnostic = _without_paths(report, text)
        assert re.search(r"publish|publication|sav|writ|persist|replace", diagnostic, re.I)


def test_unsavable_final_report_cannot_claim_success(tmp_path):
    report, _ = _isolated(tmp_path, limit=128, simulacrum=(0, "Checked", ""))
    _publication_failed(report)
    assert not (tmp_path / "review.json").exists()


def test_failed_replacement_preserves_existing_directory(tmp_path):
    shared = tmp_path / "review.json"
    shared.mkdir()
    report = _run(tmp_path, simulacrum=(0, "Checked", ""))
    _publication_failed(report)
    assert shared.is_dir()


@pytest.mark.parametrize("tool", ["advocate", "simulacrum"])
def test_non_utf8_diagnostic_keeps_real_process_exit(tmp_path, tool):
    script = "import sys\nsys.stderr.buffer.write(b'Cannot read \\xff\\n')\nsys.exit(17)"
    command = shlex.join([sys.executable, "-B", "-c", script])
    # The first argument after the Advocate executable is the subcommand "review".
    (tmp_path / "review").write_text(script, encoding="utf-8")
    settings = {"PACT_SIMULACRUM_CMD": command, "PYTHONDONTWRITEBYTECODE": "1"}
    with patch.dict("os.environ", settings, clear=True), \
         patch("pact.review.shutil.which", return_value=sys.executable):
        report = run_reviews(
            tmp_path, claim="Ready", output_dir=tmp_path,
            run_advocate=tool == "advocate", run_simulacrum=tool == "simulacrum",
        )
    assert report["ok"] is False
    _check(report, tool, "failed", 17, "Cannot read")
    assert _saved(tmp_path) == report


def test_utf8_finding_survives_ascii_locale_and_terminal(tmp_path):
    payload = '{"persona_reports":[{"findings":[{"severity":"high","title":"café"}]}]}'
    report, summary = _isolated(tmp_path, ascii_terminal=True, advocate=(0, payload, ""))
    assert report["ok"] is False
    _check(report, "advocate", "failed", 0)
    assert _saved(tmp_path) == report
    assert "café" in json.dumps(report, ensure_ascii=False)
    assert re.search(r"caf\\(?:xe9|u00e9|U000000e9)", summary, re.I)


def _overlap(output, capsys, advocates, sims, *, start, finish, at_publication):
    """Run cmd_review with separate arguments and release only one printer at a time."""
    active = local()
    ready = {name: Event() for name in start}
    resume = {name: Event() for name in start}
    returned = {}
    printed = {}

    def pause():
        name = active.name
        ready[name].set()
        resume[name].wait()

    def fake_run(command, **kwargs):
        name = active.name
        result = _answer(command, advocates[name], sims.get(name), f"Reviewed {name}")
        if not at_publication and (name == "A" or command[0] == "simulacrum"):
            pause()
        return result

    def record(*args, **kwargs):
        report = run_reviews(*args, **kwargs)
        returned[active.name] = report
        return report

    def invoke(name):
        active.name = name
        args = argparse.Namespace(
            target=str(output), output_dir=str(output), claim="Ready", provider="",
            sim_only=False, advocate_only=name not in sims, json_output=True, timeout=600,
        )
        try:
            cli.cmd_review(args)
        except SystemExit as exc:
            return exc.code
        return 0

    with _reviewers(fake_run), patch.object(review, "run_reviews", record), \
         _publications(output, pause if at_publication else None) as published, \
         ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {}
        try:
            for name in start:
                job = jobs[name] = pool.submit(invoke, name)
                # Early completion (including an exception) must also wake the driver.
                job.add_done_callback(lambda _, event=ready[name]: event.set())
                ready[name].wait()
                if job.done():
                    job.result()
                    pytest.fail(f"{name} finished before the overlap point")
            for name in finish:
                resume[name].set()
                code = jobs[name].result()
                printed[name] = json.loads(capsys.readouterr().out)
                assert code == (0 if returned[name]["ok"] else 1)
        finally:
            for event in resume.values():
                event.set()

    assert printed == returned
    assert published == [returned[name] for name in finish]
    assert _saved(output) == returned[finish[-1]]
    return returned


def _check_evidence(report, name, status, code, contents, error):
    result = _check(report, name, status, code, error)
    with _opened_paths() as opened:
        summary = render_review_summary(report)
    assert not any(path.is_relative_to(report["output_dir"]) for path in opened)
    other = "Simulacrum" if name == "advocate" else "Advocate"
    section = _without_paths(report, summary).partition(name.capitalize())[2].partition(other)[0]
    assert status in section
    assert error in section
    assert re.search(rf"\b{code}\b", section)
    assert result["artifact"] in summary
    assert Path(result["artifact"]).read_text(encoding="utf-8") == contents
    assert Path(result["stderr"]).read_text(encoding="utf-8").strip() == error
    if name == "simulacrum":
        assert Path(result["stdout"]).read_text(encoding="utf-8") == contents


@pytest.mark.parametrize("finish", ["AB", "BA"])
def test_overlap_after_advocate_writes_report(tmp_path, capsys, finish):
    advocates = {"A": (17, _BLOCKER, "Cannot read A"), "B": (0, _CLEAN, "")}
    sims = {"B": (0, "Checked B", "")}
    reports = _overlap(
        tmp_path, capsys, advocates, sims, start="AB", finish=finish, at_publication=False,
    )
    a, b = reports["A"], reports["B"]
    assert a["ok"] is False
    _check_evidence(a, "advocate", "failed", 17, _BLOCKER, "Cannot read A")
    _check(a, "simulacrum", "not_requested", None)
    _check_titles(a, "A")
    assert b["ok"] is True
    _check_evidence(b, "advocate", "passed", 0, _CLEAN, "")
    _check_evidence(b, "simulacrum", "completed", 0, "Checked B", "")
    for text in (json.dumps(b), render_review_summary(b)):
        assert "Cannot read A" not in text
        assert not re.search(r"\bA\b", _without_paths(b, text))


@pytest.mark.parametrize("start", ["AB", "BA"])
@pytest.mark.parametrize("both", [False, True])
def test_overlap_at_publication_keeps_codes_and_logs_paired(tmp_path, capsys, start, both):
    advocates = {"A": (17, _CLEAN, "Cannot read A"), "B": (23, _CLEAN, "Cannot read B")}
    sims = {}
    if both:
        sims = {"A": (18, "Answer A", "Cannot check A"), "B": (24, "Answer B", "Cannot check B")}
    reports = _overlap(
        tmp_path, capsys, advocates, sims, start=start, finish=start[::-1], at_publication=True,
    )
    for name, other in ("AB", "BA"):
        report = reports[name]
        assert report["ok"] is False
        _check_evidence(report, "advocate", "failed", *advocates[name])
        stdout = Path(report["advocate"]["stdout"])
        assert stdout.read_text(encoding="utf-8") == f"Reviewed {name}"
        if both:
            _check_evidence(report, "simulacrum", "failed", *sims[name])
        else:
            _check(report, "simulacrum", "not_requested", None)
        for text in (json.dumps(report), render_review_summary(report)):
            assert f"Cannot read {other}" not in text
            assert f"Cannot check {other}" not in text
    assert reports["A"]["advocate"]["artifact"] != reports["B"]["advocate"]["artifact"]


@pytest.mark.parametrize("response", ["", " \t\n  "], ids=["empty", "whitespace"])
def test_simulacrum_needs_a_response(tmp_path, response):
    report = _run(tmp_path, simulacrum=(0, response, ""))
    assert report["ok"] is False
    result = _check(report, "simulacrum", "failed", 0)
    assert re.search(r"empty|no\b|missing|blank|whitespace|did not", result["message"], re.I)
    assert _saved(tmp_path) == report


def test_claim_reaches_packaged_argument_parser_as_a_literal(tmp_path, capsys):
    from pact.vendor.simulacrum import runtime

    def packaged(command, **kwargs):
        assert command[:3] == [sys.executable, "-m", "pact.vendor.simulacrum"]
        stdout = io.StringIO()
        supplied = kwargs.get("input") or ""
        if isinstance(supplied, bytes):
            supplied = supplied.decode("utf-8")
        with patch.object(sys, "argv", command[2:]), patch.object(sys, "stdout", stdout), \
             patch.object(sys, "stdin", io.StringIO(supplied)):
            try:
                runtime.main()
                code = 0
            except SystemExit as exc:
                code = exc.code
        return subprocess.CompletedProcess(command, code, stdout.getvalue(), "")

    argv = [
        "pact", "review", str(tmp_path), "--output-dir", str(tmp_path),
        "--sim-only", "--claim=--help", "--json",
    ]
    with patch.dict("os.environ", {}, clear=True), patch.object(sys, "argv", argv), \
         patch("pact.review.subprocess.run", side_effect=packaged), \
         patch.object(runtime, "call_simulacrum", return_value={"text": "Checked"}) as answer:
        cli.main()
    answer.assert_called_once()
    assert answer.call_args.args[0] == "--help"
    report = json.loads(capsys.readouterr().out)
    assert _saved(tmp_path) == report
    assert report["ok"] is True
    result = _check(report, "simulacrum", "completed", 0)
    assert Path(result["artifact"]).read_text(encoding="utf-8").strip() == "Checked"


@pytest.mark.parametrize("claim, fixed", [
    ("Ready", []),
    ("--help", []),
    ("  Check 'this' twice\nplease  ", []),
    ("--help", ["-m", "pact.vendor.simulacrum"]),
])
def test_configured_simulacrum_receives_claim_immediately_after_quiet(tmp_path, claim, fixed):
    # A positional wrapper can successfully review the wrong text if argv shifts.
    position = len(fixed) + 2
    script = f"import sys\nsys.stdout.buffer.write(sys.argv[{position}].encode('utf-8'))"
    command = [sys.executable, "-B", "-c", script, *fixed]
    with patch.dict("os.environ", {"PACT_SIMULACRUM_CMD": shlex.join(command)}, clear=True):
        report = run_reviews(tmp_path, claim=claim, output_dir=tmp_path, run_advocate=False)
    assert report["ok"] is True
    result = _check(report, "simulacrum", "completed", 0)
    assert Path(result["artifact"]).read_text(encoding="utf-8") == claim
    assert result["command"] == [*command, "--quiet", claim]
    assert _saved(tmp_path) == report


@pytest.mark.parametrize("wrapper", ["review-wrapper", "python-wrapper", "pact-sim"])
def test_wrapper_can_take_the_packaged_module_as_a_fixed_argument(tmp_path, wrapper):
    prefix = [wrapper, "-m", "pact.vendor.simulacrum"]

    def positional(command, **kwargs):
        assert command[:4] == [*prefix, "--quiet"]
        return subprocess.CompletedProcess(command, 0, command[4], "")

    settings = {"PACT_SIMULACRUM_CMD": shlex.join(prefix)}
    with patch.dict("os.environ", settings, clear=True), \
         patch("pact.review.subprocess.run", side_effect=positional):
        report = run_reviews(tmp_path, claim="--help", output_dir=tmp_path, run_advocate=False)
    assert report["ok"] is True
    result = _check(report, "simulacrum", "completed", 0)
    assert Path(result["artifact"]).read_text(encoding="utf-8") == "--help"
    assert _saved(tmp_path) == report


@pytest.mark.parametrize("prefix", [
    ["pact-sim"],
    [sys.executable, str(Path(review.__file__).parent / "vendor/simulacrum/runtime.py")],
    [sys.executable, "-c", "from pact.vendor.simulacrum.runtime import main\nmain()"],
    [sys.executable, "-m", "pact.vendor.simulacrum"],
    [sys.executable, "-B", "-m", "pact.vendor.simulacrum"],
    [sys.executable, "-Bm", "pact.vendor.simulacrum"],
    [sys.executable, "-mpact.vendor.simulacrum"],
    [sys.executable, "-m", "pact.vendor.simulacrum.__main__"],
    [sys.executable, "-m", "pact.vendor.simulacrum.runtime"],
])
def test_configured_packaged_entry_points_still_parse_literal_claims(tmp_path, prefix):
    from pact.vendor.simulacrum import runtime

    def packaged(command, **kwargs):
        assert command[:len(prefix)] == prefix
        assert command[-1] == "--help"
        stdout = io.StringIO()
        argv = ["pact-sim", *command[len(prefix):]]
        with patch.dict("os.environ", kwargs["env"], clear=True), \
             patch.object(sys, "argv", argv), patch.object(sys, "stdout", stdout):
            runtime.main()
        return subprocess.CompletedProcess(command, 0, stdout.getvalue(), "")

    settings = {"PACT_SIMULACRUM_CMD": shlex.join(prefix)}
    with patch.dict("os.environ", settings, clear=True), \
         patch("pact.review.subprocess.run", side_effect=packaged), \
         patch.object(runtime, "call_simulacrum", return_value={"text": "Checked"}) as answer:
        report = run_reviews(tmp_path, claim="--help", output_dir=tmp_path, run_advocate=False)
    answer.assert_called_once()
    assert answer.call_args.args[0] == "--help"
    assert report["ok"] is True
    assert _saved(tmp_path) == report


def test_standalone_simulacrum_still_supports_quiet_help(capsys):
    from pact.vendor.simulacrum import runtime

    with patch.dict("os.environ", {"PACT_SIMULACRUM_CMD": "pact-sim"}, clear=True), \
         patch.object(sys, "argv", ["pact-sim", "--quiet", "--help"]), \
         patch.object(runtime, "call_simulacrum") as answer, pytest.raises(SystemExit) as exc:
        runtime.main()
    assert exc.value.code == 0
    answer.assert_not_called()
    assert "usage:" in capsys.readouterr().out


def _forwarding_command(*options):
    script = (
        "from pact.vendor.simulacrum import runtime\n"
        "runtime.call_simulacrum = lambda question, *_: {'text': question}\n"
        "runtime.main()"
    )
    prefix = [sys.executable, "-B", "-c", script, *options]
    settings = {
        "PACT_SIMULACRUM_CMD": shlex.join(prefix),
        "PYTHONPATH": str(Path(review.__file__).resolve().parents[1]),
    }
    return prefix, settings


@pytest.mark.parametrize("claim", ["--help", "--", "-h", "--quiet", "--temperature=-1", "Ready"])
def test_forwarded_claim_reaches_packaged_runtime_in_child(tmp_path, claim):
    prefix, settings = _forwarding_command()
    with patch.dict("os.environ", settings, clear=True):
        report = run_reviews(tmp_path, claim=claim, output_dir=tmp_path, run_advocate=False)
    assert report["ok"] is True
    result = _check(report, "simulacrum", "completed", 0)
    assert result["command"] == [*prefix, "--quiet", claim]
    assert Path(result["artifact"]).read_text(encoding="utf-8") == claim + "\n"
    assert _saved(tmp_path) == report


@pytest.mark.parametrize("option", ["-h", "--help", "--he"])
def test_configured_help_is_not_a_completed_review(tmp_path, option):
    _, settings = _forwarding_command(option)
    with patch.dict("os.environ", settings, clear=True):
        report = run_reviews(tmp_path, claim="Ready", output_dir=tmp_path, run_advocate=False)
    assert report["ok"] is False
    _check(report, "simulacrum", "failed", 2, option)
    assert _saved(tmp_path) == report


def test_retry_cannot_reuse_previous_clean_report(tmp_path):
    with _publications(tmp_path) as published:
        first = _run(tmp_path, advocate=(0, _CLEAN, ""), simulacrum=(23, "", "Cannot check"))
        assert first["ok"] is False
        _check(first, "advocate", "passed", 0)
        _check(first, "simulacrum", "failed", 23, "Cannot check")
        retry = _run(tmp_path, advocate=(0, None, ""), simulacrum=(0, "Checked", ""))
        assert retry["ok"] is False
        missing = _check(retry, "advocate", "failed", 0)
        assert "report" in missing["message"].lower()
        assert re.search(r"missing|no\b|not\b|absent", missing["message"], re.I)
        completed = _check(retry, "simulacrum", "completed", 0)
        assert "Cannot check" not in completed["message"]
    assert published == [first, retry]
    assert _saved(tmp_path) == retry
    assert Path(first["advocate"]["artifact"]).read_text(encoding="utf-8") == _CLEAN
    assert Path(completed["artifact"]).read_text(encoding="utf-8") == "Checked"


@pytest.mark.parametrize("prior_approval", [False, True], ids=["fresh", "retry"])
def test_cli_publishes_failure_after_target_rename(tmp_path, monkeypatch, capsys, prior_approval):
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "input.json"
    target.write_text('{"example":1}', encoding="utf-8")
    output = tmp_path / "reviews"
    argv = ["pact", "review", "input.json", "--advocate-only", "--output-dir", "reviews", "--json"]

    def approve(command, **kwargs):
        return _answer(command, (0, _CLEAN, ""), None)

    def rename_then_fail(command, **kwargs):
        assert Path(command[2]) == target
        target.rename(tmp_path / "moved.json")
        return _answer(command, (17, None, "Input failed"), None)

    with patch.object(sys, "argv", argv):
        if prior_approval:
            with _reviewers(approve):
                cli.main()
            first = json.loads(capsys.readouterr().out)
            assert first["ok"] is True
            _check(first, "advocate", "passed", 0)
            assert _saved(output) == first
        with _reviewers(rename_then_fail), _publications(output) as published, \
             pytest.raises(SystemExit) as exc:
            cli.main()
    assert exc.value.code == 1
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False
    _check(report, "advocate", "failed", 17, "Input failed")
    assert _saved(output) == report
    assert published == [report]
    assert "error" not in report


@pytest.mark.parametrize("advocate_code", [0, 17])
@pytest.mark.parametrize("sim_code", [0, 23])
def test_every_requested_reviewer_must_succeed(tmp_path, advocate_code, sim_code):
    advocate_error = "Cannot read input" if advocate_code else ""
    sim_error = "Cannot check claim" if sim_code else ""
    report = _atomic_run(
        tmp_path,
        advocate=(advocate_code, _CLEAN, advocate_error),
        simulacrum=(sim_code, "Checked", sim_error),
    )
    assert report["ok"] is (advocate_code == sim_code == 0)
    advocate = _check(
        report, "advocate", "failed" if advocate_code else "passed", advocate_code, advocate_error,
    )
    sim = _check(report, "simulacrum", "failed" if sim_code else "completed", sim_code, sim_error)
    assert "Cannot check claim" not in advocate["message"]
    assert "Cannot read input" not in sim["message"]
    if not advocate_code:
        assert "Cannot read input" not in advocate["message"]
    if not sim_code:
        assert "Cannot check claim" not in sim["message"]


def test_signal_return_codes_are_not_normalized(tmp_path):
    report = _atomic_run(
        tmp_path, advocate=(-9, _CLEAN, "Interrupted"), simulacrum=(-15, "", "Terminated"),
    )
    assert report["ok"] is False
    _check(report, "advocate", "failed", -9, "Interrupted")
    _check(report, "simulacrum", "failed", -15, "Terminated")


def test_whitespace_claim_does_not_start_simulacrum(tmp_path):
    report = _atomic_run(
        tmp_path, advocate=(0, _CLEAN, ""), simulacrum=(0, "Unexpected", ""), claim=" \t\n",
    )
    assert report["ok"] is False
    _check(report, "advocate", "passed", 0)
    _check(report, "simulacrum", "failed", None, "claim")


def test_no_requested_reviewer_cannot_approve(tmp_path):
    report = _atomic_run(tmp_path)
    assert report["ok"] is False
    _check(report, "advocate", "not_requested", None)
    _check(report, "simulacrum", "not_requested", None)


def _rejected(tmp_path, payload):
    report = _run(tmp_path, advocate=(0, payload, ""))
    assert report["ok"] is False
    _check(report, "advocate", "failed", 0)
    _check(report, "simulacrum", "not_requested", None)
    assert _saved(tmp_path) == report
    assert "Review tools: completed" not in render_review_summary(report)
    return report


@pytest.mark.parametrize("payload", [
    pytest.param(None, id="missing"),
    pytest.param("", id="empty"),
    pytest.param(b'{"findings":[],"summary":"\xff"}', id="invalid-utf8"),
    pytest.param('{"findings":', id="malformed-json"),
    pytest.param("[]", id="array"),
    pytest.param("null", id="null"),
    pytest.param("{}", id="no-evidence"),
    pytest.param('{"persona_reports":null}', id="null-personas"),
    pytest.param('{"persona_reports":{}}', id="object-for-personas"),
    pytest.param('{"persona_reports":[null]}', id="null-persona"),
    pytest.param('{"persona_reports":[{"error":"Cannot read","findings":[]}]}',
                 id="persona-error"),
    pytest.param('{"persona_reports":[{"findings":null}]}', id="null-persona-findings"),
    pytest.param('{"persona_reports":[{"findings":[null]}]}', id="null-persona-finding"),
    pytest.param('{"findings":null}', id="null-findings"),
    pytest.param('{"findings":{}}', id="object-for-findings"),
    pytest.param('{"findings":[null]}', id="null-finding"),
    pytest.param('{"findings":[{"title":"No severity"}]}', id="missing-severity"),
    pytest.param('{"findings":[{"severity":null,"title":"Unknown"}]}', id="null-severity"),
    pytest.param('{"findings":[{"severity":"  ","title":"Unknown"}]}', id="blank-severity"),
    pytest.param('{"findings":[{"severity":0,"title":"Unknown"}]}', id="numeric-severity"),
    pytest.param('{"findings":[{"severity":"low","title":-1}]}', id="numeric-title"),
    pytest.param('{"findings":[{"severity":"low","title":null}]}', id="null-title"),
    pytest.param('{"findings":[{"severity":"low","title":"Fine"}],"persona_reports":[null]}',
                 id="invalid-second-list"),
    pytest.param('{"findings":[{"severity":"high","title":"Lost"}],"findings":[]}',
                 id="ambiguous-duplicate-key"),
])
def test_invalid_advocate_evidence_is_a_reported_failure(tmp_path, payload):
    _rejected(tmp_path, payload)


@pytest.mark.parametrize("ok", [False, None, 0, 1, "false", "true", [], {}])
def test_persona_status_must_be_true_when_supplied(tmp_path, ok):
    persona = {"persona": "sage", "ok": ok, "findings": []}
    report = _rejected(tmp_path, json.dumps({"persona_reports": [persona]}))
    if ok is False:
        assert "sage" in report["advocate"]["message"]
    else:
        assert "ok" in report["advocate"]["message"]


@pytest.mark.parametrize("summary", [
    "Error, retry, and timeout paths look sound",
    "Error handling looks sound",
    "Error\thandling looks sound",
    "  eRrOr \t handling: sound",
    "Error? No, the input is valid.",
    "Error\u00a0handling looks sound",
])
def test_prose_beginning_with_error_is_not_a_failure(tmp_path, summary):
    persona = {"summary": summary, "findings": []}
    payload = json.dumps({"persona_reports": [persona]})
    report = _atomic_run(tmp_path, advocate=(0, payload, ""))
    assert report["ok"] is True
    _check(report, "advocate", "passed", 0)


@pytest.mark.parametrize("summary", [
    "Error", "Error: Cannot read input", "  eRrOr : Cannot read input  ",
    "\tError\t:\tCannot read input", "Error\t\nCannot read input",
    "Error\nCannot read input", "ERROR\r\nCannot read input",
])
def test_persona_error_summary_cannot_approve(tmp_path, summary):
    payload = json.dumps({"persona_reports": [{"summary": summary, "findings": []}]})
    _rejected(tmp_path, payload)


def test_cli_reports_multiline_persona_error(tmp_path, capsys):
    payload = '{"persona_reports":[{"summary":"Error\\nCannot read input","findings":[]}]}'

    def fake_run(command, **kwargs):
        return _answer(command, (0, payload, ""), None)

    argv = ["pact", "review", str(tmp_path), "--advocate-only", "--output-dir", str(tmp_path)]
    with _reviewers(fake_run), patch.object(sys, "argv", argv), pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1
    report = _saved(tmp_path)
    assert report["ok"] is False
    _check(report, "advocate", "failed", 0)
    summary = capsys.readouterr().out
    assert summary == render_review_summary(report) + "\n"
    assert "Review tools: needs attention" in summary


@pytest.mark.parametrize("severity", ["  cRiTiCal ", "\tHiGh  "])
@pytest.mark.parametrize("nested", [False, True], ids=["top-level", "persona"])
def test_blockers_are_recognized_at_either_level(tmp_path, severity, nested):
    findings = {"findings": [{"severity": severity, "title": "Missing validation"}]}
    payload = {"persona_reports": [findings]} if nested else findings
    report = _rejected(tmp_path, json.dumps(payload))
    _check_titles(report, "Missing validation")


@pytest.mark.parametrize("nested", [False, True], ids=["top-level", "persona"])
def test_unknown_severity_cannot_approve(tmp_path, nested):
    section = {"findings": [{"severity": "critcal", "title": "Missing validation"}]}
    payload = {"persona_reports": [section]} if nested else section
    report = _rejected(tmp_path, json.dumps(payload))
    assert "severity" in report["advocate"]["message"]
    _check_titles(report, "Missing validation")


def test_valid_nonblocking_severities_and_successful_persona(tmp_path):
    findings = [
        {"severity": " MeDium ", "title": "First"},
        {"severity": "low", "title": "Second"},
        {"severity": "\tINFO\n", "title": "Third"},
    ]
    persona = {"ok": True, "error": None, "findings": findings}
    payload = json.dumps({"persona_reports": [persona]})
    report = _atomic_run(tmp_path, advocate=(0, payload, ""))
    assert report["ok"] is True
    _check(report, "advocate", "passed", 0)
    _check_titles(report, "First", "Second", "Third")


@pytest.mark.parametrize("limit", [4300, 0], ids=["limited", "unlimited"])
@pytest.mark.parametrize("as_title", [False, True], ids=["document", "critical-title"])
def test_large_integer_cannot_escape_report_validation(tmp_path, limit, as_title):
    payload = "9" * 5000
    if as_title:
        prefix = '{"persona_reports":[{"findings":[{"severity":"critical","title":'
        payload = prefix + payload + '}]}]}'
    previous = sys.get_int_max_str_digits()
    try:
        sys.set_int_max_str_digits(limit)
        _rejected(tmp_path, payload)
    finally:
        sys.set_int_max_str_digits(previous)


@pytest.mark.parametrize("severity", ["high", "low"])
def test_substring_finding_titles_remain_distinct(tmp_path, severity):
    titles = ["Missing input", "input"]
    findings = [{"severity": severity, "title": title} for title in titles]
    payload = json.dumps({"findings": findings})
    report = _run(tmp_path, advocate=(0, payload, ""))
    assert report["ok"] is (severity == "low")
    _check(report, "advocate", "passed" if severity == "low" else "failed", 0)
    _check_titles(report, *titles)
    assert _saved(tmp_path) == report


@pytest.mark.parametrize("code", [0, 17])
def test_advocate_evidence_is_read_once_even_on_failure(tmp_path, code):
    emitted = None

    def fake_run(command, **kwargs):
        nonlocal emitted
        error = "Cannot read A" if code else ""
        result = _answer(command, (code, _BLOCKER, error), None)
        emitted = Path(command[command.index("--output") + 1])
        opened.clear()
        return result

    with _reviewers(fake_run), _opened_paths() as opened:
        report = run_reviews(tmp_path, output_dir=tmp_path, run_simulacrum=False)
        _check_titles(report, "A")
    assert opened.count(emitted) == 1
    assert report["ok"] is False
    _check(report, "advocate", "failed", code, "Cannot read A" if code else "")
    assert _saved(tmp_path) == report


def _long_folder(tmp_path, length):
    path = tmp_path.resolve()
    while length - len(os.fsencode(path)) > 240:
        path = path / ("d" * 199)
    path = path / ("d" * (length - len(os.fsencode(path)) - 1))
    path.mkdir(parents=True)
    assert len(os.fsencode(path)) == length
    return path


@pytest.fixture
def path_boundary(monkeypatch):
    """Include the terminating NUL in the 1024-byte limit, including on Linux."""

    def guard(original, count):
        def limited(*args, **kwargs):
            for path in args[:count]:
                if not isinstance(path, int) and len(os.fsencode(path)) >= 1024:
                    raise OSError(errno.ENAMETOOLONG, "Path too long", path)
            return original(*args, **kwargs)

        return limited

    for module in (io, builtins, os):
        monkeypatch.setattr(module, "open", guard(module.open, 1))
    monkeypatch.setattr(os, "mkdir", guard(os.mkdir, 1))
    monkeypatch.setattr(os, "replace", guard(os.replace, 2))
    monkeypatch.setattr(os, "rename", guard(os.rename, 2))


@pytest.mark.parametrize("length", [None, 991], ids=["short", "long"])
def test_target_named_advocate_json_is_never_reviewer_output(tmp_path, path_boundary, length):
    output = _long_folder(tmp_path, length) if length else tmp_path
    target = output / "advocate.json"
    target.write_text('{"example":1}', encoding="utf-8")
    report = _atomic_run(output, target=target, advocate=(17, None, "Input failed"))
    assert target.read_bytes() == b'{"example":1}'
    assert report["ok"] is False
    result = _check(report, "advocate", "failed", 17, "Input failed")
    command = result["command"]
    destination = Path(command[command.index("--output") + 1])
    assert destination != target
    assert len(os.fsencode(destination)) < 1024
    assert result["artifact"] != str(target)


def test_directory_in_place_of_public_advocate_copy_is_preserved(tmp_path):
    output = tmp_path / "reviews"
    directory = output / "advocate.json"
    directory.mkdir(parents=True)
    report = _atomic_run(output, target=tmp_path, advocate=(17, _CLEAN, "Input failed"))
    assert directory.is_dir()
    assert report["ok"] is False
    result = _check(report, "advocate", "failed", 17, "Input failed")
    assert Path(result["artifact"]).read_text(encoding="utf-8") == _CLEAN


def test_public_copies_are_separate_from_the_returned_paths(tmp_path):
    def fake_run(command, **kwargs):
        return _answer(command, (0, _CLEAN, "Note"), (0, "Checked", "Detail"), "Done")

    with _reviewers(fake_run):
        report = run_reviews(tmp_path, claim="Ready", output_dir=tmp_path)
    assert report["ok"] is True
    assert _saved(tmp_path) == report
    for tool, field, filename, contents in [
        ("advocate", "artifact", "advocate.json", _CLEAN),
        ("advocate", "stdout", "advocate.stdout.txt", "Done"),
        ("advocate", "stderr", "advocate.stderr.txt", "Note"),
        ("simulacrum", "artifact", "simulacrum.md", "Checked"),
        ("simulacrum", "stderr", "simulacrum.stderr.txt", "Detail"),
    ]:
        public = tmp_path / filename
        private = Path(report[tool][field])
        assert private != public
        assert private.read_text(encoding="utf-8") == contents
        assert public.read_text(encoding="utf-8") == contents


@pytest.mark.parametrize("name", ["advocate.json", "simulacrum.md"])
def test_convenience_copy_cannot_follow_a_link_to_the_target(tmp_path, name):
    target = tmp_path / "example"
    target.write_text("original", encoding="utf-8")
    (tmp_path / name).symlink_to(target)
    report = _run(tmp_path, target=target, advocate=(0, _CLEAN, ""), simulacrum=(0, "Checked", ""))
    assert target.read_text(encoding="utf-8") == "original"
    assert report["ok"] is True
    assert _saved(tmp_path) == report


def test_review_json_target_is_not_replaced_by_its_own_review(tmp_path):
    target = tmp_path / "review.json"
    target.write_text('{"example":1}', encoding="utf-8")
    report = _run(tmp_path, target=target, advocate=(0, _CLEAN, ""))
    assert target.read_bytes() == b'{"example":1}'
    assert report["ok"] is False


@pytest.mark.parametrize("name", [
    "advocate.json", "advocate.stdout.txt", "advocate.stderr.txt",
    "simulacrum.md", "simulacrum.stderr.txt", "review.json",
])
def test_publication_preserves_another_running_reviews_target(tmp_path, name):
    target = tmp_path / name
    original = '{"example":1}'
    target.write_text(original, encoding="utf-8")
    output = tmp_path / "separate"
    launch = subprocess.run

    def publish_during_review(command, **kwargs):
        assert Path(command[2]) == target
        with patch.object(subprocess, "run", launch):
            other, _ = _isolated(tmp_path, advocate=(0, _CLEAN, ""), simulacrum=(0, "Checked", ""))
        assert target.read_text(encoding="utf-8") == original
        if name == "review.json":
            _publication_failed(other)
        else:
            assert other["ok"] is True
            assert _saved(tmp_path) == other
        return _answer(command, (0, _CLEAN, ""), None)

    with _reviewers(publish_during_review):
        report = run_reviews(target, output_dir=output, run_simulacrum=False)
    assert report["ok"] is True
    assert _saved(output) == report
    assert target.read_text(encoding="utf-8") == original
    # Once the reader finishes, ordinary replacements must still work.
    retry = _atomic_run(tmp_path, advocate=(0, _CLEAN, ""), simulacrum=(0, "Other", ""))
    assert retry["ok"] is True
    assert target.read_text(encoding="utf-8") != original


def test_review_of_read_only_input_can_publish_elsewhere(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    target = source / "advocate.json"
    target.write_text("original", encoding="utf-8")
    output = tmp_path / "reviews"
    original_open = os.open

    def read_only(path, flags, *args, **kwargs):
        if flags & os.O_CREAT and Path(path).parent == source:
            raise OSError(errno.EROFS, "Read-only file system", path)
        return original_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", read_only)
    report = _atomic_run(output, target=target, advocate=(0, _CLEAN, ""))
    assert report["ok"] is True
    assert target.read_text(encoding="utf-8") == "original"


def test_unrelated_dotfiles_do_not_prevent_replacing_an_approval(tmp_path):
    unrelated = tmp_path / ".r-example1"
    unrelated.symlink_to(tmp_path / "missing")
    (tmp_path / "review.json").write_text('{"ok":true}', encoding="utf-8")
    report = _atomic_run(tmp_path, advocate=(17, None, "Input failed"))
    _check(report, "advocate", "failed", 17, "Input failed")
    assert report["ok"] is False
    assert unrelated.is_symlink()


@pytest.mark.parametrize("name", ["advocate.json", "review.json"])
@pytest.mark.parametrize("move", [False, True], ids=["hard-link", "renamed"])
def test_original_input_identity_survives_renaming_and_aliases(tmp_path, name, move):
    target = tmp_path / "input.json"
    target.write_text("original", encoding="utf-8")
    destination = tmp_path / name

    def fake_run(command, **kwargs):
        if move:
            target.rename(destination)
        else:
            destination.hardlink_to(target)
        return _answer(command, (0, _CLEAN, ""), None)

    with _reviewers(fake_run):
        report = run_reviews(target, output_dir=tmp_path, run_simulacrum=False)
    assert destination.read_text(encoding="utf-8") == "original"
    _check(report, "advocate", "passed", 0)
    if name == "review.json":
        assert report["ok"] is False
        assert "publish" in report["error"].lower()
    else:
        assert report["ok"] is True
        assert _saved(tmp_path) == report


def test_two_printed_response_paths_fit_and_remain_readable(tmp_path, path_boundary, capsys):
    output = _long_folder(tmp_path, 1001)
    paths = []
    argv = [
        "pact", "review", str(tmp_path), "--sim-only", "--claim", "Ready",
        "--output-dir", str(output),
    ]
    for response in ("Checked", "Other"):
        def fake_run(command, **kwargs):
            return _answer(command, None, (0, response, ""))

        with _reviewers(fake_run), patch.object(sys, "argv", argv), \
             _publications(output) as published:
            cli.main()
        report = _saved(output)
        assert published == [report]
        assert report["ok"] is True
        result = _check(report, "simulacrum", "completed", 0)
        assert result["artifact"] in capsys.readouterr().out
        path = Path(result["artifact"])
        assert path != output / "simulacrum.md"
        assert len(os.fsencode(path)) < 1024
        paths.append(path)
    assert [path.read_text(encoding="utf-8") for path in paths] == ["Checked", "Other"]


def test_final_replacement_fits_near_path_boundary(tmp_path, path_boundary):
    output = _long_folder(tmp_path, 1008)
    report = _atomic_run(output, target=tmp_path)
    assert report["ok"] is False
    _check(report, "advocate", "not_requested", None)
    _check(report, "simulacrum", "not_requested", None)


if __name__ == "__main__":
    import resource
    import signal

    limit, options = json.load(sys.stdin)
    if limit is not None:
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        _, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
        resource.setrlimit(resource.RLIMIT_FSIZE, (limit, hard))
    report = _run(Path.cwd(), **options)
    print(json.dumps(report))
    print(render_review_summary(report))
