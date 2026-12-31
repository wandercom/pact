"""Review evidence belongs to the invocation that collected it."""

from __future__ import annotations

import argparse
import builtins
import io
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from threading import Event, local
from unittest.mock import patch

import pytest

from pact import cli, review
from pact.review import render_review_summary, run_reviews

CLEAN = '{"findings":[]}'


def _saved(folder):
    return json.loads((folder / "review.json").read_text(encoding="utf-8"))


def _check(report, name, status, code, message=""):
    result = report[name]
    assert result["status"] == status
    assert result["returncode"] == code
    if status == "failed":
        assert result["message"].strip()
    if message:
        assert message in result["message"]
    return result


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _printed(report):
    """Exercise both CLI formats after the other invocation has finished."""
    args = argparse.Namespace(
        target=report["target"], output_dir=report["output_dir"],
        claim=report["claim"], provider="", timeout=600,
        sim_only=report["advocate"]["status"] == "not_requested",
        advocate_only=report["simulacrum"]["status"] == "not_requested",
    )
    with patch.object(review, "run_reviews", return_value=report):
        for args.json_output in (True, False):
            with redirect_stdout(io.StringIO()) as stream:
                if report["ok"]:
                    cli.cmd_review(args)
                else:
                    with pytest.raises(SystemExit) as exc:
                        cli.cmd_review(args)
                    assert exc.value.code == 1
            if args.json_output:
                assert json.loads(stream.getvalue()) == report
            else:
                summary = stream.getvalue()
                assert summary.rstrip() == render_review_summary(report).rstrip()
                for name in ("advocate", "simulacrum"):
                    result = report[name]
                    assert result["status"] in summary
                    if result["returncode"] is not None:
                        code = result["returncode"]
                        assert re.search(rf"\b{code}\b", summary.replace(report["output_dir"], ""))
                    assert result["message"] in summary
                    if result["artifact"] and Path(result["artifact"]).is_file():
                        assert result["artifact"] in summary
                return summary


class Reviewer(local):
    data = CLEAN
    advocate = 0
    sim = 0
    response = "Checked"
    label = ""
    pause = None

    def run(self, command, **kwargs):
        if command[0] == "/fake/advocate":
            self.output = Path(command[command.index("--output") + 1])
            if self.data is not None:
                try:
                    if isinstance(self.data, bytes):
                        self.output.write_bytes(self.data)
                    else:
                        self.output.write_text(self.data, encoding="utf-8")
                except OSError:
                    if not self.advocate:
                        raise
            code = self.advocate
            stdout = "Reviewed " + self.label
            stderr = "Cannot read " + self.label if self.label else "Input failed"
        else:
            code = self.sim
            stdout = self.response
            stderr = "Cannot check " + self.label
        if self.pause:
            self.pause(command[0] == "/fake/advocate")
        return subprocess.CompletedProcess(command, code, stdout, stderr if code else "")


@pytest.fixture
def reviewer(monkeypatch):
    fake = Reviewer()
    monkeypatch.setattr(review.shutil, "which", lambda name: "/fake/advocate")
    monkeypatch.setattr(review.subprocess, "run", fake.run)
    monkeypatch.setenv("PACT_SIMULACRUM_CMD", "/fake/sim")
    monkeypatch.setenv("PACT_ADVOCATE_PROVIDER", "openai")
    return fake


class Publications:
    def __init__(self):
        self.replaced = []
        self.direct = []
        self.pause = None

    def observe(self, path):
        if isinstance(path, int):
            return False
        if Path(path).name == "review.json" and Path(path).parent == self.folder:
            if self.pause:
                self.pause()
            return True
        return False

    def opening(self, original):
        def tracked(path, *args, **kwargs):
            if self.observe(path):
                self.direct.append(path)
            return original(path, *args, **kwargs)
        return tracked

    def replacing(self, original):
        def tracked(src, dst, *args, **kwargs):
            if self.observe(dst):
                snapshot = json.loads(Path(src).read_text(encoding="utf-8"))
                original(src, dst, *args, **kwargs)
                self.replaced.append(snapshot)
                return
            return original(src, dst, *args, **kwargs)
        return tracked

    def check(self, *reports):
        assert not self.direct
        assert self.replaced == list(reports)
        self.pause = None
        assert _saved(self.folder) == reports[-1]


@pytest.fixture
def publications(tmp_path, monkeypatch):
    observer = Publications()
    observer.folder = tmp_path.resolve()
    for module in (builtins, io, os):
        monkeypatch.setattr(module, "open", observer.opening(module.open))
    for name in ("replace", "rename"):
        monkeypatch.setattr(os, name, observer.replacing(getattr(os, name)))
    return observer


@pytest.mark.parametrize("first", ["A", "B"])
@pytest.mark.parametrize("stage", ["collection", "publication", "both"])
def test_overlap(tmp_path, reviewer, publications, first, stage):
    paused = Event()
    resume = Event()
    reached = Event()
    collecting = stage == "collection"
    held = "A" if collecting else ("B" if first == "A" else "A")
    other = "B" if held == "A" else "A"
    blocked = '{"persona_reports":[{"findings":[{"severity":"critical","title":"A"}]}]}'

    def pause_publication():
        if reviewer.label == held:
            reached.set()
            paused.set()
            resume.wait()

    def invoke(label):
        reviewer.label = label
        reviewer.data = blocked if collecting and label == "A" else CLEAN
        reviewer.advocate = 17 if label == "A" else (0 if collecting else 23)
        reviewer.sim = (18 if label == "A" else 24) if stage == "both" else 0
        reviewer.response = "Checked " + label

        def pause(advocate):
            if label == "A" and advocate:
                reached.set()
                paused.set()
                resume.wait()
            elif label == "B" and not advocate and first == "A":
                resume.set()
                finished.wait()

        if collecting:
            reviewer.pause = pause
        return run_reviews(
            tmp_path, claim="Ready", output_dir=tmp_path,
            run_simulacrum=stage == "both" or (collecting and label == "B"),
        )

    finished = Event()
    if not collecting:
        publications.pause = pause_publication
    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(invoke, held)
        a.add_done_callback(lambda _: paused.set())
        a.add_done_callback(lambda _: finished.set())
        paused.wait()
        b = pool.submit(invoke, other)
        b.add_done_callback(lambda _: resume.set())
        results = {held: a.result(), other: b.result()}

    assert reached.is_set()
    for label, report in results.items():
        success = collecting and label == "B"
        assert report["ok"] is success
        adv = _check(
            report, "advocate", "passed" if success else "failed",
            17 if label == "A" else (0 if success else 23),
            "" if success else "Cannot read " + label,
        )
        body = Path(adv["artifact"]).read_text(encoding="utf-8")
        assert json.loads(body) == json.loads(blocked if collecting and label == "A" else CLEAN)
        assert Path(adv["stdout"]).read_text(encoding="utf-8") == "Reviewed " + label
        assert Path(adv["stderr"]).read_text(encoding="utf-8") == (
            "" if success else "Cannot read " + label
        )
        if success or stage == "both":
            sim = _check(
                report, "simulacrum", "completed" if success else "failed",
                0 if success else (18 if label == "A" else 24),
                "" if success else "Cannot check " + label,
            )
            assert Path(sim["artifact"]).read_text(encoding="utf-8") == "Checked " + label
            assert Path(sim["stderr"]).read_text(encoding="utf-8") == (
                "" if success else "Cannot check " + label
            )
        else:
            _check(report, "simulacrum", "not_requested", None)
        summary = _printed(report)
        if collecting:
            assert ("A" in set(_strings(report))) is (label == "A")
            if label == "A":
                without_message = summary.replace("Cannot read A", "")
                assert re.search(r"\bA\b", without_message.replace(str(tmp_path), ""))
    publications.check(results[first], results["B" if first == "A" else "A"])


@pytest.mark.parametrize("adv,sim", [(0, 0), (17, 0), (0, 23), (17, 23)])
def test_exit_pairs(tmp_path, reviewer, publications, adv, sim):
    reviewer.advocate = adv
    reviewer.sim = sim
    reviewer.label = "X"
    report = run_reviews(tmp_path, output_dir=tmp_path, claim="Ready")
    assert report["ok"] is (adv == sim == 0)
    _check(report, "advocate", "failed" if adv else "passed", adv,
           "Cannot read X" if adv else "")
    _check(report, "simulacrum", "failed" if sim else "completed", sim,
           "Cannot check X" if sim else "")
    publications.check(report)


def test_retry_without_report(tmp_path, reviewer, publications):
    reviewer.sim = 23
    first = run_reviews(tmp_path, output_dir=tmp_path, claim="Ready")
    assert first["ok"] is False
    _check(first, "advocate", "passed", 0)
    _check(first, "simulacrum", "failed", 23, "Cannot check")
    reviewer.data = None
    reviewer.sim = 0
    retry = run_reviews(tmp_path, output_dir=tmp_path, claim="Ready")
    assert retry["ok"] is False
    _check(retry, "advocate", "failed", 0, "report")
    _check(retry, "simulacrum", "completed", 0)
    publications.check(first, retry)


def test_blank_claim(tmp_path, reviewer, publications):
    report = run_reviews(tmp_path, claim=" \t ", output_dir=tmp_path)
    assert report["ok"] is False
    _check(report, "advocate", "passed", 0)
    _check(report, "simulacrum", "failed", None, "claim")
    publications.check(report)


@pytest.mark.parametrize("response", ["", " \n\t"])
def test_missing_response(tmp_path, reviewer, response):
    reviewer.response = response
    report = run_reviews(tmp_path, output_dir=tmp_path, claim="Ready", run_advocate=False)
    assert report["ok"] is False
    result = _check(report, "simulacrum", "failed", 0)
    assert any(word in result["message"].lower() for word in ("empty", "missing", "no ", "blank"))
    assert _saved(tmp_path) == report


@pytest.mark.parametrize("data", [
    None,
    "{",
    b'{"findings":[],"summary":"\xff"}',
    "[]",
    "{}",
    '{"findings":[],"findings":[]}',
    '{"persona_reports":null}',
    '{"persona_reports":{}}',
    '{"persona_reports":[null]}',
    '{"persona_reports":[{"error":"Unavailable"}]}',
    '{"persona_reports":[{"summary":" Error: unavailable"}]}',
    '{"persona_reports":[{"error":"Unavailable","findings":[]}]}',
    '{"persona_reports":[{"summary":" Error: unavailable","findings":[]}]}',
    '{"persona_reports":[{"findings":null}]}',
    '{"persona_reports":[{"findings":[null]}]}',
    '{"findings":{}}',
    '{"findings":[null]}',
    '{"findings":[{"severity":"low","title":"ok"},null]}',
])
def test_invalid_report(tmp_path, reviewer, data):
    reviewer.data = data
    report = run_reviews(tmp_path, output_dir=tmp_path, run_simulacrum=False)
    assert report["ok"] is False
    _check(report, "advocate", "failed", 0)
    assert _saved(tmp_path) == report


@pytest.mark.parametrize("limit", [4300, 0])
@pytest.mark.parametrize("as_title", [True, False])
def test_large_number(tmp_path, reviewer, limit, as_title):
    digits = "9" * 5000
    reviewer.data = (
        '{"findings":[{"severity":"critical","title":' + digits + '}]}'
        if as_title else digits
    )
    previous = sys.get_int_max_str_digits()
    try:
        sys.set_int_max_str_digits(limit)
        report = run_reviews(tmp_path, output_dir=tmp_path, run_simulacrum=False)
        assert report["ok"] is False
        _check(report, "advocate", "failed", 0)
        assert _saved(tmp_path) == report
    finally:
        sys.set_int_max_str_digits(previous)


@pytest.mark.parametrize("severity", [" cRiTiCal ", " HiGh "])
@pytest.mark.parametrize("nested", [False, True])
def test_blockers(tmp_path, reviewer, severity, nested):
    data = {"findings": [{"severity": severity, "title": "Broken input"}]}
    reviewer.data = json.dumps({"persona_reports": [data]} if nested else data)
    report = run_reviews(tmp_path, output_dir=tmp_path, run_simulacrum=False)
    assert report["ok"] is False
    _check(report, "advocate", "failed", 0)
    assert "Broken input" in render_review_summary(report)
    assert _saved(tmp_path) == report


def test_substring_titles(tmp_path, reviewer):
    reviewer.data = json.dumps({"findings": [
        {"severity": "high", "title": "Missing input"},
        {"severity": "critical", "title": "input"},
    ]})
    report = run_reviews(tmp_path, output_dir=tmp_path, run_simulacrum=False)
    assert {"Missing input", "input"} <= set(_strings(report))
    summary = render_review_summary(report)
    assert "Missing input" in summary
    assert "input" in summary.replace("Missing input", "").replace(str(tmp_path), "")
    assert _saved(tmp_path) == report


def test_help_is_literal(tmp_path, monkeypatch):
    from pact.vendor.simulacrum import runtime

    monkeypatch.delenv("PACT_SIMULACRUM_CMD", raising=False)
    monkeypatch.setattr(sys, "argv", [
        "pact", "review", str(tmp_path), "--sim-only", "--claim=--help",
        "--output-dir", str(tmp_path),
    ])

    def packaged(command, **kwargs):
        assert command[:3] == [sys.executable, "-m", "pact.vendor.simulacrum"]
        with patch.object(sys, "argv", command[2:]), redirect_stdout(io.StringIO()) as out:
            try:
                runtime.main()
            except SystemExit as exc:
                return subprocess.CompletedProcess(command, exc.code, out.getvalue(), "")
        return subprocess.CompletedProcess(command, 0, out.getvalue(), "")

    with patch.object(runtime, "call_simulacrum", return_value={"text": "Checked"}) as call, \
         patch.object(review.subprocess, "run", side_effect=packaged):
        cli.main()
    call.assert_called_once()
    assert call.call_args.args[0] == "--help"
    report = _saved(tmp_path)
    assert report["ok"] is True
    result = _check(report, "simulacrum", "completed", 0)
    assert Path(result["artifact"]).read_text(encoding="utf-8").strip() == "Checked"


def _long_folder(root, length):
    folder = root.resolve()
    while length - len(os.fsencode(folder)) > 201:
        folder /= "d" * 180
    folder /= "d" * (length - len(os.fsencode(folder)) - 1)
    folder.mkdir(parents=True)
    assert len(os.fsencode(folder)) == length
    return folder


@pytest.fixture
def path_limit(monkeypatch):
    def guard(original, count):
        def limited(*args, **kwargs):
            for path in args[:count]:
                if not isinstance(path, int) and len(os.fsencode(path)) >= 1024:
                    raise OSError("Path too long")
            return original(*args, **kwargs)
        return limited

    for module in (builtins, io, os):
        monkeypatch.setattr(module, "open", guard(module.open, 1))
    for name in ("mkdir", "replace", "rename"):
        monkeypatch.setattr(os, name, guard(getattr(os, name), 1 if name == "mkdir" else 2))


@pytest.mark.parametrize("case", ["target", "directory", "long"])
def test_output_collision(tmp_path, reviewer, publications, path_limit, case):
    folder = _long_folder(tmp_path, 991) if case == "long" else tmp_path / "reviews"
    folder.mkdir(exist_ok=True)
    publications.folder = folder.resolve()
    public = folder / "advocate.json"
    target = tmp_path
    if case == "directory":
        public.mkdir()
    else:
        target = public
        target.write_text('{"example":1}', encoding="utf-8")
        reviewer.data = None
    reviewer.advocate = 17
    report = run_reviews(target, output_dir=folder, run_simulacrum=False)
    assert report["ok"] is False
    _check(report, "advocate", "failed", 17, "Input failed")
    assert reviewer.output.resolve() != public.resolve()
    if case == "directory":
        assert public.is_dir()
        assert reviewer.output.read_text(encoding="utf-8") == CLEAN
    else:
        assert public.read_text(encoding="utf-8") == '{"example":1}'
    publications.check(report)


def test_long_private_paths(tmp_path, reviewer, publications, path_limit):
    folder = _long_folder(tmp_path, 1001)
    publications.folder = folder
    reports = []
    for response in ("Checked", "Other"):
        reviewer.response = response
        report = run_reviews(tmp_path, claim="Ready", output_dir=folder, run_advocate=False)
        assert report["ok"] is True
        _check(report, "simulacrum", "completed", 0)
        reports.append(report)
    for report, response in zip(reports, ("Checked", "Other")):
        artifact = Path(report["simulacrum"]["artifact"])
        assert artifact != folder / "simulacrum.md"
        assert str(artifact) in _printed(report)
        assert artifact.read_text(encoding="utf-8") == response
    publications.check(*reports)


@pytest.mark.parametrize("length", [None, 1008])
def test_no_reviewers(tmp_path, reviewer, publications, path_limit, length):
    folder = _long_folder(tmp_path, length) if length else tmp_path
    publications.folder = folder.resolve()
    report = run_reviews(
        tmp_path, output_dir=folder, run_advocate=False, run_simulacrum=False,
    )
    assert report["ok"] is False
    for name in ("advocate", "simulacrum"):
        _check(report, name, "not_requested", None)
    publications.check(report)


def _isolated(folder, script, limit=0, *args):
    # Keep the parent's locale, signal handlers and resource limits intact.
    setup = """
import json
import os
import resource
import signal
import sys
from pathlib import Path
from unittest.mock import patch
from pact.review import run_reviews, render_review_summary

folder = Path(sys.argv[1])
limit = int(sys.argv[2])
if limit:
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit))
"""
    process = subprocess.run(
        [sys.executable, "-B", "-c", setup + script, str(folder), str(limit), *args],
        capture_output=True,
        env={
            "PATH": os.defpath,
            "PYTHONPATH": str(Path(review.__file__).resolve().parents[1]),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUTF8": "0",
            "PYTHONCOERCECLOCALE": "0",
            "PYTHONIOENCODING": "ascii",
            "LC_ALL": "C",
            "PACT_ADVOCATE_PROVIDER": "openai",
        },
    )
    assert process.returncode == 0, process.stderr.decode("utf-8", errors="replace")
    return process.stdout.decode("ascii").splitlines()


def test_compact_retry():
    titles = [
        f"Missing validation for ‘postal_code’ in address form {i:02d}"
        for i in range(40)
    ]
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        folder = Path(directory).resolve()
        lines = _isolated(folder, r'''
from subprocess import CompletedProcess

def advocate(command, **kwargs):
    path = Path(command[command.index("--output") + 1])
    path.write_text(data, encoding="utf-8")
    return CompletedProcess(command, code, "", "Input failed" if code else "")

with patch("pact.review.shutil.which", return_value="advocate"), \
     patch("pact.review.subprocess.run", side_effect=advocate):
    for code in (0, 17):
        data = '{"findings":[]}'
        if code:
            findings = [
                {"severity": "critical",
                 "title": f"Missing validation for \u2018postal_code\u2019 in address form {i:02d}"}
                for i in range(40)
            ]
            data = json.dumps({"persona_reports": [{"findings": findings}]},
                              ensure_ascii=False, separators=(",", ":"))
        result = run_reviews(folder, output_dir=folder, run_simulacrum=False)
        print(json.dumps(result))
        assert json.loads((folder / "review.json").read_text(encoding="utf-8")) == result
''', 4096)
        first, retry = map(json.loads, lines)
        assert first["ok"] is True
        assert retry["ok"] is False
        _check(retry, "advocate", "failed", 17, "Input failed")
        assert set(titles) <= set(_strings(retry))
        assert _saved(folder) == retry
        assert titles[-1] in (folder / "review.json").read_text(encoding="utf-8")


@pytest.mark.parametrize("title", [
    "Broken boundary",
    "Missing validation: " + "x" * 1800,
    "y" + "\n" * 920,
    "界" * 620,
], ids=["short", "long", "escaped", "multibyte"])
def test_blocking_title_retry(title):
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        folder = Path(directory).resolve()
        lines = _isolated(folder, r'''
from subprocess import CompletedProcess

def advocate(command, **kwargs):
    path = Path(command[command.index("--output") + 1])
    path.write_text(data, encoding="utf-8")
    return CompletedProcess(command, 0, "", "")

with patch("pact.review.shutil.which", return_value="advocate"), \
     patch("pact.review.subprocess.run", side_effect=advocate):
    finding = {"severity": "high", "title": json.loads(sys.argv[3])}
    blocked = json.dumps({"persona_reports": [{"findings": [finding]}]},
                         ensure_ascii=False, separators=(",", ":"))
    for data in ('{"findings":[]}', blocked):
        result = run_reviews(folder, output_dir=folder, run_simulacrum=False)
        print(json.dumps(result))
        saved = (folder / "review.json").read_text(encoding="utf-8")
        print(json.dumps(json.loads(saved)))
''', 4096, json.dumps(title))
        first, saved_first, retry, saved_retry = map(json.loads, lines)
        assert first["ok"] is True
        assert saved_first == first
        assert retry["ok"] is False
        result = _check(retry, "advocate", "failed", 0, "1 blocking Advocate finding")
        assert result["finding_titles"] == [title]
        assert saved_retry == retry
        assert title in _printed(retry)
        if title == "Broken boundary":
            assert title in result["message"]
        else:
            assert title not in result["message"]


@pytest.mark.parametrize("persistent", [False, True])
def test_short_report_write(tmp_path, reviewer, publications, monkeypatch, persistent):
    first = run_reviews(tmp_path, output_dir=tmp_path, run_simulacrum=False)
    assert first["ok"] is True
    title = 'café: "quoted"\n'
    finding = {"severity": " Critical ", "title": title}
    reviewer.data = json.dumps({
        "findings": [finding, None],
        "persona_reports": [{"findings": [finding] * 3}],
    })
    write = Path.write_text

    def short_write(path, text, *args, **kwargs):
        if '"schema_version"' in text:
            message = json.loads(text)["advocate"]["message"]
            if persistent or title in message:
                text = text[:len(text) // 2]
        return write(path, text, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", short_write)
    retry = run_reviews(tmp_path, output_dir=tmp_path, run_simulacrum=False)
    assert retry["ok"] is False
    result = _check(retry, "advocate", "failed", 0, "4 blocking Advocate finding")
    assert "Invalid Advocate finding" in result["message"]
    assert result["finding_titles"] == [title] * 4
    if persistent:
        assert "Could not publish review.json" in retry["message"]
        publications.check(first)
    else:
        assert title not in result["message"]
        publications.check(first, retry)


@pytest.mark.parametrize("limit", [4096, 16384])
def test_response_size(tmp_path, limit):
    lines = _isolated(tmp_path, r'''
import shlex
os.environ["PACT_SIMULACRUM_CMD"] = shlex.join([
    sys.executable, "-c", "print('x' * 8192); print('Reject')",
])
print(json.dumps(run_reviews(folder, claim="Ready", output_dir=folder, run_advocate=False)))
''', limit)
    report = json.loads(lines[0])
    assert _saved(tmp_path) == report
    if limit == 4096:
        assert report["ok"] is False
        result = _check(report, "simulacrum", "failed", 0)
        assert any(word in result["message"].lower() for word in ("sav", "writ", "persist"))
        if result["artifact"]:
            assert not Path(result["artifact"]).is_file()
    else:
        assert report["ok"] is True
        result = _check(report, "simulacrum", "completed", 0)
        artifact = Path(result["artifact"])
        assert artifact != tmp_path / "simulacrum.md"
        assert artifact.read_bytes() == b"x" * 8192 + b"\nReject\n"


@pytest.mark.parametrize(("name", "provider"), [
    pytest.param("advocate", "openai", id="advocate"),
    pytest.param("advocate", "auto", id="advocate-auto"),
    pytest.param("simulacrum", "auto", id="simulacrum"),
])
def test_invalid_stderr(tmp_path, monkeypatch, name, provider):
    monkeypatch.setenv("PACT_ADVOCATE_PROVIDER", provider)
    command = [
        sys.executable, "-c",
        r"import sys; sys.stderr.buffer.write(b'Cannot read \xff\n'); sys.exit(17)",
    ]
    monkeypatch.setenv("PACT_SIMULACRUM_CMD", shlex.join(command))
    original = subprocess.run

    def run(argv, **kwargs):
        return original(command if name == "advocate" else argv, **kwargs)

    with patch("pact.review.shutil.which", return_value="/fake/advocate"), \
         patch("pact.review.subprocess.run", side_effect=run):
        report = run_reviews(
            tmp_path, output_dir=tmp_path, claim="Ready",
            advocate_provider="openai",
            run_advocate=name == "advocate", run_simulacrum=name == "simulacrum",
        )
    assert report["ok"] is False
    _check(report, name, "failed", 17, "Cannot read")
    assert _saved(tmp_path) == report


def test_ascii_terminal(tmp_path):
    lines = _isolated(tmp_path, r'''
from subprocess import CompletedProcess

def advocate(command, **kwargs):
    path = Path(command[command.index("--output") + 1])
    path.write_text('{"findings":[{"severity":"high","title":"caf\xe9"}]}', encoding="utf-8")
    return CompletedProcess(command, 0, "", "")

with patch("pact.review.shutil.which", return_value="advocate"), \
     patch("pact.review.subprocess.run", side_effect=advocate):
    report = run_reviews(folder, output_dir=folder, run_simulacrum=False)
    print(json.dumps(report))
    print(render_review_summary(report))
''')
    report = json.loads(lines[0])
    assert _saved(tmp_path) == report
    assert "café" in set(_strings(report))
    assert any(title in "\n".join(lines[1:]) for title in (r"caf\xe9", r"caf\u00e9"))


@pytest.mark.parametrize("name", ["advocate", "simulacrum"])
def test_optional_log_failure(tmp_path, name):
    lines = _isolated(tmp_path, r'''
from subprocess import CompletedProcess

def failed(command, **kwargs):
    if "--output" in command:
        path = Path(command[command.index("--output") + 1])
        path.write_text('{"findings":[]}', encoding="utf-8")
    return CompletedProcess(command, 17, "", "details\n" * 1024 + "Input failed\n")

with patch("pact.review.shutil.which", return_value="advocate"), \
     patch("pact.review.subprocess.run", side_effect=failed):
    print(json.dumps(run_reviews(folder, output_dir=folder, claim="Ready",
                                  run_advocate=sys.argv[3] == "advocate",
                                  run_simulacrum=sys.argv[3] == "simulacrum")))
''', 4096, name)
    report = json.loads(lines[0])
    assert report["ok"] is False
    _check(report, name, "failed", 17, "Input failed")
    assert _saved(tmp_path) == report


def test_publication_failure(tmp_path, reviewer, monkeypatch):
    destination = tmp_path / "review.json"
    destination.write_text('{"ok":false}', encoding="utf-8")

    def reject_publication(original):
        def replace(src, dst, *args, **kwargs):
            if Path(dst) == destination:
                raise OSError("Cannot replace review.json")
            return original(src, dst, *args, **kwargs)
        return replace

    for name in ("replace", "rename"):
        monkeypatch.setattr(os, name, reject_publication(getattr(os, name)))
    try:
        report = run_reviews(tmp_path, output_dir=tmp_path, claim="Ready")
    except OSError as exc:
        assert "review.json" in str(exc)
    else:
        assert report["ok"] is False
        summary = render_review_summary(report).lower()
        assert any(word in summary for word in ("publish", "sav", "writ", "persist"))
    assert _saved(tmp_path) == {"ok": False}


def test_positional_override_receives_claim(tmp_path, reviewer):
    report = run_reviews(tmp_path, output_dir=tmp_path, claim="Ready", run_advocate=False)
    assert report["ok"] is True
    assert report["simulacrum"]["command"] == ["/fake/sim", "--quiet", "Ready"]


def test_directory_retry_excludes_private_reports(tmp_path, reviewer):
    first = run_reviews(tmp_path, output_dir=tmp_path, claim="Ready")
    assert first["ok"] is True
    private = {Path(first[name]["artifact"]) for name in ("advocate", "simulacrum")}

    def scan(command, **kwargs):
        if command[0] == "/fake/advocate":
            inputs = {p for p in tmp_path.rglob("*") if p.suffix in {".md", ".json"}}
            assert private.isdisjoint(inputs)
        return reviewer.run(command, **kwargs)

    with patch.object(review.subprocess, "run", side_effect=scan):
        assert run_reviews(tmp_path, output_dir=tmp_path, claim="Ready")["ok"] is True
    assert all(path.is_file() for path in private)


def test_target_removed_during_retry(tmp_path, reviewer):
    target = tmp_path / "input.py"
    target.write_text("x = 1", encoding="utf-8")
    assert run_reviews(target, output_dir=tmp_path, run_simulacrum=False)["ok"] is True
    reviewer.pause = lambda advocate: target.unlink()
    reviewer.advocate = 17
    report = run_reviews(target, output_dir=tmp_path, run_simulacrum=False)
    assert report["ok"] is False
    _check(report, "advocate", "failed", 17, "Input failed")
    assert _saved(tmp_path) == report


def test_invalid_response_encoding(tmp_path, reviewer):
    reviewer.response = b"Checked\xff"
    report = run_reviews(tmp_path, output_dir=tmp_path, claim="Ready", run_advocate=False)
    assert report["ok"] is False
    result = _check(report, "simulacrum", "failed", 0, "UTF-8")
    assert not result["artifact"]
    assert _saved(tmp_path) == report


@pytest.mark.parametrize("data", [
    '{"persona_reports":[{"ok":false,"findings":[]}]}',
    '{"findings":[{"severity":"urgent","title":"Unexpected"}]}',
    '{"total_findings":1,"persona_reports":[{"findings":[]}]}',
    '{"persona_reports":[{"total_findings":1,"findings":[]}]}',
])
def test_contradictory_report(tmp_path, reviewer, data):
    reviewer.data = data
    report = run_reviews(tmp_path, output_dir=tmp_path, run_simulacrum=False)
    assert report["ok"] is False
    _check(report, "advocate", "failed", 0)
    assert _saved(tmp_path) == report


def test_undecodable_executable_path(tmp_path, reviewer, monkeypatch):
    executable = os.fsdecode(b"/fake/sim-\xff")
    monkeypatch.setenv("PACT_SIMULACRUM_CMD", executable)
    report = run_reviews(tmp_path, output_dir=tmp_path, claim="Ready", run_advocate=False)
    assert report["ok"] is True
    assert report["simulacrum"]["command"][0] == executable
    assert _saved(tmp_path) == report


def test_invalid_title_keeps_later_findings(tmp_path, reviewer):
    reviewer.data = json.dumps({"findings": [
        {"severity": "low", "title": "\ud800"},
        {"severity": "low", "title": "Later"},
    ]})
    report = run_reviews(tmp_path, output_dir=tmp_path, run_simulacrum=False)
    assert report["ok"] is False
    result = _check(report, "advocate", "failed", 0)
    assert result["finding_titles"] == ["Later"]
    assert _saved(tmp_path) == report


def test_timeout_retains_advocate_evidence(tmp_path, reviewer):
    def timeout(advocate):
        raise subprocess.TimeoutExpired("advocate", 600)

    reviewer.pause = timeout
    reviewer.data = '{"findings":[{"severity":"high","title":"Before timeout"}]}'
    report = run_reviews(tmp_path, output_dir=tmp_path, run_simulacrum=False)
    assert report["ok"] is False
    result = _check(report, "advocate", "failed", None, "timed out")
    assert result["finding_titles"] == ["Before timeout"]
    assert Path(result["artifact"]).read_text(encoding="utf-8") == reviewer.data
    assert _saved(tmp_path) == report
