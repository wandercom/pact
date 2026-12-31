"""Provider-neutral post-implementation review orchestration.

Pact owns the review workflow while Advocate and Simulacrum remain independent
tools. Reports are persisted so either Claude or Codex can process findings,
fix the work, and rerun the same gate.

This is a trusted local-operator tool: target paths, output paths, configured
commands, and installed reviewer executables are chosen by the operator. Pact
does not pass these values through a shell.
"""

from __future__ import annotations

import codecs
import errno
import fcntl
import json
import os
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
from contextlib import ExitStack, contextmanager, suppress
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4


_SIMULACRUM_MODULE = "pact.vendor.simulacrum"
_PUBLIC_NAMES = {
    "advocate.json": "a",
    "advocate.stdout.txt": "o",
    "advocate.stderr.txt": "e",
    "simulacrum.md": "s",
    "simulacrum.stderr.txt": "d",
    "review.json": "r",
}


def find_simulacrum_command() -> list[str]:
    """Return the explicit override or Pact's packaged Simulacrum runtime."""
    configured = os.environ.get("PACT_SIMULACRUM_CMD", "").strip()
    if configured:
        return shlex.split(configured)
    return [sys.executable, "-m", _SIMULACRUM_MODULE]


def _result(
    *,
    status: str,
    command: list[str] | None = None,
    returncode: int | None = None,
    artifact: Path | None = None,
    stdout: Path | None = None,
    stderr: Path | None = None,
    message: str = "",
) -> dict[str, Any]:
    return {
        "status": status,
        "command": command or [],
        "returncode": returncode,
        "artifact": str(artifact) if artifact else "",
        "stdout": str(stdout) if stdout else "",
        "stderr": str(stderr) if stderr else "",
        "message": message,
    }


@contextmanager
def _directory_lock(directory: Path, mode: int):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, mode)
        yield
    finally:
        os.close(fd)


def _protect_target(stack: ExitStack, path: Path, info: os.stat_result) -> None:
    """Register an input that another process could mistake for a public copy."""
    name = path.name.lower()
    if name not in _PUBLIC_NAMES or not stat.S_ISREG(info.st_mode):
        return
    try:
        # Only registration excludes publishers. Multiple reviews of the
        # same input can run together, each holding its own marker.
        with _directory_lock(path.parent, fcntl.LOCK_EX):
            if name != path.name and not os.path.samestat(path.with_name(name).lstat(), info):
                return
            marker = stack.enter_context(
                tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{_PUBLIC_NAMES[name]}-")
            )
            fcntl.flock(marker, fcntl.LOCK_EX)
    except OSError as exc:
        # No replacement is possible in a read-only input directory.
        if exc.errno not in {errno.ENOENT, errno.EROFS, errno.EACCES}:
            raise


def _check_readers(path: Path) -> None:
    """Ignore abandoned markers after a process exits without cleanup."""
    key = _PUBLIC_NAMES[path.name]
    for marker in path.parent.glob(f".{key}-????????"):
        try:
            info = marker.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_size or info.st_nlink != 1:
                continue
            fd = os.open(marker, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            continue
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise OSError(f"active review target: {path}") from exc
        finally:
            os.close(fd)


class _ReviewFiles:
    """Keep each run's evidence independent of the public convenience copies."""

    def __init__(self, directory: Path, target: Path, target_info: os.stat_result) -> None:
        self.directory = directory
        self.target = target
        self.target_info = target_info
        directory.mkdir(parents=True, exist_ok=True)
        # An eight-character directory plus a two-character filename fits
        # wherever /review.json fits. Use a/s for reports and o/e for streams.
        self.private = Path(tempfile.mkdtemp(dir=directory, prefix=""))

    def write(self, path: Path, data: bytes) -> None:
        """Only expose a complete file, even on a short write or close error."""
        # Stage beside review.json, even for nested paths near the path limit.
        with tempfile.NamedTemporaryFile(
            dir=self.directory,
            prefix=".",
            delete_on_close=False,
        ) as pending:
            written = pending.write(data)
            pending.close()
            staged = Path(pending.name)
            if written != len(data) or staged.stat().st_size != len(data):
                raise OSError(f"incomplete write to {path}")
            # The input can be renamed while the reviewer runs. Protect both
            # its original name and its identity without reopening that name.
            if path == self.target:
                raise OSError(f"unsafe to replace {path}")
            with suppress(FileNotFoundError):
                current = path.lstat()
                if not stat.S_ISREG(current.st_mode) or os.path.samestat(current, self.target_info):
                    raise OSError(f"unsafe to replace {path}")
            if path.parent == self.directory:
                with _directory_lock(self.directory, fcntl.LOCK_SH):
                    _check_readers(path)
                    staged.replace(path)
            else:
                staged.replace(path)

    def copy(self, name: str, data: bytes) -> None:
        with suppress(OSError):
            self.write(self.directory / name, data)

    def log(self, filename: str, public_name: str, text: str) -> Path | None:
        path = self.private / filename
        data = text.encode("utf-8", errors="replace")
        try:
            self.write(path, data)
        except OSError:
            return None
        self.copy(public_name, data)
        return path


def _text(output: bytes | str | None, *, errors: str = "replace") -> str:
    if isinstance(output, bytes):
        return output.decode("utf-8", errors=errors)
    return output or ""


def _failure_message(stderr: str) -> str:
    """Keep the last three diagnostic lines independently of log persistence."""
    lines = [line.strip() for line in stderr.splitlines()]
    lines = [line for line in lines if line]
    return " ".join(lines[-3:])


def _tool_env() -> dict[str, str]:
    """Build per-process credentials without mutating the caller's exports."""
    env = dict(os.environ)
    fallbacks = {
        "ANTHROPIC_API_KEY": (
            "PACT_REVIEW_ANTHROPIC_API_KEY",
        ),
        "OPENAI_API_KEY": (
            "PACT_REVIEW_OPENAI_API_KEY",
        ),
    }
    for primary, candidates in fallbacks.items():
        if env.get(primary):
            continue
        for candidate in candidates:
            if env.get(candidate):
                env[primary] = env[candidate]
                break
    return env


def select_advocate_provider(explicit: str = "") -> str:
    """Select Advocate's provider from explicit config or standard credentials."""
    provider = explicit or os.environ.get("PACT_ADVOCATE_PROVIDER", "")
    if provider:
        if provider not in {"anthropic", "openai", "gemini"}:
            raise ValueError(f"Unsupported Advocate provider: {provider}")
        return provider

    env = _tool_env()
    if env.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    if env.get("OPENAI_API_KEY"):
        return "openai"
    if env.get("GEMINI_API_KEY") or env.get("GOOGLE_API_KEY"):
        return "gemini"
    return ""


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON field")
        # JSON escapes can introduce unpaired surrogates after decoding.
        key.encode("utf-8")
        if isinstance(value, str):
            value.encode("utf-8")
        obj[key] = value
    return obj


def _reject_constant(token: str) -> None:
    raise ValueError(f"{token} is not a JSON number")


def _error_summary(summary: str) -> bool:
    """Recognize an Error heading or label without rejecting ordinary prose."""
    lines = summary.lstrip().splitlines()
    if not lines:
        return False
    label = lines[0].partition(":")[0]
    return label.rstrip().lower() == "error"


def _advocate_report(raw: bytes) -> tuple[list[str], str]:
    """Collect every title, including findings alongside a reviewer error."""
    try:
        data = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (ValueError, RecursionError, OverflowError) as exc:
        return [], f"advocate wrote an unreadable JSON report: {exc}"
    if not isinstance(data, dict):
        return [], "advocate JSON report must be an object"

    titles: list[str] = []
    blocking: list[str] = []
    failures: list[str] = []
    problems: list[str] = []
    personas = data.get("persona_reports", [])
    if not isinstance(personas, list):
        problems.append("persona_reports must be a list")
        personas = []

    for index, section in enumerate([data, *personas]):
        label = f"persona_reports[{index - 1}]" if index else "report"
        if not isinstance(section, dict):
            problems.append(f"{label} must be an object")
            continue
        if index and "persona_reports" in section:
            problems.append(f"{label} cannot contain nested persona_reports")
        persona = section.get("persona", "")
        summary = section.get("summary", "")
        error = section.get("error")
        ok = section.get("ok", True)
        if not isinstance(persona, str) or not isinstance(summary, str):
            problems.append(f"{label} persona and summary must be strings")
        elif error or ok is False or _error_summary(summary):
            failures.append(persona.strip() or label)
        elif not isinstance(ok, bool):
            problems.append(f"{label} ok must be a boolean")
        elif error is not None and not isinstance(error, (str, bool)):
            problems.append(f"{label} has an invalid error field")

        if not index and "persona_reports" in data and "findings" not in data:
            continue
        findings = section.get("findings")
        if not isinstance(findings, list):
            problems.append(f"{label} findings must be a list")
            continue
        for number, finding in enumerate(findings):
            field = f"{label} findings[{number}]"
            if not isinstance(finding, dict):
                problems.append(f"{field} must be an object")
                continue
            title = finding.get("title")
            if not isinstance(title, str) or not title.strip():
                problems.append(f"{field} needs a nonempty title")
                title = "untitled finding"
            titles.append(title)
            raw_severity = finding.get("severity")
            severity = raw_severity.strip().lower() if isinstance(raw_severity, str) else ""
            if not severity:
                problems.append(f"{field} needs a nonempty severity")
            elif severity in {"critical", "high"}:
                blocking.append(title)
            elif severity not in {"medium", "low", "info"}:
                problems.append(f"{field} has an unknown severity")

    if failures:
        return titles, "Advocate reported an error in " + ", ".join(failures)
    if problems:
        return titles, f"Invalid Advocate JSON report: {problems[0]}"
    if blocking:
        preview = ", ".join(blocking[:3])
        suffix = "..." if len(blocking) > 3 else ""
        count = len(blocking)
        return titles, f"{count} blocking Advocate finding(s): {preview}{suffix}"
    return titles, ""


def _run(
    tool: str,
    command: list[str],
    *,
    cwd: Path,
    files: _ReviewFiles,
    artifact: Path,
    timeout: int,
) -> dict[str, Any]:
    try:
        env = _tool_env()
        if tool == "Simulacrum":
            # An override can forward its positional arguments to the packaged
            # parser. Let that parser handle the literal without shifting argv.
            env["_PACT_SIMULACRUM_REVIEW"] = "1"
        completed = subprocess.run(
            command,
            cwd=str(cwd),
            capture_output=True,
            timeout=timeout,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return _result(
            status="failed",
            command=command,
            message=f"{tool} timed out after {timeout}s",
        )
    except (OSError, ValueError, OverflowError) as exc:
        return _result(
            status="failed",
            command=command,
            message=f"{tool} could not start: {exc}",
        )

    code = completed.returncode
    stderr = _text(completed.stderr)
    diagnostic = _failure_message(stderr)
    saved = None
    titles: list[str] = []
    error = ""
    if tool == "advocate":
        success = "passed"
        try:
            info = artifact.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise OSError("expected a private regular file")
            raw = artifact.read_bytes()
        except FileNotFoundError:
            error = "advocate did not write a JSON report"
        except OSError as exc:
            error = f"advocate wrote an unreadable JSON report: {exc}"
        else:
            saved = artifact
            titles, error = _advocate_report(raw)
            files.copy("advocate.json", raw)
        stdout = files.log("ao", "advocate.stdout.txt", _text(completed.stdout))
        stderr_path = files.log("ae", "advocate.stderr.txt", stderr)
    else:
        success = "completed"
        try:
            response = _text(completed.stdout, errors="strict")
            if not response.strip():
                error = "Simulacrum returned an empty response"
            else:
                data = response.encode("utf-8")
                files.write(artifact, data)
                saved = artifact
                files.copy("simulacrum.md", data)
        except UnicodeError as exc:
            error = f"Simulacrum returned an invalid UTF-8 response: {exc}"
        except OSError as exc:
            error = f"Could not save Simulacrum report: {exc}"
        stdout = saved
        stderr_path = files.log("se", "simulacrum.stderr.txt", stderr)

    message = error
    if code != 0:
        message = diagnostic or error or f"{tool} exited with code {code}"
    result = _result(
        status=success if code == 0 and not error else "failed",
        command=command,
        returncode=code,
        artifact=saved,
        stdout=stdout,
        stderr=stderr_path,
        message=message,
    )
    if tool == "advocate":
        result["finding_titles"] = titles
    return result


def _review_json(report: dict[str, Any], *, ensure_ascii: bool = False) -> bytes:
    """Keep the entire report compact, escaping any undecodable path bytes."""
    text = json.dumps(report, ensure_ascii=ensure_ascii, separators=(",", ":"))
    return text.encode("utf-8", errors="backslashreplace")


def run_reviews(
    target: str | Path,
    *,
    claim: str = "",
    output_dir: str | Path | None = None,
    run_advocate: bool = True,
    run_simulacrum: bool = True,
    advocate_provider: str = "",
    timeout: int = 600,
) -> dict[str, Any]:
    """Run requested review tools and persist a machine-readable report."""
    if timeout <= 0:
        raise ValueError("Review timeout must be greater than zero")

    target_path = Path(target).expanduser().resolve()
    try:
        target_info = target_path.stat()
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise FileNotFoundError(f"Review target does not exist: {target_path}") from exc

    cwd = target_path if stat.S_ISDIR(target_info.st_mode) else target_path.parent
    if output_dir:
        review_dir = Path(output_dir).expanduser().resolve()
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        stamp = f"{stamp}-{uuid4().hex[:8]}"
        review_dir = cwd / ".pact" / "reviews" / stamp

    report: dict[str, Any] = {
        "schema_version": 1,
        "target": str(target_path),
        "claim": claim,
        "output_dir": str(review_dir),
        "advocate": _result(status="not_requested"),
        "simulacrum": _result(status="not_requested"),
        "ok": False,
    }
    with ExitStack() as stack:
        try:
            _protect_target(stack, target_path, target_info)
            files = _ReviewFiles(review_dir, target_path, target_info)
        except OSError as exc:
            report["error"] = f"Could not prepare review files in {review_dir}: {exc}"
            for name, requested in (
                ("advocate", run_advocate),
                ("simulacrum", run_simulacrum),
            ):
                if requested:
                    report[name] = _result(status="failed", message=report["error"])
            return report

        return _collect_reviews(
            files, report, cwd, run_advocate, run_simulacrum, advocate_provider, timeout,
        )


def _collect_reviews(
    files: _ReviewFiles,
    report: dict[str, Any],
    cwd: Path,
    run_advocate: bool,
    run_simulacrum: bool,
    advocate_provider: str,
    timeout: int,
) -> dict[str, Any]:
    target_path = files.target
    review_dir = files.directory
    claim = report["claim"]
    requested_statuses: list[str] = []

    if run_advocate:
        advocate = shutil.which("advocate")
        if not advocate:
            report["advocate"] = _result(
                status="unavailable",
                message=(
                    "advocate executable not found on PATH; install Advocate "
                    "or rerun with --sim-only"
                ),
            )
        else:
            artifact = files.private / "a"
            command = [
                advocate,
                "review",
                str(target_path),
                "--output",
                str(artifact),
                "--no-color",
            ]
            try:
                provider = select_advocate_provider(advocate_provider)
            except ValueError as exc:
                report["advocate"] = _result(
                    status="failed",
                    message=f"{exc}. Check --provider or PACT_ADVOCATE_PROVIDER.",
                )
            else:
                if provider:
                    command.extend(["--provider", provider])
                report["advocate"] = _run(
                    "advocate",
                    command,
                    cwd=cwd,
                    files=files,
                    artifact=artifact,
                    timeout=timeout,
                )
        requested_statuses.append(report["advocate"]["status"])

    if run_simulacrum:
        try:
            simulacrum = find_simulacrum_command()
        except ValueError as exc:
            report["simulacrum"] = _result(
                status="failed",
                message=f"Invalid quoting in PACT_SIMULACRUM_CMD: {exc}",
            )
        else:
            if not claim.strip():
                report["simulacrum"] = _result(
                    status="failed",
                    message="--claim is required when running Simulacrum",
                )
            elif not simulacrum:
                report["simulacrum"] = _result(
                    status="unavailable",
                    message=(
                        "Pact's packaged Simulacrum runtime is unavailable; "
                        "reinstall Pact or set PACT_SIMULACRUM_CMD"
                    ),
                )
            else:
                command = [*simulacrum, "--quiet"]
                if (
                    claim.startswith("-")
                    and simulacrum == [sys.executable, "-m", _SIMULACRUM_MODULE]
                ):
                    command.append("--")
                command.append(claim)
                report["simulacrum"] = _run(
                    "Simulacrum",
                    command,
                    cwd=cwd,
                    files=files,
                    artifact=files.private / "s",
                    timeout=timeout,
                )
        requested_statuses.append(report["simulacrum"]["status"])

    report["ok"] = bool(requested_statuses) and all(
        status in {"passed", "completed"} for status in requested_statuses
    )
    try:
        files.write(review_dir / "review.json", _review_json(report))
    except (OSError, ValueError) as exc:
        report["ok"] = False
        report["error"] = f"Could not publish review.json: {exc}"
    return report


def render_review_json(report: dict[str, Any]) -> str:
    """Use the saved representation on UTF-8 streams and valid JSON escapes elsewhere."""
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    ensure_ascii = codecs.lookup(encoding).name != "utf-8"
    return _review_json(report, ensure_ascii=ensure_ascii).decode("utf-8")


def render_review_summary(report: dict[str, Any]) -> str:
    """Render a concise human-readable review summary."""
    lines = [
        f"Review tools: {'completed' if report.get('ok') else 'needs attention'}",
        f"  Target: {report.get('target', '')}",
        f"  Reports: {report.get('output_dir', '')}",
    ]
    if report.get("error"):
        lines.append(f"  Error: {report['error']}")
    for name in ("advocate", "simulacrum"):
        result = report.get(name, {})
        status = result.get("status", "unknown")
        message = result.get("message", "")
        code = result.get("returncode")
        exit_info = f" (exit {code})" if code is not None else ""
        suffix = f" - {message}" if message else ""
        lines.append(f"  {name.capitalize()}: {status}{exit_info}{suffix}")
        for title in result.get("finding_titles", []):
            lines.append(f"    Finding: {title}")
        for field in ("artifact", "stdout", "stderr"):
            path = result.get(field)
            if path and (field != "stdout" or path != result.get("artifact")):
                lines.append(f"    {field.capitalize()}: {path}")
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    return "\n".join(lines).encode(encoding, errors="backslashreplace").decode(encoding)
