"""Provider-neutral post-implementation review orchestration.

Pact owns the review workflow while Advocate and Simulacrum remain independent
tools. Reports are persisted so either Claude or Codex can process findings,
fix the work, and rerun the same gate.

This is a trusted local-operator tool: target paths, output paths, configured
commands, and installed reviewer executables are chosen by the operator. Pact
does not pass these values through a shell.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4


def find_simulacrum_command() -> list[str]:
    """Return the explicit override or Pact's packaged Simulacrum runtime."""
    configured = os.environ.get("PACT_SIMULACRUM_CMD", "").strip()
    if configured:
        return shlex.split(configured)
    return [sys.executable, "-m", "pact.vendor.simulacrum"]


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
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("duplicate JSON key")
    return data


def _invalid_constant(value: str) -> None:
    raise ValueError(f"invalid JSON number: {value}")


def _valid_text(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _advocate_findings(text: str, titles: list[str]) -> tuple[str, str]:
    """Collect all titles and return the diagnostic and optional title preview."""
    data = json.loads(
        text, object_pairs_hook=_unique_object, parse_constant=_invalid_constant,
    )
    if not isinstance(data, dict):
        return "advocate JSON report must be an object", ""
    errors = []
    personas = data.get("persona_reports", [])
    if not isinstance(personas, list):
        errors.append("Invalid Advocate persona_reports list")
        personas = []
    if "persona_reports" not in data and "findings" not in data:
        return "Missing Advocate findings or persona_reports", ""

    blocking = []
    count = 0
    for report in [data, *personas]:
        if not isinstance(report, dict):
            errors.append("Invalid Advocate persona report")
            continue
        persona = report.get("persona", "unknown")
        if not _valid_text(persona):
            errors.append("Invalid Advocate persona name")
            persona = "unknown"
        if report.get("ok", True) is not True:
            errors.append(f"Advocate reported unsuccessful review: {persona}")
        summary = report.get("summary", "")
        if not _valid_text(summary):
            errors.append("Invalid Advocate summary")
            summary = ""
        error = report.get("error")
        has_error = error is not None and error is not False and error != ""
        if has_error or summary.strip().lower().partition(":")[0].strip() == "error":
            errors.append(f"Advocate review failed: {persona}")
        findings = report.get("findings", [])
        if not isinstance(findings, list) or (
            report is not data and "findings" not in report
        ):
            errors.append("Invalid or missing Advocate findings list")
            continue
        count += len(findings)
        if report is not data and "total_findings" in report:
            total = report["total_findings"]
            if type(total) is not int or total != len(findings):
                errors.append("Invalid Advocate persona total_findings")
        for finding in findings:
            if not isinstance(finding, dict):
                errors.append("Invalid Advocate finding")
                continue
            title = finding.get("title")
            severity = finding.get("severity")
            if not _valid_text(title) or not title.strip():
                errors.append("Invalid Advocate finding title")
                continue
            titles.append(title)
            severity = severity.strip().lower() if isinstance(severity, str) else ""
            if severity not in {"critical", "high", "medium", "low", "info"}:
                errors.append("Invalid Advocate finding severity")
            elif severity in {"critical", "high"}:
                blocking.append(title)
    total = data.get("total_findings", count)
    if type(total) is not int or total != count:
        errors.append("Invalid Advocate total_findings")
    preview = ""
    if blocking:
        errors.append(f"{len(blocking)} blocking Advocate finding(s)")
        preview = ": " + ", ".join(blocking[:3])
        if len(blocking) > 3:
            preview += "..."
    return "; ".join(dict.fromkeys(errors)), preview


def _save(path: Path, text: str) -> None:
    if path.write_text(text, encoding="utf-8", newline="") != len(text):
        raise OSError("incomplete write")


def _save_report(path: Path, report: dict[str, Any]) -> None:
    def serialize() -> str:
        text = json.dumps(report, ensure_ascii=False, separators=(",", ":"))
        # Escape surrogate bytes from POSIX paths while keeping Unicode compact.
        return text.encode("utf-8", "backslashreplace").decode("utf-8")

    advocate = report["advocate"]
    preview = advocate.pop("_preview", "")
    if preview:
        message = advocate["message"]
        advocate["message"] += preview
        try:
            _save(path, serialize())
            return
        except OSError:
            # Retry the private write without duplicating finding_titles.
            advocate["message"] = message
    _save(path, serialize())


def _replace(path: Path, destination: Path, target: Path) -> None:
    """Replace only after the entire UTF-8 file has been closed successfully."""
    try:
        collision = destination.samefile(target)
    except FileNotFoundError:
        collision = False
    if destination == target or collision:
        raise OSError("refusing to overwrite the review target")
    path.replace(destination)


def _copy_public(private: Path, name: str, target: Path, text: str) -> None:
    """Legacy names are best-effort snapshots, never inputs to a review."""
    try:
        _save(private / "copy", text)
        _replace(private / "copy", private.parent / name, target)
    except OSError:
        pass


def _collect_advocate(
    private: Path, target: Path, result: dict[str, Any],
) -> tuple[str, str]:
    # Extensionless private reports stay out of Advocate's directory scan.
    artifact = private / "a"
    titles: list[str] = []
    result["finding_titles"] = titles
    try:
        raw = artifact.read_bytes()
        result["artifact"] = str(artifact)
        text = raw.decode("utf-8")
        _copy_public(private, "advocate.json", target, text)
        return _advocate_findings(text, titles)
    except FileNotFoundError:
        error = "Missing report: advocate did not write a JSON report"
    except (OSError, ValueError, RecursionError, OverflowError) as exc:
        error = f"advocate wrote an unreadable JSON report: {exc}"
    return error, ""


def _run(
    name: str,
    command: list[str],
    target: Path,
    private: Path,
    timeout: int,
) -> dict[str, Any]:
    cwd = target if target.is_dir() else target.parent
    try:
        completed = subprocess.run(
            command,
            cwd=str(cwd),
            capture_output=True,
            timeout=timeout,
            env=_tool_env(),
        )
    except subprocess.TimeoutExpired:
        result = _result(
            status="failed",
            command=command,
            message=f"{name} timed out after {timeout}s",
        )
        if name == "advocate":
            _collect_advocate(private, target, result)
        return result
    except (OSError, ValueError) as exc:
        return _result(
            status="failed", command=command, message=f"{name} could not start: {exc}",
        )

    code = completed.returncode
    stdout = completed.stdout
    stderr = completed.stderr
    invalid_response = False
    if isinstance(stdout, bytes):
        try:
            errors = "strict" if name == "simulacrum" else "replace"
            stdout = stdout.decode("utf-8", errors=errors)
        except UnicodeDecodeError:
            invalid_response = True
            stdout = ""
    if isinstance(stderr, bytes):
        stderr = stderr.decode("utf-8", errors="replace")
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    message = " ".join(lines[-3:]) if code else ""
    result = _result(status="failed", command=command, returncode=code)
    if name == "advocate":
        error, preview = _collect_advocate(private, target, result)
        if not message:
            message = error
            result["_preview"] = preview
        if not code and not error:
            result["status"] = "passed"
    else:
        if invalid_response:
            message = (message + " Invalid UTF-8 in Simulacrum response").strip()
        elif not stdout.strip():
            message = message or "Missing Simulacrum response: empty output"
        elif not code:
            result["status"] = "completed"

    for stream, text in (("stdout", stdout), ("stderr", stderr)):
        response = name == "simulacrum" and stream == "stdout"
        if response and not text.strip():
            continue
        path = private / ("s" if response else f"{name[0]}.{stream}")
        try:
            _save(path, text)
        except (OSError, UnicodeError) as exc:
            if response:
                result["status"] = "failed"
                message = (message + " " if message else "") + (
                    f"Could not save Simulacrum report: {exc}"
                )
            continue
        result[stream] = str(path)
        if response:
            result["artifact"] = str(path)
        public = "simulacrum.md" if response else f"{name}.{stream}.txt"
        _copy_public(private, public, target, text)

    result["message"] = message or (f"{name} exited with code {code}" if code else "")
    return result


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
    if not target_path.exists():
        raise FileNotFoundError(f"Review target does not exist: {target_path}")

    cwd = target_path if target_path.is_dir() else target_path.parent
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
    try:
        review_dir.mkdir(parents=True, exist_ok=True)
        private = Path(tempfile.mkdtemp(prefix="", dir=review_dir))
    except OSError as exc:
        message = f"Could not prepare output for review.json: {exc}"
        report["message"] = message
        if run_advocate:
            report["advocate"] = _result(status="failed", message=message)
        if run_simulacrum:
            report["simulacrum"] = _result(status="failed", message=message)
        return report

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
            artifact = private / "a"
            command = [
                advocate,
                "review",
                str(target_path),
                "--output",
                str(artifact),
                "--no-color",
            ]
            provider = select_advocate_provider(advocate_provider)
            if provider:
                command.extend(["--provider", provider])
            report["advocate"] = _run(
                "advocate", command, target_path, private, timeout,
            )
        requested_statuses.append(report["advocate"]["status"])

    if run_simulacrum:
        simulacrum = find_simulacrum_command()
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
            if claim.startswith("-"):
                command.append("--")
            command.append(claim)
            report["simulacrum"] = _run(
                "simulacrum", command, target_path, private, timeout,
            )
        requested_statuses.append(report["simulacrum"]["status"])

    report["ok"] = bool(requested_statuses) and all(
        status in {"passed", "completed"} for status in requested_statuses
    )
    if not requested_statuses:
        report["message"] = "No reviewers requested"
    try:
        _save_report(private / "r", report)
        _replace(private / "r", review_dir / "review.json", target_path)
    except (OSError, ValueError) as exc:
        report["ok"] = False
        report["message"] = f"Could not publish review.json: {exc}"
    return report


def render_review_summary(report: dict[str, Any]) -> str:
    """Render a concise human-readable review summary."""
    lines = [
        f"Review tools: {'completed' if report.get('ok') else 'needs attention'}",
        f"  Target: {report.get('target', '')}",
        f"  Reports: {report.get('output_dir', '')}",
    ]
    for name in ("advocate", "simulacrum"):
        result = report.get(name, {})
        status = result.get("status", "unknown")
        message = result.get("message", "")
        code = result.get("returncode")
        suffix = f" (exit {code})" if code is not None else ""
        if message:
            suffix += f" - {message}"
        lines.append(f"  {name.capitalize()}: {status}{suffix}")
        for title in result.get("finding_titles", []):
            lines.append(f"    Finding: {title}")
        for key in ("artifact", "stdout", "stderr"):
            if result.get(key):
                lines.append(f"    {key}: {result[key]}")
    if report.get("message"):
        lines.append(f"  {report['message']}")
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    return "\n".join(lines).encode(encoding, "backslashreplace").decode(encoding)
