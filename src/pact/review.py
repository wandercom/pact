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
from contextlib import suppress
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


def _run(
    command: list[str],
    *,
    cwd: Path,
    stderr_path: Path,
    timeout: int,
) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        command,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout,
        env=_tool_env(),
    )
    # Logging failures must not turn a completed process into a startup error.
    with suppress(OSError):
        stderr_path.write_text(completed.stderr, encoding="utf-8")
    return completed


def _failure_message(stderr: str) -> str:
    """Keep the last three nonempty lines from this process."""
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    return " ".join(lines[-3:])


def _publish_artifact(run_dir: Path, name: str, content: str, target: Path) -> None:
    """Keep the traditional output names as best-effort convenience copies."""
    destination = run_dir.parent / name
    if destination == target:
        return
    pending = run_dir / "c"
    try:
        pending.write_text(content, encoding="utf-8")
        pending.replace(destination)
    except OSError:
        # A conflicting directory must not obscure the reviewer's result.
        with suppress(OSError):
            pending.unlink(missing_ok=True)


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


def _report_integer(value: str) -> int:
    """Bound integer conversion even when the interpreter limit is disabled."""
    if len(value.lstrip("-")) > sys.int_info.default_max_str_digits:
        raise ValueError("oversized integer")
    return int(value)


def _invalid_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant: {value}")


def _advocate_report_error(content: str, titles: list[str]) -> str:
    """Validate the report and collect findings for the summary."""
    try:
        data = json.loads(
            content,
            parse_int=_report_integer,
            parse_constant=_invalid_constant,
        )
    except (ValueError, RecursionError) as exc:
        return f"advocate wrote an unreadable JSON report: {exc}"
    if not isinstance(data, dict):
        return "advocate JSON report must be an object"

    personas = data.get("persona_reports", [])
    if not isinstance(personas, list):
        return "advocate persona_reports must be a list"
    failed_personas = []
    blocking = []
    for report in [data, *personas]:
        if not isinstance(report, dict):
            return "advocate persona report must be an object"
        summary = str(report.get("summary", "")).strip()
        if report.get("error") or summary.lower().startswith("error:"):
            failed_personas.append(str(report.get("persona", "unknown")))

        findings = report.get("findings", [])
        if not isinstance(findings, list):
            return "advocate findings must be a list"
        for finding in findings:
            if not isinstance(finding, dict):
                return "advocate finding must be an object"
            title = str(finding.get("title", "untitled finding"))
            titles.append(title)
            severity = str(finding.get("severity", "")).strip().lower()
            if severity in {"critical", "high"}:
                blocking.append(title)
    if failed_personas:
        return (
            f"{len(failed_personas)} Advocate persona(s) failed: "
            + ", ".join(failed_personas)
        )
    if blocking:
        preview = ", ".join(blocking[:3])
        suffix = "..." if len(blocking) > 3 else ""
        return f"{len(blocking)} blocking Advocate finding(s): {preview}{suffix}"
    return ""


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
    review_dir.mkdir(parents=True, exist_ok=True)

    run_dir = Path(tempfile.mkdtemp(dir=review_dir, prefix=""))

    def private_path(name: str, short: str) -> Path:
        # On systems with a 1024-byte path limit, a one-byte name under
        # mkdtemp's eight-byte directory fits wherever review.json fits.
        path = run_dir / name
        return path if len(os.fsencode(path)) < 1024 else run_dir / short

    report: dict[str, Any] = {
        "schema_version": 1,
        "target": str(target_path),
        "claim": claim,
        "output_dir": str(review_dir),
        "advocate": _result(status="not_requested"),
        "simulacrum": _result(status="not_requested"),
        "ok": False,
    }
    requested_statuses: list[str] = []
    copies: dict[str, str] = {}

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
            artifact = private_path("advocate.json", "a")
            stdout = private_path("advocate.stdout.txt", "o")
            stderr = private_path("advocate.stderr.txt", "e")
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
            try:
                completed = _run(
                    command,
                    cwd=cwd,
                    stderr_path=stderr,
                    timeout=timeout,
                )
                with suppress(OSError):
                    stdout.write_text(completed.stdout, encoding="utf-8")
                titles: list[str] = []
                try:
                    content = artifact.read_text(encoding="utf-8")
                except FileNotFoundError:
                    artifact_error = (
                        "advocate exited successfully but did not write a JSON report"
                    )
                except (OSError, UnicodeError) as exc:
                    artifact_error = f"advocate wrote an unreadable JSON report: {exc}"
                else:
                    artifact_error = _advocate_report_error(content, titles)
                    copies["advocate.json"] = content
                passed = completed.returncode == 0 and not artifact_error
                report["advocate"] = _result(
                    status="passed" if passed else "failed",
                    command=command,
                    returncode=completed.returncode,
                    artifact=artifact,
                    stdout=stdout,
                    stderr=stderr,
                    message=(
                        _failure_message(completed.stderr)
                        if completed.returncode != 0 else artifact_error
                    ),
                )
                if titles:
                    report["advocate"]["finding_titles"] = titles
            except subprocess.TimeoutExpired:
                report["advocate"] = _result(
                    status="failed",
                    command=command,
                    artifact=artifact,
                    stdout=stdout,
                    stderr=stderr,
                    message=f"advocate timed out after {timeout}s",
                )
            except OSError as exc:
                report["advocate"] = _result(
                    status="failed",
                    command=command,
                    artifact=artifact,
                    stdout=stdout,
                    stderr=stderr,
                    message=f"advocate could not start: {exc}",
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
            artifact = private_path("simulacrum.md", "s")
            stderr = private_path("simulacrum.stderr.txt", "d")
            command = [*simulacrum, "--quiet", claim]
            try:
                completed = _run(
                    command,
                    cwd=cwd,
                    stderr_path=stderr,
                    timeout=timeout,
                )
                # Simulacrum stdout is the report itself, not a diagnostic log.
                artifact_error = ""
                try:
                    artifact.write_text(completed.stdout, encoding="utf-8")
                except OSError as exc:
                    artifact_error = f"Could not save Simulacrum report: {exc}"
                copies["simulacrum.md"] = completed.stdout
                passed = completed.returncode == 0 and not artifact_error
                report["simulacrum"] = _result(
                    status="completed" if passed else "failed",
                    command=command,
                    returncode=completed.returncode,
                    artifact=artifact,
                    stdout=artifact,
                    stderr=stderr,
                    message=(
                        _failure_message(completed.stderr)
                        if completed.returncode != 0 else artifact_error
                    ),
                )
            except subprocess.TimeoutExpired:
                report["simulacrum"] = _result(
                    status="failed",
                    command=command,
                    artifact=artifact,
                    stderr=stderr,
                    message=f"Simulacrum timed out after {timeout}s",
                )
            except OSError as exc:
                report["simulacrum"] = _result(
                    status="failed",
                    command=command,
                    artifact=artifact,
                    stderr=stderr,
                    message=f"Simulacrum could not start: {exc}",
                )
        requested_statuses.append(report["simulacrum"]["status"])

    report["ok"] = bool(requested_statuses) and all(
        status in {"passed", "completed"} for status in requested_statuses
    )
    for name, content in copies.items():
        _publish_artifact(run_dir, name, content, target_path)

    pending = run_dir / "r"
    pending.write_text(json.dumps(report, indent=2))
    pending.replace(review_dir / "review.json")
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
        suffix = f" - {message}" if message else ""
        lines.append(f"  {name.capitalize()}: {status}{suffix}")
        if result.get("artifact"):
            lines.append(f"    Artifact: {result['artifact']}")
        for title in result.get("finding_titles", []):
            lines.append(f"    - {title}")
    summary = "\n".join(lines)
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    return summary.encode(encoding, errors="backslashreplace").decode(encoding)
