"""Claude Code CLI backend — uses `claude` with tool access.

Reused from swarm with import path adaptation.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from pact.backends.agent_runtime import (
    AgentRuntimeSpec,
    build_claude_implement_command,
    wrap_worker_prompt,
)
from pact.budget import BudgetExceeded, BudgetTracker

T = TypeVar("T", bound=BaseModel)

logger = logging.getLogger(__name__)


async def _drain_prompt(stdin: asyncio.StreamWriter, deadline: float | None) -> None:
    """Wait for the last buffered byte, even if a helper inherited the pipe."""
    # A normal drain() can return with data below the high-water mark.
    stdin.transport.set_write_buffer_limits(high=0)
    try:
        async with asyncio.timeout_at(deadline) as limit:
            try:
                await stdin.drain()
            except asyncio.CancelledError:
                # asyncio.run cancels outstanding tasks before closing the loop.
                if not limit.expired():
                    await stdin.drain()
                raise
    except (asyncio.TimeoutError, BrokenPipeError, ConnectionResetError):
        # Stop waiting, but let queued writes finish if the loop stays alive.
        pass


class ClaudeCodeBackend:
    """Backend using the claude CLI with optional tool access."""

    def __init__(
        self,
        budget: BudgetTracker,
        model: str = "claude-opus-4-6",
        repo_path: Path | None = None,
        timeout: int = 300,
        max_retries: int = 2,
        session_id: str = "",
    ) -> None:
        self._model = model
        self._budget = budget
        self._repo_path = Path(repo_path) if repo_path else None
        self._timeout = timeout  # seconds per CLI invocation
        self._max_retries = max_retries
        self._session_id = session_id
        self._pending_prompts: set[asyncio.Task[None]] = set()

    def set_model(self, model: str) -> None:
        self._model = model

    def set_repo_path(self, path: Path) -> None:
        self._repo_path = path

    async def assess(
        self,
        schema: type[T],
        prompt: str,
        system: str,
        max_tokens: int = 32768,
    ) -> tuple[T, int, int]:
        last_err: Exception | None = None
        for attempt in range(self._max_retries):
            try:
                return await self._assess_once(schema, prompt, system, max_tokens)
            except RuntimeError as exc:
                last_err = exc
                if "timed out" in str(exc) and attempt < self._max_retries - 1:
                    logger.warning(
                        "Attempt %d/%d timed out, retrying...",
                        attempt + 1, self._max_retries,
                    )
                    continue
                raise
        raise last_err  # type: ignore[misc]

    async def _assess_once(
        self,
        schema: type[T],
        prompt: str,
        system: str,
        max_tokens: int = 32768,
    ) -> tuple[T, int, int]:
        schema_json = json.dumps(schema.model_json_schema(), indent=2)

        full_prompt = (
            f"{system}\n\n"
            f"You MUST respond with a JSON object matching this schema:\n"
            f"```json\n{schema_json}\n```\n\n"
        )

        if self._repo_path and self._repo_path.exists():
            full_prompt += (
                f"You have access to the codebase at: {self._repo_path}\n"
                f"Use your tools to explore before responding.\n\n"
            )

        full_prompt += (
            f"Task:\n{prompt}\n\n"
            f"Respond ONLY with the JSON object matching the schema above."
        )

        cmd = ["claude", "-p", "--output-format", "json"]
        cmd.extend(["--model", self._model])

        if self._repo_path and self._repo_path.exists():
            cmd.extend(["--allowedTools", "Read,Glob,Grep,Bash"])

        spec = AgentRuntimeSpec(
            provider="claude",
            model=self._model,
            working_dir=self._repo_path or Path.cwd(),
            session_id=self._session_id,
        )

        # Preserve undecodable filename bytes just as passing the prompt in argv did.
        prompt_bytes = full_prompt.encode("utf-8", errors="surrogateescape")
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(self._repo_path) if self._repo_path else None,
            env=spec.env(),
        )

        try:
            stdout, stderr = await self._communicate_prompt(proc, prompt_bytes)
        except asyncio.TimeoutError:
            logger.warning(
                "claude CLI timed out after %ds (pid=%s), killing",
                self._timeout, proc.pid,
            )
            proc.kill()
            # A helper can inherit stdin and keep wait() blocked while
            # the transport tries to flush the rest of the prompt.
            if proc.stdin is not None and proc.stdin.transport.get_write_buffer_size():
                proc.stdin.transport.abort()
            await proc.wait()
            raise RuntimeError(
                f"claude CLI timed out after {self._timeout}s"
            )

        if proc.returncode != 0:
            raise RuntimeError(
                f"claude CLI failed (exit {proc.returncode}): {stderr.decode()[:500]}"
            )

        raw = stdout.decode()

        try:
            cli_response = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Failed to parse claude CLI output: {exc}") from exc

        result_text = cli_response.get("result", raw)
        if isinstance(result_text, str):
            data = self._extract_json(result_text)
        elif isinstance(result_text, dict):
            data = result_text
        else:
            raise RuntimeError(f"Unexpected result type: {type(result_text)}")

        in_tok = cli_response.get("input_tokens", 0)
        out_tok = cli_response.get("output_tokens", 0)

        if not self._budget.record_tokens_validated(
            in_tok, out_tok,
            prompt_text=full_prompt if in_tok == 0 else "",
            response_text=raw if out_tok == 0 else "",
        ):
            raise BudgetExceeded(f"Budget exceeded after {in_tok}+{out_tok} tokens")

        return schema.model_validate(data), in_tok, out_tok

    async def _communicate_prompt(
        self, proc: asyncio.subprocess.Process, prompt: bytes,
    ) -> tuple[bytes, bytes]:
        loop = asyncio.get_running_loop()
        started = loop.time()
        exchange = asyncio.create_task(asyncio.wait_for(
            proc.communicate(input=prompt), timeout=self._timeout,
        ))
        try:
            return await asyncio.shield(exchange)
        except asyncio.CancelledError:
            # Let communicate()'s scheduled stdin write run once, even if the
            # caller cancels at launch. A second cancellation must not cut in
            # ahead of that write or leave the reader waiting for EOF.
            shutting_down = exchange.cancelling() > 0
            loop.call_soon(exchange.cancel)
            finished = asyncio.gather(exchange, return_exceptions=True)
            while not finished.done():
                try:
                    await asyncio.shield(finished)
                except asyncio.CancelledError:
                    continue

            stdin = proc.stdin
            if stdin is None:
                raise
            stdin.close()
            if not stdin.transport.get_write_buffer_size():
                raise

            deadline = started + self._timeout if self._timeout is not None else None
            drain = _drain_prompt(stdin, deadline)
            if shutting_down:
                # asyncio.run is already cancelling all tasks, including exchange.
                await drain
            else:
                # The caller may need to resume before the child can read.
                task = asyncio.create_task(drain)
                self._pending_prompts.add(task)
                task.add_done_callback(self._pending_prompts.discard)
            raise

    @staticmethod
    def _extract_json(text: str) -> dict:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        json_match = re.search(r'```(?:json)?\s*\n({.*?})\s*\n```', text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass

        brace_start = text.find('{')
        if brace_start >= 0:
            depth = 0
            for i in range(brace_start, len(text)):
                if text[i] == '{':
                    depth += 1
                elif text[i] == '}':
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(text[brace_start:i + 1])
                        except json.JSONDecodeError:
                            break

        raise RuntimeError(f"No valid JSON found: {text[:200]}")

    async def implement(
        self,
        prompt: str,
        working_dir: Path | None = None,
        max_turns: int = 30,
        timeout: int = 600,
    ) -> tuple[str, int, int]:
        """Run an iterative Claude Code session with full tool access.

        Unlike assess() which extracts structured JSON in one shot,
        implement() gives Claude Code multiple turns to write code,
        run tests, read errors, and fix — like a human developer.

        Args:
            prompt: The implementation prompt (handoff brief + instructions).
            working_dir: Working directory for the session.
            max_turns: Maximum agentic turns (tool use round-trips).
            timeout: Maximum wall-clock seconds.

        Returns:
            (output_text, input_tokens, output_tokens)
        """
        spec = AgentRuntimeSpec(
            provider="claude",
            model=self._model,
            working_dir=Path(working_dir or self._repo_path or Path.cwd()),
            session_id=self._session_id,
            max_turns=max_turns,
        )
        cmd = build_claude_implement_command(spec)

        cwd = str(spec.working_dir)
        prompt = wrap_worker_prompt(prompt, self._session_id)

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=cwd,
            env=spec.env(),
        )

        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(input=prompt.encode()), timeout=timeout,
            )
        except asyncio.TimeoutError:
            logger.warning(
                "claude implement timed out after %ds (pid=%s), killing",
                timeout, proc.pid,
            )
            proc.kill()
            await proc.wait()
            raise RuntimeError(
                f"claude implement timed out after {timeout}s"
            )

        raw = stdout.decode()

        # Parse CLI output for token tracking
        in_tok = 0
        out_tok = 0
        result_text = raw
        try:
            cli_response = json.loads(raw)
            result_text = cli_response.get("result", raw)
            if isinstance(result_text, dict):
                result_text = json.dumps(result_text)
            in_tok = cli_response.get("input_tokens", 0)
            out_tok = cli_response.get("output_tokens", 0)
        except json.JSONDecodeError:
            pass  # Non-JSON output is fine for implement()

        if not self._budget.record_tokens_validated(
            in_tok, out_tok,
            prompt_text=prompt if in_tok == 0 else "",
            response_text=raw if out_tok == 0 else "",
        ):
            raise BudgetExceeded(
                f"Budget exceeded after {in_tok}+{out_tok} tokens"
            )

        return result_text, in_tok, out_tok

    async def close(self) -> None:
        pass
