"""Google Gemini backend — structured output via response_schema.

Uses the google-genai SDK with native Pydantic support.
"""

from __future__ import annotations

import json
import logging
import os
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from pact.budget import BudgetExceeded, BudgetTracker, estimate_tokens
from pact.schemas import AnswerSource, InterviewResult

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


def _token_count(usage: object, field: str) -> int:
    count = getattr(usage, field, None)
    return count if isinstance(count, int) and count > 0 else 0


def _serialize_interview(interview: InterviewResult) -> str:
    """Serialize the reply without local data added by bind_questions()."""
    audits: dict = {"__all__": {"row_id"}}
    exclude: dict = {"question_rows": True, "revision": True, "audited_answers": audits}
    # After binding, omitted questions and an explicit empty list look alike.
    if not interview.questions:
        exclude["questions"] = True

    # An unplaced answer can cause binding to append one fallback audit per
    # matching row. Exclude only those trailing records, preserving originals.
    unplaced = {a.answer for a in interview.audited_answers if not a.row_id}
    if unplaced:
        fallbacks = [
            {
                "question_id": f"q_{i:03d}", "row_id": row.id, "answer": answer,
                "source": AnswerSource.UNKNOWN, "confidence": 0.0,
            }
            for i, row in enumerate(interview.question_rows)
            if (answer := interview.user_answers.get(row.text)) in unplaced
        ]
        count = len(fallbacks)
        if count and [
            a.model_dump(exclude_unset=True) for a in interview.audited_answers[-count:]
        ] == fallbacks:
            audits.update(dict.fromkeys(range(-count, 0), True))

    return interview.model_dump_json(exclude_unset=True, exclude=exclude)


def _serialize_parsed(parsed: object) -> str:
    """Supply text for token estimation when Gemini only returns a parsed result."""
    if parsed is None:
        return ""
    try:
        if isinstance(parsed, InterviewResult):
            return _serialize_interview(parsed)
        if isinstance(parsed, BaseModel):
            return parsed.model_dump_json(exclude_unset=True)
        return json.dumps(parsed)
    except (TypeError, ValueError):
        # A valid model can contain non-JSON values, such as binary data.
        return str(parsed)


class GeminiBackend:
    """Backend using the Google Gemini API with Pydantic structured output."""

    def __init__(
        self,
        budget: BudgetTracker,
        model: str = "gemini-2.5-flash",
        api_key: str | None = None,
    ) -> None:
        try:
            from google.genai import Client
        except ImportError as exc:
            raise ImportError(
                "The 'google-genai' package is required. Install with: pip install google-genai"
            ) from exc

        resolved_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        if not resolved_key:
            raise ValueError("GEMINI_API_KEY environment variable is required.")

        self._client = Client(api_key=resolved_key)
        self._model = model
        self._budget = budget

    def set_model(self, model: str) -> None:
        self._model = model

    async def assess(
        self,
        schema: type[T],
        prompt: str,
        system: str,
        max_tokens: int = 32768,
    ) -> tuple[T, int, int]:
        """Call Gemini with Pydantic schema enforcement via response_schema."""
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_schema=schema,
            max_output_tokens=max_tokens,
        )
        estimated_in = estimate_tokens(system) + estimate_tokens(prompt)

        for attempt in range(3):
            try:
                response = await self._client.aio.models.generate_content(
                    model=self._model,
                    contents=prompt,
                    config=config,
                )
            except Exception as e:
                if attempt < 2:
                    logger.warning("Gemini API error (attempt %d): %s", attempt + 1, e)
                    continue
                raise

            # Charge every reply, including ones that will need a retry.
            usage = getattr(response, "usage_metadata", None)
            parsed = getattr(response, "parsed", None)
            text = getattr(response, "text", None)
            in_tok = max(estimated_in, _token_count(usage, "prompt_token_count"))
            out_tok = max(
                estimate_tokens(text or _serialize_parsed(parsed)),
                _token_count(usage, "candidates_token_count"),
            )
            # Gemini reports thinking tokens separately from the visible reply.
            out_tok += _token_count(usage, "thoughts_token_count")

            if not self._budget.record_tokens(in_tok, out_tok):
                raise BudgetExceeded(f"Budget exceeded after {in_tok}+{out_tok} tokens")

            # Try parsed response first (native Pydantic support)
            if isinstance(parsed, schema):
                return parsed, in_tok, out_tok

            # Fall back to manual parsing from text
            if not text:
                if attempt < 2:
                    continue
                raise RuntimeError(f"Empty response for {schema.__name__}")

            try:
                raw = json.loads(text)
                parsed = schema.model_validate(raw)
                return parsed, in_tok, out_tok
            except (ValueError, ValidationError) as e:
                if attempt < 2:
                    logger.warning("Parse error (attempt %d): %s", attempt + 1, e)
                    continue
                raise

        raise RuntimeError(f"Failed to get valid {schema.__name__} after 3 attempts")

    async def close(self) -> None:
        """Release resources. google-genai client doesn't require explicit close."""
        pass
