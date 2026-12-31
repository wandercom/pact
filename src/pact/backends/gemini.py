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

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


def _serialize_parsed(parsed: object) -> str:
    """Supply text for token estimation when Gemini only returns a parsed result."""
    if parsed is None:
        return ""
    try:
        if isinstance(parsed, BaseModel):
            return parsed.model_dump_json()
        return json.dumps(parsed)
    except (TypeError, ValueError):
        # A valid model can have non-JSON defaults, such as binary data.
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
            in_tok = max(estimated_in, getattr(usage, "prompt_token_count", None) or 0)
            out_tok = max(
                estimate_tokens(text or _serialize_parsed(parsed)),
                getattr(usage, "candidates_token_count", None) or 0,
            )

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
