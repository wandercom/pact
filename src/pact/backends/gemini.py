"""Google Gemini backend — structured output via response_schema.

Charge replies before running Pydantic validators on the supplied data.
"""

from __future__ import annotations

import json
import logging
import os
from typing import TypeVar

from pydantic import BaseModel, RootModel
from pydantic.json_schema import SkipJsonSchema
from pydantic_core import to_jsonable_python

from pact.budget import BudgetExceeded, BudgetTracker, estimate_tokens

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


def _response_fields(value: object) -> object:
    """Keep supplied fields at every depth, excluding local persistence data."""
    if isinstance(value, RootModel):
        return value.root
    if not isinstance(value, BaseModel):
        return to_jsonable_python(value)

    result = {}
    for name, item in value:
        if name not in value.model_fields_set:
            continue
        field = type(value).model_fields.get(name)
        if field is not None:
            if any(isinstance(meta, SkipJsonSchema) for meta in field.metadata):
                continue
            if isinstance(field.validation_alias, str):
                name = field.validation_alias
        result[name] = item
    return result


def _estimate_output(text: str | None, parsed: object) -> int:
    if text:
        return estimate_tokens(text)
    if parsed is None:
        return 0
    try:
        compact = json.dumps(
            parsed, default=_response_fields, ensure_ascii=False, separators=(",", ":"),
        )
    except (TypeError, ValueError, RecursionError):
        # Still charge the input and any reported output for an unusable reply.
        logger.warning("Could not estimate tokens for parsed Gemini response")
        return 0
    return estimate_tokens(compact)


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
        """Request structured JSON and validate the reply after recording usage."""
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            # A model class lets the SDK run validators before returning usage.
            # Keep the supplied fields intact until after charging, including
            # empty questions and any audits that Pact will bind locally.
            response_schema=schema.model_json_schema(),
            max_output_tokens=max_tokens,
        )

        estimated_in = estimate_tokens(system) + estimate_tokens(prompt)
        for attempt in range(3):
            if self._budget.any_cap_exceeded():
                raise BudgetExceeded("Budget exceeded before Gemini request")
            try:
                response = await self._client.aio.models.generate_content(
                    model=self._model,
                    contents=prompt,
                    config=config,
                )
            except BudgetExceeded:
                raise
            except Exception as e:
                if attempt < 2:
                    logger.warning("Gemini API error (attempt %d): %s", attempt + 1, e)
                    continue
                raise

            # Each reply is billable, even if it fails validation or another
            # request exhausted the shared budget while this one was in flight.
            usage = getattr(response, "usage_metadata", None)
            reported_in = getattr(usage, "prompt_token_count", None) or 0
            reported_out = getattr(usage, "candidates_token_count", None) or 0
            text = getattr(response, "text", None)
            parsed = getattr(response, "parsed", None)
            in_tok = max(reported_in, estimated_in)
            out_tok = max(reported_out, _estimate_output(text, parsed))
            if not self._budget.record_tokens(in_tok, out_tok):
                raise BudgetExceeded(f"Budget exceeded after {in_tok}+{out_tok} tokens")

            if isinstance(parsed, schema):
                return parsed, in_tok, out_tok

            if parsed is None and not text:
                if attempt < 2:
                    continue
                raise RuntimeError(f"Empty response for {schema.__name__}")

            try:
                raw = parsed if parsed is not None else json.loads(text)
                return schema.model_validate(raw), in_tok, out_tok
            except (AttributeError, TypeError, ValueError) as e:
                # Before-validators may assume a mapping even for malformed JSON shapes.
                if attempt < 2:
                    logger.warning("Parse error (attempt %d): %s", attempt + 1, e)
                    continue
                raise

        raise RuntimeError(f"Failed to get valid {schema.__name__} after 3 attempts")

    async def close(self) -> None:
        """Release resources. google-genai client doesn't require explicit close."""
        pass
