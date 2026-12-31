"""Google Gemini backend — structured JSON output.

Charge replies before running Pydantic validators on the supplied data.
"""

from __future__ import annotations

import json
import logging
import os
from typing import TypeVar

from pydantic import BaseModel, RootModel, ValidationError
from pydantic.json_schema import SkipJsonSchema
from pydantic_core import to_jsonable_python

from pact.backends.openai import _schemas
from pact.budget import BudgetExceeded, BudgetTracker, estimate_tokens
from pact.schemas import AnswerSource, AuditedAnswer, InterviewResult

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


def _supplied_audits(value: InterviewResult) -> list[AuditedAnswer]:
    """Exclude the placeholders bind_questions appends for unplaced answers."""
    audits = value.audited_answers
    unplaced = {audit.answer for audit in audits if not audit.row_id}
    if not unplaced:
        return audits

    # Only remove a matching suffix. An explicit UNKNOWN audit can have the
    # same fields as a generated one, even for the same question.
    expected = [
        (row.id, answer) for row in value.question_rows
        if (answer := value.user_answers.get(row.text)) in unplaced
    ]
    if expected:
        tail = audits[-len(expected):]
        placeholders = [
            (audit.row_id, audit.answer) for audit in tail
            if audit.source == AnswerSource.UNKNOWN and audit.confidence == 0.0
        ]
        if placeholders == expected:
            return audits[:-len(expected)]
    return audits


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
        if isinstance(value, InterviewResult):
            # Binding assigns questions even when omitted. Raw SDK dictionaries
            # retain explicit empty lists before this model-only fallback.
            if name == "questions" and not item:
                continue
            if name == "audited_answers":
                item = _supplied_audits(value)
        field = type(value).model_fields.get(name)
        if field is not None:
            if any(isinstance(meta, SkipJsonSchema) for meta in field.metadata):
                continue
            if isinstance(field.validation_alias, str):
                name = field.validation_alias
        result[name] = item
    return result


def _response_json(text: str | None, parsed: object) -> str:
    """Keep the original JSON for both counting and validation when available."""
    if text or parsed is None:
        return text or ""
    try:
        return json.dumps(
            parsed, default=_response_fields, ensure_ascii=False, separators=(",", ":"),
        )
    except (TypeError, ValueError, RecursionError):
        # Still charge the input and any reported output for an unusable reply.
        logger.warning("Could not estimate tokens for parsed Gemini response")
        return ""


def _is_plain_json(value: object) -> bool:
    """A parsed model or numeric subclass can lose information on a JSON round trip."""
    pending = [value]
    while pending:
        item = pending.pop()
        if type(item) is dict:
            if any(type(key) is not str for key in item):
                return False
            pending.extend(item.values())
        elif type(item) is list:
            pending.extend(item)
        elif item is not None and type(item) not in (str, int, float, bool):
            return False
    return True


def _validate_json(schema: type[T], raw: str) -> T:
    try:
        # Match the SDK's JSON validation, including strict dates and
        # models that recover precise numbers from the original text.
        return schema.model_validate_json(raw)
    except ValidationError:
        # Preserve the text fallback used when the SDK returned no model.
        return schema.model_validate(json.loads(raw))


def _is_open_mapping(node: dict) -> bool:
    """Recognize typed maps and bare object schemas without named fields."""
    if node.get("patternProperties"):
        return True
    for key in ("additionalProperties", "additional_properties", "unevaluatedProperties"):
        if key in node:
            return node[key] is True or isinstance(node[key], dict)

    if node.get("properties"):
        return False
    kind = node.get("type")
    return "object" in kind if isinstance(kind, list) else kind == "object"


def _mapping_schema(schema: dict) -> dict | None:
    """Prepare a request copy only for schemas containing open maps."""
    try:
        # Copy cached schemas and visit custom tuples as the arrays sent on the wire.
        wire: dict = json.loads(json.dumps(schema))
        nodes = list(_schemas(wire))
        if not any(_is_open_mapping(node) for node in nodes):
            return None

        # Raw JSON Schema needs the canonical keyword, even for closed siblings.
        for node in nodes:
            value_schema = node.get("additional_properties")
            if not isinstance(value_schema, (bool, dict)):
                continue
            del node["additional_properties"]
            if "additionalProperties" in node:
                continue
            node["additionalProperties"] = value_schema
            # _schemas only visits canonical keywords. Queue newly exposed
            # value schemas for the same treatment, including nested refs.
            if isinstance(value_schema, dict):
                nodes.extend(_schemas(value_schema))
    except (AttributeError, TypeError, ValueError, RecursionError):
        # Leave SDK-specific forms such as properties=None to response_schema.
        return None

    for node in nodes:
        if "$ref" not in node:
            continue
        # Gemini allows only $-prefixed siblings of $ref. Keep descriptions
        # and constraints on the field and isolate the reference in one branch.
        node.pop("default", None)
        if any(not key.startswith("$") for key in node):
            keyword = "anyOf" if "anyOf" not in node else "allOf"
            node.setdefault(keyword, []).append({"$ref": node.pop("$ref")})
    return wire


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

        # Pass a dictionary so the SDK cannot run Pact validators before charging.
        json_schema = schema.model_json_schema()

        # The Developer API rejects open mappings in response_schema, even in $defs.
        fields = getattr(types.GenerateContentConfig, "model_fields", None) or {}
        schema_args: dict = {"response_schema": json_schema}
        if "response_json_schema" in fields:
            mapping = _mapping_schema(json_schema)
            if mapping is not None:
                schema_args = {"response_json_schema": mapping}

        config = types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            max_output_tokens=max_tokens,
            **schema_args,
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
            raw = _response_json(text, parsed)
            in_tok = max(reported_in, estimated_in)
            out_tok = max(reported_out, estimate_tokens(raw))
            if not self._budget.record_tokens(in_tok, out_tok):
                raise BudgetExceeded(f"Budget exceeded after {in_tok}+{out_tok} tokens")

            if isinstance(parsed, schema):
                return parsed, in_tok, out_tok

            if parsed is None and not text:
                if attempt < 2:
                    continue
                raise RuntimeError(f"Empty response for {schema.__name__}")

            try:
                if not text and (not raw or not _is_plain_json(parsed)):
                    return schema.model_validate(parsed), in_tok, out_tok
                return _validate_json(schema, raw), in_tok, out_tok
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
