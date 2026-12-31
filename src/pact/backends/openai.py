"""OpenAI backend — structured output via tool_choice + strict mode.

Also compatible with DeepSeek, Together AI, Groq, and any provider
implementing the OpenAI API spec via base_url override.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterator
from copy import deepcopy
from typing import TypeVar
from urllib.parse import unquote

from pydantic import BaseModel, ValidationError

from pact.budget import BudgetExceeded, BudgetTracker

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class OpenAIBackend:
    """Backend using the OpenAI API with tool_choice for structured extraction."""

    def __init__(
        self,
        budget: BudgetTracker,
        model: str = "gpt-4o",
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:
            raise ImportError(
                "The 'openai' package is required. Install with: pip install openai"
            ) from exc

        resolved_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        if not resolved_key:
            raise ValueError("OPENAI_API_KEY environment variable is required.")

        kwargs: dict = {
            "api_key": resolved_key,
            "max_retries": 3,
            "timeout": 600.0,
        }
        if base_url:
            kwargs["base_url"] = base_url

        self._client = AsyncOpenAI(**kwargs)
        self._model = model
        self._budget = budget

    def set_model(self, model: str) -> None:
        self._model = model

    # Model-specific output token limits
    _MAX_OUTPUT_TOKENS: dict[str, int] = {
        "gpt-4o": 16384,
        "gpt-4o-mini": 16384,
        "gpt-4-turbo": 4096,
    }
    _DEFAULT_MAX_OUTPUT = 16384

    async def assess(
        self,
        schema: type[T],
        prompt: str,
        system: str,
        max_tokens: int = 32768,
    ) -> tuple[T, int, int]:
        """Call LLM with schema enforcement via tool_choice."""
        # Cap max_tokens to model's limit
        model_max = self._MAX_OUTPUT_TOKENS.get(self._model, self._DEFAULT_MAX_OUTPUT)
        max_tokens = min(max_tokens, model_max)

        tool_name = schema.__name__
        tool_schema = schema.model_json_schema()
        tool_schema.pop("title", None)

        # Check if schema is compatible with strict mode
        use_strict = _is_strict_compatible(tool_schema)

        # For non-strict schemas (free-form dicts), use json_object mode
        # instead of tool_choice since GPT-4o ignores non-strict tool schemas
        if use_strict:
            return await self._assess_tool_choice(
                schema, tool_name, tool_schema, prompt, system, max_tokens,
            )
        else:
            return await self._assess_json_mode(
                schema, tool_name, tool_schema, prompt, system, max_tokens,
            )

    async def _assess_tool_choice(
        self,
        schema: type[T],
        tool_name: str,
        tool_schema: dict,
        prompt: str,
        system: str,
        max_tokens: int,
    ) -> tuple[T, int, int]:
        """Structured output via tool_choice with strict mode."""
        original = tool_schema
        tool_schema = deepcopy(original)
        _prepare_strict_schema(tool_schema)
        for attempt in range(3):
            try:
                response = await self._client.chat.completions.create(
                    model=self._model,
                    max_tokens=max_tokens,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt},
                    ],
                    tools=[{
                        "type": "function",
                        "function": {
                            "name": tool_name,
                            "description": schema.__doc__ or f"Extract {tool_name}",
                            "parameters": tool_schema,
                            "strict": True,
                        },
                    }],
                    tool_choice={
                        "type": "function",
                        "function": {"name": tool_name},
                    },
                )
            except Exception as e:
                if attempt < 2:
                    logger.warning("OpenAI API error (attempt %d): %s", attempt + 1, e)
                    continue
                raise

            usage = response.usage
            in_tok = usage.prompt_tokens if usage else 0
            out_tok = usage.completion_tokens if usage else 0

            if not self._budget.record_tokens(in_tok, out_tok):
                raise BudgetExceeded(f"Budget exceeded after {in_tok}+{out_tok} tokens")

            message = response.choices[0].message
            if not message.tool_calls:
                if attempt < 2:
                    continue
                raise RuntimeError(f"No tool call returned for {tool_name}")

            tool_call = message.tool_calls[0]
            try:
                raw = json.loads(tool_call.function.arguments)
                raw = _restore_defaults(raw, original, original)
                parsed = schema.model_validate(raw)
                return parsed, in_tok, out_tok
            except (json.JSONDecodeError, ValidationError) as e:
                if attempt < 2:
                    logger.warning("Parse error (attempt %d): %s", attempt + 1, e)
                    continue
                raise

        raise RuntimeError(f"Failed to get valid {tool_name} after 3 attempts")

    async def _assess_json_mode(
        self,
        schema: type[T],
        tool_name: str,
        tool_schema: dict,
        prompt: str,
        system: str,
        max_tokens: int,
    ) -> tuple[T, int, int]:
        """Structured output via json_object response format for non-strict schemas."""
        schema_instruction = (
            f"\n\nRespond with a JSON object matching this schema:\n"
            f"```json\n{json.dumps(tool_schema, indent=2)}\n```\n"
            f"Return ONLY valid JSON, no markdown fences or explanation."
        )

        for attempt in range(3):
            try:
                response = await self._client.chat.completions.create(
                    model=self._model,
                    max_tokens=max_tokens,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt + schema_instruction},
                    ],
                    response_format={"type": "json_object"},
                )
            except Exception as e:
                if attempt < 2:
                    logger.warning("OpenAI API error (attempt %d): %s", attempt + 1, e)
                    continue
                raise

            usage = response.usage
            in_tok = usage.prompt_tokens if usage else 0
            out_tok = usage.completion_tokens if usage else 0

            if not self._budget.record_tokens(in_tok, out_tok):
                raise BudgetExceeded(f"Budget exceeded after {in_tok}+{out_tok} tokens")

            content = response.choices[0].message.content or ""
            try:
                raw = json.loads(content)
                _strip_nulls(raw)
                parsed = schema.model_validate(raw)
                return parsed, in_tok, out_tok
            except (json.JSONDecodeError, ValidationError) as e:
                if attempt < 2:
                    logger.warning("JSON parse error (attempt %d): %s", attempt + 1, e)
                    continue
                raise

        raise RuntimeError(f"Failed to get valid {tool_name} after 3 attempts")

    async def close(self) -> None:
        await self._client.close()


def _strip_nulls(data: dict) -> None:
    """Remove keys with None values so Pydantic uses field defaults.

    Strict mode makes fields nullable for OpenAI compliance, but the
    Pydantic model expects actual values (str, not None). Stripping
    nulls lets Pydantic fall back to defaults like empty string.
    """
    null_keys = [k for k, v in data.items() if v is None]
    for k in null_keys:
        del data[k]
    # Recurse into nested dicts (but not lists — those may legitimately contain null)
    for v in data.values():
        if isinstance(v, dict):
            _strip_nulls(v)


def _schemas(schema: dict) -> Iterator[dict]:
    """Visit schema positions only, never literal defaults or enum values."""
    for key in ("properties", "$defs", "definitions", "patternProperties"):
        for child in schema.get(key, {}).values():
            if isinstance(child, dict):
                yield from _schemas(child)
    for key in ("anyOf", "oneOf", "allOf", "prefixItems", "items", "not", "if", "then", "else"):
        children = schema.get(key, [])
        for child in children if isinstance(children, list) else [children]:
            if isinstance(child, dict):
                yield from _schemas(child)
    yield schema


def _is_strict_compatible(schema: dict) -> bool:
    """Open mappings need JSON mode, even inside a definition or union."""
    for node in _schemas(schema):
        if node.get("additionalProperties", False) is not False or node.get("patternProperties"):
            return False
        types = node.get("type", [])
        if isinstance(types, str):
            types = [types]
        if "object" in types and "properties" not in node and "additionalProperties" not in node:
            return False
    return True


def _resolve(root: dict, ref: str) -> dict | bool:
    """Resolve a local JSON pointer, including escaped property names."""
    node: dict | list | bool = root
    if ref == "#":
        return root
    if not ref.startswith("#/"):
        return False
    for part in unquote(ref[2:]).split("/"):
        key = part.replace("~1", "/").replace("~0", "~")
        if isinstance(node, list) and key.isdecimal() and int(key) < len(node):
            node = node[int(key)]
        elif isinstance(node, dict) and key in node:
            node = node[key]
        else:
            return False
    return node if isinstance(node, (dict, bool)) else False


def _matches(value: object, schema: dict | bool, root: dict) -> bool:
    """Check null acceptance and identify candidate strict response shapes.

    Numeric, string and container constraints don't apply to null. For non-null
    responses leave final validation to Pydantic.
    """
    if isinstance(schema, bool):
        return schema

    def matches(child: dict | bool) -> bool:
        return _matches(value, child, root)

    def equal(other: object) -> bool:
        return isinstance(value, bool) == isinstance(other, bool) and value == other

    if "$ref" in schema and not matches(_resolve(root, schema["$ref"])):
        return False
    if "const" in schema and not equal(schema["const"]):
        return False
    if "enum" in schema and not any(map(equal, schema["enum"])):
        return False
    if "not" in schema and matches(schema["not"]):
        return False
    if "if" in schema:
        branch = "then" if matches(schema["if"]) else "else"
        if not matches(schema.get(branch, True)):
            return False
    if not all(map(matches, schema.get("allOf", []))):
        return False
    if "anyOf" in schema and not any(map(matches, schema["anyOf"])):
        return False
    if "oneOf" in schema and sum(map(matches, schema["oneOf"])) != 1:
        return False

    if "type" in schema:
        types = schema["type"]
        if isinstance(types, str):
            types = [types]
        kinds = {
            "null": value is None,
            "string": isinstance(value, str),
            "boolean": isinstance(value, bool),
            "integer": type(value) is int or isinstance(value, float) and value.is_integer(),
            "number": type(value) in (int, float),
            "object": isinstance(value, dict),
            "array": isinstance(value, list),
        }
        if not any(kinds.get(kind) for kind in types):
            return False

    if isinstance(value, dict) and (
        "properties" in schema or schema.get("additionalProperties") is False
    ):
        props = schema.get("properties", {})
        # Compare the original response against the keys required on the wire.
        if value.keys() != props.keys():
            return False
        for key, child in props.items():
            if value[key] is None and isinstance(child, dict) and "default" in child:
                continue
            if not _matches(value[key], child, root):
                return False
    if isinstance(value, list):
        return all(_matches(item, _item_schema(schema, i), root) for i, item in enumerate(value))
    return True


def _item_schema(schema: dict, index: int) -> dict | bool:
    prefix = schema.get("prefixItems", [])
    items = schema.get("items", True)
    if isinstance(items, list):
        prefix, items = items, True
    return prefix[index] if index < len(prefix) else items


def _prepare_strict_schema(schema: dict) -> None:
    """Close objects and allow a null placeholder for each default."""
    for node in _schemas(schema):
        if "properties" not in node and node.get("type") != "object":
            continue
        props = node.get("properties", {})
        node["additionalProperties"] = False
        node["required"] = list(props)
        for prop in props.values():
            if isinstance(prop, dict) and "default" in prop:
                _make_nullable(prop, schema)


def _make_nullable(prop: dict, root: dict | None = None) -> None:
    """Keep all sibling constraints together in the non-null alternative."""
    if root is None:
        root = prop
    if _matches(None, prop, root):
        if sum(_matches(None, child, root) for child in prop.get("anyOf", [])) <= 1:
            return
        # Multiple anyOf branches already admit null. Give it a unique path.
        original = {"allOf": [prop.copy(), {"not": {"type": "null"}}]}
    else:
        original = {key: value for key, value in prop.items() if key != "default"}
    prop.clear()
    prop["anyOf"] = [original, {"type": "null"}]


def _restore_defaults(value, schema: dict | bool, root: dict, in_union: bool = False):
    """Restore placeholders without letting one alternative edit another's input."""
    if isinstance(schema, bool) or not isinstance(value, (dict, list)):
        return value
    if "$ref" in schema:
        return _restore_defaults(value, _resolve(root, schema["$ref"]), root, in_union)
    if len(schema.get("allOf", [])) == 1 and "properties" not in schema:
        return _restore_defaults(value, schema["allOf"][0], root, in_union)
    for key in ("anyOf", "oneOf"):
        if key in schema:
            candidates = [child for child in schema[key] if _matches(value, child, root)]
            if not candidates or (key == "oneOf" and len(candidates) != 1):
                return value
            # A nullable wrapper around a single model cannot switch models.
            variants = [child for child in schema[key] if child != {"type": "null"}]
            protect_keys = in_union or len(variants) > 1
            results = [
                _restore_defaults(value, child, root, protect_keys) for child in candidates
            ]
            # Python equality alone conflates distinct JSON defaults like false and 0.
            if len(results) > 1 and len({json.dumps(item) for item in results}) > 1:
                return value
            return results[0]
    if isinstance(value, list):
        return [
            _restore_defaults(item, _item_schema(schema, i), root, in_union)
            for i, item in enumerate(value)
        ]

    result = value.copy()
    props = schema.get("properties", {})
    for key, item in value.items():
        prop = props.get(key)
        if not isinstance(prop, dict):
            continue
        # Pydantic omits the default annotation for a default factory.
        if item is None and key not in schema.get("required", []):
            if in_union:
                # Removing a key can change Pydantic's smart union selection.
                # Keep explicit nullable values and materialize only placeholders.
                if "default" in prop and not _matches(None, prop, root):
                    result[key] = prop["default"]
            else:
                del result[key]
        else:
            result[key] = _restore_defaults(item, prop, root, in_union)
    return result
