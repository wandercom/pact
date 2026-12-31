"""OpenAI backend — structured output via tool_choice + strict mode.

Also compatible with DeepSeek, Together AI, Groq, and any provider
implementing the OpenAI API spec via base_url override.
"""

from __future__ import annotations

import json
import logging
import os
from copy import deepcopy
from typing import TypeVar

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
        if not use_strict:
            return await self._assess_json_mode(
                schema, tool_name, tool_schema, prompt, system, max_tokens,
            )

        strict_schema = deepcopy(tool_schema)
        _prepare_strict_schema(strict_schema)
        return await self._assess_tool_choice(
            schema, tool_name, strict_schema, prompt, system, max_tokens, tool_schema,
        )

    async def _assess_tool_choice(
        self,
        schema: type[T],
        tool_name: str,
        tool_schema: dict,
        prompt: str,
        system: str,
        max_tokens: int,
        original: dict,
    ) -> tuple[T, int, int]:
        """Structured output via tool_choice with strict mode."""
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
                for path in _default_paths(raw, original, original) or ():
                    parent = raw
                    for key in path[:-1]:
                        parent = parent[key]
                    del parent[path[-1]]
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


def _resolve(root: dict, ref: str) -> dict:
    """Resolve a local JSON pointer against the document, not the current object."""
    node = root
    for part in ref.split("/")[1:]:
        key = part.replace("~1", "/").replace("~0", "~")
        node = node[int(key)] if isinstance(node, list) else node[key]
    return node


def _schema_nodes(root: dict):
    """Visit schema positions only, once even for recursive model references."""
    pending = [root]
    seen = set()
    while pending:
        node = pending.pop()
        if not isinstance(node, dict) or id(node) in seen:
            continue
        seen.add(id(node))
        if "$ref" in node:
            pending.append(_resolve(root, node["$ref"]))
        for key in ("properties", "$defs", "definitions"):
            pending.extend(node.get(key, {}).values())
        for key in ("anyOf", "oneOf", "allOf", "prefixItems"):
            pending.extend(node.get(key, []))
        pending.append(node.get("items"))
        yield node


def _is_strict_compatible(schema: dict) -> bool:
    """Pydantic models declare properties, while mappings allow arbitrary keys."""
    for node in _schema_nodes(schema):
        if node.get("additionalProperties", False) is not False or node.get("patternProperties"):
            return False
        if (node.get("type") == "object" and "properties" not in node
                and "additionalProperties" not in node):
            return False
    return True


def _prepare_strict_schema(schema: dict) -> None:
    """Close objects and encode omitted fields as nullable required properties."""
    for node in _schema_nodes(schema):
        if node.get("type") != "object" and "properties" not in node:
            continue
        properties = node.get("properties", {})
        required = node.get("required", ())
        for name, prop in properties.items():
            # Default factories omit the default keyword from Pydantic's schema.
            if isinstance(prop, dict) and ("default" in prop or name not in required):
                _make_nullable(prop, schema)
        node["additionalProperties"] = False
        node["required"] = list(properties)


def _accepts_null(node: dict | bool, root: dict) -> bool:
    """Only untyped assertions and applicators can constrain a null instance."""
    if isinstance(node, bool):
        return node
    types = node.get("type", "null")
    if "null" not in (types if isinstance(types, list) else [types]):
        return False
    if node.get("const") is not None or None not in node.get("enum", [None]):
        return False
    if "$ref" in node and not _accepts_null(_resolve(root, node["$ref"]), root):
        return False
    if "not" in node and _accepts_null(node["not"], root):
        return False
    if "if" in node:
        branch = "then" if _accepts_null(node["if"], root) else "else"
        if not _accepts_null(node.get(branch, True), root):
            return False
    if "anyOf" in node and not any(_accepts_null(v, root) for v in node["anyOf"]):
        return False
    if "oneOf" in node and sum(_accepts_null(v, root) for v in node["oneOf"]) != 1:
        return False
    return all(_accepts_null(v, root) for v in node.get("allOf", []))


def _make_nullable(prop: dict, root: dict) -> None:
    """Keep all sibling constraints together on the non-null branch."""
    if _accepts_null(prop, root):
        # Overlapping anyOf branches can already match null more than once.
        variants = prop.get("anyOf", [])
        matches = [i for i, v in enumerate(variants) if _accepts_null(v, root)]
        if len(matches) < 2:
            return
        # Prefer a nullable reference over a redundant literal null.
        keep = next((
            i for i in matches
            if variants[i] is True or variants[i].get("type") != "null"
        ), matches[0])
        for index in reversed(matches):
            if index == keep:
                continue
            # Constrain this use only, leaving shared definitions intact.
            variant = variants[index] if variants[index] is not True else {}
            types = variant.get("type", ["string", "number", "boolean", "object", "array"])
            non_null = [] if types == "null" else [kind for kind in types if kind != "null"]
            if non_null:
                variants[index] = {**variant, "type": non_null}
            else:
                del variants[index]
        return
    if prop.get("type") == "object" and _accepts_null({**prop, "type": "null"}, root):
        prop["type"] = ["object", "null"]
        return
    # Keep pointers into standalone unions stable. For oneOf, rejection
    # can also mean multiple matches, where adding null would still fail.
    for key in ("anyOf", "oneOf"):
        if key in prop and set(prop) <= {key, "default", "title", "description"}:
            if not any(_accepts_null(branch, root) for branch in prop[key]):
                prop[key].append({"type": "null"})
                return
    original = prop.copy()
    original.pop("default", None)
    prop.clear()
    prop["anyOf"] = [original, {"type": "null"}]


def _default_paths(value: object, node: dict | bool, root: dict) -> dict[tuple, object] | None:
    """Find nulls to omit before validation, or None for an incompatible variant.

    Inspect the untouched response. Only omit a path if every plausible union
    variant agrees on the default. Leave final validation to Pydantic.
    """
    if isinstance(node, bool):
        return {} if node else None
    paths: dict[tuple, object] = {}
    if "const" in node and value != node["const"]:
        return None
    if "enum" in node and value not in node["enum"]:
        return None
    if "type" in node:
        types = node["type"]
        kinds = types if isinstance(types, list) else [types]
        kind = {
            dict: "object", list: "array", str: "string", bool: "boolean",
            int: "integer", float: "number", type(None): "null",
        }[type(value)]
        if isinstance(value, float) and value.is_integer():
            kind = "integer"
        if kind not in kinds and not (kind == "integer" and "number" in kinds):
            return None

    constraints = list(node.get("allOf", []))
    if "$ref" in node:
        constraints.append(_resolve(root, node["$ref"]))
    for constraint in constraints:
        found = _default_paths(value, constraint, root)
        if found is None:
            return None
        paths.update(found)
    for key in ("anyOf", "oneOf"):
        if key in node:
            matches = [_default_paths(value, variant, root) for variant in node[key]]
            candidates = [match for match in matches if match is not None]
            if not candidates:
                return None
            for path, default in candidates[0].items():
                if all(path in other and other[path] == default for other in candidates[1:]):
                    paths[path] = default

    if isinstance(value, dict) and "properties" in node:
        properties = node["properties"]
        required = node.get("required", ())
        # The transmitted object requires every property and forbids extras,
        # even when the original model would silently ignore unknown keys.
        if value.keys() != properties.keys():
            return None
        for name, child in properties.items():
            if value[name] is None and isinstance(child, dict) and (
                "default" in child or name not in required
            ):
                # A valid null already equals a null default. Keep the key so
                # Pydantic can distinguish variants with otherwise identical data.
                if "default" in child and child["default"] is None and _accepts_null(child, root):
                    continue
                # Factories have no comparable schema value. Never assume two
                # different factories agree, or call one during selection.
                if "default" in child:
                    paths[(name,)] = json.dumps(child["default"], sort_keys=True)
                else:
                    paths[(name,)] = id(child)
                continue
            found = _default_paths(value[name], child, root)
            if found is None:
                return None
            paths.update({(name, *path): default for path, default in found.items()})
    elif isinstance(value, list):
        prefix = node.get("prefixItems", [])
        for index, item in enumerate(value):
            child = prefix[index] if index < len(prefix) else node.get("items", {})
            found = _default_paths(item, child, root)
            if found is None:
                return None
            paths.update({(index, *path): default for path, default in found.items()})
    return paths
