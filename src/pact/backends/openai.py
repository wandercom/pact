"""OpenAI backend — structured output via tool_choice + strict mode.

Also compatible with DeepSeek, Together AI, Groq, and any provider
implementing the OpenAI API spec via base_url override.
"""

from __future__ import annotations

import json
import logging
import math
import os
from collections.abc import Iterator
from copy import deepcopy
from dataclasses import dataclass, field
from fractions import Fraction
from inspect import signature
from itertools import count
from types import UnionType
from typing import Annotated, Any, TypeVar, Union, get_args, get_origin
from urllib.parse import unquote

from pydantic import AliasChoices, AliasPath, BaseModel, TypeAdapter, ValidationError
from pydantic_core import SchemaValidator, core_schema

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
        original = schema.model_json_schema().copy()
        original.pop("title", None)
        tool_schema = _strict_schema(original)
        if tool_schema is None:
            return await self._assess_json_mode(
                schema, tool_name, original, prompt, system, max_tokens,
            )
        return await self._assess_tool_choice(
            schema, tool_name, tool_schema, original, prompt, system, max_tokens,
        )

    async def _assess_tool_choice(
        self,
        schema: type[T],
        tool_name: str,
        tool_schema: dict,
        original: dict,
        prompt: str,
        system: str,
        max_tokens: int,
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
                parsed = _parse_response(schema, raw, original)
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
                parsed = _parse_response(schema, raw)
                return parsed, in_tok, out_tok
            except (json.JSONDecodeError, ValidationError) as e:
                if attempt < 2:
                    logger.warning("JSON parse error (attempt %d): %s", attempt + 1, e)
                    continue
                raise

        raise RuntimeError(f"Failed to get valid {tool_name} after 3 attempts")

    async def close(self) -> None:
        await self._client.close()


def _parse_response(model: type[T], data, original: dict | None = None) -> T:
    """Only strict output has placeholders. Preserve valid JSON-mode nulls."""
    if original is not None:
        # Let Pydantic accept explicit nulls before probing ambiguous variants.
        # Only revisit a tie if the ordinary validation rejected a null.
        plan = _Restoration(defer_ties=True)
        _plan_defaults(data, original, original, model, plan, ())
        try:
            return _validate_restored(model, plan.apply(data), plan.branches)
        except ValidationError as exc:
            if not plan.deferred or not any(e["input"] is None for e in exc.errors()):
                raise
        plan = _Restoration()
        _plan_defaults(data, original, original, model, plan, ())
        return _validate_restored(model, plan.apply(data), plan.branches)
    try:
        return model.model_validate(data)
    except ValidationError:
        if not isinstance(data, dict):
            raise
        # Retain the legacy recovery for providers returning invalid nulls.
        _strip_nulls(data)
        return model.model_validate(data)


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
    """Visit schema positions once, including recursive refs but never literal data."""
    seen: set[int] = set()

    def visit(node: dict | bool | None) -> Iterator[dict]:
        if not isinstance(node, dict) or id(node) in seen:
            return
        seen.add(id(node))
        for key in (
            "properties", "$defs", "definitions", "patternProperties",
            "dependentSchemas", "dependencies",
        ):
            for child in node.get(key, {}).values():
                yield from visit(child)
        for key in (
            "anyOf", "oneOf", "allOf", "prefixItems", "items", "not", "if", "then", "else",
            "contains", "propertyNames", "additionalItems", "additionalProperties",
            "unevaluatedItems", "unevaluatedProperties", "contentSchema",
        ):
            children = node.get(key, [])
            for child in children if isinstance(children, list) else [children]:
                yield from visit(child)
        if "$ref" in node:
            yield from visit(_resolve(schema, node["$ref"]))
        yield node

    yield from visit(schema)


def _is_strict_compatible(schema: dict) -> bool:
    """Open mappings need JSON mode, even inside a definition or union."""
    for node in _schemas(schema):
        if (
            node.get("additionalProperties", False) is not False
            or node.get("unevaluatedProperties", False) is not False
            or node.get("patternProperties")
        ):
            return False
        types = node.get("type", [])
        if isinstance(types, str):
            types = [types]
        if "object" in types and "properties" not in node and "additionalProperties" not in node:
            return False
    return True


def _resolve(root: dict, ref: str) -> dict | bool | None:
    """Resolve a local JSON pointer, including escaped property names."""
    node: dict | list | bool = root
    if ref == "#":
        return root
    pointer = unquote(ref)
    if not pointer.startswith("#/"):
        return None
    for part in pointer[2:].split("/"):
        key = part.replace("~1", "/").replace("~0", "~")
        if isinstance(node, list) and key.isdecimal():
            try:
                node = node[int(key)]
            except (IndexError, ValueError):
                return None
        elif isinstance(node, dict) and key in node:
            node = node[key]
        else:
            return None
    return node if isinstance(node, (dict, bool)) else None


def _matches(value: object, schema: dict | bool | None, root: dict, *, strict: bool = True) -> bool:
    """Check null acceptance and identify candidate strict response shapes.

    Numeric, string and container constraints don't apply to null. For non-null
    responses leave final validation to Pydantic.
    """
    if not isinstance(schema, dict):
        return bool(schema)

    def matches(child: dict | bool | None) -> bool:
        return _matches(value, child, root, strict=strict)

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

    if type(value) in (int, float):
        if "minimum" in schema and value < schema["minimum"]:
            return False
        if "maximum" in schema and value > schema["maximum"]:
            return False
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            return False
        if "exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"]:
            return False
        if "multipleOf" in schema and (type(value) is int or math.isfinite(value)):
            if Fraction(str(value)) % Fraction(str(schema["multipleOf"])):
                return False
    if isinstance(value, str):
        if not schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", len(value)):
            return False
    if isinstance(value, dict) and (
        "properties" in schema or schema.get("additionalProperties") is False
    ):
        props = schema.get("properties", {})
        required = schema.get("required", [])
        if strict and value.keys() != props.keys():
            return False
        if not set(required) <= value.keys():
            return False
        if schema.get("additionalProperties") is False and not value.keys() <= props.keys():
            return False
        for key in value.keys() & props.keys():
            if value[key] is None and key not in required:
                continue
            if not _matches(value[key], props[key], root, strict=strict):
                return False
    if isinstance(value, list):
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", len(value)):
            return False
        return all(
            _matches(item, _item_schema(schema, i), root, strict=strict)
            for i, item in enumerate(value)
        )
    return True


def _item_schema(schema: dict, index: int) -> dict | bool:
    prefix = schema.get("prefixItems", [])
    items = schema.get("items", True)
    if isinstance(items, list):
        prefix, items = items, True
    return prefix[index] if index < len(prefix) else items


def _strict_schema(original: dict) -> dict | None:
    """Build a wire schema without changing the model's view of explicit nulls."""
    if not _is_strict_compatible(original):
        return None
    wire = deepcopy(original)
    return wire if _prepare_strict_schema(wire, from_model=True) else None


def _prepare_strict_schema(schema: dict, *, from_model: bool = False) -> bool:
    """Close objects and plan all placeholders before changing reference targets."""
    nodes = list(_schemas(schema))
    # References into properties must keep pointing at the original schema,
    # even when wrapping a default or removing a duplicate union alternative.
    targets = {}
    for node in nodes:
        if "$ref" not in node:
            continue
        ref = node["$ref"]
        target = _resolve(schema, ref)
        if target is None:
            # A named anchor or external target cannot be evaluated as a
            # local pointer. Use JSON mode instead of assuming it rejects null.
            return False
        pointer = unquote(ref)
        if "/properties/" not in pointer and "/anyOf/" not in pointer:
            continue
        if id(target) not in targets:
            definitions = schema.setdefault("$defs", {})
            name = f"Field{len(definitions)}"
            while name in definitions:
                name += "_"
            definitions[name] = target
            targets[id(target)] = f"#/$defs/{name}"
        node["$ref"] = targets[id(target)]

    placeholders = []
    for node in nodes:
        if "properties" not in node and node.get("type") != "object":
            continue
        props = node.get("properties", {})
        required = node.get("required", [])
        node["additionalProperties"] = False
        node["required"] = list(props)
        for name, prop in props.items():
            # Pydantic omits the default annotation for default factories.
            if not isinstance(prop, dict) or name in required:
                continue
            if not from_model and "default" not in prop:
                continue
            if not _matches(None, prop, schema):
                placeholders.append((props, name))
            elif not _unique_null(prop, schema):
                return False

    for props, name in placeholders:
        original = props[name]
        original.pop("default", None)
        props[name] = {"anyOf": [original, {"type": "null"}]}
    return True


def _unique_null(prop: dict | bool | None, root: dict) -> bool:
    """Narrow redundant null alternatives, including in referenced unions."""
    if not isinstance(prop, dict):
        return True
    if "$ref" in prop and not _unique_null(_resolve(root, prop["$ref"]), root):
        return False
    for key in ("oneOf", "allOf"):
        for child in prop.get(key, []):
            if _matches(None, child, root) and not _unique_null(child, root):
                return False
    if "anyOf" not in prop:
        return True

    variants = []
    seen_null = False
    for child in prop["anyOf"]:
        if _matches(None, child, root):
            if seen_null:
                if isinstance(child, dict) and child.keys() == {"$ref"}:
                    child = _resolve(root, child["$ref"])
                if not isinstance(child, dict):
                    return False
                if child.get("type") == "null" or child.get("const", False) is None:
                    continue
                if "enum" in child:
                    choices = [item for item in child["enum"] if item is not None]
                    if not choices:
                        continue
                    child = {**child, "enum": choices}
                elif isinstance(child.get("type"), list):
                    kinds = [kind for kind in child["type"] if kind != "null"]
                    if not kinds:
                        continue
                    child = {**child, "type": kinds[0] if len(kinds) == 1 else kinds}
                else:
                    # Arbitrary negation is outside the strict subset.
                    return False
            elif not _unique_null(child, root):
                return False
            seen_null = True
        variants.append(child)
    prop["anyOf"] = variants
    return True


def _validation_keys(alias) -> list[str]:
    """Single-key validation paths, in Pydantic's lookup order."""
    if isinstance(alias, str):
        return [alias]
    if not alias:
        return []
    paths = alias if isinstance(alias[0], list) else [alias]
    return [path[0] for path in paths if len(path) == 1]


def _field_types(annotation, value) -> dict:
    """Keep every field that consumes a key and its original schema name."""
    fields = {}
    config = getattr(annotation, "model_config", {})
    for name, info in getattr(annotation, "model_fields", {}).items():
        alias = info.validation_alias
        if isinstance(alias, (AliasPath, AliasChoices)):
            alias = alias.convert_to_aliases()
        keys = _validation_keys(alias)
        # A standalone path uses the field name in the generated schema.
        schema_key = name if not keys or isinstance(info.validation_alias, AliasPath) else keys[0]
        key = name
        if keys and config.get("validate_by_alias", True):
            key = next((k for k in keys if k in value), None)
            if key is None:
                if not config.get("validate_by_name", config.get("populate_by_name", False)):
                    continue
                key = name
        fields.setdefault(key, []).append((schema_key, info.rebuild_annotation()))
    return fields


def _variant_type(annotation, variants, index, root):
    """Match references to actual models, independent of their display titles."""
    if get_origin(annotation) not in (Union, UnionType):
        return annotation
    choices = [arg for arg in get_args(annotation) if arg is not type(None)]
    child = variants[index]
    array = isinstance(child, dict) and child.get("type") == "array"
    if array:
        child = child.get("items")
    if isinstance(child, dict) and "$ref" in child:
        target = _resolve(root, child["$ref"])
        matches = []
        for choice in choices:
            model = get_args(choice)[0] if get_origin(choice) is Annotated else choice
            if array:
                if get_origin(model) is not list or not get_args(model):
                    continue
                model = get_args(model)[0]
            name = getattr(model, "__name__", None)
            if target is not None and root.get("$defs", {}).get(name) is target:
                matches.append(choice)
        if len(matches) == 1:
            return matches[0]
    return choices[index] if len(choices) == len(variants) else annotation


def _matches_explicit_fields(value, annotation) -> bool:
    """Check model constraints on the original input, before filling placeholders."""
    try:
        TypeAdapter(annotation).validate_python(deepcopy(value))
    except ValidationError as exc:
        return all(error["input"] is None for error in exc.errors())
    return True


def _selected_items(node, children, visit):
    """Select by position when a repeated item schema has different branches."""
    items = node["items_schema"]
    if isinstance(items, list) and "variadic_item_index" not in node:
        schemas = [visit(item, children.get(i)) for i, item in enumerate(items)]
        return {**node, "items_schema": schemas}

    # Use the positions seen by the list validator, even if a before-validator
    # copied the containers. Keep the original schema for unselected items.
    item = items[0] if isinstance(items, list) else items
    positions = count()

    def start(value):
        nonlocal positions
        positions = count()
        return value

    def select(_):
        index = next(positions)
        return index if index in children else -1

    choices = {i: visit(item, child) for i, child in children.items()}
    selected = core_schema.tagged_union_schema({-1: item, **choices}, select)
    schemas = [selected] if isinstance(items, list) else selected
    return core_schema.no_info_before_validator_function(start, {**node, "items_schema": schemas})


def _selected_schema(schema, selected):
    """Narrow only the unions selected by the wire keys, before any validation."""
    definitions = {}
    config = None

    def visit(node, paths):
        nonlocal config
        if not paths:
            return node
        if isinstance(node, tuple):
            return (visit(node[0], paths), node[1])

        kind = node["type"]
        if kind == "model" and config is None:
            config = node.get("config")
        if kind == "definitions":
            definitions.update((d["ref"], d) for d in node["definitions"])
        if kind == "definition-ref":
            # A shared definition can have different selections at each use.
            target = definitions[node["schema_ref"]].copy()
            target.pop("ref")
            return visit(target, paths)
        if kind in ("union", "tagged-union"):
            choices = node["choices"]
            if () in paths:
                annotation, index = paths[()]
                nested = {p: choice for p, choice in paths.items() if p}
                if index is None:
                    # The selected model supplies a missing defaulted tag.
                    return visit(TypeAdapter(annotation).core_schema, nested)
                if kind == "tagged-union":
                    # Other tags can have completely different nested unions.
                    tagged = choices.copy()
                    if index in tagged:
                        tagged[index] = visit(tagged[index], nested)
                    return {**node, "choices": tagged}
                branch = choices[index]
                return visit(branch[0] if isinstance(branch, tuple) else branch, nested)
            if kind == "tagged-union":
                return {**node, "choices": {k: visit(c, paths) for k, c in choices.items()}}
            return {**node, "choices": [visit(c, paths) for c in choices]}
        if "schema" in node:
            # Keep before/after/wrap validators and the enclosing model intact.
            return {**node, "schema": visit(node["schema"], paths)}

        children = {}
        for path, choice in paths.items():
            if path:
                children.setdefault(path[0], {})[path[1:]] = choice
        if kind == "model-fields":
            fields = node["fields"].copy()
            for name, info in fields.items():
                keys = _validation_keys(info.get("validation_alias"))
                key = next((k for k in keys if k in children), name)
                fields[name] = visit(info, children.get(key))
            return {**node, "fields": fields}
        if kind in ("list", "tuple") and "items_schema" in node and children:
            return _selected_items(node, children, visit)
        return node

    narrowed = visit(schema, selected)
    return narrowed, config


def _validate_restored(model: type[T], value, selected) -> T:
    """Validate selected branches once, with the original model's configuration."""
    if not selected:
        return model.model_validate(value)

    schema, config = _selected_schema(model.__pydantic_core_schema__, selected)
    # Reusing the model's cached validator would bypass the narrowed choices.
    if "_use_prebuilt" in signature(SchemaValidator).parameters:
        validator = SchemaValidator(schema, config, _use_prebuilt=False)
    else:
        validator = SchemaValidator(schema, config)
    if getattr(model.model_validate, "__func__", None) is BaseModel.model_validate.__func__:
        return validator.validate_python(value)

    # Let overrides delegate to super() without modifying the shared model.
    # The validator still constructs instances of the original class.
    local = type(model.__name__, (model,), {"__module__": model.__module__}, defer_build=True)
    local.__pydantic_validator__ = validator
    return local.model_validate(value)


@dataclass
class _Restoration:
    """Collect decisions by response path before running any default factories."""

    omit: dict[tuple, object] = field(default_factory=dict)
    # The annotation and its union index or discriminator value at each path.
    branches: dict[tuple, tuple[Any, int | str | None]] = field(default_factory=dict)
    defer_ties: bool = False
    deferred: bool = False

    def apply(self, value, path=()):
        if isinstance(value, list):
            return [self.apply(item, (*path, i)) for i, item in enumerate(value)]
        if isinstance(value, dict):
            return {
                key: self.apply(item, (*path, key))
                for key, item in value.items() if (*path, key) not in self.omit
            }
        return value

    def include_common(self, candidates: list[_Restoration], *, shared_key=False) -> None:
        self.deferred |= any(other.deferred for other in candidates)
        for path, default in candidates[0].omit.items():
            if all(
                path in other.omit and (shared_key or other.omit[path] == default)
                for other in candidates[1:]
            ):
                self.omit[path] = default
        for path, branch in candidates[0].branches.items():
            if all(other.branches.get(path) == branch for other in candidates[1:]):
                self.branches[path] = branch


def _could_switch(value, child, root, annotation, plan, path, ordered) -> bool:
    """Could Pydantic pick a different variant after keys have been omitted?"""
    if isinstance(child, dict) and "$ref" in child:
        child = _resolve(root, child["$ref"])
    if not isinstance(child, dict):
        return bool(child)
    if isinstance(value, dict):
        if any(key not in value or (*path, key) in plan.omit for key in child.get("required", [])):
            return False
        props = child.get("properties", {})
        # A surviving key can distinguish a smart union even if the other
        # model accepts a strict subset of the supplied fields.
        if not ordered and any((*path, key) not in plan.omit for key in value.keys() - props.keys()):
            return False
        if not props.keys() <= value.keys():
            return True
    return _matches_explicit_fields(value, annotation)


def _plan_union(value, key, schema, root, annotation, plan, path):
    ordered = False
    if get_origin(annotation) is Annotated:
        annotation, *metadata = get_args(annotation)
        ordered = any(
            getattr(option, "union_mode", None) == "left_to_right"
            for meta in metadata for option in getattr(meta, "metadata", [meta])
        )
    variants = [child for child in schema[key] if child != {"type": "null"}]
    matches = [i for i, child in enumerate(variants) if _matches(value, child, root)]
    if not matches:
        # Some compatible providers omit optional keys even in strict mode.
        matches = [
            i for i, child in enumerate(variants)
            if _matches(value, child, root, strict=False)
        ]
    if not matches:
        return

    types = [_variant_type(annotation, variants, i, root) for i in range(len(variants))]
    proposals = {}
    for i in matches:
        candidate = _Restoration(defer_ties=plan.defer_ties)
        _plan_defaults(value, variants[i], root, types[i], candidate, path)
        proposals[i] = candidate

    if len(matches) > 1:
        # Patterns and custom validators may resolve an apparent tie. If it
        # persists, anyOf can only restore defaults shared by every match.
        agree = all(proposals[i] == proposals[matches[0]] for i in matches[1:])
        if not agree or key == "oneOf":
            if plan.defer_ties and key == "anyOf" and any(not p.omit for p in proposals.values()):
                plan.deferred = True
                return
            matches = [
                i for i in matches
                if types[i] is annotation or _matches_explicit_fields(value, types[i])
            ]
        if not matches or (key == "oneOf" and len(matches) != 1):
            return

    plan.include_common([proposals[i] for i in matches])
    if len(matches) != 1 or types[matches[0]] is annotation:
        return
    index = matches[0]
    choices = [arg for arg in get_args(annotation) if arg is not type(None)]
    if len(choices) == 1:
        return
    branch = choices.index(types[index])
    if ordered:
        # A left-to-right union stops at the first successful variant.
        choices = choices[:branch]
    tag = schema.get("discriminator", {}).get("propertyName")
    if tag is not None:
        if (*path, tag) in plan.omit:
            plan.branches[path] = (types[index], None)
        elif proposals[index].branches and tag in value:
            plan.branches[path] = (types[index], value[tag])
    elif isinstance(value, list) or proposals[index].branches or any(
        _could_switch(value, child, root, types[i], plan, path, ordered)
        for i, child in enumerate(variants) if i != index and (not ordered or types[i] in choices)
    ):
        # Validate the whole branch in place. Prevalidating a container here
        # would run item validators twice and lose nested selections.
        plan.branches[path] = (types[index], branch)


def _plan_defaults(value, schema: dict | bool | None, root: dict, annotation, plan, path):
    if not isinstance(schema, dict) or not isinstance(value, (dict, list)):
        return
    if "$ref" in schema:
        target = _resolve(root, schema["$ref"])
        return _plan_defaults(value, target, root, annotation, plan, path)
    if len(schema.get("allOf", [])) == 1 and "properties" not in schema:
        return _plan_defaults(value, schema["allOf"][0], root, annotation, plan, path)

    if getattr(annotation, "__pydantic_root_model__", False):
        annotation = annotation.model_fields["root"].annotation
    for key in ("anyOf", "oneOf"):
        if key in schema:
            return _plan_union(value, key, schema, root, annotation, plan, path)

    if get_origin(annotation) is Annotated:
        annotation = get_args(annotation)[0]
    if isinstance(value, list):
        args = get_args(annotation)
        for i, item in enumerate(value):
            item_type = args[0] if args else None
            if get_origin(annotation) is tuple and args and args[-1] is not Ellipsis:
                item_type = args[i] if i < len(args) else None
            child = _item_schema(schema, i)
            _plan_defaults(item, child, root, item_type, plan, (*path, i))
        return

    fields = _field_types(annotation, value)
    properties = schema.get("properties", {})
    required = schema.get("required", [])
    for key, item in value.items():
        consumers = fields.get(key, [(key, None)])
        candidates = []
        for name, item_type in consumers:
            candidate = plan
            if len(consumers) > 1:
                candidate = _Restoration(defer_ties=plan.defer_ties)
                candidates.append(candidate)
            prop_key = name if name in properties else key
            prop = properties.get(prop_key)
            if not isinstance(prop, dict):
                continue
            if item is None and prop_key not in required and not _matches(None, prop, root):
                # Unknown factories cannot be assumed equal. Keep false distinct from 0.
                candidate.omit[(*path, key)] = (
                    json.dumps(prop["default"], sort_keys=True) if "default" in prop else object()
                )
            else:
                _plan_defaults(item, prop, root, item_type, candidate, (*path, key))
        if candidates:
            # Removing a shared key would remove it for every field, including
            # any that legitimately accept an explicit null.
            plan.include_common(candidates, shared_key=True)
