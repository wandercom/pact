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
from itertools import chain, count, islice
from types import UnionType
from typing import Annotated, Any, TypeAliasType, TypeVar, Union, get_args, get_origin
from urllib.parse import unquote

from pydantic import AliasChoices, AliasPath, BaseModel, TypeAdapter, ValidationError
from pydantic.errors import PydanticInvalidForJsonSchema, PydanticSchemaGenerationError
from pydantic_core import PydanticUndefined, SchemaValidator, core_schema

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


def _field_types(annotation, value) -> dict:
    """Keep the model field, schema name and actual input selected by each alias."""
    fields = {}
    config = getattr(annotation, "model_config", {})
    for name, info in getattr(annotation, "model_fields", {}).items():
        alias = info.validation_alias
        choices = alias.choices if isinstance(alias, AliasChoices) else (alias,)
        # A standalone path uses the field name in the generated schema.
        schema_key = alias if isinstance(alias, str) else name
        if isinstance(alias, AliasChoices):
            paths = alias.convert_to_aliases()
            schema_key = next((path[0] for path in paths if len(path) == 1), name)

        key = name
        nested = PydanticUndefined
        if alias is not None and config.get("validate_by_alias", True):
            for choice in choices:
                if isinstance(choice, AliasPath) and len(choice.path) > 1:
                    nested = choice.search_dict_for_path(value)
                    if nested is not PydanticUndefined:
                        key = choice.path[0]
                        break
                else:
                    key = choice.path[0] if isinstance(choice, AliasPath) else choice
                    if key in value:
                        break
            else:
                if not config.get("validate_by_name", config.get("populate_by_name", False)):
                    continue
                key = name
        fields.setdefault(key, []).append((name, schema_key, info.rebuild_annotation(), nested))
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


def _row_key(value):
    """Match copies independently of key order, keeping booleans distinct from numbers."""
    if isinstance(value, dict):
        return frozenset((key, _row_key(item)) for key, item in value.items())
    if isinstance(value, list):
        return tuple(map(_row_key, value))
    return type(value), value


def _selected_items(node, children, visit, source):
    """Follow selected rows through copies and reordering by before-validators."""
    rows = tuple(source) if isinstance(source, list) else ()
    items = node["items_schema"]
    if isinstance(items, list) and "variadic_item_index" not in node:
        schemas = [
            visit(item, children.get(i), rows[i] if i < len(rows) else None)
            for i, item in enumerate(items)
        ]
        return {**node, "items_schema": schemas}

    item = items[0] if isinstance(items, list) else items
    originals = {id(row): i for i, row in enumerate(rows)}
    copies = None
    positions = count()
    end = len(rows)

    def locate(value, position):
        nonlocal copies
        index = originals.get(id(value))
        if index is None and isinstance(value, (dict, list)):
            # Copies can lose both identity and position. Equal wire rows
            # under one repeated item schema have the same selection.
            try:
                if copies is None:
                    copies = {_row_key(row): i for i, row in enumerate(rows)}
                index = copies.get(_row_key(value))
            except (TypeError, RecursionError):
                # A validator can return an unhashable or cyclic Python object.
                copies = {}
        return position if index is None else index

    def start(value):
        nonlocal positions, end
        positions = count()
        if node["type"] == "generator" and isinstance(value, (list, tuple)):
            end = max(
                (i + 1 for i, row in enumerate(value) if locate(row, i) in children),
                default=0,
            )
        return value

    def select(value):
        index = locate(value, next(positions))
        return index if index in children else -1

    choices = {
        i: visit(item, child, rows[i] if i < len(rows) else None)
        for i, child in children.items()
    }
    selected = core_schema.tagged_union_schema({-1: item, **choices}, select)
    schemas = [selected] if isinstance(items, list) else selected
    container = core_schema.no_info_before_validator_function(
        start, {**node, "items_schema": schemas},
    )
    if node["type"] == "generator":
        # Iterable normally validates lazily. Check through the last selection
        # while a bad reply can still be retried, then replay that prefix once.
        def check_selected(values):
            return chain(list(islice(values, end)), values)

        return core_schema.no_info_after_validator_function(check_selected, container)
    return container


def _selected_schema(schema, selected, value):
    """Narrow only the unions selected by the wire keys, before any validation."""
    definitions = {}
    config = None

    def visit(node, paths, source):
        nonlocal config
        if not paths:
            return node
        if isinstance(node, tuple):
            return (visit(node[0], paths, source), node[1])

        kind = node["type"]
        local = paths.get(())
        if isinstance(local, _Restoration) and kind not in ("model-field", "default"):
            # A shared value can contain a placeholder for only one consumer.
            if not local.omit:
                return visit(node, local.branches, source)
            narrowed = visit(node, local.branches, local.apply(source))
            return core_schema.no_info_before_validator_function(local.apply, narrowed)
        if kind == "model":
            if config is None:
                config = node.get("config")
            if isinstance(source, dict) and not node.get("root_model"):
                source = {
                    name: source[key] if nested is PydanticUndefined else nested
                    for key, fields in _field_types(node["cls"], source).items() if key in source
                    for name, _, _, nested in fields
                }
        if kind == "definitions":
            definitions.update((d["ref"], d) for d in node["definitions"])
        if kind == "definition-ref":
            # A shared definition can have different selections at each use.
            target = definitions[node["schema_ref"]].copy()
            target.pop("ref")
            return visit(target, paths, source)
        if kind == "json-or-python":
            # Replies have already been decoded. Sequence checks the Python
            # container before validating its elements in a separate step.
            return {**node, "python_schema": visit(node["python_schema"], paths, source)}
        if kind == "chain":
            return {**node, "steps": [visit(step, paths, source) for step in node["steps"]]}
        if "schema" in node:
            # Keep before/after/wrap validators and the enclosing model intact.
            return {**node, "schema": visit(node["schema"], paths, source)}

        children = {}
        for path, choice in paths.items():
            if path:
                children.setdefault(path[0], {})[path[1:]] = choice
        if kind in ("union", "tagged-union"):
            choices = node["choices"]
            if () in paths:
                annotation, index = paths[()]
                nested = children.get(index)
                if index is None:
                    # The selected model supplies a missing defaulted tag.
                    return visit(TypeAdapter(annotation).core_schema, nested, source)
                if kind == "union":
                    branch = choices[index]
                    return visit(branch[0] if isinstance(branch, tuple) else branch, nested, source)
            if kind == "tagged-union":
                # Callable discriminators have no propertyName in the JSON schema.
                # Use the declared order without calling the discriminator twice.
                by_position = callable(node["discriminator"])
                tagged = {
                    tag: visit(branch, children.get(i if by_position else tag), source)
                    for i, (tag, branch) in enumerate(choices.items())
                }
                return {**node, "choices": tagged}
            # Tied models can have different inner unions at the same JSON path.
            branches = [visit(c, children.get(i), source) for i, c in enumerate(choices)]
            return {**node, "choices": branches}
        if kind == "model-fields":
            fields = node["fields"].copy()
            for name, info in fields.items():
                raw = source.get(name) if isinstance(source, dict) else None
                fields[name] = visit(info, children.get(name), raw)
            return {**node, "fields": fields}
        if "items_schema" in node and children:
            return _selected_items(node, children, visit, source)
        return node

    narrowed = visit(schema, selected, value)
    return narrowed, config


def _validate_restored(model: type[T], value, selected) -> T:
    """Validate selected branches once, with the original model's configuration."""
    if not selected:
        return model.model_validate(value)

    schema, config = _selected_schema(model.__pydantic_core_schema__, selected, value)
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
    """Plan omissions by JSON path and choices by field, index and union level."""

    omit: dict[tuple, object] = field(default_factory=dict)
    # Count these placeholders when comparing candidates, but remove them
    # only after the enclosing container has normalized its rows.
    delayed: set[tuple] = field(default_factory=set)
    branches: dict[tuple, tuple[Any, int | str | None] | _Restoration] = field(default_factory=dict)
    defer_ties: bool = False
    deferred: bool = False

    def apply(self, value, path=()):
        if isinstance(value, list):
            return [self.apply(item, (*path, i)) for i, item in enumerate(value)]
        if isinstance(value, dict):
            return {
                key: self.apply(item, (*path, key))
                for key, item in value.items()
                if item is not None or (*path, key) not in self.omit or (*path, key) in self.delayed
            }
        return value

    def include_common(self, candidates: list[_Restoration]) -> None:
        self.deferred |= any(other.deferred for other in candidates)
        first = candidates[0]
        if all(other.omit == first.omit for other in candidates[1:]):
            self.omit.update(first.omit)
            self.delayed.update(set.intersection(*(other.delayed for other in candidates)))
            for other in candidates:
                self.branches.update(other.branches)
            return
        for path, default in first.omit.items():
            if all(other.omit.get(path) == default for other in candidates[1:]):
                self.omit[path] = default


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


def _union_variants(schema, key, choices):
    """Recover Annotated union levels flattened and deduplicated by JSON Schema."""
    variants = [child for child in schema[key] if child != {"type": "null"}]
    if key != "anyOf" or not any(
        get_origin(choice) is Annotated and get_origin(get_args(choice)[0]) in (Union, UnionType)
        for choice in choices
    ):
        return variants

    grouped = []
    for choice in choices:
        try:
            # A nested model stays a reference, as it is in the enclosing union.
            group = TypeAdapter(list[choice]).json_schema()["items"]
        except (PydanticInvalidForJsonSchema, PydanticSchemaGenerationError):
            # Python-only choices (e.g. Callable) still occupy a validator slot.
            grouped.append(False)
            continue
        grouped.append(group)

    visible = [group for group in grouped if group is not False]
    flattened = []
    for group in visible:
        plain = group.keys() == {"anyOf"} or len(visible) == 1
        parts = group.get("anyOf", [group]) if plain else [group]
        flattened.extend(part for part in parts if part != {"type": "null"})
    # Honor the supplied schema if the generated groups do not match it.
    if all(v in flattened for v in variants) and all(v in variants for v in flattened):
        return grouped
    return variants


def _plan_union(value, key, schema, root, annotation, plan, path, field_path):
    ordered = False
    if get_origin(annotation) is Annotated:
        annotation, *metadata = get_args(annotation)
        ordered = any(
            getattr(option, "union_mode", None) == "left_to_right"
            for meta in metadata for option in getattr(meta, "metadata", [meta])
        )
    choices = [arg for arg in get_args(annotation) if arg is not type(None)]
    variants = _union_variants(schema, key, choices)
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
    tag = schema.get("discriminator", {}).get("propertyName")
    proposals = {}
    for i in matches:
        # Each union consumes a choice in the validator, even when a RootModel
        # consumes no JSON key. Optional[T] only adds a nullable wrapper.
        nested = field_path
        if len(choices) > 1 and types[i] is not annotation:
            index = value.get(tag) if tag is not None else choices.index(types[i])
            nested = (*field_path, index)
        candidate = _Restoration(defer_ties=plan.defer_ties)
        _plan_defaults(value, variants[i], root, types[i], candidate, path, nested)
        proposals[i] = candidate

    if len(matches) > 1:
        # Patterns and custom validators may resolve an apparent tie. If it
        # persists, anyOf can only restore defaults shared by every match.
        agree = all(proposals[i].omit == proposals[matches[0]].omit for i in matches[1:])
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
    if len(choices) == 1:
        return
    branch = choices.index(types[index])
    if ordered:
        # A left-to-right union stops at the first successful variant.
        choices = choices[:branch]
    if tag is not None:
        if (*path, tag) in plan.omit:
            plan.branches[field_path] = (types[index], None)
        elif proposals[index].branches and tag in value:
            plan.branches[field_path] = (types[index], value[tag])
    elif isinstance(value, list) or proposals[index].branches or any(
        _could_switch(value, child, root, types[i], plan, path, ordered)
        for i, child in enumerate(variants) if i != index and (not ordered or types[i] in choices)
    ):
        # Validate the whole branch in place. Prevalidating a container here
        # would run item validators twice and lose nested selections.
        plan.branches[field_path] = (types[index], branch)


def _plan_defaults(
    value, schema: dict | bool | None, root: dict, annotation, plan, path, field_path=(),
):
    if not isinstance(schema, dict) or not isinstance(value, (dict, list)):
        return
    if "$ref" in schema:
        target = _resolve(root, schema["$ref"])
        return _plan_defaults(value, target, root, annotation, plan, path, field_path)
    if len(schema.get("allOf", [])) == 1 and "properties" not in schema:
        return _plan_defaults(value, schema["allOf"][0], root, annotation, plan, path, field_path)

    model = get_args(annotation)[0] if get_origin(annotation) is Annotated else annotation
    if isinstance(model, TypeAliasType):
        return _plan_defaults(value, schema, root, model.__value__, plan, path, field_path)
    if getattr(model, "__pydantic_root_model__", False):
        root_type = model.model_fields["root"].rebuild_annotation()
        return _plan_defaults(value, schema, root, root_type, plan, path, field_path)

    for key in ("anyOf", "oneOf"):
        if key in schema:
            return _plan_union(value, key, schema, root, annotation, plan, path, field_path)

    if isinstance(value, list):
        args = get_args(model)
        for i, item in enumerate(value):
            item_type = args[0] if args else None
            if get_origin(model) is tuple and args and args[-1] is not Ellipsis:
                item_type = args[i] if i < len(args) else None
            child = _item_schema(schema, i)
            local = _Restoration(defer_ties=plan.defer_ties)
            _plan_defaults(item, child, root, item_type, local, ())
            plan.deferred |= local.deferred
            if local.branches:
                # Keep distinguishing keys through any container normalization.
                # Remove this item's placeholders only in its selected validator.
                plan.branches[(*field_path, i)] = local
                plan.delayed.update((*path, i, *suffix) for suffix in local.omit)
            for suffix, default in local.omit.items():
                plan.omit[(*path, i, *suffix)] = default
        return

    fields = _field_types(model, value)
    properties = schema.get("properties", {})
    required = schema.get("required", [])
    for key, item in value.items():
        consumers = fields.get(key, [(key, key, None, PydanticUndefined)])
        shared = len(consumers) > 1
        owners = {name: field_name for field_name, name, _, _ in consumers} if shared else {}
        defaults = []
        for field_name, name, item_type, nested in consumers:
            prop_key = name if name in properties else key
            prop = properties.get(prop_key)
            prop_root = root
            optional = prop_key not in required
            if shared and owners[name] != field_name:
                # Only the last field with this alias appears in the schema.
                # Generate the hidden field's schema with its nested aliases intact.
                prop = prop_root = TypeAdapter(item_type).json_schema()
                optional = not model.model_fields[field_name].is_required()
            if not isinstance(prop, dict):
                continue
            if item is None:
                if optional and not _matches(None, prop, prop_root):
                    # Unknown factories cannot be assumed equal. Keep false distinct from 0.
                    defaults.append(
                        json.dumps(prop["default"], sort_keys=True)
                        if "default" in prop else object()
                    )
            elif shared or nested is not PydanticUndefined:
                # Restore nested defaults separately for each field after alias lookup.
                local = _Restoration(defer_ties=plan.defer_ties)
                selected = item if nested is PydanticUndefined else nested
                _plan_defaults(selected, prop, prop_root, item_type, local, ())
                plan.deferred |= local.deferred
                if local.omit or local.branches:
                    plan.branches[(*field_path, field_name)] = local
            else:
                _plan_defaults(
                    item, prop, root, item_type, plan, (*path, key), (*field_path, field_name),
                )
        # A top-level null is a placeholder only if every consumer agrees.
        if len(defaults) == len(consumers):
            plan.omit[(*path, key)] = defaults[0]
