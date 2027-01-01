"""Anthropic backend — direct API calls with tool_choice schema enforcement.

Reused from swarm with import path adaptation.

Newer models (Claude Opus 5.5, Sonnet 5.5, Fable 5.1) reject forced tool
use with a 400. The backend starts with a forced tool_choice and, on that
400, switches the instance to tool_choice "auto" plus a system-prompt
instruction naming the tool. Strict tool use is not an option here: several
Pact schemas have dict[str, X] fields, and strict mode only accepts
additionalProperties: false. Pydantic validation and the correction retry
loop keep the output schema-valid in both modes.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from bisect import bisect_left
from collections import Counter
from enum import EnumType
from typing import TypeVar

from pydantic import BaseModel, ValidationError
from pydantic_core import SchemaValidator

from pact.budget import BudgetExceeded, BudgetTracker

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_MODEL_MAX_TOKENS: dict[str, int] = {
    "claude-opus-4-6": 32768,
    "claude-sonnet-4-5-20250929": 64000,
    "claude-haiku-4-5-20251001": 8192,
    "claude-opus-5-5": 128000,
}
_DEFAULT_MAX_TOKENS_CAP = 32768


_TOOL_CHOICE_UNSUPPORTED_MARKER = "tool_choice"


class AnthropicBackend:
    """Backend using the Anthropic API with tool_choice for structured extraction."""

    # Flipped to False per instance the first time the model rejects a
    # forced tool_choice; reset by set_model().
    _forced_tool_choice: bool = True

    def __init__(self, budget: BudgetTracker, model: str = "claude-opus-4-6") -> None:
        try:
            import anthropic
        except ImportError as exc:
            raise ImportError(
                "The 'anthropic' package is required. Install with: pip install -e '.[cli]'"
            ) from exc

        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY environment variable is required.")

        self._client = anthropic.AsyncAnthropic(
            api_key=api_key,
            max_retries=3,
            timeout=600.0,
        )
        self._model = model
        self._budget = budget

    def set_model(self, model: str) -> None:
        self._model = model
        self._forced_tool_choice = True

    def _max_tokens_cap(self) -> int:
        return _MODEL_MAX_TOKENS.get(self._model, _DEFAULT_MAX_TOKENS_CAP)

    async def assess(
        self,
        schema: type[T],
        prompt: str,
        system: str,
        max_tokens: int = 32768,
    ) -> tuple[T, int, int]:
        """Call LLM with schema enforcement via tool_choice.

        On validation failure, feeds the error back to the LLM as a
        correction prompt so it can fix its output.
        """
        total_in = 0
        total_out = 0
        cap = self._max_tokens_cap()
        current_max = min(max_tokens, cap)
        last_error: ValidationError | None = None
        missed_tool_call = False

        for attempt in range(3):
            # On retry, augment prompt with the correction for the last failure
            effective_prompt = prompt
            if last_error is not None:
                correction = self._format_validation_correction(last_error)
                effective_prompt = f"{prompt}\n\n{correction}"
                logger.info("Retrying %s with validation feedback (attempt %d)",
                            schema.__name__, attempt + 1)
            elif missed_tool_call:
                effective_prompt = (
                    f"{prompt}\n\n{self._missed_tool_call_correction(schema.__name__)}"
                )
                logger.info("Retrying %s after response without a tool call (attempt %d)",
                            schema.__name__, attempt + 1)

            raw_input, stop_reason, in_tok, out_tok = await self._call_llm(
                schema, effective_prompt, system, current_max,
            )
            total_in += in_tok
            total_out += out_tok

            if stop_reason == "refusal":
                raise RuntimeError(f"Model refused to produce {schema.__name__}")

            if stop_reason == "max_tokens" and attempt < 2:
                new_max = min(current_max * 2, cap)
                if new_max > current_max:
                    current_max = new_max
                    continue

            if raw_input is None:
                # Under tool_choice "auto" the model can answer in text
                # without calling the tool.
                if attempt < 2:
                    missed_tool_call = True
                    last_error = None
                    continue
                raise RuntimeError(
                    f"No tool_use block found for {schema.__name__}"
                )
            missed_tool_call = False

            raw_input = self._coerce_fields(raw_input, schema)

            try:
                parsed = schema.model_validate(raw_input)
                return parsed, total_in, total_out
            except ValidationError as e:
                last_error = e
                if attempt < 2:
                    new_max = min(current_max * 2, cap)
                    if new_max > current_max:
                        current_max = new_max
                    continue
                raise

        raise RuntimeError(f"Failed to get valid {schema.__name__} after 3 attempts")

    @staticmethod
    def _missed_tool_call_correction(tool_name: str) -> str:
        return (
            "IMPORTANT: Your previous response did not call the "
            f"`{tool_name}` tool. Respond by calling `{tool_name}` exactly "
            "once with your complete answer as its input."
        )

    @staticmethod
    def _tool_instruction(tool_name: str) -> str:
        return (
            f"Deliver your answer by calling the `{tool_name}` tool exactly "
            "once, with the complete result as its input. Do not answer in "
            "plain text."
        )

    @staticmethod
    def _format_validation_correction(error: ValidationError) -> str:
        """Format a Pydantic ValidationError into a clear correction prompt.

        Tells the LLM exactly what fields failed validation and what types
        are expected, so it can fix its output on the next attempt.
        """
        lines = [
            "IMPORTANT: Your previous response failed schema validation. "
            "Please fix the following errors and try again:\n"
        ]
        for err in error.errors():
            loc = " -> ".join(str(p) for p in err["loc"])
            msg = err["msg"]
            typ = err["type"]
            inp = err.get("input")
            inp_preview = repr(inp)[:120] if inp is not None else "N/A"
            lines.append(
                f"  - Field '{loc}': {msg} (error type: {typ}). "
                f"You provided: {inp_preview}"
            )
        lines.append(
            "\nEnsure all fields match the required types exactly. "
            "Lists must be JSON arrays (not strings). "
            "Dictionaries must be JSON objects (not strings). "
            "String fields must be plain strings (not objects)."
        )
        return "\n".join(lines)

    @classmethod
    def _coerce_fields(cls, data, schema: type[BaseModel]):
        """Decode containers according to the requested model, before validation.

        Read Pydantic's validation schema because the JSON sent to the tool
        can omit accepted aliases and union members. Never mutate the schema
        or run a caller's validators to guess which branch to use.
        """
        definitions = {}
        array_types = {
            "list", "tuple", "tuple-positional", "tuple-variable", "set", "frozenset",
            "deque", "generator",
        }
        mapping_types = {"dict", "ordered-dict", "counter"}
        object_types = mapping_types | {"model-fields", "typed-dict", "dataclass-args"}
        # Strict Python validation requires an instance of each of these types.
        instance_types = (array_types | object_types) - {
            "list", "generator", "dict", "typed-dict", "model-fields",
        }
        scalar_types = {
            "str", "bytes", "literal", "enum", "lax-or-strict", "int", "float", "bool",
            "decimal", "date", "time", "datetime", "timedelta", "uuid", "none",
        }

        def alias_container(value, key):
            # A validation path can itself pass through encoded objects or
            # arrays. Decode only the ancestors needed to reach that path.
            if isinstance(value, str):
                array = isinstance(key, int)
                text = value.strip()
                if text.startswith("[" if array else "{"):
                    return decode(text, [({"type": "list" if array else "dict"}, {})])
            return value

        def lookup(value, alias, *, encoded=True):
            # Field aliases and discriminators both accept a key, a path, or
            # ordered alternative paths. Never index into a string as a list.
            if isinstance(alias, str):
                if isinstance(value, dict) and alias in value:
                    return (alias,), value[alias]
            elif isinstance(alias, list) and alias:
                paths = alias if isinstance(alias[0], list) else [alias]
                for path in paths:
                    item = value
                    for key in path:
                        if encoded:
                            item = alias_container(item, key)
                        if not isinstance(item, (dict, list)):
                            break
                        try:
                            item = item[key]
                        except (IndexError, KeyError, TypeError):
                            break
                    else:
                        return tuple(path), item
            return (), None

        def alternatives(node, value, config):
            kind = node["type"]
            config = node.get("config", config)
            if kind == "definitions":
                definitions.update((d["ref"], d) for d in node["definitions"])
                yield from alternatives(node["schema"], value, config)
            elif kind == "definition-ref":
                yield from alternatives(definitions[node["schema_ref"]], value, config)
            elif kind in ("union", "tagged-union"):
                choices = node["choices"]
                if kind == "tagged-union":
                    _, key = lookup(value, node["discriminator"])
                    if isinstance(key, (str, int)) and key in choices:
                        choices = [choices[key]]
                    else:
                        choices = choices.values()
                for child in choices:
                    # A union choice can carry a label for validation errors.
                    if isinstance(child, tuple):
                        child = child[0]
                    yield from alternatives(child, value, config)
            elif kind == "named-tuple" or (kind == "call" and hasattr(node["function"], "_fields")):
                # Pydantic accepts both positional and named inputs for a named tuple.
                if kind == "named-tuple":
                    fields = node["fields"]
                else:
                    fields = node["arguments_schema"]["arguments_schema"]
                yield {
                    "type": "tuple", "strict": False,
                    "items_schema": [f["schema"] for f in fields],
                }, config
                yield {
                    "type": "typed-dict",
                    "fields": {f["name"]: {**f, "type": "typed-dict-field"} for f in fields},
                }, config
            elif kind == "json-or-python":
                yield from alternatives(node["json_schema"], value, config)
            elif kind == "lax-or-strict":
                # Older Pydantic versions express an enum as a conversion
                # from a scalar. Its underlying str schema is too permissive.
                strict = node["strict_schema"]
                if isinstance(strict.get("python_schema", strict).get("cls"), EnumType):
                    yield node, config
                elif node.get("strict", config.get("strict")):
                    yield from alternatives(strict, value, config)
                else:
                    yield from alternatives(node["lax_schema"], value, config)
            elif kind == "nullable" and value is None:
                yield node, config
            elif "json_schema_input_schema" in node:
                yield from alternatives(node["json_schema_input_schema"], value, config)
            elif "schema" in node and kind != "json":
                # Models, defaults, nullable fields and validator wrappers.
                yield from alternatives(node["schema"], value, config)
            else:
                yield node, config

        def item_schema(node, index, length):
            items = node.get("items_schema")
            if isinstance(items, list):  # Positional or variadic tuple.
                repeat = node.get("variadic_item_index")
                if repeat is not None and index >= repeat:
                    index = max(repeat, index + len(items) - length)
                return items[index] if index < len(items) else node.get("extras_schema")
            return items

        def is_required(field):
            return field.get("required", field["schema"]["type"] != "default")

        def object_fields(node, value, config, *, check, encoded=True):
            if node["type"] in mapping_types:
                return [((key,), node.get("values_schema")) for key in value]

            by_alias = config.get("validate_by_alias", True)
            by_name = config.get("validate_by_name", config.get("populate_by_name", False))
            fields = []
            declared = node["fields"]
            if isinstance(declared, list):  # Dataclass arguments.
                declared = {f["name"]: f for f in declared}
            for name, field in declared.items():
                alias = field.get("validation_alias") if by_alias else None
                path, _ = lookup(value, alias if alias is not None else name, encoded=encoded)
                if not path and by_name and alias is not None:
                    path, _ = lookup(value, name)
                if path:
                    fields.append((path, field))
                elif check and is_required(field):
                    return None

            extra = node.get("extra_behavior", config.get("extra_fields_behavior"))
            if extra == "allow" or (check and extra == "forbid"):
                used = {path[0] for path, _ in fields}
                if extra == "forbid" and len(used) != len(value):
                    return None
                extras = node.get("extras_schema")
                fields.extend(((key,), extras) for key in value if key not in used)
            return fields

        def decode(text, nodes):
            def check(candidate, keys, checks=None):
                return matches_any(candidate, nodes, keys, checks)

            return cls._repair_json(text, check)

        def matches_any(value, nodes, keys, checks, path=(), encoded=True):
            # A rejected alternative must not leave required sibling offsets
            # or string checks behind for the next one.
            if len(nodes) == 1:
                node, config = nodes[0]
                return matches(value, node, config, keys, path, checks, encoded)
            for node, config in nodes:
                branch_keys = {}
                branch_checks = {} if checks is not None else None
                if matches(value, node, config, branch_keys, path, branch_checks, encoded):
                    keys.update(branch_keys)
                    if checks is not None:
                        checks.update(branch_checks)
                    return True
            return False

        def accepts_scalar(value, node, config):
            # Check built-in constraints only, never a caller's model or field validators.
            kind = node["type"]
            if kind in scalar_types:
                return SchemaValidator(node, config).isinstance_python(value)
            if kind == "json":
                if not isinstance(value, str):
                    return False
                try:
                    parsed = json.loads(value)
                except (ValueError, RecursionError):
                    return False
                return matches(parsed, node.get("schema"), config, {}, encoded=False)
            return kind == "any" or not isinstance(value, (dict, list))

        def fits_container(value, node, config):
            kind = node["type"]
            if not isinstance(value, dict if kind in object_types else list):
                return False
            minimum = node.get("min_length") or 0
            maximum = node.get("max_length")
            # Limits apply after coercing keys or set items and removing
            # duplicates. Leave nested values and caller validators alone.
            if kind in mapping_types:
                key = node.get("keys_schema")
                if key and key["type"] in scalar_types:
                    shape = {**node, "type": "dict", "values_schema": {"type": "any"}}
                    return SchemaValidator(shape, config).isinstance_python(value)
                if key and not all(matches(k, key, config, {}) for k in value):
                    return False
            if kind in ("set", "frozenset") and (minimum or maximum is not None):
                items = node.get("items_schema")
                if items is None or items["type"] in scalar_types:
                    return SchemaValidator(node, config).isinstance_python(value)
            return minimum <= len(value) and (maximum is None or len(value) <= maximum)

        def matches(value, node, config, keys, path=(), checks=None, encoded=True):
            """Check structure and scalar constraints without running caller validators."""
            if node is None:
                return True
            if checks is not None:
                # A longer quoted token may have swallowed a sibling. Test
                # that token against the same schema as the shorter one.
                checks[path] = lambda token: matches(token, node, config, {})
            options = list(alternatives(node, value, config))
            if len(options) > 1 and isinstance(value, (dict, list)):
                return matches_any(value, options, keys, checks, path, encoded)
            for option, settings in options:
                kind = option["type"]
                if kind not in object_types and kind not in array_types:
                    if accepts_scalar(value, option, settings):
                        return True
                    continue
                if kind in instance_types and option.get("strict", settings.get("strict")):
                    continue
                if isinstance(value, str) and encoded:
                    text = value.strip()
                    if text.startswith("{" if kind in object_types else "["):
                        parsed = decode(text, [(option, settings)])
                        if parsed is not None and matches(parsed, option, settings, {}):
                            return True
                    continue

                if not fits_container(value, option, settings):
                    continue
                minimum = option.get("min_length") or 0
                if kind in object_types:
                    fields = object_fields(option, value, settings, check=True, encoded=encoded)
                    if fields is None:
                        continue
                    # Keep collecting sibling checks even when a caller's
                    # before-validator still needs to convert an earlier value.
                    valid = True
                    for parts, child in fields:
                        item = value
                        location = path
                        for part in parts:
                            item = alias_container(item, part)
                            if isinstance(item, list) and part < 0:
                                part += len(item)
                            location += (part,)
                            item = item[part]
                        if minimum == len(value) or (
                            child is not None
                            and child["type"] in (
                                "model-field", "typed-dict-field", "dataclass-field",
                            )
                            and is_required(child)
                        ):
                            keys[location] = "required"
                        elif kind in mapping_types:
                            keys[location] = "entry"
                        else:
                            keys[location] = "optional"
                        if not matches(item, child, settings, keys, location, checks, encoded):
                            valid = False
                            if checks is None:
                                break
                    if valid:
                        return True
                else:
                    items = option.get("items_schema")
                    if isinstance(items, list):
                        required = sum(item["type"] != "default" for item in items)
                        if option.get("variadic_item_index") is not None:
                            required -= 1
                        elif len(value) > len(items) and "extras_schema" not in option:
                            continue
                        minimum = max(minimum, required)
                        if len(value) < minimum:
                            continue
                    if len(value) == minimum:
                        for i in range(1, minimum):
                            keys[path + (i,)] = "required"
                    valid = True
                    for i, item in enumerate(value):
                        child = item_schema(option, i, len(value))
                        if not matches(item, child, settings, keys, path + (i,), checks, encoded):
                            valid = False
                            if checks is None:
                                break
                    if valid:
                        return True
            return False

        def walk_paths(value, paths, prepared=()):
            # Resolve a parent before any aliases into its children, regardless
            # of field order. Negative indices can refer to the same list item.
            grouped = {}
            for path, nodes in paths.items():
                key = path[0]
                if isinstance(value, list) and key < 0:
                    key += len(value)
                grouped.setdefault(key, {}).setdefault(path[1:], []).extend(nodes)

            result = value.copy()
            for key, children in grouped.items():
                direct = children.pop((), ())
                item = value[key]
                if direct and key not in prepared:
                    item = walk(item, direct)
                if direct and children:
                    # A required alias can force a container even if the
                    # parent also permits text. Optional paths cannot.
                    children = {
                        path: nodes for path, nodes in children.items()
                        if lookup(
                            item, list(path), encoded=any(is_required(n) for n, _ in nodes),
                        )[0]
                    }
                if children:
                    container = alias_container(item, next(iter(children))[0])
                    if isinstance(container, (list, dict)):
                        nested = walk_paths(container, children)
                        # An optional alias cannot invalidate a declared field.
                        if not direct or any(
                            matches(nested, n, c, {}, encoded=False) for n, c in direct
                        ):
                            item = nested
                result[key] = item
            return result

        def walk_container(value, options):
            if isinstance(value, list):
                return [
                    walk(item, [(item_schema(n, i, len(value)), c) for n, c in options])
                    for i, item in enumerate(value)
                ]

            def collect(row):
                fields = {}
                for node, config in options:
                    for path, child in object_fields(node, row, config, check=False):
                        fields.setdefault(path, []).append((child, config))
                return fields

            fields = collect(value)
            # A typed parent can resolve ambiguous delimiters differently
            # from a bare dict. Choose aliases using its actual field names.
            parents = {p[0] for p in fields if len(p) > 1 and (p[0],) in fields}
            if parents:
                value = value.copy()
                for key in parents:
                    value[key] = walk(value[key], fields[(key,)])
                fields = collect(value)
            return walk_paths(value, fields, parents)

        def walk(value, nodes):
            if not isinstance(value, (str, list, dict)) or any(n is None for n, _ in nodes):
                return value
            options = [
                opt for node, config in nodes for opt in alternatives(node, value, config)
            ]
            if any(n["type"] == "any" for n, _ in options):
                return value

            if isinstance(value, str):
                text = value.strip()
                if not text.startswith(("[", "{")):
                    return value
                kinds = array_types if text.startswith("[") else object_types
                if not any(n["type"] in kinds for n, _ in options):
                    return value
                for node, config in options:
                    if node["type"] in scalar_types or node["type"] == "json":
                        if accepts_scalar(value, node, config):
                            return value
                parsed = decode(text, nodes)
                return walk(parsed, nodes) if parsed is not None else value

            kinds = array_types if isinstance(value, list) else object_types
            containers = [(n, c) for n, c in options if n["type"] in kinds]
            if not containers:
                return value
            if len(containers) == 1:
                return walk_container(value, containers)

            # Preserve text across viable alternatives, but don't combine
            # permissions from branches that disagree on which child is text.
            viable = [(n, c) for n, c in containers if matches(value, n, c, {})]
            result = walk_container(value, viable or containers)
            if len(viable) > 1 and not any(
                matches(result, n, c, {}, encoded=False) for n, c in viable
            ):
                return walk_container(value, viable[:1])
            return result

        result = walk(data, [(schema.__pydantic_core_schema__, {})])
        # run_decomposition declares bare component dicts but passes children
        # directly to DecompositionNode. Only that caller requires a list here.
        if (schema.__module__, schema.__name__) == ("pact.decomposer", "DecomposeResponse"):
            from pydantic import TypeAdapter

            from pact.schemas import DecompositionNode

            components = result.get("components") if isinstance(result, dict) else None
            if isinstance(components, list):
                children = TypeAdapter(DecompositionNode.model_fields["children"].annotation)
                for row in components:
                    if isinstance(row, dict) and "children" in row:
                        row["children"] = walk(row["children"], [(children.core_schema, {})])
        return result

    @staticmethod
    def _repair_json(s: str, matches):
        """Parse a container, tolerating trailing commas and mixed delimiters."""
        try:
            return json.loads(s)
        except RecursionError:
            return None
        except ValueError:
            pass

        # In a mixed-quote reply, match each key up to its own colon, even
        # when the model containing it is nested inside a dictionary.
        # Raw control characters can separate tokens but cannot occur in JSON strings.
        double = r'"(?:\\.|[^"\\\x00-\x1f])*"'
        single = r"'(?:\\.|[^'\\\x00-\x1f])*'"
        mixed = r"""["'](?:\\.|[^"'\\\x00-\x1f])*["']"""
        key = re.compile(f"(?:{mixed}|{double}|{single})" + r"(?=\s*:)")
        whole_key = re.compile(f"(?:{double}|{single})" + r"(?=\s*:)")
        mismatched = r'''"(?:\\.|[^"\\\x00-\x1f])*?'|'(?:\\.|[^'\\\x00-\x1f])*?"'''
        punctuation = re.compile(r"""[{}\[\],:'"]""")
        trailing = re.compile(r",\s*(?=[}\]])")

        def escape(match):
            # A word-internal apostrophe is literal. In a stringified
            # child, \' can stand for \" around a key. Keep its escape.
            if match[0] == r"\'":
                start, end = match.span()
                text = match.string
                if not text.lstrip().startswith(("{", "[")):
                    return "'"
                if text[start - 1:start].isalnum() and text[end:end + 1].isalnum():
                    return "'"
                return r'\"'
            return r'\"' if match[0] == '"' else match[0]

        def normalize(quoted):
            return '"' + re.sub(r'\\.|"', escape, quoted[0][1:-1]) + '"'

        # A provisional parse gives each key its own colon. Keep the
        # offsets of required fields so a balanced value cannot consume
        # a sibling key or the next object in a collection.
        short = re.compile(f"(?:{mixed}|{double}|{single}|{mismatched})" + r"(?=\s*[,}\]])")
        balanced = re.compile(f"(?:{double}|{single}|{mixed}|{mismatched})" + r"(?=\s*[,}\]])")

        def repair(pattern, literal_keys, positions, select):
            parts = []
            json_key = False
            # An integer is an array index, None means the next object key.
            stack = []
            pos = 0
            while match := punctuation.search(s, pos):
                start = match.start()
                parts.append(s[pos:start])
                pos = match.end()
                token = match[0]
                if token in ("'", '"'):
                    expect_key = bool(stack) and stack[-1] is None
                    quoted = (key if expect_key else pattern).match(s, start)
                    if quoted is None:
                        return None
                    if expect_key and quoted[0][-1] != token:
                        whole = whole_key.match(s, start)
                        if whole and (
                            literal_keys is None
                            or (*stack[:-1], json.loads(normalize(whole))) in literal_keys
                        ):
                            quoted = whole
                    elif not expect_key and select is not None:
                        quoted = select(quoted, tuple(stack), json_key)
                    token = normalize(quoted)
                    if expect_key:
                        json_key = quoted[0][0] == quoted[0][-1] == '"'
                        stack[-1] = json.loads(token)
                        if positions is not None:
                            positions.append((tuple(stack), start))
                    pos = quoted.end()
                elif token in "{[":
                    stack.append(None if token == "{" else 0)
                elif token in "}]":
                    if not stack:
                        return None
                    stack.pop()
                elif token == ",":
                    if trailing.match(s, start):
                        continue
                    if stack and isinstance(stack[-1], int):
                        stack[-1] += 1
                        if positions is not None:
                            positions.append((tuple(stack), start))
                    elif stack:
                        stack[-1] = None
                parts.append(token)
            parts.append(s[pos:])
            return json.loads("".join(parts))

        def candidate(pattern, literal_keys, positions=None, select=None):
            try:
                return repair(pattern, literal_keys, positions, select)
            except (ValueError, RecursionError):
                return None

        def choose(literal_keys):
            positions = []
            fields = {}
            checks = {}
            split = candidate(short, literal_keys, positions)
            complete = split is not None and matches(split, fields, checks)
            # Offsets arrive in source order. Look for siblings at the same
            # depth, excluding quoted punctuation inside nested containers.
            counts = Counter(path for path, _ in positions)
            boundaries = {}
            for path, offset in positions:
                unique = counts[path] == 1
                if not unique or path in fields:
                    boundaries.setdefault(len(path), []).append((offset, unique, fields.get(path)))

            def select(quoted, path, json_key):
                shorter = short.match(s, quoted.start())
                if shorter.end() >= quoted.end():
                    return quoted
                offsets = boundaries.get(len(path), ())
                left = bisect_left(offsets, (quoted.start(),))
                right = bisect_left(offsets, (quoted.end(),))
                crossed = offsets[left:right]
                # Protect literals from apparent duplicate keys. For a
                # repeated entry, only the type check below can justify
                # splitting it and keeping the last value.
                if any(not unique for _, unique, _ in crossed):
                    if not complete or (fields.get(path) != "entry" and counts[path] == 1):
                        return quoted
                elif any(role == "required" for _, _, role in crossed):
                    return shorter
                elif crossed:
                    # Keep a complete JSON key/value pair intact. A broken
                    # delimiter can otherwise join two separate entries.
                    if fields.get(path) == "entry" and not (json_key and quoted[0][0] == '"'):
                        return shorter
                    if fields.get(path) == "required" and quoted[0][0] == "'":
                        return shorter
                check = checks.get(path)
                if check and not check(json.loads(normalize(quoted))):
                    if complete or check(json.loads(normalize(shorter))):
                        return shorter
                return quoted

            result = candidate(balanced, literal_keys, select=select)
            if result is not None and matches(result, {}):
                return result, True
            if complete and len(counts) == len(positions):
                return split, True
            return result, False

        # Try trailing commas alone first. Keep literal mapping keys and
        # aliases, but don't let a trailing comma mask joined model keys.
        keys = {}
        if trailing.search(s):
            fixed = re.sub(f"({double})|{trailing.pattern}", r"\1", s)
            try:
                parsed = json.loads(fixed)
            except (ValueError, RecursionError):
                pass
            else:
                if not re.search(r"'\s*:", s):
                    return parsed
                matches(parsed, keys)
                positions = []
                result = candidate(balanced, keys, positions)
                recognized = {}
                if result is None or not matches(result, recognized):
                    return parsed
                counts = Counter(path for path, _ in positions)
                for path, start in positions:
                    quoted = key.match(s, start)
                    if quoted and quoted[0][0] != quoted[0][-1]:
                        if counts[path] > 1 or path not in recognized:
                            return parsed
                return result

        result, valid = choose(keys)
        if valid:
            return result

        # A mapping key or alias may itself contain a colon. Use a parse
        # with whole keys only to identify the paths accepted by the schema.
        whole = candidate(balanced, None)
        if whole is not None:
            matches(whole, keys)
            if keys:
                alternate, valid = choose(keys)
                if valid:
                    return alternate
        return result

    async def _call_llm(
        self,
        schema: type[T],
        prompt: str,
        system: str,
        max_tokens: int,
        stall_timeout: float = 300.0,
    ) -> tuple[dict | None, str, int, int]:
        """Call LLM with streaming progress detection.

        Uses streaming so we can distinguish a stalled connection
        (no events for stall_timeout seconds) from a legitimately
        long generation that's actively producing tokens.
        """
        tool_name = schema.__name__
        tool_schema = schema.model_json_schema()
        tool_schema.pop("title", None)

        try:
            message = await self._stream_with_stall_detection(
                tool_name, tool_schema, schema.__doc__ or f"Extract {tool_name}",
                prompt, system, max_tokens, stall_timeout,
            )
        except asyncio.TimeoutError:
            logger.error(
                "Anthropic API stalled (no progress for %.0fs) for %s",
                stall_timeout, tool_name,
            )
            raise RuntimeError(
                f"Anthropic API stalled (no progress for {stall_timeout:.0f}s) for {tool_name}"
            )

        in_tok = message.usage.input_tokens
        out_tok = message.usage.output_tokens
        stop_reason = message.stop_reason or ""

        if not self._budget.record_tokens(in_tok, out_tok):
            raise BudgetExceeded(f"Budget exceeded after {in_tok}+{out_tok} tokens")

        for block in message.content:
            if block.type == "tool_use" and block.name == tool_name:
                return block.input, stop_reason, in_tok, out_tok

        return None, stop_reason, in_tok, out_tok

    async def _stream_with_stall_detection(
        self,
        tool_name: str,
        tool_schema: dict,
        tool_description: str,
        prompt: str,
        system: str,
        max_tokens: int,
        stall_timeout: float,
    ):
        """Stream a response, raising TimeoutError if no event arrives within stall_timeout.

        Unlike a hard timeout on the full request, this only fires when the
        connection goes silent — a 10-minute generation that's actively
        streaming tokens will never trigger it.
        """
        # Optional register normalization via Transmogrifier
        try:
            from transmogrifier.core import Transmogrifier
            from transmogrifier.system_prompts import inject_system_prompt
            _transmog = Transmogrifier()
            result = _transmog.translate(prompt, model=self._model)
            prompt = result.output_text
            if result.system_prompt:
                system = inject_system_prompt(system, result.system_prompt)
        except ImportError:
            pass
        except Exception:
            pass

        return await self._stream_tool_call(
            tool_name, tool_schema, tool_description,
            system, prompt, max_tokens, stall_timeout,
        )

    async def _stream_tool_call(
        self,
        tool_name: str,
        tool_schema: dict,
        tool_description: str,
        system: str | list[dict],
        user_content: str | list[dict],
        max_tokens: int,
        stall_timeout: float,
    ):
        """Stream one tool-extraction request and return the final message.

        Sends a forced tool_choice until the model rejects it, then retries
        with tool_choice "auto" and a system instruction naming the tool.
        Raises asyncio.TimeoutError if no event arrives within stall_timeout.
        """
        import anthropic

        tool = {
            "name": tool_name,
            "description": tool_description,
            "input_schema": tool_schema,
        }
        # Request-local: a concurrent request may flip the instance flag
        # while this one is in flight.
        forced = self._forced_tool_choice
        while True:
            if forced:
                request_system = system
                tool_choice = {"type": "tool", "name": tool_name}
            else:
                instruction = self._tool_instruction(tool_name)
                if isinstance(system, str):
                    request_system = f"{system}\n\n{instruction}"
                else:
                    request_system = [*system, {"type": "text", "text": instruction}]
                tool_choice = {"type": "auto", "disable_parallel_tool_use": True}

            try:
                async with self._client.messages.stream(
                    model=self._model,
                    max_tokens=max_tokens,
                    system=request_system,
                    messages=[{"role": "user", "content": user_content}],
                    tools=[tool],
                    tool_choice=tool_choice,
                ) as stream:
                    aiter = stream.__aiter__()
                    while True:
                        try:
                            await asyncio.wait_for(aiter.__anext__(), timeout=stall_timeout)
                        except StopAsyncIteration:
                            break
                        except asyncio.TimeoutError:
                            raise asyncio.TimeoutError()

                return await stream.get_final_message()
            except anthropic.BadRequestError as exc:
                if not forced or _TOOL_CHOICE_UNSUPPORTED_MARKER not in str(exc):
                    raise
                if self._forced_tool_choice:
                    logger.info(
                        "%s rejected forced tool_choice; using tool_choice auto",
                        self._model,
                    )
                self._forced_tool_choice = False
                forced = False

    # ── Prompt caching helpers ──────────────────────────────────────────

    _CACHE_MIN_CHARS = 300
    _CACHE_MIN_SYSTEM_CHARS = 4  # system prompts are almost always reused

    def _build_system_blocks(self, system: str, *, cache: bool = False) -> list[dict]:
        """Convert system string to content block list.

        If *cache* is True and the text is long enough, the block gets
        ``cache_control: {"type": "ephemeral"}``.  Very short system
        strings (< 4 chars) skip cache_control since the overhead is
        not worthwhile.
        """
        block: dict = {"type": "text", "text": system}
        if cache and len(system) >= self._CACHE_MIN_SYSTEM_CHARS:
            block["cache_control"] = {"type": "ephemeral"}
        return [block]

    def _build_user_blocks(
        self, cache_prefix: str, prompt: str
    ) -> str | list[dict]:
        """Build user content: prefix block (optionally cached) + dynamic prompt.

        Returns a plain string when there is no prefix, avoiding unnecessary
        overhead.
        """
        if not cache_prefix:
            return prompt

        prefix_block: dict = {"type": "text", "text": cache_prefix}
        if len(cache_prefix) >= self._CACHE_MIN_CHARS:
            prefix_block["cache_control"] = {"type": "ephemeral"}

        prompt_block: dict = {"type": "text", "text": prompt}
        return [prefix_block, prompt_block]

    # ── Cached LLM call ──────────────────────────────────────────────

    async def _call_llm_cached(
        self,
        schema: type[T],
        prompt: str,
        system: str,
        cache_prefix: str,
        max_tokens: int,
        stall_timeout: float = 300.0,
    ) -> tuple[dict | None, str, int, int]:
        """Like _call_llm but sends system + cache_prefix with cache_control."""
        # Optional register normalization via Transmogrifier
        try:
            from transmogrifier.core import Transmogrifier
            from transmogrifier.system_prompts import inject_system_prompt
            _transmog = Transmogrifier()
            result = _transmog.translate(prompt, model=self._model)
            prompt = result.output_text
            if result.system_prompt:
                system = inject_system_prompt(system, result.system_prompt)
        except ImportError:
            pass
        except Exception:
            pass

        tool_name = schema.__name__
        tool_schema = schema.model_json_schema()
        tool_schema.pop("title", None)

        system_blocks = self._build_system_blocks(system, cache=True)
        user_content = self._build_user_blocks(cache_prefix, prompt)

        try:
            message = await self._stream_tool_call(
                tool_name, tool_schema, schema.__doc__ or f"Extract {tool_name}",
                system_blocks, user_content, max_tokens, stall_timeout,
            )
        except asyncio.TimeoutError:
            logger.error(
                "Anthropic API stalled (no progress for %.0fs) for %s",
                stall_timeout, tool_name,
            )
            raise RuntimeError(
                f"Anthropic API stalled (no progress for {stall_timeout:.0f}s) for {tool_name}"
            )

        in_tok = message.usage.input_tokens
        out_tok = message.usage.output_tokens
        stop_reason = message.stop_reason or ""

        # Record cache metrics
        cache_creation = getattr(message.usage, 'cache_creation_input_tokens', 0) or 0
        cache_read = getattr(message.usage, 'cache_read_input_tokens', 0) or 0
        if cache_creation or cache_read:
            self._budget.record_cache_tokens(cache_creation, cache_read)

        if not self._budget.record_tokens(in_tok, out_tok):
            raise BudgetExceeded(f"Budget exceeded after {in_tok}+{out_tok} tokens")

        for block in message.content:
            if block.type == "tool_use" and block.name == tool_name:
                return block.input, stop_reason, in_tok, out_tok

        return None, stop_reason, in_tok, out_tok

    # ── Public cached assess ─────────────────────────────────────────

    async def assess_with_cache(
        self,
        schema: type[T],
        prompt: str,
        system: str,
        cache_prefix: str = "",
        max_tokens: int = 32768,
    ) -> tuple[T, int, int]:
        """Like assess() but marks system + cache_prefix for prompt caching.

        On validation failure, feeds the error back to the LLM as a
        correction prompt so it can fix its output.
        """
        total_in = 0
        total_out = 0
        cap = self._max_tokens_cap()
        current_max = min(max_tokens, cap)
        last_error: ValidationError | None = None
        missed_tool_call = False

        for attempt in range(3):
            effective_prompt = prompt
            if last_error is not None:
                correction = self._format_validation_correction(last_error)
                effective_prompt = f"{prompt}\n\n{correction}"
                logger.info("Retrying %s with validation feedback (attempt %d)",
                            schema.__name__, attempt + 1)
            elif missed_tool_call:
                effective_prompt = (
                    f"{prompt}\n\n{self._missed_tool_call_correction(schema.__name__)}"
                )
                logger.info("Retrying %s after response without a tool call (attempt %d)",
                            schema.__name__, attempt + 1)

            raw_input, stop_reason, in_tok, out_tok = await self._call_llm_cached(
                schema, effective_prompt, system, cache_prefix, current_max,
            )
            total_in += in_tok
            total_out += out_tok

            if stop_reason == "refusal":
                raise RuntimeError(f"Model refused to produce {schema.__name__}")

            if stop_reason == "max_tokens" and attempt < 2:
                new_max = min(current_max * 2, cap)
                if new_max > current_max:
                    current_max = new_max
                    continue

            if raw_input is None:
                # Under tool_choice "auto" the model can answer in text
                # without calling the tool.
                if attempt < 2:
                    missed_tool_call = True
                    last_error = None
                    continue
                raise RuntimeError(
                    f"No tool_use block found for {schema.__name__}"
                )
            missed_tool_call = False

            raw_input = self._coerce_fields(raw_input, schema)

            try:
                parsed = schema.model_validate(raw_input)
                return parsed, total_in, total_out
            except ValidationError as e:
                last_error = e
                if attempt < 2:
                    new_max = min(current_max * 2, cap)
                    if new_max > current_max:
                        current_max = new_max
                    continue
                raise

        raise RuntimeError(f"Failed to get valid {schema.__name__} after 3 attempts")

    async def close(self) -> None:
        await self._client.close()
