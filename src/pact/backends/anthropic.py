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
            "list", "tuple", "tuple-positional", "tuple-variable", "set", "frozenset", "deque",
        }
        object_types = {"model-fields", "typed-dict", "dict"}

        def lookup(value, alias):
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
            elif kind == "json-or-python":
                yield from alternatives(node["json_schema"], value, config)
            elif kind == "lax-or-strict":
                # Older Pydantic versions express an enum as a conversion
                # from a scalar. Its underlying str schema is too permissive.
                strict = node["strict_schema"]
                if isinstance(strict.get("python_schema", strict).get("cls"), EnumType):
                    yield node, config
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

        def object_fields(node, value, config, *, check):
            if node["type"] == "dict":
                return [((key,), node.get("values_schema")) for key in value]

            by_alias = config.get("validate_by_alias", True)
            by_name = config.get("validate_by_name", config.get("populate_by_name", False))
            fields = []
            for name, field in node["fields"].items():
                alias = field.get("validation_alias") if by_alias else None
                path, item = lookup(value, alias if alias is not None else name)
                if not path and by_name and alias is not None:
                    path, item = lookup(value, name)

                # Reject impossible union branches and ambiguous repairs
                # that lose a required field or contradict a Literal tag.
                if not path:
                    if check and is_required(field):
                        return None
                    continue
                if check and all(
                    opt["type"] == "literal" and item not in opt["expected"]
                    for opt, _ in alternatives(field, item, config)
                ):
                    return None
                fields.append((path, field))

            if node.get("extra_behavior", config.get("extra_fields_behavior")) == "allow":
                extras = node.get("extras_schema")
                used = {path[0] for path, _ in fields}
                fields.extend(((key,), extras) for key in value if key not in used)
            return fields

        def matches(value, node, config, keys, path=()):
            """Check structure and map recognized input paths to whether they are required."""
            # Leave caller validators and stringified children to the normal walk.
            if node is None or isinstance(value, str):
                return True
            for option, settings in alternatives(node, value, config):
                kind = option["type"]
                minimum = option.get("min_length") or 0
                if isinstance(value, (list, dict)) and len(value) < minimum:
                    continue
                if kind in object_types:
                    if not isinstance(value, dict):
                        continue
                    fields = object_fields(option, value, settings, check=True)
                    if fields is None:
                        continue
                    for parts, child in fields:
                        item = value
                        location = path
                        for part in parts:
                            if isinstance(item, list) and part < 0:
                                part += len(item)
                            location += (part,)
                            item = item[part]
                        keys[location] = minimum == len(value) or (
                            child is not None
                            and child["type"] in ("model-field", "typed-dict-field")
                            and is_required(child)
                        )
                        if not matches(item, child, settings, keys, location):
                            break
                    else:
                        return True
                elif kind in array_types:
                    if not isinstance(value, list):
                        continue
                    items = option.get("items_schema")
                    if isinstance(items, list):
                        required = len(items)
                        if option.get("variadic_item_index") is not None:
                            required -= 1
                        minimum = max(minimum, required)
                        if len(value) < minimum:
                            continue
                    if len(value) == minimum:
                        for i in range(1, minimum):
                            keys[path + (i,)] = True
                    if all(
                        matches(item, item_schema(option, i, len(value)), settings, keys, path + (i,))
                        for i, item in enumerate(value)
                    ):
                        return True
                elif kind == "any" or (kind != "str" and not isinstance(value, (dict, list))):
                    return True
            return False

        def walk(value, nodes, remaining=()):
            # Only copy the ancestors selected by a nested validation alias.
            if remaining:
                if not isinstance(value, (dict, list)):
                    return value
                result = value.copy()
                key = remaining[0]
                result[key] = walk(value[key], nodes, remaining[1:])
                return result

            if not isinstance(value, (str, list, dict)) or any(n is None for n, _ in nodes):
                return value
            options = [
                opt for node, config in nodes for opt in alternatives(node, value, config)
            ]
            if any(n["type"] == "any" for n, _ in options):
                return value

            arrays = [(n, c) for n, c in options if n["type"] in array_types]
            objects = [(n, c) for n, c in options if n["type"] in object_types]
            if isinstance(value, str):
                if not (arrays or objects):
                    return value
                text = value.strip()
                if not text.startswith(("[", "{")):
                    return value
                # Check only scalar schemas, keeping the enclosing model's
                # settings (e.g. strict enums). Never validate a whole branch.
                for node, config in options:
                    if node["type"] == "json":
                        return value
                    if node["type"] in ("str", "bytes", "literal", "enum", "lax-or-strict"):
                        if SchemaValidator(node, config).isinstance_python(value):
                            return value
                parsed = cls._repair_json(
                    text, lambda candidate, keys: any(
                        matches(candidate, n, c, keys) for n, c in nodes
                    ),
                )
                if parsed is not None:
                    return walk(parsed, nodes)
            elif isinstance(value, list) and arrays:
                return [
                    walk(item, [(item_schema(n, i, len(value)), c) for n, c in arrays])
                    for i, item in enumerate(value)
                ]
            elif isinstance(value, dict) and objects:
                fields = {}
                for node, config in objects:
                    children = object_fields(node, value, config, check=len(objects) > 1)
                    for path, child in children or ():
                        fields.setdefault(path, []).append((child, config))

                result = value.copy()
                for path, children in fields.items():
                    key = path[0]
                    result[key] = walk(result[key], children, path[1:])
                return result
            return value

        return walk(data, [(schema.__pydantic_core_schema__, {})])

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
        double = r'"(?:\\.|[^"\\])*"'
        single = r"'(?:\\.|[^'\\])*'"
        mixed = r"""["'](?:\\.|[^"'\\])*["']"""
        key = re.compile(f"(?:{mixed}|{double}|{single})" + r"(?=\s*:)")
        whole_key = re.compile(f"(?:{double}|{single})" + r"(?=\s*:)")
        mismatched = r'''"(?:\\.|[^"\\])*?'|'(?:\\.|[^'\\])*?"'''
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

        def repair(pattern, literal_keys, positions, boundaries):
            parts = []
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
                    elif not expect_key and boundaries:
                        offsets = boundaries.get(len(stack), ())
                        left = bisect_left(offsets, (start,))
                        right = bisect_left(offsets, (quoted.end(),))
                        if left < right and all(unique for _, unique in offsets[left:right]):
                            quoted = short.match(s, start)
                    token = normalize(quoted)
                    if expect_key:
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

        def candidate(pattern, literal_keys, positions=None, boundaries=None):
            try:
                return repair(pattern, literal_keys, positions, boundaries)
            except (ValueError, RecursionError):
                return None

        def choose(literal_keys):
            positions = []
            fields = {}
            split = candidate(short, literal_keys, positions)
            complete = split is not None and matches(split, fields)
            # Offsets arrive in source order. Only split a balanced value
            # to recover a required sibling at the same depth, and never
            # if that would overwrite another key.
            counts = Counter(path for path, _ in positions)
            boundaries = {}
            for path, offset in positions:
                unique = counts[path] == 1
                if not unique or fields.get(path):
                    boundaries.setdefault(len(path), []).append((offset, unique))
            result = candidate(balanced, literal_keys, boundaries=boundaries)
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
