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
from enum import Enum, EnumType
from inspect import getattr_static
from math import inf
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
    def _coerce_fields(cls, data, model: type[BaseModel]):
        """Repair encoded containers using Pydantic's resolved input shapes.

        The core schema already resolves type aliases and describes the fields
        of models, dataclasses and TypedDicts. Only model_validate should run
        their validators, including when choosing between union alternatives.
        """
        schema = model.__pydantic_core_schema__
        refs = {item["ref"]: item for item in schema.get("definitions", [])}
        if schema["type"] == "definitions":
            schema = schema["schema"]
        result, _ = cls._coerce_value(data, schema, refs)

        # run_decomposition's local response declares components as list[dict],
        # but its component links are lists of IDs. Leave other free-form
        # dictionary values (including names and descriptions) as supplied.
        if (
            model.__module__ == "pact.decomposer" and model.__name__ == "DecomposeResponse"
            and isinstance(result, dict) and isinstance(result.get("components"), list)
        ):
            for component in result["components"]:
                if not isinstance(component, dict):
                    continue
                for key in ("children", "dependencies"):
                    if key in component:
                        component[key], _ = cls._coerce_value(
                            component[key], {"type": "list"}, refs,
                        )
        return result

    @classmethod
    def _coerce_value(cls, data, schema: dict, refs: dict, config=None, check: bool = False):
        """Return the value and number of decodes, or infinity for a shape mismatch."""
        kind = schema["type"]
        if kind == "definition-ref":
            return cls._coerce_value(data, refs[schema["schema_ref"]], refs, config, check)
        if kind == "json-or-python":
            return cls._coerce_value(data, schema["json_schema"], refs, config, check)
        if kind == "lax-or-strict":
            return cls._coerce_value(data, schema["lax_schema"], refs, config, check)
        if "json_schema_input_schema" in schema:
            return cls._coerce_value(data, schema["json_schema_input_schema"], refs, config, check)
        if kind == "nullable" and data is None:
            return data, 0
        if kind in (
            "model", "dataclass", "default", "nullable", "custom-error",
            "function-before", "function-after", "function-wrap",
        ):
            config = schema.get("config", config)
            return cls._coerce_value(data, schema["schema"], refs, config, check)

        # Only union choices need a fit check. Let Pydantic check built-in
        # shapes as a whole, including constraints, key conversions and tuple
        # lengths. User callbacks must run only in the final model_validate.
        if check and cls._builtin_shape(schema):
            candidate, count = cls._coerce_value(data, schema, refs, config)
            if not SchemaValidator(schema, config).isinstance_python(candidate):
                count = inf
            return candidate, count

        if check and kind == "json":
            # For Json[T] with user-defined types, check only the shape of T.
            try:
                inner = json.loads(data)
            except (TypeError, ValueError, RecursionError):
                return data, inf
            _, count = cls._coerce_value(inner, schema["schema"], refs, config, check)
            return data, 0 if count == 0 else inf

        if kind in ("union", "tagged-union"):
            # Prefer a shape that accepts the original text. If the outer
            # container is encoded, preserve as much of its contents as possible.
            choices = schema["choices"]
            if kind == "tagged-union":
                choices = choices.values()
            best, changes = data, inf
            for choice in choices:
                if isinstance(choice, tuple):  # (schema, branch label)
                    choice = choice[0]
                candidate, count = cls._coerce_value(data, choice, refs, config, check=True)
                if count < changes:
                    best, changes = candidate, count
                    if not changes:
                        break
            return best, changes

        if kind == "enum":
            if not check and schema.get("sub_type"):
                return data, 0
            if check and schema.get("strict", (config or {}).get("strict", False)):
                return data, 0 if isinstance(data, schema["cls"]) else inf
            value, count = cls._coerce_enum(data, [item.value for item in schema["members"]])
            # Pydantic handles scalar conversions during the built-in fit check.
            return value, count if check or count != inf else 0

        record = kind in ("model-fields", "dataclass-args", "typed-dict")
        mapping = kind in ("dict", "ordered-dict", "frozendict", "counter")
        array = kind in ("list", "tuple", "named-tuple", "set", "frozenset", "generator", "deque")
        if not (record or mapping or array):
            return data, 0 if not check or cls._matches_scalar(data, schema) else inf

        encoded = isinstance(data, str)
        value = cls._repair_json(data.strip()) if encoded else data
        if kind == "generator" and isinstance(value, dict):
            # Iterable fields also accept a mapping and iterate over its keys.
            return value.copy(), int(encoded)
        if kind == "named-tuple" and isinstance(value, dict):
            # Pydantic accepts named arguments as well as positional arrays.
            record, array = True, False
        if not isinstance(value, list if array else dict):
            # Let validation see a decoded but wrong-shaped container. For
            # example, ContractTestSuite treats unparsed test_cases text as [].
            return (data if value is None else value), inf
        changes = int(encoded)

        if record:
            config = schema.get("config", config) or {}
            result, count = cls._coerce_model(value, schema, refs, config, check)
            return result, changes + count

        items = schema.get("items_schema") if array else schema.get("values_schema")
        if kind == "named-tuple":
            items = [field["schema"] for field in schema["fields"]]
        if check and isinstance(items, list) and "variadic_item_index" not in schema:
            if len(value) > len(items) or any(
                field["type"] != "default" for field in items[len(value):]
            ):
                return value, inf
        keys = schema.get("keys_schema")
        if check and not schema.get("min_length", 0) <= len(value) <= schema.get("max_length", inf):
            changes = inf

        result = value.copy()
        if not items:
            return result, changes
        for key, item in enumerate(value) if array else value.items():
            if check and keys and keys["type"] != "any":
                # Check the key type without rewriting any identifiers.
                _, key_changes = cls._coerce_value(key, keys, refs, config, check)
                if key_changes:
                    changes = inf
            child = items
            if isinstance(items, list):  # Positional or variadic tuple.
                index = schema.get("variadic_item_index", key)
                if index >= len(items):
                    return data, inf
                child = items[index]
            result[key], count = cls._coerce_value(item, child, refs, config, check)
            changes += count
        return result, changes

    @classmethod
    def _builtin_shape(cls, schema: dict) -> bool:
        """Only schemas made entirely of built-in types are safe to probe."""
        kind = schema["type"]
        if kind in (
            "str", "bytes", "int", "float", "bool", "none", "any", "decimal", "fraction",
            "complex", "date", "datetime", "time", "timedelta", "uuid", "url", "multi-host-url",
        ):
            return True
        if kind == "enum":
            # A custom lookup must run only during final validation.
            enum_cls = schema["cls"]
            return (
                type(enum_cls) is EnumType
                and getattr_static(enum_cls, "_missing_") is getattr_static(Enum, "_missing_")
            )
        if kind not in ("list", "tuple", "set", "frozenset", "dict", "nullable", "json"):
            return False
        for name in ("items_schema", "keys_schema", "values_schema", "schema"):
            children = schema.get(name)
            if not children:
                continue
            if not isinstance(children, list):
                children = [children]
            if not all(cls._builtin_shape(child) for child in children):
                return False
        return True

    @classmethod
    def _coerce_enum(cls, data, members: list):
        """Match array or object members without decoding a literal alternative."""
        if data in members:
            return data, 0
        if not any(isinstance(member, (list, dict)) for member in members):
            return data, inf

        encoded = isinstance(data, str)
        value = cls._repair_json(data.strip()) if encoded else data
        if not isinstance(value, (list, dict)):
            return data, inf

        container = list if isinstance(value, list) else dict
        best, changes = data, inf
        for member in members:
            if not isinstance(member, container) or len(member) != len(value):
                continue
            if isinstance(value, dict) and member.keys() != value.keys():
                continue
            candidate = value.copy()
            count = int(encoded)
            for key, item in enumerate(value) if isinstance(value, list) else value.items():
                candidate[key], cost = cls._coerce_enum(item, [member[key]])
                count += cost
            if count < changes:
                best, changes = candidate, count
        return best, changes

    @staticmethod
    def _matches_scalar(data, schema: dict) -> bool:
        """Identify text and literal alternatives without calling user validators."""
        kind = schema["type"]
        if kind == "literal":
            return data in schema["expected"]
        if kind == "function-plain":
            return True
        if isinstance(data, str):
            return not data.lstrip().startswith(("[", "{"))
        return not isinstance(data, (list, dict))

    @classmethod
    def _coerce_model(cls, data: dict, schema: dict, refs: dict, config: dict, check: bool):
        """Apply every field to the accumulated result, including shared alias paths."""
        fields = schema["fields"]
        if isinstance(fields, list):  # Dataclass or named tuple arguments.
            fields = {field["name"]: field for field in fields}
        result = data.copy()
        extras = set(data)
        changes = 0
        by_name = config.get("validate_by_name", config.get("populate_by_name", False))
        for name, field in fields.items():
            alias = field.get("validation_alias")
            if alias is None or not config.get("validate_by_alias", True):
                paths = [[name]]
            else:
                if isinstance(alias, str):
                    alias = [alias]
                paths = alias if isinstance(alias[0], list) else [alias]
                if by_name:
                    paths = [*paths, [name]]

            for path in paths:
                # Copy only the path we traverse. Commit it only if the
                # complete path exists, so alias choices can fall through.
                candidate = result.copy() if len(path) > 1 else result
                parent = candidate
                decoded = 0
                try:
                    for part in path[:-1]:
                        child = parent[part]
                        if isinstance(child, str):
                            child = cls._repair_json(child.strip())
                            decoded += 1
                        parent[part] = child.copy()
                        parent = parent[part]
                    value = parent[path[-1]]
                except (KeyError, IndexError, TypeError, AttributeError):
                    continue
                parent[path[-1]], count = cls._coerce_value(
                    value, field["schema"], refs, config, check,
                )
                changes += decoded + count
                extras.discard(path[0])
                result = candidate
                break
            else:
                if field.get("required", field["schema"]["type"] != "default"):
                    changes = inf

        behavior = schema.get("extra_behavior", config.get("extra_fields_behavior"))
        if "extras_schema" in schema:
            for key in extras:
                result[key], count = cls._coerce_value(
                    result[key], schema["extras_schema"], refs, config, check,
                )
                changes += count
        elif extras and behavior == "forbid":
            changes = inf
        return result, changes

    @staticmethod
    def _repair_json(s: str):
        """Decode a JSON container, allowing common LLM syntax errors."""
        if not s.startswith(("[", "{")):
            return None

        # Keep quoted text such as "[1,]" intact when removing trailing commas.
        trailing_comma = r",\s*(?=[}\]])"
        tokens = r'''"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|''' + trailing_comma

        def repair(match: re.Match, *, single_quotes: bool = False) -> str:
            token = match[0]
            if token.startswith(","):
                return ""
            # Inside quotes the comma can be literal. Escape its whitespace
            # here and let the nested field's schema decide whether to remove it.
            token = re.sub(trailing_comma, lambda m: json.dumps(m[0])[1:-1], token)
            if single_quotes and token.startswith("'"):
                # Keep existing escapes and quote any embedded JSON text.
                body = re.sub(r'(\\.)|"', lambda m: m[1] or r'\"', token[1:-1])
                return '"' + body.replace(r"\'", "'") + '"'
            return token

        def nested_separators(match: re.Match) -> str:
            # Mixed escaped delimiters can merge two nested items into one.
            # Leave ordinary apostrophes and quoted commas alone.
            token = match[0]
            if r'\"' not in token or not token[1:].lstrip().startswith(("[", "{")):
                return token
            fixed = re.sub(r"(?<!\\)\\'(\s*[:,]\s*)\\'", r'\\"\1\\"', token)
            if fixed == token:
                return token
            # Treat the marks as delimiters only if they form a container.
            try:
                inner = json.loads(re.sub(tokens, repair, '"' + fixed[1:-1] + '"'))
                json.loads(re.sub(tokens, repair, inner))
            except (ValueError, RecursionError):
                return token
            return fixed

        def candidates():
            yield s
            if "," in s:
                yield re.sub(tokens, repair, s)
            if "'" in s:
                # Mismatched delimiters can span fields, e.g. {'a': 'x", "b": "y'}.
                # Try matching them as JSON before treating each pair as one string.
                quotes = {"'": '"', r"\'": "'"}
                nested = re.sub(tokens, nested_separators, s) if r"\'" in s else s
                normalized = re.sub(r"\\.|'", lambda m: quotes.get(m[0], m[0]), nested)
                yield re.sub(tokens, repair, normalized)
                yield re.sub(tokens, lambda m: repair(m, single_quotes=True), s)

        for candidate in candidates():
            try:
                return json.loads(candidate)
            except RecursionError:
                return None
            except ValueError:
                continue
        return None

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
