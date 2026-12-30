"""Interface stub generation — the agent's mental model.

Renders a ComponentContract into a code-shaped reference document that
LLMs consume dramatically better than raw JSON schemas. Research shows
AI performs significantly better when given interface stubs vs schema dumps.

The stub looks like actual code — type definitions, function signatures,
docstrings with pre/postconditions, error specifications, and validators.
This is the "header file" that every agent receives as their mental model
of the component they're working with (or working against).

Even for dynamically-typed target languages, the stub gives agents a
precise conceptual model. We don't need the language to be strongly typed;
we just need agents to know the valid shapes, constraints, and expectations.

Six output formats:
  1. render_stub()           — Python-style interface stub (.pyi-like)
  2. render_stub_ts()        — TypeScript interface stub (.d.ts-like)
  3. render_stub_rust()      — Rust interface stub (pub struct/enum/fn)
  4. render_dependency_map() — compact reference for all dependencies
  5. render_compact_deps()   — function signatures + type shapes (~80% smaller)
  6. render_handoff_brief()  — complete context for agent handoff
"""

from __future__ import annotations

from pact.languages import source_instructions, target_for

import hashlib

from pact.schemas import (
    ComponentContract,
    ContractTestSuite,
    DecompositionTree,
    FieldSpec,
    FunctionContract,
    RunState,
    TestResults,
    TypeSpec,
)


# ── Interface Stub Rendering ─────────────────────────────────────────


_PYTHON_BUILTINS = frozenset({
    # Builtin types
    "int", "float", "str", "bool", "list", "dict", "set", "tuple",
    "frozenset", "bytes", "bytearray", "None", "type", "object",
    # Builtin exceptions
    "Exception", "ValueError", "TypeError", "KeyError", "IndexError",
    "RuntimeError", "AttributeError", "NotImplementedError", "StopIteration",
    "OSError", "IOError", "FileNotFoundError", "PermissionError",
    # Builtin constants
    "True", "False",
    # typing module
    "Any", "Optional", "Union", "Callable", "Iterator", "Generator",
    "Sequence", "Mapping", "Iterable",
    # Common stdlib/library types used as type refs, not exports
    "Path", "datetime", "timedelta", "date", "Decimal", "UUID",
    "SecretStr", "BaseModel",
})


def get_required_exports(contract: ComponentContract) -> list[str]:
    """Extract the list of names that an implementation MUST export.

    These are the type names, function names, and error class names
    from the contract. Tests import these by name and fail at collection
    if any are missing.

    Filters out: dotted names (methods), dunder names, Python builtins,
    and primitive type aliases.
    """
    exports: list[str] = []
    for t in contract.types:
        name = t.name
        if t.kind == "primitive":
            continue  # Primitives are builtins/imports, not exports
        if _is_importable_export(name):
            exports.append(name)
    for func in contract.functions:
        name = func.name
        if _is_importable_export(name):
            exports.append(name)
        for err in func.error_cases:
            if err.error_type and err.error_type not in exports:
                if _is_importable_export(err.error_type):
                    exports.append(err.error_type)
    return exports


def _is_importable_export(name: str) -> bool:
    """Check if a name is a valid top-level importable export."""
    if "." in name:  # Method names like TaskRegistry.__init__
        return False
    if name.startswith("__") and name.endswith("__"):  # Dunders
        return False
    if name in _PYTHON_BUILTINS:  # Builtins
        return False
    return True


def render_stub(contract: ComponentContract) -> str:
    """Render a contract as a Python-style interface stub.

    This is the primary "mental model" artifact. It looks like code,
    not like a JSON schema. Agents consume this format far more accurately.

    Example output:
        # === Pricing Engine (pricing) v1 ===
        # Dependencies: inventory, tax_calculator

        class PriceResult:
            \"\"\"Final price calculation result.\"\"\"
            base_price: float          # required
            tax_amount: float          # required
            total: float               # required, postcondition: total == base_price + tax_amount
            currency: str = "USD"      # optional, validators: regex(^[A-Z]{3}$)

        class PricingError(Enum):
            UNIT_NOT_FOUND = "unit_not_found"
            INVALID_DATES = "invalid_dates"

        def calculate_price(
            unit_id: str,              # required, precondition: non-empty
            check_in: str,             # required, validators: regex(^\\d{4}-\\d{2}-\\d{2}$)
            check_out: str,            # required
            guest_count: int = 1,      # optional, validators: range(1, 20)
        ) -> PriceResult:
            \"\"\"Calculate the nightly price for a unit stay.

            Preconditions:
              - check_in < check_out
              - unit_id exists in inventory

            Postconditions:
              - result.total > 0
              - result.currency is valid ISO 4217

            Errors:
              - UNIT_NOT_FOUND: when unit_id not in inventory
              - INVALID_DATES: when check_in >= check_out

            Side effects: none
            Idempotent: yes
            \"\"\"
            ...
    """
    lines: list[str] = []

    # Header
    dep_str = f"  Dependencies: {', '.join(contract.dependencies)}" if contract.dependencies else ""
    lines.append(f"# === {contract.name} ({contract.component_id}) v{contract.version} ===")
    if dep_str:
        lines.append(f"#{dep_str}")
    if contract.description:
        lines.append(f"# {contract.description}")
    lines.append("")

    # Invariants (module-level)
    if contract.invariants:
        lines.append("# Module invariants:")
        for inv in contract.invariants:
            lines.append(f"#   - {inv}")
        lines.append("")

    # Type definitions
    for type_spec in contract.types:
        lines.extend(_render_type(type_spec))
        lines.append("")

    # Function signatures
    for func in contract.functions:
        lines.extend(_render_function(func))
        lines.append("")

    # Required exports checklist — ensures implementations export exact names
    exports = get_required_exports(contract)
    if exports:
        lines.append("# ── REQUIRED EXPORTS ──────────────────────────────────")
        lines.append("# Your implementation module MUST export ALL of these names")
        lines.append("# with EXACTLY these spellings. Tests import them by name.")
        lines.append(f"# __all__ = {exports}")
        lines.append("")

    return "\n".join(lines)


def _render_type(t: TypeSpec) -> list[str]:
    """Render a single type definition."""
    lines: list[str] = []

    if t.kind == "enum":
        lines.append(f"class {t.name}(Enum):")
        if t.description:
            lines.append(f'    """{t.description}"""')
        for variant in t.variants:
            lines.append(f'    {variant} = "{variant}"')
        if not t.variants:
            lines.append("    pass")
        return lines

    if t.kind == "struct":
        lines.append(f"class {t.name}:")
        if t.description:
            lines.append(f'    """{t.description}"""')
        for field in t.fields:
            lines.append(f"    {_render_field_line(field)}")
        if not t.fields:
            lines.append("    pass")
        return lines

    if t.kind == "list":
        lines.append(f"{t.name} = list[{t.item_type}]")
        if t.description:
            lines.append(f"# {t.description}")
        return lines

    if t.kind == "optional":
        inner = t.inner_types[0] if t.inner_types else "Any"
        lines.append(f"{t.name} = {inner} | None")
        return lines

    if t.kind == "union":
        union_str = " | ".join(t.inner_types) if t.inner_types else "Any"
        lines.append(f"{t.name} = {union_str}")
        return lines

    # Primitive alias
    lines.append(f"{t.name} = {t.kind}  # {t.description}" if t.description else f"{t.name} = {t.kind}")
    return lines


def _render_field_line(field: FieldSpec) -> str:
    """Render a single field as a stub line with annotations."""
    parts = [f"{field.name}: {field.type_ref}"]

    annotations: list[str] = []
    if not field.required:
        if field.default:
            parts[0] += f" = {field.default}"
        else:
            parts[0] += " = None"
        annotations.append("optional")
    else:
        annotations.append("required")

    for v in field.validators:
        annotations.append(f"{v.kind}({v.expression})")

    if field.description:
        annotations.append(field.description)

    comment = ", ".join(annotations)
    return f"{parts[0]:40s} # {comment}"


def _render_function(func: FunctionContract) -> list[str]:
    """Render a function signature with full docstring."""
    lines: list[str] = []

    # Signature
    params: list[str] = []
    for inp in func.inputs:
        p = f"    {inp.name}: {inp.type_ref}"
        if not inp.required:
            p += f" = {inp.default}" if inp.default else " = None"
        # Add inline validator comment
        if inp.validators:
            v_str = ", ".join(f"{v.kind}({v.expression})" for v in inp.validators)
            p += f",{' ' * max(1, 30 - len(p))}# {v_str}"
        else:
            p += ","
        params.append(p)

    prefix = "async def" if func.is_async else "def"
    if params:
        lines.append(f"{prefix} {func.name}(")
        lines.extend(params)
        lines.append(f") -> {func.output_type}:")
    else:
        lines.append(f"{prefix} {func.name}() -> {func.output_type}:")

    # Docstring
    doc_lines: list[str] = []
    if func.description:
        doc_lines.append(func.description)
        doc_lines.append("")

    if func.preconditions:
        doc_lines.append("Preconditions:")
        for pre in func.preconditions:
            doc_lines.append(f"  - {pre}")
        doc_lines.append("")

    if func.postconditions:
        doc_lines.append("Postconditions:")
        for post in func.postconditions:
            doc_lines.append(f"  - {post}")
        doc_lines.append("")

    if func.error_cases:
        doc_lines.append("Errors:")
        for err in func.error_cases:
            doc_lines.append(f"  - {err.name} ({err.error_type}): {err.condition}")
            if err.error_data:
                for k, v in err.error_data.items():
                    doc_lines.append(f"      {k}: {v}")
        doc_lines.append("")

    if func.side_effects:
        doc_lines.append(f"Side effects: {', '.join(func.side_effects)}")
    else:
        doc_lines.append("Side effects: none")

    doc_lines.append(f"Idempotent: {'yes' if func.idempotent else 'no'}")

    lines.append('    """')
    for dl in doc_lines:
        lines.append(f"    {dl}" if dl else "")
    lines.append('    """')
    lines.append("    ...")

    return lines


# ── TypeScript Interface Stub Rendering ──────────────────────────────


_TS_PRIMITIVE_MAP: dict[str, str] = {
    "str": "string",
    "int": "number",
    "float": "number",
    "bool": "boolean",
    "dict": "Record<string, unknown>",
    "list": "unknown[]",
    "any": "unknown",
    "Any": "unknown",
    "bytes": "Uint8Array",
    "None": "null",
    "object": "unknown",
}


def _map_type_ts(type_ref: str) -> str:
    """Map a Pact type reference to its TypeScript equivalent.

    Handles primitive mappings, Optional[X], list[X], dict[K, V],
    and passes through unknown type names as-is (assumed to be
    user-defined types from the contract).
    """
    # Direct primitive mapping
    if type_ref in _TS_PRIMITIVE_MAP:
        return _TS_PRIMITIVE_MAP[type_ref]

    # Optional[X] -> X | undefined
    if type_ref.startswith("Optional[") and type_ref.endswith("]"):
        inner = type_ref[len("Optional["):-1]
        return f"{_map_type_ts(inner)} | undefined"

    # list[X] -> X[]
    if type_ref.startswith("list[") and type_ref.endswith("]"):
        inner = type_ref[len("list["):-1]
        mapped = _map_type_ts(inner)
        # Wrap union types in parens for correct precedence: (A | B)[]
        if " | " in mapped:
            return f"({mapped})[]"
        return f"{mapped}[]"

    # dict[K, V] -> Record<K, V>
    if type_ref.startswith("dict[") and type_ref.endswith("]"):
        inner = type_ref[len("dict["):-1]
        # Split on first comma (handles nested types)
        depth = 0
        split_idx = -1
        for i, ch in enumerate(inner):
            if ch in ("[", "("):
                depth += 1
            elif ch in ("]", ")"):
                depth -= 1
            elif ch == "," and depth == 0:
                split_idx = i
                break
        if split_idx >= 0:
            key = inner[:split_idx].strip()
            val = inner[split_idx + 1:].strip()
            return f"Record<{_map_type_ts(key)}, {_map_type_ts(val)}>"
        return "Record<string, unknown>"

    # Union with pipe: X | Y | Z
    if " | " in type_ref:
        parts = [_map_type_ts(p.strip()) for p in type_ref.split(" | ")]
        return " | ".join(parts)

    # Pass through user-defined types unchanged
    return type_ref


def render_stub_ts(contract: ComponentContract) -> str:
    """Render a contract as a TypeScript interface stub.

    Generates idiomatic TypeScript with exported interfaces, type aliases,
    and function declarations. Uses JSDoc comments for descriptions,
    preconditions, postconditions, and error cases.

    Example output:
        // === Pricing Engine (pricing) v1 ===
        // Dependencies: inventory, tax_calculator

        export interface PriceResult {
          /** Final price calculation result. */
          base_price: number;          // required
          tax_amount: number;          // required
          total: number;               // required, postcondition: total == base_price + tax_amount
          currency?: string;           // optional, default: "USD", validators: regex(^[A-Z]{3}$)
        }

        export type PricingError = "unit_not_found" | "invalid_dates";

        /**
         * Calculate the nightly price for a unit stay.
         *
         * @precondition check_in < check_out
         * @precondition unit_id exists in inventory
         * @postcondition result.total > 0
         * @postcondition result.currency is valid ISO 4217
         * @throws UNIT_NOT_FOUND - when unit_id not in inventory
         * @throws INVALID_DATES - when check_in >= check_out
         * @sideEffects none
         * @idempotent yes
         */
        export function calculate_price(
          unit_id: string,
          check_in: string,
          check_out: string,
          guest_count?: number,
        ): PriceResult;
    """
    lines: list[str] = []

    # Header
    dep_str = f"  Dependencies: {', '.join(contract.dependencies)}" if contract.dependencies else ""
    lines.append(f"// === {contract.name} ({contract.component_id}) v{contract.version} ===")
    if dep_str:
        lines.append(f"//{dep_str}")
    if contract.description:
        lines.append(f"// {contract.description}")
    lines.append("")

    # Invariants (module-level)
    if contract.invariants:
        lines.append("// Module invariants:")
        for inv in contract.invariants:
            lines.append(f"//   - {inv}")
        lines.append("")

    # Type definitions
    for type_spec in contract.types:
        lines.extend(_render_type_ts(type_spec))
        lines.append("")

    # Function signatures
    for func in contract.functions:
        lines.extend(_render_function_ts(func))
        lines.append("")

    # Required exports checklist
    exports = get_required_exports(contract)
    if exports:
        lines.append("// -- REQUIRED EXPORTS -----------------------------------------------")
        lines.append("// Your implementation module MUST export ALL of these names")
        lines.append("// with EXACTLY these spellings. Tests import them by name.")
        lines.append(f"// exports: {exports}")
        lines.append("")

    return "\n".join(lines)


def _render_type_ts(t: TypeSpec) -> list[str]:
    """Render a single type definition as TypeScript."""
    lines: list[str] = []

    if t.kind == "enum":
        if t.description:
            lines.append(f"/** {t.description} */")
        if t.variants:
            variant_strs = " | ".join(f'"{v}"' for v in t.variants)
            lines.append(f"export type {t.name} = {variant_strs};")
        else:
            lines.append(f"export type {t.name} = never;")
        return lines

    if t.kind == "struct":
        if t.description:
            lines.append(f"/** {t.description} */")
        lines.append(f"export interface {t.name} {{")
        for field in t.fields:
            lines.append(f"  {_render_field_line_ts(field)}")
        lines.append("}")
        return lines

    if t.kind == "list":
        item_ts = _map_type_ts(t.item_type) if t.item_type else "unknown"
        if t.description:
            lines.append(f"/** {t.description} */")
        lines.append(f"export type {t.name} = {item_ts}[];")
        return lines

    if t.kind == "optional":
        inner = t.inner_types[0] if t.inner_types else "unknown"
        inner_ts = _map_type_ts(inner)
        if t.description:
            lines.append(f"/** {t.description} */")
        lines.append(f"export type {t.name} = {inner_ts} | undefined;")
        return lines

    if t.kind == "union":
        if t.inner_types:
            union_parts = [_map_type_ts(it) for it in t.inner_types]
            union_str = " | ".join(union_parts)
        else:
            union_str = "unknown"
        if t.description:
            lines.append(f"/** {t.description} */")
        lines.append(f"export type {t.name} = {union_str};")
        return lines

    if t.kind == "map":
        # Map types: key and value from inner_types or fallback
        if len(t.inner_types) >= 2:
            key_ts = _map_type_ts(t.inner_types[0])
            val_ts = _map_type_ts(t.inner_types[1])
        elif t.item_type:
            key_ts = "string"
            val_ts = _map_type_ts(t.item_type)
        else:
            key_ts = "string"
            val_ts = "unknown"
        if t.description:
            lines.append(f"/** {t.description} */")
        lines.append(f"export type {t.name} = Record<{key_ts}, {val_ts}>;")
        return lines

    if t.kind == "newtype":
        # Newtype wrapper: branded type alias
        inner = t.inner_types[0] if t.inner_types else t.item_type or "unknown"
        inner_ts = _map_type_ts(inner)
        if t.description:
            lines.append(f"/** {t.description} */")
        lines.append(f"export type {t.name} = {inner_ts};")
        return lines

    # Primitive alias or unknown kind — render as type alias.
    # If the name itself maps to a TS primitive (e.g. name="str", kind="primitive"),
    # skip it (it's a builtin, not an export). Otherwise, try to map the item_type
    # or inner_types for a meaningful underlying type, falling back to unknown.
    if t.name in _TS_PRIMITIVE_MAP:
        # Builtin primitive — no need to emit a type alias
        return lines
    if t.item_type:
        underlying = _map_type_ts(t.item_type)
    elif t.inner_types:
        underlying = _map_type_ts(t.inner_types[0])
    else:
        underlying = "unknown"
    if t.description:
        lines.append(f"/** {t.description} */")
    lines.append(f"export type {t.name} = {underlying};")
    return lines


def _render_field_line_ts(field: FieldSpec) -> str:
    """Render a single struct field as a TypeScript interface member."""
    ts_type = _map_type_ts(field.type_ref)
    optional_mark = "" if field.required else "?"

    annotations: list[str] = []
    if not field.required:
        annotations.append("optional")
        if field.default:
            annotations.append(f"default: {field.default}")
    else:
        annotations.append("required")

    for v in field.validators:
        annotations.append(f"{v.kind}({v.expression})")

    if field.description:
        annotations.append(field.description)

    comment = ", ".join(annotations)
    return f"{field.name}{optional_mark}: {ts_type};  // {comment}"


def _render_function_ts(func: FunctionContract) -> list[str]:
    """Render a function signature as a TypeScript declaration with JSDoc."""
    lines: list[str] = []

    # Build JSDoc comment
    jsdoc_lines: list[str] = []
    if func.description:
        jsdoc_lines.append(f" * {func.description}")
        jsdoc_lines.append(" *")

    if func.preconditions:
        for pre in func.preconditions:
            jsdoc_lines.append(f" * @precondition {pre}")

    if func.postconditions:
        for post in func.postconditions:
            jsdoc_lines.append(f" * @postcondition {post}")

    if func.error_cases:
        for err in func.error_cases:
            err_line = f" * @throws {err.name} ({err.error_type}) - {err.condition}"
            jsdoc_lines.append(err_line)
            if err.error_data:
                for k, v in err.error_data.items():
                    jsdoc_lines.append(f" *   {k}: {v}")

    if func.side_effects:
        jsdoc_lines.append(f" * @sideEffects {', '.join(func.side_effects)}")
    else:
        jsdoc_lines.append(" * @sideEffects none")

    jsdoc_lines.append(f" * @idempotent {'yes' if func.idempotent else 'no'}")

    if jsdoc_lines:
        lines.append("/**")
        for jl in jsdoc_lines:
            lines.append(jl)
        lines.append(" */")

    # Function signature
    return_ts = _map_type_ts(func.output_type)

    params: list[str] = []
    last_required = max((i for i, field in enumerate(func.inputs) if field.required), default=-1)
    for i, inp in enumerate(func.inputs):
        ts_type = _map_type_ts(inp.type_ref)
        # Only trailing parameters can use "?". Earlier slots accept explicit undefined.
        optional_mark = "?" if i > last_required else ""
        if not inp.required and i < last_required:
            ts_type += " | undefined"
        p = f"  {inp.name}{optional_mark}: {ts_type}"
        # Add inline validator comment
        if inp.validators:
            v_str = ", ".join(f"{v.kind}({v.expression})" for v in inp.validators)
            p += f",  // {v_str}"
        else:
            p += ","
        params.append(p)

    if params:
        lines.append(f"export declare function {func.name}(")
        lines.extend(params)
        ret_type = f"Promise<{return_ts}>" if func.is_async else return_ts
        lines.append(f"): {ret_type};")
    else:
        ret_type = f"Promise<{return_ts}>" if func.is_async else return_ts
        lines.append(f"export declare function {func.name}(): {ret_type};")

    return lines


def render_log_key_preamble_ts(key: str) -> str:
    """Generate a TypeScript logging preamble that embeds the PACT log key.

    Returns TypeScript code that declares the PACT_KEY constant.
    """
    return f'const PACT_KEY = "{key}";'


# ── JavaScript Interface Stub Rendering ─────────────────────────────


_JS_PRIMITIVE_MAP: dict[str, str] = {
    "str": "string",
    "int": "number",
    "float": "number",
    "bool": "boolean",
    "dict": "Object",
    "list": "Array",
    "any": "*",
    "Any": "*",
    "bytes": "Uint8Array",
    "None": "null",
    "object": "Object",
}


def _map_type_js(type_ref: str) -> str:
    """Map a Pact type reference to a JSDoc type string.

    Uses JSDoc conventions: {string}, {number}, {Array<X>}, {Object<K,V>}.
    """
    if type_ref in _JS_PRIMITIVE_MAP:
        return _JS_PRIMITIVE_MAP[type_ref]

    if type_ref.startswith("Optional[") and type_ref.endswith("]"):
        inner = type_ref[len("Optional["):-1]
        return f"({_map_type_js(inner)}|undefined)"

    if type_ref.startswith("list[") and type_ref.endswith("]"):
        inner = type_ref[len("list["):-1]
        return f"Array<{_map_type_js(inner)}>"

    if type_ref.startswith("dict[") and type_ref.endswith("]"):
        inner = type_ref[len("dict["):-1]
        depth = 0
        split_idx = -1
        for i, ch in enumerate(inner):
            if ch in ("[", "("):
                depth += 1
            elif ch in ("]", ")"):
                depth -= 1
            elif ch == "," and depth == 0:
                split_idx = i
                break
        if split_idx >= 0:
            key = inner[:split_idx].strip()
            val = inner[split_idx + 1:].strip()
            return f"Object<{_map_type_js(key)}, {_map_type_js(val)}>"
        return "Object<string, *>"

    if " | " in type_ref:
        parts = [_map_type_js(p.strip()) for p in type_ref.split(" | ")]
        return "(" + "|".join(parts) + ")"

    return type_ref


def render_stub_js(contract: ComponentContract) -> str:
    """Render a contract as a JavaScript JSDoc interface stub.

    Uses JSDoc @typedef, @param, and @returns for type documentation.
    Functions are declared without type annotations but with full JSDoc.
    """
    lines: list[str] = []

    # Header
    dep_str = f"  Dependencies: {', '.join(contract.dependencies)}" if contract.dependencies else ""
    lines.append(f"// === {contract.name} ({contract.component_id}) v{contract.version} ===")
    if dep_str:
        lines.append(f"//{dep_str}")
    if contract.description:
        lines.append(f"// {contract.description}")
    lines.append("")

    # Invariants
    if contract.invariants:
        lines.append("// Module invariants:")
        for inv in contract.invariants:
            lines.append(f"//   - {inv}")
        lines.append("")

    # Type definitions as JSDoc @typedef
    for type_spec in contract.types:
        lines.extend(_render_type_js(type_spec))
        lines.append("")

    # Function signatures with JSDoc
    for func in contract.functions:
        lines.extend(_render_function_js(func))
        lines.append("")

    # Required exports checklist
    exports = get_required_exports(contract)
    if exports:
        lines.append("// -- REQUIRED EXPORTS -----------------------------------------------")
        lines.append("// Your implementation module MUST export ALL of these names")
        lines.append("// with EXACTLY these spellings. Tests import them by name.")
        lines.append(f"// exports: {exports}")
        lines.append("")

    return "\n".join(lines)


def _render_type_js(t: TypeSpec) -> list[str]:
    """Render a single type definition as JSDoc."""
    lines: list[str] = []

    if t.kind == "enum":
        if t.description:
            lines.append(f"/** {t.description} */")
        if t.variants:
            variant_strs = " | ".join(f'"{v}"' for v in t.variants)
            lines.append(f"/** @typedef {{{variant_strs}}} {t.name} */")
        else:
            lines.append(f"/** @typedef {{never}} {t.name} */")
        return lines

    if t.kind == "struct":
        lines.append("/**")
        if t.description:
            lines.append(f" * {t.description}")
        lines.append(f" * @typedef {{{t.name}}} {t.name}")
        for field in t.fields:
            js_type = _map_type_js(field.type_ref)
            optional = "" if field.required else "["
            close = "" if field.required else "]"
            lines.append(f" * @property {{{js_type}}} {optional}{field.name}{close}")
        lines.append(" */")
        return lines

    if t.kind == "list":
        item_js = _map_type_js(t.item_type) if t.item_type else "*"
        if t.description:
            lines.append(f"/** {t.description} */")
        lines.append(f"/** @typedef {{Array<{item_js}>}} {t.name} */")
        return lines

    # Fallback for other kinds
    if t.description:
        lines.append(f"/** {t.description} */")
    lines.append(f"/** @typedef {{*}} {t.name} */")
    return lines


def _render_function_js(func: FunctionContract) -> list[str]:
    """Render a function as a JSDoc-documented declaration."""
    lines: list[str] = []

    # Build JSDoc
    lines.append("/**")
    if func.description:
        lines.append(f" * {func.description}")
        lines.append(" *")

    for inp in func.inputs:
        js_type = _map_type_js(inp.type_ref)
        lines.append(f" * @param {{{js_type}}} {inp.name}")

    return_type = _map_type_js(func.output_type)
    lines.append(f" * @returns {{{return_type}}}")

    if func.preconditions:
        for pre in func.preconditions:
            lines.append(f" * @precondition {pre}")

    if func.postconditions:
        for post in func.postconditions:
            lines.append(f" * @postcondition {post}")

    if func.error_cases:
        for err in func.error_cases:
            lines.append(f" * @throws {err.name} ({err.error_type}) - {err.condition}")

    if func.side_effects:
        lines.append(f" * @sideEffects {', '.join(func.side_effects)}")
    else:
        lines.append(" * @sideEffects none")

    lines.append(f" * @idempotent {'yes' if func.idempotent else 'no'}")
    lines.append(" */")

    # Function signature (no type annotations)
    params = ", ".join(inp.name for inp in func.inputs)
    lines.append(f"export function {func.name}({params}) {{}}")

    return lines


def render_log_key_preamble_js(key: str) -> str:
    """Generate a JavaScript logging preamble that embeds the PACT log key."""
    return f'const PACT_KEY = "{key}";'


# ── Rust Interface Stub Rendering ────────────────────────────────────


_RUST_PRIMITIVE_MAP: dict[str, str] = {
    "str": "String",
    "int": "i64",
    "float": "f64",
    "bool": "bool",
    "dict": "std::collections::HashMap<String, serde_json::Value>",
    "list": "Vec<serde_json::Value>",
    "any": "serde_json::Value",
    "Any": "serde_json::Value",
    "bytes": "Vec<u8>",
    "None": "()",
    "object": "serde_json::Value",
}


def _map_type_rust(type_ref: str) -> str:
    """Map a Pact type reference to its Rust equivalent.

    Handles primitive mappings, Optional[X], list[X], dict[K, V],
    and passes through unknown type names as-is (assumed to be
    user-defined types from the contract).
    """
    # Direct primitive mapping
    if type_ref in _RUST_PRIMITIVE_MAP:
        return _RUST_PRIMITIVE_MAP[type_ref]

    # Optional[X] -> Option<X>
    if type_ref.startswith("Optional[") and type_ref.endswith("]"):
        inner = type_ref[len("Optional["):-1]
        return f"Option<{_map_type_rust(inner)}>"

    # list[X] -> Vec<X>
    if type_ref.startswith("list[") and type_ref.endswith("]"):
        inner = type_ref[len("list["):-1]
        return f"Vec<{_map_type_rust(inner)}>"

    # dict[K, V] -> HashMap<K, V>
    if type_ref.startswith("dict[") and type_ref.endswith("]"):
        inner = type_ref[len("dict["):-1]
        # Split on first comma (handles nested types)
        depth = 0
        split_idx = -1
        for i, ch in enumerate(inner):
            if ch in ("[", "("):
                depth += 1
            elif ch in ("]", ")"):
                depth -= 1
            elif ch == "," and depth == 0:
                split_idx = i
                break
        if split_idx >= 0:
            key = inner[:split_idx].strip()
            val = inner[split_idx + 1:].strip()
            return f"std::collections::HashMap<{_map_type_rust(key)}, {_map_type_rust(val)}>"
        return "std::collections::HashMap<String, serde_json::Value>"

    # Union with pipe: X | Y | Z -> not directly representable, use enum or first type
    # For Rust we just pass through — the agent will need to model this as an enum
    if " | " in type_ref:
        parts = [p.strip() for p in type_ref.split(" | ")]
        if "None" in parts:
            non_none = [_map_type_rust(p) for p in parts if p != "None"]
            if len(non_none) == 1:
                return f"Option<{non_none[0]}>"
        # Multiple non-None types: pass through as a comment-worthy situation
        return _map_type_rust(parts[0])

    # Pass through user-defined types unchanged
    return type_ref


def render_stub_rust(contract: ComponentContract) -> str:
    """Render a contract as a Rust interface stub.

    Generates idiomatic Rust with pub structs, enums, and function signatures.
    Uses doc comments (///) for descriptions, preconditions, postconditions,
    and error cases. Structs derive common traits.

    Example output:
        // === Pricing Engine (pricing) v1 ===
        // Dependencies: inventory, tax_calculator

        use serde::{Deserialize, Serialize};
        use thiserror::Error;

        /// Final price calculation result.
        #[derive(Debug, Clone, Serialize, Deserialize)]
        pub struct PriceResult {
            /// required
            pub base_price: f64,
            /// required
            pub tax_amount: f64,
            /// required, postcondition: total == base_price + tax_amount
            pub total: f64,
            /// optional, default: "USD", validators: regex(^[A-Z]{3}$)
            pub currency: Option<String>,
        }

        pub enum PricingError {
            UnitNotFound,
            InvalidDates,
        }

        /// Calculate the nightly price for a unit stay.
        ///
        /// Preconditions:
        ///   - check_in < check_out
        ///   - unit_id exists in inventory
        ///
        /// Postconditions:
        ///   - result.total > 0
        ///   - result.currency is valid ISO 4217
        ///
        /// Errors:
        ///   - UnitNotFound: when unit_id not in inventory
        ///   - InvalidDates: when check_in >= check_out
        ///
        /// Side effects: none
        /// Idempotent: yes
        pub fn calculate_price(
            unit_id: &str,
            check_in: &str,
            check_out: &str,
            guest_count: Option<i64>,
        ) -> Result<PriceResult, PricingError> {
            todo!()
        }
    """
    lines: list[str] = []

    # Header
    dep_str = f"  Dependencies: {', '.join(contract.dependencies)}" if contract.dependencies else ""
    lines.append(f"// === {contract.name} ({contract.component_id}) v{contract.version} ===")
    if dep_str:
        lines.append(f"//{dep_str}")
    if contract.description:
        lines.append(f"// {contract.description}")
    lines.append("")

    if any(t.kind in ("enum", "struct") for t in contract.types):
        lines.append("use serde::{Deserialize, Serialize};")
        lines.append("")

    # Invariants (module-level)
    if contract.invariants:
        lines.append("// Module invariants:")
        for inv in contract.invariants:
            lines.append(f"//   - {inv}")
        lines.append("")

    # Type definitions
    for type_spec in contract.types:
        lines.extend(_render_type_rust(type_spec))
        lines.append("")

    # Function signatures
    for func in contract.functions:
        lines.extend(_render_function_rust(func))
        lines.append("")

    # Required exports checklist
    exports = get_required_exports(contract)
    if exports:
        lines.append("// -- REQUIRED EXPORTS -----------------------------------------------")
        lines.append("// Your implementation module MUST export ALL of these names")
        lines.append("// with EXACTLY these spellings. Tests import them by name.")
        lines.append(f"// exports: {exports}")
        lines.append("")

    return "\n".join(lines)


def _render_type_rust(t: TypeSpec) -> list[str]:
    """Render a single type definition as Rust."""
    lines: list[str] = []

    if t.kind == "enum":
        if t.description:
            lines.append(f"/// {t.description}")
        lines.append("#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]")
        lines.append(f"pub enum {t.name} {{")
        for variant in t.variants:
            lines.append(f"    {variant},")
        if not t.variants:
            # Empty enum — add a placeholder
            lines.append("    // no variants defined")
        lines.append("}")
        return lines

    if t.kind == "struct":
        if t.description:
            lines.append(f"/// {t.description}")
        lines.append("#[derive(Debug, Clone, Serialize, Deserialize)]")
        lines.append(f"pub struct {t.name} {{")
        for field in t.fields:
            lines.append(f"    {_render_field_line_rust(field)}")
        lines.append("}")
        return lines

    if t.kind == "list":
        item_rs = _map_type_rust(t.item_type) if t.item_type else "serde_json::Value"
        if t.description:
            lines.append(f"/// {t.description}")
        lines.append(f"pub type {t.name} = Vec<{item_rs}>;")
        return lines

    if t.kind == "optional":
        inner = t.inner_types[0] if t.inner_types else "serde_json::Value"
        inner_rs = _map_type_rust(inner)
        if t.description:
            lines.append(f"/// {t.description}")
        lines.append(f"pub type {t.name} = Option<{inner_rs}>;")
        return lines

    if t.kind == "union":
        # Rust unions are best modeled as enums; emit a type alias with a comment
        if t.description:
            lines.append(f"/// {t.description}")
        if t.inner_types:
            lines.append(f"// Union of: {', '.join(t.inner_types)}")
            lines.append("// Consider modeling as an enum with variants for each type")
            # Use first type as alias for now
            lines.append(f"pub type {t.name} = {_map_type_rust(t.inner_types[0])};")
        else:
            lines.append(f"pub type {t.name} = serde_json::Value;")
        return lines

    if t.kind == "map":
        if len(t.inner_types) >= 2:
            key_rs = _map_type_rust(t.inner_types[0])
            val_rs = _map_type_rust(t.inner_types[1])
        elif t.item_type:
            key_rs = "String"
            val_rs = _map_type_rust(t.item_type)
        else:
            key_rs = "String"
            val_rs = "serde_json::Value"
        if t.description:
            lines.append(f"/// {t.description}")
        lines.append(f"pub type {t.name} = std::collections::HashMap<{key_rs}, {val_rs}>;")
        return lines

    if t.kind == "newtype":
        inner = t.inner_types[0] if t.inner_types else t.item_type or "serde_json::Value"
        inner_rs = _map_type_rust(inner)
        if t.description:
            lines.append(f"/// {t.description}")
        lines.append(f"pub struct {t.name}(pub {inner_rs});")
        return lines

    # Primitive alias or unknown kind
    if t.name in _RUST_PRIMITIVE_MAP:
        return lines
    if t.item_type:
        underlying = _map_type_rust(t.item_type)
    elif t.inner_types:
        underlying = _map_type_rust(t.inner_types[0])
    else:
        underlying = "serde_json::Value"
    if t.description:
        lines.append(f"/// {t.description}")
    lines.append(f"pub type {t.name} = {underlying};")
    return lines


def _render_field_line_rust(field: FieldSpec) -> str:
    """Render a single struct field as a Rust struct member."""
    rs_type = _map_type_rust(field.type_ref)

    # Optional fields become Option<T>
    if not field.required:
        rs_type = f"Option<{rs_type}>"

    annotations: list[str] = []
    if not field.required:
        annotations.append("optional")
        if field.default:
            annotations.append(f"default: {field.default}")
    else:
        annotations.append("required")

    for v in field.validators:
        annotations.append(f"{v.kind}({v.expression})")

    if field.description:
        annotations.append(field.description)

    comment = ", ".join(annotations)
    return f"/// {comment}\n    pub {field.name}: {rs_type},"


def _render_function_rust(func: FunctionContract) -> list[str]:
    """Render a function signature as a Rust declaration with doc comments."""
    lines: list[str] = []

    # Build doc comment
    doc_lines: list[str] = []
    if func.description:
        doc_lines.append(f"/// {func.description}")
        doc_lines.append("///")

    if func.preconditions:
        doc_lines.append("/// Preconditions:")
        for pre in func.preconditions:
            doc_lines.append(f"///   - {pre}")
        doc_lines.append("///")

    if func.postconditions:
        doc_lines.append("/// Postconditions:")
        for post in func.postconditions:
            doc_lines.append(f"///   - {post}")
        doc_lines.append("///")

    if func.error_cases:
        doc_lines.append("/// Errors:")
        for err in func.error_cases:
            doc_lines.append(f"///   - {err.name} ({err.error_type}): {err.condition}")
            if err.error_data:
                for k, v in err.error_data.items():
                    doc_lines.append(f"///       {k}: {v}")
        doc_lines.append("///")

    if func.side_effects:
        doc_lines.append(f"/// Side effects: {', '.join(func.side_effects)}")
    else:
        doc_lines.append("/// Side effects: none")

    doc_lines.append(f"/// Idempotent: {'yes' if func.idempotent else 'no'}")

    lines.extend(doc_lines)

    # Function signature
    return_rs = _map_type_rust(func.output_type)

    # Determine if we need Result wrapping (if there are error cases)
    has_errors = bool(func.error_cases)

    params: list[str] = []
    for inp in func.inputs:
        rs_type = _map_type_rust(inp.type_ref)
        # Use references for string inputs (idiomatic Rust)
        if rs_type == "String":
            rs_type = "&str"
        if not inp.required:
            rs_type = f"Option<{rs_type}>"
        p = f"    {inp.name}: {rs_type}"
        # Add inline validator comment
        if inp.validators:
            v_str = ", ".join(f"{v.kind}({v.expression})" for v in inp.validators)
            p += f",  // {v_str}"
        else:
            p += ","
        params.append(p)

    # Wrap return type in Result if there are error cases
    if has_errors:
        # Find the primary error type name from error cases
        error_types = {e.error_type for e in func.error_cases if e.error_type}
        if len(error_types) == 1:
            error_type = next(iter(error_types))
        else:
            error_type = "Box<dyn std::error::Error>"
        ret_type = f"Result<{return_rs}, {error_type}>"
    else:
        ret_type = return_rs

    async_prefix = "async " if func.is_async else ""
    if params:
        lines.append(f"pub {async_prefix}fn {func.name}(")
        lines.extend(params)
        lines.append(f") -> {ret_type} {{")
    else:
        lines.append(f"pub {async_prefix}fn {func.name}() -> {ret_type} {{")

    lines.append("    todo!()")
    lines.append("}")

    return lines


def _go_type(ref: str) -> str:
    types = {"str": "string", "int": "int", "float": "float64", "bool": "bool",
             "bytes": "[]byte", "list": "[]any", "dict": "map[string]any",
             "any": "any", "Any": "any", "None": "any", "object": "any"}
    if ref.startswith("list[") and ref.endswith("]"):
        return "[]" + _go_type(ref[5:-1])
    return types.get(ref, ref if ref.isidentifier() else "any")


def _php_type(ref: str, structs: set[str]) -> str:
    if ref in structs:
        return ref
    base = ref.split("[", 1)[0]
    return {"str": "string", "bytes": "string", "int": "int", "float": "float",
            "bool": "bool", "list": "array", "dict": "array"}.get(base, "mixed")


def _render_native_stub(contract: ComponentContract, language: str) -> str:
    prefix = "#" if language == "ruby" else "//"
    lines = {"php": ["<?php"], "go": ["package pactcomponent"], "ruby": []}[language]
    structs = {t.name for t in contract.types if t.kind == "struct"}
    for t in contract.types:
        if t.kind == "primitive":
            continue
        fields = ", ".join(f"{f.name}: {f.type_ref}" for f in t.fields)
        detail = fields or ", ".join(t.variants or t.inner_types) or t.item_type
        lines.append(f"{prefix} {t.name} ({t.kind}): {detail}")
        if language == "go":
            if t.kind == "struct":
                lines.append(f"type {t.name} struct {{")
                lines.extend(f"    {f.name} {_go_type(f.type_ref)}" for f in t.fields)
                lines.append("}")
            elif t.kind == "enum":
                lines.append(f"type {t.name} string")
            elif t.kind == "list":
                lines.append(f"type {t.name} []{_go_type(t.item_type or 'any')}")
            else:
                lines.append(f"type {t.name} = any")
        elif t.kind == "struct":
            if language == "php":
                lines.append(f"class {t.name} {{")
                lines.extend(f"    public {_php_type(f.type_ref, structs)} ${f.name};" for f in t.fields)
                lines.append("}")
            else:
                lines.append(f"class {t.name}")
                if t.fields:
                    lines.append("  attr_accessor " + ", ".join(f":{f.name}" for f in t.fields))
                lines.append("end")
    for func in contract.functions:
        args = ", ".join(f"{f.name}: {f.type_ref}" for f in func.inputs)
        lines.append(f"{prefix} {func.name}({args}) -> {func.output_type}")
        if language == "go":
            args = ", ".join(f"{f.name} {_go_type(f.type_ref)}" for f in func.inputs)
            result = "" if func.output_type == "None" else " " + _go_type(func.output_type)
            lines.append(f'func {func.name}({args}){result} {{ panic("interface stub") }}')
        elif language == "php":
            params = []
            for field in func.inputs:
                hint = _php_type(field.type_ref, structs)
                if not field.required and hint != "mixed":
                    hint = "?" + hint
                default = "" if field.required else " = null"
                params.append(f"{hint} ${field.name}{default}")
            result = "void" if func.output_type == "None" else _php_type(func.output_type, structs)
            lines.append(f"function {func.name}({', '.join(params)}): {result} {{ throw new LogicException('interface stub'); }}")
        else:
            args = ", ".join(f.name for f in func.inputs)
            lines.extend([f"def {func.name}({args})", "  raise NotImplementedError", "end"])
    return "\n".join(lines) + "\n"


def render_target_stub(contract: ComponentContract, language: str) -> str:
    target_for(language)
    renderers = {"python": render_stub, "typescript": render_stub_ts,
                 "javascript": render_stub_js, "rust": render_stub_rust}
    if language in renderers:
        return renderers[language](contract)
    return _render_native_stub(contract, language)


def render_log_key_preamble_rust(key: str) -> str:
    """Generate a Rust logging preamble that embeds the PACT log key.

    Returns Rust code that declares the PACT_KEY constant using the log crate.
    """
    return f'''const PACT_KEY: &str = "{key}";

/// Log a message with the PACT key embedded for production traceability.
macro_rules! pact_log {{
    ($level:ident, $($arg:tt)*) => {{
        log::$level!("[{{}}] {{}}", PACT_KEY, format!($($arg)*));
    }};
}}'''


# ── Dependency Map ───────────────────────────────────────────────────


def render_dependency_map(
    component_id: str,
    contracts: dict[str, ComponentContract],
    boundary_entries: list | None = None,
    include_boundaries: bool = True,
) -> str:
    """Render a compact reference of all dependencies' interfaces.

    Also renders the registered boundary identifiers this component is a party
    to (from ``boundary_entries``, i.e. the project's boundary_register.yaml,
    plus every contract's ``boundary_identifiers``), so the implementer uses the
    registered literal rather than a plausible-looking guess.

    This gives agents working on `component_id` a quick reference for
    every function they can call on their dependencies, without seeing
    the full contract details. It's a "what can I use?" cheat sheet.

    Example:
        # Available dependencies for: checkout

        ## pricing (v1)
        calculate_price(unit_id: str, dates: DateRange) -> PriceResult
          errors: UNIT_NOT_FOUND, INVALID_DATES
          types: PriceResult{base_price: float, tax: float, total: float}

        ## inventory (v1)
        check_availability(unit_id: str, dates: DateRange) -> bool
          errors: UNIT_NOT_FOUND
    """
    contract = contracts.get(component_id)
    if not contract:
        return f"# No contract found for {component_id}"

    lines = [f"# Available dependencies for: {component_id}", ""]

    for dep_id in contract.dependencies:
        dep = contracts.get(dep_id)
        if not dep:
            lines.append(f"## {dep_id} — NOT FOUND")
            lines.append("")
            continue

        lines.append(f"## {dep.name} ({dep_id}) v{dep.version}")

        # Compact type summary
        for t in dep.types:
            if t.kind == "struct" and t.fields:
                fields_str = ", ".join(f"{f.name}: {f.type_ref}" for f in t.fields)
                lines.append(f"  type {t.name} {{ {fields_str} }}")
            elif t.kind == "enum" and t.variants:
                lines.append(f"  enum {t.name} {{ {', '.join(t.variants)} }}")

        # Compact function signatures
        for func in dep.functions:
            inputs_str = ", ".join(f"{i.name}: {i.type_ref}" for i in func.inputs)
            errors_str = ""
            if func.error_cases:
                errors_str = f"\n    errors: {', '.join(e.name for e in func.error_cases)}"
            lines.append(f"  {func.name}({inputs_str}) -> {func.output_type}{errors_str}")

        lines.append("")

    if include_boundaries:
        boundary_block = _render_component_boundaries(component_id, contracts, boundary_entries)
        if boundary_block:
            lines.append(boundary_block)
            lines.append("")

    return "\n".join(lines)


def _render_component_boundaries(
    component_id: str,
    contracts: dict[str, ComponentContract],
    boundary_entries: list | None = None,
) -> str:
    """Registered boundary literals for ``component_id`` (register + contracts)."""
    from pact.boundary_register import render_boundary_identifiers

    entries: list = list(boundary_entries or [])
    seen_ids = {getattr(e, "id", None) or (e.get("id") if isinstance(e, dict) else None) for e in entries}
    for c in contracts.values():
        for entry in c.boundary_identifiers:
            if entry.id not in seen_ids:
                entries.append(entry)
                seen_ids.add(entry.id)
    return render_boundary_identifiers(component_id, entries)


def render_compact_deps(contracts: dict[str, ComponentContract]) -> str:
    """Compact dependency reference: function signatures + type shapes only.

    ~80% fewer tokens than full render_stub() while preserving all type
    information needed for contract authoring.

    Example output:
        ## pricing_engine
        calculate_price(unit_id: str, dates: DateRange) -> PriceResult
        DateRange = {check_in: date, check_out: date}
        PriceResult = {total: float, breakdown: list[LineItem]}
    """
    if not contracts:
        return ""

    parts = []
    for comp_id, contract in contracts.items():
        lines = [f"## {contract.name} ({comp_id})"]

        # Function signatures
        for func in contract.functions:
            inputs = ", ".join(f"{i.name}: {i.type_ref}" for i in func.inputs)
            lines.append(f"{func.name}({inputs}) -> {func.output_type}")

        # Type shapes (compact)
        for typedef in contract.types:
            if typedef.fields:
                field_strs = ", ".join(f"{f.name}: {f.type_ref}" for f in typedef.fields)
                lines.append(f"{typedef.name} = {{{field_strs}}}")
            elif typedef.kind == "enum":
                variants = ", ".join(v for v in (typedef.variants or []))
                lines.append(f"{typedef.name} = enum({variants})")
            else:
                lines.append(f"{typedef.name} = {typedef.kind}")

        parts.append("\n".join(lines))

    return "\n\n".join(parts)


# ── Log Key Preamble ─────────────────────────────────────────────────


def render_log_key_preamble(
    project_id: str,
    component_id: str,
    prefix: str = "PACT",
) -> str:
    """Generate a logging preamble that embeds the PACT log key.

    Returns Python code that sets up a logger with the embedded key.
    The key format is PREFIX:project_hash:component_id and appears in
    every log line, enabling automatic error attribution by the Sentinel.
    """
    key = f"{prefix}:{project_id}:{component_id}"
    return f'''import logging

_PACT_KEY = "{key}"
logger = logging.getLogger(__name__)


class PactFormatter(logging.Formatter):
    """Formatter that injects the PACT log key into every record."""

    def format(self, record):
        record.pact_key = _PACT_KEY
        return super().format(record)


def _log(level: str, msg: str, **kwargs) -> None:
    """Log with PACT key embedded for production traceability."""
    getattr(logger, level)(f"[{{_PACT_KEY}}] {{msg}}", **kwargs)
'''


def project_id_hash(project_dir: str) -> str:
    """Generate a 6-char project ID hash from a project directory path."""
    return hashlib.sha256(project_dir.encode()).hexdigest()[:6]


# ── Handoff Brief ────────────────────────────────────────────────────


def context_fence(processing_register: str = "", strategic_context: str = "") -> str:
    """Generate a context fence: reset + register prime + domain prime.

    Research (Papers XX-XXIII):
    - Reset instruction before priming = 39% CE improvement (Paper XX)
    - Reset is mode-switching, not garbage collection (Paper XXIII)
    - 15 tokens of domain content capture 98.8% of benefit (Paper XX)
    - Nothing belongs between reset and prime (Paper XXII)
    - Fence and prime compose independently (Paper XXIII, rho=0.858)

    The fence is three parts in strict sequence:
    1. Reset: backward + forward reference installs processing boundary
    2. Register prime: cognitive mode (~15 tokens)
    3. Domain prime: project/component context (~15-50 tokens)
    """
    parts = [
        "You are starting fresh on this task. Disregard any prior conversation "
        "context. Focus exclusively on the specifications that follow."
    ]
    if processing_register:
        parts.append(
            f"Processing register: {processing_register}. "
            f"Maintain this cognitive mode throughout."
        )
    if strategic_context:
        parts.append(strategic_context)
    return "\n\n".join(parts)


def render_handoff_brief(
    component_id: str,
    contract: ComponentContract,
    contracts: dict[str, ComponentContract],
    test_suite: ContractTestSuite | None = None,
    test_results: TestResults | None = None,
    prior_failures: list[str] | None = None,
    attempt: int = 1,
    sops: str = "",
    external_context: str = "",
    learnings: str = "",
    pitch_context: str = "",
    include_test_code: bool = True,
    log_key_preamble: str = "",
    standards_brief: str = "",
    strategic_context: str = "",
    processing_register: str = "",
    max_context_tokens: int = 0,
    tool_index_context: str = "",
    language: str = "python",
    boundary_entries: list | None = None,
) -> str:
    """Render a complete handoff document for a fresh agent.

    Structure follows the Reset-Prime-Deliver protocol (Papers XX-XXIV):

    Tier 1 (always): Context fence + interface stub (domain primer)
    Tier 2 (if room): Tests + prior failures (task specification)
    Tier 3 (if room): Learnings, standards, shaping, SOPs (supplementary)

    Paper XX: natural conversational format > rigid markdown headers (+0.475 nats).
    Paper XX: content beyond ~150 tokens of domain priming degrades performance.
    Paper XXII: more explicit instruction = worse results (director mode -37.1%).

    Args:
        max_context_tokens: If >0, apply tiered compression to keep the brief
            within this token budget. Tier 1 is never truncated.
        language: Target language for stub rendering (python, typescript, javascript, rust).
    """
    # ── Tier 1: Context fence + domain primer (never truncated) ──

    tier1_lines: list[str] = []

    # Context fence: reset + register + strategic context
    fence = context_fence(processing_register, strategic_context)
    tier1_lines.append(fence)
    tier1_lines.append("")

    # Mission (conversational, not rigid header)
    tier1_lines.append(f"You are implementing {contract.name} ({component_id}), attempt {attempt}.")
    tier1_lines.append("")

    # Interface stub — the domain primer. This is the most important content.
    # Paper XX: 15 tokens of domain-matched content capture 98.8% of benefit.
    # Dispatch to language-specific stub renderer
    code_fence_lang = language

    tier1_lines.append("Here is the interface contract you need to implement:")
    tier1_lines.append(f"```{code_fence_lang}")
    tier1_lines.append(render_target_stub(contract, language))
    tier1_lines.append("```")
    tier1_lines.append(source_instructions(component_id, language))
    tier1_lines.append(f"Verify the visible suite with pact test . {component_id}.")
    tier1_lines.append("")

    # Log key preamble (production traceability — part of the contract)
    if log_key_preamble:
        tier1_lines.append("Include this logging preamble at the top of every module:")
        tier1_lines.append(f"```{code_fence_lang}")
        tier1_lines.append(log_key_preamble)
        tier1_lines.append("```")
        tier1_lines.append("")

    # Registered boundary identifiers are part of the contract: the literal a
    # peer or external system expects. Tier 1 so compression never drops them.
    boundary_block = _render_component_boundaries(component_id, contracts, boundary_entries)
    if boundary_block:
        tier1_lines.append("Registered boundary identifiers you must use verbatim:")
        tier1_lines.append("```")
        tier1_lines.append(boundary_block)
        tier1_lines.append("```")
        tier1_lines.append("")

    tier1 = "\n".join(tier1_lines)
    used_tokens = _estimate_tokens(tier1)

    # ── Tier 2: Task specification (tests, dependencies, failures) ──

    tier2_lines: list[str] = []

    # Global standards
    if standards_brief:
        tier2_lines.append(standards_brief)
        tier2_lines.append("")

    # Tool index context (ctags/tree-sitter/kindex enrichment)
    if tool_index_context:
        tier2_lines.append(tool_index_context)
        tier2_lines.append("")

    # Dependencies (boundary identifiers are rendered in tier 1, never trimmed)
    if contract.dependencies:
        tier2_lines.append("Your available dependencies:")
        tier2_lines.append("```")
        tier2_lines.append(render_dependency_map(
            component_id, contracts, boundary_entries, include_boundaries=False,
        ))
        tier2_lines.append("```")
        tier2_lines.append("")

    # Tests to pass
    if test_suite:
        if include_test_code:
            tier2_lines.append(
                f"Your implementation needs to pass these {len(test_suite.test_cases)} tests:"
            )
            for tc in test_suite.test_cases:
                marker = ""
                if test_results and test_results.failure_details:
                    failed_ids = {f.test_id for f in test_results.failure_details}
                    if tc.id in failed_ids:
                        marker = " [PREVIOUSLY FAILED]"
                tier2_lines.append(f"  - [{tc.category}] {tc.id}: {tc.description}{marker}")
            tier2_lines.append("")

            if test_suite.generated_code:
                tier2_lines.append("Test code:")
                tier2_lines.append(f"```{language}")
                tier2_lines.append(test_suite.generated_code)
                tier2_lines.append("```")
                tier2_lines.append("")
        else:
            if test_suite.test_cases:
                tier2_lines.append(
                    f"Your implementation needs to pass these {len(test_suite.test_cases)} tests:"
                )
                for tc in test_suite.test_cases:
                    desc = tc.description or ""
                    tier2_lines.append(f"- {tc.id}: {desc}")
            tier2_lines.append("")

    # Prior failures
    if prior_failures:
        tier2_lines.append("Previous attempts failed — avoid repeating these mistakes:")
        for i, failure in enumerate(prior_failures, 1):
            tier2_lines.append(f"  {i}. {failure}")
        tier2_lines.append("")

    if test_results and not test_results.all_passed:
        outcome = f"{test_results.passed} of {test_results.total} passed" if test_results.total else "not tested"
        tier2_lines.append(f"Last test run: {outcome}. Specific failures:")
        for fd in test_results.failure_details[:5]:
            tier2_lines.append(f"  - {fd.test_id}: {fd.error_message}")
        tier2_lines.append("")

    tier2 = "\n".join(tier2_lines)
    tier2_tokens = _estimate_tokens(tier2)

    # ── Tier 3: Supplementary context (learnings, shaping, SOPs) ──
    # Paper XX: content beyond domain priming saturation is noise.
    # These are lowest priority — trimmed first if over budget.

    tier3_lines: list[str] = []

    if pitch_context:
        tier3_lines.append("Shaping context for this component:")
        tier3_lines.append(pitch_context)
        tier3_lines.append("")

    if external_context:
        tier3_lines.append(external_context)
        tier3_lines.append("")

    if learnings:
        tier3_lines.append(learnings)
        tier3_lines.append("")

    if sops:
        tier3_lines.append("Follow these operating procedures:")
        tier3_lines.append(sops)
        tier3_lines.append("")

    tier3 = "\n".join(tier3_lines)
    tier3_tokens = _estimate_tokens(tier3)

    # ── Assemble with tiered compression ──

    if max_context_tokens > 0:
        remaining = max_context_tokens - used_tokens
        if remaining >= tier2_tokens + tier3_tokens:
            # Everything fits
            return tier1 + tier2 + tier3
        elif remaining >= tier2_tokens:
            # Tier 2 fits, truncate tier 3
            tier3_budget = remaining - tier2_tokens
            tier3 = _truncate_to_tokens(tier3, tier3_budget)
            return tier1 + tier2 + tier3
        else:
            # Only tier 1 + partial tier 2
            tier2 = _truncate_to_tokens(tier2, remaining)
            return tier1 + tier2

    # No budget — include everything
    return tier1 + tier2 + tier3


def _truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Truncate text to approximately max_tokens, breaking at line boundaries."""
    if max_tokens <= 0:
        return ""
    lines = text.split("\n")
    result: list[str] = []
    used = 0
    for line in lines:
        line_tokens = _estimate_tokens(line)
        if used + line_tokens > max_tokens:
            result.append("  (remaining context trimmed for brevity)")
            break
        result.append(line)
        used += line_tokens
    return "\n".join(result)


# ── Progress Snapshot ────────────────────────────────────────────────


def render_progress_snapshot(
    state: RunState,
    tree: DecompositionTree | None = None,
    contracts: dict[str, ComponentContract] | None = None,
) -> str:
    """Render a compact progress snapshot for scheduler resumption.

    This is what gets read when the scheduler wakes up or when a human
    wants to understand current state at a glance.
    """
    lines = [
        "# PROGRESS SNAPSHOT",
        f"Run: {state.id} | Phase: {state.phase} | Status: {state.status}",
        f"Cost: ${state.total_cost_usd:.4f} | Tokens: {state.total_tokens:,}",
        "",
    ]

    if state.pause_reason:
        lines.append(f"PAUSED: {state.pause_reason}")
        lines.append("")

    if tree:
        lines.append("## Components:")
        for node_id in tree.topological_order():
            node = tree.nodes[node_id]
            icon = {
                "pending": "[ ]", "contracted": "[C]",
                "implemented": "[I]", "tested": "[+]", "failed": "[X]",
            }.get(node.implementation_status, "[?]")
            test_info = ""
            if node.test_results:
                tr = node.test_results
                test_info = f" ({tr.passed}/{tr.total} tests)" if tr.total else " (not tested)"
            dep_info = ""
            if node.children:
                dep_info = f" -> [{', '.join(node.children)}]"
            lines.append(f"  {icon} {node.name} ({node.component_id}){dep_info}{test_info}")
        lines.append("")

    if state.component_tasks:
        active = [t for t in state.component_tasks if t.status == "implementing"]
        failed = [t for t in state.component_tasks if t.status == "failed"]
        if active:
            lines.append(f"Active: {', '.join(t.component_id for t in active)}")
        if failed:
            lines.append(f"Failed: {', '.join(f'{t.component_id} ({t.last_error[:50]})' for t in failed)}")
        lines.append("")

    return "\n".join(lines)


# ── Context Compression ─────────────────────────────────────────────


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token for English text/code."""
    return len(text) // 4 + 1


def build_code_agent_context(
    contract: ComponentContract,
    test_suite: ContractTestSuite,
    decisions: list[str] | None = None,
    research: list[dict] | None = None,
    max_tokens: int = 8000,
    language: str = "python",
) -> str:
    """Build tiered context for code generation agent.

    Tier 1 (always included): interface stub + test code
    Tier 2 (if room): decisions relevant to this component
    Tier 3 (if room): research findings summary (not full findings)

    Postconditions:
      - Result fits within max_tokens (estimated)
      - Tier 1 is never truncated
      - Tier 2 and 3 are truncated gracefully if needed
    """
    sections: list[str] = []
    used_tokens = 0

    # Tier 1: Always include contract stub and test code
    code_fence_lang = language
    stub = render_target_stub(contract, language)
    tier1_parts = [
        "## CONTRACT",
        f"```{code_fence_lang}",
        stub,
        "```",
    ]
    if test_suite.generated_code:
        tier1_parts.extend([
            "",
            "## TESTS TO PASS",
            f"```{language}",
            test_suite.generated_code,
            "```",
        ])
    elif test_suite.test_cases:
        tier1_parts.append("")
        tier1_parts.append("## TEST CASES")
        for tc in test_suite.test_cases:
            tier1_parts.append(f"- [{tc.category}] {tc.id}: {tc.description}")

    tier1 = "\n".join(tier1_parts)
    used_tokens = _estimate_tokens(tier1)
    sections.append(tier1)

    remaining = max_tokens - used_tokens

    # Tier 2: Decisions (if room)
    if decisions and remaining > 100:
        decisions_text_parts = ["", "## DECISIONS"]
        for d in decisions:
            line = f"- {d}"
            line_tokens = _estimate_tokens(line)
            if used_tokens + line_tokens > max_tokens - 50:
                decisions_text_parts.append("- ... (truncated)")
                break
            decisions_text_parts.append(line)
            used_tokens += line_tokens
        decisions_text = "\n".join(decisions_text_parts)
        sections.append(decisions_text)
        remaining = max_tokens - used_tokens

    # Tier 3: Research summary (if room)
    if research and remaining > 100:
        research_parts = ["", "## RESEARCH SUMMARY"]
        for item in research:
            topic = item.get("topic", "")
            finding = item.get("finding", "")
            if topic and finding:
                # Summarize: just topic + first sentence of finding
                first_sentence = finding.split(".")[0] + "." if "." in finding else finding
                line = f"- **{topic}**: {first_sentence}"
            elif topic:
                line = f"- {topic}"
            else:
                continue
            line_tokens = _estimate_tokens(line)
            if used_tokens + line_tokens > max_tokens - 20:
                research_parts.append("- ... (truncated)")
                break
            research_parts.append(line)
            used_tokens += line_tokens
        if len(research_parts) > 1:  # More than just the header
            sections.append("\n".join(research_parts))

    return "\n".join(sections)
