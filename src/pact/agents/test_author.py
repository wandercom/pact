"""Test author agent — generates ContractTestSuite from ComponentContract.

Follows the Research-First Protocol:
1. Research testing methodologies, coverage strategies, property-based testing
2. Plan test coverage and self-evaluate
3. Generate executable test code
"""

from __future__ import annotations

from pact.languages import suite_instructions, target_for

import logging

from pact.agents.base import AgentBase
from pact.agents.research import plan_and_evaluate, research_phase
from pact.schemas import (
    ComponentContract,
    ContractTestSuite,
    PlanEvaluation,
    ResearchReport,
)

logger = logging.getLogger(__name__)

TEST_SYSTEM = """You are starting fresh on this test suite with no prior context.

You are a test author generating executable pytest code that verifies
implementations against their contracts. Tests verify behavior at
boundaries, not internals. Cover happy paths, edge cases, error cases,
and invariants. Mock dependencies. Use descriptive test names with
clear assertions.

When the contract defines types with validators, test type construction and
validation: verify valid instances are accepted, invalid inputs are rejected
with appropriate errors, and edge cases at validation boundaries behave
correctly. Canonical data structures are first-class testable units.

Async/sync CRITICAL: Functions marked "async" in the contract MUST be tested
with async test functions using @pytest.mark.anyio and "await". Functions
NOT marked async MUST be tested with synchronous test functions — never use
await on a sync function. Match the test's async-ness to the function under test.
Use @pytest.mark.anyio (not @pytest.mark.asyncio) — anyio is always available.
Do NOT use pytest-asyncio.

Infrastructure fixtures CRITICAL: When a fixture provides a URL for an external
service (backend, database, etc.), it MUST check reachability and call
pytest.skip() if the service is not available — never let the test fail with a
raw connection error. Use urllib.request.urlopen with a short timeout (2s) for
HTTP services. For DATABASE_URL, skip when the env var is absent. Pattern:

    @pytest.fixture
    def backend_base_url() -> str:
        import urllib.request
        url = os.environ.get("BACKEND_BASE_URL", "http://localhost:8000")
        try:
            urllib.request.urlopen(url + "/health", timeout=2)
        except Exception:
            pytest.skip(f"Backend not reachable at {url}")
        return url

    @pytest.fixture
    def database_url() -> str:
        url = os.environ.get("DATABASE_URL")
        if url is None:
            pytest.skip("DATABASE_URL not set")
        return url"""

TEST_SYSTEM_TS = """You are starting fresh on this test suite with no prior context.

You are a test author generating executable Vitest code in TypeScript
that verifies implementations against their contracts. Tests verify
behavior at boundaries, not internals. Cover happy paths, edge cases,
error cases, and invariants. Mock dependencies with vi.mock(). Use
describe/it blocks with expect() assertions.
- Include clear assertions with helpful failure messages
- When the contract defines types with validators, test type construction and
  validation: verify valid instances are accepted, invalid inputs are rejected
  with appropriate errors, and boundary values behave correctly. Canonical data
  structures are first-class testable units — use Zod schemas, branded types,
  or runtime checks as appropriate.
- Async/sync CRITICAL: Functions marked "async" in the contract MUST be tested
  with async test callbacks (async () => { ... }) using "await". Functions NOT
  marked async MUST be tested synchronously — never await a sync function.
  Match the test's async-ness to the function under test.
- Effect v3 CRITICAL: Data.tagged is curried. WRONG: Data.tagged('Tag', {fields}).
  CORRECT: Data.tagged('Tag')({fields}) or Data.TaggedError('Tag')({fields}).
  The second positional argument is silently ignored — this is the #1 Effect v3 mistake.
  Similarly, Layer.fail() takes a value, not a constructor — pass the constructed error."""

TEST_SYSTEM_JS = """You are starting fresh on this test suite with no prior context.

You are a test author generating executable Vitest code in JavaScript
that verifies implementations against their contracts.

Key principles:
- Tests verify behavior at boundaries (inputs/outputs), not internals
- Cover happy paths, edge cases, error cases, and invariants
- Dependencies must be mocked — tests verify one component in isolation
- Generated code must be syntactically valid JavaScript (ES6+ modules)
- Use describe() and it() blocks to organize tests
- Use expect() assertions with clear matchers (toBe, toEqual, toThrow, etc.)
- Mock dependencies with vi.mock() and vi.fn()
- Import from the source module using relative ESM imports with .js extensions
- Use only vitest — no external dependencies beyond vitest
- Do NOT use TypeScript annotations — no type annotations, no interfaces
- Use descriptive test names that explain the scenario
- Include clear assertions with helpful failure messages
- When the contract defines types with validators, test type construction and
  validation: verify valid instances are accepted, invalid inputs are rejected
  with appropriate errors, and boundary values behave correctly. Canonical data
  structures are first-class testable units.
- Async/sync CRITICAL: Functions marked "async" in the contract MUST be tested
  with async test callbacks (async () => { ... }) using "await". Functions NOT
  marked async MUST be tested synchronously — never await a sync function.
  Match the test's async-ness to the function under test.
- Effect v3 CRITICAL: Data.tagged is curried. WRONG: Data.tagged('Tag', {fields}).
  CORRECT: Data.tagged('Tag')({fields}) or Data.TaggedError('Tag')({fields}).
  The second positional argument is silently ignored — this is the #1 Effect v3 mistake.
  Similarly, Layer.fail() takes a value, not a constructor — pass the constructed error."""


def _render_focused_contract(contract: ComponentContract) -> str:
    """Render a focused contract summary for test authoring.

    Includes all information needed for test generation while omitting
    redundant metadata (component_id, version, etc. already in task_desc).
    ~50-70% smaller than model_dump_json().
    """
    parts = []

    # Types with full field details
    if contract.types:
        parts.append("Types:")
        for t in contract.types:
            if t.fields:
                fields = ", ".join(f"{f.name}: {f.type_ref}" for f in t.fields)
                parts.append(f"  {t.name} ({t.kind}): {{{fields}}}")
                # Surface validators so tests can verify rejection of invalid data
                for fld in t.fields:
                    if fld.validators:
                        for v in fld.validators:
                            parts.append(f"    {fld.name} validator ({v.kind}): {v.expression}")
            elif t.kind == "enum" and t.variants:
                variants = ", ".join(t.variants)
                parts.append(f"  {t.name} (enum): [{variants}]")
            else:
                parts.append(f"  {t.name} ({t.kind})")
            if t.description:
                parts.append(f"    # {t.description}")

    # Functions with inputs, outputs, preconditions, postconditions, error cases
    if contract.functions:
        parts.append("\nFunctions:")
        for f in contract.functions:
            inputs = ", ".join(f"{i.name}: {i.type_ref}" for i in f.inputs)
            async_marker = "async " if f.is_async else ""
            parts.append(f"  {async_marker}{f.name}({inputs}) -> {f.output_type}")
            if f.description:
                parts.append(f"    # {f.description}")
            if f.preconditions:
                for pre in f.preconditions:
                    parts.append(f"    precondition: {pre}")
            if f.postconditions:
                for post in f.postconditions:
                    parts.append(f"    postcondition: {post}")
            if f.error_cases:
                for err in f.error_cases:
                    cond = f" when {err.condition}" if err.condition else ""
                    parts.append(f"    error: {err.name}{cond}")
            # Structured side effects (or fall back to string side_effects)
            if f.structured_side_effects:
                for se in f.structured_side_effects:
                    parts.append(f"    side_effect: {se.kind} -> {se.target}")
            elif f.side_effects:
                for se in f.side_effects:
                    parts.append(f"    side_effect: {se}")
            # Performance budget
            if f.performance_budget:
                pb = f.performance_budget
                budget_parts = []
                if pb.p95_latency_ms:
                    budget_parts.append(f"p95<{pb.p95_latency_ms}ms")
                if pb.max_memory_mb:
                    budget_parts.append(f"mem<{pb.max_memory_mb}MB")
                if pb.complexity:
                    budget_parts.append(pb.complexity)
                if budget_parts:
                    parts.append(f"    performance: {', '.join(budget_parts)}")

    # Invariants
    if contract.invariants:
        parts.append("\nInvariants:")
        for inv in contract.invariants:
            parts.append(f"  - {inv}")

    # Dependencies
    if contract.dependencies:
        parts.append(f"\nDependencies: {', '.join(contract.dependencies)}")

    return "\n".join(parts)


async def author_tests(
    agent: AgentBase,
    contract: ComponentContract,
    dependency_contracts: dict[str, ComponentContract] | None = None,
    sops: str = "",
    max_plan_revisions: int = 2,
    prior_research: ResearchReport | None = None,
    language: str = "python",
    package_namespace: str = "",
    test_framework: str = "",
) -> tuple[ContractTestSuite, ResearchReport, PlanEvaluation]:
    """Generate a ContractTestSuite following the Research-First Protocol.

    Args:
        agent: The LLM agent backend.
        contract: The component contract to generate tests for.
        dependency_contracts: Contracts for dependencies (used for mock info).
        sops: Standard operating procedures text.
        max_plan_revisions: Max plan revision cycles.
        prior_research: Existing research to augment instead of starting fresh.
        language: Canonical project target name (defaults to Python).
        test_framework: Optional runner for an existing JavaScript or TypeScript project.

    Returns:
        Tuple of (test_suite, research_report, plan_evaluation).
    """
    target = target_for(language)
    func_summary = "\n".join(
        f"  - {'async ' if f.is_async else ''}{f.name}({', '.join(i.name + ': ' + i.type_ref for i in f.inputs)}) -> {f.output_type}"
        + (f" [errors: {', '.join(e.name for e in f.error_cases)}]" if f.error_cases else "")
        for f in contract.functions
    )
    type_summary = "\n".join(
        f"  - {t.name} ({t.kind})"
        + (f": {', '.join(f.name for f in t.fields)}" if t.fields else "")
        for t in contract.types
    )

    task_desc = (
        f"Generate {target.name} tests for component '{contract.name}' "
        f"(id: {contract.component_id}).\n"
        f"Functions:\n{func_summary}\n"
        f"Types:\n{type_summary}"
    )

    # Phase 1: Research (or augment prior)
    if prior_research:
        from pact.agents.research import augment_research
        research = await augment_research(
            agent, prior_research,
            supplemental_focus=(
                "Focus on testing methodologies for this type of component, "
                "coverage strategies, common test anti-patterns, "
                "property-based testing opportunities."
            ),
            sops=sops,
        )
    else:
        research = await research_phase(
            agent, task_desc,
            role_context=(
                "Focus on testing methodologies for this type of component, "
                "coverage strategies, common test anti-patterns, "
                "property-based testing opportunities."
            ),
            sops=sops,
        )

    # Phase 2: Plan
    plan_desc = (
        f"Test plan for '{contract.name}':\n"
        f"- Approach: {research.recommended_approach}\n"
        f"- Happy path tests for each function\n"
        f"- Edge case tests based on preconditions/postconditions\n"
        f"- Error case tests for each ErrorCase\n"
        f"- Invariant tests\n"
        f"- Mock all dependencies: {contract.dependencies}"
    )
    plan = await plan_and_evaluate(
        agent, task_desc, research, plan_desc,
        sops=sops, max_revisions=max_plan_revisions,
    )

    # Phase 3: Generate tests
    contract_summary = _render_focused_contract(contract)

    dep_mock_info = ""
    if dependency_contracts:
        for dep_id, dc in dependency_contracts.items():
            dep_mock_info += f"\nDependency '{dep_id}' functions to mock:\n"
            for func in dc.functions:
                inputs_str = ", ".join(f"{i.name}: {i.type_ref}" for i in func.inputs)
                dep_mock_info += f"  - {func.name}({inputs_str}) -> {func.output_type}\n"

    # Build cache prefix from static contract info
    cache_parts = [f"Contract:\n{contract_summary}"]
    if dep_mock_info:
        cache_parts.append(dep_mock_info)
    cache_prefix = "\n\n".join(cache_parts)

    # Dynamic prompt — language-specific
    if language != "python":
        system_prompt = (
            "You are starting fresh on this test suite with no prior context.\n"
            f"Write executable {target.name} tests for the contracted behavior."
        )
        prompt = f"""Generate a complete ContractTestSuite for {contract.component_id}, version {contract.version}.
Use test_language="{language}". {suite_instructions(contract.component_id, language, test_framework)}
Cover each public function, error case, and contract invariant with meaningful assertions.
Use the documented contract exports. The generated_code field contains the complete native suite.
Research approach: {research.recommended_approach}
Plan: {plan.plan_summary}"""
    else:
        system_prompt = TEST_SYSTEM
        prompt = f"""Generate a complete ContractTestSuite with executable pytest code.

Research approach: {research.recommended_approach}
Plan: {plan.plan_summary}

Requirements:
- component_id must be "{contract.component_id}"
- contract_version must be {contract.version}
- Include test_cases for:
  * At least one happy_path test per function
  * Edge cases based on preconditions and field validators
  * Error case tests for each ErrorCase defined
  * Invariant tests if contract has invariants
- generated_code must be valid Python pytest code
- Mock all dependencies using unittest.mock
- Import the component module as: from {(package_namespace + '.') if package_namespace else ''}{contract.component_id} import *
  (or a reasonable module path based on the component)
- Each test should have clear assertions
- test_language must be "python"
- ONLY use pytest and unittest.mock — do NOT use hypothesis, property-based
  testing libraries, or any other third-party libraries that may not be installed.
  If you want randomized testing, use random directly.
- For enum types, access variants using the EXACT names from the contract
  (e.g., if the contract says variants: ["active", "paused"], use
  MyEnum.active, NOT MyEnum.ACTIVE)

The generated_code field should contain the COMPLETE test file content,
ready to be saved as contract_test.py and run with pytest."""

    suite, in_tok, out_tok = await agent.assess_cached(
        ContractTestSuite, prompt, system_prompt, cache_prefix=cache_prefix,
    )

    # Ensure required fields
    suite.component_id = contract.component_id
    suite.contract_version = contract.version
    if "test_language" in suite.model_fields_set and suite.test_language != language:
        raise ValueError(f"{contract.component_id}: requested {language} suite, received {suite.test_language}")
    suite.test_language = language
    if not suite.generated_code.strip():
        raise ValueError(f"{contract.component_id}: author returned an empty {language} suite")

    logger.info(
        "Tests authored for %s: %d cases (%d tokens)",
        contract.component_id, len(suite.test_cases), in_tok + out_tok,
    )

    return suite, research, plan


# ── Goodhart (Hidden) Test Author ─────────────────────────────────

GOODHART_SYSTEM = """You are starting fresh on this adversarial review with no prior context.

You are generating hidden acceptance tests that catch implementations that
"teach to the test" — passing visible tests through shortcuts rather than
truly satisfying the contract.

Think like a code reviewer who suspects the implementation was written by an agent
that could see the exact test inputs and assertions. Ask yourself:
- What shortcuts could an agent take if it only saw the visible tests?
- Hardcoded returns that happen to match visible test inputs
- Missing validation that visible tests don't exercise
- Invariants that hold only for the specific values in visible tests
- Boundary conditions adjacent to (but distinct from) visible edge cases
- Postconditions that should hold generally but visible tests only check with specific values

Key principles:
- Tests verify behavior at boundaries (inputs/outputs), not internals
- All test functions MUST be prefixed with test_goodhart_
- Each test's description field MUST explain the behavioral property being tested,
  NOT the specific assertion. These descriptions become graduated hints during remediation.
- Dependencies must be mocked — tests verify one component in isolation
- Generated code must be syntactically valid
- Do NOT duplicate coverage already in the visible tests — find gaps

HTTP / infrastructure CRITICAL:
- Use httpx for HTTP calls (NOT requests — it is not installed). Example:
    import httpx
    resp = httpx.get(BASE_URL + "/endpoint", timeout=5)
- Never import requests.
- Use @pytest.mark.anyio (not @pytest.mark.asyncio) for async tests.
- Any test fixture or setup that connects to an external service (HTTP backend,
  database) MUST skip gracefully when unavailable:
    BASE_URL = os.environ.get("BACKEND_BASE_URL", "http://localhost:8000")
    def _backend_available() -> bool:
        try:
            httpx.get(BASE_URL + "/health", timeout=2)
            return True
        except Exception:
            return False
    pytestmark_backend = pytest.mark.skipif(
        not _backend_available(), reason="Backend not reachable"
    )
  Apply pytestmark_backend to test classes that hit the live backend."""

GOODHART_SYSTEM_TS = """You are starting fresh on this adversarial review with no prior context.

You are generating hidden TypeScript acceptance tests that catch implementations
that "teach to the test" — passing visible tests through shortcuts rather than
truly satisfying the contract.

Think like a code reviewer who suspects the implementation was written by an agent
that could see the exact test inputs and assertions. Ask yourself:
- What shortcuts could an agent take if it only saw the visible tests?
- Hardcoded returns that happen to match visible test inputs
- Missing validation that visible tests don't exercise
- Invariants that hold only for the specific values in visible tests
- Boundary conditions adjacent to (but distinct from) visible edge cases
- Postconditions that should hold generally but visible tests only check with specific values

Key principles:
- Tests verify behavior at boundaries (inputs/outputs), not internals
- All test names MUST contain "goodhart" (e.g., "goodhart: should handle...")
- Each test's description field MUST explain the behavioral property being tested,
  NOT the specific assertion. These descriptions become graduated hints during remediation.
- Dependencies must be mocked — tests verify one component in isolation
- Generated code must be syntactically valid TypeScript for Vitest
- Do NOT duplicate coverage already in the visible tests — find gaps
- Effect v3 CRITICAL: Data.tagged is curried. WRONG: Data.tagged('Tag', {fields}).
  CORRECT: Data.tagged('Tag')({fields}) or Data.TaggedError('Tag')({fields}).
  The second positional argument is silently ignored. Layer.fail() takes a value, not a constructor."""


async def author_goodhart_tests(
    agent: AgentBase,
    contract: ComponentContract,
    visible_suite: ContractTestSuite,
    dependency_contracts: dict[str, ComponentContract] | None = None,
    language: str = "python",
    package_namespace: str = "",
    test_framework: str = "",
) -> ContractTestSuite:
    """Generate adversarial hidden tests (single LLM call, no research/plan).

    These tests are never shown to the implementation agent. They catch
    Goodhart's Law violations: implementations that optimize for visible
    test inputs rather than truly satisfying the contract.

    Args:
        agent: The LLM agent backend.
        contract: The component contract.
        visible_suite: The visible test suite (for gap analysis).
        dependency_contracts: Contracts for dependencies (mock info).
        language: Test language — "python", "typescript", or "javascript".

    Returns:
        ContractTestSuite with adversarial test cases.
    """
    contract_summary = _render_focused_contract(contract)

    # Summarize visible tests so the LLM knows what's already covered
    visible_summary = "\n".join(
        f"  - {tc.id}: {tc.description} [{tc.category}] (function: {tc.function})"
        for tc in visible_suite.test_cases
    )

    dep_mock_info = ""
    if dependency_contracts:
        for dep_id, dc in dependency_contracts.items():
            dep_mock_info += f"\nDependency '{dep_id}' functions to mock:\n"
            for func in dc.functions:
                inputs_str = ", ".join(f"{i.name}: {i.type_ref}" for i in func.inputs)
                dep_mock_info += f"  - {func.name}({inputs_str}) -> {func.output_type}\n"

    # Select language-specific system prompt and instructions
    target = target_for(language)
    if language != "python":
        system_prompt = (
            "You are starting fresh on this adversarial review with no prior context.\n"
            f"Exercise contract boundaries with hidden {target.name} tests."
        )
        import_hint = suite_instructions(contract.component_id, language, test_framework)
        framework = target.framework
        if language in ("typescript", "javascript") and test_framework in ("vitest", "jest"):
            framework = test_framework
        test_lang = language
    else:
        system_prompt = GOODHART_SYSTEM
        if package_namespace:
            import_hint = f"from {package_namespace}.{contract.component_id} import *"
        else:
            # pact sets PYTHONPATH=src/<cid>, so the package is importable
            # directly as <cid>, not as src.<cid>
            import_hint = f"from {contract.component_id} import *"
        framework = "pytest"
        test_lang = "python"

    prompt = f"""Generate adversarial hidden acceptance tests for component '{contract.name}'.

Contract:
{contract_summary}

Visible tests already covering this contract:
{visible_summary}

{f"Dependencies to mock:{dep_mock_info}" if dep_mock_info else ""}

Requirements:
- component_id must be "{contract.component_id}"
- contract_version must be {contract.version}
- Name hidden tests according to the selected native framework
- Each test_case description must explain the BEHAVIORAL PROPERTY, not the assertion
  Good: "The add function should be commutative for all numeric inputs"
  Bad: "Test that add(2,3) equals add(3,2)"
- Find gaps in visible test coverage — do NOT duplicate existing tests
- Focus on: hardcoded-return detection, boundary adjacency, invariant generalization,
  postcondition universality, input-space exploration beyond visible values
- Import from: {import_hint}
- Use {framework} conventions
- test_language must be "{test_lang}"
- generated_code must contain the COMPLETE test file"""

    cache_prefix = f"Contract:\n{contract_summary}\n\nVisible tests:\n{visible_summary}"

    suite, in_tok, out_tok = await agent.assess_cached(
        ContractTestSuite, prompt, system_prompt, cache_prefix=cache_prefix,
    )

    # Ensure required fields
    suite.component_id = contract.component_id
    suite.contract_version = contract.version
    if "test_language" in suite.model_fields_set and suite.test_language != language:
        raise ValueError(f"{contract.component_id}: requested {language} suite, received {suite.test_language}")
    suite.test_language = language
    if not suite.generated_code.strip():
        raise ValueError(f"{contract.component_id}: author returned an empty {language} suite")

    logger.info(
        "Goodhart tests authored for %s: %d cases (%d tokens)",
        contract.component_id, len(suite.test_cases), in_tok + out_tok,
    )

    return suite


def generate_emission_compliance_test(
    contract: ComponentContract,
    language: str = "python",
) -> str:
    """Generate a deterministic emission compliance test from the contract interface.

    No LLM needed — purely mechanical. Tests that:
    1. Component accepts event_handler and log_handler
    2. Each public method emits invoked + completed events
    3. Events contain pact_key matching PACT:<cid>:<method>
    4. Events contain input_classification and output_classification lists
    5. Null handler causes no errors
    """
    cid = contract.component_id
    module_name = cid.replace("-", "_")
    class_name = "".join(w.capitalize() for w in module_name.split("_"))
    method_names = [f.name for f in contract.functions]

    if language != "python":
        from pact.native_emission import render_emission_suite
        return render_emission_suite(cid, method_names, language)

    # Python emission compliance test
    lines = [
        f'"""Emission compliance tests for {cid} (auto-generated by pact)."""',
        "",
        f"from {module_name} import {class_name}",
        "",
        "",
        "class TestEmissionCompliance:",
        f'    """Verify {cid} emits structured events correctly."""',
        "",
        "    def _make_handler(self):",
        "        events = []",
        "        return events, lambda event: events.append(event)",
        "",
    ]

    for method in method_names:
        lines.extend([
            f"    def test_{method}_emits_events(self):",
            f'        """Method {method} emits invoked and completed events."""',
            "        events, handler = self._make_handler()",
            f"        obj = {class_name}(event_handler=handler)",
            "        try:",
            f"            obj.{method}()",
            "        except (TypeError, Exception):",
            "            pass",
            '        invoked = [e for e in events if e.get("event") == "invoked"]',
            '        completed = [e for e in events if e.get("event") in ("completed", "error")]',
            f"        assert len(invoked) >= 1, 'No invoked event for {method}'",
            f"        assert len(completed) >= 1, 'No completed/error event for {method}'",
            f'        assert invoked[0].get("pact_key") == "PACT:{cid}:{method}"',
            '        assert isinstance(invoked[0].get("input_classification"), list)',
            "",
        ])

    lines.extend([
        "    def test_pact_key_format(self):",
        '        """All emitted events have correctly formatted PACT keys."""',
        "        events, handler = self._make_handler()",
        f"        obj = {class_name}(event_handler=handler)",
    ])
    for method in method_names:
        lines.append("        try:")
        lines.append(f"            obj.{method}()")
        lines.append("        except (TypeError, Exception):")
        lines.append("            pass")
    lines.extend([
        "        for event in events:",
        '            key = event.get("pact_key", "")',
        f'            assert key.startswith("PACT:{cid}:"), f"Bad pact_key: {{key}}"',
        "",
        "    def test_null_handler_no_errors(self):",
        '        """Component works without event_handler — no errors."""',
        f"        obj = {class_name}()",
    ])
    for method in method_names:
        lines.append("        try:")
        lines.append(f"            obj.{method}()")
        lines.append("        except (TypeError, Exception):")
        lines.append("            pass")
    lines.append("")

    return "\n".join(lines)
