"""All Pydantic models — rigid boundaries for agent outputs.

Every data structure in the pact architecture is a Pydantic model.
Schemas shape LLM output via tool_choice enforcement and serve as the
single source of truth for all inter-agent communication.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal, Self, SupportsIndex
from uuid import uuid4

import json as _json
import re

from pydantic import BaseModel, Field, PrivateAttr, field_validator, model_validator
from pydantic.json_schema import SkipJsonSchema

from pact.boundary_register import BoundaryEntry
from pact.readiness import ReadinessProfile


# ── Contract Models ──────────────────────────────────────────────────


class ValidatorSpec(BaseModel):
    """A validation rule for a field."""
    kind: Literal["range", "regex", "length", "custom"]
    expression: str
    error_message: str = ""


class FieldSpec(BaseModel):
    """A typed field within a struct or function signature."""
    name: str
    type_ref: str
    required: bool = True
    default: str = ""
    description: str = ""
    validators: list[ValidatorSpec] = []

    @field_validator("default", mode="before")
    @classmethod
    def _coerce_default(cls, v: object) -> str:
        """LLMs sometimes return non-string defaults ([], {}, null). Coerce."""
        if isinstance(v, str):
            return v
        if v is None:
            return ""
        return str(v)


class TypeSpec(BaseModel):
    """A type definition within a contract."""
    name: str
    kind: Literal["primitive", "struct", "enum", "list", "optional", "union"]
    fields: list[FieldSpec] = []
    item_type: str = ""
    variants: list[str] = []
    inner_types: list[str] = []
    description: str = ""
    owner_component: str = ""


class TypeRegistry(BaseModel):
    """Canonical type definitions shared across all components.

    Generated once after decomposition, before contract authoring.
    Every component contract must reference types from this registry
    rather than inventing its own versions.  This prevents the
    cross-component type divergence that causes validation failures.
    """
    types: list[TypeSpec] = []

    def render_for_prompt(self) -> str:
        """Render the registry as text for inclusion in LLM prompts."""
        if not self.types:
            return ""
        lines = ["# Canonical Type Registry — use these definitions exactly"]
        for t in self.types:
            owner = f" (owner: {t.owner_component})" if t.owner_component else ""
            lines.append(f"\n## {t.name} ({t.kind}){owner}")
            if t.description:
                lines.append(f"  {t.description}")
            if t.kind == "enum" and t.variants:
                lines.append(f"  variants: {', '.join(t.variants)}")
            if t.kind == "struct" and t.fields:
                for f in t.fields:
                    opt = "" if f.required else " (optional)"
                    lines.append(f"  - {f.name}: {f.type_ref}{opt}")
            if t.kind == "list":
                lines.append(f"  item_type: {t.item_type}")
        return "\n".join(lines)


class ErrorCase(BaseModel):
    """An error condition a function can produce."""
    name: str
    condition: str
    error_type: str
    error_data: dict[str, str] = {}

    @model_validator(mode="before")
    @classmethod
    def _coerce_error_data_values(cls, data: dict) -> dict:
        """LLMs sometimes return dicts as error_data values instead of strings."""
        if isinstance(data, dict) and "error_data" in data:
            ed = data["error_data"]
            if isinstance(ed, dict):
                data["error_data"] = {
                    k: _json.dumps(v) if not isinstance(v, str) else v
                    for k, v in ed.items()
                }
            elif isinstance(ed, str):
                try:
                    parsed = _json.loads(ed)
                    if isinstance(parsed, dict):
                        data["error_data"] = {
                            k: _json.dumps(v) if not isinstance(v, str) else v
                            for k, v in parsed.items()
                        }
                except (_json.JSONDecodeError, ValueError):
                    pass
        return data


class SideEffectKind(StrEnum):
    """Categorized side effect types for contract functions."""
    NONE = "none"
    READS_FILE = "reads_file"
    WRITES_FILE = "writes_file"
    NETWORK_CALL = "network_call"
    MUTATES_STATE = "mutates_state"
    LOGGING = "logging"


class SideEffect(BaseModel):
    """Structured side effect declaration."""
    kind: SideEffectKind
    target: str = Field(default="", description="What is read/written/called")
    description: str = Field(default="", description="Additional context")



class PerformanceBudget(BaseModel):
    """Optional performance constraints on a function."""
    p95_latency_ms: int | None = Field(default=None, ge=1, description="95th percentile latency cap in ms")
    max_memory_mb: int | None = Field(default=None, ge=1, description="Peak memory cap in MB")
    complexity: str | None = Field(default=None, description="Big-O complexity, e.g. 'O(n log n)'")


class FunctionContract(BaseModel):
    """Contract for a single function — inputs, output, errors, invariants."""
    name: str
    description: str
    inputs: list[FieldSpec]
    output_type: str
    error_cases: list[ErrorCase] = []
    preconditions: list[str] = []
    postconditions: list[str] = []
    idempotent: bool = False
    is_async: bool = False
    side_effects: list[str] = []
    structured_side_effects: list[SideEffect] = []
    performance_budget: PerformanceBudget | None = None


class DataAccessSideEffect(BaseModel):
    """A specific side effect with classification context."""
    type: str                        # database_read, external_call, file_write, etc.
    classification: str = ""         # PII, PUBLIC, INTERNAL, etc.
    fields: list[str] = []           # ["user.email", "user.created_at"]
    rationale: str = ""


class DataAccessDeclaration(BaseModel):
    """Declares what data tiers a component reads/writes and why."""
    reads: list[str] = []            # classification tiers this component reads
    writes: list[str] = []           # classification tiers this component writes
    rationale: str = ""              # REQUIRED non-empty, must be specific
    side_effects: list[DataAccessSideEffect] = []


class AuthorityDeclaration(BaseModel):
    """Declares what data domains a component owns."""
    domains: list[str] = []          # data domain patterns (empty for non-authoritative)
    rationale: str | None = None     # required string if domains is non-empty


class ConstrainContext(BaseModel):
    """Artifacts loaded from a Constrain output directory."""
    prompt: str = ""
    constraints: dict = {}
    component_map: dict = {}
    trust_policy: dict = {}


class ComponentContract(BaseModel):
    """The interface contract for a single component — the artifact."""
    component_id: str
    name: str
    description: str
    version: int = 1
    types: list[TypeSpec] = []
    functions: list[FunctionContract] = []
    dependencies: list[str] = []
    dependency_contracts: dict[str, list[str]] = {}
    invariants: list[str] = []
    requires: list[str] = []
    processing_register: str = ""
    data_access: DataAccessDeclaration = DataAccessDeclaration()
    authority: AuthorityDeclaration = AuthorityDeclaration()
    # Cross-boundary identifiers this component defines/consumes, each backed by
    # verifiable records (format: boundary-register/1 entries). See
    # pact.boundary_register; validated mechanically by validate_all_contracts.
    boundary_identifiers: list[BoundaryEntry] = []


# ── Preflight Models ─────────────────────────────────────────────────


class RedLine(BaseModel):
    """An inviolable constraint the implementing agent commits to."""
    rule: str
    rationale: str = ""
    action_on_violation: str = "stop_and_report"


class Contingency(BaseModel):
    """A plan B when a specific failure mode is encountered."""
    trigger: str
    response: str
    learned_from: str = ""


class EnvironmentCheck(BaseModel):
    """A pre-execution environment validation."""
    check: str
    passed: bool = False
    detail: str = ""


class PreflightPlan(BaseModel):
    """Operational plan established before implementation begins.

    Only generated when the backend is claude_code — direct API backends
    bypass the Claude Code hook layer where signet-eval enforces these.

    The agent establishes red lines and contingencies at task-specification
    time, before goal pressure exists.  Kindex lessons from previous runs
    inform the plan.
    """
    component_id: str
    red_lines: list[RedLine] = []
    contingencies: list[Contingency] = []
    environment_checks: list[EnvironmentCheck] = []
    kindex_lessons: list[str] = []
    created_at: str = ""


# ── Test Models ──────────────────────────────────────────────────────


class TestCase(BaseModel):
    """A single test case derived from a contract."""
    __test__ = False  # Prevent pytest collection
    id: str
    description: str
    function: str
    category: Literal["happy_path", "edge_case", "error_case", "invariant"]
    setup_description: str = ""
    mock_dependencies: dict[str, str] = {}
    input_values: dict[str, str] = {}
    input_description: str = ""
    expected_output_description: str = ""
    expected_error: str = ""
    assertions: list[str] = []

    @model_validator(mode="before")
    @classmethod
    def _coerce_llm_types(cls, data: dict) -> dict:
        """Coerce non-string values from LLM output to strings/JSON strings."""
        if not isinstance(data, dict):
            return data
        # Coerce string fields that LLMs sometimes return as lists/dicts/ints
        str_fields = {
            "id", "description", "function", "setup_description",
            "input_description", "expected_output_description",
            "expected_error",
        }
        for field in str_fields:
            if field in data and not isinstance(data[field], str):
                data[field] = _json.dumps(data[field])
        # Coerce dict[str,str] fields
        for field in ("input_values", "mock_dependencies"):
            if field in data and isinstance(data[field], dict):
                data[field] = {
                    k: _json.dumps(v) if not isinstance(v, str) else v
                    for k, v in data[field].items()
                }
        return data


class ContractTestSuite(BaseModel):
    """Executable test suite generated from a contract."""
    component_id: str
    contract_version: int
    test_cases: list[TestCase] = []
    test_language: str = "python"  # Valid values: "python", "typescript", "rust"
    generated_code: str = ""

    @model_validator(mode="before")
    @classmethod
    def _coerce_test_cases(cls, data: dict) -> dict:
        """LLMs sometimes return test_cases as a JSON string instead of a list.

        Multiple fallback strategies for malformed JSON:
        1. Direct json.loads
        2. Repair trailing commas + retry
        3. ast.literal_eval (handles Python-ish syntax)
        4. Regex extraction of individual objects
        """
        if isinstance(data, dict) and "test_cases" in data:
            tc = data["test_cases"]
            if isinstance(tc, str):
                tc = tc.strip()
                if not tc:
                    data["test_cases"] = []
                    return data
                # Strategy 1: direct parse
                try:
                    parsed = _json.loads(tc)
                    if isinstance(parsed, list):
                        data["test_cases"] = parsed
                        return data
                except (_json.JSONDecodeError, ValueError):
                    pass
                # Strategy 2: repair common issues and retry
                import re as _re
                repaired = _re.sub(r",\s*([}\]])", r"\1", tc)
                try:
                    parsed = _json.loads(repaired)
                    if isinstance(parsed, list):
                        data["test_cases"] = parsed
                        return data
                except (_json.JSONDecodeError, ValueError):
                    pass
                # Strategy 3: ast.literal_eval (handles single quotes, Python exprs)
                import ast as _ast
                try:
                    parsed = _ast.literal_eval(tc)
                    if isinstance(parsed, list):
                        data["test_cases"] = parsed
                        return data
                except (ValueError, SyntaxError):
                    pass
                # Strategy 4: if all else fails, empty list so adoption continues
                # The test authoring will retry via assess() correction prompt
                data["test_cases"] = []
        return data


class TestFailure(BaseModel):
    """Details of a single test failure."""
    __test__ = False  # Prevent pytest collection
    test_id: str
    test_description: str = ""
    error_message: str = ""
    stdout: str = ""
    stderr: str = ""


class TestResults(BaseModel):
    """Aggregated test run results."""
    __test__ = False  # Prevent pytest collection
    total: int = 0
    passed: int = 0
    failed: int = 0
    errors: int = 0
    failure_details: list[TestFailure] = []
    timestamp: str = ""

    @property
    def all_passed(self) -> bool:
        # total == 0 means all tests were skipped (no failures) — treat as passing.
        # Test-file-not-found produces errors > 0, so it still fails correctly.
        return self.failed == 0 and self.errors == 0


# ── Interview Models ─────────────────────────────────────────────────


class AnswerSource(StrEnum):
    """Where an answer came from — provenance tracking."""
    UNKNOWN = "unknown"
    USER_INTERACTIVE = "user_interactive"
    AUTO_ASSUMPTION = "auto_assumption"
    INTEGRATION_SLACK = "integration_slack"
    INTEGRATION_LINEAR = "integration_linear"
    CLI_APPROVE = "cli_approve"


class AuditedAnswer(BaseModel):
    """An answer with full provenance."""
    question_id: str
    answer: str
    source: AnswerSource
    confidence: float = Field(ge=0.0, le=1.0, description="Match confidence for auto-filled")
    timestamp: str = Field(default="", description="ISO 8601 timestamp")
    matched_assumption: str | None = Field(default=None, description="Which assumption was matched, if any")
    row_id: SkipJsonSchema[str] = ""


class QuestionRow(BaseModel):
    """Stable identity and original wording of one occurrence in the saved list."""
    id: str = Field(default_factory=lambda: uuid4().hex)
    text: str


class _QuestionText(str):
    """Carry identity through ordinary list edits while remaining a string key."""
    row_id: str


class _QuestionList(list[str]):
    """Bare strings inserted into this list are new, even after a clear."""

    def insert(self, index: SupportsIndex, text: str, /) -> None:
        # A move (pop then insert) keeps the ID. A copy must not take the
        # original's ID, even if inserted before it.
        if isinstance(text, _QuestionText) and any(
            isinstance(q, _QuestionText) and q.row_id == text.row_id for q in self
        ):
            text = str(text)
        super().insert(index, text)

    def append(self, text: str, /) -> None:
        self.insert(len(self), text)

    def extend(self, texts: Iterable[str], /) -> None:
        for text in list(texts):
            self.append(text)

    def __iadd__(self, texts: Iterable[str]) -> Self:
        self.extend(texts)
        return self


def _legacy_row_id(identifier: str, rows: list[QuestionRow]) -> str | None:
    """Resolve zero-based q_000 and one-based q1 before any edits."""
    match = re.fullmatch(r"q(_?)([0-9]+)", identifier.strip(), re.IGNORECASE)
    if not match:
        return None
    digits = match[2].lstrip("0") or "0"
    if len(digits) > len(str(len(rows))):
        return None
    index = int(digits) - (0 if match[1] else 1)
    return rows[index].id if 0 <= index < len(rows) else None


def _ordered_matches(left: list[str], right: list[str]) -> dict[int, int]:
    """Keep only placements forced by the surrounding unchanged questions."""
    # For texts with no lost copies on the right, the left occurrences
    # must form a subsequence. Compare its earliest and latest embeddings.
    counts, available = Counter(left), Counter(right)
    required = {q for q in counts if counts[q] <= available[q]}

    def scan(step: int) -> dict[int, int]:
        candidates = iter(range(len(right))[::step])
        pairs = {}
        for i in range(len(left))[::step]:
            if left[i] not in required:
                continue
            for j in candidates:
                if right[j] == left[i]:
                    pairs[i] = j
                    break
            else:
                return {}  # Rows moved out of order.
        return pairs

    first, last = scan(1), scan(-1)
    return {i: j for i, j in first.items() if last.get(i) == j}


def _match_question_rows(
    rows: list[QuestionRow], questions: list[str],
) -> tuple[dict[int, QuestionRow], set[str]]:
    """Return known survivors and texts with unresolved old occurrences."""
    if not rows:
        return {}, set()
    if isinstance(questions, _QuestionList) or any(isinstance(q, _QuestionText) for q in questions):
        by_id = {row.id: row for row in rows}
        counts = Counter(q.row_id for q in questions if isinstance(q, _QuestionText))
        unresolved = {row.text for row in rows if counts[row.id] > 1}
        return {
            i: by_id[q.row_id] for i, q in enumerate(questions)
            if isinstance(q, _QuestionText) and counts[q.row_id] == 1
            and q.row_id in by_id and by_id[q.row_id].text == q
        }, unresolved

    before = [row.text for row in rows]
    if before == questions:
        return dict(enumerate(rows)), set()

    # Distinct questions can move freely. For duplicates without explicit
    # identities, check both deletions and insertions for an unambiguous fit.
    old, new = Counter(before), Counter(questions)
    unique = {row.text: row for row in rows if old[row.text] == new[row.text] == 1}
    matched = {i: unique[q] for i, q in enumerate(questions) if q in unique}
    matched.update({i: rows[j] for i, j in _ordered_matches(questions, before).items()})
    matched.update({i: rows[j] for j, i in _ordered_matches(before, questions).items()})
    # An unmatched new copy could be any unmatched old copy of that text.
    # Preserve this uncertainty across saves instead of guessing a source.
    retained = {row.id for row in matched.values()}
    return matched, {row.text for row in rows if row.id not in retained}


InterviewVersion = tuple[Path, bytes | None]


class InterviewResult(BaseModel):
    """Output of the interview phase — risks, ambiguities, questions, acceptance criteria."""
    risks: list[str] = []
    ambiguities: list[str] = []
    questions: list[str] = []
    assumptions: list[str] = []
    acceptance_criteria: list[str] = []
    user_answers: dict[str, str] = {}
    approved: bool = False
    audited_answers: list[AuditedAnswer] = []
    processing_register: str = ""
    readiness_profile: ReadinessProfile = Field(default_factory=ReadinessProfile)

    # Persistence metadata is local to Pact, never requested from an agent.
    question_rows: SkipJsonSchema[list[QuestionRow]] = []
    revision: SkipJsonSchema[str] = ""
    _source: InterviewVersion | None = PrivateAttr(default=None)

    @property
    def answered_count(self) -> int:
        return sum(q in self.user_answers for q in self.questions)

    def model_post_init(self, __context: object) -> None:
        # Bind positional legacy audits before a caller can edit the list.
        self.bind_questions(original=self.question_rows)

    def bind_questions(self, *, original: list[QuestionRow] | None = None) -> None:
        """Carry identities through edits and bind any newly supplied audits."""
        matched, unresolved = _match_question_rows(self.question_rows, self.questions)
        counts = Counter(row.id for row in self.question_rows)
        rows = []
        texts = []
        for i, q in enumerate(self.questions):
            row = matched.get(i)
            if row is None or not row.id or counts[row.id] != 1:
                row = QuestionRow(text=q)
            rows.append(row)
            text = _QuestionText(q)
            text.row_id = row.id
            texts.append(text)

        unplaced = set()
        for i, audit in enumerate(self.audited_answers):
            if not audit.row_id:
                row_id = _legacy_row_id(audit.question_id, original or rows)
                if row_id:
                    self.audited_answers[i] = audit.model_copy(update={"row_id": row_id})
                elif not self.question_rows:
                    # A legacy file may have lost a copy before its first
                    # load. A position past the end makes the remaining
                    # attribution for that value uncertain.
                    unplaced.add(audit.answer)

        if unresolved or unplaced:
            for i, row in enumerate(rows):
                answer = self.user_answers.get(row.text)
                if answer is not None and (
                    answer in unplaced or (i not in matched and row.text in unresolved)
                ):
                    self.audited_answers.append(AuditedAnswer(
                        question_id=f"q_{i:03d}", row_id=row.id, answer=answer,
                        source=AnswerSource.UNKNOWN, confidence=0.0,
                    ))

        self.questions = _QuestionList(texts)
        self.question_rows = rows

    def current_audits(self) -> list[AuditedAnswer]:
        """Use the latest record for each surviving row only while its answer matches."""
        latest = {a.row_id: a for a in self.audited_answers}
        records = []
        for i, row in enumerate(self.question_rows):
            audit = latest.get(row.id)
            if audit and audit.answer == self.user_answers.get(row.text):
                records.append(audit.model_copy(update={"question_id": f"q_{i:03d}"}))
        return records


# ── Interview V2 Models ─────────────────────────────────────────────


class QuestionType(StrEnum):
    """Types of interview questions with validation semantics."""
    FREETEXT = "freetext"
    BOOLEAN = "boolean"
    ENUM = "enum"
    NUMERIC = "numeric"


class InterviewQuestion(BaseModel):
    """A typed interview question with validation."""
    id: str = Field(description="Unique question identifier, e.g. q_001")
    text: str = Field(description="The question text")
    question_type: QuestionType = QuestionType.FREETEXT
    options: list[str] = Field(default_factory=list, description="Valid options for enum type")
    default: str = Field(default="", description="Default answer if auto-approved")
    range_min: float | None = Field(default=None, description="Min value for numeric type")
    range_max: float | None = Field(default=None, description="Max value for numeric type")
    depends_on: str | None = Field(default=None, description="Question ID this depends on")
    depends_value: str | None = Field(default=None, description="Required answer on depends_on to show this question")


def validate_answer(question: InterviewQuestion, answer: str) -> str | None:
    """Validate an answer against question type constraints.

    Returns None if valid, error message string if invalid.

    Rules:
      - BOOLEAN: answer in ("yes", "no", "true", "false")
      - ENUM: answer in question.options (case-insensitive)
      - NUMERIC: parseable as float, within range if specified
      - FREETEXT: non-empty string
    """
    if question.question_type == QuestionType.BOOLEAN:
        if answer.lower() not in ("yes", "no", "true", "false"):
            return f"Boolean question requires yes/no/true/false, got '{answer}'"
        return None

    if question.question_type == QuestionType.ENUM:
        lower_options = [o.lower() for o in question.options]
        if answer.lower() not in lower_options:
            return f"Answer '{answer}' not in valid options: {question.options}"
        return None

    if question.question_type == QuestionType.NUMERIC:
        try:
            val = float(answer)
        except ValueError:
            return f"Numeric question requires a number, got '{answer}'"
        if question.range_min is not None and val < question.range_min:
            return f"Value {val} below minimum {question.range_min}"
        if question.range_max is not None and val > question.range_max:
            return f"Value {val} above maximum {question.range_max}"
        return None

    # FREETEXT
    if not answer.strip():
        return "Freetext answer cannot be empty"
    return None


# ── Research & Planning Models ───────────────────────────────────────


class ResearchFinding(BaseModel):
    """A single finding from best-practices research."""
    topic: str
    finding: str
    source: str
    relevance: str
    confidence: float = Field(ge=0.0, le=1.0)


class ResearchReport(BaseModel):
    """Output of the research phase — before any work begins."""
    task_summary: str
    findings: list[ResearchFinding] = []
    recommended_approach: str = ""
    alternatives_considered: list[str] = []
    risks: list[str] = []
    compliance_notes: list[str] = []


class PlanEvaluation(BaseModel):
    """Self-evaluation of a plan before execution."""
    plan_summary: str
    efficiency_assessment: str = ""
    compliance_assessment: str = ""
    risk_assessment: str = ""
    decision: Literal["proceed", "revise", "escalate"] = "proceed"
    revision_notes: str = ""


# ── Decomposition Models ─────────────────────────────────────────────


class EngineeringDecision(BaseModel):
    """A decision made during decomposition."""
    ambiguity: str
    decision: str
    rationale: str


class DecompositionNode(BaseModel):
    """A node in the decomposition tree — recursive structure."""
    component_id: str
    name: str
    description: str
    depth: int = 0
    parent_id: str = ""
    children: list[str] = []
    contract: ComponentContract | None = None
    implementation_status: Literal[
        "pending", "contracted", "implemented", "tested", "failed"
    ] = "pending"
    test_results: TestResults | None = None


class DecompositionTree(BaseModel):
    """Full decomposition tree — all nodes indexed by component_id."""
    root_id: str
    nodes: dict[str, DecompositionNode] = {}

    def leaves(self) -> list[DecompositionNode]:
        """Return leaf nodes (no children)."""
        return [n for n in self.nodes.values() if not n.children]

    def children_of(self, node_id: str) -> list[DecompositionNode]:
        """Return child nodes of a given node."""
        node = self.nodes.get(node_id)
        if not node:
            return []
        return [self.nodes[c] for c in node.children if c in self.nodes]

    def parent_of(self, node_id: str) -> DecompositionNode | None:
        """Return parent node."""
        node = self.nodes.get(node_id)
        if not node or not node.parent_id:
            return None
        return self.nodes.get(node.parent_id)

    def topological_order(self) -> list[str]:
        """Return component IDs in dependency order (leaves first).

        Visits ALL nodes, not just those reachable from root,
        to handle trees with orphaned subtrees.
        """
        visited: set[str] = set()
        order: list[str] = []

        def visit(node_id: str) -> None:
            if node_id in visited:
                return
            visited.add(node_id)
            node = self.nodes.get(node_id)
            if node:
                for child_id in node.children:
                    visit(child_id)
                order.append(node_id)

        # Start from root, then sweep any orphaned nodes
        visit(self.root_id)
        for node_id in self.nodes:
            if node_id not in visited:
                visit(node_id)
        return order

    def leaf_parallel_groups(self) -> list[list[str]]:
        """All leaves can run simultaneously (they're independent in a tree).

        Returns a single group containing all leaf component IDs.
        """
        leaf_ids = [n.component_id for n in self.leaves()]
        return [leaf_ids] if leaf_ids else []

    def non_leaf_parallel_groups(self) -> list[list[str]]:
        """Non-leaves at same depth can integrate in parallel. Deepest first.

        Returns groups ordered deepest-first so children finish before parents.
        """
        depth_map: dict[int, list[str]] = {}
        for node in self.nodes.values():
            if node.children:  # non-leaf only
                depth_map.setdefault(node.depth, []).append(node.component_id)

        # Deepest first
        return [depth_map[d] for d in sorted(depth_map, reverse=True)]

    def subtree(self, node_id: str) -> list[str]:
        """Return all node IDs in the subtree rooted at node_id (inclusive)."""
        result: list[str] = []

        def collect(nid: str) -> None:
            result.append(nid)
            node = self.nodes.get(nid)
            if node:
                for child_id in node.children:
                    collect(child_id)

        collect(node_id)
        return result


# ── I/O Tracing Models ───────────────────────────────────────────────


class IOTrace(BaseModel):
    """Captured I/O at a component boundary."""
    component_id: str
    function: str
    inputs: dict[str, str] = {}
    output: str = ""
    error: str = ""
    duration_ms: float = 0.0
    sub_traces: list[IOTrace] = []


class TraceDiagnosis(BaseModel):
    """Diagnosis from I/O trace analysis."""
    failing_test: str
    root_cause: Literal[
        "implementation_bug", "contract_bug", "glue_bug", "design_bug"
    ]
    component_id: str
    explanation: str
    suggested_fix: str = ""


# ── Failure Tracking ─────────────────────────────────────────────────


class FailureRecord(BaseModel):
    """Record of a failure for the design document."""
    component_id: str
    failure_type: str
    description: str
    resolution: str = ""
    timestamp: str = ""


# ── Design Document ──────────────────────────────────────────────────


class DesignDocument(BaseModel):
    """Living design document — auto-maintained throughout the run."""
    project_id: str
    title: str
    summary: str = ""
    decomposition_tree: DecompositionTree | None = None
    engineering_decisions: list[EngineeringDecision] = []
    failure_history: list[FailureRecord] = []
    lessons_learned: list[str] = []
    version: int = 1


# ── Run State ────────────────────────────────────────────────────────


class ComponentTask(BaseModel):
    """Tracks a single component's progress through the pipeline."""
    component_id: str
    status: Literal[
        "pending", "researching", "contracting", "testing",
        "implementing", "integrating", "completed", "failed"
    ] = "pending"
    attempts: int = 0
    last_error: str = ""


class RunState(BaseModel):
    """Mutable lifecycle state for a pact run."""
    id: str
    project_dir: str
    status: Literal["active", "paused", "completed", "failed", "budget_exceeded"] = "active"
    phase: Literal[
        "interview", "shape", "decompose", "contract", "preflight",
        "implement", "integrate", "arbiter", "polish", "retrospective",
        "diagnose", "complete"
    ] = "interview"
    component_tasks: list[ComponentTask] = []
    interview_result: InterviewResult | None = None
    total_cost_usd: float = 0.0
    total_tokens: int = 0
    last_check_in: str = ""
    created_at: str = ""
    completed_at: str = ""
    pause_reason: str = ""
    phase_cycles: int = 0
    health_snapshot: dict = {}  # Serialized HealthMetrics, accumulates across phases
    processing_register: str = ""
    audit_commit: str = ""  # Last synced audit repo commit hash
    arbiter_response: dict = {}  # Persisted Arbiter gate result
    constrain_context: dict = {}  # Loaded Constrain artifacts (serialized)

    def record_tokens(self, input_tokens: int, output_tokens: int, cost: float) -> None:
        self.total_tokens += input_tokens + output_tokens
        self.total_cost_usd += cost

    def pause(self, reason: str) -> None:
        self.status = "paused"
        self.pause_reason = reason

    def fail(self, reason: str) -> None:
        self.status = "failed"
        self.pause_reason = reason
        self.completed_at = datetime.now().isoformat()

    def complete(self) -> None:
        self.status = "completed"
        self.completed_at = datetime.now().isoformat()


# ── Gate Result ──────────────────────────────────────────────────────


class GateResult(BaseModel):
    """Whether a validation gate passed or failed."""
    passed: bool
    reason: str
    details: list[str] = []


# ── Learning ─────────────────────────────────────────────────────────


class LearningEntry(BaseModel):
    """A single learning from a project run."""
    id: str
    lesson: str
    category: Literal[
        "contract_pattern", "test_pattern", "implementation_pattern",
        "integration_pattern", "failure_mode", "domain_convention",
    ]
    component_id: str = ""
    source_project_id: str = ""
    confidence: float = Field(ge=0.0, le=1.0)
    created_at: str = ""


# ── Artifact Metadata (PBOM) ─────────────────────────────────────


class ArtifactMetadata(BaseModel):
    """Provenance metadata for a generated artifact."""
    pact_version: str = "0.3.0"
    model: str = Field(default="", description="Model ID that generated this artifact")
    component_id: str = ""
    artifact_type: Literal["contract", "test_suite", "implementation", "composition"] = "contract"
    contract_version: int = 1
    cost_input_tokens: int = 0
    cost_output_tokens: int = 0
    cost_usd: float = 0.0
    timestamp: str = Field(default="", description="ISO 8601 generation timestamp")
    run_id: str = Field(default="", description="Unique run identifier")


# ── Spec-Compliance Audit ─────────────────────────────────────────


class RequirementCoverage(BaseModel):
    """Coverage assessment for a single spec requirement."""
    requirement: str = Field(description="The requirement extracted from the spec")
    status: Literal["covered", "partial", "gap"] = Field(description="Coverage status")
    evidence: str = Field(default="", description="Which component/code covers this requirement")
    notes: str = Field(default="", description="Explanation of partial coverage or gap")


class SpecAuditResult(BaseModel):
    """Result of comparing spec requirements against implementations."""
    requirements: list[RequirementCoverage] = Field(default_factory=list)
    covered_count: int = 0
    partial_count: int = 0
    gap_count: int = 0
    total_count: int = 0
    summary: str = Field(default="", description="Human-readable summary")


# ── Certification ────────────────────────────────────────────────────


class CertificationArtifact(BaseModel):
    """Tamper-evident proof that an implementation satisfies all contracts and tests.

    Produced by the orchestrator after running visible + Goodhart tests from the
    audit repo against implementations in the code repo. The self_hash field
    provides integrity: zero it, serialize, SHA-256 the JSON, compare.
    """
    version: str = "1.0"
    project_id: str = ""
    timestamp: str = ""
    verdict: Literal["pass", "fail", "partial"] = "fail"

    # Artifact hashes (SHA-256 of file contents)
    tree_hash: str = ""
    contract_hashes: dict[str, str] = {}       # cid -> sha256
    test_hashes: dict[str, str] = {}           # cid -> sha256 of contract_test_suite.json
    goodhart_hashes: dict[str, str] = {}       # cid -> sha256 of goodhart_test_suite.json
    emission_hashes: dict[str, str] = {}       # cid -> sha256 of emission_test source; "" means the file was absent

    # Test result summaries
    visible_results: dict[str, dict] = {}      # cid -> {total, passed, failed}
    goodhart_results: dict[str, dict] = {}     # cid -> {total, passed, failed}
    emission_results: dict[str, dict] = {}     # cid -> {total, passed, failed}

    # Provenance
    audit_repo_url: str = ""
    audit_commit: str = ""
    code_commit: str = ""
    components: list[str] = []
    summary: str = ""

    # Self-integrity: SHA-256 of this artifact with self_hash=""
    self_hash: str = ""
