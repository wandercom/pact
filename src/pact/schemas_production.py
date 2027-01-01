"""Schemas for Pact's optional production-readiness artifact pack."""

from __future__ import annotations

import re
from typing import Literal
from unicodedata import category

from pydantic import BaseModel, Field, ValidationInfo, field_validator

from pact.readiness import ReadinessProfile


EvidenceKind = Literal["derived", "external", "not_applicable"]
GateStatus = Literal["pending", "satisfied", "not_applicable"]
FindingSeverity = Literal["error", "warning", "info"]
StaticCheckStatus = Literal["pass", "fail", "not_detected", "skipped"]
StaticCheckSeverity = Literal["critical", "warning", "suggestion", "info"]


class TrustAssertion(BaseModel):
    """A machine-checkable claim about a runtime capability or boundary."""

    id: str
    actor: str
    capability: str
    condition: str
    status: GateStatus = "pending"
    evidence_kind: EvidenceKind = "derived"
    evidence: list[str] = Field(default_factory=list)
    justification: str = ""
    review_ref: str = ""


class TrustPolicy(BaseModel):
    """Collection of trust assertions for the production artifact pack."""

    trust_assertions: list[TrustAssertion] = Field(default_factory=list)


class ControlEntry(BaseModel):
    """A control mapped to enforcement and evidence."""

    id: str
    control: str
    enforcement: str
    status: GateStatus = "pending"
    evidence_kind: EvidenceKind = "external"
    evidence: list[str] = Field(default_factory=list)
    justification: str = ""
    review_ref: str = ""


class ControlMatrix(BaseModel):
    """Collection of production controls and their evidence state."""

    controls: list[ControlEntry] = Field(default_factory=list)


class ThreatEntry(BaseModel):
    """A threat, its mitigation, and its residual status."""

    id: str
    threat: str
    boundary: str
    mitigation: str
    status: Literal["open", "mitigated", "accepted", "not_applicable"] = "open"
    evidence: list[str] = Field(default_factory=list)
    justification: str = ""


class ThreatModel(BaseModel):
    """Collection of identified threats and mitigations."""

    assets: list[str] = Field(default_factory=list)
    actors: list[str] = Field(default_factory=list)
    boundaries: list[str] = Field(default_factory=list)
    threats: list[ThreatEntry] = Field(default_factory=list)


class ArchitectureLaw(BaseModel):
    """An invariant that the implementation must preserve."""

    id: str
    statement: str
    rationale: str
    evidence: list[str] = Field(default_factory=list)


class ArchitectureLaws(BaseModel):
    """Collection of implementation invariants."""

    laws: list[ArchitectureLaw] = Field(default_factory=list)


# Unicode opening and closing punctuation, including paired quotation marks.
_OPENING_PUNCTUATION = {"Ps", "Pi"}
_CLOSING_PUNCTUATION = {"Pe", "Pf"}
_PERCENT_SIGNS = "%‰‱٪﹪％"
_SIGNS = {"+", "-", "−", "±"}
_QUOTES = "'\"`"

# Quoted values may contain apostrophes or escaped quotes. Keep every
# angle bracket visible, including those inside quotes or code spans.
_QUOTED_OPERAND = re.compile(
    r"""
    "(?:\\"|[^"<>])+"
    | (?!\b'\b)'(?!\s*')(?:\\'|\b'\b|[^'<>])+'
    | `[^`<>]+`
    | [“”][^“”<>]*” | [‘’][^‘’<>]*’
    | (?<!\S)(?:""|'\s*')(?=[\s.,;:]|$)
    """,
    re.VERBOSE,
)


def _operand_gap(match: re.Match[str]) -> str:
    """Remove padding inside groups and between a number and its sign or unit."""
    left = match.string[match.start() - 1]
    right = match.string[match.end()]
    if left in "<>=" or right in "<>=" or match.string.startswith("->", match.end()):
        return match[0]
    if category(left) in _OPENING_PUNCTUATION or left in _SIGNS:
        return ""
    if category(right) in _CLOSING_PUNCTUATION or right in _PERCENT_SIGNS:
        return ""
    # A currency symbol can prefix an amount or follow its digits.
    if category(left) == "Sc" or (left.isdigit() and category(right) == "Sc"):
        return ""
    return match[0]


def _has_operand(token: str, *, before: bool) -> bool:
    """Check the end of the token facing the comparison sign."""
    value = token.rstrip(_QUOTES) if before else token.lstrip(_QUOTES)
    if not value or value in _SIGNS:
        return False
    edge = value[-1] if before else value[0]
    if category(edge) in (_OPENING_PUNCTUATION if before else _CLOSING_PUNCTUATION):
        return False
    # A quote can touch a value (6", f(x)') or a separator (builds/").
    # In the latter case, the word beyond the separator isn't an operand.
    if token != value and category(edge) not in _OPENING_PUNCTUATION | _CLOSING_PUNCTUATION:
        value = edge
    grouped = category(value[0]) in _OPENING_PUNCTUATION
    return any(
        c.isalnum()
        or c in "_#"
        or c in _PERCENT_SIGNS
        or (grouped and category(c) == "Po")
        or (category(c).startswith("S") and c not in "<>=|")
        for c in value
    )


def _validate_gate_text(value: str, info: ValidationInfo) -> str:
    text = value.strip()
    if not text or text.casefold() in {"todo", "tbd", "fixme", "na", "n/a", "placeholder"}:
        raise ValueError("Must not be blank or a placeholder.")
    if "<" not in text or ">" not in text:
        return value

    operators: set[int] = set()
    if info.field_name in {"description", "rule"}:
        text = _QUOTED_OPERAND.sub("_", text)
        # Keep quotes wrapped directly around a prompt attached to its brackets.
        text = re.sub(r"""(['"`])\s+(<[^<>]+>)\s+\1""", r"\1\2\1", text)
        # Match "( value )" like "(value)" without changing the field.
        text = re.sub(r"(?<=\S)\s+(?=\S)", _operand_gap, text)

        # The lookahead lets chained comparisons share an operand.
        for match in re.finditer(r"(?<!\S)(\S+)\s+([<>]=?|->|=>)(?=\s+(\S+))", text):
            left, _, right = match.groups()
            if _has_operand(left, before=True) and _has_operand(right, before=False):
                operators.add(match.start(2))

    # Track a prompt separately so an inner comparison cannot consume its
    # closing bracket, as in "<latency < limit > before release".
    prompt_open = False
    openings = 0
    for match in re.finditer(r"<>|->|=>|[<>]", text):
        sign = match[0]
        if sign == "<>":
            continue
        is_operator = match.start() in operators
        if sign == "<":
            openings += 1
            if not is_operator:
                prompt_open = True
        elif openings:
            if sign in {"->", "=>"} and (is_operator or not prompt_open):
                continue
            if prompt_open or not is_operator:
                raise ValueError("Must not contain an angle-bracketed placeholder.")
            openings -= 1
    return value


class PreflightRule(BaseModel):
    """A pre-committed implementation constraint or fallback."""

    id: str
    rule: str
    trigger: str = ""
    action: str = ""

    _validate_text = field_validator("id", "rule")(_validate_gate_text)


class ProductionPreflight(BaseModel):
    """Production-specific self-constraints and fallback plan."""

    red_lines: list[PreflightRule] = Field(default_factory=list)
    contingencies: list[PreflightRule] = Field(default_factory=list)


class LiveValidationReport(BaseModel):
    """Result of a live end-to-end validation run."""

    status: Literal["pending", "passed", "failed"] = "pending"
    environment: str = ""
    command: str = ""
    evidence: list[str] = Field(default_factory=list)
    notes: str = ""


class GateItem(BaseModel):
    """One falsifiable production-readiness gate item."""

    id: str
    category: str
    description: str
    evidence_kind: EvidenceKind
    evidence_source: str = ""
    status: GateStatus = "pending"
    evidence: list[str] = Field(default_factory=list)
    justification: str = ""
    review_ref: str = ""

    _validate_text = field_validator("id", "category", "description")(_validate_gate_text)


class ProductionGate(BaseModel):
    """The machine-checkable production-readiness gate."""

    version: str = "1"
    items: list[GateItem] = Field(..., min_length=1)


class NaRecord(BaseModel):
    """Explicit justification for a non-applicable gate or control."""

    item_id: str
    justification: str
    review_ref: str


class NaRegister(BaseModel):
    """Collection of non-applicable records."""

    items: list[NaRecord] = Field(default_factory=list)


class ProductionManifest(BaseModel):
    """Metadata describing the production artifact pack."""

    version: str = "1"
    profile: str = "production-readiness"
    artifact_dir: str = "production"
    source_fingerprint: str = ""
    validated_at: str = ""
    max_age_hours: int = 168
    readiness: ReadinessProfile = Field(default_factory=ReadinessProfile)
    required_files: list[str] = Field(default_factory=list)
    derived_sources: list[str] = Field(default_factory=list)


class ProductionFinding(BaseModel):
    """A validation finding emitted by the production gate."""

    severity: FindingSeverity
    artifact_id: str = ""
    item_id: str = ""
    message: str


class StaticCheckResult(BaseModel):
    """Result of a deterministic static production check."""

    check_id: str
    title: str
    status: StaticCheckStatus
    severity: StaticCheckSeverity = "info"
    evidence: list[str] = Field(default_factory=list)
    reason: str = ""


class ProductionValidationReport(BaseModel):
    """Result of validating a production-readiness artifact pack."""

    passed: bool = False
    checked_files: list[str] = Field(default_factory=list)
    current_source_fingerprint: str = ""
    declared_source_fingerprint: str = ""
    derived_evidence: dict[str, list[str]] = Field(default_factory=dict)
    static_checks: list[StaticCheckResult] = Field(default_factory=list)
    findings: list[ProductionFinding] = Field(default_factory=list)

    @property
    def error_count(self) -> int:
        return sum(1 for finding in self.findings if finding.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for finding in self.findings if finding.severity == "warning")
