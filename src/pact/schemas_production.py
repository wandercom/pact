"""Schemas for Pact's optional production-readiness artifact pack."""

from __future__ import annotations

import re
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, Field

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


_CLAUSE_BREAK = re.compile(
    r"\s(?:and|or|at|under|during|with|when|where|while|if|but|for|then|unless)(?=\s|$)"
    r"|&&|\|\||[,;，@&|(](?:\s*[^\W\d]|$)|\.\s|\s[^\w\s]\s",
    re.IGNORECASE,
)
_RIGHT_OPERAND = re.compile(r"=?\s*[+±−-]?\.?[\w($]")
_BOUND_WORD = re.compile(r"\s*[^\s<>]+(?=\s+\S)")
_NUMERIC_BOUND = re.compile(r"=?\s*[+±−-]?\.?\d")
_LEFT_NUMBER = re.compile(r"(?<![\w.])(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\s*\Z")
_NUMBERED_NAME = re.compile(r"\d+(?:(?:st|nd|rd|th)\b|[-_][^\W\d])", re.IGNORECASE)
_COMMAND_VERB = re.compile(
    r"(?P<clause>(?:^|[.,:;]|\bthen)\s*)?"
    r"\b(?:run|execute|check|inspect|verify|use|retry|try|repeat|set)\s+\Z",
    re.IGNORECASE,
)
_COMMAND_SUFFIX = re.compile(
    r"\s*(?:now|here|first|[a-z]+ly|\d+\s*(?:(?:more\s+)?times?|x))\b",
    re.IGNORECASE,
)
_REPEAT_ADVERB = re.compile(r"\s*(?:once|twice|again)\b(?=\s*[.!?,;]|\s*$)", re.IGNORECASE)
_FILENAME_SUFFIX = re.compile(r"\d+\.[^\W\d]")


def _is_comparison(match: re.Match[str]) -> bool:
    # In "a < b and c > d" the angles belong to separate clauses. Inspect
    # the last '<' so a preceding comparison cannot hide a real <slot>.
    text = match.string
    end = match.end()
    opening = text.rfind("<", match.start(), end)
    if opening < 0 or not _RIGHT_OPERAND.match(text, end) or _REPEAT_ADVERB.match(text, end):
        return False

    body = text[opening + 1:end - 1]
    terms = body.removeprefix("=").strip()
    joined = _CLAUSE_BREAK.search(terms)
    single_bound = joined is not None and len(terms[:joined.start()].split(maxsplit=1)) == 1
    compact = body == terms and opening > 0 and text[opening - 1].isspace() and text[end] != "="

    # Limit lookback to the preceding clause even in a long series of checks.
    start = text.rfind(">", 0, opening) + 1
    command = _COMMAND_VERB.search(text, start, opening)
    first_number = _NUMERIC_BOUND.match(terms)
    second_number = _NUMERIC_BOUND.match(text, end)
    numbered = _NUMBERED_NAME.match(terms)
    numeric_pair = first_number and second_number and not numbered

    # Commands can take a bracketed argument followed by a repetition count.
    # Only infer a command at a clause boundary or before a tight <slot>.
    standalone = command and command.group("clause") is not None
    if command and (standalone or compact) and _COMMAND_SUFFIX.match(text, end):
        if not (numeric_pair and single_bound):
            return False

    # Numeric bounds can have arbitrary units and intervening words. A
    # numbered label like "2nd check" still needs evidence of two clauses.
    if numeric_pair:
        return bool(re.search(r"[\s,;，@&|(]", terms))

    # A chain such as 0<x>-1 needs a complete number on the left.
    # A digit at the end of a name in v2<sample>3.log is insufficient.
    if second_number and terms.isidentifier():
        return bool(_LEFT_NUMBER.search(text, start, opening))

    if not opening or _FILENAME_SUFFIX.match(text, end):
        return False
    if not joined and not re.search(r"\n[ \t]*[^\W\d]", terms):
        return False

    if compact and command and (not second_number or numbered):
        word = _BOUND_WORD.match(text, end)
        if word and not _CLAUSE_BREAK.match(text, word.end()):
            return False

    # In "<target and success rate>" the join immediately follows the
    # bound. A conjunction buried inside an instruction is insufficient.
    if compact or (standalone and not first_number):
        return single_bound or (not joined and not text[end].isspace())
    return True


def _validate_required_text(value: str) -> str:
    # Import here because production_validation imports these schemas.
    from pact.production_validation import PLACEHOLDER_RE

    # Avoid scanning the same unclosed tail for every '<' in a long rule.
    end = len(value)
    if "<" in value:
        end = value.rfind(">") + 1
        if not end:
            return value
    for match in PLACEHOLDER_RE.finditer(value, 0, end):
        if not _is_comparison(match):
            raise ValueError("Text must not be blank or contain a placeholder.")
    return value


RequiredText = Annotated[str, AfterValidator(_validate_required_text)]


class PreflightRule(BaseModel):
    """A pre-committed implementation constraint or fallback."""

    id: RequiredText
    rule: RequiredText
    trigger: str = ""
    action: str = ""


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

    id: RequiredText
    category: RequiredText
    description: RequiredText
    evidence_kind: EvidenceKind
    evidence_source: str = ""
    status: GateStatus = "pending"
    evidence: list[str] = Field(default_factory=list)
    justification: str = ""
    review_ref: str = ""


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
