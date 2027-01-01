"""Schemas for Pact's optional production-readiness artifact pack."""

from __future__ import annotations

import re
from typing import Literal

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


# Allow affixes on quoted literals. An apostrophe within a word can start a
# compact literal (E'a>'), but a contraction must not absorb later comparisons.
_QUOTED_OPERAND = r"""
    (?<!\\)
    (?:
        "(?:[^"\\]|\\.|"")*"
      | (?:(?<!\w)|(?='[^'\s]*')) '(?:[^'\\]|\\.|'')*'
      %s
      | `(?:[^`\\]|\\.)*`
      | “[^“”]*” | ‘[^‘’]*’ | «[^«»]*»
    )
    # A quote inside <'owner or team'> or <'owner's email'> must not end the
    # surrounding string. Punctuation after a quoted sign ('<', '>') does.
    (?!
        (?<=<['"`])
        (?! [)\]}] | [,;/|] (?:[\s'"`]|$) | [.:!?] (?:\s|$) )
        \S (?:[^<>'"`]|(?<=\w)'(?=[\w\s]))* ['"`]>
    )
"""
_QUOTED_OPERAND_RE = re.compile(_QUOTED_OPERAND % "", re.VERBOSE)
# A literal with a prefix and spaces (E'a b>') looks like prose between two
# apostrophes, so it is only read when the text is unfinished without it:
# around a sign that is no operator, or as the operand just before one.
_SPACED_LITERAL = r"""
      | ' (?=[^'<>]*[<>]) %(body)s ' (?!\w)
      | ' %(body)s ' (?=\s+[<>]=?\s)
""" % {"body": r"(?:[^'\\\s]|\\.|''|\s(?![<>]=?\s))*"}
_SPACED_LITERAL_RE = re.compile(_QUOTED_OPERAND % _SPACED_LITERAL, re.VERBOSE)
_COMPACT_LITERAL_RE = re.compile(r"'[^'\s]*'")
_WORD_RE = re.compile(r"\w")
# In a<b and a>=b a value is attached to the sign, unlike the ends of <owner>.
_ATTACHED_RE = re.compile(r">=?\w")
# A complete group can end an operand even without a word inside (COUNT(*),
# queue.size(), rows[*]). Leave any angle signs visible for independent checks.
_GROUPED_OPERAND_RE = re.compile(r"\([^()<>]*\)|\[[^\[\]<>]*\]|\{[^{}<>]*\}")
# Require a value on both sides, allowing prefixes and suffixes ($.limit, 95%)
# in any order around parentheses, as in -(max(0, lag)) and (max(0, lag))%.
# Leave the right operand available for chained comparisons such as x < y > z.
_COMPARISON_RE = re.compile(
    r"(?:\d\.|∞|\w)(?:\s*\)|[^\w\s<>()\[.,;:!?])*"
    r"\s+([<>])=?\s+"
    r"(?=(?:\(\s*|[^\w\s<>()\].,;:!?])*(?:\w|∞|\.\w))"
)
_OPERATOR, _QUOTED, _SPACED = "operator", "quoted", "spaced"


def _check_angle_pairs(value: str, *, comparisons: bool) -> None:
    if "<" not in value or ">" not in value:
        return

    if not comparisons:
        _pair_angles(value, {}, value)
        return
    try:
        _loose_angles(value, _QUOTED_OPERAND_RE)
    except ValueError:
        _loose_angles(value, _SPACED_LITERAL_RE)


def _loose_angles(value: str, quoted: re.Pattern[str]) -> str:
    """Return the unpaired signs that are not operators, or raise for a prompt."""
    if "<" not in value and ">" not in value:
        return ""

    # Masks keep every length, so a sign keeps its place across all lines.
    roles: dict[int, str] = {}
    kept: dict[int, str] = {}
    lines: list[str] = []
    offset = 0
    for line in value.splitlines(keepends=True):
        line = quoted.sub(lambda match: _mask_quoted(match, quoted, roles, kept, offset), line)
        line = _GROUPED_OPERAND_RE.sub(lambda match: "x" * len(match[0]), line)
        # Locate operators without borrowing an operand from another line.
        roles.update((offset + match.start(1), _OPERATOR) for match in _COMPARISON_RE.finditer(line))
        lines.append(line)
        offset += len(line)
    chars = list("".join(lines)) if kept else lines
    for index, sign in kept.items():
        chars[index] = sign
    return _pair_angles("".join(chars), roles, value)


def _mask_quoted(
    match: re.Match[str], quoted: re.Pattern[str], roles: dict[int, str], kept: dict[int, str], offset: int
) -> str:
    # Check prompts inside quotes without pairing literal brackets with outside signs.
    text = match[0]
    loose = _loose_angles(text[1:-1].replace("\\" + text[0], text[0]), quoted)
    line, start, end = match.string, match.start(), match.end()
    prefixed = _WORD_RE.match(line[start - 1 : start])
    if text[0] in "'‘" and (prefixed or _WORD_RE.match(text[-2]) or _WORD_RE.match(line[end : end + 1])):
        # An apostrophe beside a word may be a possessive or a contraction, so
        # '<owner's email>' ends at the first one: keep its sign in view.
        spaced = prefixed and text[0] == "'" and not _COMPACT_LITERAL_RE.match(line, start)
        for index, sign in enumerate(loose, offset + start + 1):
            kept[index] = sign
            roles[index] = _SPACED if spaced else _QUOTED
    return "x" * len(text)


def _pair_angles(text: str, roles: dict[int, str], value: str) -> str:
    # Check each pair independently, including prompts around comparisons.
    message = "Text contains an angle-bracketed placeholder."
    kept = (_QUOTED, _SPACED)
    openings: list[int] = []
    loose: list[int] = []
    bare = 0
    for index, char in enumerate(text):
        if char == "<":
            openings.append(index)
            bare += index not in roles
        if char != ">":
            continue
        role = roles.get(index)
        opener = roles.get(openings[-1]) if openings else _OPERATOR
        if role in kept:
            # A sign kept from a quoted operand closes nothing, but it still
            # ends a bracket (<owner's>'), and a spaced literal needs an operator.
            attached = openings and _WORD_RE.match(value[openings[-1] - 1 : openings[-1]])
            if opener is None and (role == _SPACED or not attached):
                raise ValueError(message)
            if opener in kept and _SPACED in (opener, role):
                raise ValueError(message)
            if not openings:
                loose.append(index)
            continue
        shaft = index
        while value[shaft - 1 : shaft] in ("-", "="):
            shaft -= 1
        if role is None and not bare and shaft < index and not _WORD_RE.match(value[shaft - 1 : shaft]):
            # An arrow after a comparison (x < 5 -> retry) closes no bracket.
            continue
        while opener in kept:
            # '<owner's email>': the sign kept from '<owner' meets a bare one.
            if role is None and (opener == _SPACED or not _ATTACHED_RE.match(value, index)):
                raise ValueError(message)
            openings.pop()
            opener = roles.get(openings[-1]) if openings else _OPERATOR
        if openings:
            start = openings.pop()
            bare -= opener is None
            if index > start + 1 and None in (role, opener):
                raise ValueError(message)
        elif role is None:
            loose.append(index)
    return "".join(text[index] for index in loose + openings if roles.get(index) != _OPERATOR)


def _validate_gate_text(value: str, info: ValidationInfo) -> str:
    if value.strip().casefold() in {"", "todo", "tbd", "fixme", "na", "n/a", "placeholder"}:
        raise ValueError("Text is blank or contains only a placeholder.")
    _check_angle_pairs(value, comparisons=info.field_name in {"description", "rule"})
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
