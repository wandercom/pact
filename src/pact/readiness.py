"""Readiness profile and AI-authored build spec support.

The profile is intentionally concrete enough to drive downstream prompts:
each dimension has a level plus resolved baseline controls. The interview
confirms or overrides the levels before decomposition consumes them. Build
specs are tracked planning artifacts, so they carry task/config intent rather
than runtime secrets or credentials.

Typical flow: `pact init --spec` or `pact spec apply` loads the build request,
the interview confirms the default levels, and decomposition/contract
authoring consume the resolved profile.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import re
import tempfile
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, is_dataclass
from datetime import datetime, timedelta
from decimal import Decimal, InvalidOperation
from enum import Enum, StrEnum
from pathlib import Path
from typing import Any, get_args, get_origin, get_type_hints

import yaml
from pydantic import (
    BaseModel, ConfigDict, Field, PrivateAttr, TypeAdapter, field_serializer, field_validator, model_validator,
)
from pydantic_core import to_jsonable_python


class ReadinessLevel(StrEnum):
    """Degree of rigor required for a readiness dimension."""

    NONE = "none"
    BASIC = "basic"
    STANDARD = "standard"
    STRICT = "strict"
    REGULATED = "regulated"


class BuildSpecError(ValueError):
    """A build spec could not be read or validated."""


class ReadinessDimension(BaseModel):
    """One readiness dimension with explicit baseline and custom controls."""

    model_config = ConfigDict(extra="forbid")

    level: ReadinessLevel = ReadinessLevel.STANDARD
    controls: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _coerce_shorthand(cls, value: Any) -> Any:
        if isinstance(value, str):
            return {"level": value}
        return value


_LEVEL_ORDER = [
    ReadinessLevel.NONE,
    ReadinessLevel.BASIC,
    ReadinessLevel.STANDARD,
    ReadinessLevel.STRICT,
    ReadinessLevel.REGULATED,
]
_LEVEL_VALUES = ", ".join(level.value for level in _LEVEL_ORDER)


_BASELINE_CONTROLS: dict[str, dict[ReadinessLevel, list[str]]] = {
    "operational_maturity": {
        ReadinessLevel.BASIC: ["Document startup, shutdown, and expected failure behavior."],
        ReadinessLevel.STANDARD: ["Maintain an operator runbook and rollback path."],
        ReadinessLevel.STRICT: ["Define SLOs, capacity assumptions, and escalation behavior."],
        ReadinessLevel.REGULATED: ["Retain change approval and operational evidence."],
    },
    "security": {
        ReadinessLevel.BASIC: ["Validate inputs and keep secrets out of source."],
        ReadinessLevel.STANDARD: ["Use least privilege and negative authorization tests."],
        ReadinessLevel.STRICT: ["Require threat modeling, dependency scanning, and security review."],
        ReadinessLevel.REGULATED: ["Retain audit evidence and enforce separation of duties."],
    },
    "privacy": {
        ReadinessLevel.BASIC: ["Identify personal data and redact sensitive logs."],
        ReadinessLevel.STANDARD: ["Apply data minimization and retention/deletion rules."],
        ReadinessLevel.STRICT: ["Require privacy review and access logging."],
        ReadinessLevel.REGULATED: ["Document lawful basis, DPIA, and consent evidence where applicable."],
    },
    "compliance": {
        ReadinessLevel.BASIC: ["Document applicable obligations and exclusions."],
        ReadinessLevel.STANDARD: ["Map controls to evidence and release checks."],
        ReadinessLevel.STRICT: ["Require compliance review and approval evidence."],
        ReadinessLevel.REGULATED: ["Maintain formal audit pack and retention trail."],
    },
    "gating": {
        ReadinessLevel.BASIC: ["Require contract validation before implementation."],
        ReadinessLevel.STANDARD: ["Require tests and review before release."],
        ReadinessLevel.STRICT: ["Require production gate and live validation before release."],
        ReadinessLevel.REGULATED: ["Require separated approval and signed release evidence."],
    },
    "testing": {
        ReadinessLevel.BASIC: ["Require unit tests for core behavior."],
        ReadinessLevel.STANDARD: ["Require integration and negative-path tests."],
        ReadinessLevel.STRICT: ["Require load, failure-mode, and regression tests."],
        ReadinessLevel.REGULATED: ["Retain traceable test evidence and approvals."],
    },
    "monitoring": {
        ReadinessLevel.BASIC: ["Emit structured logs and error signals."],
        ReadinessLevel.STANDARD: ["Expose health checks and metrics."],
        ReadinessLevel.STRICT: ["Define alerts, dashboards, and SLO monitoring."],
        ReadinessLevel.REGULATED: ["Retain monitoring and audit evidence."],
    },
}


class ReadinessProfile(BaseModel):
    """Concrete readiness requirements for a Pact build."""

    model_config = ConfigDict(extra="forbid")

    operational_maturity: ReadinessDimension = Field(
        default_factory=lambda: ReadinessDimension(level=ReadinessLevel.STANDARD)
    )
    security: ReadinessDimension = Field(
        default_factory=lambda: ReadinessDimension(level=ReadinessLevel.STANDARD)
    )
    privacy: ReadinessDimension = Field(
        default_factory=lambda: ReadinessDimension(level=ReadinessLevel.BASIC)
    )
    compliance: ReadinessDimension = Field(
        default_factory=lambda: ReadinessDimension(level=ReadinessLevel.NONE)
    )
    gating: ReadinessDimension = Field(
        default_factory=lambda: ReadinessDimension(level=ReadinessLevel.STANDARD)
    )
    testing: ReadinessDimension = Field(
        default_factory=lambda: ReadinessDimension(level=ReadinessLevel.STANDARD)
    )
    monitoring: ReadinessDimension = Field(
        default_factory=lambda: ReadinessDimension(level=ReadinessLevel.BASIC)
    )
    notes: str = ""

    def resolved_controls(self) -> dict[str, list[str]]:
        """Return cumulative baseline plus custom controls by dimension."""

        controls: dict[str, list[str]] = {}
        for dimension_name in _BASELINE_CONTROLS:
            dimension = getattr(self, dimension_name)
            resolved: list[str] = []
            for level in _LEVEL_ORDER:
                if level == ReadinessLevel.NONE:
                    continue
                if _LEVEL_ORDER.index(level) > _LEVEL_ORDER.index(dimension.level):
                    break
                resolved.extend(_BASELINE_CONTROLS[dimension_name].get(level, []))
            resolved.extend(dimension.controls)
            controls[dimension_name] = resolved
        return controls

    def render_for_prompt(self) -> str:
        """Render levels and concrete controls for downstream agent prompts."""

        lines = ["Readiness profile:"]
        controls = self.resolved_controls()
        for dimension_name in _BASELINE_CONTROLS:
            dimension = getattr(self, dimension_name)
            label = dimension_name.replace("_", " ")
            lines.append(f"- {label}: {dimension.level}")
            for control in controls[dimension_name]:
                lines.append(f"  - {control}")
        if self.notes:
            lines.append(f"- notes: {self.notes}")
        return "\n".join(lines)


_READINESS_QUESTION_LABELS = {
    "operational_maturity": "operational maturity",
    "security": "security",
    "privacy": "privacy",
    "compliance": "compliance",
    "gating": "gating",
    "testing": "testing",
    "monitoring": "monitoring",
}


def readiness_questions(profile: ReadinessProfile) -> list[str]:
    """Return canonical up-front interview questions for readiness dimensions."""

    questions = []
    for field_name, label in _READINESS_QUESTION_LABELS.items():
        dimension = getattr(profile, field_name)
        questions.append(
            f"Readiness: What level of {label} is required? "
            f"[default: {dimension.level}] [options: {_LEVEL_VALUES}]"
        )
    return questions


def question_dimension(question: str) -> str | None:
    """Return the readiness dimension named by a canonical question."""

    normalized = question.lower()
    if not normalized.startswith("readiness:"):
        return None
    for field_name, label in _READINESS_QUESTION_LABELS.items():
        if label in normalized:
            return field_name
    return None


def default_answer_for_question(question: str) -> str | None:
    """Extract a bracketed default answer from a question."""

    match = re.search(r"\[default:\s*([^\]]+)\]", question, re.IGNORECASE)
    return match.group(1).strip() if match else None


def parse_readiness_level(answer: str) -> ReadinessLevel:
    """Parse a user-supplied readiness level with a useful error."""

    normalized = answer.strip().lower()
    try:
        return ReadinessLevel(normalized)
    except ValueError as exc:
        raise ValueError(
            f"Invalid readiness level {answer!r}; expected one of: {_LEVEL_VALUES}."
        ) from exc


def resolve_readiness_profile(
    profile: ReadinessProfile,
    answers: dict[str, str],
) -> ReadinessProfile:
    """Apply canonical interview answers to a readiness profile."""

    raw = profile.model_dump(mode="python")
    for question, answer in answers.items():
        dimension_name = question_dimension(question)
        if not dimension_name:
            continue
        raw[dimension_name]["level"] = parse_readiness_level(answer)
    return ReadinessProfile.model_validate(raw)


def _spec_value(value: Any) -> Any:
    """Expose record fields without converting the keys of nested mappings to JSON."""
    if isinstance(value, BaseModel) or is_dataclass(value):
        return TypeAdapter(Any).dump_python(value)
    if isinstance(value, Enum):
        return value.value
    return value


def _json_key(key: Any) -> str:
    """Use Pydantic's mapping-key spelling without combining distinct entries."""
    return next(iter(to_jsonable_python({key: None})))


def _json_spec_keys(value: Any) -> Any:
    """Keep text keys verbatim and qualify other keys only on JSON name conflicts."""
    value = _spec_value(value)
    if isinstance(value, Mapping):
        reserved = {key for key in value if isinstance(key, str)}
        result = {}
        for key, item in value.items():
            name = key
            if not isinstance(key, str):
                name = _json_key(key)
                if name in reserved:
                    name = f"{type(key).__name__}:{name}"
                    while name in reserved:
                        name = ":" + name
                reserved.add(name)
            result[name] = _json_spec_keys(item)
        return result
    if isinstance(value, (list, tuple, deque)):
        return [_json_spec_keys(item) for item in value]
    return value


class BuildSpec(BaseModel):
    """AI-authored task/spec input accepted by Pact."""

    model_config = ConfigDict(extra="forbid")

    _source: tuple[Path, bytes] | None = PrivateAttr(default=None)

    version: str = "1"
    task: str = ""
    sops: str = ""
    readiness: ReadinessProfile = Field(default_factory=ReadinessProfile)
    config: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_serializer("config", "metadata", when_used="json")
    def _serialize_mapping(self, value: dict[str, Any]) -> dict[str, Any]:
        return _json_spec_keys(value)

    @field_validator("version")
    @classmethod
    def _validate_version(cls, value: str) -> str:
        if value != "1":
            raise ValueError(f"Unsupported build spec version {value!r}; expected '1'.")
        return value


def default_build_spec() -> BuildSpec:
    """Return a blank AI-editable build spec with default readiness."""

    return BuildSpec()


def _reject_json_constant(token: str) -> None:
    # Python accepts NaN and ±Infinity as JSON extensions. In YAML they
    # are plain words, so leave them to the field-aware YAML loader.
    raise ValueError(f"{token} is not a JSON number")


def _json_mapping(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    mapping = {}
    for key, value in pairs:
        if key in mapping:
            raise BuildSpecError(f"Conflicting mapping keys {key!r} and {key!r}")
        mapping[key] = value
    return mapping


class _Exponent(str):
    """A bare exponent whose spelling may be significant in a text field."""


class _ImplicitFloat(_Exponent):
    """An exponent YAML would normally resolve to a float."""


@dataclass(eq=False)
class _YamlKey:
    """Keep each occurrence separate until its field's key type is known."""

    value: Any
    spelling: str
    source: yaml.MappingNode


def _yaml_mapping(entries: dict[_YamlKey, Any], key_type: Any, *, text_only: bool = False) -> dict:
    # A quoted twin makes the numeric intent explicit. Environment variable
    # names, however, must always be strings for subprocess execution.
    strings = {k.value for k in entries if type(k.value) is str}
    originals = {}
    result = {}
    for entry, item in entries.items():
        key = entry.value
        if isinstance(key, _ImplicitFloat):
            if key_type is str and (text_only or key not in strings):
                key = str(key)
            else:
                key = float(key.replace("_", ""))
        elif isinstance(key, _Exponent):
            key = str(key)
        previous = originals.get(key)
        if previous is not None:
            original, first = previous
            if first.source is entry.source or type(original) is not type(key):
                raise BuildSpecError(
                    f"Conflicting mapping keys {first.spelling!r} ({type(original).__name__}) "
                    f"and {entry.spelling!r} ({type(key).__name__})"
                )
        originals[key] = (key, entry)
        result[key] = item
    return result


class _SpecLoader(yaml.SafeLoader):
    """Keep ambiguous YAML scalars distinguishable from quoted strings."""

    def __init__(self, stream):
        super().__init__(stream)
        self._keys = {}
        self._flattened = set()

    def resolve(self, kind, value, implicit):
        tag = super().resolve(kind, value, implicit)
        if kind is not yaml.ScalarNode or not implicit[0]:
            return tag
        if value in {"Infinity", "-Infinity", "NaN"}:
            return "!exponent"
        if re.fullmatch(
            r"[+-]?(?:[0-9][0-9_]*(?:\.[0-9_]*)?|\.[0-9_]+)[eE][+-]?[0-9]+", value,
        ):
            return "!implicit-float" if tag == "tag:yaml.org,2002:float" else "!exponent"
        return tag

    def construct_scalar(self, node: yaml.ScalarNode) -> str:
        value = super().construct_scalar(node)
        if node.style == '"' and re.search(r"[\ud800-\udfff]", value):
            # YAML decodes each JSON surrogate escape separately.
            return value.encode("utf-16-le", "surrogatepass").decode("utf-16-le")
        return value

    def flatten_mapping(self, node):
        # PyYAML prepends inherited pairs in precedence order. Remember the
        # mapping each pair came from to distinguish duplicates from overrides.
        if node in self._flattened:
            return
        self._flattened.add(node)
        explicit = [pair for pair in node.value if pair[0].tag != "tag:yaml.org,2002:merge"]
        if len(node.value) - len(explicit) > 1:
            raise BuildSpecError("Conflicting mapping keys '<<' and '<<'")
        super().flatten_mapping(node)
        # A merge may discard a repeated alias or override a whole subtree.
        # Check explicit duplicates here, before field-specific resolution.
        seen = {}
        for pair in explicit:
            key_node = pair[0]
            key = self.construct_object(key_node)
            try:
                first = seen.setdefault((isinstance(key, _ImplicitFloat), key), pair)
            except TypeError as exc:
                raise yaml.constructor.ConstructorError(
                    "while constructing a mapping", node.start_mark,
                    "found unhashable key", key_node.start_mark,
                ) from exc
            if first is not pair:
                raise BuildSpecError(
                    f"Conflicting mapping keys {first[0].value!r} and {key_node.value!r}"
                )
            self._keys[id(pair)] = _YamlKey(key, key_node.value, node)

    def construct_mapping(self, node, deep=False):
        if not isinstance(node, yaml.MappingNode):
            return super().construct_mapping(node, deep=deep)
        self.flatten_mapping(node)
        entries = {}
        for pair in node.value:
            # A repeated merge can contribute the very same pair twice.
            entry = self._keys[id(pair)]
            entries.pop(entry, None)
            entries[entry] = self.construct_object(pair[1], deep=deep)
        if node.tag == "tag:yaml.org,2002:set":
            return _yaml_mapping(entries, Any)
        return entries


_SpecLoader.add_constructor("!implicit-float", lambda loader, node: _ImplicitFloat(node.value))
_SpecLoader.add_constructor("!exponent", lambda loader, node: _Exponent(node.value))


def _resolve_exponents(data: Any, *, is_json: bool) -> Any:
    """Resolve ambiguous scalars by field while retaining YAML aliases."""
    from pact.config import EnvironmentSpec, ProjectConfig

    memo: dict[tuple[int, Any, bool], Any] = {}

    def resolve(value: Any, annotation: Any, *, text_only: bool = False) -> Any:
        if type(None) in get_args(annotation):
            annotation = get_args(annotation)[0]
        if isinstance(value, _Exponent):
            if annotation is int:
                number = Decimal(value)
                if not math.isfinite(float(number)) or number != number.to_integral_value():
                    raise ValueError(f"Expected a finite integer, got {value}")
                return int(number)
            if annotation is float or (annotation is Any and (is_json or isinstance(value, _ImplicitFloat))):
                value = float(value)
            else:
                return str(value)
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError(f"Expected a finite number, got {value}")
            if annotation is int:
                if not value.is_integer():
                    raise ValueError(f"Expected an integer, got {value}")
                return int(value)
        if isinstance(value, str):
            value.encode("utf-8")
        if not isinstance(value, (dict, list, tuple, set)):
            return value

        key = (id(value), annotation, text_only)
        if key in memo:
            return memo[key]
        args = get_args(annotation)
        if isinstance(value, dict):
            fields: dict[str, Any] = {}
            if annotation is BuildSpec:
                fields = {**get_type_hints(BuildSpec), "config": ProjectConfig}
            elif annotation is ProjectConfig:
                fields = {**get_type_hints(ProjectConfig), "environment": EnvironmentSpec}
            elif is_dataclass(annotation) or (isinstance(annotation, type) and issubclass(annotation, BaseModel)):
                fields = get_type_hints(annotation)
            key_type, item_type = args if get_origin(annotation) is dict else (Any, Any)
            result = {}
            memo[key] = result
            if not is_json:
                value = _yaml_mapping(value, key_type, text_only=text_only)
            for name, item in value.items():
                result[resolve(name, key_type)] = resolve(
                    item, fields.get(name, item_type),
                    text_only=(annotation is EnvironmentSpec and name == "env_vars")
                    or (annotation is BuildSpec and name == "metadata"),
                )
            return result
        if isinstance(value, list):
            item_type = args[0] if get_origin(annotation) is list else Any
            items = []
            memo[key] = items
            items.extend(resolve(item, item_type) for item in value)
            return items
        return type(value)(resolve(item, Any) for item in value)

    return resolve(data, BuildSpec)


def load_build_spec(path: str | Path) -> BuildSpec:
    """Load an AI-authored build spec from JSON or YAML."""

    path = Path(path)
    try:
        source = path.read_bytes()
        text = source.decode("utf-8")
    except OSError as exc:
        raise BuildSpecError(f"Unable to read build spec {path}: {exc}") from exc

    suffix = path.suffix.lower()
    if suffix not in {".json", ".yaml", ".yml"}:
        raise BuildSpecError(
            f"Unsupported build spec format {suffix or '<none>'}; expected .json, .yaml, or .yml."
        )

    # JSON sources are tracked verbatim under a YAML filename. Keep the
    # original exponent tokens until we know which fields require text.
    try:
        data = json.loads(
            text,
            object_pairs_hook=_json_mapping,
            parse_float=lambda token: _Exponent(token) if "e" in token.lower() else float(token),
            parse_constant=_reject_json_constant,
        )
        is_json = True
    except BuildSpecError:
        raise
    except ValueError as exc:
        if suffix == ".json":
            raise BuildSpecError(f"Unable to parse JSON build spec {path}: {exc}") from exc
        try:
            data = yaml.load(text, Loader=_SpecLoader) or {}
            is_json = False
        except (yaml.YAMLError, UnicodeError) as yaml_exc:
            raise BuildSpecError(f"Unable to parse YAML build spec {path}: {yaml_exc}") from yaml_exc

    try:
        spec = BuildSpec.model_validate(_resolve_exponents(data, is_json=is_json))
        spec._source = (path.resolve(), source)
        return spec
    except (ValueError, InvalidOperation) as exc:
        raise BuildSpecError(f"Invalid build spec {path}: {exc}") from exc


class _SpecDumper(yaml.SafeDumper):
    """Keep native YAML containers and normalize unsupported values individually."""

    def _mapping_key(self, key):
        if isinstance(key, datetime) and key.tzinfo is not None:
            # YAML timestamps only support whole-minute offsets and lose the
            # zone's fold information, which can make two keys compare equal.
            offset = key.utcoffset()
            if offset is not None and (
                offset % timedelta(minutes=1) or offset != key.replace(fold=1 - key.fold).utcoffset()
            ):
                return key.isoformat()
        if type(key) in self.yaml_representers and not isinstance(key, tuple):
            return key
        # Numeric subclasses still need numeric tags. Tuples would load as
        # unhashable lists, so use their JSON key spelling like other fallbacks.
        try:
            return to_jsonable_python(key) if isinstance(key, (int, float)) else _json_key(key)
        except (TypeError, ValueError) as exc:
            raise yaml.representer.RepresenterError("cannot represent mapping key", key) from exc

    def represent_mapping(self, tag, mapping, flow_style=None):
        items = []
        originals = {}
        for key, value in mapping.items():
            normalized = self._mapping_key(key)
            if normalized in originals:
                raise BuildSpecError(f"Conflicting mapping keys {originals[normalized]!r} and {key!r}")
            originals[normalized] = key
            items.append((normalized, value))
        node = super().represent_mapping(tag, items, flow_style)
        # Distinct Python keys (for example two NaNs) can emit the same YAML scalar.
        seen = set()
        for key_node, _ in node.value:
            if not isinstance(key_node, yaml.ScalarNode):
                raise yaml.representer.RepresenterError("cannot represent mapping key", key_node)
            signature = (key_node.tag, key_node.value)
            if signature in seen:
                raise BuildSpecError(f"Conflicting mapping keys {key_node.value!r} and {key_node.value!r}")
            seen.add(signature)
        return node

    def represent_other(self, value):
        if isinstance(value, Mapping):
            return self.represent_dict(value)
        if isinstance(value, (list, tuple, deque, frozenset)):
            return self.represent_list(value)
        normalized = _spec_value(value)
        if normalized is value:
            normalized = to_jsonable_python(value)
            if isinstance(normalized, (dict, list)):
                raise yaml.representer.RepresenterError("cannot safely convert container", type(value))
        return self.represent_data(normalized)


_SpecDumper.add_representer(None, _SpecDumper.represent_other)


class _TrackedSpecDumper(_SpecDumper):
    def _mapping_key(self, key):
        # Only the build spec loader rejects non-finite numbers. Leave native
        # keys in an existing pact.yaml alone.
        if isinstance(key, float) and not math.isfinite(key):
            return _json_key(key)
        return super()._mapping_key(key)


def dump_build_spec(spec: BuildSpec) -> str:
    """Render a build spec as YAML."""

    data = spec.model_dump(mode="json", exclude={"config", "metadata"})
    data.update(config=spec.config, metadata=spec.metadata)
    return yaml.dump(data, Dumper=_TrackedSpecDumper, sort_keys=False)


def _atomic_write_text(path: Path, content: str | bytes) -> None:
    """Write UTF-8 text or original bytes through a same-directory temp file, then atomically replace."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            temp_file.write(content.encode("utf-8") if isinstance(content, str) else content)
            temp_file.flush()
            os.fsync(temp_file.fileno())
        temp_path.replace(path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def apply_build_spec(
    project_dir: str | Path,
    spec: BuildSpec,
    *,
    source_path: str | Path | None = None,
) -> None:
    """Apply a build spec to task, SOPs, config, and tracked spec file."""

    project_dir = Path(project_dir)
    # The directory inode stays stable while all four files are replaced.
    # Hold its lock from the first snapshot through any rollback.
    try:
        fd = os.open(project_dir, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            _apply_build_spec_locked(project_dir, spec, source_path)
        finally:
            os.close(fd)
    except OSError as exc:
        raise BuildSpecError(f"Unable to apply build spec to {project_dir}: {exc}") from exc


def _apply_build_spec_locked(
    project_dir: Path,
    spec: BuildSpec,
    source_path: str | Path | None,
) -> None:
    config_path = project_dir / "pact.yaml"
    destination = project_dir / "build_spec.yaml"
    try:
        # init may have scaffolded over the input since it was parsed.
        if source_path is None:
            destination_content = dump_build_spec(spec).encode("utf-8")
        elif spec._source is not None and spec._source[0] == Path(source_path).resolve():
            destination_content = spec._source[1]
        else:
            destination_content = Path(source_path).read_bytes()
        raw_config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw_config, dict):
            raise BuildSpecError(f"Unable to prepare build spec application for {project_dir}: pact.yaml must be a mapping.")
        raw_config.update(spec.config)
        raw_config["readiness"] = spec.readiness.model_dump(mode="json")
        updates = {
            config_path: yaml.dump(raw_config, Dumper=_SpecDumper, sort_keys=False).encode("utf-8"),
            destination: destination_content,
        }
        if spec.task:
            updates[project_dir / "task.md"] = spec.task.encode("utf-8")
        if spec.sops:
            updates[project_dir / "sops.md"] = spec.sops.encode("utf-8")
    except (OSError, yaml.YAMLError, UnicodeError) as exc:
        raise BuildSpecError(f"Unable to prepare build spec application for {project_dir}: {exc}") from exc

    previous_contents: dict[Path, bytes | None] = {}
    written: list[Path] = []
    try:
        for path in updates:
            previous_contents[path] = path.read_bytes() if path.exists() else None
        for path, content in updates.items():
            _atomic_write_text(path, content)
            written.append(path)
    except OSError as exc:
        rollback_errors: list[str] = []
        for path in reversed(written):
            previous_content = previous_contents[path]
            try:
                if previous_content is None:
                    path.unlink(missing_ok=True)
                else:
                    _atomic_write_text(path, previous_content)
            except OSError as rollback_exc:
                rollback_errors.append(f"{path.name}: {rollback_exc}")
        rollback_detail = f" Rollback errors: {'; '.join(rollback_errors)}." if rollback_errors else ""
        raise BuildSpecError(
            f"Unable to apply build spec to {project_dir}: {exc}.{rollback_detail}"
        ) from exc
