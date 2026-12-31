"""Per-project + daily token/dollar tracking.

Reused from swarm with minimal adaptation. Dissipation boundary:
each project has a dollar cap. No retries on budget exceeded.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import InitVar, dataclass, field
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from threading import RLock
from typing import Annotated, Self

import yaml
from pydantic import (
    BaseModel,
    Field,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    ValidatorFunctionWrapHandler,
    WrapValidator,
    model_serializer,
    model_validator,
)

logger = logging.getLogger(__name__)

# Built-in defaults — overridable via config.yaml model_pricing
# Format: model_id -> (input_cost_per_million, output_cost_per_million)
DEFAULT_MODEL_PRICING: dict[str, tuple[float, float]] = {
    # Anthropic — https://platform.claude.com/docs/en/about-claude/pricing
    "claude-haiku-3": (0.25, 1.25),
    "claude-haiku-3-5": (0.80, 4.00),
    "claude-haiku-4-5-20251001": (1.00, 5.00),
    "claude-sonnet-4": (3.00, 15.00),
    "claude-sonnet-4-5-20250929": (3.00, 15.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-sonnet-5": (2.00, 10.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-4": (15.00, 75.00),
    "claude-opus-4-1": (15.00, 75.00),
    "claude-opus-4-5": (5.00, 25.00),
    "claude-opus-4-6": (5.00, 25.00),
    "claude-opus-4-7": (5.00, 25.00),
    "claude-opus-4-8": (5.00, 25.00),
    "claude-opus-5": (5.00, 25.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-fable-5": (10.00, 50.00),
    "claude-fable-5-1": (10.00, 50.00),
    "claude-mythos-5": (10.00, 50.00),
    "claude-mythos-5-1": (10.00, 50.00),
    # OpenAI — https://developers.openai.com/api/docs/pricing
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4-turbo": (10.00, 30.00),
    "o3": (2.00, 8.00),
    "o3-mini": (1.10, 4.40),
    # Google Gemini — https://ai.google.dev/gemini-api/docs/pricing
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-3.1-pro-preview": (2.00, 12.00),
    "gemini-3-flash-preview": (0.50, 3.00),
}

# Active pricing table — starts as defaults, can be updated
_active_pricing: dict[str, tuple[float, float]] = dict(DEFAULT_MODEL_PRICING)


def set_model_pricing_table(overrides: dict[str, tuple[float, float]]) -> None:
    """Override the pricing table with user-configured values."""
    _active_pricing.update(overrides)


def get_model_pricing_table() -> dict[str, tuple[float, float]]:
    """Return the current active pricing table."""
    return dict(_active_pricing)


def pricing_for_model(model: str) -> tuple[float, float]:
    """Look up (input_cost, output_cost) per million tokens."""
    if model in _active_pricing:
        return _active_pricing[model]
    for key, pricing in _active_pricing.items():
        if key.startswith(model) or model.startswith(key.rsplit("-", 1)[0]):
            return pricing
    logger.warning("Unknown model %r — defaulting to Haiku rates", model)
    return _active_pricing.get(
        "claude-haiku-4-5-20251001",
        DEFAULT_MODEL_PRICING["claude-haiku-4-5-20251001"],
    )


def estimate_tokens(text: str) -> int:
    """Content-aware token estimation without a tokenizer.

    Conservative (rounds up) to avoid budget underruns.
    """
    if not text:
        return 0
    sample = text[:2000]
    symbols = sum(1 for c in sample if c in '{}[]()=<>+*&|!@#$%^;:.,/')
    ratio = symbols / max(len(sample), 1)
    chars_per_token = 3.5 if ratio > 0.08 else (4.5 if ratio < 0.03 else 4.0)
    return max(1, int(len(text) / chars_per_token + 0.5))


class BudgetExceeded(Exception):
    """Raised when a budget cap is hit."""


_Amount = Fraction | float

# Fraction arithmetic can yield between reading a total and writing it back.
_spend_lock = RLock()

# A backend call can suspend while another model uses the same tracker.
_call_rates: ContextVar[tuple[BudgetTracker, tuple[float, float]] | None] = ContextVar(
    "pact_call_rates", default=None,
)


class _PreciseFloat(float):
    """Carry extra digits with a rate, quote, or phase total across copies and pickle."""

    exact: Decimal | Fraction

    def __new__(cls, exact: Decimal | Fraction) -> _PreciseFloat:
        value = super().__new__(cls, _as_float(exact))
        value.exact = exact
        return value

    def __reduce__(self) -> tuple:
        return type(self), (self.exact,)


class _DefaultAmount(float):
    """Distinguish omitted arguments from an explicit cap or a zero price."""


# PyYAML dispatches on exact types and otherwise treats float subclasses as objects.
for _amount_type in (_PreciseFloat, _DefaultAmount):
    yaml.SafeDumper.add_multi_representer(_amount_type, yaml.SafeDumper.represent_float)
    yaml.Dumper.add_multi_representer(_amount_type, yaml.Dumper.represent_float)


def _exact(value: _Amount) -> _Amount:
    """Use the decimal spelling of finite floats, with no fixed precision cutoff."""
    if isinstance(value, _PreciseFloat):
        return Fraction(value.exact)
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, float) and math.isfinite(value):
        return Fraction(str(float(value)))
    return value


def _as_float(value: _Amount | Decimal) -> float:
    """Keep the public float range even when the exact total exceeds it."""
    try:
        return float(value)
    except OverflowError:
        return math.inf if value > 0 else -math.inf


def _stored_float(
    value: _Amount | Decimal, precise_type: type[_PreciseFloat] = _PreciseFloat,
) -> float:
    """Use a plain float whenever its decimal spelling retains the entire amount."""
    rounded = _as_float(value)
    if isinstance(value, (Decimal, Fraction)) and _exact(rounded) != value:
        return precise_type(value)
    return rounded


def _amounts(left: _Amount, right: _Amount) -> tuple[_Amount, _Amount]:
    left, right = _exact(left), _exact(right)
    # Preserve float behavior for NaN and infinity, even alongside huge totals.
    if isinstance(left, float) or isinstance(right, float):
        return _as_float(left), _as_float(right)
    return left, right


def _add(left: _Amount, right: _Amount) -> _Amount:
    left, right = _amounts(left, right)
    return left + right


class _BudgetRatio(_PreciseFloat):
    """Compare spend ratios with decimal limits before rounding either side."""

    def __lt__(self, other: float) -> bool:
        return self.exact < _exact(other)

    def __le__(self, other: float) -> bool:
        return self.exact <= _exact(other)

    def __gt__(self, other: float) -> bool:
        return self.exact > _exact(other)

    def __ge__(self, other: float) -> bool:
        return self.exact >= _exact(other)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, (int, float, Fraction)):
            return self.exact == _exact(other)
        if isinstance(other, Decimal):
            return self.exact == other
        return NotImplemented

    def __ne__(self, other: object) -> bool:
        return not (self == other)

    def __hash__(self) -> int:
        return hash(self.exact)


class _ProjectSpend(_PreciseFloat):
    """Keep the exact numerator when callers divide spend by a budget."""

    def __truediv__(self, other: float) -> float:
        total = _exact(other)
        if isinstance(total, Fraction) and total:
            return _stored_float(Fraction(self.exact) / total, _BudgetRatio)
        return super().__truediv__(other)


@dataclass
class BudgetTracker:
    """Tracks per-project spend in dollars."""

    per_project_cap: float = _DefaultAmount(10.00)
    daily_cap: float = 50.00
    input_cost_per_million: float = _DefaultAmount(0.0)
    output_cost_per_million: float = _DefaultAmount(0.0)
    max_usd: InitVar[float | str | None] = field(default=None, kw_only=True)

    _project_spend: float = 0.0
    _project_tokens_in: int = 0
    _project_tokens_out: int = 0
    _daily_spend: float = 0.0
    _day_start: float = field(default_factory=lambda: time.monotonic())
    _cache_creation_tokens: int = 0
    _cache_read_tokens: int = 0

    # Keep pricing provenance out of the dataclass constructor and exported totals.
    _auto_priced = False

    def __post_init__(self, max_usd: float | str | None) -> None:
        # An explicit per_project_cap takes precedence over the audit alias.
        if isinstance(self.per_project_cap, _DefaultAmount):
            if isinstance(max_usd, str):
                max_usd = _read_rate(max_usd)
            self.per_project_cap = max_usd if max_usd is not None else float(self.per_project_cap)

    def __setattr__(self, name: str, value: object) -> None:
        # Callers can set prices directly, including zero, even after backend creation.
        if name in ("input_cost_per_million", "output_cost_per_million") and self._auto_priced:
            super().__setattr__("_auto_priced", False)
        super().__setattr__(name, value)

    def ensure_model_pricing(self, model: str) -> tuple[float, float] | None:
        """Refresh automatic prices unless the caller has supplied either price."""
        with _spend_lock:
            if (
                isinstance(self.input_cost_per_million, _DefaultAmount)
                and isinstance(self.output_cost_per_million, _DefaultAmount)
            ):
                _load_pricing_overrides()
            elif not self._auto_priced:
                return None

            rates = pricing_for_model(model) if model else (0.0, 0.0)
            self.input_cost_per_million, self.output_cost_per_million = rates
            self._auto_priced = True
            return rates

    @contextmanager
    def pricing_for_call(self, model: str) -> Iterator[None]:
        """Keep this call's prices across awaits, retries, and validated token recording."""
        rates = self.ensure_model_pricing(model)
        if rates is None:
            yield
            return
        if not model:
            raise ValueError("Specify a model or supply explicit input and output token prices")
        token = _call_rates.set((self, rates))
        try:
            yield
        finally:
            _call_rates.reset(token)

    def set_model_pricing(self, model: str) -> None:
        inp, out = pricing_for_model(model)
        with _spend_lock:
            self.input_cost_per_million = inp
            self.output_cost_per_million = out

    def tokens_to_dollars(self, input_tokens: int, output_tokens: int) -> float:
        rates = _call_rates.get()
        if rates is not None and rates[0] is self:
            inp, out = rates[1]
        else:
            inp, out = self.input_cost_per_million, self.output_cost_per_million
        input_cost = _exact(input_tokens) * _exact(inp)
        output_cost = _exact(output_tokens) * _exact(out)
        return _stored_float(_add(input_cost, output_cost) / 1_000_000)

    def _maybe_reset_day(self) -> None:
        if time.monotonic() - self._day_start >= 86400:
            self._daily_spend = 0.0
            self._day_start = time.monotonic()

    def start_project(self) -> None:
        """Reset per-project tracking for a new run."""
        with _spend_lock:
            self._project_spend = 0.0
            self._project_tokens_in = 0
            self._project_tokens_out = 0

    def record_tokens(self, input_tokens: int, output_tokens: int) -> bool:
        """Record token usage. Returns False if budget exceeded."""
        with _spend_lock:
            self._maybe_reset_day()
            cost = _exact(self.tokens_to_dollars(input_tokens, output_tokens))
            project_spend = _add(self._project_spend, cost)
            daily_spend = _add(self._daily_spend, cost)
            self._project_spend, self._daily_spend = (
                _stored_float(project_spend), _stored_float(daily_spend),
            )
            self._project_tokens_in += input_tokens
            self._project_tokens_out += output_tokens

        if project_spend > _exact(self.per_project_cap):
            logger.warning(
                "Per-project budget exceeded: $%.4f > $%.2f",
                _as_float(project_spend), self.per_project_cap,
            )
            return False
        if daily_spend > _exact(self.daily_cap):
            logger.warning(
                "Daily budget exceeded: $%.4f > $%.2f",
                _as_float(daily_spend), self.daily_cap,
            )
            return False
        return True

    def record_tokens_validated(
        self,
        reported_in: int,
        reported_out: int,
        prompt_text: str = "",
        response_text: str = "",
    ) -> bool:
        """Record tokens with cross-validation. Uses max(reported, estimated)."""
        est_in = estimate_tokens(prompt_text) if prompt_text else reported_in
        est_out = estimate_tokens(response_text) if response_text else reported_out
        final_in = max(reported_in, est_in)
        final_out = max(reported_out, est_out)

        if prompt_text and reported_in > 0:
            r = est_in / reported_in
            if r > 1.5 or r < 0.67:
                logger.warning("Token discrepancy (in): reported=%d est=%d", reported_in, est_in)
        if response_text and reported_out > 0:
            r = est_out / reported_out
            if r > 1.5 or r < 0.67:
                logger.warning("Token discrepancy (out): reported=%d est=%d", reported_out, est_out)

        return self.record_tokens(final_in, final_out)

    def is_exceeded(self) -> bool:
        """Check if budget is exceeded without recording."""
        return _exact(self._project_spend) > _exact(self.per_project_cap)

    def any_cap_exceeded(self) -> bool:
        """Check both exact totals before a request without recording a charge."""
        with _spend_lock:
            self._maybe_reset_day()
            return self.is_exceeded() or _exact(self._daily_spend) > _exact(self.daily_cap)

    @property
    def project_spend(self) -> float:
        spent = _exact(self._project_spend)
        if isinstance(spent, Fraction) and spent:
            return _ProjectSpend(spent)
        return _as_float(spent)

    @property
    def project_tokens(self) -> tuple[int, int]:
        return self._project_tokens_in, self._project_tokens_out

    @property
    def budget_remaining(self) -> float:
        """Remaining budget for the current project."""
        spent, cap = _amounts(self._project_spend, self.per_project_cap)
        return max(0.0, _as_float(cap - spent))

    @property
    def spend_percentage(self) -> float:
        """Percentage of project budget spent (0.0 - 100.0+)."""
        spent, cap = _amounts(self._project_spend, self.per_project_cap)
        if cap <= 0:
            return 100.0
        return _as_float(spent / cap * 100)

    @property
    def daily_spend(self) -> float:
        with _spend_lock:
            self._maybe_reset_day()
            return _as_float(self._daily_spend)

    def record_cache_tokens(self, creation: int, read: int) -> None:
        """Record prompt cache token usage."""
        self._cache_creation_tokens += creation
        self._cache_read_tokens += read

    @property
    def cache_creation_tokens(self) -> int:
        return self._cache_creation_tokens

    @property
    def cache_read_tokens(self) -> int:
        return self._cache_read_tokens

    @property
    def cache_hit_rate(self) -> float:
        """Fraction of cacheable tokens that hit cache (0.0 - 1.0)."""
        total = self._cache_creation_tokens + self._cache_read_tokens
        if total == 0:
            return 0.0
        return self._cache_read_tokens / total

    def summary(self) -> dict:
        """Return a dict summarizing all budget and cache metrics."""
        return {
            "project_spend": self.project_spend,
            "project_cap": self.per_project_cap,
            "budget_remaining": self.budget_remaining,
            "spend_percentage": self.spend_percentage,
            "daily_spend": self.daily_spend,
            "tokens_in": self._project_tokens_in,
            "tokens_out": self._project_tokens_out,
            "cache_creation_tokens": self._cache_creation_tokens,
            "cache_read_tokens": self._cache_read_tokens,
            "cache_hit_rate": self.cache_hit_rate,
        }

    def as_dict(self) -> dict:
        """Alias for summary()."""
        return self.summary()


def _preserve_digits(value: object, rounded: float) -> float:
    """Retain original digits after the caller's normal numeric validation."""
    if isinstance(value, _PreciseFloat):
        return value
    if not math.isfinite(rounded):
        return rounded
    if isinstance(value, Fraction):
        return _stored_float(value)
    if isinstance(value, bytes):
        value = value.decode()
    if isinstance(value, (int, str, Decimal)):
        try:
            number = Decimal(value)
        except InvalidOperation:
            # float accepts exponents beyond Decimal's representable range.
            return rounded
        if number.is_finite():
            return _stored_float(number)
    return rounded


def _validate_amount(value: object, handler: ValidatorFunctionWrapHandler) -> float:
    return _preserve_digits(value, handler(value))


_PhaseAmount = Annotated[float, WrapValidator(_validate_amount)]


def _phase_fields(data: object) -> Iterator[tuple[str, dict]]:
    """Only visit phase maps present in this input or selected for export."""
    if isinstance(data, dict):
        for name in ("phase_spend", "phase_caps"):
            values = data.get(name)
            if isinstance(values, dict):
                yield name, values


class PhaseBudget(BaseModel):
    """Budget tracking broken down by pipeline phase."""
    phase_spend: dict[str, _PhaseAmount] = Field(
        default_factory=dict,
        description="Spend per phase: {'interview': 0.50, 'decompose': 1.20, ...}",
    )
    phase_caps: dict[str, _PhaseAmount] = Field(
        default_factory=dict,
        description="Max spend per phase as fraction of total: {'shaping': 0.15}",
    )

    @classmethod
    def model_validate_json(cls, json_data: str | bytes | bytearray, **kwargs) -> Self:
        # Pydantic rounds JSON numbers before field validators see them. Keep
        # its validation (including strict mode) and recover only lost digits.
        model = super().model_validate_json(json_data, **kwargs)
        raw = json.loads(json_data, parse_float=_read_rate)
        for name, incoming in _phase_fields(raw):
            values = getattr(model, name)
            for phase, amount in incoming.items():
                if isinstance(amount, _PreciseFloat) and values.get(phase) == amount:
                    values[phase] = amount
        return model

    @model_serializer(mode="wrap")
    def _dump_totals(self, handler: SerializerFunctionWrapHandler, info: SerializationInfo):
        # Keep public amounts numeric. Hex strings preserve extra digits even
        # when the numerator or denominator exceeds the JSON integer limit.
        with _spend_lock:
            data = handler(self)
            for name, visible in _phase_fields(data):
                key = f"_{name}_exact"
                if info.include is not None and key not in info.include:
                    continue
                if info.exclude and key in info.exclude:
                    continue
                exact = {
                    phase: [hex(part) for part in amount.exact.as_integer_ratio()]
                    for phase, amount in getattr(self, name).items()
                    if (
                        phase in visible and isinstance(amount, _PreciseFloat)
                        and amount.exact != _exact(float(amount))
                    )
                }
                if exact:
                    data[key] = exact
        return data

    @model_validator(mode="before")
    @classmethod
    def _restore_totals(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        data = data.copy()
        for name, values in _phase_fields(data):
            exact = data.pop(f"_{name}_exact", None)
            if not isinstance(exact, dict):
                continue
            restored = values.copy()
            for phase, pair in exact.items():
                if type(values.get(phase)) is not float or not isinstance(pair, list):
                    continue
                try:
                    numerator, denominator = (int(part, 16) for part in pair)
                    amount = _stored_float(Fraction(numerator, denominator))
                except (TypeError, ValueError, ZeroDivisionError):
                    continue
                # An edited or deleted public value takes precedence over stale digits.
                if values[phase] == amount:
                    restored[phase] = amount
            data[name] = restored
        return data

    def record_spend(self, phase: str, amount: float) -> None:
        """Record spending for a specific phase."""
        with _spend_lock:
            total = _add(self.phase_spend.get(phase, 0.0), amount)
            self.phase_spend[phase] = _stored_float(total)

    def check_phase_budget(self, phase: str, total_budget: float) -> bool:
        """Check if phase has budget remaining under its cap.

        Returns True if:
          - phase has no cap (uncapped phases always pass)
          - phase_spend[phase] < phase_caps[phase] * total_budget
        Returns False if cap exceeded.
        """
        if phase not in self.phase_caps:
            return True  # Uncapped phase
        fraction, budget = _amounts(self.phase_caps[phase], total_budget)
        with _spend_lock:
            spent = _exact(self.phase_spend.get(phase, 0.0))
            return spent < fraction * budget

    def phase_summary(self) -> dict[str, dict[str, float]]:
        """Return {phase: {spent, cap_fraction, remaining_fraction}} for tracked phases."""
        result = {}
        all_phases = set(self.phase_spend.keys()) | set(self.phase_caps.keys())
        for phase in sorted(all_phases):
            spent = self.phase_spend.get(phase, 0.0)
            cap = self.phase_caps.get(phase)
            entry: dict[str, float] = {"spent": spent}
            if cap is not None:
                entry["cap_fraction"] = cap
            result[phase] = entry
        return result

    @classmethod
    def from_config(cls, shaping_budget_pct: float = 0.15) -> "PhaseBudget":
        """Create PhaseBudget with standard caps from config.

        Backward compatible: maps shaping_budget_pct to phase_caps["shaping"].
        """
        caps: dict[str, float] = {}
        if shaping_budget_pct > 0:
            caps["shape"] = shaping_budget_pct
        return cls(phase_caps=caps)


# ── External pricing file ─────────────────────────────────────────


DEFAULT_PRICING_PATH = Path("~/.config/pact/model_pricing.json").expanduser()


def _load_pricing_overrides() -> None:
    """Apply the normal file and global config precedence for standalone commands."""
    from pact import config

    if (Path(config.__file__).parents[2] / "config.yaml").exists():
        config.load_global_config()
    elif DEFAULT_PRICING_PATH.exists():
        # Installed packages may lack config.yaml, so load_global_config returns early.
        try:
            set_model_pricing_table(load_pricing_file(DEFAULT_PRICING_PATH))
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            logger.warning("Failed to load pricing file %s: %s", DEFAULT_PRICING_PATH, exc)


def _read_rate(value: str | int | float) -> float:
    """Use the original digits for both JSON numbers and numeric strings."""
    return _preserve_digits(value, float(value))


def _write_rate(rate: float) -> str:
    # json.dumps would serialize a float subclass using only its rounded value.
    if isinstance(rate, _PreciseFloat) and isinstance(rate.exact, Decimal):
        return str(rate.exact)
    return json.dumps(rate)


def load_pricing_file(path: Path = DEFAULT_PRICING_PATH) -> dict[str, tuple[float, float]]:
    """Load model pricing from a JSON file.

    File format: {"model_id": [input_cost, output_cost], ...}
    Returns dict suitable for set_model_pricing_table().
    """
    data = json.loads(path.read_text(), parse_float=str)
    result: dict[str, tuple[float, float]] = {}
    for model_id, costs in data.items():
        if isinstance(costs, list) and len(costs) == 2:
            result[model_id] = (_read_rate(costs[0]), _read_rate(costs[1]))
    return result


def save_pricing_file(
    path: Path = DEFAULT_PRICING_PATH,
    pricing: dict[str, tuple[float, float]] | None = None,
) -> Path:
    """Save pricing table to a JSON file. Defaults to current active pricing.

    Returns the path written to.
    """
    if pricing is None:
        pricing = get_model_pricing_table()
    path.parent.mkdir(parents=True, exist_ok=True)
    entries = []
    for model, costs in sorted(pricing.items()):
        rates = ",\n    ".join(_write_rate(rate) for rate in costs)
        entries.append(f"  {json.dumps(model)}: [\n    {rates}\n  ]")
    data = "{\n" + ",\n".join(entries) + "\n}" if entries else "{}"
    path.write_text(data + "\n")
    return path
