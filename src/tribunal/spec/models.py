"""Claim specification enums, validation rules, and content hashing."""

from __future__ import annotations

import math
import re
from datetime import UTC, date, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from tribunal.spec.canonical import (
    JsonValue,
    canonical_json_bytes,
    canonical_json_str,
    sha256_canonical,
)

_ENTRYPOINT_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*:[A-Za-z_][A-Za-z0-9_]*$")


class PrimaryMetric(StrEnum):
    """Supported primary evaluation metrics."""

    ACCURACY = "accuracy"
    SQUARED_ERROR = "squared_error"
    ABSOLUTE_ERROR = "absolute_error"
    QLIKE = "qlike"
    MEAN_EXCESS_RETURN_NET = "mean_excess_return_net"


class CostModelType(StrEnum):
    """Supported transaction cost models."""

    NONE = "none"
    PROPORTIONAL_BPS = "proportional_bps"


class BaselineName(StrEnum):
    """Registered baseline identifiers."""

    MAJORITY_CLASS = "majority_class"
    PERSISTENCE = "persistence"
    ZERO_FORECAST = "zero_forecast"
    RANDOM_WALK = "random_walk"
    HISTORICAL_MEAN = "historical_mean"
    GARCH11 = "garch11"
    BUY_AND_HOLD = "buy_and_hold"
    FLAT = "flat"


class AuditMode(StrEnum):
    """Evaluation audit modes."""

    WHITE_BOX = "white_box"
    ARTIFACT_ONLY = "artifact_only"


ALLOWED_BASELINES: dict[PrimaryMetric, frozenset[BaselineName]] = {
    PrimaryMetric.ACCURACY: frozenset({BaselineName.MAJORITY_CLASS, BaselineName.PERSISTENCE}),
    PrimaryMetric.SQUARED_ERROR: frozenset(
        {BaselineName.ZERO_FORECAST, BaselineName.RANDOM_WALK, BaselineName.HISTORICAL_MEAN}
    ),
    PrimaryMetric.ABSOLUTE_ERROR: frozenset(
        {BaselineName.ZERO_FORECAST, BaselineName.RANDOM_WALK, BaselineName.HISTORICAL_MEAN}
    ),
    PrimaryMetric.QLIKE: frozenset({BaselineName.GARCH11, BaselineName.HISTORICAL_MEAN}),
    PrimaryMetric.MEAN_EXCESS_RETURN_NET: frozenset({BaselineName.BUY_AND_HOLD, BaselineName.FLAT}),
}


def _parse_iso_point(raw: str) -> datetime:
    text = raw.strip()
    if not text:
        msg = "DataWindow boundary cannot be empty."
        raise ValueError(msg)
    if "T" in text or " " in text:
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC)
    parsed_date = date.fromisoformat(text)
    return datetime(parsed_date.year, parsed_date.month, parsed_date.day, tzinfo=UTC)


def _reject_bool_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        msg = f"{field_name} must be an integer."
        raise ValueError(msg)
    return value


def _reject_bool_finite_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        msg = f"{field_name} must be a real number."
        raise ValueError(msg)
    number = float(value)
    if not math.isfinite(number):
        msg = f"{field_name} must be finite."
        raise ValueError(msg)
    return number


class DataWindow(BaseModel):
    """Inclusive-start, exclusive-or-ordered date/timestamp window for claim data."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    start: str
    end: str

    @field_validator("start", "end", mode="before")
    @classmethod
    def _validate_iso_string(cls, value: Any) -> str:
        if not isinstance(value, str):
            msg = "DataWindow boundary must be an ISO-8601 date or datetime string."
            raise ValueError(msg)
        stripped = value.strip()
        _parse_iso_point(stripped)
        return stripped

    @model_validator(mode="after")
    def _check_ordering(self) -> DataWindow:
        if _parse_iso_point(self.start) >= _parse_iso_point(self.end):
            msg = "DataWindow start must precede end."
            raise ValueError(msg)
        return self


class CostSpec(BaseModel):
    """Transaction cost specification."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: CostModelType
    bps: float | None = None

    @field_validator("bps", mode="before")
    @classmethod
    def _validate_bps(cls, value: Any) -> float | None:
        if value is None:
            return None
        return _reject_bool_finite_float(value, "bps")

    @model_validator(mode="after")
    def _check_cost_consistency(self) -> CostSpec:
        if self.model == CostModelType.NONE and self.bps is not None:
            msg = "bps must be null when cost model is none."
            raise ValueError(msg)
        if self.model == CostModelType.PROPORTIONAL_BPS and (self.bps is None or self.bps < 0.0):
            msg = "bps must be provided and non-negative for proportional_bps."
            raise ValueError(msg)
        return self


class ClaimSpec(BaseModel):
    """Pre-registered claim specification frozen before touching evaluation data."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int = 1
    hypothesis: str
    universe_rule: str
    data_window: DataWindow
    model_entrypoint: str
    primary_metric: PrimaryMetric
    registered_baselines: tuple[BaselineName, ...]
    horizon: int
    cost_model: CostSpec
    alpha: float
    delta: float
    min_fold_consistency: float
    planned_trials: int
    audit_mode: AuditMode
    seed: int
    accepted_undetectable_risks: tuple[str, ...] = Field(default=())
    family_id: str | None = None
    deflation_threshold: float | None = None

    @field_validator("hypothesis", "universe_rule", mode="before")
    @classmethod
    def _validate_non_empty_text(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            msg = "Field must be a non-empty string."
            raise ValueError(msg)
        return value.strip()

    @field_validator("model_entrypoint", mode="before")
    @classmethod
    def _validate_entrypoint(cls, value: Any) -> str:
        if not isinstance(value, str) or not _ENTRYPOINT_PATTERN.match(value.strip()):
            msg = "model_entrypoint must match 'module:function' format."
            raise ValueError(msg)
        return value.strip()

    @field_validator("schema_version", "horizon", "planned_trials", "seed", mode="before")
    @classmethod
    def _validate_strict_ints(cls, value: Any, info: Any) -> int:
        return _reject_bool_int(value, str(info.field_name))

    @field_validator("family_id", mode="before")
    @classmethod
    def _validate_family_id(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str) or not value.strip():
            msg = "family_id must be a non-empty string."
            raise ValueError(msg)
        return value.strip()

    @field_validator("deflation_threshold", mode="before")
    @classmethod
    def _validate_deflation_threshold(cls, value: Any) -> float | None:
        if value is None:
            return None
        return _reject_bool_finite_float(value, "deflation_threshold")

    @field_validator("alpha", "delta", "min_fold_consistency", mode="before")
    @classmethod
    def _validate_strict_floats(cls, value: Any, info: Any) -> float:
        return _reject_bool_finite_float(value, str(info.field_name))

    @field_validator("accepted_undetectable_risks", mode="before")
    @classmethod
    def _validate_accepted_risks(cls, value: Any) -> tuple[str, ...]:
        if isinstance(value, str):
            msg = "accepted_undetectable_risks must be a sequence of risk strings."
            raise ValueError(msg)
        items = tuple(str(item).strip() for item in value)
        if any(not item for item in items):
            msg = "accepted_undetectable_risks cannot contain empty strings."
            raise ValueError(msg)
        if len(set(items)) != len(items):
            msg = "accepted_undetectable_risks cannot contain duplicates."
            raise ValueError(msg)
        return items

    @model_validator(mode="after")
    def _validate_domain_rules(self) -> ClaimSpec:
        if self.horizon < 1:
            msg = "horizon must be at least 1."
            raise ValueError(msg)
        if self.planned_trials < 1:
            msg = "planned_trials must be at least 1."
            raise ValueError(msg)
        if not (0.0 < self.alpha < 0.5):
            msg = "alpha must lie strictly between 0.0 and 0.5."
            raise ValueError(msg)
        if self.delta <= 0.0:
            msg = "delta must be strictly positive."
            raise ValueError(msg)
        if not (0.0 < self.min_fold_consistency <= 1.0):
            msg = "min_fold_consistency must lie in (0.0, 1.0]."
            raise ValueError(msg)

        if not self.registered_baselines:
            msg = "registered_baselines must contain at least one baseline."
            raise ValueError(msg)
        if len(set(self.registered_baselines)) != len(self.registered_baselines):
            msg = "registered_baselines cannot contain duplicate entries."
            raise ValueError(msg)

        allowed = ALLOWED_BASELINES[self.primary_metric]
        disallowed = [b.value for b in self.registered_baselines if b not in allowed]
        if disallowed:
            msg = (
                f"Baselines {disallowed} are not valid for primary_metric "
                f"{self.primary_metric.value!r}."
            )
            raise ValueError(msg)

        if (
            self.primary_metric != PrimaryMetric.MEAN_EXCESS_RETURN_NET
            and self.cost_model.model != CostModelType.NONE
        ):
            msg = "Costs apply only to mean_excess_return_net."
            raise ValueError(msg)

        if self.schema_version == 1:
            if self.family_id is not None or self.deflation_threshold is not None:
                msg = "family_id and deflation_threshold require schema_version 2."
                raise ValueError(msg)
        elif self.schema_version == 2:
            if self.family_id is None:
                msg = "family_id is required when schema_version is 2."
                raise ValueError(msg)
            if self.deflation_threshold is None or not (0.0 < self.deflation_threshold < 1.0):
                msg = (
                    "deflation_threshold is required and must lie in (0.0, 1.0) "
                    "for schema_version 2."
                )
                raise ValueError(msg)
        else:
            msg = f"Unsupported schema_version: {self.schema_version}. Expected 1 or 2."
            raise ValueError(msg)

        return self

    def to_canonical_dict(self) -> dict[str, JsonValue]:
        """Return a deterministic JSON-ready dictionary of all ClaimSpec fields."""
        from tribunal.spec.canonical import normalize_for_canonical_json

        raw = self.model_dump(mode="json")
        if self.schema_version == 1:
            raw.pop("schema_version", None)
            raw.pop("family_id", None)
            raw.pop("deflation_threshold", None)
        dumped = normalize_for_canonical_json(raw)
        if not isinstance(dumped, dict):
            msg = "Unexpected non-dict canonical serialization for ClaimSpec."
            raise TypeError(msg)
        return dumped

    def canonical_json(self) -> str:
        """Return the canonical UTF-8 JSON string representation."""
        return canonical_json_str(self.to_canonical_dict())

    def canonical_bytes(self) -> bytes:
        """Return the canonical UTF-8 JSON bytes."""
        return canonical_json_bytes(self.to_canonical_dict())

    @property
    def claim_id(self) -> str:
        """Return the SHA-256 hex digest of the canonical ClaimSpec JSON."""
        return sha256_canonical(self.to_canonical_dict())


def parse_claim_spec_json(raw: str | bytes) -> ClaimSpec:
    """Parse and validate a ClaimSpec from JSON string or UTF-8 bytes."""
    return ClaimSpec.model_validate_json(raw)
