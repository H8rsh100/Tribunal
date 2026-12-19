"""Canonical schemas, enums, and outcomes for leakage detection."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator

from tribunal.spec import (
    JsonValue,
    canonical_json_bytes,
    normalize_for_canonical_json,
    sha256_canonical,
)


class LeakClass(StrEnum):
    """Canonical leakage class identifiers from LEAK_TAXONOMY.md v2."""

    L1 = "L1"
    L2 = "L2"
    L3 = "L3"
    L4 = "L4"
    L5 = "L5"
    L6 = "L6"
    L7 = "L7"
    L8 = "L8"
    L1_L8 = "L1_L8"


class LeakStatus(StrEnum):
    """Tri-state leakage detector outcome matching VERDICT_RULES.md status strings."""

    DETECTED = "DETECTED"
    NOT_DETECTED = "NOT_DETECTED"
    UNDETECTABLE = "UNDETECTABLE"


class UndetectableReason(StrEnum):
    """Machine-readable reason codes explaining UNDETECTABLE or diagnostic outcomes."""

    NONE = "NONE"
    NONDETERMINISTIC_PIPELINE = "NONDETERMINISTIC_PIPELINE"
    NO_WHITE_BOX_PIPELINE = "NO_WHITE_BOX_PIPELINE"
    NO_SELECTION_LOG = "NO_SELECTION_LOG"
    NO_REFERENCE_HISTORY = "NO_REFERENCE_HISTORY"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
    UNSUPPORTED_UNIVERSE_COLUMN = "UNSUPPORTED_UNIVERSE_COLUMN"
    MISSING_TIMESTAMP_OR_FOLD = "MISSING_TIMESTAMP_OR_FOLD"


class PipelineSpec(BaseModel):
    """Contract metadata describing a white-box evaluation pipeline."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    target_col: str = Field(min_length=1)
    feature_input_cols: tuple[str, ...] = Field(min_length=1)
    time_col: str | None = None
    universe_col: str | None = None
    availability_lag: Annotated[int, Field(ge=0)] = 0
    horizon: Annotated[int, Field(ge=1)] = 1
    seed: int = 0
    deterministic: bool = True

    @field_validator("feature_input_cols")
    @classmethod
    def _validate_non_empty_names(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(not col for col in value):
            msg = "feature_input_cols entries must be non-empty strings."
            raise ValueError(msg)
        return value


class LeakageOutcome(BaseModel):
    """Structured canonical outcome emitted by every Phase 3 leakage detector."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    detector_id: str = Field(min_length=1)
    leak_class: LeakClass
    status: LeakStatus
    reason_code: str = Field(min_length=1)
    attributed_classes: tuple[LeakClass, ...] = ()
    deterministic_by_construction: bool = False
    evidence: dict[str, JsonValue] = Field(default_factory=dict)
    parameters: dict[str, JsonValue] = Field(default_factory=dict)
    seed: int = 0

    def to_canonical_dict(self) -> dict[str, JsonValue]:
        """Return canonical JSON-normalized dict representation."""
        dumped = normalize_for_canonical_json(self.model_dump(mode="json"))
        if not isinstance(dumped, dict):
            msg = "Expected dict from normalized LeakageOutcome."
            raise TypeError(msg)
        return dumped

    def canonical_bytes(self) -> bytes:
        """Return canonical UTF-8 JSON bytes for hashing and logging."""
        return canonical_json_bytes(self.to_canonical_dict())

    def canonical_hash(self) -> str:
        """Return SHA-256 hex digest of canonical JSON representation."""
        return sha256_canonical(self.to_canonical_dict())
