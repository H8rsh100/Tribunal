"""Tests for tribunal.spec: ClaimSpec validation, canonical JSON, and claim_id."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pytest
from pydantic import ValidationError

from tribunal.spec import (
    ALLOWED_BASELINES,
    AuditMode,
    BaselineName,
    ClaimSpec,
    CostModelType,
    CostSpec,
    DataWindow,
    PrimaryMetric,
    canonical_json_bytes,
    parse_claim_spec_json,
    sha256_canonical,
)


def _valid_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "hypothesis": "Momentum signal outperforms random walk on daily equities.",
        "universe_rule": "Top 100 liquid US equities by trailing 60-day dollar volume.",
        "data_window": {"start": "2020-01-01", "end": "2024-12-31"},
        "model_entrypoint": "my_pkg.models:predict_signal",
        "primary_metric": "mean_excess_return_net",
        "registered_baselines": ["buy_and_hold", "flat"],
        "horizon": 5,
        "cost_model": {"model": "proportional_bps", "bps": 5.0},
        "alpha": 0.05,
        "delta": 0.0005,
        "min_fold_consistency": 0.6,
        "planned_trials": 1,
        "audit_mode": "white_box",
        "seed": 42,
    }
    payload.update(overrides)
    return payload


def test_valid_claim_spec_and_canonical_hash() -> None:
    """Valid ClaimSpec builds cleanly and produces deterministic SHA-256 claim_id."""
    spec = ClaimSpec.model_validate(_valid_payload())
    raw = spec.canonical_bytes()
    assert raw == canonical_json_bytes(spec.to_canonical_dict())
    assert b'":' in raw
    assert b'",' in raw
    assert b"\n" not in raw
    assert canonical_json_bytes({"b": 2, "a": 1}) == b'{"a":1,"b":2}'
    assert spec.claim_id == hashlib.sha256(raw).hexdigest()
    assert len(spec.claim_id) == 64


def test_claim_id_invariant_to_key_order_and_whitespace() -> None:
    """Key reordering and whitespace never alter claim_id."""
    base = _valid_payload()
    spec_a = ClaimSpec.model_validate(base)

    reordered = {k: base[k] for k in reversed(list(base.keys()))}
    reordered["data_window"] = {"end": "2024-12-31", "start": "2020-01-01"}
    reordered["cost_model"] = {"bps": 5.0, "model": "proportional_bps"}
    pretty_json = json.dumps(reordered, indent=4)

    spec_b = parse_claim_spec_json(pretty_json)
    assert spec_a.claim_id == spec_b.claim_id
    assert spec_a.canonical_json() == spec_b.canonical_json()


def test_claim_id_changes_on_any_field_modification() -> None:
    """Modifying any single ClaimSpec field changes claim_id."""
    base = ClaimSpec.model_validate(_valid_payload())
    mutated_cases: list[dict[str, Any]] = [
        {"hypothesis": "Different hypothesis."},
        {"universe_rule": "Top 50 liquid US equities."},
        {"data_window": {"start": "2020-01-02", "end": "2024-12-31"}},
        {"model_entrypoint": "my_pkg.models:predict_v2"},
        {
            "primary_metric": "accuracy",
            "registered_baselines": ["majority_class"],
            "cost_model": {"model": "none", "bps": None},
        },
        {"registered_baselines": ["flat"]},
        {"horizon": 10},
        {"cost_model": {"model": "proportional_bps", "bps": 10.0}},
        {"alpha": 0.01},
        {"delta": 0.001},
        {"min_fold_consistency": 0.75},
        {"planned_trials": 3},
        {"audit_mode": "artifact_only"},
        {"seed": 43},
        {"accepted_undetectable_risks": ["L7"]},
    ]
    for override in mutated_cases:
        modified = ClaimSpec.model_validate(_valid_payload(**override))
        assert modified.claim_id != base.claim_id


@pytest.mark.parametrize("required_key", ["alpha", "delta", "min_fold_consistency"])
def test_missing_required_thresholds_raises(required_key: str) -> None:
    """Specs omitting alpha, delta, or min_fold_consistency are invalid."""
    payload = _valid_payload()
    del payload[required_key]
    with pytest.raises(ValidationError):
        ClaimSpec.model_validate(payload)


def test_cost_model_rules_enforced() -> None:
    """Costs apply only to mean_excess_return_net; bps validity is enforced."""
    with pytest.raises(ValidationError):
        ClaimSpec.model_validate(
            _valid_payload(
                primary_metric="accuracy",
                registered_baselines=["majority_class"],
                cost_model={"model": "proportional_bps", "bps": 2.0},
            )
        )

    with pytest.raises(ValidationError):
        CostSpec(model=CostModelType.NONE, bps=1.0)

    with pytest.raises(ValidationError):
        CostSpec(model=CostModelType.PROPORTIONAL_BPS, bps=None)

    with pytest.raises(ValidationError):
        CostSpec(model=CostModelType.PROPORTIONAL_BPS, bps=-0.5)

    zero_bps = ClaimSpec.model_validate(
        _valid_payload(cost_model={"model": "proportional_bps", "bps": 0.0})
    )
    assert zero_bps.cost_model.bps == 0.0


def test_registered_baselines_per_metric_validation() -> None:
    """Each primary_metric permits only its specified baselines without duplicates."""
    for metric, allowed in ALLOWED_BASELINES.items():
        cost_cfg = (
            {"model": "proportional_bps", "bps": 2.5}
            if metric == PrimaryMetric.MEAN_EXCESS_RETURN_NET
            else {"model": "none"}
        )
        spec = ClaimSpec.model_validate(
            _valid_payload(
                primary_metric=metric.value,
                registered_baselines=[b.value for b in sorted(allowed, key=lambda x: x.value)],
                cost_model=cost_cfg,
            )
        )
        assert set(spec.registered_baselines) == allowed

    # Cross-metric baseline mismatch fails.
    with pytest.raises(ValidationError):
        ClaimSpec.model_validate(
            _valid_payload(
                primary_metric="qlike",
                registered_baselines=["zero_forecast"],
                cost_model={"model": "none"},
            )
        )

    # Duplicate baselines fail.
    with pytest.raises(ValidationError):
        ClaimSpec.model_validate(_valid_payload(registered_baselines=["flat", "flat"]))

    # Empty baselines fail.
    with pytest.raises(ValidationError):
        ClaimSpec.model_validate(_valid_payload(registered_baselines=[]))


def test_numeric_and_string_field_bounds() -> None:
    """Invalid bounds for alpha, delta, horizon, consistency, trials, window, entrypoint fail."""
    invalid_overrides: list[dict[str, Any]] = [
        {"alpha": 0.0},
        {"alpha": 0.5},
        {"alpha": -0.05},
        {"delta": 0.0},
        {"delta": -1.0},
        {"min_fold_consistency": 0.0},
        {"min_fold_consistency": 1.1},
        {"horizon": 0},
        {"planned_trials": 0},
        {"hypothesis": "   "},
        {"universe_rule": ""},
        {"model_entrypoint": "no_colon_here"},
        {"model_entrypoint": "pkg:bad-name"},
        {"data_window": {"start": "2024-01-01", "end": "2024-01-01"}},
        {"data_window": {"start": "2025-01-01", "end": "2024-01-01"}},
        {"data_window": {"start": "not-a-date", "end": "2024-01-01"}},
    ]
    for override in invalid_overrides:
        with pytest.raises(ValidationError):
            ClaimSpec.model_validate(_valid_payload(**override))


def test_canonical_json_rejects_nan_and_normalizes_negative_zero() -> None:
    """Canonical serialization rejects non-finite floats and normalizes -0.0."""
    assert canonical_json_bytes({"x": -0.0, "a": 1}) == b'{"a":1,"x":0.0}'
    assert len(sha256_canonical({"a": 1})) == 64

    with pytest.raises(ValueError, match="Non-finite float"):
        canonical_json_bytes({"x": float("nan")})

    with pytest.raises(ValueError, match="Non-finite float"):
        canonical_json_bytes({"x": float("inf")})

    with pytest.raises(TypeError, match="strings"):
        canonical_json_bytes({1: "bad_key"})

    with pytest.raises(TypeError, match="Unsupported type"):
        canonical_json_bytes({"bad": object()})

    assert canonical_json_bytes({"mode": AuditMode.WHITE_BOX, "flag": True}) == (
        b'{"flag":true,"mode":"white_box"}'
    )


def test_enum_and_model_types() -> None:
    """Enumerations, DataWindow datetimes, and strict validation edge cases."""
    window = DataWindow(start="2021-01-01", end="2022-01-01")
    assert window.start == "2021-01-01"
    dt_window = DataWindow(start="2021-01-01T09:30:00", end="2021-01-01T16:00:00+00:00")
    assert dt_window.end.endswith("+00:00")
    assert BaselineName.GARCH11.value == "garch11"
    assert AuditMode.WHITE_BOX.value == "white_box"

    extra_invalid: list[dict[str, Any]] = [
        {"seed": True},
        {"alpha": False},
        {"alpha": float("nan")},
        {"data_window": {"start": 123, "end": "2024-01-01"}},
        {"data_window": {"start": "", "end": "2024-01-01"}},
        {"accepted_undetectable_risks": "L7"},
        {"accepted_undetectable_risks": [" "]},
        {"accepted_undetectable_risks": ["L7", "L7"]},
    ]
    for override in extra_invalid:
        with pytest.raises(ValidationError):
            ClaimSpec.model_validate(_valid_payload(**override))


def test_schema_version_1_golden_regression_and_v2_fields() -> None:
    """Schema v1 preserves Phase 1 claim_id verbatim; schema v2 validates new fields."""
    expected_v1_id = "a98b3e19ec187a6640b676abf6dc96f95541aa64acc7fd2d0639045c5666b21e"
    spec_implicit = ClaimSpec.model_validate(_valid_payload())
    spec_explicit = ClaimSpec.model_validate(_valid_payload(schema_version=1))
    assert spec_implicit.schema_version == 1
    assert spec_implicit.claim_id == expected_v1_id
    assert spec_explicit.claim_id == expected_v1_id
    assert spec_implicit.canonical_bytes() == spec_explicit.canonical_bytes()

    # Schema v1 rejects v2-only fields.
    with pytest.raises(ValidationError):
        ClaimSpec.model_validate(_valid_payload(family_id="momentum_us"))
    with pytest.raises(ValidationError):
        ClaimSpec.model_validate(_valid_payload(deflation_threshold=0.95))

    # Schema v2 requires family_id and deflation_threshold in (0, 1).
    spec_v2 = ClaimSpec.model_validate(
        _valid_payload(
            schema_version=2,
            family_id="  momentum_us  ",
            deflation_threshold=0.95,
        )
    )
    assert spec_v2.schema_version == 2
    assert spec_v2.family_id == "momentum_us"
    assert spec_v2.deflation_threshold == 0.95
    assert spec_v2.claim_id != expected_v1_id
    assert '"schema_version":2' in spec_v2.canonical_json()

    spec_v2_other_fam = ClaimSpec.model_validate(
        _valid_payload(schema_version=2, family_id="momentum_eu", deflation_threshold=0.95)
    )
    spec_v2_other_thr = ClaimSpec.model_validate(
        _valid_payload(schema_version=2, family_id="momentum_us", deflation_threshold=0.90)
    )
    assert spec_v2.claim_id != spec_v2_other_fam.claim_id
    assert spec_v2.claim_id != spec_v2_other_thr.claim_id

    for bad_v2 in (
        {"schema_version": 2},
        {"schema_version": 2, "family_id": "momentum_us"},
        {"schema_version": 2, "deflation_threshold": 0.95},
        {"schema_version": 2, "family_id": "   ", "deflation_threshold": 0.95},
        {"schema_version": 2, "family_id": 123, "deflation_threshold": 0.95},
        {"schema_version": 2, "family_id": "fam", "deflation_threshold": 0.0},
        {"schema_version": 2, "family_id": "fam", "deflation_threshold": 1.0},
        {"schema_version": 2, "family_id": "fam", "deflation_threshold": True},
        {"schema_version": 3, "family_id": "fam", "deflation_threshold": 0.95},
        {"schema_version": True},
    ):
        with pytest.raises(ValidationError):
            ClaimSpec.model_validate(_valid_payload(**bad_v2))
