"""Tests for tribunal.verdict engine v2: rule 9, section 4a, dependence warning, v1 parity."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from tribunal.multiplicity import append_trial
from tribunal.snapshots import create_snapshot
from tribunal.spec import BaselineName, ClaimSpec, PrimaryMetric
from tribunal.verdict import (
    DeflationBlock,
    FoldInput,
    VerdictReasonCode,
    VerdictStatus,
    evaluate_claim,
)

GOLDEN_V1_HASH = (
    "e7645cf9f0cf47d68cbaf87506e8124a46db4f9a1a6ffd77fd70fd91929693d3"  # pragma: allowlist secret
)
_V1_CLAIM = (
    "e9894cc69fff1fedf5fa0b879430c25f8bc3684c4867b22d8b0676dc153d15a5"  # pragma: allowlist secret
)
_V1_SNAP = (
    "75fa7d15246a64a756b1249152870c7d8dd79b934204f6bc63081275a18372bc"  # pragma: allowlist secret
)
GOLDEN_V1_JSON = (
    '{"baseline_results":[{"baseline":"flat","ci_high":0.03000000000000001,'
    '"ci_low":0.030000000000000002,"effect":0.030000000000000006,'
    '"effective_sample_size":32.32323232323233,"fold_consistency":1.0,'
    '"fold_effects":[0.03,0.03,0.03,0.03],"holm_p_value":0.0,'
    '"mde":3.0442362780325204e-18,"power":1.0,"raw_p_value":0.0,'
    '"test_name":"hac_t_test","variance_estimate":2.3983278552746705e-34}],'
    f'"claim_id":"{_V1_CLAIM}",'
    '"deciding_rule":10,"deflation":null,"detector_outcomes":[],"engine_version":1,'
    '"git_commit":"golden01","reason_code":"PASS",'
    f'"record_hash":"{GOLDEN_V1_HASH}",'
    f'"seed":42,"snapshot_id":"{_V1_SNAP}",'
    '"software_version":"0.1.0","stage_evidence":{"leakage_detectors":{"detected":[],'
    '"evaluated_count":0,"note":"No leakage detectors evaluated (engine_version=1)."},'
    '"multiplicity_6a":{"flat":{"holm_p_value":0.0,"raw_p_value":0.0}},'
    '"power_analysis":{"flat":{"mde":3.0442362780325204e-18,"power":1.0,'
    '"variance_estimate":2.3983278552746705e-34}},"snapshot_integrity":'
    f'{{"snapshot_id":"{_V1_SNAP}",'
    f'"verified":true}},"spec_validation":{{"claim_id":"{_V1_CLAIM}","engine_version":1}}}},'
    '"stages_evaluated":["spec_validation","snapshot_integrity","leakage_detectors",'
    '"power_analysis","primary_tests","multiplicity_6a"],"verdict":"PASS"}'
)


def _make_snapshot(tmp_path: Path) -> tuple[Path, Path, str]:
    csv_path = tmp_path / "d.csv"
    csv_path.write_text("ret\n0.01\n0.02\n", encoding="utf-8")
    pq_path, man_path, snap = create_snapshot(csv_path, tmp_path / "s")
    return pq_path, man_path, snap.snapshot_id


def _spec_v2(**overrides: Any) -> ClaimSpec:
    payload: dict[str, Any] = {
        "schema_version": 2,
        "hypothesis": "Strategy beats flat baseline after global trial deflation.",
        "universe_rule": "Synthetic benchmark.",
        "data_window": {"start": "2022-01-01", "end": "2024-01-01"},
        "model_entrypoint": "pkg.mod:run",
        "primary_metric": "mean_excess_return_net",
        "registered_baselines": ["flat"],
        "horizon": 1,
        "cost_model": {"model": "none", "bps": None},
        "alpha": 0.05,
        "delta": 0.005,
        "min_fold_consistency": 0.75,
        "planned_trials": 10,
        "audit_mode": "white_box",
        "seed": 42,
        "family_id": "mom_us",
        "deflation_threshold": 0.90,
    }
    payload.update(overrides)
    return ClaimSpec.model_validate(payload)


def _folds(
    series_list: list[np.ndarray], baseline: BaselineName = BaselineName.FLAT
) -> list[FoldInput]:
    return [
        FoldInput(
            fold_index=idx,
            target=arr,
            model_predictions=arr,
            baseline_predictions={baseline: np.zeros_like(arr)},
        )
        for idx, arr in enumerate(series_list)
    ]


def test_schema_v1_byte_identical_regression(tmp_path: Path) -> None:
    """Schema version 1 produces exact byte-identical Phase 1 record JSON and hash."""
    pq_path, man_path, snap_id = _make_snapshot(tmp_path)
    spec = ClaimSpec.model_validate(
        {
            "hypothesis": "H",
            "universe_rule": "U",
            "data_window": {"start": "2022-01-01", "end": "2024-01-01"},
            "model_entrypoint": "pkg.mod:run",
            "primary_metric": "mean_excess_return_net",
            "registered_baselines": ["flat"],
            "horizon": 1,
            "cost_model": {"model": "none", "bps": None},
            "alpha": 0.05,
            "delta": 0.01,
            "min_fold_consistency": 0.75,
            "planned_trials": 1,
            "audit_mode": "white_box",
            "seed": 42,
        }
    )
    folds = _folds([np.full(40, 0.03) for _ in range(4)])
    rec = evaluate_claim(
        spec,
        pq_path,
        man_path,
        folds,
        expected_snapshot_id=snap_id,
        git_commit="golden01",
    )
    assert rec.engine_version == 1
    assert rec.deflation is None
    assert rec.dependence_warning is None
    assert rec.record_hash == GOLDEN_V1_HASH
    assert rec.canonical_json() == GOLDEN_V1_JSON
    assert rec.canonical_bytes() == GOLDEN_V1_JSON.encode("utf-8")


def test_v2_dsr_below_threshold_and_both_passing_with_trial_log(tmp_path: Path) -> None:
    """Engine v2 triggers INCONCLUSIVE DEFLATION_BELOW_THRESHOLD and PASS via DSR."""
    pq_path, man_path, snap_id = _make_snapshot(tmp_path)
    log_path = tmp_path / "trials.jsonl"
    store_dir = tmp_path / "store"

    rng = np.random.default_rng(7)
    # Log 4 distinct trials with high Sharpe variance so SR0 is substantial.
    for idx, mean_shift in enumerate((-0.002, 0.000, 0.004, 0.009)):
        ser = rng.normal(mean_shift, 0.015, size=200)
        append_trial(
            log_path,
            store_dir,
            family_id="mom_us",
            config={"trial": idx},
            metric_name=PrimaryMetric.MEAN_EXCESS_RETURN_NET,
            series=ser,
        )

    # Moderate positive signal: beats HAC alpha=0.05 and delta=0.002, yet DSR < 0.99.
    moderate_series = [rng.normal(0.003, 0.01, size=50) for _ in range(4)]
    spec_strict = _spec_v2(delta=0.002, planned_trials=50, deflation_threshold=0.99)
    rec_fail_dsr = evaluate_claim(
        spec_strict,
        pq_path,
        man_path,
        _folds(moderate_series),
        expected_snapshot_id=snap_id,
        trial_log_path=log_path,
        git_commit="v2commit",
    )
    assert rec_fail_dsr.engine_version == 2
    assert rec_fail_dsr.verdict == VerdictStatus.INCONCLUSIVE
    assert rec_fail_dsr.reason_code == VerdictReasonCode.DEFLATION_BELOW_THRESHOLD
    assert rec_fail_dsr.deciding_rule == 9
    assert isinstance(rec_fail_dsr.deflation, DeflationBlock)
    assert rec_fail_dsr.deflation.method == "deflated_sharpe_ratio"
    assert rec_fail_dsr.deflation.trial_count == 50
    assert [row.trial_count for row in rec_fail_dsr.deflation.sensitivity] == [25, 50, 100]
    assert rec_fail_dsr.deflation.statistic is not None
    assert rec_fail_dsr.deflation.statistic < 0.99

    # Strong positive signal with achievable threshold passes stage 6b -> PASS (rule 10).
    strong_series = [rng.normal(0.02, 0.01, size=50) for _ in range(4)]
    spec_pass = _spec_v2(delta=0.005, planned_trials=10, deflation_threshold=0.90)
    rec_pass = evaluate_claim(
        spec_pass,
        pq_path,
        man_path,
        _folds(strong_series),
        expected_snapshot_id=snap_id,
        trial_log_path=log_path,
        git_commit="v2commit",
    )
    assert rec_pass.verdict == VerdictStatus.PASS
    assert rec_pass.reason_code == VerdictReasonCode.PASS
    assert rec_pass.deciding_rule == 10
    assert rec_pass.deflation is not None
    assert rec_pass.deflation.statistic is not None
    assert rec_pass.deflation.statistic >= 0.90
    assert "multiplicity_6b" in rec_pass.stages_evaluated


def test_v2_trial_variance_unavailable_branch(tmp_path: Path) -> None:
    """Engine v2 converts undefined trial Sharpe variance (N>=2, <2 logged) to rule 9."""
    pq_path, man_path, snap_id = _make_snapshot(tmp_path)
    rng = np.random.default_rng(11)
    strong = [rng.normal(0.02, 0.01, size=50) for _ in range(4)]
    spec = _spec_v2(planned_trials=10, deflation_threshold=0.90)

    rec = evaluate_claim(
        spec,
        pq_path,
        man_path,
        _folds(strong),
        expected_snapshot_id=snap_id,
        family_records=(),
        git_commit="v2commit",
    )
    assert rec.verdict == VerdictStatus.INCONCLUSIVE
    assert rec.reason_code == VerdictReasonCode.TRIAL_VARIANCE_UNAVAILABLE
    assert rec.deciding_rule == 9
    assert rec.deflation is not None
    assert rec.deflation.statistic is None
    assert rec.deflation.trial_count == 10


def test_v2_bonferroni_branch_below_threshold_and_passing(tmp_path: Path) -> None:
    """Non-return metrics use 1 - min(1, N * p) Bonferroni deflation and sensitivity table."""
    pq_path, man_path, snap_id = _make_snapshot(tmp_path)
    rng = np.random.default_rng(22)

    # Construct loss differentials with n=400, std=0.017, mean=0.0025, delta=0.0023:
    # power(0.0023) ~ 0.86 >= 0.80, raw_p ~ 0.0017 < 0.05, effect >= delta,
    # and 1 - 100 * 0.0017 ~ 0.83 < 0.95 -> triggers Rule 9 Bonferroni deflation.
    t_vals = rng.normal(0.0, 1.0, size=400)
    t_vals = (t_vals - float(np.mean(t_vals))) / float(np.std(t_vals, ddof=1))
    scaled = t_vals * 0.017 + 0.0025
    adj_folds = []
    for idx in range(4):
        chunk = scaled[idx * 100 : (idx + 1) * 100]
        adj_folds.append(
            FoldInput(
                fold_index=idx,
                target=np.full(100, 10.0),
                model_predictions=chunk,
                baseline_predictions={BaselineName.ZERO_FORECAST: np.zeros(100)},
            )
        )

    spec_bonf_fail = _spec_v2(
        primary_metric="absolute_error",
        registered_baselines=["zero_forecast"],
        cost_model={"model": "none", "bps": None},
        delta=0.0023,
        planned_trials=100,
        deflation_threshold=0.95,
    )
    rec_bonf_fail = evaluate_claim(
        spec_bonf_fail,
        pq_path,
        man_path,
        adj_folds,
        expected_snapshot_id=snap_id,
        git_commit="v2commit",
    )
    assert rec_bonf_fail.verdict == VerdictStatus.INCONCLUSIVE
    assert rec_bonf_fail.reason_code == VerdictReasonCode.DEFLATION_BELOW_THRESHOLD
    assert rec_bonf_fail.deciding_rule == 9
    assert rec_bonf_fail.deflation is not None
    assert rec_bonf_fail.deflation.method == "bonferroni_p_complement"
    assert [r.trial_count for r in rec_bonf_fail.deflation.sensitivity] == [50, 100, 200]

    # Small N = 1 keeps 1 - 1 * p >= 0.95 -> PASS.
    spec_bonf_pass = _spec_v2(
        primary_metric="absolute_error",
        registered_baselines=["zero_forecast"],
        cost_model={"model": "none", "bps": None},
        delta=0.0023,
        planned_trials=1,
        deflation_threshold=0.95,
    )
    rec_bonf_pass = evaluate_claim(
        spec_bonf_pass,
        pq_path,
        man_path,
        adj_folds,
        expected_snapshot_id=snap_id,
        git_commit="v2commit",
    )
    assert rec_bonf_pass.verdict == VerdictStatus.PASS
    assert rec_bonf_pass.deciding_rule == 10


def test_v2_dependence_warning_flag_never_alters_verdict(tmp_path: Path) -> None:
    """Lag-1 autocorrelation > 0.30 sets dependence_warning=True without altering verdict."""
    pq_path, man_path, snap_id = _make_snapshot(tmp_path)
    rng = np.random.default_rng(77)

    # Strong AR(1) rho = 0.70 around positive mean 0.03.
    n_tot = 400
    x = np.empty(n_tot, dtype=np.float64)
    prev = 0.0
    eps = rng.normal(0.0, 0.005, size=n_tot)
    for t in range(n_tot):
        prev = 0.70 * prev + float(eps[t])
        x[t] = 0.03 + prev
    ar_folds = _folds([x[i * 100 : (i + 1) * 100] for i in range(4)])

    spec = _spec_v2(delta=0.005, planned_trials=1, deflation_threshold=0.90)
    rec = evaluate_claim(
        spec,
        pq_path,
        man_path,
        ar_folds,
        expected_snapshot_id=snap_id,
        git_commit="v2commit",
    )
    assert rec.engine_version == 2
    assert rec.dependence_warning is True
    assert rec.lag1_autocorrelation is not None
    assert abs(rec.lag1_autocorrelation) > 0.30
    assert rec.verdict == VerdictStatus.PASS

    # Low autocorrelation series sets dependence_warning=False.
    iid = [rng.normal(0.03, 0.005, size=100) for _ in range(4)]
    rec_iid = evaluate_claim(
        spec,
        pq_path,
        man_path,
        _folds(iid),
        expected_snapshot_id=snap_id,
        git_commit="v2commit",
    )
    assert rec_iid.dependence_warning is False
    assert rec_iid.lag1_autocorrelation is not None
    assert abs(rec_iid.lag1_autocorrelation) <= 0.30
