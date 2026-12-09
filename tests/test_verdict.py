"""Tests for tribunal.verdict: rules 1-8 and 10, determinism, and record immutability."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tribunal.snapshots import create_snapshot
from tribunal.spec import BaselineName, ClaimSpec
from tribunal.verdict import (
    DetectorOutcome,
    DetectorStatus,
    FoldInput,
    VerdictReasonCode,
    VerdictRecord,
    VerdictStatus,
    evaluate_claim,
    write_verdict_record,
)


def _make_snapshot(tmp_path: Path) -> tuple[Path, Path, str]:
    csv_path = tmp_path / "returns.csv"
    csv_path.write_text("ret\n0.01\n0.02\n", encoding="utf-8")
    pq_path, man_path, manifest = create_snapshot(csv_path, tmp_path / "snap")
    return pq_path, man_path, manifest.snapshot_id


def _make_spec(**overrides: Any) -> ClaimSpec:
    payload: dict[str, Any] = {
        "hypothesis": "Strategy return exceeds flat baseline net of transaction costs.",
        "universe_rule": "Test synthetic series.",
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
    payload.update(overrides)
    return ClaimSpec.model_validate(payload)


def _folds_from_series(
    series_per_fold: list[np.ndarray],
    baseline: BaselineName = BaselineName.FLAT,
) -> list[FoldInput]:
    folds: list[FoldInput] = []
    for idx, arr in enumerate(series_per_fold):
        zeros = np.zeros_like(arr, dtype=np.float64)
        folds.append(
            FoldInput(
                fold_index=idx,
                target=arr,
                model_predictions=arr,
                baseline_predictions={baseline: zeros},
            )
        )
    return folds


def test_rule_1_snapshot_mismatch(tmp_path: Path) -> None:
    """Rule 1: SNAPSHOT_MISMATCH triggers FAIL immediately."""
    pq_path, man_path, _ = _make_snapshot(tmp_path)
    spec = _make_spec()
    folds = _folds_from_series([np.full(50, 0.02, dtype=np.float64) for _ in range(4)])

    rec = evaluate_claim(
        spec,
        pq_path,
        man_path,
        folds,
        expected_snapshot_id="f" * 64,
        git_commit="deadbeef",
    )
    assert rec.verdict == VerdictStatus.FAIL
    assert rec.reason_code == VerdictReasonCode.SNAPSHOT_MISMATCH
    assert rec.deciding_rule == 1
    assert rec.stages_evaluated == ("spec_validation", "snapshot_integrity")
    assert rec.deflation is None
    assert rec.engine_version == 1


def test_rule_2_leakage_detected(tmp_path: Path) -> None:
    """Rule 2: LEAKAGE_DETECTED triggers FAIL after snapshot verification."""
    pq_path, man_path, snap_id = _make_snapshot(tmp_path)
    spec = _make_spec()
    folds = _folds_from_series([np.full(50, 0.02, dtype=np.float64) for _ in range(4)])

    rec = evaluate_claim(
        spec,
        pq_path,
        man_path,
        folds,
        expected_snapshot_id=snap_id,
        detector_outcomes=[
            DetectorOutcome(detector_id="L1", status=DetectorStatus.DETECTED, detail="shift=1")
        ],
        git_commit="deadbeef",
    )
    assert rec.verdict == VerdictStatus.FAIL
    assert rec.reason_code == VerdictReasonCode.LEAKAGE_DETECTED
    assert rec.deciding_rule == 2
    assert rec.stages_evaluated == ("spec_validation", "snapshot_integrity", "leakage_detectors")


def test_rule_3_underpowered(tmp_path: Path) -> None:
    """Rule 3: UNDERPOWERED triggers INCONCLUSIVE even ahead of UNDETECTABLE."""
    pq_path, man_path, snap_id = _make_snapshot(tmp_path)
    spec = _make_spec(delta=0.001)
    rng = np.random.default_rng(7)
    # High noise, small n=40 -> power at delta=0.001 is well below 0.80.
    series = [rng.normal(0.0, 0.05, size=10) for _ in range(4)]
    folds = _folds_from_series(series)

    rec = evaluate_claim(
        spec,
        pq_path,
        man_path,
        folds,
        expected_snapshot_id=snap_id,
        detector_outcomes=[DetectorOutcome(detector_id="L7", status=DetectorStatus.UNDETECTABLE)],
        git_commit="deadbeef",
    )
    assert rec.verdict == VerdictStatus.INCONCLUSIVE
    assert rec.reason_code == VerdictReasonCode.UNDERPOWERED
    assert rec.deciding_rule == 3
    assert rec.baseline_results[0].power < 0.80


def test_rule_4_leakage_undetectable_and_acceptance_bypass(tmp_path: Path) -> None:
    """Rule 4: LEAKAGE_UNDETECTABLE triggers unless accepted in ClaimSpec."""
    pq_path, man_path, snap_id = _make_snapshot(tmp_path)
    rng = np.random.default_rng(10)
    # Large signal, high power >= 0.80.
    series = [rng.normal(0.03, 0.01, size=50) for _ in range(4)]
    folds = _folds_from_series(series)
    undetectable = [DetectorOutcome(detector_id="L7", status=DetectorStatus.UNDETECTABLE)]

    rec_blocked = evaluate_claim(
        _make_spec(delta=0.01),
        pq_path,
        man_path,
        folds,
        expected_snapshot_id=snap_id,
        detector_outcomes=undetectable,
        git_commit="deadbeef",
    )
    assert rec_blocked.verdict == VerdictStatus.INCONCLUSIVE
    assert rec_blocked.reason_code == VerdictReasonCode.LEAKAGE_UNDETECTABLE
    assert rec_blocked.deciding_rule == 4

    # When L7 risk is accepted in ClaimSpec, evaluation continues to PASS (rule 10).
    rec_accepted = evaluate_claim(
        _make_spec(delta=0.01, accepted_undetectable_risks=("L7",)),
        pq_path,
        man_path,
        folds,
        expected_snapshot_id=snap_id,
        detector_outcomes=undetectable,
        git_commit="deadbeef",
    )
    assert rec_accepted.verdict == VerdictStatus.PASS
    assert rec_accepted.deciding_rule == 10


def test_rule_5_no_effect_over_baseline(tmp_path: Path) -> None:
    """Rule 5: high power (>=0.80) yet Holm p >= alpha triggers FAIL NO_EFFECT_OVER_BASELINE."""
    pq_path, man_path, snap_id = _make_snapshot(tmp_path)
    rng = np.random.default_rng(21)
    # Zero mean with n=400 and std=0.01 -> power at delta=0.01 is > 0.99, but p ~ 0.5 >= 0.05.
    series = [rng.normal(0.0, 0.01, size=100) for _ in range(4)]
    series = [s - float(np.mean(s)) for s in series]
    folds = _folds_from_series(series)

    rec = evaluate_claim(
        _make_spec(delta=0.01),
        pq_path,
        man_path,
        folds,
        expected_snapshot_id=snap_id,
        git_commit="deadbeef",
    )
    assert rec.verdict == VerdictStatus.FAIL
    assert rec.reason_code == VerdictReasonCode.NO_EFFECT_OVER_BASELINE
    assert rec.deciding_rule == 5
    assert rec.baseline_results[0].power >= 0.80
    assert rec.baseline_results[0].holm_p_value >= 0.05


def test_rule_6_effect_below_minimum(tmp_path: Path) -> None:
    """Rule 6: significant p < alpha yet upper CI bound < delta triggers EFFECT_BELOW_MINIMUM."""
    pq_path, man_path, snap_id = _make_snapshot(tmp_path)
    rng = np.random.default_rng(33)
    # Tight noise around 0.002 with n=400 -> significant p < 0.05, ci_high < 0.01, power > 0.99.
    series = [rng.normal(0.0, 0.005, size=100) for _ in range(4)]
    series = [s - float(np.mean(s)) + 0.002 for s in series]
    folds = _folds_from_series(series)

    rec = evaluate_claim(
        _make_spec(delta=0.01),
        pq_path,
        man_path,
        folds,
        expected_snapshot_id=snap_id,
        git_commit="deadbeef",
    )
    assert rec.verdict == VerdictStatus.FAIL
    assert rec.reason_code == VerdictReasonCode.EFFECT_BELOW_MINIMUM
    assert rec.deciding_rule == 6
    assert rec.baseline_results[0].holm_p_value < 0.05
    assert rec.baseline_results[0].ci_high < 0.01


def test_rule_7_effect_unresolved(tmp_path: Path) -> None:
    """Rule 7: p < alpha, point effect < delta, ci_high >= delta triggers EFFECT_UNRESOLVED."""
    pq_path, man_path, snap_id = _make_snapshot(tmp_path)
    rng = np.random.default_rng(44)
    # Effect = 0.0085 with std=0.01, n=120 -> se ~ 0.0009, ci ~ [0.0067, 0.0103],
    # delta = 0.01, power(0.01) > 0.99, p < 1e-10.
    raw = rng.normal(0.0, 0.01, size=120)
    raw = raw - float(np.mean(raw)) + 0.0085
    folds = _folds_from_series([raw[i * 30 : (i + 1) * 30] for i in range(4)])

    rec = evaluate_claim(
        _make_spec(delta=0.01),
        pq_path,
        man_path,
        folds,
        expected_snapshot_id=snap_id,
        git_commit="deadbeef",
    )
    assert rec.verdict == VerdictStatus.INCONCLUSIVE
    assert rec.reason_code == VerdictReasonCode.EFFECT_UNRESOLVED
    assert rec.deciding_rule == 7
    assert rec.baseline_results[0].effect < 0.01
    assert rec.baseline_results[0].ci_high >= 0.01


def test_rule_8_fold_inconsistent(tmp_path: Path) -> None:
    """Rule 8: passes significance and effect >= delta, fails fold consistency -> FAIL."""
    pq_path, man_path, snap_id = _make_snapshot(tmp_path)
    rng = np.random.default_rng(55)
    # 1 positive fold (+0.02) and 3 slightly negative folds (-0.0005), 200 obs/fold:
    # overall mean ~ +0.004625 >= delta=0.003, power > 0.99, consistency = 0.25 < 0.75.
    f0 = rng.normal(0.0, 0.005, size=200)
    f0 = f0 - float(np.mean(f0)) + 0.02
    neg_folds = []
    for _ in range(3):
        fk = rng.normal(0.0, 0.005, size=200)
        fk = fk - float(np.mean(fk)) - 0.0005
        neg_folds.append(fk)
    folds = _folds_from_series([f0, *neg_folds])

    rec = evaluate_claim(
        _make_spec(delta=0.003, min_fold_consistency=0.75),
        pq_path,
        man_path,
        folds,
        expected_snapshot_id=snap_id,
        git_commit="deadbeef",
    )
    assert rec.verdict == VerdictStatus.FAIL
    assert rec.reason_code == VerdictReasonCode.FOLD_INCONSISTENT
    assert rec.deciding_rule == 8
    assert rec.baseline_results[0].fold_consistency == pytest.approx(0.25)


def test_rule_10_pass_all_metrics_determinism_and_immutability(tmp_path: Path) -> None:
    """Rule 10: PASS works across metric families, is deterministic, and never overwrites."""
    pq_path, man_path, snap_id = _make_snapshot(tmp_path)

    # 1. Multi-baseline accuracy claim (McNemar + Holm across majority_class and persistence).
    acc_spec = _make_spec(
        primary_metric="accuracy",
        registered_baselines=["majority_class", "persistence"],
        cost_model={"model": "none", "bps": None},
        delta=0.20,
        min_fold_consistency=0.75,
    )
    acc_folds: list[FoldInput] = []
    for idx in range(4):
        target = np.array([1.0, 0.0] * 50, dtype=np.float64)
        model_pred = target.copy()
        maj_pred = np.zeros_like(target)
        pers_pred = np.ones_like(target)
        acc_folds.append(
            FoldInput(
                fold_index=idx,
                target=target,
                model_predictions=model_pred,
                baseline_predictions={
                    BaselineName.MAJORITY_CLASS: maj_pred,
                    BaselineName.PERSISTENCE: pers_pred,
                },
            )
        )

    rec_a = evaluate_claim(
        acc_spec,
        pq_path,
        man_path,
        acc_folds,
        expected_snapshot_id=snap_id,
        git_commit="abc1234",
    )
    rec_b = evaluate_claim(
        acc_spec,
        pq_path,
        man_path,
        acc_folds,
        expected_snapshot_id=snap_id,
        git_commit="abc1234",
    )
    assert isinstance(rec_a, VerdictRecord)
    assert rec_a.verdict == VerdictStatus.PASS
    assert rec_a.reason_code == VerdictReasonCode.PASS
    assert rec_a.deciding_rule == 10
    assert rec_a.deflation is None
    assert rec_a.engine_version == 1
    assert rec_a.canonical_bytes() == rec_b.canonical_bytes()
    assert rec_a.record_hash == rec_b.record_hash

    out_dir = tmp_path / "verdicts"
    written_path = write_verdict_record(rec_a, out_dir)
    assert written_path.exists()
    with pytest.raises(FileExistsError, match="never overwritten"):
        write_verdict_record(rec_b, out_dir)

    # 2. Loss metric (squared_error) PASS via Diebold-Mariano HLN.
    loss_spec = _make_spec(
        primary_metric="squared_error",
        registered_baselines=["zero_forecast"],
        cost_model={"model": "none", "bps": None},
        delta=0.10,
        min_fold_consistency=0.75,
    )
    rng = np.random.default_rng(101)
    loss_folds = []
    for idx in range(4):
        y = rng.normal(1.0, 0.1, size=40)
        loss_folds.append(
            FoldInput(
                fold_index=idx,
                target=y,
                model_predictions=y - 0.05,
                baseline_predictions={BaselineName.ZERO_FORECAST: np.zeros_like(y)},
            )
        )
    loss_rec = evaluate_claim(
        loss_spec,
        pq_path,
        man_path,
        loss_folds,
        expected_snapshot_id=snap_id,
        git_commit="abc1234",
    )
    assert loss_rec.verdict == VerdictStatus.PASS
    assert loss_rec.deciding_rule == 10

    # 3. Fixed-rate exact binomial accuracy evaluation.
    binom_spec = _make_spec(
        primary_metric="accuracy",
        registered_baselines=["majority_class"],
        cost_model={"model": "none", "bps": None},
        delta=0.15,
        min_fold_consistency=0.75,
    )
    binom_folds = [
        FoldInput(
            fold_index=idx,
            target=np.array([1.0, 0.0] * 50, dtype=np.float64),
            model_predictions=np.array([1.0, 0.0] * 50, dtype=np.float64),
            baseline_predictions={BaselineName.MAJORITY_CLASS: np.zeros(100)},
            fixed_baseline_accuracy=0.5,
        )
        for idx in range(4)
    ]
    binom_rec = evaluate_claim(binom_spec, pq_path, man_path, binom_folds, git_commit="abc1234")
    assert binom_rec.verdict == VerdictStatus.PASS
    assert binom_rec.baseline_results[0].test_name == "exact_binomial"


def test_verdict_input_validation_errors(tmp_path: Path) -> None:
    """Invalid fold lists, missing baselines, and shape mismatches raise ValueError."""
    pq_path, man_path, _ = _make_snapshot(tmp_path)
    spec = _make_spec()

    with pytest.raises(ValueError, match="at least one fold"):
        evaluate_claim(spec, pq_path, man_path, [], git_commit="abc")

    bad_missing = [
        FoldInput(
            fold_index=0,
            target=np.array([0.01, 0.02]),
            model_predictions=np.array([0.01, 0.02]),
            baseline_predictions={},
        )
    ]
    with pytest.raises(ValueError, match="Missing predictions"):
        evaluate_claim(spec, pq_path, man_path, bad_missing, git_commit="abc")

    bad_shape = [
        FoldInput(
            fold_index=0,
            target=np.array([0.01, 0.02]),
            model_predictions=np.array([0.01]),
            baseline_predictions={BaselineName.FLAT: np.array([0.0, 0.0])},
        )
    ]
    with pytest.raises(ValueError, match="equal shape"):
        evaluate_claim(spec, pq_path, man_path, bad_shape, git_commit="abc")
