"""Tests for PSR, SR0, DSR, edge cases, and sensitivity tables in tribunal.multiplicity."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import scipy.stats as stats

from tribunal.multiplicity import (
    DeflationSensitivityRow,
    DsrResult,
    MultiplicityComputationError,
    TrialVarianceUnavailableError,
    append_trial,
    deflated_sharpe_from_series,
    deflated_sharpe_ratio,
    expected_max_sharpe_benchmark,
    family_trial_summary,
    probabilistic_sharpe_ratio,
)
from tribunal.spec import PrimaryMetric


def test_psr_exact_formula_normal_and_non_normal() -> None:
    """PSR matches closed-form Gaussian and non-Gaussian skew/kurtosis expressions."""
    sr_hat = 0.15
    sr0 = 0.05
    n_obs = 120
    # Gaussian moments: skew = 0, non-excess kurtosis = 3.
    z_gauss = (sr_hat - sr0) * math.sqrt(n_obs - 1) / math.sqrt(1.0 + 0.5 * sr_hat * sr_hat)
    assert probabilistic_sharpe_ratio(sr_hat, sr0, n_obs, skewness=0.0, kurtosis=3.0) == (
        pytest.approx(float(stats.norm.cdf(z_gauss)), abs=1e-12)
    )

    # Skewed fat-tailed moments (skew = -0.8, non-excess kurtosis = 6.0).
    skew, kurt = -0.8, 6.0
    denom = math.sqrt(1.0 - skew * sr_hat + ((kurt - 1.0) / 4.0) * sr_hat * sr_hat)
    z_non = (sr_hat - sr0) * math.sqrt(n_obs - 1) / denom
    assert probabilistic_sharpe_ratio(sr_hat, sr0, n_obs, skewness=skew, kurtosis=kurt) == (
        pytest.approx(float(stats.norm.cdf(z_non)), abs=1e-12)
    )


def test_sr0_euler_mascheroni_benchmark_and_n_equals_1() -> None:
    """SR0 equals zero when N=1 and matches Euler-Mascheroni EVT formula for N >= 2."""
    assert expected_max_sharpe_benchmark(1, 0.04) == 0.0

    gamma = float(np.euler_gamma)
    var_trials = 0.025
    for n_trials in (2, 10, 100):
        z1 = float(stats.norm.ppf(1.0 - 1.0 / n_trials))
        z2 = float(stats.norm.ppf(1.0 - 1.0 / (n_trials * math.e)))
        expected = math.sqrt(var_trials) * ((1.0 - gamma) * z1 + gamma * z2)
        assert expected_max_sharpe_benchmark(n_trials, var_trials) == pytest.approx(
            expected, abs=1e-12
        )


def test_dsr_and_sensitivity_table_behavior(tmp_path: Path) -> None:
    """DSR computes sensitivity at N/2, N, 2N and deduplicates reruns by config_hash."""
    res = deflated_sharpe_ratio(
        sr_hat=0.20,
        n_obs=250,
        skewness=-0.2,
        kurtosis=4.0,
        trial_count=20,
        trial_sharpe_variance=0.008,
    )
    assert isinstance(res, DsrResult)
    assert res.trial_count == 20
    assert res.sr0 > 0.0
    assert 0.0 < res.dsr < res.psr_zero < 1.0
    assert [row.trial_count for row in res.sensitivity] == [10, 20, 40]
    assert all(isinstance(row, DeflationSensitivityRow) for row in res.sensitivity)
    # DSR decreases monotonically as trial count N grows from N/2 -> N -> 2N.
    s_vals = [row.statistic for row in res.sensitivity]
    assert s_vals[0] is not None
    assert s_vals[1] is not None
    assert s_vals[2] is not None
    assert s_vals[0] > s_vals[1] > s_vals[2]
    assert s_vals[1] == pytest.approx(res.dsr, abs=1e-12)

    # Integration with trial log: 3 configs with 1 duplicate rerun -> distinct N = 3.
    log_path = tmp_path / "trials.jsonl"
    store_dir = tmp_path / "store"
    rng = np.random.default_rng(7)
    s_a = rng.normal(0.001, 0.01, size=100)
    s_b = rng.normal(0.002, 0.01, size=100)
    s_c = rng.normal(0.003, 0.01, size=100)
    for cfg, ser in (({"id": 1}, s_a), ({"id": 1}, s_a), ({"id": 2}, s_b), ({"id": 3}, s_c)):
        append_trial(
            log_path,
            store_dir,
            family_id="fam_dsr",
            config=cfg,
            metric_name=PrimaryMetric.MEAN_EXCESS_RETURN_NET,
            series=ser,
        )
    from tribunal.multiplicity import list_family

    records = list_family(log_path, "fam_dsr")
    n_eff, var_trials = family_trial_summary(records, planned_trials=2)
    assert n_eff == 3
    assert var_trials is not None
    assert var_trials > 0.0

    dsr_from_log = deflated_sharpe_from_series(s_c, records, planned_trials=5)
    assert dsr_from_log.trial_count == 5


def test_dsr_edge_cases_n1_missing_variance_and_non_positive_denominator() -> None:
    """N=1 gives SR0=0; N>=2 without logged variance raises TrialVarianceUnavailableError."""
    # Edge 1: N = 1 (even with var=None) -> SR0 = 0, DSR == PSR(0).
    res_n1 = deflated_sharpe_ratio(
        sr_hat=0.12,
        n_obs=100,
        skewness=0.0,
        kurtosis=3.0,
        trial_count=1,
        trial_sharpe_variance=None,
    )
    assert res_n1.sr0 == 0.0
    assert res_n1.dsr == pytest.approx(res_n1.psr_zero, abs=1e-12)
    assert res_n1.sensitivity[2].trial_count == 2
    assert res_n1.sensitivity[2].statistic is None

    # Edge 2: fewer than 2 distinct logged trials with planned_trials = 1 -> SR0 = 0.
    dsr_single = deflated_sharpe_from_series(
        np.array([0.01, 0.02, -0.005, 0.015, 0.01], dtype=np.float64),
        family_records=(),
        planned_trials=1,
    )
    assert dsr_single.sr0 == 0.0
    assert dsr_single.trial_count == 1

    # Edge 3: fewer than 2 distinct logged trials with N >= 2 -> TrialVarianceUnavailableError.
    with pytest.raises(TrialVarianceUnavailableError, match="fewer than 2 distinct"):
        deflated_sharpe_ratio(
            sr_hat=0.12,
            n_obs=100,
            skewness=0.0,
            kurtosis=3.0,
            trial_count=5,
            trial_sharpe_variance=None,
        )

    with pytest.raises(TrialVarianceUnavailableError, match="fewer than 2 distinct"):
        deflated_sharpe_from_series(
            np.array([0.01, 0.02, -0.005, 0.015, 0.01], dtype=np.float64),
            family_records=(),
            planned_trials=3,
        )

    # Edge 4: non-positive denominator inside sqrt -> structured error, never NaN.
    # For SR_hat=1.0, skew=3.0, kurt=1.0 -> 1 - 3*1 + 0 = -2.0 <= 0.
    with pytest.raises(MultiplicityComputationError, match="Non-positive denominator"):
        probabilistic_sharpe_ratio(
            sr_hat=1.0,
            sr0=0.0,
            n_obs=50,
            skewness=3.0,
            kurtosis=1.0,
        )

    # Other invalid inputs raise MultiplicityComputationError cleanly.
    with pytest.raises(MultiplicityComputationError, match="at least 2"):
        probabilistic_sharpe_ratio(0.1, 0.0, n_obs=1)
    with pytest.raises(MultiplicityComputationError, match="trial_count"):
        expected_max_sharpe_benchmark(0, 0.1)
    with pytest.raises(MultiplicityComputationError, match="non-negative"):
        expected_max_sharpe_benchmark(5, -0.1)
    with pytest.raises(MultiplicityComputationError, match="finite"):
        probabilistic_sharpe_ratio(float("nan"), 0.0, n_obs=50)
