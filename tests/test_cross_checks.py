"""Cross-checks for DSR, SR0, and PBO against overfitlab, holdout-backtest, scalar, and MC."""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import holdout
import numpy as np
import overfitlab
import pytest
import scipy.stats as stats
from numpy.typing import NDArray

from tribunal.multiplicity import (
    append_trial,
    compute_pbo,
    deflated_sharpe_from_series,
    deflated_sharpe_ratio,
    expected_max_sharpe_benchmark,
    list_family,
    probabilistic_sharpe_ratio,
)
from tribunal.spec import PrimaryMetric


def _scalar_psr(
    sr_hat: float,
    sr0: float,
    n_obs: int,
    skew: float,
    kurt: float,
) -> float:
    """Independent scalar-math transcription of Bailey & Lopez de Prado (2012/2014) PSR."""
    denom = math.sqrt(1.0 - skew * sr_hat + 0.25 * (kurt - 1.0) * (sr_hat**2))
    z = (sr_hat - sr0) * math.sqrt(n_obs - 1) / denom
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _scalar_sr0(n_trials: int, var_trials: float) -> float:
    """Independent scalar-math transcription of the False Strategy Theorem SR0 formula."""
    if n_trials <= 1 or var_trials == 0.0:
        return 0.0
    gamma = 0.5772156649015328606
    z1 = float(stats.norm.ppf(1.0 - 1.0 / n_trials))
    z2 = float(stats.norm.ppf(1.0 - 1.0 / (n_trials * math.e)))
    return math.sqrt(var_trials) * ((1.0 - gamma) * z1 + gamma * z2)


def _scalar_cscv_pbo(matrix: NDArray[np.float64], n_slices: int) -> tuple[float, list[float]]:
    """Independent non-vectorized reference transcription of Bailey et al. (2015) CSCV."""
    blocks = np.array_split(matrix, n_slices, axis=0)
    m_trials = matrix.shape[1]
    logits: list[float] = []
    for is_sel in itertools.combinations(range(n_slices), n_slices // 2):
        is_set = set(is_sel)
        oos_sel = [i for i in range(n_slices) if i not in is_set]
        is_block = np.concatenate([blocks[i] for i in is_sel], axis=0)
        oos_block = np.concatenate([blocks[i] for i in oos_sel], axis=0)
        sr_is = [
            float(np.mean(is_block[:, j]) / np.std(is_block[:, j], ddof=1)) for j in range(m_trials)
        ]
        sr_oos = [
            float(np.mean(oos_block[:, j]) / np.std(oos_block[:, j], ddof=1))
            for j in range(m_trials)
        ]
        winner = max(range(m_trials), key=lambda j: (sr_is[j], -j))
        win_val = sr_oos[winner]
        below = sum(1 for v in sr_oos if v < win_val)
        equal = sum(1 for v in sr_oos if v == win_val)
        rank = below + (equal + 1) / 2.0
        omega = rank / (m_trials + 1)
        logits.append(math.log(omega / (1.0 - omega)))
    pbo = sum(1 for x in logits if x <= 0.0) / len(logits)
    return pbo, logits


def test_dsr_parity_against_overfitlab_and_scalar_reference(tmp_path: Path) -> None:
    """PSR, SR0, and DSR match overfitlab, holdout-backtest, and scalar formulas to 1e-12."""
    cases = [
        (0.18, 250, 10, 0.004, 0.0, 3.0),
        (0.24, 500, 50, 0.008, -0.6, 5.2),
        (0.12, 180, 1, 0.003, 0.3, 3.8),
    ]
    for sr_hat, n_obs, n_trials, var_trials, skew, kurt in cases:
        sr0_trib = expected_max_sharpe_benchmark(n_trials, var_trials)
        sr0_overfit = overfitlab.expected_max_sharpe(n_trials, var_trials)
        sr0_holdout = holdout.expected_maximum_sharpe(n_trials, var_trials)
        sr0_scalar = _scalar_sr0(n_trials, var_trials)
        assert sr0_trib == pytest.approx(sr0_overfit, abs=1e-12)
        assert sr0_trib == pytest.approx(sr0_holdout, abs=1e-12)
        assert sr0_trib == pytest.approx(sr0_scalar, abs=1e-12)

        psr_trib = probabilistic_sharpe_ratio(sr_hat, sr0_trib, n_obs, skewness=skew, kurtosis=kurt)
        psr_overfit = overfitlab.probabilistic_sharpe_ratio(
            sr_hat, n_obs, sr_benchmark=sr0_trib, skew=skew, kurtosis=kurt
        )
        psr_holdout = holdout.probabilistic_sharpe_ratio(
            sr_hat, n_obs, benchmark=sr0_trib, skewness=skew, kurtosis=kurt
        )
        psr_scalar = _scalar_psr(sr_hat, sr0_trib, n_obs, skew, kurt)
        assert psr_trib == pytest.approx(psr_overfit, abs=1e-12)
        assert psr_trib == pytest.approx(psr_holdout, abs=1e-12)
        assert psr_trib == pytest.approx(psr_scalar, abs=1e-12)

        dsr_trib = deflated_sharpe_ratio(
            sr_hat,
            n_obs,
            skewness=skew,
            kurtosis=kurt,
            trial_count=n_trials,
            trial_sharpe_variance=var_trials,
        )
        dsr_overfit = overfitlab.deflated_sharpe_ratio(
            sr_hat,
            n_obs,
            n_trials=n_trials,
            var_trials=var_trials,
            skew=skew,
            kurtosis=kurt,
        )
        dsr_holdout = holdout.deflated_sharpe_ratio(
            sr_hat,
            n_obs,
            n_trials=n_trials,
            trials_variance=var_trials,
            skewness=skew,
            kurtosis=kurt,
        )
        assert dsr_trib.dsr == pytest.approx(dsr_overfit.dsr, abs=1e-12)
        assert dsr_trib.dsr == pytest.approx(dsr_holdout, abs=1e-12)
        assert dsr_trib.sr0 == pytest.approx(dsr_overfit.sr0, abs=1e-12)

    # End-to-end return matrix parity via trial log vs overfitlab & holdout.deflate_trials.
    rng = np.random.default_rng(77)
    mat = rng.normal(0.001, 0.015, size=(300, 12))
    mat[:, 5] += 0.003
    log_path = tmp_path / "trials.jsonl"
    store_dir = tmp_path / "store"
    for col in range(mat.shape[1]):
        append_trial(
            log_path,
            store_dir,
            family_id="parity",
            config={"col": col},
            metric_name=PrimaryMetric.MEAN_EXCESS_RETURN_NET,
            series=mat[:, col],
        )
    records = list_family(log_path, "parity")
    trib_res = deflated_sharpe_from_series(mat[:, 5], records, planned_trials=12)
    overfit_res = overfitlab.dsr_from_returns(mat, selected=5, n_trials=12)
    holdout_res = holdout.deflate_trials(mat, selected=5, n_trials=12)
    assert trib_res.dsr == pytest.approx(overfit_res.dsr, abs=1e-12)
    assert trib_res.dsr == pytest.approx(holdout_res.deflated, abs=1e-12)
    assert trib_res.sr0 == pytest.approx(overfit_res.sr0, abs=1e-12)
    assert trib_res.sr0 == pytest.approx(holdout_res.expected_maximum, abs=1e-12)


def test_pbo_parity_against_overfitlab_and_scalar_reference() -> None:
    """PBO matches overfitlab, holdout-backtest, and scalar CSCV reference to 1e-12."""
    rng = np.random.default_rng(55)
    # Matched divisibility T=160, S=16 -> overfitlab drops zero trailing rows.
    mat = rng.normal(0.0, 0.012, size=(160, 8))
    mat[:, 2] += 0.004

    res_trib = compute_pbo(mat, n_slices=16)
    res_overfit = overfitlab.pbo_cscv(mat, n_partitions=16, metric="sharpe")
    res_holdout = holdout.probability_of_backtest_overfitting(mat, n_blocks=16, metric="sharpe")
    assert res_trib.n_combinations == res_overfit.n_combinations
    assert res_trib.n_combinations == res_holdout.n_partitions
    assert res_trib.pbo == pytest.approx(res_overfit.pbo, abs=1e-12)
    assert res_trib.pbo == pytest.approx(res_holdout.pbo, abs=1e-12)
    np.testing.assert_allclose(res_trib.logits, res_overfit.logits, atol=1e-12)
    np.testing.assert_allclose(res_trib.logits, res_holdout.logits, atol=1e-12)

    # Non-divisible T=125, S=8 -> Tribunal, holdout-backtest, and np.array_split agree (DEV-009).
    mat_odd = rng.normal(0.0, 0.015, size=(125, 6))
    res_odd = compute_pbo(mat_odd, n_slices=8)
    res_holdout_odd = holdout.probability_of_backtest_overfitting(
        mat_odd, n_blocks=8, metric="sharpe"
    )
    pbo_scalar, logits_scalar = _scalar_cscv_pbo(mat_odd, n_slices=8)
    assert res_odd.pbo == pytest.approx(pbo_scalar, abs=1e-12)
    assert res_odd.pbo == pytest.approx(res_holdout_odd.pbo, abs=1e-12)
    np.testing.assert_allclose(res_odd.logits, logits_scalar, atol=1e-12)
    np.testing.assert_allclose(res_odd.logits, res_holdout_odd.logits, atol=1e-12)


def test_pbo_strong_persistent_edge_below_010() -> None:
    """Matrix containing a strategy with strong persistent edge yields PBO < 0.10."""
    rng = np.random.default_rng(88)
    mat = rng.normal(0.0, 0.015, size=(320, 16))
    mat[:, 4] += 0.008
    res = compute_pbo(mat, n_slices=16)
    assert res.pbo < 0.10


@pytest.mark.slow
def test_mc_sr0_matches_formula_across_n_and_t() -> None:
    """Monte Carlo E[max(SR)] agrees with SR0 for N in {10, 100} and T in {250, 1000}."""
    rng = np.random.default_rng(301)
    n_sims = 400
    tolerances = {10: 0.006, 100: 0.004}

    for n_trials in (10, 100):
        for n_obs in (250, 1000):
            max_srs = np.empty(n_sims, dtype=np.float64)
            var_srs = np.empty(n_sims, dtype=np.float64)
            for idx in range(n_sims):
                x = rng.normal(0.0, 0.01, size=(n_obs, n_trials))
                srs = x.mean(axis=0) / x.std(axis=0, ddof=1)
                max_srs[idx] = float(np.max(srs))
                var_srs[idx] = float(np.var(srs, ddof=1))

            emp_max = float(np.mean(max_srs))
            sr0_emp_v = expected_max_sharpe_benchmark(n_trials, float(np.mean(var_srs)))
            sr0_theory = expected_max_sharpe_benchmark(n_trials, 1.0 / float(n_obs - 1))
            tol = tolerances[n_trials]
            assert abs(emp_max - sr0_emp_v) <= tol
            assert abs(emp_max - sr0_theory) <= tol


@pytest.mark.slow
def test_pbo_pure_noise_200_matrices_mean_near_half() -> None:
    """Mean PBO over 200 pure-noise matrices lies within [0.44, 0.56] around 0.50."""
    rng = np.random.default_rng(401)
    n_matrices = 200
    pbos = [
        compute_pbo(rng.normal(0.0, 0.01, size=(256, 12)), n_slices=16).pbo
        for _ in range(n_matrices)
    ]
    mean_pbo = float(np.mean(pbos))
    assert 0.44 <= mean_pbo <= 0.56
