"""Slow null-calibration and planted-signal acceptance suites for Phase 1."""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.stats as stats
from numpy.typing import NDArray

from tribunal.tests_stat import (
    binomial_mde,
    binomial_power,
    diebold_mariano_test,
    exact_binomial_test,
    hac_t_test,
    mc_binomial_power,
    mc_mcnemar_power,
    mcnemar_exact_test,
    mcnemar_mde,
    mcnemar_power,
    mean_test_mde,
    mean_test_power,
)


def _sim_ar1(
    rng: np.random.Generator, n: int, rho: float, mean_shift: float = 0.0
) -> NDArray[np.float64]:
    init_std = 1.0 / math.sqrt(1.0 - rho * rho)
    out = np.empty(n, dtype=np.float64)
    prev = float(rng.normal(0.0, init_std))
    eps = rng.normal(0.0, 1.0, size=n)
    for t in range(n):
        prev = rho * prev + float(eps[t])
        out[t] = mean_shift + prev
    return out


def _binom_99_interval(n_trials: int, alpha: float) -> tuple[float, float]:
    lo, hi = stats.binom.interval(0.99, n_trials, alpha)
    return float(lo) / float(n_trials), float(hi) / float(n_trials)


@pytest.mark.slow
def test_null_calibration_exact_binomial() -> None:
    """Exact binomial null rejection rate over 1000 trials lies in 99 percent interval."""
    n_trials, n_obs, p0, alpha = 1000, 500, 0.5, 0.05
    lo, hi = _binom_99_interval(n_trials, alpha)
    rng = np.random.default_rng(1001)
    counts = rng.binomial(n_obs, p0, size=n_trials)
    rej = sum(exact_binomial_test(int(k), n_obs, p0, alpha).p_value < alpha for k in counts)
    rate = float(rej) / float(n_trials)
    assert lo <= rate <= hi


@pytest.mark.slow
def test_null_calibration_mcnemar_exact() -> None:
    """McNemar exact null rejection rate obeys DEV-003 conservative discrete bound."""
    n_trials, n_obs, alpha = 1000, 500, 0.05
    _, hi = _binom_99_interval(n_trials, alpha)
    rng = np.random.default_rng(1002)
    draws = rng.multinomial(n_obs, [0.15, 0.15, 0.70], size=n_trials)
    rej = 0
    for idx in range(n_trials):
        n10 = int(draws[idx, 0])
        n01 = int(draws[idx, 1])
        m_ok = np.array([True] * n10 + [False] * n01 + [True] * (n_obs - n10 - n01))
        b_ok = np.array([False] * n10 + [True] * n01 + [True] * (n_obs - n10 - n01))
        if mcnemar_exact_test(m_ok, b_ok, alpha).p_value < alpha:
            rej += 1
    rate = float(rej) / float(n_trials)
    assert 0.020 <= rate <= hi


@pytest.mark.slow
def test_null_calibration_hac_t_test_ar1() -> None:
    """HAC t-test null calibration across AR(1) rho=0.3 and DEV-003 rho=0.6."""
    n_trials, n_obs, alpha = 1000, 500, 0.05
    lo, hi = _binom_99_interval(n_trials, alpha)

    rng_03 = np.random.default_rng(1003)
    rej_03 = sum(
        hac_t_test(_sim_ar1(rng_03, n_obs, 0.3), alpha=alpha).p_value < alpha
        for _ in range(n_trials)
    )
    rate_03 = float(rej_03) / float(n_trials)
    assert lo <= rate_03 <= hi

    # DEV-003 documented finite-sample bound for AR(1) rho = 0.6.
    rng_06 = np.random.default_rng(1004)
    rej_06 = sum(
        hac_t_test(_sim_ar1(rng_06, n_obs, 0.6), alpha=alpha).p_value < alpha
        for _ in range(n_trials)
    )
    rate_06 = float(rej_06) / float(n_trials)
    assert lo <= rate_06 <= 0.095


@pytest.mark.slow
def test_null_calibration_diebold_mariano_ar1() -> None:
    """DM-HLN null calibration across h=1 white noise and DEV-003 h=3 AR(1) bounds."""
    n_trials, n_obs, alpha = 1000, 500, 0.05
    lo, hi = _binom_99_interval(n_trials, alpha)

    rng_00 = np.random.default_rng(1005)
    rej_00 = sum(
        diebold_mariano_test(_sim_ar1(rng_00, n_obs, 0.0), horizon=1, alpha=alpha).p_value < alpha
        for _ in range(n_trials)
    )
    assert lo <= float(rej_00) / float(n_trials) <= hi

    # DEV-003 documented asymptotic truncation bounds for h=3 Bartlett lag 2 under AR(1).
    rng_03 = np.random.default_rng(1006)
    rej_03 = sum(
        diebold_mariano_test(_sim_ar1(rng_03, n_obs, 0.3), horizon=3, alpha=alpha).p_value < alpha
        for _ in range(n_trials)
    )
    assert lo <= float(rej_03) / float(n_trials) <= 0.090

    rng_06 = np.random.default_rng(1007)
    rej_06 = sum(
        diebold_mariano_test(_sim_ar1(rng_06, n_obs, 0.6), horizon=3, alpha=alpha).p_value < alpha
        for _ in range(n_trials)
    )
    rate_06 = float(rej_06) / float(n_trials)
    assert lo <= rate_06 <= 0.145


@pytest.mark.slow
def test_planted_signal_matches_analytic_power_all_families() -> None:
    """Empirical detection rate under planted signal agrees with analytic 0.80 power."""
    n_trials, n_obs, alpha = 1000, 500, 0.05
    tol = 0.035

    d_bin = binomial_mde(n_obs, 0.5, alpha, target_power=0.80)
    a_bin = binomial_power(n_obs, 0.5, d_bin, alpha)
    e_bin = mc_binomial_power(n_obs, 0.5, d_bin, alpha, n_sim=n_trials, seed=201)
    assert abs(e_bin - a_bin) <= tol

    d_mcn = mcnemar_mde(n_obs, 0.30, alpha, target_power=0.80)
    a_mcn = mcnemar_power(n_obs, 0.30, d_mcn, alpha)
    e_mcn = mc_mcnemar_power(n_obs, 0.30, d_mcn, alpha, n_sim=n_trials, seed=202)
    assert abs(e_mcn - a_mcn) <= tol

    lrv_hac = 1.0 / ((1.0 - 0.3) ** 2)
    d_hac = mean_test_mde(n_obs, lrv_hac, alpha, target_power=0.80)
    a_hac = mean_test_power(n_obs, lrv_hac, d_hac, alpha)
    rng_hac = np.random.default_rng(203)
    e_hac = float(
        sum(
            hac_t_test(_sim_ar1(rng_hac, n_obs, 0.3, mean_shift=d_hac), alpha).p_value < alpha
            for _ in range(n_trials)
        )
    ) / float(n_trials)
    assert abs(e_hac - a_hac) <= tol

    d_dm = mean_test_mde(n_obs, 1.0, alpha, target_power=0.80)
    a_dm = mean_test_power(n_obs, 1.0, d_dm, alpha)
    rng_dm = np.random.default_rng(204)
    e_dm = float(
        sum(
            diebold_mariano_test(
                _sim_ar1(rng_dm, n_obs, 0.0, mean_shift=d_dm),
                horizon=3,
                alpha=alpha,
            ).p_value
            < alpha
            for _ in range(n_trials)
        )
    ) / float(n_trials)
    assert abs(e_dm - a_dm) <= tol
