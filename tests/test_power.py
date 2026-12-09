"""Tests for analytic power, minimum detectable effect (MDE), and Monte Carlo parity."""

from __future__ import annotations

import numpy as np
import pytest

from tribunal.tests_stat import (
    PowerEstimate,
    binomial_mde,
    binomial_power,
    compute_power_for_test_result,
    diebold_mariano_test,
    exact_binomial_test,
    hac_t_test,
    mc_binomial_power,
    mc_dm_power,
    mc_hac_power,
    mc_mcnemar_power,
    mcnemar_exact_test,
    mcnemar_mde,
    mcnemar_power,
    mean_test_mde,
    mean_test_power,
)


def test_binomial_power_and_mde_match_monte_carlo() -> None:
    """Exact binomial power and MDE agree with seeded Monte Carlo simulations."""
    n, p0, alpha = 400, 0.50, 0.05
    mde = binomial_mde(n, p0, alpha, target_power=0.80)
    assert binomial_power(n, p0, mde, alpha) == pytest.approx(0.80, abs=1e-4)

    delta = 0.06
    analytic = binomial_power(n, p0, delta, alpha)
    mc = mc_binomial_power(n, p0, delta, alpha, n_sim=4000, seed=42)
    assert abs(analytic - mc) <= 0.03


def test_mcnemar_power_and_mde_match_monte_carlo() -> None:
    """McNemar analytic power and MDE agree with seeded Monte Carlo simulations."""
    n, psi, alpha = 500, 0.30, 0.05
    mde = mcnemar_mde(n, psi, alpha, target_power=0.80)
    assert mcnemar_power(n, psi, mde, alpha) == pytest.approx(0.80, abs=1e-4)

    delta = 0.065
    analytic = mcnemar_power(n, psi, delta, alpha)
    mc = mc_mcnemar_power(n, psi, delta, alpha, n_sim=4000, seed=7)
    assert abs(analytic - mc) <= 0.035


def test_mean_test_power_and_mde_match_dm_and_hac_monte_carlo() -> None:
    """Analytic normal-effective-n power and MDE match DM and HAC Monte Carlo."""
    n = 400
    ar_coef = 0.3
    innov_std = 0.02
    # Theoretical AR(1) long-run variance: sigma_eps^2 / (1 - rho)^2.
    lrv_theory = (innov_std**2) / ((1.0 - ar_coef) ** 2)
    alpha = 0.05

    mde = mean_test_mde(n, lrv_theory, alpha, target_power=0.80)
    assert mean_test_power(n, lrv_theory, mde, alpha) == pytest.approx(0.80, abs=1e-6)

    analytic = mean_test_power(n, lrv_theory, mde, alpha)
    mc_hac = mc_hac_power(
        n=n,
        ar_coef=ar_coef,
        innovation_std=innov_std,
        delta=mde,
        alpha=alpha,
        n_sim=400,
        seed=11,
    )
    assert abs(analytic - mc_hac) <= 0.06

    mc_dm = mc_dm_power(
        n=n,
        ar_coef=0.0,
        innovation_std=innov_std,
        horizon=3,
        delta=mean_test_mde(n, innov_std**2, alpha, target_power=0.80),
        alpha=alpha,
        n_sim=800,
        seed=19,
    )
    assert abs(0.80 - mc_dm) <= 0.05


def test_compute_power_for_test_result_dispatches_all_test_types() -> None:
    """compute_power_for_test_result produces finite estimates for each primary test."""
    binom_res = exact_binomial_test(successes=60, n=100, baseline_rate=0.5, alpha=0.05)
    p_binom = compute_power_for_test_result(binom_res, delta=0.10, baseline_rate=0.5)
    assert isinstance(p_binom, PowerEstimate)
    assert p_binom.method == "exact_binomial"
    assert 0.0 < p_binom.power < 1.0

    mcn_res = mcnemar_exact_test(
        np.array([True] * 30 + [False] * 10 + [True] * 60),
        np.array([False] * 30 + [True] * 10 + [True] * 60),
        alpha=0.05,
    )
    p_mcn = compute_power_for_test_result(mcn_res, delta=0.10)
    assert p_mcn.method == "mcnemar_normal"
    assert 0.0 < p_mcn.power < 1.0

    rng = np.random.default_rng(5)
    series = rng.normal(0.01, 0.02, size=200)
    dm_res = diebold_mariano_test(series, horizon=2, alpha=0.05)
    p_dm = compute_power_for_test_result(dm_res, delta=0.005)
    assert p_dm.method == "effective_n_normal"
    assert 0.0 < p_dm.power < 1.0

    hac_res = hac_t_test(series, alpha=0.05)
    p_hac = compute_power_for_test_result(hac_res, delta=0.005)
    assert p_hac.method == "effective_n_normal"
    assert 0.0 < p_hac.power < 1.0


def test_power_edge_cases_and_validation() -> None:
    """Power and MDE validate parameters and handle zero-variance / zero-discordant limits."""
    assert mean_test_power(100, lrv=0.0, delta=0.1, alpha=0.05) == 1.0
    assert mean_test_mde(100, lrv=0.0, alpha=0.05) == 0.0
    assert mcnemar_power(100, discordant_prob=0.0, delta=0.01, alpha=0.05) == 0.0
    assert binomial_power(50, baseline_rate=0.5, delta=0.5, alpha=0.05) == 1.0

    with pytest.raises(ValueError, match="delta must be positive"):
        binomial_power(100, 0.5, delta=0.0, alpha=0.05)

    with pytest.raises(ValueError, match=r"exceed 1\.0"):
        binomial_power(100, 0.8, delta=0.3, alpha=0.05)

    with pytest.raises(ValueError, match="target_power"):
        binomial_mde(100, 0.5, alpha=0.05, target_power=0.01)

    with pytest.raises(ValueError, match="discordant_prob"):
        mcnemar_power(100, discordant_prob=1.2, delta=0.1, alpha=0.05)

    with pytest.raises(ValueError, match="discordant_prob"):
        mcnemar_power(100, discordant_prob=0.2, delta=0.3, alpha=0.05)

    binom_res = exact_binomial_test(55, 100, 0.5, 0.05)
    with pytest.raises(ValueError, match="baseline_rate is required"):
        compute_power_for_test_result(binom_res, delta=0.05)

    # Zero-discordant McNemar result returns zero analytic power.
    mcn_zero = mcnemar_exact_test(np.array([True, False]), np.array([True, False]), alpha=0.05)
    p_mcn_zero = compute_power_for_test_result(mcn_zero, delta=0.1)
    assert p_mcn_zero.power == 0.0

    # Invalid parameter checks across power and MDE functions.
    with pytest.raises(ValueError, match="n must be at least 1"):
        binomial_power(0, 0.5, 0.1, 0.05)
    with pytest.raises(ValueError, match="alpha must lie strictly between"):
        binomial_power(100, 0.5, 0.1, 0.6)
    with pytest.raises(ValueError, match="baseline_rate must lie strictly"):
        binomial_power(100, 0.0, 0.1, 0.05)
    with pytest.raises(ValueError, match="baseline_rate must lie strictly"):
        binomial_mde(100, 1.0, 0.05)
    with pytest.raises(ValueError, match="Target power cannot be achieved"):
        binomial_mde(2, 0.9, 0.05, target_power=0.80)
    with pytest.raises(ValueError, match="lrv must be non-negative"):
        mean_test_power(100, -1.0, 0.1, 0.05)
    with pytest.raises(ValueError, match="lrv must be non-negative"):
        mean_test_mde(100, -1.0, 0.05)
    with pytest.raises(ValueError, match="Target power cannot be achieved"):
        mcnemar_mde(10, 0.1, 0.05, target_power=0.95)
