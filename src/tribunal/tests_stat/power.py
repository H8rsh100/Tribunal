"""Analytic power, minimum detectable effect (MDE), and Monte Carlo validators."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.optimize as opt
import scipy.stats as stats
from numpy.typing import NDArray

from tribunal.tests_stat.core import StatTestResult, diebold_mariano_test, hac_t_test

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class PowerEstimate:
    """Analytic power and MDE estimate associated with a statistical test."""

    power: float
    mde: float
    variance_estimate: float
    effective_sample_size: float
    method: str


def _validate_power_inputs(n: int, alpha: float, delta: float) -> None:
    if n < 1:
        msg = "n must be at least 1."
        raise ValueError(msg)
    if not (0.0 < alpha < 0.5):
        msg = "alpha must lie strictly between 0.0 and 0.5."
        raise ValueError(msg)
    if delta <= 0.0:
        msg = "delta must be positive."
        raise ValueError(msg)


def _validate_target_power(alpha: float, target_power: float) -> None:
    if not (alpha < target_power < 1.0):
        msg = "target_power must lie strictly between alpha and 1.0."
        raise ValueError(msg)


def _binomial_critical_k(n: int, baseline_rate: float, alpha: float) -> int:
    k_cand = int(stats.binom.isf(alpha, n, baseline_rate))
    while k_cand <= n and float(stats.binom.sf(k_cand - 1, n, baseline_rate)) > alpha:
        k_cand += 1
    while k_cand > 1 and float(stats.binom.sf(k_cand - 2, n, baseline_rate)) <= alpha:
        k_cand -= 1
    return k_cand


def binomial_power(
    n: int,
    baseline_rate: float,
    delta: float,
    alpha: float,
) -> float:
    """Exact one-sided binomial power at ``p1 = baseline_rate + delta``."""
    _validate_power_inputs(n, alpha, delta)
    if not (0.0 < baseline_rate < 1.0):
        msg = "baseline_rate must lie strictly between 0.0 and 1.0."
        raise ValueError(msg)
    p1 = baseline_rate + delta
    if p1 > 1.0:
        msg = "baseline_rate + delta cannot exceed 1.0."
        raise ValueError(msg)
    k_crit = _binomial_critical_k(n, baseline_rate, alpha)
    if k_crit > n:
        return 0.0
    if p1 >= 1.0:
        return 1.0
    return float(stats.binom.sf(k_crit - 1, n, p1))


def binomial_mde(
    n: int,
    baseline_rate: float,
    alpha: float,
    target_power: float = 0.80,
) -> float:
    """Exact minimum detectable accuracy gain above ``baseline_rate`` at ``target_power``."""
    _validate_power_inputs(n, alpha, 1e-6)
    _validate_target_power(alpha, target_power)
    if not (0.0 < baseline_rate < 1.0):
        msg = "baseline_rate must lie strictly between 0.0 and 1.0."
        raise ValueError(msg)

    k_crit = _binomial_critical_k(n, baseline_rate, alpha)
    if k_crit > n:
        msg = "Target power cannot be achieved with given n, baseline_rate, and alpha."
        raise ValueError(msg)

    def _objective(p_alt: float) -> float:
        return float(stats.binom.sf(k_crit - 1, n, p_alt)) - target_power

    p_star = float(opt.brentq(_objective, baseline_rate, 1.0, xtol=1e-12))
    return p_star - baseline_rate


def mcnemar_power(
    n: int,
    discordant_prob: float,
    delta: float,
    alpha: float,
) -> float:
    """Analytic Connor (1987) normal-approximation power for one-sided McNemar test."""
    _validate_power_inputs(n, alpha, delta)
    if not (0.0 <= discordant_prob <= 1.0):
        msg = "discordant_prob must lie in [0.0, 1.0]."
        raise ValueError(msg)
    if discordant_prob == 0.0:
        return 0.0
    if delta > discordant_prob:
        msg = "delta cannot exceed discordant_prob."
        raise ValueError(msg)

    z_alpha = float(stats.norm.ppf(1.0 - alpha))
    se_null = math.sqrt(discordant_prob / float(n))
    var_alt = discordant_prob - delta * delta
    if var_alt <= 0.0:
        return 1.0 if delta > z_alpha * se_null else 0.0
    se_alt = math.sqrt(var_alt / float(n))
    return float(stats.norm.cdf((delta - z_alpha * se_null) / se_alt))


def mcnemar_mde(
    n: int,
    discordant_prob: float,
    alpha: float,
    target_power: float = 0.80,
) -> float:
    """Minimum detectable paired accuracy difference for McNemar at ``target_power``."""
    _validate_power_inputs(n, alpha, 1e-6)
    _validate_target_power(alpha, target_power)
    if not (0.0 < discordant_prob <= 1.0):
        msg = "discordant_prob must lie in (0.0, 1.0]."
        raise ValueError(msg)

    def _objective(d: float) -> float:
        return mcnemar_power(n, discordant_prob, d, alpha) - target_power

    if _objective(discordant_prob) < 0.0:
        msg = "Target power cannot be achieved with given n and discordant_prob."
        raise ValueError(msg)
    return float(opt.brentq(_objective, 1e-12, discordant_prob, xtol=1e-12))


def mean_test_power(
    n: int,
    lrv: float,
    delta: float,
    alpha: float,
) -> float:
    """Normal-approximation power using effective sample size implied by long-run variance."""
    _validate_power_inputs(n, alpha, delta)
    if lrv < 0.0:
        msg = "lrv must be non-negative."
        raise ValueError(msg)
    if lrv == 0.0:
        return 1.0
    se_eff = math.sqrt(lrv / float(n))
    z_alpha = float(stats.norm.ppf(1.0 - alpha))
    return float(stats.norm.cdf(delta / se_eff - z_alpha))


def mean_test_mde(
    n: int,
    lrv: float,
    alpha: float,
    target_power: float = 0.80,
) -> float:
    """Minimum detectable mean effect at ``target_power`` for DM and HAC tests."""
    _validate_power_inputs(n, alpha, 1e-6)
    _validate_target_power(alpha, target_power)
    if lrv < 0.0:
        msg = "lrv must be non-negative."
        raise ValueError(msg)
    if lrv == 0.0:
        return 0.0
    se_eff = math.sqrt(lrv / float(n))
    z_alpha = float(stats.norm.ppf(1.0 - alpha))
    z_beta = float(stats.norm.ppf(target_power))
    return (z_alpha + z_beta) * se_eff


def compute_power_for_test_result(
    result: StatTestResult,
    delta: float,
    *,
    target_power: float = 0.80,
    baseline_rate: float | None = None,
) -> PowerEstimate:
    """Evaluate analytic power and MDE at ``delta`` from an observed ``StatTestResult``."""
    if result.test_name == "exact_binomial":
        if baseline_rate is None:
            msg = "baseline_rate is required to compute exact binomial power."
            raise ValueError(msg)
        power_val = binomial_power(result.n, baseline_rate, delta, result.alpha)
        mde_val = binomial_mde(result.n, baseline_rate, result.alpha, target_power)
        return PowerEstimate(
            power=power_val,
            mde=mde_val,
            variance_estimate=result.variance_estimate,
            effective_sample_size=result.effective_sample_size,
            method="exact_binomial",
        )

    if result.test_name == "mcnemar_exact":
        psi = min(1.0, max(0.0, result.variance_estimate + result.effect * result.effect))
        if psi <= 0.0:
            return PowerEstimate(
                power=0.0,
                mde=1.0,
                variance_estimate=result.variance_estimate,
                effective_sample_size=result.effective_sample_size,
                method="mcnemar_normal",
            )
        power_val = 1.0 if delta > psi else mcnemar_power(result.n, psi, delta, result.alpha)
        mde_val = mcnemar_mde(result.n, psi, result.alpha, target_power)
        return PowerEstimate(
            power=power_val,
            mde=mde_val,
            variance_estimate=result.variance_estimate,
            effective_sample_size=result.effective_sample_size,
            method="mcnemar_normal",
        )

    power_val = mean_test_power(result.n, result.variance_estimate, delta, result.alpha)
    mde_val = mean_test_mde(result.n, result.variance_estimate, result.alpha, target_power)
    return PowerEstimate(
        power=power_val,
        mde=mde_val,
        variance_estimate=result.variance_estimate,
        effective_sample_size=result.effective_sample_size,
        method="effective_n_normal",
    )


def mc_binomial_power(
    n: int,
    baseline_rate: float,
    delta: float,
    alpha: float,
    *,
    n_sim: int,
    seed: int,
) -> float:
    """Seeded Monte Carlo rejection rate for exact binomial test under alternative."""
    _validate_power_inputs(n, alpha, delta)
    rng = np.random.default_rng(seed)
    k_crit = _binomial_critical_k(n, baseline_rate, alpha)
    counts = rng.binomial(n, baseline_rate + delta, size=n_sim)
    return float(np.mean(counts >= k_crit))


def mc_mcnemar_power(
    n: int,
    discordant_prob: float,
    delta: float,
    alpha: float,
    *,
    n_sim: int,
    seed: int,
) -> float:
    """Seeded Monte Carlo rejection rate for exact one-sided McNemar test."""
    _validate_power_inputs(n, alpha, delta)
    p10 = 0.5 * (discordant_prob + delta)
    p01 = 0.5 * (discordant_prob - delta)
    p_conc = 1.0 - discordant_prob
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(n, [p10, p01, p_conc], size=n_sim)
    n10_arr = draws[:, 0]
    n01_arr = draws[:, 1]
    disc_arr = n10_arr + n01_arr
    rejects = 0
    for idx in range(n_sim):
        disc = int(disc_arr[idx])
        if disc > 0:
            p_val = float(stats.binom.sf(int(n10_arr[idx]) - 1, disc, 0.5))
            if p_val <= alpha:
                rejects += 1
    return float(rejects) / float(n_sim)


def _simulate_stationary_ar1(
    rng: np.random.Generator,
    n: int,
    ar_coef: float,
    innovation_std: float,
    mean_shift: float,
) -> FloatArray:
    out = np.empty(n, dtype=np.float64)
    init_std = innovation_std / math.sqrt(1.0 - ar_coef * ar_coef)
    prev = float(rng.normal(0.0, init_std))
    eps = rng.normal(0.0, innovation_std, size=n)
    for t in range(n):
        prev = ar_coef * prev + float(eps[t])
        out[t] = mean_shift + prev
    return out


def mc_hac_power(
    n: int,
    ar_coef: float,
    innovation_std: float,
    delta: float,
    alpha: float,
    *,
    n_sim: int,
    seed: int,
) -> float:
    """Seeded Monte Carlo rejection rate for HAC t-test under stationary AR(1) alternative."""
    _validate_power_inputs(n, alpha, delta)
    rng = np.random.default_rng(seed)
    rejects = 0
    for _ in range(n_sim):
        series = _simulate_stationary_ar1(rng, n, ar_coef, innovation_std, delta)
        if hac_t_test(series, alpha=alpha).p_value < alpha:
            rejects += 1
    return float(rejects) / float(n_sim)


def mc_dm_power(
    n: int,
    ar_coef: float,
    innovation_std: float,
    horizon: int,
    delta: float,
    alpha: float,
    *,
    n_sim: int,
    seed: int,
) -> float:
    """Seeded Monte Carlo rejection rate for DM-HLN test under stationary AR(1) alternative."""
    _validate_power_inputs(n, alpha, delta)
    rng = np.random.default_rng(seed)
    rejects = 0
    for _ in range(n_sim):
        series = _simulate_stationary_ar1(rng, n, ar_coef, innovation_std, delta)
        if diebold_mariano_test(series, horizon=horizon, alpha=alpha).p_value < alpha:
            rejects += 1
    return float(rejects) / float(n_sim)
