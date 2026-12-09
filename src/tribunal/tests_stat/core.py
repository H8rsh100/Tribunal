"""Primary statistical tests, Newey-West HAC, multiplicity, and effect metrics."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import scipy.stats as stats
from numpy.typing import NDArray

from tribunal.spec import PrimaryMetric

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class StatTestResult:
    """Result of a one-sided hypothesis test with two-sided (1 - alpha) confidence interval."""

    test_name: str
    effect: float
    statistic: float
    p_value: float
    ci_low: float
    ci_high: float
    alpha: float
    n: int
    variance_estimate: float
    effective_sample_size: float
    degrees_of_freedom: int | None = None


def _validate_alpha(alpha: float) -> None:
    if not (0.0 < alpha < 0.5):
        msg = "alpha must lie strictly between 0.0 and 0.5."
        raise ValueError(msg)


def hac_default_lag(n: int) -> int:
    """Newey-West automatic lag rule: floor(4 * (n / 100)^(2 / 9))."""
    if n < 2:
        msg = "n must be at least 2 to compute HAC lag."
        raise ValueError(msg)
    return math.floor(4.0 * math.pow(float(n) / 100.0, 2.0 / 9.0))


def newey_west_lrv(
    series: FloatArray,
    max_lags: int,
    *,
    use_correction: bool = True,
) -> float:
    """Compute Newey-West long-run variance with Bartlett weights.

    When ``use_correction=True``, applies the small-sample factor ``n / (n - 1)``
    matching ``statsmodels`` constant-only OLS with ``cov_type='HAC'``.
    """
    arr = np.asarray(series, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        msg = "series must be a 1-dimensional array with at least 2 observations."
        raise ValueError(msg)
    if max_lags < 0:
        msg = "max_lags must be non-negative."
        raise ValueError(msg)

    n = arr.size
    centered = arr - float(np.mean(arr))
    gamma_0 = float(np.dot(centered, centered) / n)
    lrv = gamma_0

    effective_lags = min(max_lags, n - 1)
    for lag in range(1, effective_lags + 1):
        weight = 1.0 - float(lag) / float(max_lags + 1)
        gamma_k = float(np.dot(centered[lag:], centered[:-lag]) / n)
        lrv += 2.0 * weight * gamma_k

    if lrv <= 0.0 and gamma_0 > 0.0:
        lrv = gamma_0
    if use_correction:
        lrv *= float(n) / float(n - 1)
    return max(0.0, lrv)


def exact_binomial_test(
    successes: int,
    n: int,
    baseline_rate: float,
    alpha: float,
) -> StatTestResult:
    """One-sided exact binomial test with two-sided (1 - alpha) Clopper-Pearson CI."""
    _validate_alpha(alpha)
    if n < 1:
        msg = "n must be at least 1."
        raise ValueError(msg)
    if not (0 <= successes <= n):
        msg = "successes must lie in [0, n]."
        raise ValueError(msg)
    if not (0.0 < baseline_rate < 1.0):
        msg = "baseline_rate must lie strictly between 0 and 1."
        raise ValueError(msg)

    binom_res = stats.binomtest(successes, n, p=baseline_rate, alternative="greater")
    ci = stats.binomtest(successes, n, p=baseline_rate, alternative="two-sided").proportion_ci(
        confidence_level=1.0 - alpha, method="exact"
    )
    p_hat = float(successes) / float(n)
    effect = p_hat - baseline_rate
    variance = p_hat * (1.0 - p_hat)

    return StatTestResult(
        test_name="exact_binomial",
        effect=effect,
        statistic=float(successes),
        p_value=float(binom_res.pvalue),
        ci_low=float(ci.low) - baseline_rate,
        ci_high=float(ci.high) - baseline_rate,
        alpha=alpha,
        n=n,
        variance_estimate=variance,
        effective_sample_size=float(n),
        degrees_of_freedom=None,
    )


def mcnemar_exact_test(
    model_correct: BoolArray,
    baseline_correct: BoolArray,
    alpha: float,
) -> StatTestResult:
    """One-sided exact McNemar test with Agresti-Min (1 - alpha) two-sided CI."""
    _validate_alpha(alpha)
    m = np.asarray(model_correct, dtype=np.bool_)
    b = np.asarray(baseline_correct, dtype=np.bool_)
    if m.ndim != 1 or m.shape != b.shape or m.size < 1:
        msg = "model_correct and baseline_correct must be non-empty 1D arrays of equal shape."
        raise ValueError(msg)

    n = int(m.size)
    n10 = int(np.sum(m & ~b))
    n01 = int(np.sum(~m & b))
    discordant = n10 + n01
    effect = float(n10 - n01) / float(n)

    if discordant == 0:
        p_value = 1.0
    else:
        p_value = float(stats.binomtest(n10, discordant, p=0.5, alternative="greater").pvalue)

    # Agresti-Min (2005) +0.5 adjustment to each of the four cells (+2 total).
    n_tilde = float(n) + 2.0
    p10_tilde = (float(n10) + 0.5) / n_tilde
    p01_tilde = (float(n01) + 0.5) / n_tilde
    diff_tilde = p10_tilde - p01_tilde
    se_tilde = math.sqrt(max(0.0, (p10_tilde + p01_tilde - diff_tilde * diff_tilde) / n_tilde))
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    ci_low = max(-1.0, diff_tilde - z_crit * se_tilde)
    ci_high = min(1.0, diff_tilde + z_crit * se_tilde)

    p10 = float(n10) / float(n)
    p01 = float(n01) / float(n)
    variance = max(0.0, p10 + p01 - effect * effect)

    return StatTestResult(
        test_name="mcnemar_exact",
        effect=effect,
        statistic=float(n10),
        p_value=p_value,
        ci_low=ci_low,
        ci_high=ci_high,
        alpha=alpha,
        n=n,
        variance_estimate=variance,
        effective_sample_size=float(n),
        degrees_of_freedom=None,
    )


def diebold_mariano_test(
    loss_diff: FloatArray,
    horizon: int,
    alpha: float,
) -> StatTestResult:
    """One-sided Diebold-Mariano test with HLN small-sample correction.

    Positive ``loss_diff`` values indicate the model achieves lower loss than the baseline.
    Uses Newey-West long-run variance with Bartlett weights at lag ``horizon - 1`` and
    a Student t reference distribution with ``n - 1`` degrees of freedom.
    """
    _validate_alpha(alpha)
    if horizon < 1:
        msg = "horizon must be at least 1."
        raise ValueError(msg)
    arr = np.asarray(loss_diff, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        msg = "loss_diff must be a 1D array with at least 2 observations."
        raise ValueError(msg)

    n = int(arr.size)
    hln_num = float(n + 1 - 2 * horizon) + float(horizon * (horizon - 1)) / float(n)
    if hln_num <= 0.0:
        msg = f"Sample size n={n} is too small for HLN correction at horizon={horizon}."
        raise ValueError(msg)

    hln_factor = math.sqrt(hln_num / float(n))
    max_lags = horizon - 1
    lrv_mle = newey_west_lrv(arr, max_lags=max_lags, use_correction=False)
    lrv_hln = lrv_mle / (hln_factor * hln_factor)
    se_hln = math.sqrt(lrv_hln / float(n))
    mean_diff = float(np.mean(arr))

    if se_hln == 0.0:
        t_stat = 0.0
        p_value = 0.0 if mean_diff > 0.0 else 1.0
        ci_low = mean_diff
        ci_high = mean_diff
    else:
        t_stat = mean_diff / se_hln
        p_value = float(stats.t.sf(t_stat, df=n - 1))
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
        ci_low = mean_diff - t_crit * se_hln
        ci_high = mean_diff + t_crit * se_hln

    sample_var = float(np.var(arr, ddof=1))
    n_eff = float(n) * (sample_var / lrv_hln) if lrv_hln > 0.0 and sample_var > 0.0 else float(n)

    return StatTestResult(
        test_name="diebold_mariano_hln",
        effect=mean_diff,
        statistic=t_stat,
        p_value=p_value,
        ci_low=ci_low,
        ci_high=ci_high,
        alpha=alpha,
        n=n,
        variance_estimate=lrv_hln,
        effective_sample_size=n_eff,
        degrees_of_freedom=n - 1,
    )


def hac_t_test(
    excess_returns: FloatArray,
    alpha: float,
    *,
    max_lags: int | None = None,
) -> StatTestResult:
    """One-sided Newey-West HAC t-test on excess net returns."""
    _validate_alpha(alpha)
    arr = np.asarray(excess_returns, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        msg = "excess_returns must be a 1D array with at least 2 observations."
        raise ValueError(msg)

    n = int(arr.size)
    resolved_lags = hac_default_lag(n) if max_lags is None else max_lags
    lrv = newey_west_lrv(arr, max_lags=resolved_lags, use_correction=True)
    se = math.sqrt(lrv / float(n))
    mean_ret = float(np.mean(arr))

    if se == 0.0:
        t_stat = 0.0
        p_value = 0.0 if mean_ret > 0.0 else 1.0
        ci_low = mean_ret
        ci_high = mean_ret
    else:
        t_stat = mean_ret / se
        p_value = float(stats.t.sf(t_stat, df=n - 1))
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
        ci_low = mean_ret - t_crit * se
        ci_high = mean_ret + t_crit * se

    sample_var = float(np.var(arr, ddof=1))
    n_eff = float(n) * (sample_var / lrv) if lrv > 0.0 and sample_var > 0.0 else float(n)

    return StatTestResult(
        test_name="hac_t_test",
        effect=mean_ret,
        statistic=t_stat,
        p_value=p_value,
        ci_low=ci_low,
        ci_high=ci_high,
        alpha=alpha,
        n=n,
        variance_estimate=lrv,
        effective_sample_size=n_eff,
        degrees_of_freedom=n - 1,
    )


def _validate_pvalues(p_values: Sequence[float]) -> FloatArray:
    arr = np.asarray(p_values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        msg = "p_values must be a non-empty 1D sequence."
        raise ValueError(msg)
    if np.any(~np.isfinite(arr)) or np.any(arr < 0.0) or np.any(arr > 1.0):
        msg = "p-values must lie in [0.0, 1.0]."
        raise ValueError(msg)
    return arr


def holm_bonferroni(p_values: Sequence[float]) -> tuple[float, ...]:
    """Adjust p-values using the Holm-Bonferroni step-down procedure."""
    arr = _validate_pvalues(p_values)
    m = arr.size
    order = np.argsort(arr, kind="mergesort")
    sorted_p = arr[order]
    scaled = sorted_p * np.arange(m, 0, -1, dtype=np.float64)
    cum_max = np.maximum.accumulate(scaled)
    capped = np.minimum(1.0, cum_max)

    adjusted = np.empty_like(arr)
    adjusted[order] = capped
    return tuple(float(x) for x in adjusted)


def benjamini_hochberg(p_values: Sequence[float]) -> tuple[float, ...]:
    """Adjust p-values using the Benjamini-Hochberg FDR step-up procedure."""
    arr = _validate_pvalues(p_values)
    m = arr.size
    order = np.argsort(arr, kind="mergesort")
    sorted_p = arr[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    scaled = sorted_p * (float(m) / ranks)
    rev_cum_min = np.minimum.accumulate(scaled[::-1])[::-1]
    capped = np.minimum(1.0, rev_cum_min)

    adjusted = np.empty_like(arr)
    adjusted[order] = capped
    return tuple(float(x) for x in adjusted)


def compute_loss_differential(
    metric: PrimaryMetric,
    target: FloatArray,
    model_pred: FloatArray,
    baseline_pred: FloatArray,
) -> FloatArray:
    """Compute per-period loss differential (baseline loss minus model loss)."""
    y = np.asarray(target, dtype=np.float64)
    m = np.asarray(model_pred, dtype=np.float64)
    b = np.asarray(baseline_pred, dtype=np.float64)
    if y.ndim != 1 or m.shape != y.shape or b.shape != y.shape:
        msg = "target, model_pred, and baseline_pred must be 1D arrays of matching shape."
        raise ValueError(msg)

    if metric == PrimaryMetric.SQUARED_ERROR:
        loss_m = np.square(y - m)
        loss_b = np.square(y - b)
    elif metric == PrimaryMetric.ABSOLUTE_ERROR:
        loss_m = np.abs(y - m)
        loss_b = np.abs(y - b)
    elif metric == PrimaryMetric.QLIKE:
        if np.any(y <= 0.0) or np.any(m <= 0.0) or np.any(b <= 0.0):
            msg = "QLIKE target and variance forecasts must be strictly positive."
            raise ValueError(msg)
        ratio_m = y / m
        ratio_b = y / b
        loss_m = ratio_m - np.log(ratio_m) - 1.0
        loss_b = ratio_b - np.log(ratio_b) - 1.0
    else:
        msg = f"compute_loss_differential applies only to loss metrics, got {metric.value!r}."
        raise ValueError(msg)

    return np.asarray(loss_b - loss_m, dtype=np.float64)
