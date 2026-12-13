"""Probabilistic Sharpe Ratio (PSR), SR0 benchmark, and Deflated Sharpe Ratio (DSR)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import scipy.stats as stats
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from tribunal.multiplicity.trial_log import TrialRecord, compute_return_summary_stats

FloatArray = NDArray[np.float64]
EULER_MASCHERONI: float = float(np.euler_gamma)


class MultiplicityComputationError(ValueError):
    """Structured error raised when PSR or DSR inputs yield undefined math."""


class TrialVarianceUnavailableError(MultiplicityComputationError):
    """Raised when trial count N >= 2 but fewer than 2 distinct logged trials exist."""


class DeflationSensitivityRow(BaseModel):
    """Single row of the N/2, N, 2N deflation sensitivity table."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trial_count: int
    sr0: float | None
    statistic: float | None


class DsrResult(BaseModel):
    """Complete Deflated Sharpe Ratio result including N/2, N, 2N sensitivity."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dsr: float
    psr_zero: float
    sr_hat: float
    sr0: float
    var_trials: float
    trial_count: int
    sensitivity: tuple[DeflationSensitivityRow, ...]


def _check_finite(value: float, name: str) -> None:
    if not math.isfinite(value):
        msg = f"{name} must be finite, got {value!r}."
        raise MultiplicityComputationError(msg)


def probabilistic_sharpe_ratio(
    sr_hat: float,
    sr0: float,
    n_obs: int,
    *,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
) -> float:
    """Compute Probabilistic Sharpe Ratio against benchmark ``sr0`` using non-excess kurtosis."""
    if n_obs < 2:
        msg = "n_obs must be at least 2 to compute PSR."
        raise MultiplicityComputationError(msg)
    _check_finite(sr_hat, "sr_hat")
    _check_finite(sr0, "sr0")
    _check_finite(skewness, "skewness")
    _check_finite(kurtosis, "kurtosis")

    denom_sq = 1.0 - skewness * sr_hat + ((kurtosis - 1.0) / 4.0) * (sr_hat * sr_hat)
    if not math.isfinite(denom_sq) or denom_sq <= 0.0:
        msg = (
            "Non-positive denominator inside PSR square root "
            f"(1 - skew*SR + ((kurt-1)/4)*SR^2 = {denom_sq!r})."
        )
        raise MultiplicityComputationError(msg)

    z_score = (sr_hat - sr0) * math.sqrt(float(n_obs - 1)) / math.sqrt(denom_sq)
    return float(stats.norm.cdf(z_score))


def expected_max_sharpe_benchmark(
    trial_count: int,
    trial_sharpe_variance: float,
) -> float:
    """Compute Bailey and Lopez de Prado (2014) expected maximum Sharpe benchmark SR0."""
    if trial_count < 1:
        msg = "trial_count must be at least 1."
        raise MultiplicityComputationError(msg)
    _check_finite(trial_sharpe_variance, "trial_sharpe_variance")
    if trial_sharpe_variance < 0.0:
        msg = "trial_sharpe_variance must be non-negative."
        raise MultiplicityComputationError(msg)
    if trial_count == 1 or trial_sharpe_variance == 0.0:
        return 0.0

    z1 = float(stats.norm.ppf(1.0 - 1.0 / float(trial_count)))
    z2 = float(stats.norm.ppf(1.0 - 1.0 / (float(trial_count) * math.e)))
    return math.sqrt(trial_sharpe_variance) * (
        (1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2
    )


def deflated_sharpe_ratio(
    sr_hat: float,
    n_obs: int,
    skewness: float,
    kurtosis: float,
    trial_count: int,
    trial_sharpe_variance: float | None,
) -> DsrResult:
    """Compute DSR and the N/2, N, 2N sensitivity table with Phase 2 edge-case guards."""
    if trial_count < 1:
        msg = "trial_count must be at least 1."
        raise MultiplicityComputationError(msg)

    psr_zero = probabilistic_sharpe_ratio(
        sr_hat,
        0.0,
        n_obs,
        skewness=skewness,
        kurtosis=kurtosis,
    )

    if trial_count == 1:
        resolved_var = 0.0 if trial_sharpe_variance is None else trial_sharpe_variance
        if resolved_var < 0.0:
            msg = "trial_sharpe_variance must be non-negative."
            raise MultiplicityComputationError(msg)
        sr0 = 0.0
        dsr = psr_zero
    else:
        if trial_sharpe_variance is None:
            msg = (
                "Trial Sharpe variance is undefined with fewer than 2 distinct logged trials "
                f"for trial_count={trial_count}."
            )
            raise TrialVarianceUnavailableError(msg)
        resolved_var = trial_sharpe_variance
        sr0 = expected_max_sharpe_benchmark(trial_count, resolved_var)
        dsr = probabilistic_sharpe_ratio(
            sr_hat,
            sr0,
            n_obs,
            skewness=skewness,
            kurtosis=kurtosis,
        )

    grid = (max(1, trial_count // 2), trial_count, 2 * trial_count)
    sensitivity_rows: list[DeflationSensitivityRow] = []
    for count_k in grid:
        if count_k == 1:
            sensitivity_rows.append(
                DeflationSensitivityRow(trial_count=1, sr0=0.0, statistic=psr_zero)
            )
        elif trial_sharpe_variance is None:
            sensitivity_rows.append(
                DeflationSensitivityRow(trial_count=count_k, sr0=None, statistic=None)
            )
        else:
            sr0_k = expected_max_sharpe_benchmark(count_k, resolved_var)
            dsr_k = probabilistic_sharpe_ratio(
                sr_hat,
                sr0_k,
                n_obs,
                skewness=skewness,
                kurtosis=kurtosis,
            )
            sensitivity_rows.append(
                DeflationSensitivityRow(trial_count=count_k, sr0=sr0_k, statistic=dsr_k)
            )

    return DsrResult(
        dsr=dsr,
        psr_zero=psr_zero,
        sr_hat=sr_hat,
        sr0=sr0,
        var_trials=resolved_var,
        trial_count=trial_count,
        sensitivity=tuple(sensitivity_rows),
    )


def family_trial_summary(
    records: Sequence[TrialRecord],
    planned_trials: int,
) -> tuple[int, float | None]:
    """Resolve effective trial count N and distinct-trial Sharpe sample variance."""
    if planned_trials < 1:
        msg = "planned_trials must be at least 1."
        raise MultiplicityComputationError(msg)

    by_config: dict[str, TrialRecord] = {}
    for rec in sorted(records, key=lambda r: r.sequence_number):
        by_config[rec.config_hash] = rec

    distinct_count = len(by_config)
    n_effective = max(distinct_count, planned_trials)

    sharpes = [
        rec.summary_stats.sharpe for rec in by_config.values() if rec.summary_stats is not None
    ]
    if len(sharpes) < 2:
        return n_effective, None
    return n_effective, float(np.var(np.asarray(sharpes, dtype=np.float64), ddof=1))


def deflated_sharpe_from_series(
    series: FloatArray,
    family_records: Sequence[TrialRecord],
    planned_trials: int,
) -> DsrResult:
    """Compute DSR for a per-period return series against its family trial log."""
    try:
        stats_summary = compute_return_summary_stats(series)
    except ValueError as exc:
        raise MultiplicityComputationError(str(exc)) from exc

    n_effective, var_trials = family_trial_summary(family_records, planned_trials)
    return deflated_sharpe_ratio(
        sr_hat=stats_summary.sharpe,
        n_obs=stats_summary.n_obs,
        skewness=stats_summary.skewness,
        kurtosis=stats_summary.kurtosis,
        trial_count=n_effective,
        trial_sharpe_variance=var_trials,
    )
