"""Probability of Backtest Overfitting (PBO) via CSCV."""

from __future__ import annotations

import itertools

import numpy as np
import scipy.stats as stats
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from tribunal.multiplicity.dsr import MultiplicityComputationError

FloatArray = NDArray[np.float64]


class PboResult(BaseModel):
    """Summary and distributions produced by CSCV PBO estimation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pbo: float
    n_combinations: int
    n_slices: int
    n_trials: int
    n_obs: int
    logits: tuple[float, ...]
    is_best_sharpes: tuple[float, ...]
    oos_selected_sharpes: tuple[float, ...]
    degradation_mean: float
    degradation_slope: float


def _sharpe_from_sufficient_stats(
    sums: FloatArray,
    sum_sqs: FloatArray,
    counts: FloatArray,
) -> FloatArray:
    means = sums / counts
    vars_ddof1 = (sum_sqs - counts * (means * means)) / (counts - 1.0)
    vars_ddof1 = np.maximum(0.0, vars_ddof1)
    stds = np.sqrt(vars_ddof1)

    zero_std = vars_ddof1 <= 1e-13 * np.maximum(1e-30, means * means)
    if np.any(zero_std & (np.abs(means) > 1e-15)):
        msg = "Zero standard deviation with non-zero mean encountered in CSCV slice."
        raise MultiplicityComputationError(msg)

    safe_stds = np.where(zero_std, 1.0, stds)
    sharpes = np.where(zero_std, 0.0, means / safe_stds)
    return np.asarray(sharpes, dtype=np.float64)


def compute_pbo(
    performance_matrix: FloatArray,
    *,
    n_slices: int = 16,
) -> PboResult:
    """Estimate Probability of Backtest Overfitting via Bailey et al. (2015) CSCV.

    Splits the ``T x M`` matrix of per-period returns into ``S`` contiguous slices,
    evaluates all ``C(S, S/2)`` in-sample/out-of-sample partitions, breaks in-sample
    Sharpe ties deterministically by lowest trial index, and returns PBO plus the
    logit and performance degradation distributions.
    """
    mat = np.asarray(performance_matrix, dtype=np.float64)
    if mat.ndim != 2:
        msg = "performance_matrix must be 2-dimensional (T x M)."
        raise MultiplicityComputationError(msg)
    t_obs, m_trials = mat.shape
    if m_trials < 2:
        msg = "performance_matrix must contain at least 2 trials (M >= 2)."
        raise MultiplicityComputationError(msg)
    if not np.all(np.isfinite(mat)):
        msg = "performance_matrix must contain only finite numbers."
        raise MultiplicityComputationError(msg)
    if n_slices < 2 or n_slices % 2 != 0:
        msg = f"n_slices must be an even integer >= 2, got {n_slices}."
        raise MultiplicityComputationError(msg)
    if t_obs < n_slices:
        msg = f"Number of observations T={t_obs} must satisfy T >= S ({n_slices})."
        raise MultiplicityComputationError(msg)

    slices = np.array_split(mat, n_slices, axis=0)
    slice_counts = np.asarray([s.shape[0] for s in slices], dtype=np.float64)
    slice_sums = np.asarray([np.sum(s, axis=0) for s in slices], dtype=np.float64)
    slice_ssqs = np.asarray([np.sum(s * s, axis=0) for s in slices], dtype=np.float64)

    half = n_slices // 2
    comb_list = list(itertools.combinations(range(n_slices), half))
    comb_idx = np.asarray(comb_list, dtype=np.intp)
    n_comb = comb_idx.shape[0]

    is_counts = np.sum(slice_counts[comb_idx], axis=1)[:, None]
    oos_counts = float(t_obs) - is_counts
    if np.any(is_counts < 2.0) or np.any(oos_counts < 2.0):
        msg = "Each in-sample and out-of-sample partition must contain at least 2 observations."
        raise MultiplicityComputationError(msg)

    total_sums = np.sum(slice_sums, axis=0)[None, :]
    total_ssqs = np.sum(slice_ssqs, axis=0)[None, :]

    is_sums = np.sum(slice_sums[comb_idx], axis=1)
    is_ssqs = np.sum(slice_ssqs[comb_idx], axis=1)
    oos_sums = total_sums - is_sums
    oos_ssqs = total_ssqs - is_ssqs

    sr_is = _sharpe_from_sufficient_stats(is_sums, is_ssqs, is_counts)
    sr_oos = _sharpe_from_sufficient_stats(oos_sums, oos_ssqs, oos_counts)

    # np.argmax resolves ties deterministically by lowest column index.
    best_indices = np.argmax(sr_is, axis=1)
    is_best = sr_is[np.arange(n_comb), best_indices]
    oos_selected = sr_oos[np.arange(n_comb), best_indices]

    # Rank 1 = worst OOS Sharpe, rank M = best OOS Sharpe.
    ranks_matrix = stats.rankdata(sr_oos, method="average", axis=1)
    selected_ranks = ranks_matrix[np.arange(n_comb), best_indices]
    omegas = selected_ranks / float(m_trials + 1)
    logits_arr = np.log(omegas / (1.0 - omegas))

    pbo = float(np.mean(logits_arr <= 0.0))
    degradation_mean = float(np.mean(is_best - oos_selected))

    is_var = float(np.var(is_best))
    if is_var > 0.0:
        cov = float(np.mean((is_best - np.mean(is_best)) * (oos_selected - np.mean(oos_selected))))
        degradation_slope = cov / is_var
    else:
        degradation_slope = 0.0

    return PboResult(
        pbo=pbo,
        n_combinations=n_comb,
        n_slices=n_slices,
        n_trials=m_trials,
        n_obs=t_obs,
        logits=tuple(float(x) for x in logits_arr),
        is_best_sharpes=tuple(float(x) for x in is_best),
        oos_selected_sharpes=tuple(float(x) for x in oos_selected),
        degradation_mean=degradation_mean,
        degradation_slope=degradation_slope,
    )
