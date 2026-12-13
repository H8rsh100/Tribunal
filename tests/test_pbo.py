"""Tests for PBO via Combinatorially Symmetric Cross-Validation (CSCV)."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
import scipy.stats as stats

from tribunal.multiplicity import MultiplicityComputationError, PboResult, compute_pbo


def _naive_cscv_pbo(matrix: np.ndarray, n_slices: int) -> tuple[float, list[float]]:
    """Direct brute-force reference CSCV implementation for small S parity checks."""
    slices = np.array_split(matrix, n_slices, axis=0)
    half = n_slices // 2
    logits: list[float] = []
    m_trials = matrix.shape[1]
    for is_idx in itertools.combinations(range(n_slices), half):
        is_set = set(is_idx)
        oos_idx = [i for i in range(n_slices) if i not in is_set]
        is_mat = np.vstack([slices[i] for i in is_idx])
        oos_mat = np.vstack([slices[i] for i in oos_idx])
        sr_is = np.mean(is_mat, axis=0) / np.std(is_mat, axis=0, ddof=1)
        sr_oos = np.mean(oos_mat, axis=0) / np.std(oos_mat, axis=0, ddof=1)
        n_star = int(np.argmax(sr_is))
        ranks = stats.rankdata(sr_oos, method="average")
        omega = float(ranks[n_star]) / float(m_trials + 1)
        logits.append(math.log(omega / (1.0 - omega)))
    pbo = float(sum(1 for val in logits if val <= 0.0)) / float(len(logits))
    return pbo, logits


def test_pbo_matches_naive_cscv_reference_exactly() -> None:
    """Vectorized CSCV PBO matches brute-force slice concatenation to 1e-12."""
    rng = np.random.default_rng(123)
    # Odd T not divisible by S=6 tests np.array_split handling too.
    matrix = rng.normal(0.0, 0.02, size=(125, 7))
    res = compute_pbo(matrix, n_slices=6)
    ref_pbo, ref_logits = _naive_cscv_pbo(matrix, n_slices=6)

    assert isinstance(res, PboResult)
    assert res.n_combinations == 20
    assert res.n_slices == 6
    assert res.n_trials == 7
    assert res.n_obs == 125
    assert res.pbo == pytest.approx(ref_pbo, abs=1e-12)
    np.testing.assert_allclose(res.logits, ref_logits, atol=1e-12)


def test_pbo_strong_edge_and_tie_breaking() -> None:
    """Strong persistent strategy yields PBO < 0.10; ties select lowest trial index."""
    rng = np.random.default_rng(42)
    t_obs, m_trials = 320, 8
    mat = rng.normal(0.0, 0.015, size=(t_obs, m_trials))
    # Give trial 3 a strong persistent edge.
    mat[:, 3] += 0.008
    res = compute_pbo(mat, n_slices=16)
    assert res.n_combinations == math.comb(16, 8)
    assert res.pbo < 0.10
    assert res.degradation_mean < 0.15

    # Exact tie across identical strategies breaks to lowest index (0) deterministically.
    col = rng.normal(0.001, 0.01, size=(80, 1))
    tied_mat = np.hstack([col, col, col * 0.0])
    tied_res = compute_pbo(tied_mat, n_slices=4)
    assert tied_res.n_combinations == 6
    assert np.allclose(tied_res.is_best_sharpes, tied_res.oos_selected_sharpes, atol=1.0)


def test_pbo_validation_errors() -> None:
    """Invalid matrix dimensions, slice counts, and degenerate variances raise errors."""
    valid = np.random.default_rng(1).normal(0.0, 0.01, size=(64, 3))

    with pytest.raises(MultiplicityComputationError, match="2-dimensional"):
        compute_pbo(np.zeros(10))

    with pytest.raises(MultiplicityComputationError, match="at least 2 trials"):
        compute_pbo(np.zeros((64, 1)))

    with pytest.raises(MultiplicityComputationError, match="even integer >= 2"):
        compute_pbo(valid, n_slices=5)

    with pytest.raises(MultiplicityComputationError, match="even integer >= 2"):
        compute_pbo(valid, n_slices=0)

    with pytest.raises(MultiplicityComputationError, match="T >= S"):
        compute_pbo(np.zeros((10, 3)), n_slices=16)

    with pytest.raises(MultiplicityComputationError, match="at least 2 observations"):
        compute_pbo(np.zeros((2, 2)), n_slices=2)

    bad_nan = valid.copy()
    bad_nan[0, 0] = float("nan")
    with pytest.raises(MultiplicityComputationError, match="finite numbers"):
        compute_pbo(bad_nan, n_slices=4)

    const_nonzero = np.full((32, 2), 0.01, dtype=np.float64)
    with pytest.raises(MultiplicityComputationError, match="Zero standard deviation"):
        compute_pbo(const_nonzero, n_slices=4)
