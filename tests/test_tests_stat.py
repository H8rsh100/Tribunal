"""Tests for tribunal.tests_stat: primary tests, multiplicity, and reference cross-checks."""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.stats as stats
import statsmodels.api as sm
from statsmodels.stats.contingency_tables import mcnemar as sm_mcnemar
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

from tribunal.spec import PrimaryMetric
from tribunal.tests_stat import (
    StatTestResult,
    benjamini_hochberg,
    compute_loss_differential,
    diebold_mariano_test,
    exact_binomial_test,
    hac_default_lag,
    hac_t_test,
    holm_bonferroni,
    mcnemar_exact_test,
    newey_west_lrv,
)


def test_exact_binomial_matches_scipy_and_statsmodels_proportion_confint() -> None:
    """Exact binomial test and Clopper-Pearson CI match scipy and statsmodels."""
    k, n, p0, alpha = 68, 100, 0.55, 0.05
    res = exact_binomial_test(successes=k, n=n, baseline_rate=p0, alpha=alpha)
    assert isinstance(res, StatTestResult)

    ref_binom = stats.binomtest(k, n, p=p0, alternative="greater")
    ref_ci_low, ref_ci_high = proportion_confint(k, n, alpha=alpha, method="beta")

    assert res.effect == pytest.approx(k / n - p0, abs=1e-12)
    assert res.p_value == pytest.approx(float(ref_binom.pvalue), abs=1e-12)
    assert res.ci_low == pytest.approx(float(ref_ci_low) - p0, abs=1e-12)
    assert res.ci_high == pytest.approx(float(ref_ci_high) - p0, abs=1e-12)
    assert res.effective_sample_size == float(n)


def test_mcnemar_exact_matches_statsmodels_and_agresti_min_ci() -> None:
    """McNemar exact p-value matches statsmodels two-sided parity and Agresti-Min CI."""
    model_ok = np.array([True] * 50 + [True] * 24 + [False] * 10 + [False] * 16)
    base_ok = np.array([True] * 50 + [False] * 24 + [True] * 10 + [False] * 16)
    alpha = 0.05

    res = mcnemar_exact_test(model_ok, base_ok, alpha=alpha)
    assert res.effect == pytest.approx((24 - 10) / 100.0, abs=1e-12)

    # Verify one-sided exact binomial on discordant pairs (n10=24, n01=10).
    p_greater = float(stats.binomtest(24, 34, p=0.5, alternative="greater").pvalue)
    p_less = float(stats.binomtest(24, 34, p=0.5, alternative="less").pvalue)
    assert res.p_value == pytest.approx(p_greater, abs=1e-12)

    table = np.array([[50, 24], [10, 16]])
    sm_res = sm_mcnemar(table, exact=True)
    assert min(1.0, 2.0 * min(p_greater, p_less)) == pytest.approx(float(sm_res.pvalue), abs=1e-12)

    # Hand-verified Agresti-Min (+0.5 per cell, n_tilde = 102) two-sided 95 percent CI.
    n_tilde = 102.0
    p10_t = 24.5 / n_tilde
    p01_t = 10.5 / n_tilde
    diff_t = p10_t - p01_t
    se_t = math.sqrt((p10_t + p01_t - diff_t * diff_t) / n_tilde)
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    assert res.ci_low == pytest.approx(diff_t - z * se_t, abs=1e-12)
    assert res.ci_high == pytest.approx(diff_t + z * se_t, abs=1e-12)

    # Zero discordant pairs returns p_value = 1.0.
    same = np.array([True, False, True, False])
    zero_disc = mcnemar_exact_test(same, same, alpha=0.05)
    assert zero_disc.p_value == 1.0
    assert zero_disc.effect == 0.0


def test_newey_west_lrv_matches_statsmodels_ols_hac() -> None:
    """Newey-West LRV matches statsmodels constant-only OLS with cov_type='HAC'."""
    rng = np.random.default_rng(99)
    x = rng.normal(0.0, 1.0, size=120)
    # Introduce AR(1) dependence.
    for idx in range(1, len(x)):
        x[idx] += 0.5 * x[idx - 1]

    for max_lags in (0, 1, 4):
        for use_corr in (True, False):
            lrv = newey_west_lrv(x, max_lags=max_lags, use_correction=use_corr)
            ols_res = sm.OLS(x, np.ones((len(x), 1))).fit(
                cov_type="HAC",
                cov_kwds={
                    "maxlags": max_lags,
                    "kernel": "bartlett",
                    "use_correction": use_corr,
                },
            )
            sm_lrv = float(ols_res.cov_params()[0, 0]) * len(x)
            assert lrv == pytest.approx(sm_lrv, rel=1e-12, abs=1e-12)


def test_diebold_mariano_hln_hand_derived_worked_examples() -> None:
    """DM with HLN matches hand-derived worked examples for h=1 and h=2.

    Hand derivation for d = [1.0, 2.0, 0.0, 3.0, 2.0] (n = 5):
      mean(d) = 8 / 5 = 1.6
      centered e = [-0.6, 0.4, -1.6, 1.4, 0.4]
      gamma_0 = (0.36 + 0.16 + 2.56 + 1.96 + 0.16) / 5 = 5.20 / 5 = 1.04
      gamma_1 = (-0.24 - 0.64 - 2.24 + 0.56) / 5 = -2.56 / 5 = -0.512

    Case A (horizon = 1, max_lags = 0):
      lrv_mle = 1.04, var_dm = 1.04 / 5 = 0.208
      hln_factor = sqrt((5 + 1 - 2 + 0) / 5) = sqrt(0.8)
      se_hln = sqrt(0.208 / 0.8) = sqrt(0.26)
      DM_HLN = 1.6 / sqrt(0.26) = 3.1378581622109447
      p = t.sf(DM_HLN, df=4) = 0.01746006561174885

    Case B (horizon = 2, max_lags = 1, Bartlett w_1 = 0.5):
      lrv_mle = 1.04 + 2 * 0.5 * (-0.512) = 0.528
      var_dm = 0.528 / 5 = 0.1056
      hln_factor = sqrt((5 + 1 - 4 + 2 / 5) / 5) = sqrt(2.4 / 5) = sqrt(0.48)
      se_hln = sqrt(0.1056 / 0.48) = sqrt(0.22)
      DM_HLN = 1.6 / sqrt(0.22) = 3.411211461689767
      p = t.sf(DM_HLN, df=4) = 0.013493545354032833
    """
    d = np.array([1.0, 2.0, 0.0, 3.0, 2.0], dtype=np.float64)
    alpha = 0.05

    res_h1 = diebold_mariano_test(d, horizon=1, alpha=alpha)
    expected_se_h1 = math.sqrt(0.26)
    expected_t_h1 = 1.6 / expected_se_h1
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=4))
    assert res_h1.effect == pytest.approx(1.6, abs=1e-12)
    assert res_h1.statistic == pytest.approx(expected_t_h1, abs=1e-12)
    assert res_h1.p_value == pytest.approx(float(stats.t.sf(expected_t_h1, df=4)), abs=1e-12)
    assert res_h1.ci_low == pytest.approx(1.6 - t_crit * expected_se_h1, abs=1e-12)
    assert res_h1.ci_high == pytest.approx(1.6 + t_crit * expected_se_h1, abs=1e-12)

    res_h2 = diebold_mariano_test(d, horizon=2, alpha=alpha)
    expected_se_h2 = math.sqrt(0.22)
    expected_t_h2 = 1.6 / expected_se_h2
    assert res_h2.effect == pytest.approx(1.6, abs=1e-12)
    assert res_h2.statistic == pytest.approx(expected_t_h2, abs=1e-12)
    assert res_h2.p_value == pytest.approx(float(stats.t.sf(expected_t_h2, df=4)), abs=1e-12)
    assert res_h2.ci_low == pytest.approx(1.6 - t_crit * expected_se_h2, abs=1e-12)
    assert res_h2.ci_high == pytest.approx(1.6 + t_crit * expected_se_h2, abs=1e-12)


def test_hac_t_test_matches_statsmodels_ols_hac() -> None:
    """HAC t-test matches statsmodels OLS constant-only HAC with automatic lag rule."""
    rng = np.random.default_rng(2026)
    excess = rng.normal(0.002, 0.01, size=150)
    alpha = 0.05
    expected_lag = math.floor(4.0 * (150.0 / 100.0) ** (2.0 / 9.0))
    assert hac_default_lag(150) == expected_lag

    res = hac_t_test(excess, alpha=alpha)
    ols_res = sm.OLS(excess, np.ones((len(excess), 1))).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": expected_lag, "kernel": "bartlett", "use_correction": True},
        use_t=True,
    )
    sm_t = float(ols_res.tvalues[0])
    sm_ci = ols_res.conf_int(alpha=alpha)[0]

    assert res.statistic == pytest.approx(sm_t, rel=1e-12, abs=1e-12)
    assert res.p_value == pytest.approx(float(stats.t.sf(sm_t, df=149)), rel=1e-12, abs=1e-12)
    assert res.ci_low == pytest.approx(float(sm_ci[0]), rel=1e-12, abs=1e-12)
    assert res.ci_high == pytest.approx(float(sm_ci[1]), rel=1e-12, abs=1e-12)


def test_holm_and_bh_match_statsmodels_multipletests() -> None:
    """Holm-Bonferroni and Benjamini-Hochberg adjusted p-values match statsmodels."""
    pvals = [0.004, 0.04, 0.015, 0.25, 0.04]
    holm_res = holm_bonferroni(pvals)
    bh_res = benjamini_hochberg(pvals)

    _, sm_holm, _, _ = multipletests(pvals, method="holm")
    _, sm_bh, _, _ = multipletests(pvals, method="fdr_bh")

    np.testing.assert_allclose(holm_res, sm_holm, atol=1e-12)
    np.testing.assert_allclose(bh_res, sm_bh, atol=1e-12)


def test_compute_loss_differential_metrics_and_validation() -> None:
    """Loss differential functions obey positive-means-model-better and domain guards."""
    y = np.array([1.0, 2.0, 4.0], dtype=np.float64)
    m_pred = np.array([1.1, 2.1, 4.1], dtype=np.float64)
    b_pred = np.array([1.5, 2.5, 4.5], dtype=np.float64)

    se_diff = compute_loss_differential(PrimaryMetric.SQUARED_ERROR, y, m_pred, b_pred)
    np.testing.assert_allclose(se_diff, np.array([0.24, 0.24, 0.24]))

    ae_diff = compute_loss_differential(PrimaryMetric.ABSOLUTE_ERROR, y, m_pred, b_pred)
    np.testing.assert_allclose(ae_diff, np.array([0.4, 0.4, 0.4]))

    ql_diff = compute_loss_differential(PrimaryMetric.QLIKE, y, m_pred, b_pred)
    expected_ql = (y / b_pred - np.log(y / b_pred) - 1.0) - (y / m_pred - np.log(y / m_pred) - 1.0)
    np.testing.assert_allclose(ql_diff, expected_ql)

    with pytest.raises(ValueError, match="strictly positive"):
        compute_loss_differential(
            PrimaryMetric.QLIKE,
            np.array([0.0, 1.0]),
            np.array([1.0, 1.0]),
            np.array([1.0, 1.0]),
        )

    with pytest.raises(ValueError, match="between 0 and 1"):
        exact_binomial_test(5, 10, baseline_rate=1.0, alpha=0.05)

    with pytest.raises(ValueError, match="p-values must lie in"):
        holm_bonferroni([0.1, 1.2])

    with pytest.raises(ValueError, match="non-empty 1D sequence"):
        benjamini_hochberg([])


def test_tests_stat_edge_cases_and_validation_branches() -> None:
    """Edge cases: constant series, negative Bartlett fallback, and input validation."""
    with pytest.raises(ValueError, match="alpha must lie strictly between"):
        exact_binomial_test(5, 10, 0.5, alpha=0.5)

    with pytest.raises(ValueError, match="n must be at least 2"):
        hac_default_lag(1)

    with pytest.raises(ValueError, match="at least 2 observations"):
        newey_west_lrv(np.array([1.0]), max_lags=0)

    with pytest.raises(ValueError, match="max_lags must be non-negative"):
        newey_west_lrv(np.array([1.0, 2.0]), max_lags=-1)

    # Strongly alternating series with large lag forces raw Bartlett sum negative,
    # triggering the positive gamma_0 floor fallback.
    alt = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float64)
    assert newey_west_lrv(alt, max_lags=4, use_correction=False) > 0.0

    with pytest.raises(ValueError, match="n must be at least 1"):
        exact_binomial_test(0, 0, 0.5, alpha=0.05)

    with pytest.raises(ValueError, match="successes must lie in"):
        exact_binomial_test(11, 10, 0.5, alpha=0.05)

    with pytest.raises(ValueError, match="equal shape"):
        mcnemar_exact_test(np.array([True, False]), np.array([True]), alpha=0.05)

    with pytest.raises(ValueError, match="horizon must be at least 1"):
        diebold_mariano_test(np.array([0.1, 0.2]), horizon=0, alpha=0.05)

    with pytest.raises(ValueError, match="at least 2 observations"):
        diebold_mariano_test(np.array([0.1]), horizon=1, alpha=0.05)

    with pytest.raises(ValueError, match="too small for HLN"):
        diebold_mariano_test(np.array([0.1, 0.2, 0.3]), horizon=3, alpha=0.05)

    # Constant positive and zero series handle zero standard error without NaN.
    dm_const_pos = diebold_mariano_test(np.array([0.5, 0.5, 0.5, 0.5]), horizon=1, alpha=0.05)
    assert dm_const_pos.p_value == 0.0
    assert dm_const_pos.ci_low == 0.5

    dm_const_zero = diebold_mariano_test(np.array([0.0, 0.0, 0.0, 0.0]), horizon=1, alpha=0.05)
    assert dm_const_zero.p_value == 1.0

    with pytest.raises(ValueError, match="at least 2 observations"):
        hac_t_test(np.array([0.01]), alpha=0.05)

    hac_const_pos = hac_t_test(np.array([0.02, 0.02, 0.02]), alpha=0.05)
    assert hac_const_pos.p_value == 0.0

    hac_const_zero = hac_t_test(np.array([0.0, 0.0, 0.0]), alpha=0.05)
    assert hac_const_zero.p_value == 1.0

    with pytest.raises(ValueError, match="matching shape"):
        compute_loss_differential(
            PrimaryMetric.SQUARED_ERROR,
            np.array([1.0, 2.0]),
            np.array([1.0]),
            np.array([1.0, 2.0]),
        )

    with pytest.raises(ValueError, match="applies only to loss metrics"):
        compute_loss_differential(
            PrimaryMetric.ACCURACY,
            np.array([1.0, 0.0]),
            np.array([1.0, 0.0]),
            np.array([1.0, 0.0]),
        )
