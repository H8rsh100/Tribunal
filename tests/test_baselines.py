"""Tests for tribunal.baselines: registry, domain rules, and no-leakage fitting."""

from __future__ import annotations

import numpy as np
import pytest

from tribunal.baselines import (
    BASELINE_REGISTRY,
    BaselineContext,
    apply_proportional_costs,
    compute_baseline_predictions,
    get_baseline,
)
from tribunal.spec import BaselineName, CostModelType, CostSpec, PrimaryMetric


def test_registry_contains_all_declared_baselines() -> None:
    """Every BaselineName enum value is registered and retrievable."""
    for name in BaselineName:
        fn = get_baseline(name)
        assert callable(fn)
        assert name in BASELINE_REGISTRY


def test_accuracy_baselines_majority_and_persistence() -> None:
    """majority_class tie-breaks deterministically and persistence uses causal lag."""
    # Training window has tie (two 0s, two 1s) -> deterministic smallest label 0.
    y = np.array([0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0], dtype=np.float64)
    ctx = BaselineContext(
        target=y,
        train_indices=(0, 1, 2, 3),
        test_indices=(4, 5, 6),
        horizon=1,
    )
    maj = compute_baseline_predictions(BaselineName.MAJORITY_CLASS, PrimaryMetric.ACCURACY, ctx)
    np.testing.assert_array_equal(maj, np.array([0.0, 0.0, 0.0]))

    # Clear majority of 1s.
    y_clear = np.array([1.0, 1.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float64)
    ctx_clear = BaselineContext(
        target=y_clear,
        train_indices=(0, 1, 2, 3),
        test_indices=(4, 5),
        horizon=1,
    )
    maj_clear = compute_baseline_predictions(
        BaselineName.MAJORITY_CLASS, PrimaryMetric.ACCURACY, ctx_clear
    )
    np.testing.assert_array_equal(maj_clear, np.array([1.0, 1.0]))

    # Persistence with horizon=1 uses y[t-1].
    pers = compute_baseline_predictions(BaselineName.PERSISTENCE, PrimaryMetric.ACCURACY, ctx)
    np.testing.assert_array_equal(pers, np.array([1.0, 1.0, 0.0]))

    # Persistence with horizon=2 uses causal y[t-2].
    ctx_h2 = BaselineContext(
        target=y,
        train_indices=(0, 1),
        test_indices=(4, 5, 6),
        horizon=2,
    )
    pers_h2 = compute_baseline_predictions(BaselineName.PERSISTENCE, PrimaryMetric.ACCURACY, ctx_h2)
    np.testing.assert_array_equal(pers_h2, np.array([0.0, 1.0, 1.0]))


def test_forecast_baselines_zero_random_walk_and_historical_mean() -> None:
    """zero_forecast, random_walk, and historical_mean obey training-only bounds."""
    y = np.array([1.0, 2.0, 3.0, 100.0, 200.0], dtype=np.float64)
    ctx = BaselineContext(
        target=y,
        train_indices=(0, 1, 2),
        test_indices=(3, 4),
        horizon=1,
    )
    zeros = compute_baseline_predictions(
        BaselineName.ZERO_FORECAST, PrimaryMetric.SQUARED_ERROR, ctx
    )
    np.testing.assert_array_equal(zeros, np.array([0.0, 0.0]))

    rw = compute_baseline_predictions(BaselineName.RANDOM_WALK, PrimaryMetric.ABSOLUTE_ERROR, ctx)
    np.testing.assert_array_equal(rw, np.array([3.0, 100.0]))

    hmean = compute_baseline_predictions(
        BaselineName.HISTORICAL_MEAN, PrimaryMetric.SQUARED_ERROR, ctx
    )
    np.testing.assert_allclose(hmean, np.array([2.0, 2.0]))


def test_qlike_baselines_historical_mean_and_garch11() -> None:
    """QLIKE baselines produce strictly positive variance forecasts from training data only."""
    rng = np.random.default_rng(123)
    returns = rng.normal(0.0, 0.015, size=260)
    realized_var = np.square(returns) + 1e-6

    ctx = BaselineContext(
        target=realized_var,
        train_indices=tuple(range(200)),
        test_indices=(202, 203, 204, 205),
        horizon=1,
        returns=returns,
    )
    hmean = compute_baseline_predictions(BaselineName.HISTORICAL_MEAN, PrimaryMetric.QLIKE, ctx)
    assert hmean.shape == (4,)
    assert np.all(hmean > 0.0)
    np.testing.assert_allclose(hmean, np.full(4, float(np.mean(realized_var[:200]))))

    garch_preds = compute_baseline_predictions(BaselineName.GARCH11, PrimaryMetric.QLIKE, ctx)
    assert garch_preds.shape == (4,)
    assert np.all(np.isfinite(garch_preds))
    assert np.all(garch_preds > 0.0)

    # Corrupting test-window returns must not alter GARCH(1,1) training fit or forecasts.
    corrupted_returns = returns.copy()
    corrupted_returns[202:] = 10.0
    ctx_corrupted = BaselineContext(
        target=realized_var,
        train_indices=tuple(range(200)),
        test_indices=(202, 203, 204, 205),
        horizon=1,
        returns=corrupted_returns,
    )
    garch_corrupted = compute_baseline_predictions(
        BaselineName.GARCH11, PrimaryMetric.QLIKE, ctx_corrupted
    )
    np.testing.assert_allclose(garch_preds, garch_corrupted)


def test_return_baselines_buy_and_hold_and_flat_with_costs() -> None:
    """buy_and_hold charges entry cost only once; flat produces zero net returns."""
    returns = np.array([0.01, 0.02, -0.01, 0.03, 0.01], dtype=np.float64)
    ctx = BaselineContext(
        target=returns,
        train_indices=(0, 1),
        test_indices=(2, 3, 4),
        horizon=1,
        cost_model=CostSpec(model=CostModelType.PROPORTIONAL_BPS, bps=10.0),
    )
    bah = compute_baseline_predictions(
        BaselineName.BUY_AND_HOLD, PrimaryMetric.MEAN_EXCESS_RETURN_NET, ctx
    )
    # Entry cost = 10 bps = 0.001 on first test observation only; zero turnover thereafter.
    np.testing.assert_allclose(bah, np.array([-0.01 - 0.001, 0.03, 0.01]))

    flat = compute_baseline_predictions(
        BaselineName.FLAT, PrimaryMetric.MEAN_EXCESS_RETURN_NET, ctx
    )
    np.testing.assert_array_equal(flat, np.array([0.0, 0.0, 0.0]))

    # apply_proportional_costs with CostModelType.NONE has zero cost.
    no_cost = apply_proportional_costs(
        np.array([1.0, -1.0]),
        np.array([0.02, 0.01]),
        CostSpec(model=CostModelType.NONE),
    )
    np.testing.assert_allclose(no_cost, np.array([0.02, -0.01]))


def test_baseline_validation_and_error_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    """Disallowed metric/baseline pairs and invalid inputs raise ValueError."""
    y = np.array([0.01, 0.02, 0.03, 0.04], dtype=np.float64)
    ctx = BaselineContext(target=y, train_indices=(0, 1), test_indices=(2, 3), horizon=1)

    with pytest.raises(ValueError, match="not valid for primary_metric"):
        compute_baseline_predictions(BaselineName.ZERO_FORECAST, PrimaryMetric.QLIKE, ctx)

    with pytest.raises(ValueError, match="requires returns"):
        compute_baseline_predictions(BaselineName.GARCH11, PrimaryMetric.QLIKE, ctx)

    bad_var = np.array([0.0, 0.02, 0.03, 0.04], dtype=np.float64)
    bad_ctx = BaselineContext(target=bad_var, train_indices=(0, 1), test_indices=(2, 3), horizon=1)
    with pytest.raises(ValueError, match="strictly positive"):
        compute_baseline_predictions(BaselineName.HISTORICAL_MEAN, PrimaryMetric.QLIKE, bad_ctx)

    with pytest.raises(ValueError, match="train_indices and test_indices must be non-empty"):
        BaselineContext(target=y, train_indices=(), test_indices=(1,))

    with pytest.raises(ValueError, match="horizon must be at least 1"):
        BaselineContext(target=y, train_indices=(0,), test_indices=(1,), horizon=0)

    with pytest.raises(ValueError, match="1-dimensional array"):
        BaselineContext(target=np.zeros((2, 2)), train_indices=(0,), test_indices=(1,))

    with pytest.raises(ValueError, match="match target shape"):
        BaselineContext(
            target=y,
            train_indices=(0, 1),
            test_indices=(2, 3),
            returns=np.zeros(2),
        )

    with pytest.raises(ValueError, match="identical shapes"):
        apply_proportional_costs(
            np.ones(2),
            np.ones(3),
            CostSpec(model=CostModelType.NONE),
        )

    short_ctx = BaselineContext(
        target=np.full(8, 0.01),
        train_indices=(0, 1, 2, 3, 4),
        test_indices=(5, 6),
        returns=np.full(8, 0.01),
    )
    with pytest.raises(ValueError, match="at least 10 training observations"):
        compute_baseline_predictions(BaselineName.GARCH11, PrimaryMetric.QLIKE, short_ctx)

    # Test QLIKE negative forecast guard cleanly via monkeypatched public registry entry.
    def _bad_var_fn(context: BaselineContext) -> np.ndarray:
        return np.zeros(len(context.test_indices), dtype=np.float64)

    monkeypatch.setitem(BASELINE_REGISTRY, BaselineName.HISTORICAL_MEAN, _bad_var_fn)
    pos_ctx = BaselineContext(
        target=np.full(6, 0.02),
        train_indices=(0, 1, 2),
        test_indices=(3, 4),
    )
    with pytest.raises(ValueError, match="forecast variance must be strictly positive"):
        compute_baseline_predictions(BaselineName.HISTORICAL_MEAN, PrimaryMetric.QLIKE, pos_ctx)

    # Test test_vals <= 0 guard in QLIKE.
    bad_test_ctx = BaselineContext(
        target=np.array([0.02, 0.02, 0.02, 0.0]),
        train_indices=(0, 1, 2),
        test_indices=(3,),
    )
    with pytest.raises(ValueError, match="realized variance proxy must be strictly positive"):
        compute_baseline_predictions(
            BaselineName.HISTORICAL_MEAN, PrimaryMetric.QLIKE, bad_test_ctx
        )
