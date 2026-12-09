"""Registered evaluation baselines for Phase 1 metrics."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from arch import arch_model
from numpy.typing import NDArray

from tribunal.spec import ALLOWED_BASELINES, BaselineName, CostModelType, CostSpec, PrimaryMetric

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class BaselineContext:
    """Inputs supplied to a registered baseline for a single walk-forward fold."""

    target: FloatArray
    train_indices: tuple[int, ...]
    test_indices: tuple[int, ...]
    horizon: int = 1
    returns: FloatArray | None = None
    cost_model: CostSpec = field(default_factory=lambda: CostSpec(model=CostModelType.NONE))

    def __post_init__(self) -> None:
        if not self.train_indices or not self.test_indices:
            msg = "train_indices and test_indices must be non-empty."
            raise ValueError(msg)
        if self.horizon < 1:
            msg = "horizon must be at least 1."
            raise ValueError(msg)
        if self.target.ndim != 1:
            msg = "target must be a 1-dimensional array."
            raise ValueError(msg)
        if self.returns is not None and (
            self.returns.ndim != 1 or self.returns.shape != self.target.shape
        ):
            msg = "returns must be 1-dimensional and match target shape."
            raise ValueError(msg)


BaselineFunction = Callable[[BaselineContext], FloatArray]


def apply_proportional_costs(
    positions: FloatArray,
    asset_returns: FloatArray,
    cost_model: CostSpec,
    *,
    initial_position: float = 0.0,
) -> FloatArray:
    """Apply proportional basis-point transaction costs to position changes."""
    if positions.shape != asset_returns.shape:
        msg = "positions and asset_returns must have identical shapes."
        raise ValueError(msg)
    gross = positions * asset_returns
    if cost_model.model == CostModelType.NONE or positions.size == 0:
        return np.asarray(gross, dtype=np.float64)
    bps = 0.0 if cost_model.bps is None else cost_model.bps
    prev_positions = np.empty_like(positions, dtype=np.float64)
    prev_positions[0] = initial_position
    prev_positions[1:] = positions[:-1]
    turnover = np.abs(positions - prev_positions)
    costs = turnover * (bps * 1e-4)
    return np.asarray(gross - costs, dtype=np.float64)


def _causal_lag_values(context: BaselineContext) -> FloatArray:
    fallback = float(context.target[context.train_indices[-1]])
    values = [
        float(context.target[idx - context.horizon]) if idx - context.horizon >= 0 else fallback
        for idx in context.test_indices
    ]
    return np.asarray(values, dtype=np.float64)


def _majority_class(context: BaselineContext) -> FloatArray:
    train_vals = context.target[list(context.train_indices)]
    unique_vals, counts = np.unique(train_vals, return_counts=True)
    max_count = int(np.max(counts))
    # np.unique returns sorted values, so picking the first max selects the smallest label on ties.
    winner = float(unique_vals[int(np.argmax(counts == max_count))])
    return np.full(len(context.test_indices), winner, dtype=np.float64)


def _persistence(context: BaselineContext) -> FloatArray:
    return _causal_lag_values(context)


def _zero_forecast(context: BaselineContext) -> FloatArray:
    return np.zeros(len(context.test_indices), dtype=np.float64)


def _random_walk(context: BaselineContext) -> FloatArray:
    return _causal_lag_values(context)


def _historical_mean(context: BaselineContext) -> FloatArray:
    train_vals = context.target[list(context.train_indices)]
    mean_val = float(np.mean(train_vals))
    return np.full(len(context.test_indices), mean_val, dtype=np.float64)


def _garch11(context: BaselineContext) -> FloatArray:
    if context.returns is None:
        msg = "garch11 baseline requires returns in BaselineContext."
        raise ValueError(msg)
    train_returns = np.asarray(context.returns[list(context.train_indices)], dtype=np.float64)
    if train_returns.size < 10:
        msg = "garch11 baseline requires at least 10 training observations."
        raise ValueError(msg)

    model = arch_model(
        train_returns,
        mean="constant",
        vol="garch",
        p=1,
        q=1,
        dist="normal",
        rescale=True,
    )
    fitted = model.fit(disp="off", show_warning=False)

    last_train_idx = context.train_indices[-1]
    step_offsets = [max(1, idx - last_train_idx) for idx in context.test_indices]
    max_step = max(step_offsets)
    forecast_res = fitted.forecast(horizon=max_step, reindex=False)
    scale = float(fitted.scale)
    raw_var = np.asarray(forecast_res.variance.iloc[-1].to_numpy(), dtype=np.float64)
    unscaled_var = raw_var / (scale * scale)

    preds = np.asarray([unscaled_var[step - 1] for step in step_offsets], dtype=np.float64)
    if not np.all(np.isfinite(preds)) or np.any(preds <= 0.0):
        msg = "garch11 produced non-positive or non-finite variance forecasts."
        raise ValueError(msg)
    return preds


def _buy_and_hold(context: BaselineContext) -> FloatArray:
    positions = np.ones(len(context.test_indices), dtype=np.float64)
    asset_returns = context.target[list(context.test_indices)]
    return apply_proportional_costs(
        positions,
        asset_returns,
        context.cost_model,
        initial_position=0.0,
    )


def _flat(context: BaselineContext) -> FloatArray:
    return np.zeros(len(context.test_indices), dtype=np.float64)


BASELINE_REGISTRY: dict[BaselineName, BaselineFunction] = {
    BaselineName.MAJORITY_CLASS: _majority_class,
    BaselineName.PERSISTENCE: _persistence,
    BaselineName.ZERO_FORECAST: _zero_forecast,
    BaselineName.RANDOM_WALK: _random_walk,
    BaselineName.HISTORICAL_MEAN: _historical_mean,
    BaselineName.GARCH11: _garch11,
    BaselineName.BUY_AND_HOLD: _buy_and_hold,
    BaselineName.FLAT: _flat,
}


def get_baseline(name: BaselineName) -> BaselineFunction:
    """Return the registered callable implementing ``name``."""
    return BASELINE_REGISTRY[name]


def compute_baseline_predictions(
    name: BaselineName,
    metric: PrimaryMetric,
    context: BaselineContext,
) -> FloatArray:
    """Validate metric/baseline compatibility and compute baseline predictions or net returns."""
    if name not in ALLOWED_BASELINES[metric]:
        msg = f"Baseline {name.value!r} is not valid for primary_metric {metric.value!r}."
        raise ValueError(msg)

    if metric == PrimaryMetric.QLIKE:
        train_vals = context.target[list(context.train_indices)]
        test_vals = context.target[list(context.test_indices)]
        if np.any(train_vals <= 0.0) or np.any(test_vals <= 0.0):
            msg = "QLIKE realized variance proxy must be strictly positive."
            raise ValueError(msg)

    preds = BASELINE_REGISTRY[name](context)
    if metric == PrimaryMetric.QLIKE and np.any(preds <= 0.0):
        msg = "QLIKE baseline forecast variance must be strictly positive."
        raise ValueError(msg)
    return preds
