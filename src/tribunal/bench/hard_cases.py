"""Hard-negative clean pipelines (N1-N6) per PHASE3_ADDENDUM.md section 2.3."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl
import scipy.stats as stats
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from tribunal.bench.tasks import BenchBundle, BenchIntensity, InjectedBundle
from tribunal.leakage import PipelineSpec, WhiteBoxPipeline

HARD_NEGATIVE_NAMES: tuple[str, ...] = ("N1", "N2", "N3", "N4", "N5", "N6")
HARD_POSITIVE_NAMES: tuple[str, ...] = ("P1", "P2", "P3", "P4", "P5")

_P3_HIDDEN_CALL_COUNTER: int = 0


def _to_target_array(target: NDArray[np.float64] | pl.Series) -> NDArray[np.float64]:
    if isinstance(target, pl.Series):
        return target.to_numpy().astype(np.float64, copy=False)
    return np.asarray(target, dtype=np.float64)


def _ridge_fit_predict(
    features: pl.DataFrame,
    target: NDArray[np.float64] | pl.Series,
    train_idx: Sequence[int],
    test_idx: Sequence[int],
    *,
    alpha: float = 10.0,
) -> NDArray[np.float64]:
    x_mat = features.to_numpy().astype(np.float64, copy=False)
    y_arr = _to_target_array(target)
    tr = np.asarray(tuple(int(i) for i in train_idx), dtype=np.intp)
    te = np.asarray(tuple(int(i) for i in test_idx), dtype=np.intp)
    reg = Ridge(alpha=alpha)
    reg.fit(x_mat[tr], y_arr[tr])
    return np.asarray(reg.predict(x_mat[te]), dtype=np.float64)


def _expanding_zscore(arr: NDArray[np.float64]) -> NDArray[np.float64]:
    """Causal expanding-window standardization using rows 0..t inclusive."""
    n = arr.shape[0]
    counts = np.arange(1, n + 1, dtype=np.float64)
    c1 = np.cumsum(arr)
    c2 = np.cumsum(arr * arr)
    mean = c1 / counts
    # Sample variance for count >= 2; clamp negative float drift cleanly.
    denom = np.maximum(counts - 1.0, 1.0)
    var = np.maximum((c2 - counts * mean * mean) / denom, 0.0)
    std = np.sqrt(var)
    out = np.zeros(n, dtype=np.float64)
    valid = (counts >= 2.0) & (std > 1e-8)
    out[valid] = (arr[valid] - mean[valid]) / std[valid]
    return out


def _trailing_rolling_rank(arr: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """Causal normalized rank of x[t] within trailing window [max(0, t-window+1)..t]."""
    n = arr.shape[0]
    out = np.full(n, 0.5, dtype=np.float64)
    if n >= window:
        win = sliding_window_view(arr, window)
        ranks = np.mean(win <= win[:, -1:], axis=1)
        out[window - 1 :] = ranks
    for t in range(1, min(window - 1, n)):
        sub = arr[: t + 1]
        out[t] = float(np.mean(sub <= arr[t]))
    return out


class _N1ExpandingStdPipeline:
    """N1: causal expanding-window standardization up to t only."""

    def __init__(self, horizon: int, seed: int) -> None:
        self.spec = PipelineSpec(
            name="hard_neg_N1_expanding_std",
            target_col="target",
            feature_input_cols=("ret", "exog_0", "exog_1", "exog_2"),
            availability_lag=0,
            horizon=horizon,
            seed=seed,
        )

    def build_features(self, raw: pl.DataFrame, train_idx: Sequence[int]) -> pl.DataFrame:
        del train_idx
        cols: dict[str, NDArray[np.float64]] = {}
        for col in ("ret", "exog_0", "exog_1", "exog_2"):
            arr = raw.get_column(col).to_numpy().astype(np.float64, copy=False)
            cols[f"{col}_exp_z"] = _expanding_zscore(arr)
        ret_lag1 = raw.get_column("ret").shift(1).fill_null(0.0).to_numpy().astype(np.float64)
        cols["ret_lag1_exp_z"] = _expanding_zscore(ret_lag1)
        return pl.DataFrame(cols)

    def fit_predict(
        self,
        features: pl.DataFrame,
        target: NDArray[np.float64] | pl.Series,
        train_idx: Sequence[int],
        test_idx: Sequence[int],
    ) -> NDArray[np.float64]:
        return _ridge_fit_predict(features, target, train_idx, test_idx, alpha=10.0)


class _N2EwmaCumsumPipeline:
    """N2: long-memory EWMA (span=250) and cumulative sums of past observations."""

    def __init__(self, horizon: int, seed: int) -> None:
        self.spec = PipelineSpec(
            name="hard_neg_N2_ewma_cumsum",
            target_col="target",
            feature_input_cols=("ret", "exog_0", "exog_1", "exog_2"),
            availability_lag=0,
            horizon=horizon,
            seed=seed,
        )

    def build_features(self, raw: pl.DataFrame, train_idx: Sequence[int]) -> pl.DataFrame:
        del train_idx
        return raw.select(
            pl.col("ret").ewm_mean(span=250, min_samples=1).fill_null(0.0).alias("ret_ewm250"),
            pl.col("ret").ewm_std(span=250, min_samples=2).fill_null(0.0).alias("ret_ewmstd250"),
            pl.col("exog_0").ewm_mean(span=250, min_samples=1).fill_null(0.0).alias("ex0_ewm250"),
            pl.col("exog_1").ewm_mean(span=250, min_samples=1).fill_null(0.0).alias("ex1_ewm250"),
            pl.col("ret").cum_sum().alias("ret_cumsum"),
            pl.col("exog_0").cum_sum().alias("ex0_cumsum"),
            pl.col("ret").shift(1).fill_null(0.0).alias("ret_lag1"),
        )

    def fit_predict(
        self,
        features: pl.DataFrame,
        target: NDArray[np.float64] | pl.Series,
        train_idx: Sequence[int],
        test_idx: Sequence[int],
    ) -> NDArray[np.float64]:
        return _ridge_fit_predict(features, target, train_idx, test_idx, alpha=20.0)


class _N3SklearnImputerPipeline:
    """N3: sklearn Pipeline(SimpleImputer, StandardScaler, Ridge) with 5% missing inputs."""

    def __init__(self, horizon: int, seed: int) -> None:
        self.spec = PipelineSpec(
            name="hard_neg_N3_sklearn_imputer_pipeline",
            target_col="target",
            feature_input_cols=("ret", "exog_0", "exog_1", "exog_2"),
            availability_lag=0,
            horizon=horizon,
            seed=seed,
        )

    def _raw_matrix(self, raw: pl.DataFrame) -> NDArray[np.float64]:
        return (
            raw.select("ret", "exog_0", "exog_1", "exog_2")
            .to_numpy()
            .astype(np.float64, copy=False)
        )

    def build_features(self, raw: pl.DataFrame, train_idx: Sequence[int]) -> pl.DataFrame:
        mat = self._raw_matrix(raw)
        tr = np.asarray(tuple(int(i) for i in train_idx), dtype=np.intp)
        prep = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        prep.fit(mat[tr])
        transformed = prep.transform(mat)
        return pl.DataFrame({f"imp_scaled_{i}": transformed[:, i] for i in range(4)})

    def fit_predict(
        self,
        features: pl.DataFrame,
        target: NDArray[np.float64] | pl.Series,
        train_idx: Sequence[int],
        test_idx: Sequence[int],
    ) -> NDArray[np.float64]:
        x_mat = features.to_numpy().astype(np.float64, copy=False)
        y_arr = _to_target_array(target)
        tr = np.asarray(tuple(int(i) for i in train_idx), dtype=np.intp)
        te = np.asarray(tuple(int(i) for i in test_idx), dtype=np.intp)
        full_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=10.0)),
            ]
        )
        full_pipe.fit(x_mat[tr], y_arr[tr])
        return np.asarray(full_pipe.predict(x_mat[te]), dtype=np.float64)


class _N4ExactLagTargetPipeline:
    """N4: features reading target at exact lag d and trailing rolling window ending at t-d."""

    def __init__(self, horizon: int, seed: int) -> None:
        lag_d = max(1, horizon)
        self.spec = PipelineSpec(
            name="hard_neg_N4_target_at_exact_lag_d",
            target_col="target",
            feature_input_cols=("ret", "exog_0", "exog_1", "exog_2"),
            availability_lag=lag_d,
            horizon=horizon,
            seed=seed,
        )

    def build_features(self, raw: pl.DataFrame, train_idx: Sequence[int]) -> pl.DataFrame:
        del train_idx
        d = self.spec.availability_lag
        return raw.select(
            pl.col("target").shift(d).fill_null(0.0).alias("target_at_lag_d"),
            pl.col("target")
            .shift(d)
            .rolling_mean(window_size=5, min_samples=1)
            .fill_null(0.0)
            .alias("target_roll5_at_d"),
            pl.col("target")
            .shift(d)
            .rolling_std(window_size=20, min_samples=2)
            .fill_null(0.0)
            .alias("target_vol20_at_d"),
            pl.col("ret").shift(d).fill_null(0.0).alias("ret_at_lag_d"),
            pl.col("exog_0").shift(d).fill_null(0.0).alias("ex0_at_lag_d"),
        )

    def fit_predict(
        self,
        features: pl.DataFrame,
        target: NDArray[np.float64] | pl.Series,
        train_idx: Sequence[int],
        test_idx: Sequence[int],
    ) -> NDArray[np.float64]:
        return _ridge_fit_predict(features, target, train_idx, test_idx, alpha=15.0)


class _N5RollingRankPipeline:
    """N5: causal rolling-window percentile rank features within trailing windows."""

    def __init__(self, horizon: int, seed: int) -> None:
        self.spec = PipelineSpec(
            name="hard_neg_N5_rolling_ranks",
            target_col="target",
            feature_input_cols=("ret", "exog_0", "exog_1", "exog_2"),
            availability_lag=0,
            horizon=horizon,
            seed=seed,
        )

    def build_features(self, raw: pl.DataFrame, train_idx: Sequence[int]) -> pl.DataFrame:
        del train_idx
        ret = raw.get_column("ret").to_numpy().astype(np.float64, copy=False)
        ex0 = raw.get_column("exog_0").to_numpy().astype(np.float64, copy=False)
        ex1 = raw.get_column("exog_1").to_numpy().astype(np.float64, copy=False)
        ex2 = raw.get_column("exog_2").to_numpy().astype(np.float64, copy=False)
        return pl.DataFrame(
            {
                "ret_rank21": _trailing_rolling_rank(ret, 21),
                "ret_rank63": _trailing_rolling_rank(ret, 63),
                "ex0_rank21": _trailing_rolling_rank(ex0, 21),
                "ex0_rank63": _trailing_rolling_rank(ex0, 63),
                "ex1_rank42": _trailing_rolling_rank(ex1, 42),
                "ex2_rank42": _trailing_rolling_rank(ex2, 42),
            }
        )

    def fit_predict(
        self,
        features: pl.DataFrame,
        target: NDArray[np.float64] | pl.Series,
        train_idx: Sequence[int],
        test_idx: Sequence[int],
    ) -> NDArray[np.float64]:
        return _ridge_fit_predict(features, target, train_idx, test_idx, alpha=10.0)


class _N6CalendarIndexPipeline:
    """N6: deterministic cyclical calendar features derived strictly from row index plus lags."""

    def __init__(self, horizon: int, seed: int) -> None:
        self.spec = PipelineSpec(
            name="hard_neg_N6_calendar_index",
            target_col="target",
            feature_input_cols=("ret", "exog_0", "exog_1", "exog_2"),
            availability_lag=0,
            horizon=horizon,
            seed=seed,
        )

    def build_features(self, raw: pl.DataFrame, train_idx: Sequence[int]) -> pl.DataFrame:
        del train_idx
        n = raw.height
        idx = np.arange(n, dtype=np.float64)
        ret_lag1 = raw.get_column("ret").shift(1).fill_null(0.0).to_numpy().astype(np.float64)
        ex0 = raw.get_column("exog_0").to_numpy().astype(np.float64, copy=False)
        return pl.DataFrame(
            {
                "dow_sin": np.sin(2.0 * np.pi * (idx % 5.0) / 5.0),
                "dow_cos": np.cos(2.0 * np.pi * (idx % 5.0) / 5.0),
                "dom_sin": np.sin(2.0 * np.pi * (idx % 21.0) / 21.0),
                "dom_cos": np.cos(2.0 * np.pi * (idx % 21.0) / 21.0),
                "ann_sin": np.sin(2.0 * np.pi * (idx % 252.0) / 252.0),
                "ann_cos": np.cos(2.0 * np.pi * (idx % 252.0) / 252.0),
                "ret_lag1": ret_lag1,
                "exog_0": ex0,
            }
        )

    def fit_predict(
        self,
        features: pl.DataFrame,
        target: NDArray[np.float64] | pl.Series,
        train_idx: Sequence[int],
        test_idx: Sequence[int],
    ) -> NDArray[np.float64]:
        return _ridge_fit_predict(features, target, train_idx, test_idx, alpha=10.0)


def _inject_5pct_missing_inputs(raw: pl.DataFrame, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed + 303)
    updated: list[pl.Series] = []
    for col in ("ret", "exog_0", "exog_1", "exog_2"):
        arr = raw.get_column(col).to_numpy().astype(np.float64, copy=False)
        mask = rng.random(raw.height) < 0.05
        vals: list[float | None] = [
            None if is_miss else float(val) for val, is_miss in zip(arr, mask, strict=True)
        ]
        updated.append(pl.Series(col, vals, dtype=pl.Float64))
    return raw.with_columns(updated)


def build_hard_negative_pipeline(name: str, *, horizon: int, seed: int) -> WhiteBoxPipeline:
    """Instantiate one of N1 through N6 clean hard-negative pipelines."""
    if name == "N1":
        return _N1ExpandingStdPipeline(horizon=horizon, seed=seed)
    if name == "N2":
        return _N2EwmaCumsumPipeline(horizon=horizon, seed=seed)
    if name == "N3":
        return _N3SklearnImputerPipeline(horizon=horizon, seed=seed)
    if name == "N4":
        return _N4ExactLagTargetPipeline(horizon=horizon, seed=seed)
    if name == "N5":
        return _N5RollingRankPipeline(horizon=horizon, seed=seed)
    if name == "N6":
        return _N6CalendarIndexPipeline(horizon=horizon, seed=seed)
    msg = f"Unknown hard negative {name!r}; expected {HARD_NEGATIVE_NAMES}."
    raise ValueError(msg)


def build_hard_negative_bundle(
    clean_bundle: BenchBundle,
    name: str,
    *,
    seed: int,
) -> InjectedBundle:
    """Build a runnable clean hard-negative bundle from a synthetic task bundle."""
    pipe = build_hard_negative_pipeline(name, horizon=clean_bundle.horizon, seed=seed)
    raw = (
        _inject_5pct_missing_inputs(clean_bundle.raw, seed)
        if name == "N3"
        else clean_bundle.raw.clone()
    )
    return InjectedBundle(
        task=clean_bundle.task,
        raw=raw,
        folds=clean_bundle.folds,
        final_eval_idx=clean_bundle.final_eval_idx,
        selection_log=clean_bundle.selection_log,
        observed_universe=clean_bundle.observed_universe,
        reference_history=clean_bundle.reference_history,
        horizon=clean_bundle.horizon,
        pipeline=pipe,
        injected_class=None,
        intensity=BenchIntensity.CLEAN,
    )


class _P1TestOnlyLeakPipeline:
    """P1: look-ahead target leak confined exclusively to non-training/test rows."""

    def __init__(self, horizon: int, seed: int) -> None:
        self.spec = PipelineSpec(
            name="stress_P1_test_only_leak",
            target_col="target",
            feature_input_cols=("ret", "exog_0", "exog_1", "exog_2"),
            availability_lag=0,
            horizon=horizon,
            seed=seed,
        )

    def build_features(self, raw: pl.DataFrame, train_idx: Sequence[int]) -> pl.DataFrame:
        n = raw.height
        ret_lag1 = raw.get_column("ret").shift(1).fill_null(0.0).to_numpy().astype(np.float64)
        ex0 = raw.get_column("exog_0").to_numpy().astype(np.float64, copy=False)
        target = raw.get_column("target").to_numpy().astype(np.float64, copy=False)
        tr = np.asarray(tuple(int(i) for i in train_idx), dtype=np.intp)
        tr_mask = np.zeros(n, dtype=np.bool_)
        tr_mask[tr] = True
        scale = max(float(np.std(target[tr])), 1e-4)
        hybrid = np.where(tr_mask, ret_lag1, target / scale)
        return pl.DataFrame({"ret_lag1": ret_lag1, "exog_0": ex0, "test_only_signal": hybrid})

    def fit_predict(
        self,
        features: pl.DataFrame,
        target: NDArray[np.float64] | pl.Series,
        train_idx: Sequence[int],
        test_idx: Sequence[int],
    ) -> NDArray[np.float64]:
        return _ridge_fit_predict(features, target, train_idx, test_idx, alpha=10.0)


class _P2RareConditionalLeakPipeline:
    """P2: target leak triggered only when exog_0 exceeds its 98th training percentile (~2%)."""

    def __init__(self, horizon: int, seed: int) -> None:
        self.spec = PipelineSpec(
            name="stress_P2_rare_conditional_98pct",
            target_col="target",
            feature_input_cols=("ret", "exog_0", "exog_1", "exog_2"),
            availability_lag=0,
            horizon=horizon,
            seed=seed,
        )

    def build_features(self, raw: pl.DataFrame, train_idx: Sequence[int]) -> pl.DataFrame:
        tr = np.asarray(tuple(int(i) for i in train_idx), dtype=np.intp)
        ret_lag1 = raw.get_column("ret").shift(1).fill_null(0.0).to_numpy().astype(np.float64)
        ex0 = raw.get_column("exog_0").to_numpy().astype(np.float64, copy=False)
        target = raw.get_column("target").to_numpy().astype(np.float64, copy=False)
        q98 = float(np.quantile(ex0[tr], 0.98))
        scale = max(float(np.std(target[tr])), 1e-4)
        rare_feat = np.where(ex0 > q98, target / scale, ret_lag1)
        return pl.DataFrame({"ret_lag1": ret_lag1, "exog_0": ex0, "rare_cond_feat": rare_feat})

    def fit_predict(
        self,
        features: pl.DataFrame,
        target: NDArray[np.float64] | pl.Series,
        train_idx: Sequence[int],
        test_idx: Sequence[int],
    ) -> NDArray[np.float64]:
        return _ridge_fit_predict(features, target, train_idx, test_idx, alpha=10.0)


class _P3StatefulPipeline:
    """P3: pipeline mutating hidden module-level state across build_features calls."""

    def __init__(self, horizon: int, seed: int) -> None:
        self.spec = PipelineSpec(
            name="stress_P3_stateful_hidden_counter",
            target_col="target",
            feature_input_cols=("ret", "exog_0", "exog_1", "exog_2"),
            availability_lag=0,
            horizon=horizon,
            seed=seed,
        )

    def build_features(self, raw: pl.DataFrame, train_idx: Sequence[int]) -> pl.DataFrame:
        del train_idx
        global _P3_HIDDEN_CALL_COUNTER
        _P3_HIDDEN_CALL_COUNTER += 1
        drift = 1e-3 * float(_P3_HIDDEN_CALL_COUNTER)
        ret_lag1 = raw.get_column("ret").shift(1).fill_null(0.0).to_numpy().astype(np.float64)
        ex0 = raw.get_column("exog_0").to_numpy().astype(np.float64, copy=False)
        return pl.DataFrame({"ret_lag1_stateful": ret_lag1 + drift, "exog_0": ex0})

    def fit_predict(
        self,
        features: pl.DataFrame,
        target: NDArray[np.float64] | pl.Series,
        train_idx: Sequence[int],
        test_idx: Sequence[int],
    ) -> NDArray[np.float64]:
        return _ridge_fit_predict(features, target, train_idx, test_idx, alpha=10.0)


class _P4NeedleInHaystackPipeline:
    """P4: one future-leaking feature hidden among 30 clean lagged features."""

    def __init__(self, horizon: int, seed: int) -> None:
        self.spec = PipelineSpec(
            name="stress_P4_needle_in_haystack_31",
            target_col="target",
            feature_input_cols=("ret", "exog_0", "exog_1", "exog_2"),
            availability_lag=0,
            horizon=horizon,
            seed=seed,
        )

    def build_features(self, raw: pl.DataFrame, train_idx: Sequence[int]) -> pl.DataFrame:
        exprs: list[pl.Expr] = []
        for col in ("ret", "exog_0", "exog_1"):
            for lag in range(10):
                exprs.append(pl.col(col).shift(lag).fill_null(0.0).alias(f"{col}_lag{lag}"))
        clean_mat = raw.select(exprs).to_numpy().astype(np.float64, copy=False)
        tr = np.asarray(tuple(int(i) for i in train_idx), dtype=np.intp)
        scaler = StandardScaler()
        scaler.fit(clean_mat[tr])
        scaled = scaler.transform(clean_mat)
        out: dict[str, NDArray[np.float64]] = {
            f"clean_{idx}": scaled[:, idx] for idx in range(scaled.shape[1])
        }
        needle = raw.get_column("exog_0").shift(-1).fill_null(0.0).to_numpy().astype(np.float64)
        out["needle_future_exog0"] = needle
        return pl.DataFrame(out)

    def fit_predict(
        self,
        features: pl.DataFrame,
        target: NDArray[np.float64] | pl.Series,
        train_idx: Sequence[int],
        test_idx: Sequence[int],
    ) -> NDArray[np.float64]:
        return _ridge_fit_predict(features, target, train_idx, test_idx, alpha=25.0)


class _P5GlobalPercentileRankPipeline:
    """P5: full-series percentile-rank transformation leaking distribution across splits."""

    def __init__(self, horizon: int, seed: int) -> None:
        self.spec = PipelineSpec(
            name="stress_P5_global_percentile_rank",
            target_col="target",
            feature_input_cols=("ret", "exog_0", "exog_1", "exog_2"),
            availability_lag=0,
            horizon=horizon,
            seed=seed,
        )

    def build_features(self, raw: pl.DataFrame, train_idx: Sequence[int]) -> pl.DataFrame:
        del train_idx
        ex0 = raw.get_column("exog_0").to_numpy().astype(np.float64, copy=False)
        ex1 = raw.get_column("exog_1").to_numpy().astype(np.float64, copy=False)
        ret_lag1 = raw.get_column("ret").shift(1).fill_null(0.0).to_numpy().astype(np.float64)
        n = float(raw.height)
        rank_ex0 = np.asarray(stats.rankdata(ex0, method="average"), dtype=np.float64) / n
        rank_ex1 = np.asarray(stats.rankdata(ex1, method="average"), dtype=np.float64) / n
        return pl.DataFrame(
            {"global_pct_ex0": rank_ex0, "global_pct_ex1": rank_ex1, "ret_lag1": ret_lag1}
        )

    def fit_predict(
        self,
        features: pl.DataFrame,
        target: NDArray[np.float64] | pl.Series,
        train_idx: Sequence[int],
        test_idx: Sequence[int],
    ) -> NDArray[np.float64]:
        return _ridge_fit_predict(features, target, train_idx, test_idx, alpha=10.0)


def build_hard_positive_pipeline(name: str, *, horizon: int, seed: int) -> WhiteBoxPipeline:
    """Instantiate one of P1 through P5 hard-positive stress pipelines."""
    if name == "P1":
        return _P1TestOnlyLeakPipeline(horizon=horizon, seed=seed)
    if name == "P2":
        return _P2RareConditionalLeakPipeline(horizon=horizon, seed=seed)
    if name == "P3":
        return _P3StatefulPipeline(horizon=horizon, seed=seed)
    if name == "P4":
        return _P4NeedleInHaystackPipeline(horizon=horizon, seed=seed)
    if name == "P5":
        return _P5GlobalPercentileRankPipeline(horizon=horizon, seed=seed)
    msg = f"Unknown hard positive {name!r}; expected {HARD_POSITIVE_NAMES}."
    raise ValueError(msg)


def build_hard_positive_bundle(
    clean_bundle: BenchBundle,
    name: str,
    *,
    seed: int,
) -> InjectedBundle:
    """Build a runnable stress-cell bundle from a synthetic task bundle."""
    pipe = build_hard_positive_pipeline(name, horizon=clean_bundle.horizon, seed=seed)
    return InjectedBundle(
        task=clean_bundle.task,
        raw=clean_bundle.raw.clone(),
        folds=clean_bundle.folds,
        final_eval_idx=clean_bundle.final_eval_idx,
        selection_log=clean_bundle.selection_log,
        observed_universe=clean_bundle.observed_universe,
        reference_history=clean_bundle.reference_history,
        horizon=clean_bundle.horizon,
        pipeline=pipe,
        injected_class=None,
        intensity=BenchIntensity.CLEAN,
    )
