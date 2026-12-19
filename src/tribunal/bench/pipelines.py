"""Four clean deterministic white-box baseline pipeline templates."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl
from lightgbm import LGBMRegressor
from numpy.typing import NDArray
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from tribunal.leakage import PipelineSpec, WhiteBoxPipeline

CLEAN_TEMPLATE_NAMES: tuple[str, ...] = (
    "logistic",
    "lightgbm",
    "pca_ridge",
    "many_lags_ridge",
)


def _scale_on_train(frame: pl.DataFrame, train_idx: Sequence[int]) -> pl.DataFrame:
    arr = frame.to_numpy().astype(np.float64, copy=False)
    tr = np.asarray(tuple(int(i) for i in train_idx), dtype=np.intp)
    scaler = StandardScaler()
    scaler.fit(arr[tr])
    scaled = scaler.transform(arr)
    return pl.DataFrame({col: scaled[:, idx] for idx, col in enumerate(frame.columns)})


def _to_target_array(target: NDArray[np.float64] | pl.Series) -> NDArray[np.float64]:
    if isinstance(target, pl.Series):
        return target.to_numpy().astype(np.float64, copy=False)
    return np.asarray(target, dtype=np.float64)


class _LogisticCleanPipeline:
    def __init__(self, horizon: int, seed: int) -> None:
        self.spec = PipelineSpec(
            name="clean_logistic",
            target_col="target",
            feature_input_cols=("ret", "exog_0", "exog_1", "exog_2"),
            availability_lag=0,
            horizon=horizon,
            seed=seed,
        )

    def build_features(self, raw: pl.DataFrame, train_idx: Sequence[int]) -> pl.DataFrame:
        df = raw.select(
            pl.col("ret").alias("ret_0"),
            pl.col("ret").shift(1).fill_null(0.0).alias("ret_lag1"),
            pl.col("ret").shift(2).fill_null(0.0).alias("ret_lag2"),
            pl.col("ret")
            .rolling_mean(window_size=5, min_samples=1)
            .fill_null(0.0)
            .alias("ret_ma5"),
            pl.col("ret")
            .rolling_std(window_size=20, min_samples=2)
            .fill_null(0.0)
            .alias("ret_vol20"),
            pl.col("exog_0").alias("exog_0"),
            pl.col("exog_1").alias("exog_1"),
        )
        return _scale_on_train(df, train_idx)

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
        y_bin = (y_arr[tr] > 0.0).astype(np.int64)
        if np.unique(y_bin).size < 2:
            sign_val = 0.1 if int(y_bin[0]) == 1 else -0.1
            return np.full(te.size, sign_val, dtype=np.float64)
        clf = LogisticRegression(random_state=self.spec.seed, max_iter=200)
        clf.fit(x_mat[tr], y_bin)
        proba = clf.predict_proba(x_mat[te])[:, 1]
        return np.asarray(proba - 0.5, dtype=np.float64)


class _LightGBMCleanPipeline:
    """Strict causal lag-1 LightGBM template obeying availability_lag=1."""

    def __init__(self, horizon: int, seed: int) -> None:
        self.spec = PipelineSpec(
            name="clean_lightgbm",
            target_col="target",
            feature_input_cols=("ret", "exog_0", "exog_1", "exog_2"),
            availability_lag=1,
            horizon=horizon,
            seed=seed,
        )

    def build_features(self, raw: pl.DataFrame, train_idx: Sequence[int]) -> pl.DataFrame:
        del train_idx
        return raw.select(
            pl.col("ret").shift(1).fill_null(0.0).alias("ret_lag1"),
            pl.col("ret").shift(2).fill_null(0.0).alias("ret_lag2"),
            pl.col("ret")
            .shift(1)
            .rolling_mean(window_size=10, min_samples=1)
            .fill_null(0.0)
            .alias("ret_mom10_lag1"),
            pl.col("ret")
            .shift(1)
            .rolling_std(window_size=10, min_samples=2)
            .fill_null(0.0)
            .alias("ret_vol10_lag1"),
            pl.col("exog_0").shift(1).fill_null(0.0).alias("exog_0_lag1"),
            pl.col("exog_1").shift(1).fill_null(0.0).alias("exog_1_lag1"),
            pl.col("exog_2").shift(1).fill_null(0.0).alias("exog_2_lag1"),
        )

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
        model = LGBMRegressor(
            n_estimators=30,
            max_depth=5,
            learning_rate=0.1,
            min_child_samples=5,
            random_state=self.spec.seed,
            n_jobs=1,
            deterministic=True,
            force_col_wise=True,
            verbose=-1,
        )
        model.fit(x_mat[tr], y_arr[tr])
        preds = model.predict(x_mat[te])
        return np.asarray(preds, dtype=np.float64)


class _PCARidgeCleanPipeline:
    def __init__(self, horizon: int, seed: int) -> None:
        self.spec = PipelineSpec(
            name="clean_pca_ridge",
            target_col="target",
            feature_input_cols=("ret", "exog_0", "exog_1", "exog_2"),
            availability_lag=0,
            horizon=horizon,
            seed=seed,
        )

    def build_features(self, raw: pl.DataFrame, train_idx: Sequence[int]) -> pl.DataFrame:
        df = raw.select(
            pl.col("ret").alias("ret_0"),
            pl.col("ret").shift(1).fill_null(0.0).alias("ret_lag1"),
            pl.col("ret").shift(2).fill_null(0.0).alias("ret_lag2"),
            pl.col("ret").shift(3).fill_null(0.0).alias("ret_lag3"),
            pl.col("exog_0").alias("exog_0"),
            pl.col("exog_1").alias("exog_1"),
            pl.col("exog_2").alias("exog_2"),
        )
        scaled = _scale_on_train(df, train_idx).to_numpy().astype(np.float64, copy=False)
        tr = np.asarray(tuple(int(i) for i in train_idx), dtype=np.intp)
        n_comp = min(4, scaled.shape[1], max(1, tr.size))
        pca = PCA(n_components=n_comp, svd_solver="full", random_state=self.spec.seed)
        pca.fit(scaled[tr])
        proj = pca.transform(scaled)
        return pl.DataFrame({f"pc_{idx}": proj[:, idx] for idx in range(n_comp)})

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
        reg = Ridge(alpha=10.0)
        reg.fit(x_mat[tr], y_arr[tr])
        return np.asarray(reg.predict(x_mat[te]), dtype=np.float64)


class _ManyLagsRidgeCleanPipeline:
    def __init__(self, horizon: int, seed: int) -> None:
        self.spec = PipelineSpec(
            name="clean_many_lags_ridge",
            target_col="target",
            feature_input_cols=("ret", "exog_0", "exog_1", "exog_2"),
            availability_lag=0,
            horizon=horizon,
            seed=seed,
        )

    def build_features(self, raw: pl.DataFrame, train_idx: Sequence[int]) -> pl.DataFrame:
        exprs: list[pl.Expr] = [
            pl.col("ret").shift(k).fill_null(0.0).alias(f"ret_lag{k}") for k in range(10)
        ]
        exprs.extend(
            pl.col("exog_0").shift(k).fill_null(0.0).alias(f"exog0_lag{k}") for k in range(5)
        )
        exprs.extend(
            pl.col("exog_1").shift(k).fill_null(0.0).alias(f"exog1_lag{k}") for k in range(3)
        )
        return _scale_on_train(raw.select(exprs), train_idx)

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
        reg = Ridge(alpha=50.0)
        reg.fit(x_mat[tr], y_arr[tr])
        return np.asarray(reg.predict(x_mat[te]), dtype=np.float64)


def build_clean_pipeline(
    template_name: str,
    *,
    horizon: int = 1,
    seed: int = 0,
) -> WhiteBoxPipeline:
    """Instantiate one of the 4 clean benchmark white-box pipeline templates."""
    if template_name == "logistic":
        return _LogisticCleanPipeline(horizon=horizon, seed=seed)
    if template_name == "lightgbm":
        return _LightGBMCleanPipeline(horizon=horizon, seed=seed)
    if template_name == "pca_ridge":
        return _PCARidgeCleanPipeline(horizon=horizon, seed=seed)
    if template_name == "many_lags_ridge":
        return _ManyLagsRidgeCleanPipeline(horizon=horizon, seed=seed)
    msg = f"Unknown clean pipeline template {template_name!r}; expected {CLEAN_TEMPLATE_NAMES}."
    raise ValueError(msg)
