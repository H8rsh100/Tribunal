"""Tests for white-box leakage detectors: merged L1/L8 lookahead and L2 preprocessing."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray
from sklearn.preprocessing import StandardScaler

from tribunal.leakage import (
    LeakClass,
    LeakStatus,
    PipelineSpec,
    UndetectableReason,
    check_pipeline_determinism,
    detect_full_data_preprocessing,
    detect_lookahead,
)


def _sample_df(n_rows: int = 120) -> pl.DataFrame:
    rng = np.random.default_rng(314)
    x0 = rng.normal(0.0, 1.0, size=n_rows)
    x1 = rng.normal(0.0, 2.0, size=n_rows)
    y = 0.2 * np.roll(x0, 1) + rng.normal(0.0, 0.5, size=n_rows)
    y[0] = 0.0
    return pl.DataFrame({"x0": x0, "x1": x1, "target": y})


class _BaseLinearWhiteBox:
    def __init__(self, spec: PipelineSpec | None = None) -> None:
        self.spec = spec or PipelineSpec(
            name="clean_scaled_lag",
            target_col="target",
            feature_input_cols=("x0", "x1"),
            availability_lag=1,
            horizon=1,
            seed=11,
        )

    def build_features(self, raw: pl.DataFrame, train_idx: Sequence[int]) -> pl.DataFrame:
        tr = list(train_idx)
        df = raw.select(
            pl.col("x0").shift(1).fill_null(0.0).alias("f_x0_lag1"),
            pl.col("x1")
            .shift(1)
            .rolling_mean(window_size=5, min_samples=1)
            .fill_null(0.0)
            .alias("f_x1_roll5"),
        )
        scaler = StandardScaler()
        arr = df.to_numpy().astype(np.float64)
        scaler.fit(arr[tr])
        scaled = scaler.transform(arr)
        return pl.DataFrame({name: scaled[:, idx] for idx, name in enumerate(df.columns)})

    def fit_predict(
        self,
        features: pl.DataFrame,
        target: NDArray[np.float64] | pl.Series,
        train_idx: Sequence[int],
        test_idx: Sequence[int],
    ) -> NDArray[np.float64]:
        y = target.to_numpy() if isinstance(target, pl.Series) else np.asarray(target)
        x_mat = features.to_numpy()
        coef, *_ = np.linalg.lstsq(x_mat[list(train_idx)], y[list(train_idx)], rcond=None)
        return np.asarray(x_mat[list(test_idx)] @ coef, dtype=np.float64)


class _L1TargetLookaheadPipeline(_BaseLinearWhiteBox):
    def build_features(self, raw: pl.DataFrame, train_idx: Sequence[int]) -> pl.DataFrame:
        base = super().build_features(raw, train_idx)
        return (
            base.with_columns(pl.col("target").alias("f_leak_target"))
            if "target" in base.columns
            else pl.concat(
                [
                    base,
                    raw.select(pl.col("target").shift(-1).fill_null(0.0).alias("f_target_next")),
                ],
                how="horizontal",
            )
        )


class _L8InputLookaheadPipeline(_BaseLinearWhiteBox):
    def build_features(self, raw: pl.DataFrame, train_idx: Sequence[int]) -> pl.DataFrame:
        base = super().build_features(raw, train_idx)
        return pl.concat(
            [base, raw.select(pl.col("x0").shift(-1).fill_null(0.0).alias("f_x0_future"))],
            how="horizontal",
        )


class _L1AndL8CombinedPipeline(_BaseLinearWhiteBox):
    def build_features(self, raw: pl.DataFrame, train_idx: Sequence[int]) -> pl.DataFrame:
        base = super().build_features(raw, train_idx)
        return pl.concat(
            [
                base,
                raw.select(
                    pl.col("target").alias("f_target_same"),
                    pl.col("x1").shift(-2).fill_null(0.0).alias("f_x1_future2"),
                ),
            ],
            how="horizontal",
        )


class _L2FullDataScalingPipeline(_BaseLinearWhiteBox):
    def build_features(self, raw: pl.DataFrame, train_idx: Sequence[int]) -> pl.DataFrame:
        del train_idx
        df = raw.select(
            pl.col("x0").shift(1).fill_null(0.0).alias("f_x0_lag1"),
            pl.col("x1").shift(1).fill_null(0.0).alias("f_x1_lag1"),
        )
        arr = df.to_numpy().astype(np.float64)
        scaled = StandardScaler().fit_transform(arr)
        return pl.DataFrame({name: scaled[:, idx] for idx, name in enumerate(df.columns)})


class _NondeterministicWhiteBox(_BaseLinearWhiteBox):
    def __init__(self) -> None:
        super().__init__()
        self._step = 0

    def build_features(self, raw: pl.DataFrame, train_idx: Sequence[int]) -> pl.DataFrame:
        self._step += 1
        return (
            super()
            .build_features(raw, train_idx)
            .with_columns((pl.col("f_x0_lag1") + 0.05 * self._step).alias("f_x0_lag1"))
        )


def test_clean_whitebox_pipeline_passes_both_detectors() -> None:
    """Clean causal train-fitted pipeline passes both L1/L8 and L2 without modifying raw."""
    raw = _sample_df()
    raw_ref = raw.clone()
    pipeline = _BaseLinearWhiteBox()
    train_idx = tuple(range(0, 80))
    test_idx = tuple(range(82, 120))

    res_la = detect_lookahead(pipeline, raw, train_idx, test_idx, seed=5)
    assert res_la.leak_class == LeakClass.L1_L8
    assert res_la.status == LeakStatus.NOT_DETECTED
    assert res_la.attributed_classes == ()

    res_l2 = detect_full_data_preprocessing(pipeline, raw, train_idx, test_idx, seed=5)
    assert res_l2.leak_class == LeakClass.L2
    assert res_l2.status == LeakStatus.NOT_DETECTED
    assert raw.equals(raw_ref)


def test_l1_l8_probe_attribution_target_input_and_both() -> None:
    """Merged L1/L8 detector distinguishes Probe A (L1), Probe B (L8), and combined L1+L8."""
    raw = _sample_df()
    train_idx = tuple(range(0, 80))
    test_idx = tuple(range(82, 118))

    res_l1 = detect_lookahead(_L1TargetLookaheadPipeline(), raw, train_idx, test_idx, seed=9)
    assert res_l1.status == LeakStatus.DETECTED
    assert res_l1.attributed_classes == (LeakClass.L1,)
    assert res_l1.reason_code == "LOOKAHEAD_TARGET"

    res_l8 = detect_lookahead(_L8InputLookaheadPipeline(), raw, train_idx, test_idx, seed=9)
    assert res_l8.status == LeakStatus.DETECTED
    assert res_l8.attributed_classes == (LeakClass.L8,)
    assert res_l8.reason_code == "LOOKAHEAD_INPUT"

    res_both = detect_lookahead(_L1AndL8CombinedPipeline(), raw, train_idx, test_idx, seed=9)
    assert res_both.status == LeakStatus.DETECTED
    assert res_both.attributed_classes == (LeakClass.L1, LeakClass.L8)
    assert res_both.reason_code == "LOOKAHEAD_TARGET_AND_INPUT"


def test_l2_detects_full_data_preprocessing_only() -> None:
    """L2 catches full-data scaling in build_features while ignoring non-mutating pipelines."""
    raw = _sample_df()
    train_idx = tuple(range(0, 80))
    test_idx = tuple(range(82, 120))

    res_l2 = detect_full_data_preprocessing(
        _L2FullDataScalingPipeline(),
        raw,
        train_idx,
        test_idx,
        seed=13,
    )
    assert res_l2.leak_class == LeakClass.L2
    assert res_l2.status == LeakStatus.DETECTED
    assert res_l2.reason_code == "FULL_DATA_PREPROCESSING"

    # Pure future lag on test rows ONLY does not contaminate features inside train_idx.
    res_l8_on_l2 = detect_full_data_preprocessing(
        _L8InputLookaheadPipeline(),
        raw,
        train_idx,
        test_idx,
        seed=13,
    )
    assert res_l8_on_l2.status == LeakStatus.NOT_DETECTED


def test_nondeterministic_pipeline_returns_undetectable() -> None:
    """Non-deterministic pipeline causes both L1/L8 and L2 to return UNDETECTABLE."""
    raw = _sample_df()
    train_idx = tuple(range(0, 80))
    test_idx = tuple(range(82, 120))
    bad = _NondeterministicWhiteBox()

    det = check_pipeline_determinism(bad, raw, train_idx, test_idx)
    assert det.is_deterministic is False

    res_la = detect_lookahead(bad, raw, train_idx, test_idx, seed=3)
    assert res_la.status == LeakStatus.UNDETECTABLE
    assert res_la.reason_code == UndetectableReason.NONDETERMINISTIC_PIPELINE

    res_l2 = detect_full_data_preprocessing(bad, raw, train_idx, test_idx, seed=3)
    assert res_l2.status == LeakStatus.UNDETECTABLE
    assert res_l2.reason_code == UndetectableReason.NONDETERMINISTIC_PIPELINE


def test_whitebox_edge_cases_and_mixed_dtypes() -> None:
    """Cover validation errors, precomputed determinism reuse, integer/string dtypes, and limits."""
    raw = _sample_df(60).with_columns(
        pl.Series("i_col", list(range(60))),
        pl.Series("s_col", [f"row_{i}" for i in range(60)]),
    )

    class _MixedInputLookahead(_BaseLinearWhiteBox):
        def __init__(self) -> None:
            super().__init__(
                spec=PipelineSpec(
                    name="mixed_la",
                    target_col="target",
                    feature_input_cols=("i_col", "s_col"),
                    availability_lag=0,
                    horizon=1,
                    seed=1,
                )
            )

        def build_features(self, raw_in: pl.DataFrame, train_idx: Sequence[int]) -> pl.DataFrame:
            del train_idx
            return raw_in.select(
                pl.col("i_col").shift(-1).fill_null(0).alias("f_i_next"),
                pl.col("s_col").shift(-1).fill_null("end").alias("f_s_next"),
            )

        def fit_predict(
            self,
            features: pl.DataFrame,
            target: NDArray[np.float64] | pl.Series,
            train_idx: Sequence[int],
            test_idx: Sequence[int],
        ) -> NDArray[np.float64]:
            del features, target, train_idx
            return np.zeros(len(test_idx), dtype=np.float64)

    train_idx = tuple(range(0, 40))
    test_idx = tuple(range(41, 59))
    pipe = _MixedInputLookahead()
    det = check_pipeline_determinism(pipe, raw, train_idx, test_idx)
    assert det.is_deterministic is True

    res_la = detect_lookahead(pipe, raw, train_idx, test_idx, seed=2, determinism_result=det)
    assert res_la.status == LeakStatus.DETECTED
    assert res_la.attributed_classes == (LeakClass.L8,)

    with pytest.raises(ValueError, match="k_samples"):
        detect_lookahead(pipe, raw, train_idx, test_idx, k_samples=0)
    with pytest.raises(ValueError, match="k_perturbations"):
        detect_full_data_preprocessing(pipe, raw, train_idx, test_idx, k_perturbations=0)

    # All rows in train_idx leaves zero non-train rows for L2.
    all_rows = tuple(range(60))
    res_no_non_train = detect_full_data_preprocessing(
        pipe, raw, train_idx=all_rows, test_idx=(58, 59), determinism_result=det
    )
    assert res_no_non_train.status == LeakStatus.UNDETECTABLE
    assert res_no_non_train.reason_code == UndetectableReason.INSUFFICIENT_DATA


def test_lookahead_sampling_includes_half_test_boundaries_and_preserves_nulls() -> None:
    """Sampling draws >=50% from test_idx (start+end) plus uniform rest, preserving nulls."""
    from sklearn.impute import SimpleImputer

    rng = np.random.default_rng(777)
    raw = _sample_df(160)
    x0 = raw.get_column("x0").to_numpy().copy()
    miss_mask = rng.random(160) < 0.08
    x0_list: list[float | None] = [
        None if m else float(v) for v, m in zip(x0, miss_mask, strict=True)
    ]
    raw_missing = raw.with_columns(pl.Series("x0", x0_list, dtype=pl.Float64))

    class _ImputingCleanPipeline(_BaseLinearWhiteBox):
        def __init__(self) -> None:
            super().__init__(
                spec=PipelineSpec(
                    name="clean_imputer",
                    target_col="target",
                    feature_input_cols=("x0", "x1"),
                    availability_lag=0,
                    horizon=1,
                    seed=11,
                )
            )

        def build_features(self, raw_in: pl.DataFrame, train_idx: Sequence[int]) -> pl.DataFrame:
            tr = list(train_idx)
            x0_arr = raw_in.get_column("x0").to_numpy().reshape(-1, 1)
            x1_arr = raw_in.get_column("x1").shift(1).fill_null(0.0).to_numpy().reshape(-1, 1)
            arr = np.hstack([x0_arr, x1_arr])
            imp = SimpleImputer(strategy="median")
            scaler = StandardScaler()
            tr_imp = imp.fit_transform(arr[tr])
            scaler.fit(tr_imp)
            out = scaler.transform(imp.transform(arr))
            return pl.DataFrame({"f_x0": out[:, 0], "f_x1": out[:, 1]})

    train_idx = tuple(range(0, 100))
    test_idx = tuple(range(102, 160))
    pipe = _ImputingCleanPipeline()
    res_la = detect_lookahead(pipe, raw_missing, train_idx, test_idx, k_samples=12, seed=42)
    assert res_la.status == LeakStatus.NOT_DETECTED
    assert res_la.evidence["sampled_index_count"] == 12
    assert isinstance(res_la.evidence["sampled_test_count"], int)
    assert res_la.evidence["sampled_test_count"] >= 6
    assert res_la.evidence["fold_start_sampled"] is True
    assert res_la.evidence["fold_end_sampled"] is True
    assert isinstance(res_la.evidence["sampled_uniform_count"], int)
    assert res_la.evidence["sampled_uniform_count"] >= 1

    res_l2 = detect_full_data_preprocessing(
        pipe, raw_missing, train_idx, test_idx, k_perturbations=6, seed=42
    )
    assert res_l2.status == LeakStatus.NOT_DETECTED
