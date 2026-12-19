"""Tests for tribunal.leakage white-box pipeline contract and determinism checks."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray
from pydantic import ValidationError

from tribunal.leakage import (
    LeakageOutcome,
    LeakClass,
    LeakStatus,
    PipelineSpec,
    UndetectableReason,
    WhiteBoxPipeline,
    array_max_diff,
    check_pipeline_determinism,
    frames_close,
)


def _sample_raw(n_rows: int = 40) -> pl.DataFrame:
    rng = np.random.default_rng(101)
    x0 = rng.normal(0.0, 1.0, size=n_rows)
    x1 = rng.normal(0.0, 1.0, size=n_rows)
    target = 0.25 * np.roll(x0, 1) + rng.normal(0.0, 0.5, size=n_rows)
    target[0] = 0.0
    return pl.DataFrame({"x0": x0, "x1": x1, "target": target})


class _CleanPipeline:
    """Deterministic white-box pipeline fitting a simple mean/slope model on train_idx."""

    def __init__(self, spec: PipelineSpec | None = None) -> None:
        self.spec = spec or PipelineSpec(
            name="clean_linear",
            target_col="target",
            feature_input_cols=("x0", "x1"),
            availability_lag=0,
            horizon=1,
            seed=7,
        )

    def build_features(self, raw: pl.DataFrame, train_idx: Sequence[int]) -> pl.DataFrame:
        del train_idx
        return raw.select(
            pl.col("x0").alias("f_x0"),
            pl.col("x1").shift(1).fill_null(0.0).alias("f_x1_lag1"),
        )

    def fit_predict(
        self,
        features: pl.DataFrame,
        target: NDArray[np.float64] | pl.Series,
        train_idx: Sequence[int],
        test_idx: Sequence[int],
    ) -> NDArray[np.float64]:
        y = target.to_numpy() if isinstance(target, pl.Series) else np.asarray(target)
        x_mat = features.to_numpy()
        x_tr = x_mat[list(train_idx)]
        y_tr = y[list(train_idx)]
        coef, *_ = np.linalg.lstsq(x_tr, y_tr, rcond=None)
        preds = x_mat[list(test_idx)] @ coef
        return np.asarray(preds, dtype=np.float64)


class _NondeterministicFeaturePipeline(_CleanPipeline):
    def __init__(self) -> None:
        super().__init__()
        self._call_count = 0

    def build_features(self, raw: pl.DataFrame, train_idx: Sequence[int]) -> pl.DataFrame:
        self._call_count += 1
        offset = float(self._call_count) * 0.01
        return (
            super()
            .build_features(raw, train_idx)
            .with_columns((pl.col("f_x0") + offset).alias("f_x0"))
        )


class _NondeterministicPredictPipeline(_CleanPipeline):
    def __init__(self) -> None:
        super().__init__()
        self._call_count = 0

    def fit_predict(
        self,
        features: pl.DataFrame,
        target: NDArray[np.float64] | pl.Series,
        train_idx: Sequence[int],
        test_idx: Sequence[int],
    ) -> NDArray[np.float64]:
        self._call_count += 1
        base = super().fit_predict(features, target, train_idx, test_idx)
        return base + float(self._call_count) * 1e-3


class _MutatingRawPipeline(_CleanPipeline):
    def build_features(self, raw: pl.DataFrame, train_idx: Sequence[int]) -> pl.DataFrame:
        del train_idx
        raw.replace_column(0, pl.Series("x0", np.zeros(raw.height, dtype=np.float64)))
        return raw.select(pl.col("x0").alias("f_x0"))


class _MutatingTrainIdxPipeline(_CleanPipeline):
    def build_features(self, raw: pl.DataFrame, train_idx: Sequence[int]) -> pl.DataFrame:
        if isinstance(train_idx, list):
            train_idx.append(raw.height - 1)
        return super().build_features(raw, train_idx)


class _BadHeightPipeline(_CleanPipeline):
    def build_features(self, raw: pl.DataFrame, train_idx: Sequence[int]) -> pl.DataFrame:
        return super().build_features(raw, train_idx).head(max(1, raw.height - 1))


def test_pipeline_spec_and_outcome_models() -> None:
    """PipelineSpec and LeakageOutcome validate constraints and serialize deterministically."""
    with pytest.raises(ValidationError):
        PipelineSpec(
            name="bad_lag",
            target_col="target",
            feature_input_cols=("x0",),
            availability_lag=-1,
        )
    with pytest.raises(ValidationError):
        PipelineSpec(
            name="bad_horizon",
            target_col="target",
            feature_input_cols=("x0",),
            horizon=0,
        )
    with pytest.raises(ValidationError):
        PipelineSpec(
            name="no_features",
            target_col="target",
            feature_input_cols=(),
        )

    outcome_a = LeakageOutcome(
        detector_id="L1_L8",
        leak_class=LeakClass.L1_L8,
        status=LeakStatus.NOT_DETECTED,
        reason_code="NONE",
        evidence={"probes_run": 2, "sample_count": 10},
        parameters={"k_samples": 10, "tol": 1e-9},
        seed=42,
    )
    outcome_b = LeakageOutcome(
        detector_id="L1_L8",
        leak_class=LeakClass.L1_L8,
        status=LeakStatus.NOT_DETECTED,
        reason_code="NONE",
        parameters={"tol": 1e-9, "k_samples": 10},
        evidence={"sample_count": 10, "probes_run": 2},
        seed=42,
    )
    assert outcome_a.canonical_hash() == outcome_b.canonical_hash()


def test_white_box_protocol_and_clean_determinism() -> None:
    """Deterministic white-box pipeline passes contract check without mutating inputs."""
    raw = _sample_raw()
    raw_snapshot = raw.clone()
    pipeline = _CleanPipeline()
    assert isinstance(pipeline, WhiteBoxPipeline)

    res = check_pipeline_determinism(
        pipeline,
        raw,
        train_idx=tuple(range(0, 25)),
        test_idx=tuple(range(26, 40)),
    )
    assert res.is_deterministic is True
    assert res.mutated_input is False
    assert res.reason_code == UndetectableReason.NONE
    assert raw.equals(raw_snapshot)


def test_nondeterministic_features_flagged() -> None:
    """Unperturbed runs with differing feature matrices fail determinism check."""
    raw = _sample_raw()
    res = check_pipeline_determinism(
        _NondeterministicFeaturePipeline(),
        raw,
        train_idx=tuple(range(0, 25)),
        test_idx=tuple(range(26, 40)),
    )
    assert res.is_deterministic is False
    assert res.features_differ is True
    assert res.reason_code == UndetectableReason.NONDETERMINISTIC_PIPELINE


def test_nondeterministic_predictions_flagged() -> None:
    """Unperturbed runs with differing predictions fail determinism check."""
    raw = _sample_raw()
    res = check_pipeline_determinism(
        _NondeterministicPredictPipeline(),
        raw,
        train_idx=tuple(range(0, 25)),
        test_idx=tuple(range(26, 40)),
    )
    assert res.is_deterministic is False
    assert res.predictions_differ is True
    assert res.reason_code == UndetectableReason.NONDETERMINISTIC_PIPELINE


def test_input_mutation_flagged_and_caller_isolated() -> None:
    """Pipelines mutating raw DataFrame or train_idx are flagged while caller raw stays intact."""
    raw = _sample_raw()
    raw_before = raw.clone()

    res_raw = check_pipeline_determinism(
        _MutatingRawPipeline(),
        raw,
        train_idx=tuple(range(0, 25)),
        test_idx=tuple(range(26, 40)),
    )
    assert res_raw.is_deterministic is False
    assert res_raw.mutated_input is True
    assert res_raw.reason_code == UndetectableReason.NONDETERMINISTIC_PIPELINE
    assert raw.equals(raw_before)

    res_idx = check_pipeline_determinism(
        _MutatingTrainIdxPipeline(),
        raw,
        train_idx=tuple(range(0, 25)),
        test_idx=tuple(range(26, 40)),
    )
    assert res_idx.is_deterministic is False
    assert res_idx.mutated_input is True
    assert res_idx.reason_code == UndetectableReason.NONDETERMINISTIC_PIPELINE


def test_contract_validation_rejects_bad_feature_height() -> None:
    """Contract raises ValueError if build_features changes row count or uses missing column."""
    raw = _sample_raw()
    with pytest.raises(ValueError, match="row count"):
        check_pipeline_determinism(
            _BadHeightPipeline(),
            raw,
            train_idx=tuple(range(0, 25)),
            test_idx=tuple(range(26, 40)),
        )

    bad_col_spec = PipelineSpec(
        name="missing_col",
        target_col="missing_target",
        feature_input_cols=("x0",),
    )
    with pytest.raises(ValueError, match="target_col"):
        check_pipeline_determinism(
            _CleanPipeline(spec=bad_col_spec),
            raw,
            train_idx=tuple(range(0, 25)),
            test_idx=tuple(range(26, 40)),
        )


def test_contract_validation_and_frame_edge_cases() -> None:
    """Validation and frame comparisons handle nulls, NaNs, infs, non-floats, and fit_predict."""
    raw = _sample_raw().with_columns(
        pl.lit(1).alias("int_col"),
        pl.Series("str_col", [f"s{i}" for i in range(40)]),
        pl.col("x0")
        .map_elements(lambda v: float("nan") if v > 1.2 else v, return_dtype=pl.Float64)
        .alias("nan_col"),
    )

    class _MixedPipeline(_CleanPipeline):
        def build_features(self, raw_in: pl.DataFrame, train_idx: Sequence[int]) -> pl.DataFrame:
            del train_idx
            return raw_in.select("x0", "int_col", "str_col", "nan_col")

        def fit_predict(
            self,
            features: pl.DataFrame,
            target: NDArray[np.float64] | pl.Series,
            train_idx: Sequence[int],
            test_idx: Sequence[int],
        ) -> NDArray[np.float64]:
            del features, train_idx
            y = target.to_numpy() if isinstance(target, pl.Series) else np.asarray(target)
            out = np.asarray(y[list(test_idx)], dtype=np.float64).copy()
            out[0] = float("inf")
            out[1] = float("nan")
            return out

    ok = check_pipeline_determinism(
        _MixedPipeline(),
        raw,
        train_idx=tuple(range(0, 25)),
        test_idx=tuple(range(26, 40)),
    )
    assert ok.is_deterministic is True

    class _MutatingPredictPipeline(_CleanPipeline):
        def fit_predict(
            self,
            features: pl.DataFrame,
            target: NDArray[np.float64] | pl.Series,
            train_idx: Sequence[int],
            test_idx: Sequence[int],
        ) -> NDArray[np.float64]:
            features.replace_column(0, pl.Series("f_x0", np.zeros(features.height)))
            if isinstance(target, np.ndarray):
                target[0] += 1.0
            return super().fit_predict(features, target, train_idx, test_idx)

    mut_p = check_pipeline_determinism(
        _MutatingPredictPipeline(),
        _sample_raw(),
        train_idx=tuple(range(0, 25)),
        test_idx=tuple(range(26, 40)),
    )
    assert mut_p.is_deterministic is False
    assert mut_p.mutated_input is True

    with pytest.raises(ValueError, match="feature_input_cols"):
        check_pipeline_determinism(
            _CleanPipeline(
                PipelineSpec(
                    name="bad_f",
                    target_col="target",
                    feature_input_cols=("missing_feat",),
                )
            ),
            raw,
            train_idx=(0, 1),
            test_idx=(2, 3),
        )

    with pytest.raises(ValueError, match="time_col"):
        check_pipeline_determinism(
            _CleanPipeline(
                PipelineSpec(
                    name="bad_t",
                    target_col="target",
                    feature_input_cols=("x0",),
                    time_col="missing_time",
                )
            ),
            raw,
            train_idx=(0, 1),
            test_idx=(2, 3),
        )

    with pytest.raises(ValueError, match="universe_col"):
        check_pipeline_determinism(
            _CleanPipeline(
                PipelineSpec(
                    name="bad_u",
                    target_col="target",
                    feature_input_cols=("x0",),
                    universe_col="missing_univ",
                )
            ),
            raw,
            train_idx=(0, 1),
            test_idx=(2, 3),
        )

    with pytest.raises(ValueError, match="non-empty"):
        check_pipeline_determinism(_CleanPipeline(), _sample_raw(), train_idx=(), test_idx=(1,))

    with pytest.raises(ValueError, match="out of bounds"):
        check_pipeline_determinism(
            _CleanPipeline(), _sample_raw(), train_idx=(0, 999), test_idx=(1,)
        )

    class _BadPredShapePipeline(_CleanPipeline):
        def fit_predict(
            self,
            features: pl.DataFrame,
            target: NDArray[np.float64] | pl.Series,
            train_idx: Sequence[int],
            test_idx: Sequence[int],
        ) -> NDArray[np.float64]:
            del features, target, train_idx, test_idx
            return np.zeros(2, dtype=np.float64)

    with pytest.raises(ValueError, match="fit_predict returned shape"):
        check_pipeline_determinism(
            _BadPredShapePipeline(),
            _sample_raw(),
            train_idx=tuple(range(0, 20)),
            test_idx=tuple(range(25, 35)),
        )


def test_array_and_frame_comparison_mismatches() -> None:
    """Cover shape, NaN/inf, null, dtype, and non-float mismatch branches cleanly."""
    assert array_max_diff(np.zeros(2), np.zeros(3)) == (False, float("inf"))
    assert array_max_diff(np.array([np.nan]), np.array([0.0])) == (False, float("inf"))
    assert array_max_diff(np.array([np.inf]), np.array([0.0])) == (False, float("inf"))
    assert array_max_diff(np.array([np.inf]), np.array([-np.inf])) == (False, float("inf"))
    assert array_max_diff(np.array([np.nan, np.inf]), np.array([np.nan, np.inf])) == (True, 0.0)

    df_a = pl.DataFrame({"x": [1.0, None], "y": [1, 2]})
    assert frames_close(df_a, pl.DataFrame({"z": [1.0, None], "y": [1, 2]}))[0] is False
    assert frames_close(df_a, pl.DataFrame({"x": [1, 2], "y": [1, 2]}))[0] is False
    assert frames_close(df_a, pl.DataFrame({"x": [1.0, 2.0], "y": [1, 2]}))[0] is False
    assert frames_close(df_a, pl.DataFrame({"x": [1.0, np.nan], "y": [1, 2]}))[0] is False
    assert frames_close(df_a, pl.DataFrame({"x": [1.0, None], "y": [1, 3]}))[0] is False
    assert (
        frames_close(
            pl.DataFrame({"x": [1.0, np.nan]}),
            pl.DataFrame({"x": [1.0, 2.0]}),
        )[0]
        is False
    )
