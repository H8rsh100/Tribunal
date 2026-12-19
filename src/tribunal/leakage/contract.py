"""White-box pipeline protocol, validation, and determinism checks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
import polars as pl
from numpy.typing import NDArray

from tribunal.leakage.models import PipelineSpec, UndetectableReason


@runtime_checkable
class WhiteBoxPipeline(Protocol):
    """White-box pipeline interface supporting feature perturbation audits."""

    @property
    def spec(self) -> PipelineSpec:
        """Return static pipeline specification metadata."""
        ...

    def build_features(self, raw: pl.DataFrame, train_idx: Sequence[int]) -> pl.DataFrame:
        """Compute model features using raw data and fit any preprocessors on train_idx."""
        ...

    def fit_predict(
        self,
        features: pl.DataFrame,
        target: NDArray[np.float64] | pl.Series,
        train_idx: Sequence[int],
        test_idx: Sequence[int],
    ) -> NDArray[np.float64]:
        """Fit model on train_idx and return finite-length predictions for test_idx."""
        ...


@dataclass(frozen=True, slots=True)
class DeterminismCheckResult:
    """Outcome of running identical unperturbed white-box pipeline checks twice."""

    is_deterministic: bool
    mutated_input: bool
    features_differ: bool
    predictions_differ: bool
    reason_code: UndetectableReason
    max_feature_diff: float
    max_prediction_diff: float


def validate_pipeline_inputs(
    spec: PipelineSpec,
    raw: pl.DataFrame,
    train_idx: Sequence[int],
    test_idx: Sequence[int],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Validate schema compatibility and index bounds for a white-box pipeline run."""
    if spec.target_col not in raw.columns:
        msg = f"Pipeline target_col {spec.target_col!r} not found in raw columns."
        raise ValueError(msg)
    missing_inputs = [col for col in spec.feature_input_cols if col not in raw.columns]
    if missing_inputs:
        msg = f"Pipeline feature_input_cols missing from raw DataFrame: {missing_inputs}."
        raise ValueError(msg)
    if spec.time_col is not None and spec.time_col not in raw.columns:
        msg = f"Pipeline time_col {spec.time_col!r} not found in raw columns."
        raise ValueError(msg)
    if spec.universe_col is not None and spec.universe_col not in raw.columns:
        msg = f"Pipeline universe_col {spec.universe_col!r} not found in raw columns."
        raise ValueError(msg)

    train_t = tuple(int(i) for i in train_idx)
    test_t = tuple(int(i) for i in test_idx)
    if not train_t or not test_t:
        msg = "Both train_idx and test_idx must be non-empty."
        raise ValueError(msg)

    n_rows = raw.height
    for label, idxs in (("train_idx", train_t), ("test_idx", test_t)):
        for idx in idxs:
            if idx < 0 or idx >= n_rows:
                msg = f"Index {idx} in {label} is out of bounds for raw height {n_rows}."
                raise ValueError(msg)

    return train_t, test_t


def array_max_diff(
    left: NDArray[np.float64],
    right: NDArray[np.float64],
) -> tuple[bool, float]:
    """Compare two float64 arrays preserving NaN/inf positions; return (equal_within_tol, diff)."""
    if left.shape != right.shape:
        return False, float("inf")
    nan_left = np.isnan(left)
    nan_right = np.isnan(right)
    if not np.array_equal(nan_left, nan_right):
        return False, float("inf")
    inf_left = np.isinf(left)
    inf_right = np.isinf(right)
    if not np.array_equal(inf_left, inf_right):
        return False, float("inf")
    if np.any(inf_left) and not np.array_equal(left[inf_left], right[inf_left]):
        return False, float("inf")
    finite_mask = (~nan_left) & (~inf_left)
    if not np.any(finite_mask):
        return True, 0.0
    max_diff = float(np.max(np.abs(left[finite_mask] - right[finite_mask])))
    return True, max_diff


def frames_close(
    left: pl.DataFrame,
    right: pl.DataFrame,
    *,
    atol: float = 1e-12,
    rtol: float = 0.0,
) -> tuple[bool, float]:
    """Return whether two DataFrames match in schema, null/NaN pattern, and float values."""
    if left.columns != right.columns or left.height != right.height:
        return False, float("inf")
    if left.dtypes != right.dtypes:
        return False, float("inf")

    worst_diff = 0.0
    for col in left.columns:
        s_left = left.get_column(col)
        s_right = right.get_column(col)
        if s_left.dtype.is_float():
            null_left = s_left.is_null().to_numpy()
            null_right = s_right.is_null().to_numpy()
            if not np.array_equal(null_left, null_right):
                return False, float("inf")
            arr_left = s_left.fill_null(0.0).to_numpy().astype(np.float64, copy=False)
            arr_right = s_right.fill_null(0.0).to_numpy().astype(np.float64, copy=False)
            compatible, col_diff = array_max_diff(arr_left, arr_right)
            if not compatible:
                return False, float("inf")
            finite = ~np.isnan(arr_left) & ~np.isinf(arr_left)
            if np.any(finite) and not np.allclose(
                arr_left[finite], arr_right[finite], rtol=rtol, atol=atol
            ):
                return False, max(worst_diff, col_diff)
            worst_diff = max(worst_diff, col_diff)
        else:
            if not s_left.equals(s_right, null_equal=True):
                return False, float("inf")

    return True, worst_diff


def build_validated_features(
    pipeline: WhiteBoxPipeline,
    raw: pl.DataFrame,
    train_idx: Sequence[int],
) -> tuple[pl.DataFrame, bool]:
    """Run ``pipeline.build_features`` on isolated copies and report any input mutation."""
    raw_ref = raw.clone()
    raw_work = raw.clone()
    train_ref = list(train_idx)
    train_work = list(train_idx)

    features = pipeline.build_features(raw_work, train_work)
    if features.height != raw.height:
        msg = (
            f"build_features returned {features.height} rows, expected raw row count {raw.height}."
        )
        raise ValueError(msg)

    raw_unchanged, _ = frames_close(raw_ref, raw_work, atol=0.0, rtol=0.0)
    idx_unchanged = train_work == train_ref
    mutated = (not raw_unchanged) or (not idx_unchanged)
    return features, mutated


def _run_validated_predict(
    pipeline: WhiteBoxPipeline,
    features: pl.DataFrame,
    target: NDArray[np.float64],
    train_idx: Sequence[int],
    test_idx: Sequence[int],
) -> tuple[NDArray[np.float64], bool]:
    """Run ``pipeline.fit_predict`` on isolated copies and report any input mutation."""
    feat_ref = features.clone()
    feat_work = features.clone()
    target_ref = np.array(target, dtype=np.float64, copy=True)
    target_work = np.array(target, dtype=np.float64, copy=True)
    train_work = list(train_idx)
    test_work = list(test_idx)

    preds = np.asarray(
        pipeline.fit_predict(feat_work, target_work, train_work, test_work),
        dtype=np.float64,
    )
    if preds.shape != (len(test_idx),):
        msg = f"fit_predict returned shape {preds.shape}, expected ({len(test_idx)},)."
        raise ValueError(msg)

    feat_unchanged, _ = frames_close(feat_ref, feat_work, atol=0.0, rtol=0.0)
    target_ok, target_diff = array_max_diff(target_ref, target_work)
    mutated = (
        (not feat_unchanged)
        or (not target_ok)
        or target_diff > 0.0
        or train_work != list(train_idx)
        or test_work != list(test_idx)
    )
    return preds, mutated


def check_pipeline_determinism(
    pipeline: WhiteBoxPipeline,
    raw: pl.DataFrame,
    train_idx: Sequence[int],
    test_idx: Sequence[int],
    *,
    atol: float = 1e-12,
    rtol: float = 0.0,
) -> DeterminismCheckResult:
    """Verify twice-run determinism and zero input mutation for a white-box pipeline."""
    train_t, test_t = validate_pipeline_inputs(pipeline.spec, raw, train_idx, test_idx)
    target_arr = raw.get_column(pipeline.spec.target_col).to_numpy().astype(np.float64, copy=True)

    feat_1, mut_f1 = build_validated_features(pipeline, raw, train_t)
    feat_2, mut_f2 = build_validated_features(pipeline, raw, train_t)
    feats_equal, max_feat_diff = frames_close(feat_1, feat_2, atol=atol, rtol=rtol)

    pred_1, mut_p1 = _run_validated_predict(pipeline, feat_1, target_arr, train_t, test_t)
    pred_2, mut_p2 = _run_validated_predict(pipeline, feat_1, target_arr, train_t, test_t)
    preds_compat, max_pred_diff = array_max_diff(pred_1, pred_2)
    preds_equal = preds_compat and max_pred_diff <= atol + rtol * float(
        np.max(np.abs(pred_1[np.isfinite(pred_1)])) if np.any(np.isfinite(pred_1)) else 0.0
    )

    mutated_input = mut_f1 or mut_f2 or mut_p1 or mut_p2
    features_differ = not feats_equal
    predictions_differ = not preds_equal
    is_deterministic = (not mutated_input) and (not features_differ) and (not predictions_differ)
    reason = (
        UndetectableReason.NONE
        if is_deterministic
        else UndetectableReason.NONDETERMINISTIC_PIPELINE
    )

    return DeterminismCheckResult(
        is_deterministic=is_deterministic,
        mutated_input=mutated_input,
        features_differ=features_differ,
        predictions_differ=predictions_differ,
        reason_code=reason,
        max_feature_diff=max_feat_diff,
        max_prediction_diff=max_pred_diff,
    )
