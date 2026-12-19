"""White-box leakage detectors: merged L1/L8 lookahead and L2 preprocessing."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl
from numpy.typing import NDArray

from tribunal.leakage.contract import (
    DeterminismCheckResult,
    WhiteBoxPipeline,
    build_validated_features,
    check_pipeline_determinism,
    validate_pipeline_inputs,
)
from tribunal.leakage.models import (
    LeakageOutcome,
    LeakClass,
    LeakStatus,
    UndetectableReason,
)
from tribunal.spec import JsonValue


def _perturb_rows(
    raw: pl.DataFrame,
    cols: Sequence[str],
    row_indices: NDArray[np.intp],
    rng: np.random.Generator,
    scale: float,
    shift_bias: float = 1.0,
) -> pl.DataFrame:
    """Return a copy of ``raw`` with ``cols`` perturbed strictly at ``row_indices``."""
    if row_indices.size == 0:
        return raw.clone()

    updated_cols: list[pl.Series] = []
    for col in cols:
        series = raw.get_column(col)
        if series.dtype.is_float():
            arr = series.fill_null(0.0).to_numpy().astype(np.float64, copy=True)
            finite = arr[np.isfinite(arr)]
            col_scale = max(float(np.std(finite)) if finite.size > 0 else 1.0, 1.0)
            noise = rng.normal(0.0, 1.0, size=row_indices.size)
            delta = col_scale * (scale * shift_bias + noise)
            delta = np.where(np.abs(delta) < col_scale * 0.25, col_scale * 0.5 * shift_bias, delta)
            arr[row_indices] = np.nan_to_num(arr[row_indices], nan=0.0) + delta
            updated_cols.append(pl.Series(col, arr))
        elif series.dtype.is_integer():
            arr_i = series.fill_null(0).to_numpy().astype(np.int64, copy=True)
            delta_i = np.maximum(1, np.abs(arr_i[row_indices])) + int(max(1.0, scale))
            arr_i[row_indices] = arr_i[row_indices] + delta_i
            updated_cols.append(pl.Series(col, arr_i))
        else:
            vals = series.to_list()
            for idx in row_indices:
                vals[int(idx)] = f"__perturbed_{int(rng.integers(1, 1_000_000))}"
            updated_cols.append(pl.Series(col, vals))

    return raw.with_columns(updated_cols)


def _diff_on_rows(
    base: pl.DataFrame,
    perturbed: pl.DataFrame,
    row_indices: Sequence[int],
    *,
    tol: float,
) -> tuple[float, int, list[str]]:
    """Measure feature deviations on ``row_indices``; return (max_diff, affected_rows, cols)."""
    if base.columns != perturbed.columns or base.height != perturbed.height:
        return float("inf"), len(row_indices), list(base.columns)

    idx_arr = np.asarray(tuple(int(i) for i in row_indices), dtype=np.intp)
    if idx_arr.size == 0:
        return 0.0, 0, []

    row_changed = np.zeros(idx_arr.size, dtype=np.bool_)
    triggered_cols: list[str] = []
    worst_diff = 0.0

    for col in base.columns:
        s_a = base.get_column(col)
        s_b = perturbed.get_column(col)
        if s_a.dtype.is_float() or s_a.dtype.is_integer():
            arr_a = s_a.fill_null(0.0).to_numpy().astype(np.float64, copy=False)[idx_arr]
            arr_b = s_b.fill_null(0.0).to_numpy().astype(np.float64, copy=False)[idx_arr]
            null_a = s_a.is_null().to_numpy()[idx_arr]
            null_b = s_b.is_null().to_numpy()[idx_arr]
            nan_a = np.isnan(arr_a)
            nan_b = np.isnan(arr_b)
            mismatch = (null_a != null_b) | (nan_a != nan_b)
            both_num = (~mismatch) & (~nan_a) & (~null_a)
            col_max = 0.0
            if np.any(both_num):
                diffs = np.abs(arr_a[both_num] - arr_b[both_num])
                col_max = float(np.max(diffs))
                num_changed = np.zeros(idx_arr.size, dtype=np.bool_)
                num_changed[both_num] = diffs > tol
                mismatch = mismatch | num_changed
            if np.any(mismatch):
                row_changed = row_changed | mismatch
                triggered_cols.append(col)
                worst_diff = max(worst_diff, float("inf") if np.any(null_a != null_b) else col_max)
        else:
            vals_a = s_a.to_list()
            vals_b = s_b.to_list()
            col_hit = False
            for pos, row_idx in enumerate(idx_arr):
                if vals_a[int(row_idx)] != vals_b[int(row_idx)]:
                    row_changed[pos] = True
                    col_hit = True
            if col_hit:
                triggered_cols.append(col)
                worst_diff = max(worst_diff, 1.0)

    return worst_diff, int(np.sum(row_changed)), triggered_cols


def _ensure_deterministic(
    pipeline: WhiteBoxPipeline,
    raw: pl.DataFrame,
    train_idx: Sequence[int],
    test_idx: Sequence[int],
    *,
    atol: float,
    determinism_result: DeterminismCheckResult | None,
) -> DeterminismCheckResult:
    if determinism_result is not None:
        return determinism_result
    return check_pipeline_determinism(
        pipeline,
        raw,
        train_idx,
        test_idx,
        atol=atol,
    )


def _undetectable_outcome(
    *,
    detector_id: str,
    leak_class: LeakClass,
    reason_code: UndetectableReason,
    evidence: dict[str, JsonValue],
    parameters: dict[str, JsonValue],
    seed: int,
) -> LeakageOutcome:
    return LeakageOutcome(
        detector_id=detector_id,
        leak_class=leak_class,
        status=LeakStatus.UNDETECTABLE,
        reason_code=reason_code,
        evidence=evidence,
        parameters=parameters,
        seed=seed,
    )


def detect_lookahead(
    pipeline: WhiteBoxPipeline,
    raw: pl.DataFrame,
    train_idx: Sequence[int],
    test_idx: Sequence[int],
    *,
    k_samples: int = 10,
    tol: float = 1e-9,
    perturbation_scale: float = 5.0,
    seed: int = 0,
    determinism_result: DeterminismCheckResult | None = None,
    base_features: pl.DataFrame | None = None,
) -> LeakageOutcome:
    """Detect L1 target lookahead (Probe A) and L8 input lookahead (Probe B) empirically."""
    if k_samples < 1:
        msg = f"k_samples must be at least 1, got {k_samples}."
        raise ValueError(msg)

    params: dict[str, JsonValue] = {
        "k_samples": k_samples,
        "tol": tol,
        "perturbation_scale": perturbation_scale,
    }
    train_t, test_t = validate_pipeline_inputs(pipeline.spec, raw, train_idx, test_idx)
    det = _ensure_deterministic(
        pipeline,
        raw,
        train_t,
        test_t,
        atol=max(tol * 1e-3, 1e-12),
        determinism_result=determinism_result,
    )
    if not det.is_deterministic:
        return _undetectable_outcome(
            detector_id="L1_L8",
            leak_class=LeakClass.L1_L8,
            reason_code=det.reason_code,
            evidence={
                "mutated_input": det.mutated_input,
                "features_differ": det.features_differ,
                "predictions_differ": det.predictions_differ,
            },
            parameters=params,
            seed=seed,
        )

    if base_features is not None:
        feat_base = base_features
    else:
        feat_base, mutated_base = build_validated_features(pipeline, raw, train_t)
        if mutated_base:
            return _undetectable_outcome(
                detector_id="L1_L8",
                leak_class=LeakClass.L1_L8,
                reason_code=UndetectableReason.NONDETERMINISTIC_PIPELINE,
                evidence={"mutated_input": True},
                parameters=params,
                seed=seed,
            )

    n_rows = raw.height
    lag = pipeline.spec.availability_lag
    candidate_times = sorted(
        {
            t
            for t in test_t
            if (max(0, t - lag + 1) < n_rows) or (min(t, max(0, t - lag + 1)) < n_rows)
        }
    )
    if not candidate_times:
        return _undetectable_outcome(
            detector_id="L1_L8",
            leak_class=LeakClass.L1_L8,
            reason_code=UndetectableReason.INSUFFICIENT_DATA,
            evidence={"candidate_test_count": 0},
            parameters=params,
            seed=seed,
        )

    rng = np.random.default_rng(seed)
    sample_count = min(k_samples, len(candidate_times))
    chosen_pos = rng.choice(len(candidate_times), size=sample_count, replace=False)
    sampled_times = sorted(candidate_times[int(p)] for p in chosen_pos)

    probe_a_hits = 0
    probe_b_hits = 0
    probe_a_max_diff = 0.0
    probe_b_max_diff = 0.0
    probe_a_cols: set[str] = set()
    probe_b_cols: set[str] = set()

    target_cols = (pipeline.spec.target_col,)
    input_cols = tuple(c for c in pipeline.spec.feature_input_cols if c != pipeline.spec.target_col)

    for t in sampled_times:
        # Probe A: target values at time t (never realized until t + horizon) and beyond.
        start_a = min(t, max(0, t - lag + 1))
        rows_a = np.arange(start_a, n_rows, dtype=np.intp)
        if rows_a.size > 0:
            raw_a = _perturb_rows(raw, target_cols, rows_a, rng, perturbation_scale, shift_bias=1.0)
            feat_a = pipeline.build_features(raw_a, train_t)
            diff_a, changed_a, cols_a = _diff_on_rows(feat_base, feat_a, (t,), tol=tol)
            probe_a_max_diff = max(probe_a_max_diff, diff_a)
            if changed_a > 0:
                probe_a_hits += 1
                probe_a_cols.update(cols_a)

        # Probe B: exogenous/input values strictly inside forbidden region s > t - d.
        start_b = max(0, t - lag + 1)
        rows_b = np.arange(start_b, n_rows, dtype=np.intp)
        if rows_b.size > 0 and input_cols:
            raw_b = _perturb_rows(raw, input_cols, rows_b, rng, perturbation_scale, shift_bias=1.0)
            feat_b = pipeline.build_features(raw_b, train_t)
            diff_b, changed_b, cols_b = _diff_on_rows(feat_base, feat_b, (t,), tol=tol)
            probe_b_max_diff = max(probe_b_max_diff, diff_b)
            if changed_b > 0:
                probe_b_hits += 1
                probe_b_cols.update(cols_b)

    attributed: list[LeakClass] = []
    if probe_a_hits > 0:
        attributed.append(LeakClass.L1)
    if probe_b_hits > 0:
        attributed.append(LeakClass.L8)

    if len(attributed) == 2:
        status = LeakStatus.DETECTED
        reason = "LOOKAHEAD_TARGET_AND_INPUT"
    elif attributed == [LeakClass.L1]:
        status = LeakStatus.DETECTED
        reason = "LOOKAHEAD_TARGET"
    elif attributed == [LeakClass.L8]:
        status = LeakStatus.DETECTED
        reason = "LOOKAHEAD_INPUT"
    else:
        status = LeakStatus.NOT_DETECTED
        reason = "NONE"

    probe_a_col_list: list[JsonValue] = list(sorted(probe_a_cols))
    probe_b_col_list: list[JsonValue] = list(sorted(probe_b_cols))
    return LeakageOutcome(
        detector_id="L1_L8",
        leak_class=LeakClass.L1_L8,
        status=status,
        reason_code=reason,
        attributed_classes=tuple(attributed),
        evidence={
            "sampled_index_count": len(sampled_times),
            "sampled_indices": list(sampled_times),
            "availability_lag": lag,
            "probe_a_hits": probe_a_hits,
            "probe_b_hits": probe_b_hits,
            "probe_a_max_diff": probe_a_max_diff,
            "probe_b_max_diff": probe_b_max_diff,
            "probe_a_triggered_columns": probe_a_col_list,
            "probe_b_triggered_columns": probe_b_col_list,
        },
        parameters=params,
        seed=seed,
    )


def detect_full_data_preprocessing(
    pipeline: WhiteBoxPipeline,
    raw: pl.DataFrame,
    train_idx: Sequence[int],
    test_idx: Sequence[int],
    *,
    k_perturbations: int = 6,
    tol: float = 1e-9,
    perturbation_scale: float = 5.0,
    min_affected_train_fraction: float = 0.10,
    seed: int = 0,
    determinism_result: DeterminismCheckResult | None = None,
    base_features: pl.DataFrame | None = None,
) -> LeakageOutcome:
    """Detect L2 preprocessing leakage where non-training rows affect training features."""
    if k_perturbations < 1:
        msg = f"k_perturbations must be at least 1, got {k_perturbations}."
        raise ValueError(msg)

    params: dict[str, JsonValue] = {
        "k_perturbations": k_perturbations,
        "tol": tol,
        "perturbation_scale": perturbation_scale,
        "min_affected_train_fraction": min_affected_train_fraction,
    }
    train_t, test_t = validate_pipeline_inputs(pipeline.spec, raw, train_idx, test_idx)
    det = _ensure_deterministic(
        pipeline,
        raw,
        train_t,
        test_t,
        atol=max(tol * 1e-3, 1e-12),
        determinism_result=determinism_result,
    )
    if not det.is_deterministic:
        return _undetectable_outcome(
            detector_id="L2",
            leak_class=LeakClass.L2,
            reason_code=det.reason_code,
            evidence={
                "mutated_input": det.mutated_input,
                "features_differ": det.features_differ,
                "predictions_differ": det.predictions_differ,
            },
            parameters=params,
            seed=seed,
        )

    if base_features is not None:
        feat_base = base_features
    else:
        feat_base, mutated_base = build_validated_features(pipeline, raw, train_t)
        if mutated_base:
            return _undetectable_outcome(
                detector_id="L2",
                leak_class=LeakClass.L2,
                reason_code=UndetectableReason.NONDETERMINISTIC_PIPELINE,
                evidence={"mutated_input": True},
                parameters=params,
                seed=seed,
            )

    train_set = set(train_t)
    min_test = min(test_t)
    max_train = max(train_t)
    # Prefer perturbing test_idx rows outside train_idx so purge-gap boundary shifts stay clean.
    non_train = sorted(i for i in test_t if i not in train_set)
    if not non_train:
        non_train = sorted(
            i for i in range(raw.height) if i not in train_set and (i >= min_test or i > max_train)
        )
    if not non_train:
        non_train = sorted(i for i in range(raw.height) if i not in train_set)
    if not non_train:
        return _undetectable_outcome(
            detector_id="L2",
            leak_class=LeakClass.L2,
            reason_code=UndetectableReason.INSUFFICIENT_DATA,
            evidence={"non_train_count": 0},
            parameters=params,
            seed=seed,
        )

    # Check training rows strictly before min_test when available to isolate non-causal leakage.
    target_train_rows = [i for i in train_t if i < min_test]
    if not target_train_rows:
        target_train_rows = list(train_t)

    non_train_arr = np.asarray(non_train, dtype=np.intp)
    rng = np.random.default_rng(seed)
    input_cols = tuple(c for c in pipeline.spec.feature_input_cols if c != pipeline.spec.target_col)
    if not input_cols:
        input_cols = (pipeline.spec.target_col,)

    max_diff = 0.0
    max_affected_frac = 0.0
    hit_count = 0
    triggered_cols: set[str] = set()

    for step in range(k_perturbations):
        if step == 0 or non_train_arr.size <= 2:
            chosen_rows = non_train_arr
        else:
            sub_size = max(1, non_train_arr.size // 2)
            chosen_idx = rng.choice(non_train_arr.size, size=sub_size, replace=False)
            chosen_rows = np.sort(non_train_arr[chosen_idx])

        shift_bias = float(step + 1) if step % 2 == 0 else -float(step + 1)
        raw_pert = _perturb_rows(
            raw,
            input_cols,
            chosen_rows,
            rng,
            perturbation_scale,
            shift_bias=shift_bias,
        )
        feat_pert = pipeline.build_features(raw_pert, train_t)
        diff, affected_rows, cols = _diff_on_rows(feat_base, feat_pert, target_train_rows, tol=tol)
        affected_frac = float(affected_rows) / float(len(target_train_rows))
        max_diff = max(max_diff, diff)
        max_affected_frac = max(max_affected_frac, affected_frac)
        if affected_rows > 0 and affected_frac >= min_affected_train_fraction:
            hit_count += 1
            triggered_cols.update(cols)

    detected = hit_count > 0
    triggered_col_list: list[JsonValue] = list(sorted(triggered_cols))
    return LeakageOutcome(
        detector_id="L2",
        leak_class=LeakClass.L2,
        status=LeakStatus.DETECTED if detected else LeakStatus.NOT_DETECTED,
        reason_code="FULL_DATA_PREPROCESSING" if detected else "NONE",
        evidence={
            "perturbation_count": k_perturbations,
            "hit_count": hit_count,
            "non_train_perturbed_pool_size": len(non_train),
            "checked_train_row_count": len(target_train_rows),
            "max_train_feature_diff": max_diff,
            "max_affected_train_fraction": max_affected_frac,
            "triggered_columns": triggered_col_list,
        },
        parameters=params,
        seed=seed,
    )
