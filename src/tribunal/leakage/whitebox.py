"""White-box leakage detectors: merged L1/L8 lookahead and L2 preprocessing."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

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


@dataclass(frozen=True, slots=True)
class _ColumnCache:
    name: str
    is_float: bool
    is_integer: bool
    null_mask: NDArray[np.bool_] | None
    float_arr: NDArray[np.float64] | None
    int_arr: NDArray[np.int64] | None
    scale: float
    str_vals: list[object] | None


def _prepare_column_cache(raw: pl.DataFrame, cols: Sequence[str]) -> tuple[_ColumnCache, ...]:
    caches: list[_ColumnCache] = []
    for col in cols:
        series = raw.get_column(col)
        has_nulls = series.null_count() > 0
        null_mask = series.is_null().to_numpy() if has_nulls else None
        if series.dtype.is_float():
            arr = series.fill_null(0.0).to_numpy().astype(np.float64, copy=False)
            finite = arr[np.isfinite(arr)]
            col_scale = max(float(np.std(finite)) if finite.size > 0 else 1.0, 1.0)
            caches.append(
                _ColumnCache(
                    name=col,
                    is_float=True,
                    is_integer=False,
                    null_mask=null_mask,
                    float_arr=arr,
                    int_arr=None,
                    scale=col_scale,
                    str_vals=None,
                )
            )
        elif series.dtype.is_integer():
            arr_i = series.fill_null(0).to_numpy().astype(np.int64, copy=False)
            caches.append(
                _ColumnCache(
                    name=col,
                    is_float=False,
                    is_integer=True,
                    null_mask=null_mask,
                    float_arr=None,
                    int_arr=arr_i,
                    scale=1.0,
                    str_vals=None,
                )
            )
        else:
            caches.append(
                _ColumnCache(
                    name=col,
                    is_float=False,
                    is_integer=False,
                    null_mask=null_mask,
                    float_arr=None,
                    int_arr=None,
                    scale=1.0,
                    str_vals=series.to_list(),
                )
            )
    return tuple(caches)


def _perturb_cached(
    raw: pl.DataFrame,
    caches: Sequence[_ColumnCache],
    row_indices: NDArray[np.intp],
    rng: np.random.Generator,
    scale: float,
    shift_bias: float = 1.0,
) -> pl.DataFrame:
    if row_indices.size == 0:
        return raw.clone()

    pert_mask: NDArray[np.bool_] | None = None
    updated_cols: list[pl.Series] = []
    for entry in caches:
        if entry.is_float and entry.float_arr is not None:
            arr = entry.float_arr.copy()
            noise = rng.normal(0.0, 1.0, size=row_indices.size)
            delta = entry.scale * (scale * shift_bias + noise)
            delta = np.where(
                np.abs(delta) < entry.scale * 0.25,
                entry.scale * 0.5 * shift_bias,
                delta,
            )
            arr[row_indices] = np.nan_to_num(arr[row_indices], nan=0.0) + delta
            if entry.null_mask is not None:
                if pert_mask is None:
                    pert_mask = np.zeros(raw.height, dtype=np.bool_)
                    pert_mask[row_indices] = True
                keep_null = entry.null_mask & (~pert_mask)
                if np.any(keep_null):
                    arr[keep_null] = np.nan
            s = pl.Series(entry.name, arr)
            if entry.null_mask is not None and pert_mask is not None:
                keep_null = entry.null_mask & (~pert_mask)
                if np.any(keep_null):
                    s = s.cast(pl.Float64)
                    out_list: list[float | None] = [
                        None if kn else float(v) for v, kn in zip(arr, keep_null, strict=True)
                    ]
                    s = pl.Series(entry.name, out_list, dtype=pl.Float64)
            updated_cols.append(s)
        elif entry.is_integer and entry.int_arr is not None:
            arr_i = entry.int_arr.copy()
            delta_i = np.maximum(1, np.abs(arr_i[row_indices])) + int(max(1.0, scale))
            arr_i[row_indices] = arr_i[row_indices] + delta_i
            updated_cols.append(pl.Series(entry.name, arr_i))
        else:
            assert entry.str_vals is not None
            vals = list(entry.str_vals)
            for idx in row_indices:
                vals[int(idx)] = f"__perturbed_{int(rng.integers(1, 1_000_000))}"
            updated_cols.append(pl.Series(entry.name, vals))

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

    if idx_arr.size == 1:
        row_pos = int(idx_arr[0])
        base_slice = base.slice(row_pos, 1)
        pert_slice = perturbed.slice(row_pos, 1)
        idx_local = np.array([0], dtype=np.intp)
        return _diff_slices(base_slice, pert_slice, idx_local, tol=tol)

    return _diff_slices(base, perturbed, idx_arr, tol=tol)


def _diff_slices(
    base: pl.DataFrame,
    perturbed: pl.DataFrame,
    idx_arr: NDArray[np.intp],
    *,
    tol: float,
) -> tuple[float, int, list[str]]:
    all_num = all(dt.is_float() or dt.is_integer() for dt in base.dtypes)
    if (
        all_num
        and base.dtypes == perturbed.dtypes
        and sum(base.null_count().row(0)) == 0
        and sum(perturbed.null_count().row(0)) == 0
    ):
        mat_a = base.to_numpy().astype(np.float64, copy=False)[idx_arr]
        mat_b = perturbed.to_numpy().astype(np.float64, copy=False)[idx_arr]
        nan_a = np.isnan(mat_a)
        nan_b = np.isnan(mat_b)
        mismatch = nan_a != nan_b
        both_num = (~nan_a) & (~nan_b)
        diffs = np.zeros_like(mat_a)
        diffs[both_num] = np.abs(mat_a[both_num] - mat_b[both_num])
        exceeded = mismatch | (both_num & (diffs > tol))
        if not np.any(exceeded):
            return float(np.max(diffs[both_num])) if np.any(both_num) else 0.0, 0, []
        row_changed = int(np.sum(np.any(exceeded, axis=1)))
        col_mask = np.any(exceeded, axis=0)
        triggered = [col for col, hit in zip(base.columns, col_mask, strict=True) if hit]
        worst = float(np.max(diffs[both_num])) if np.any(both_num) else float("inf")
        return worst, row_changed, triggered

    row_changed_b = np.zeros(idx_arr.size, dtype=np.bool_)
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
            nan_a_col = np.isnan(arr_a)
            nan_b_col = np.isnan(arr_b)
            col_mismatch = (null_a != null_b) | (nan_a_col != nan_b_col)
            both_num_col = (~col_mismatch) & (~nan_a_col) & (~null_a)
            col_max = 0.0
            if np.any(both_num_col):
                col_diffs = np.abs(arr_a[both_num_col] - arr_b[both_num_col])
                col_max = float(np.max(col_diffs))
                num_changed = np.zeros(idx_arr.size, dtype=np.bool_)
                num_changed[both_num_col] = col_diffs > tol
                col_mismatch = col_mismatch | num_changed
            if np.any(col_mismatch):
                row_changed_b = row_changed_b | col_mismatch
                triggered_cols.append(col)
                worst_diff = max(worst_diff, float("inf") if np.any(null_a != null_b) else col_max)
        else:
            vals_a = s_a.to_list()
            vals_b = s_b.to_list()
            col_hit = False
            for pos, row_idx in enumerate(idx_arr):
                if vals_a[int(row_idx)] != vals_b[int(row_idx)]:
                    row_changed_b[pos] = True
                    col_hit = True
            if col_hit:
                triggered_cols.append(col)
                worst_diff = max(worst_diff, 1.0)

    return worst_diff, int(np.sum(row_changed_b)), triggered_cols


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


def _sample_lookahead_times(
    *,
    n_rows: int,
    test_t: tuple[int, ...],
    k_samples: int,
    test_sample_fraction: float,
    rng: np.random.Generator,
) -> tuple[list[int], list[int], list[int], bool, bool]:
    """Select >= test_sample_fraction from test_idx (including start/end) plus uniform rest."""
    test_unique = sorted(set(test_t))
    if not test_unique:
        return [], [], [], False, False

    fold_start = test_unique[0]
    fold_end = test_unique[-1]
    target_total = min(k_samples, n_rows)
    desired_test = min(len(test_unique), max(1, math.ceil(target_total * test_sample_fraction)))

    chosen_test: set[int] = set()
    if desired_test >= 1:
        chosen_test.add(fold_start)
    if desired_test >= 2 and fold_end != fold_start:
        chosen_test.add(fold_end)

    if len(chosen_test) < desired_test:
        rem_test = [t for t in test_unique if t not in chosen_test]
        need = desired_test - len(chosen_test)
        if rem_test:
            picked = rng.choice(len(rem_test), size=min(need, len(rem_test)), replace=False)
            for idx in picked:
                chosen_test.add(rem_test[int(idx)])

    remaining_budget = target_total - len(chosen_test)
    chosen_uniform: set[int] = set()
    if remaining_budget > 0:
        pool = [i for i in range(n_rows) if i not in chosen_test]
        if pool:
            picked_u = rng.choice(len(pool), size=min(remaining_budget, len(pool)), replace=False)
            for idx in picked_u:
                chosen_uniform.add(pool[int(idx)])

    sampled_test_sorted = sorted(chosen_test)
    sampled_uniform_sorted = sorted(chosen_uniform)
    combined = sorted(chosen_test | chosen_uniform)
    return (
        combined,
        sampled_test_sorted,
        sampled_uniform_sorted,
        fold_start in chosen_test,
        fold_end in chosen_test,
    )


def detect_lookahead(
    pipeline: WhiteBoxPipeline,
    raw: pl.DataFrame,
    train_idx: Sequence[int],
    test_idx: Sequence[int],
    *,
    k_samples: int = 50,
    tol: float = 1e-9,
    perturbation_scale: float = 5.0,
    test_sample_fraction: float = 0.5,
    seed: int = 0,
    determinism_result: DeterminismCheckResult | None = None,
    base_features: pl.DataFrame | None = None,
) -> LeakageOutcome:
    """Detect L1 target lookahead (Probe A) and L8 input lookahead (Probe B) empirically."""
    if k_samples < 1:
        msg = f"k_samples must be at least 1, got {k_samples}."
        raise ValueError(msg)
    if not (0.5 <= test_sample_fraction <= 1.0):
        msg = f"test_sample_fraction must satisfy 0.5 <= frac <= 1.0, got {test_sample_fraction}."
        raise ValueError(msg)

    params: dict[str, JsonValue] = {
        "k_samples": k_samples,
        "tol": tol,
        "perturbation_scale": perturbation_scale,
        "test_sample_fraction": test_sample_fraction,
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
    rng = np.random.default_rng(seed)
    sampled_times, sampled_test, sampled_uniform, has_start, has_end = _sample_lookahead_times(
        n_rows=n_rows,
        test_t=test_t,
        k_samples=k_samples,
        test_sample_fraction=test_sample_fraction,
        rng=rng,
    )
    if not sampled_times:
        return _undetectable_outcome(
            detector_id="L1_L8",
            leak_class=LeakClass.L1_L8,
            reason_code=UndetectableReason.INSUFFICIENT_DATA,
            evidence={"candidate_test_count": 0},
            parameters=params,
            seed=seed,
        )

    lag = pipeline.spec.availability_lag
    max_train = max(train_t)
    train_mask = np.zeros(n_rows, dtype=np.bool_)
    train_mask[np.asarray(train_t, dtype=np.intp)] = True

    target_cols = (pipeline.spec.target_col,)
    input_cols = tuple(c for c in pipeline.spec.feature_input_cols if c != pipeline.spec.target_col)
    target_cache = _prepare_column_cache(raw, target_cols)
    input_cache = _prepare_column_cache(raw, input_cols) if input_cols else ()

    probe_a_hits = 0
    probe_b_hits = 0
    probe_a_max_diff = 0.0
    probe_b_max_diff = 0.0
    probe_a_cols: set[str] = set()
    probe_b_cols: set[str] = set()

    for t in sampled_times:
        # When t lies within the training span (<= max_train), perturb only post-training
        # rows (> max_train) so causal windows over prior-fold embargo holes do not shift scalers.
        raw_start_a = min(t, max(0, t - lag + 1))
        start_a = max(raw_start_a, max_train + 1) if t <= max_train else raw_start_a
        rows_a_all = np.arange(start_a, n_rows, dtype=np.intp)
        rows_a = rows_a_all[~train_mask[rows_a_all]]
        if rows_a.size > 0:
            raw_a = _perturb_cached(raw, target_cache, rows_a, rng, perturbation_scale, 1.0)
            feat_a = pipeline.build_features(raw_a, train_t)
            diff_a, changed_a, cols_a = _diff_on_rows(feat_base, feat_a, (t,), tol=tol)
            probe_a_max_diff = max(probe_a_max_diff, diff_a)
            if changed_a > 0:
                probe_a_hits += 1
                probe_a_cols.update(cols_a)

        raw_start_b = max(0, t - lag + 1)
        start_b = max(raw_start_b, max_train + 1) if t <= max_train else raw_start_b
        rows_b_all = np.arange(start_b, n_rows, dtype=np.intp)
        rows_b = rows_b_all[~train_mask[rows_b_all]]
        if rows_b.size > 0 and input_cache:
            raw_b = _perturb_cached(raw, input_cache, rows_b, rng, perturbation_scale, 1.0)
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
            "sampled_test_count": len(sampled_test),
            "sampled_uniform_count": len(sampled_uniform),
            "fold_start_sampled": has_start,
            "fold_end_sampled": has_end,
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
    k_perturbations: int = 20,
    tol: float = 1e-9,
    perturbation_scale: float = 5.0,
    min_affected_train_fraction: float = 0.08,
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

    target_train_rows = [i for i in train_t if i < min_test]
    if not target_train_rows:
        target_train_rows = list(train_t)

    non_train_arr = np.asarray(non_train, dtype=np.intp)
    rng = np.random.default_rng(seed)
    input_cols = tuple(c for c in pipeline.spec.feature_input_cols if c != pipeline.spec.target_col)
    if not input_cols:
        input_cols = (pipeline.spec.target_col,)
    input_cache = _prepare_column_cache(raw, input_cols)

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
        raw_pert = _perturb_cached(
            raw,
            input_cache,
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
