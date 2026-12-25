"""Artifact-only leakage detectors: L3, L4, L5, L6, and L7."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Annotated

import numpy as np
import polars as pl
import scipy.stats as stats
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.diagnostic import acorr_ljungbox

from tribunal.leakage.models import (
    LeakageOutcome,
    LeakClass,
    LeakStatus,
    UndetectableReason,
)
from tribunal.spec import JsonValue
from tribunal.splits import CPCVSplit, SplitFold

FoldLike = SplitFold | CPCVSplit | tuple[Sequence[int], Sequence[int]]


class SelectionTrial(BaseModel):
    """Logged trial record describing evaluation indices touched during model selection."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trial_id: str = Field(min_length=1)
    eval_indices: tuple[int, ...] = ()
    metric_value: float | None = None
    config_hash: str | None = None


class SelectionLog(BaseModel):
    """Log of all search/validation trials leading to a final selected model."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    selected_trial_id: str | None = None
    trials: tuple[SelectionTrial, ...] = ()


class UniverseMembership(BaseModel):
    """Observed tradable universe membership at a single date key."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    date: str = Field(min_length=1)
    universe_ids: frozenset[str]


class ReferenceConstituentHistory(BaseModel):
    """Point-in-time historical reference universe constituents keyed by date string."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    as_of_constituents: dict[str, tuple[str, ...]] = Field(default_factory=dict)

    @classmethod
    def from_mappings(
        cls,
        mapping: Mapping[str, Sequence[str] | frozenset[str]],
    ) -> ReferenceConstituentHistory:
        """Build a normalized historical reference map with sorted constituent tuples."""
        normalized = {str(k): tuple(sorted(set(v))) for k, v in sorted(mapping.items())}
        return cls(as_of_constituents=normalized)


def _normalize_folds(
    folds: Sequence[FoldLike],
) -> list[tuple[int, NDArray[np.intp], NDArray[np.intp]]]:
    normalized: list[tuple[int, NDArray[np.intp], NDArray[np.intp]]] = []
    for idx, fold in enumerate(folds):
        if isinstance(fold, tuple):
            tr_seq, te_seq = fold
            fold_idx = idx
        else:
            tr_seq = fold.train_indices
            te_seq = fold.test_indices
            fold_idx = fold.fold_index if isinstance(fold, SplitFold) else fold.split_index
        tr = np.asarray(tuple(int(i) for i in tr_seq), dtype=np.intp)
        te = np.asarray(tuple(int(i) for i in te_seq), dtype=np.intp)
        normalized.append((fold_idx, tr, te))
    return normalized


def _row_hashes(matrix: NDArray[np.float64]) -> list[bytes]:
    """Compute canonical per-row hashes normalizing -0.0 and NaN representations."""
    canonical = np.where(matrix == 0.0, 0.0, matrix)
    hashes: list[bytes] = []
    for row in canonical:
        hashes.append(hashlib.blake2b(row.tobytes(), digest_size=16).digest())
    return hashes


def detect_overlapping_label_windows(
    folds: Sequence[FoldLike],
    *,
    horizon: Annotated[int, Field(ge=1)] = 1,
    seed: int = 0,
) -> LeakageOutcome:
    """Detect L3 overlapping label windows across train/test splits (deterministic)."""
    if horizon < 1:
        msg = f"horizon must be at least 1, got {horizon}."
        raise ValueError(msg)

    norm_folds = _normalize_folds(folds)
    if not norm_folds:
        return LeakageOutcome(
            detector_id="L3",
            leak_class=LeakClass.L3,
            status=LeakStatus.UNDETECTABLE,
            reason_code=UndetectableReason.INSUFFICIENT_DATA,
            deterministic_by_construction=True,
            evidence={"fold_count": 0},
            parameters={"horizon": horizon},
            seed=seed,
        )

    overlapping_folds: list[JsonValue] = []
    total_overlapping_train_rows = 0
    non_empty_folds = 0

    for fold_idx, tr, te in norm_folds:
        if tr.size == 0 or te.size == 0:
            continue
        non_empty_folds += 1
        te_sorted = np.sort(te)
        pos = np.searchsorted(te_sorted, tr)
        dist = np.full(tr.shape, horizon + 1, dtype=np.int64)
        right_mask = pos < te_sorted.size
        if np.any(right_mask):
            dist[right_mask] = np.minimum(
                dist[right_mask],
                np.abs(te_sorted[pos[right_mask]] - tr[right_mask]),
            )
        left_mask = pos > 0
        if np.any(left_mask):
            dist[left_mask] = np.minimum(
                dist[left_mask],
                np.abs(tr[left_mask] - te_sorted[pos[left_mask] - 1]),
            )
        overlap_count = int(np.sum(dist <= horizon))
        if overlap_count > 0:
            overlapping_folds.append(fold_idx)
            total_overlapping_train_rows += overlap_count

    if non_empty_folds == 0:
        return LeakageOutcome(
            detector_id="L3",
            leak_class=LeakClass.L3,
            status=LeakStatus.UNDETECTABLE,
            reason_code=UndetectableReason.INSUFFICIENT_DATA,
            deterministic_by_construction=True,
            evidence={"fold_count": len(norm_folds), "non_empty_folds": 0},
            parameters={"horizon": horizon},
            seed=seed,
        )

    detected = total_overlapping_train_rows > 0
    return LeakageOutcome(
        detector_id="L3",
        leak_class=LeakClass.L3,
        status=LeakStatus.DETECTED if detected else LeakStatus.NOT_DETECTED,
        reason_code="OVERLAPPING_LABEL_WINDOWS" if detected else "NONE",
        deterministic_by_construction=True,
        evidence={
            "fold_count": len(norm_folds),
            "overlapping_folds": overlapping_folds,
            "overlapping_train_row_count": total_overlapping_train_rows,
        },
        parameters={"horizon": horizon},
        seed=seed,
    )


def _extract_numeric_matrix(
    features: pl.DataFrame,
    feature_cols: Sequence[str] | None,
) -> tuple[list[str], NDArray[np.float64]]:
    if feature_cols is None:
        cols = [
            c for c, dt in zip(features.columns, features.dtypes, strict=True) if dt.is_numeric()
        ]
    else:
        missing = [c for c in feature_cols if c not in features.columns]
        if missing:
            msg = f"feature_cols not present in DataFrame: {missing}."
            raise ValueError(msg)
        cols = [c for c in feature_cols if features.schema[c].is_numeric()]
    if not cols:
        return [], np.empty((features.height, 0), dtype=np.float64)
    mat = features.select(cols).to_numpy().astype(np.float64, copy=False)
    return cols, mat


def detect_cross_split_duplicates(
    features: pl.DataFrame,
    folds: Sequence[FoldLike],
    *,
    feature_cols: Sequence[str] | None = None,
    nn_quantile: float = 0.005,
    distance_scale: float = 0.45,
    min_near_dup_fraction: float = 0.03,
    min_near_dup_count: int = 3,
    seed: int = 0,
) -> LeakageOutcome:
    """Detect L4 exact hash collisions and standardized nearest-neighbor cross-split copies."""
    norm_folds = _normalize_folds(folds)
    used_cols, raw_mat = _extract_numeric_matrix(features, feature_cols)
    params: dict[str, JsonValue] = {
        "nn_quantile": nn_quantile,
        "distance_scale": distance_scale,
        "min_near_dup_fraction": min_near_dup_fraction,
        "min_near_dup_count": min_near_dup_count,
    }
    if not norm_folds or raw_mat.shape[1] == 0 or features.height < 4:
        return LeakageOutcome(
            detector_id="L4",
            leak_class=LeakClass.L4,
            status=LeakStatus.UNDETECTABLE,
            reason_code=UndetectableReason.INSUFFICIENT_DATA,
            evidence={"fold_count": len(norm_folds), "feature_columns": list(used_cols)},
            parameters=params,
            seed=seed,
        )

    finite_row_mask = np.all(np.isfinite(raw_mat), axis=1)
    row_hashes = _row_hashes(np.nan_to_num(raw_mat, nan=0.0, posinf=0.0, neginf=0.0))

    exact_match_count = 0
    exact_folds: list[JsonValue] = []
    near_match_count = 0
    near_folds: list[JsonValue] = []
    max_near_fraction = 0.0
    evaluated_folds = 0

    for fold_idx, tr, te in norm_folds:
        tr_valid = tr[finite_row_mask[tr]]
        te_valid = te[finite_row_mask[te]]
        if tr_valid.size < 4 or te_valid.size == 0:
            continue

        # Guard against trivially degenerate discrete/constant feature matrices colliding.
        tr_hashes = {row_hashes[int(i)] for i in tr_valid}
        fold_exact = 0
        if len(tr_hashes) >= max(2, tr_valid.size // 4):
            fold_exact = sum(1 for j in te_valid if row_hashes[int(j)] in tr_hashes)
        if fold_exact > 0:
            exact_match_count += fold_exact
            exact_folds.append(fold_idx)

        x_tr = raw_mat[tr_valid]
        x_te = raw_mat[te_valid]
        col_std = np.std(x_tr, axis=0)
        active_cols = col_std > 1e-12
        if not np.any(active_cols):
            continue
        scaler = StandardScaler()
        z_tr = scaler.fit_transform(x_tr[:, active_cols])
        z_te = scaler.transform(x_te[:, active_cols])
        unique_z_tr = np.unique(np.round(z_tr, decimals=12), axis=0)
        if unique_z_tr.shape[0] < 3:
            continue

        dim_norm = float(np.sqrt(float(z_tr.shape[1])))
        nn_in = NearestNeighbors(n_neighbors=2, metric="euclidean", algorithm="brute")
        nn_in.fit(unique_z_tr)
        d_in_all, _ = nn_in.kneighbors(unique_z_tr)
        d_in = d_in_all[:, 1] / dim_norm
        pos_d_in = d_in[d_in > 0.0]
        if pos_d_in.size == 0:
            continue
        evaluated_folds += 1
        ref_dist = float(np.quantile(pos_d_in, nn_quantile)) * distance_scale

        nn_cross = NearestNeighbors(n_neighbors=1, metric="euclidean", algorithm="brute")
        nn_cross.fit(z_tr)
        d_cross_all, _ = nn_cross.kneighbors(z_te)
        d_cross = d_cross_all[:, 0] / dim_norm

        fold_near = int(np.sum(d_cross <= ref_dist))
        fold_frac = float(fold_near) / float(te_valid.size)
        max_near_fraction = max(max_near_fraction, fold_frac)
        if fold_near >= min_near_dup_count and fold_frac >= min_near_dup_fraction:
            near_match_count += fold_near
            near_folds.append(fold_idx)

    if evaluated_folds == 0 and exact_match_count == 0:
        return LeakageOutcome(
            detector_id="L4",
            leak_class=LeakClass.L4,
            status=LeakStatus.UNDETECTABLE,
            reason_code=UndetectableReason.INSUFFICIENT_DATA,
            evidence={"evaluated_folds": 0, "feature_columns": list(used_cols)},
            parameters=params,
            seed=seed,
        )

    if exact_match_count > 0:
        status = LeakStatus.DETECTED
        reason = "EXACT_CROSS_SPLIT_DUPLICATE"
    elif near_match_count > 0:
        status = LeakStatus.DETECTED
        reason = "NEAR_CROSS_SPLIT_DUPLICATE"
    else:
        status = LeakStatus.NOT_DETECTED
        reason = "NONE"

    return LeakageOutcome(
        detector_id="L4",
        leak_class=LeakClass.L4,
        status=status,
        reason_code=reason,
        evidence={
            "evaluated_folds": evaluated_folds,
            "feature_columns": list(used_cols),
            "exact_match_count": exact_match_count,
            "exact_match_folds": exact_folds,
            "near_match_count": near_match_count,
            "near_match_folds": near_folds,
            "max_near_fraction": max_near_fraction,
        },
        parameters=params,
        seed=seed,
    )


def detect_test_set_selection(
    final_eval_idx: Sequence[int],
    selection_log: SelectionLog | None,
    *,
    max_overlapping_trials: int = 1,
    seed: int = 0,
) -> LeakageOutcome:
    """Detect L5 multiple trial evaluation on final test indices (deterministic)."""
    params: dict[str, JsonValue] = {"max_overlapping_trials": max_overlapping_trials}
    if selection_log is None or not selection_log.trials:
        return LeakageOutcome(
            detector_id="L5",
            leak_class=LeakClass.L5,
            status=LeakStatus.UNDETECTABLE,
            reason_code=UndetectableReason.NO_SELECTION_LOG,
            deterministic_by_construction=True,
            evidence={"trial_count": 0},
            parameters=params,
            seed=seed,
        )

    final_set = frozenset(int(i) for i in final_eval_idx)
    if not final_set:
        return LeakageOutcome(
            detector_id="L5",
            leak_class=LeakClass.L5,
            status=LeakStatus.UNDETECTABLE,
            reason_code=UndetectableReason.INSUFFICIENT_DATA,
            deterministic_by_construction=True,
            evidence={"final_eval_count": 0},
            parameters=params,
            seed=seed,
        )

    overlapping_trial_count = 0
    unselected_overlapping_count = 0
    overlapping_index_count = 0
    selected_id = selection_log.selected_trial_id

    for trial in selection_log.trials:
        overlap = final_set.intersection(int(i) for i in trial.eval_indices)
        if overlap:
            overlapping_trial_count += 1
            overlapping_index_count += len(overlap)
            if selected_id is not None and trial.trial_id != selected_id:
                unselected_overlapping_count += 1

    detected = (overlapping_trial_count > max_overlapping_trials) or (
        unselected_overlapping_count > 0
    )
    return LeakageOutcome(
        detector_id="L5",
        leak_class=LeakClass.L5,
        status=LeakStatus.DETECTED if detected else LeakStatus.NOT_DETECTED,
        reason_code="TEST_SET_SELECTION" if detected else "NONE",
        deterministic_by_construction=True,
        evidence={
            "total_trials_logged": len(selection_log.trials),
            "final_eval_count": len(final_set),
            "overlapping_trial_count": overlapping_trial_count,
            "unselected_overlapping_count": unselected_overlapping_count,
            "overlapping_index_count": overlapping_index_count,
        },
        parameters=params,
        seed=seed,
    )


def _count_contiguous_runs(indices: NDArray[np.intp]) -> int:
    if indices.size == 0:
        return 0
    sorted_idx = np.unique(indices)
    if sorted_idx.size == 1:
        return 1
    return 1 + int(np.sum(np.diff(sorted_idx) > 1))


def detect_shuffled_cv_dependence(
    target: Sequence[float] | NDArray[np.float64] | pl.Series,
    folds: Sequence[FoldLike],
    *,
    ljung_box_lags: int = 10,
    ljung_box_alpha: float = 0.05,
    max_runs_ratio: float = 0.06,
    min_fragmented_runs: int = 4,
    check_squared_dependence: bool = False,
    seed: int = 0,
) -> LeakageOutcome:
    """Detect L6 shuffled/non-contiguous CV splits on serially dependent target series."""
    y_raw = (
        target.to_numpy().astype(np.float64, copy=False)
        if isinstance(target, pl.Series)
        else np.asarray(target, dtype=np.float64)
    )
    y_finite = y_raw[np.isfinite(y_raw)]
    norm_folds = _normalize_folds(folds)
    params: dict[str, JsonValue] = {
        "ljung_box_lags": ljung_box_lags,
        "ljung_box_alpha": ljung_box_alpha,
        "max_runs_ratio": max_runs_ratio,
        "min_fragmented_runs": min_fragmented_runs,
        "check_squared_dependence": check_squared_dependence,
    }

    if not norm_folds or y_finite.size < 20 or float(np.std(y_finite)) <= 1e-12:
        return LeakageOutcome(
            detector_id="L6",
            leak_class=LeakClass.L6,
            status=LeakStatus.UNDETECTABLE,
            reason_code=UndetectableReason.INSUFFICIENT_DATA,
            evidence={"fold_count": len(norm_folds), "finite_target_count": int(y_finite.size)},
            parameters=params,
            seed=seed,
        )

    eff_lags = max(1, min(ljung_box_lags, y_finite.size // 4))
    lb_df = acorr_ljungbox(y_finite, lags=list(range(1, eff_lags + 1)), return_df=True)
    min_p = float(np.min(lb_df["lb_pvalue"].to_numpy(dtype=np.float64)))
    if check_squared_dependence:
        y_sq = (y_finite - float(np.mean(y_finite))) ** 2
        if float(np.std(y_sq)) > 1e-12:
            lb_sq = acorr_ljungbox(y_sq, lags=list(range(1, eff_lags + 1)), return_df=True)
            min_p = min(min_p, float(np.min(lb_sq["lb_pvalue"].to_numpy(dtype=np.float64))))

    is_dependent = min_p <= ljung_box_alpha

    fragmented_folds: list[JsonValue] = []
    max_observed_runs = 0
    max_observed_ratio = 0.0
    for fold_idx, tr, te in norm_folds:
        if tr.size == 0 or te.size == 0:
            continue
        te_runs = _count_contiguous_runs(te)
        te_ratio = float(te_runs) / float(te.size)
        max_observed_runs = max(max_observed_runs, te_runs)
        max_observed_ratio = max(max_observed_ratio, te_ratio)
        if te_runs >= min_fragmented_runs and te_ratio >= max_runs_ratio:
            fragmented_folds.append(fold_idx)

    detected = bool(is_dependent and fragmented_folds)
    return LeakageOutcome(
        detector_id="L6",
        leak_class=LeakClass.L6,
        status=LeakStatus.DETECTED if detected else LeakStatus.NOT_DETECTED,
        reason_code="SHUFFLED_TEMPORAL_FOLD" if detected else "NONE",
        evidence={
            "fold_count": len(norm_folds),
            "effective_lags": eff_lags,
            "ljung_box_min_p": min_p,
            "is_dependent": is_dependent,
            "fragmented_folds": fragmented_folds,
            "max_observed_test_runs": max_observed_runs,
            "max_observed_runs_ratio": max_observed_ratio,
        },
        parameters=params,
        seed=seed,
    )


def detect_survivorship_universe(
    observed: Sequence[UniverseMembership],
    reference_history: ReferenceConstituentHistory | None,
    *,
    seed: int = 0,
) -> LeakageOutcome:
    """Detect L7 survivorship exclusions or look-ahead asset inclusions against reference map."""
    if reference_history is None or not reference_history.as_of_constituents:
        return LeakageOutcome(
            detector_id="L7",
            leak_class=LeakClass.L7,
            status=LeakStatus.UNDETECTABLE,
            reason_code=UndetectableReason.NO_REFERENCE_HISTORY,
            deterministic_by_construction=True,
            evidence={"observed_date_count": len(observed), "checked_date_count": 0},
            parameters={},
            seed=seed,
        )

    if not observed:
        return LeakageOutcome(
            detector_id="L7",
            leak_class=LeakClass.L7,
            status=LeakStatus.UNDETECTABLE,
            reason_code=UndetectableReason.INSUFFICIENT_DATA,
            deterministic_by_construction=True,
            evidence={"observed_date_count": 0, "checked_date_count": 0},
            parameters={},
            seed=seed,
        )

    ref_map = reference_history.as_of_constituents
    checked_dates = 0
    unmatched_dates = 0
    mismatched_dates = 0
    missing_delisted_instances = 0
    future_included_instances = 0

    for entry in observed:
        if entry.date not in ref_map:
            unmatched_dates += 1
            continue
        checked_dates += 1
        ref_set = frozenset(ref_map[entry.date])
        missing_count = len(ref_set - entry.universe_ids)
        extra_count = len(entry.universe_ids - ref_set)
        if missing_count > 0 or extra_count > 0:
            mismatched_dates += 1
            missing_delisted_instances += missing_count
            future_included_instances += extra_count

    if checked_dates == 0:
        return LeakageOutcome(
            detector_id="L7",
            leak_class=LeakClass.L7,
            status=LeakStatus.UNDETECTABLE,
            reason_code=UndetectableReason.NO_REFERENCE_HISTORY,
            deterministic_by_construction=True,
            evidence={
                "observed_date_count": len(observed),
                "checked_date_count": 0,
                "unmatched_date_count": unmatched_dates,
            },
            parameters={},
            seed=seed,
        )

    detected = mismatched_dates > 0
    return LeakageOutcome(
        detector_id="L7",
        leak_class=LeakClass.L7,
        status=LeakStatus.DETECTED if detected else LeakStatus.NOT_DETECTED,
        reason_code="SURVIVORSHIP_BIAS" if detected else "NONE",
        deterministic_by_construction=True,
        evidence={
            "observed_date_count": len(observed),
            "checked_date_count": checked_dates,
            "unmatched_date_count": unmatched_dates,
            "mismatched_date_count": mismatched_dates,
            "missing_delisted_instances": missing_delisted_instances,
            "future_included_instances": future_included_instances,
        },
        parameters={},
        seed=seed,
    )


def wilson_interval(successes: int, total: int, *, confidence: float = 0.95) -> tuple[float, float]:
    """Compute Wilson score confidence interval (low, high) for a binomial proportion."""
    if total <= 0:
        return 0.0, 0.0
    z = float(stats.norm.ppf(1.0 - (1.0 - confidence) / 2.0))
    p = float(successes) / float(total)
    n = float(total)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * float(np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n))) / denom
    return max(0.0, center - half), min(1.0, center + half)
