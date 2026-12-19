"""Parametric leakage injectors across L1-L8 at clean, low, medium, and high intensities."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl
from numpy.typing import NDArray
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from tribunal.bench.tasks import BenchBundle, BenchIntensity, InjectedBundle
from tribunal.leakage import (
    LeakClass,
    PipelineSpec,
    SelectionLog,
    SelectionTrial,
    UniverseMembership,
    WhiteBoxPipeline,
)
from tribunal.splits import SplitFold, SplitMode, WalkForwardSplitter


class _L1InjectedPipeline:
    """Injects target look-ahead into built features at intensity low/medium/high."""

    def __init__(self, base: WhiteBoxPipeline, intensity: BenchIntensity, seed: int) -> None:
        self._base = base
        self._intensity = intensity
        self._seed = seed
        self.spec: PipelineSpec = base.spec.model_copy(
            update={"name": f"{base.spec.name}__L1_{intensity.value}"}
        )

    def build_features(self, raw: pl.DataFrame, train_idx: Sequence[int]) -> pl.DataFrame:
        feats = self._base.build_features(raw, train_idx)
        target = raw.get_column(self.spec.target_col).to_numpy().astype(np.float64, copy=False)
        n = raw.height
        rng = np.random.default_rng(self._seed + 101)
        tr = np.asarray(tuple(int(i) for i in train_idx), dtype=np.intp)
        scale = max(float(np.std(target[tr])), 1e-4)

        if self._intensity == BenchIntensity.LOW:
            mask = rng.random(n) < 0.25
            leak_col = np.where(mask, 0.25 * (target / scale), rng.normal(0.0, 1.0, size=n))
        elif self._intensity == BenchIntensity.MEDIUM:
            mask = rng.random(n) < 0.60
            shifted = np.roll(target, -1)
            shifted[-1] = target[-1]
            leak_col = np.where(
                mask,
                0.55 * (target / scale) + 0.25 * (shifted / scale),
                rng.normal(0.0, 0.5, size=n),
            )
        else:
            shifted = np.roll(target, -1)
            shifted[-1] = target[-1]
            leak_col = 2.0 * (target / scale) + 0.6 * (shifted / scale)

        return feats.with_columns(pl.Series("leak_target_probe", leak_col))

    def fit_predict(
        self,
        features: pl.DataFrame,
        target: NDArray[np.float64] | pl.Series,
        train_idx: Sequence[int],
        test_idx: Sequence[int],
    ) -> NDArray[np.float64]:
        return self._base.fit_predict(features, target, train_idx, test_idx)


class _L8InjectedPipeline:
    """Injects input/exogenous look-ahead beyond availability_lag at intensity low/med/high."""

    def __init__(self, base: WhiteBoxPipeline, intensity: BenchIntensity, seed: int) -> None:
        self._base = base
        self._intensity = intensity
        self._seed = seed
        self.spec: PipelineSpec = base.spec.model_copy(
            update={"name": f"{base.spec.name}__L8_{intensity.value}"}
        )

    def build_features(self, raw: pl.DataFrame, train_idx: Sequence[int]) -> pl.DataFrame:
        feats = self._base.build_features(raw, train_idx)
        n = raw.height
        d = self.spec.availability_lag
        ret = raw.get_column("ret").to_numpy().astype(np.float64, copy=False)
        ex0 = raw.get_column("exog_0").to_numpy().astype(np.float64, copy=False)
        rng = np.random.default_rng(self._seed + 202)
        step = max(1, 1 if d == 0 else d)
        tr = np.asarray(tuple(int(i) for i in train_idx), dtype=np.intp)
        ret_scale = max(float(np.std(ret[tr])), 1e-4)

        future_ex0 = np.zeros(n, dtype=np.float64)
        if n > step:
            future_ex0[: n - step] = ex0[step:]

        future_ret_sum = np.zeros(n, dtype=np.float64)
        h_span = self.spec.horizon if self._intensity == BenchIntensity.HIGH else 1
        for k in range(1, h_span + 1):
            if n > k:
                future_ret_sum[: n - k] += ret[k:]

        if self._intensity == BenchIntensity.LOW:
            mask = rng.random(n) < 0.25
            leak_col = np.where(mask, future_ex0 + 0.2 * (future_ret_sum / ret_scale), 0.0)
        elif self._intensity == BenchIntensity.MEDIUM:
            mask = rng.random(n) < 0.65
            leak_col = np.where(mask, 0.8 * (future_ret_sum / ret_scale) + 0.3 * future_ex0, 0.0)
        else:
            leak_col = 2.0 * (future_ret_sum / ret_scale) + 0.5 * future_ex0

        return feats.with_columns(pl.Series("leak_future_input", leak_col))

    def fit_predict(
        self,
        features: pl.DataFrame,
        target: NDArray[np.float64] | pl.Series,
        train_idx: Sequence[int],
        test_idx: Sequence[int],
    ) -> NDArray[np.float64]:
        return self._base.fit_predict(features, target, train_idx, test_idx)


class _L2InjectedPipeline:
    """Injects full-data preprocessing leakage in build_features at low/medium/high."""

    def __init__(self, base: WhiteBoxPipeline, intensity: BenchIntensity, seed: int) -> None:
        self._base = base
        self._intensity = intensity
        self._seed = seed
        self.spec: PipelineSpec = base.spec.model_copy(
            update={"name": f"{base.spec.name}__L2_{intensity.value}"}
        )

    def build_features(self, raw: pl.DataFrame, train_idx: Sequence[int]) -> pl.DataFrame:
        feats = self._base.build_features(raw, train_idx)
        mat = feats.to_numpy().astype(np.float64, copy=True)
        n, p = mat.shape
        tr_set = set(int(i) for i in train_idx)
        non_tr = np.asarray([i for i in range(n) if i not in tr_set], dtype=np.intp)

        if self._intensity == BenchIntensity.LOW:
            # Global quantile winsorization on 1 column touches ~10% tail train rows.
            col0 = mat[:, 0]
            q_lo, q_hi = np.quantile(col0, [0.06, 0.94])
            mat[:, 0] = np.clip(col0, q_lo, q_hi)
            return pl.DataFrame({c: mat[:, idx] for idx, c in enumerate(feats.columns)})

        if self._intensity == BenchIntensity.MEDIUM:
            half_non_tr = non_tr[: max(1, non_tr.size // 2)]
            fit_rows = np.concatenate([np.asarray(list(train_idx), dtype=np.intp), half_non_tr])
            cols = slice(0, min(2, p))
            mm = MinMaxScaler()
            mm.fit(mat[fit_rows][:, cols])
            scaled = mm.transform(mat[:, cols])
            mat[:, cols] = scaled
            return pl.DataFrame({c: mat[:, idx] for idx, c in enumerate(feats.columns)})

        scaler = StandardScaler()
        z_all = scaler.fit_transform(mat)
        n_comp = min(3, p)
        pca = PCA(n_components=n_comp, svd_solver="full", random_state=self._seed)
        pcs = pca.fit_transform(z_all)
        out_cols: dict[str, NDArray[np.float64]] = {
            f"full_z_{idx}": z_all[:, idx] for idx in range(p)
        }
        for k in range(n_comp):
            out_cols[f"full_pc_{k}"] = pcs[:, k]
        return pl.DataFrame(out_cols)

    def fit_predict(
        self,
        features: pl.DataFrame,
        target: NDArray[np.float64] | pl.Series,
        train_idx: Sequence[int],
        test_idx: Sequence[int],
    ) -> NDArray[np.float64]:
        return self._base.fit_predict(features, target, train_idx, test_idx)


class _L4FeatureDuplicatePipeline:
    """Injects exact or jittered cross-split feature copies without mutating train features."""

    def __init__(
        self,
        base: WhiteBoxPipeline,
        *,
        src_idx: NDArray[np.intp],
        dst_idx: NDArray[np.intp],
        jitter_scale: float,
        intensity: BenchIntensity,
        seed: int,
    ) -> None:
        self._base = base
        self._src_idx = src_idx
        self._dst_idx = dst_idx
        self._jitter_scale = jitter_scale
        self._seed = seed
        self.spec: PipelineSpec = base.spec.model_copy(
            update={"name": f"{base.spec.name}__L4_{intensity.value}"}
        )

    def build_features(self, raw: pl.DataFrame, train_idx: Sequence[int]) -> pl.DataFrame:
        feats = self._base.build_features(raw, train_idx)
        mat = feats.to_numpy().astype(np.float64, copy=True)
        if self._src_idx.size > 0 and self._dst_idx.size > 0:
            copied = mat[self._src_idx].copy()
            if self._jitter_scale > 0.0:
                rng = np.random.default_rng(self._seed + 404)
                col_std = np.maximum(np.std(mat[list(train_idx)], axis=0), 1e-6)
                noise = rng.normal(0.0, self._jitter_scale, size=copied.shape) * col_std[None, :]
                copied = copied + noise
            mat[self._dst_idx] = copied
        return pl.DataFrame({c: mat[:, idx] for idx, c in enumerate(feats.columns)})

    def fit_predict(
        self,
        features: pl.DataFrame,
        target: NDArray[np.float64] | pl.Series,
        train_idx: Sequence[int],
        test_idx: Sequence[int],
    ) -> NDArray[np.float64]:
        return self._base.fit_predict(features, target, train_idx, test_idx)


def _inject_l3_folds(
    bundle: BenchBundle,
    intensity: BenchIntensity,
) -> tuple[SplitFold, ...]:
    n = bundle.task.length
    init_train = round(n * 0.50)
    test_size = max(60, round(n * 0.15))
    if intensity == BenchIntensity.LOW:
        purge = max(0, bundle.horizon - 1)
        return (
            WalkForwardSplitter(
                mode=SplitMode.EXPANDING,
                initial_train_size=init_train,
                test_size=test_size,
                step=test_size,
                horizon=1,
                purge=max(1, purge) if bundle.horizon > 1 else 0,
                embargo=0,
            ).split(n)
            if bundle.horizon > 1
            else tuple(
                SplitFold(
                    fold_index=f.fold_index,
                    train_indices=tuple(range(0, f.test_indices[0])),
                    test_indices=f.test_indices,
                )
                for f in bundle.folds
            )
        )
    if intensity == BenchIntensity.MEDIUM:
        return tuple(
            SplitFold(
                fold_index=f.fold_index,
                train_indices=tuple(range(0, f.test_indices[0])),
                test_indices=f.test_indices,
            )
            for f in bundle.folds
        )
    # High: unpurged 5-fold blocked CV where train straddles test without purge or embargo.
    blocks = np.array_split(np.arange(n, dtype=np.intp), 5)
    folds: list[SplitFold] = []
    for k in range(5):
        te = tuple(int(i) for i in blocks[k])
        tr = tuple(int(i) for idx, blk in enumerate(blocks) if idx != k for i in blk)
        folds.append(SplitFold(fold_index=k, train_indices=tr, test_indices=te))
    return tuple(folds)


def _inject_l6_folds(
    bundle: BenchBundle,
    intensity: BenchIntensity,
    seed: int,
) -> tuple[SplitFold, ...]:
    n = bundle.task.length
    rng = np.random.default_rng(seed + 606)
    block_size = (
        15 if intensity == BenchIntensity.LOW else 5 if intensity == BenchIntensity.MEDIUM else 1
    )
    indices = np.arange(n, dtype=np.intp)
    blocks = [indices[start : min(n, start + block_size)] for start in range(0, n, block_size)]
    perm = rng.permutation(len(blocks))
    shuffled_blocks = [blocks[int(p)] for p in perm]
    k_folds = 5
    fold_bins: list[list[int]] = [[] for _ in range(k_folds)]
    for b_idx, blk in enumerate(shuffled_blocks):
        fold_bins[b_idx % k_folds].extend(int(i) for i in blk)
    folds: list[SplitFold] = []
    for k in range(k_folds):
        te = tuple(sorted(fold_bins[k]))
        tr = tuple(sorted(i for j in range(k_folds) if j != k for i in fold_bins[j]))
        folds.append(SplitFold(fold_index=k, train_indices=tr, test_indices=te))
    return tuple(folds)


def _inject_l5_selection(
    bundle: BenchBundle,
    intensity: BenchIntensity,
    seed: int,
) -> SelectionLog:
    rng = np.random.default_rng(seed + 505)
    n_trials = (
        3 if intensity == BenchIntensity.LOW else 15 if intensity == BenchIntensity.MEDIUM else 50
    )
    final_idx = bundle.final_eval_idx
    trials: list[SelectionTrial] = []
    best_id = "trial_0"
    best_val = -float("inf")
    for idx in range(n_trials):
        score = float(rng.normal(0.05, 0.25))
        tid = f"test_search_{idx}"
        if score > best_val:
            best_val = score
            best_id = tid
        trials.append(
            SelectionTrial(
                trial_id=tid,
                eval_indices=final_idx,
                metric_value=score,
                config_hash=f"leaky_cfg_{idx}",
            )
        )
    return SelectionLog(selected_trial_id=best_id, trials=tuple(trials))


def _inject_l7_universe(
    bundle: BenchBundle,
    intensity: BenchIntensity,
    seed: int,
) -> tuple[UniverseMembership, ...]:
    rng = np.random.default_rng(seed + 707)
    frac = (
        0.15
        if intensity == BenchIntensity.LOW
        else 0.50
        if intensity == BenchIntensity.MEDIUM
        else 1.0
    )
    delisted = frozenset({"DELISTED_A", "DELISTED_B"})
    drop_flags = rng.random(len(bundle.observed_universe)) < frac
    if not np.any(drop_flags):
        drop_flags[0] = True
    mutated: list[UniverseMembership] = []
    for entry, drop in zip(bundle.observed_universe, drop_flags, strict=True):
        if drop and (entry.universe_ids & delisted):
            mutated.append(
                UniverseMembership(date=entry.date, universe_ids=entry.universe_ids - delisted)
            )
        else:
            mutated.append(entry)
    return tuple(mutated)


def _make_injected(
    clean_bundle: BenchBundle,
    pipeline: WhiteBoxPipeline,
    leak_class: LeakClass | None,
    intensity: BenchIntensity,
    *,
    raw: pl.DataFrame | None = None,
    folds: tuple[SplitFold, ...] | None = None,
    selection_log: SelectionLog | None = None,
    observed_universe: tuple[UniverseMembership, ...] | None = None,
) -> InjectedBundle:
    resolved_folds = folds if folds is not None else clean_bundle.folds
    return InjectedBundle(
        task=clean_bundle.task,
        raw=raw if raw is not None else clean_bundle.raw.clone(),
        folds=resolved_folds,
        final_eval_idx=resolved_folds[-1].test_indices,
        selection_log=selection_log if selection_log is not None else clean_bundle.selection_log,
        observed_universe=(
            observed_universe if observed_universe is not None else clean_bundle.observed_universe
        ),
        reference_history=clean_bundle.reference_history,
        horizon=clean_bundle.horizon,
        pipeline=pipeline,
        injected_class=leak_class,
        intensity=intensity,
    )


def inject_leakage(
    clean_bundle: BenchBundle,
    base_pipeline: WhiteBoxPipeline,
    *,
    leak_class: LeakClass | None,
    intensity: BenchIntensity,
    seed: int = 0,
) -> InjectedBundle:
    """Apply a single parametric leakage injector to a clean task bundle without mutation."""
    if leak_class is None or intensity == BenchIntensity.CLEAN:
        return _make_injected(clean_bundle, base_pipeline, None, BenchIntensity.CLEAN)

    if leak_class == LeakClass.L1:
        return _make_injected(
            clean_bundle, _L1InjectedPipeline(base_pipeline, intensity, seed), leak_class, intensity
        )
    if leak_class == LeakClass.L8:
        return _make_injected(
            clean_bundle, _L8InjectedPipeline(base_pipeline, intensity, seed), leak_class, intensity
        )
    if leak_class == LeakClass.L2:
        return _make_injected(
            clean_bundle, _L2InjectedPipeline(base_pipeline, intensity, seed), leak_class, intensity
        )
    if leak_class == LeakClass.L3:
        return _make_injected(
            clean_bundle,
            base_pipeline,
            leak_class,
            intensity,
            folds=_inject_l3_folds(clean_bundle, intensity),
        )
    if leak_class == LeakClass.L4:
        fold = clean_bundle.folds[-1]
        tr = np.asarray(fold.train_indices, dtype=np.intp)
        te = np.asarray(fold.test_indices, dtype=np.intp)
        frac = (
            0.04
            if intensity == BenchIntensity.LOW
            else 0.08
            if intensity == BenchIntensity.MEDIUM
            else 0.18
        )
        jitter = (
            0.06
            if intensity == BenchIntensity.LOW
            else 0.02
            if intensity == BenchIntensity.MEDIUM
            else 0.0
        )
        n_copy = min(max(3, int(np.ceil(te.size * frac))), tr.size, te.size)
        rng = np.random.default_rng(seed + 404)
        src_idx = np.sort(tr[rng.choice(tr.size, size=n_copy, replace=False)])
        dst_idx = np.sort(te[rng.choice(te.size, size=n_copy, replace=False)])
        target_arr = clean_bundle.raw.get_column(base_pipeline.spec.target_col).to_numpy().copy()
        target_arr[dst_idx] = target_arr[src_idx]
        raw_l4 = clean_bundle.raw.with_columns(pl.Series(base_pipeline.spec.target_col, target_arr))
        pipe_l4 = _L4FeatureDuplicatePipeline(
            base_pipeline,
            src_idx=src_idx,
            dst_idx=dst_idx,
            jitter_scale=jitter,
            intensity=intensity,
            seed=seed,
        )
        return _make_injected(clean_bundle, pipe_l4, leak_class, intensity, raw=raw_l4)
    if leak_class == LeakClass.L5:
        return _make_injected(
            clean_bundle,
            base_pipeline,
            leak_class,
            intensity,
            selection_log=_inject_l5_selection(clean_bundle, intensity, seed),
        )
    if leak_class == LeakClass.L6:
        return _make_injected(
            clean_bundle,
            base_pipeline,
            leak_class,
            intensity,
            folds=_inject_l6_folds(clean_bundle, intensity, seed),
        )
    if leak_class == LeakClass.L7:
        return _make_injected(
            clean_bundle,
            base_pipeline,
            leak_class,
            intensity,
            observed_universe=_inject_l7_universe(clean_bundle, intensity, seed),
        )

    msg = f"Unsupported leak_class for injection: {leak_class!r}."
    raise ValueError(msg)
