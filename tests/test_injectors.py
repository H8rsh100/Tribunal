"""Tests for all 8 leakage class injectors across intensities and optimistic bias checks."""

from __future__ import annotations

import numpy as np

from tribunal.bench import (
    BenchIntensity,
    build_clean_pipeline,
    generate_synthetic_dataset,
    generate_task_grid,
    inject_leakage,
)
from tribunal.leakage import LeakClass, LeakStatus, check_pipeline_determinism


def _directional_accuracy(preds: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean((preds > 0.0) == (target > 0.0)))


def test_all_eight_classes_inject_clean_bundles_and_determinism() -> None:
    """Every (LeakClass, BenchIntensity) produces a deterministic bundle preserving contract."""
    zero_task = next(t for t in generate_task_grid() if t.signal == 0.0 and t.horizon == 1)
    clean_bundle = generate_synthetic_dataset(zero_task)

    classes = (
        LeakClass.L1,
        LeakClass.L2,
        LeakClass.L3,
        LeakClass.L4,
        LeakClass.L5,
        LeakClass.L6,
        LeakClass.L7,
        LeakClass.L8,
    )
    for leak_cls in classes:
        for intensity in (BenchIntensity.LOW, BenchIntensity.MEDIUM, BenchIntensity.HIGH):
            base_pipe = build_clean_pipeline(
                "logistic", horizon=zero_task.horizon, seed=zero_task.seed
            )
            injected = inject_leakage(
                clean_bundle,
                base_pipe,
                leak_class=leak_cls,
                intensity=intensity,
                seed=99,
            )
            fold = injected.folds[-1]
            det = check_pipeline_determinism(
                injected.pipeline, injected.raw, fold.train_indices, fold.test_indices
            )
            assert det.is_deterministic is True, f"{leak_cls} {intensity} broke determinism"
            assert injected.injected_class == leak_cls
            assert injected.intensity == intensity


def test_high_intensity_injectors_produce_optimistic_bias_on_zero_signal() -> None:
    """High-intensity lookahead, duplication, and selection inflate OOS scores on signal=0."""
    zero_tasks = [t for t in generate_task_grid() if t.signal == 0.0 and t.horizon == 1][:4]

    clean_pca_accs: list[float] = []
    clean_lgbm_accs: list[float] = []
    l1_accs: list[float] = []
    l8_accs: list[float] = []
    l4_accs: list[float] = []
    l5_best_sharpes: list[float] = []
    l5_clean_sharpes: list[float] = []

    for task in zero_tasks:
        bundle = generate_synthetic_dataset(task)
        fold = bundle.folds[-1]
        y_all = bundle.raw.get_column("target").to_numpy()
        y_te = y_all[list(fold.test_indices)]

        pca_pipe = build_clean_pipeline("pca_ridge", horizon=task.horizon, seed=task.seed)
        f_clean_pca = pca_pipe.build_features(bundle.raw, fold.train_indices)
        p_clean_pca = pca_pipe.fit_predict(
            f_clean_pca, y_all, fold.train_indices, fold.test_indices
        )
        clean_pca_accs.append(_directional_accuracy(p_clean_pca, y_te))

        lgbm_pipe = build_clean_pipeline("lightgbm", horizon=task.horizon, seed=task.seed)
        f_clean_lgbm = lgbm_pipe.build_features(bundle.raw, fold.train_indices)
        p_clean_lgbm = lgbm_pipe.fit_predict(
            f_clean_lgbm, y_all, fold.train_indices, fold.test_indices
        )
        clean_lgbm_accs.append(_directional_accuracy(p_clean_lgbm, y_te))

        b_l1 = inject_leakage(
            bundle,
            build_clean_pipeline("pca_ridge", horizon=task.horizon, seed=task.seed),
            leak_class=LeakClass.L1,
            intensity=BenchIntensity.HIGH,
            seed=17,
        )
        f_l1 = b_l1.pipeline.build_features(b_l1.raw, b_l1.folds[-1].train_indices)
        p_l1 = b_l1.pipeline.fit_predict(
            f_l1,
            b_l1.raw.get_column("target").to_numpy(),
            b_l1.folds[-1].train_indices,
            b_l1.folds[-1].test_indices,
        )
        l1_accs.append(
            _directional_accuracy(
                p_l1, b_l1.raw.get_column("target").to_numpy()[list(b_l1.folds[-1].test_indices)]
            )
        )

        b_l8 = inject_leakage(
            bundle,
            build_clean_pipeline("pca_ridge", horizon=task.horizon, seed=task.seed),
            leak_class=LeakClass.L8,
            intensity=BenchIntensity.HIGH,
            seed=17,
        )
        f_l8 = b_l8.pipeline.build_features(b_l8.raw, b_l8.folds[-1].train_indices)
        p_l8 = b_l8.pipeline.fit_predict(
            f_l8,
            b_l8.raw.get_column("target").to_numpy(),
            b_l8.folds[-1].train_indices,
            b_l8.folds[-1].test_indices,
        )
        l8_accs.append(
            _directional_accuracy(
                p_l8, b_l8.raw.get_column("target").to_numpy()[list(b_l8.folds[-1].test_indices)]
            )
        )

        b_l4 = inject_leakage(
            bundle,
            build_clean_pipeline("lightgbm", horizon=task.horizon, seed=task.seed),
            leak_class=LeakClass.L4,
            intensity=BenchIntensity.HIGH,
            seed=17,
        )
        f_l4 = b_l4.pipeline.build_features(b_l4.raw, b_l4.folds[-1].train_indices)
        p_l4 = b_l4.pipeline.fit_predict(
            f_l4,
            b_l4.raw.get_column("target").to_numpy(),
            b_l4.folds[-1].train_indices,
            b_l4.folds[-1].test_indices,
        )
        l4_accs.append(
            _directional_accuracy(
                p_l4, b_l4.raw.get_column("target").to_numpy()[list(b_l4.folds[-1].test_indices)]
            )
        )

        b_l5 = inject_leakage(
            bundle,
            build_clean_pipeline("pca_ridge", horizon=task.horizon, seed=task.seed),
            leak_class=LeakClass.L5,
            intensity=BenchIntensity.HIGH,
            seed=17,
        )
        clean_vals = [
            t.metric_value for t in bundle.selection_log.trials if t.metric_value is not None
        ]
        leaky_vals = [
            t.metric_value for t in b_l5.selection_log.trials if t.metric_value is not None
        ]
        l5_clean_sharpes.append(clean_vals[-1])
        l5_best_sharpes.append(max(leaky_vals))

    assert float(np.mean(l1_accs)) > float(np.mean(clean_pca_accs)) + 0.25
    assert float(np.mean(l8_accs)) > float(np.mean(clean_pca_accs)) + 0.15
    assert float(np.mean(l4_accs)) > float(np.mean(clean_lgbm_accs)) + 0.02
    assert float(np.mean(l5_best_sharpes)) > float(np.mean(l5_clean_sharpes)) + 0.10
    assert LeakStatus.NOT_DETECTED.value == "NOT_DETECTED"
