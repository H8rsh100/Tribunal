"""Tests for Section 2.3 hard-negative clean control pipelines N1 through N6."""

from __future__ import annotations

import numpy as np

from tribunal.bench import (
    HARD_NEGATIVE_NAMES,
    BenchPartition,
    build_hard_negative_bundle,
    generate_synthetic_dataset,
    generate_task_grid,
)
from tribunal.leakage import (
    LeakStatus,
    check_pipeline_determinism,
    detect_cross_split_duplicates,
    detect_full_data_preprocessing,
    detect_lookahead,
    detect_overlapping_label_windows,
    detect_shuffled_cv_dependence,
    detect_survivorship_universe,
    detect_test_set_selection,
)


def test_all_hard_negatives_n1_to_n6_stay_not_detected_across_horizons() -> None:
    """Every hard-negative N1..N6 is deterministic and stays NOT_DETECTED on all 7 detectors."""
    dev_tasks = [t for t in generate_task_grid() if t.partition == BenchPartition.DEV]
    task_h1 = next(t for t in dev_tasks if t.horizon == 1 and t.length == 750)
    task_h5 = next(t for t in dev_tasks if t.horizon == 5 and t.length == 1500)
    task_n6_boundary = next(t for t in dev_tasks if t.task_id == "task_L1500_H5_S15_R14_d0362921")

    assert HARD_NEGATIVE_NAMES == ("N1", "N2", "N3", "N4", "N5", "N6")

    for task in (task_h1, task_h5, task_n6_boundary):
        base = generate_synthetic_dataset(task)
        for name in HARD_NEGATIVE_NAMES:
            bundle = build_hard_negative_bundle(base, name, seed=task.seed)
            fold = bundle.folds[-1]
            det = check_pipeline_determinism(
                bundle.pipeline,
                bundle.raw,
                fold.train_indices,
                fold.test_indices,
            )
            assert det.is_deterministic is True, f"{name} broke determinism on {task.task_id}"

            features = bundle.pipeline.build_features(bundle.raw.clone(), fold.train_indices)
            target_arr = bundle.raw.get_column(bundle.pipeline.spec.target_col).to_numpy()
            preds = bundle.pipeline.fit_predict(
                features, target_arr, fold.train_indices, fold.test_indices
            )
            assert preds.shape == (len(fold.test_indices),)
            assert np.all(np.isfinite(preds))

            outcomes = [
                detect_lookahead(
                    bundle.pipeline,
                    bundle.raw,
                    fold.train_indices,
                    fold.test_indices,
                    k_samples=50,
                    seed=task.seed,
                    determinism_result=det,
                    base_features=features,
                ),
                detect_full_data_preprocessing(
                    bundle.pipeline,
                    bundle.raw,
                    fold.train_indices,
                    fold.test_indices,
                    k_perturbations=20,
                    seed=task.seed,
                    determinism_result=det,
                    base_features=features,
                ),
                detect_overlapping_label_windows(bundle.folds, horizon=bundle.horizon),
                detect_cross_split_duplicates(features, (fold,), seed=task.seed),
                detect_test_set_selection(bundle.final_eval_idx, bundle.selection_log),
                detect_shuffled_cv_dependence(target_arr, bundle.folds),
                detect_survivorship_universe(bundle.observed_universe, bundle.reference_history),
            ]
            for out in outcomes:
                assert out.status == LeakStatus.NOT_DETECTED, (
                    f"{name} false-fired {out.detector_id} ({out.reason_code}) "
                    f"on {task.task_id}: {out.evidence}"
                )
