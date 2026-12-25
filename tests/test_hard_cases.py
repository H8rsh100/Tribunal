"""Tests for Section 2.3 hard-negative clean control pipelines N1 through N6."""

from __future__ import annotations

import numpy as np

from tribunal.bench import (
    HARD_NEGATIVE_NAMES,
    HARD_POSITIVE_NAMES,
    BenchPartition,
    build_hard_negative_bundle,
    build_hard_positive_bundle,
    generate_synthetic_dataset,
    generate_task_grid,
)
from tribunal.leakage import (
    LeakStatus,
    UndetectableReason,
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


def test_stress_cells_p1_to_p5_contract_and_p3_undetectable() -> None:
    """Stress cells P1..P5 preserve WhiteBoxPipeline contract and P3 fails determinism."""
    dev_tasks = [t for t in generate_task_grid() if t.partition == BenchPartition.DEV]
    task = next(t for t in dev_tasks if t.horizon == 1 and t.length == 750)
    base = generate_synthetic_dataset(task)
    assert HARD_POSITIVE_NAMES == ("P1", "P2", "P3", "P4", "P5")

    for name in HARD_POSITIVE_NAMES:
        bundle = build_hard_positive_bundle(base, name, seed=task.seed)
        fold = bundle.folds[-1]
        det = check_pipeline_determinism(
            bundle.pipeline,
            bundle.raw,
            fold.train_indices,
            fold.test_indices,
        )
        out_la = detect_lookahead(
            bundle.pipeline,
            bundle.raw,
            fold.train_indices,
            fold.test_indices,
            k_samples=50,
            seed=task.seed,
            determinism_result=det,
        )
        out_l2 = detect_full_data_preprocessing(
            bundle.pipeline,
            bundle.raw,
            fold.train_indices,
            fold.test_indices,
            k_perturbations=20,
            seed=task.seed,
            determinism_result=det,
        )
        if name == "P3":
            assert det.is_deterministic is False
            assert out_la.status == LeakStatus.UNDETECTABLE
            assert out_la.reason_code == UndetectableReason.NONDETERMINISTIC_PIPELINE
            assert out_l2.status == LeakStatus.UNDETECTABLE
            assert out_l2.reason_code == UndetectableReason.NONDETERMINISTIC_PIPELINE
        else:
            assert det.is_deterministic is True, f"{name} must stay deterministic"
            if name in ("P1", "P4"):
                assert out_la.status == LeakStatus.DETECTED
            if name == "P5":
                assert out_l2.status == LeakStatus.DETECTED or out_la.status == LeakStatus.DETECTED
