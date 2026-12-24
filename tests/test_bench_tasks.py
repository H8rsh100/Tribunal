"""Tests for synthetic financial task generation, 30/70 split, and 4 clean templates."""

from __future__ import annotations

import numpy as np

from tribunal.bench import (
    CLEAN_TEMPLATE_NAMES,
    BenchPartition,
    build_clean_pipeline,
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


def test_task_grid_has_deterministic_30_70_partition_and_required_dimensions() -> None:
    """Task grid spans >=300 tasks, lengths, horizons, signal=0.0, and preserves prior splits."""
    tasks_a = generate_task_grid()
    tasks_b = generate_task_grid()
    assert tasks_a == tasks_b
    assert len(tasks_a) >= 300

    dev = [t for t in tasks_a if t.partition == BenchPartition.DEV]
    held_out = [t for t in tasks_a if t.partition == BenchPartition.HELD_OUT]
    assert len(dev) >= 80
    assert len(held_out) >= 200
    dev_ratio = len(dev) / len(tasks_a)
    assert 0.20 <= dev_ratio <= 0.40

    # Prior 72-task (replicates=4) task IDs must keep identical partition assignments.
    legacy_tasks = generate_task_grid(replicates=4)
    current_map = {t.task_id: t.partition for t in tasks_a}
    for old_task in legacy_tasks:
        assert current_map.get(old_task.task_id) == old_task.partition

    assert {t.length for t in tasks_a} == {750, 1500, 3000}
    assert {t.horizon for t in tasks_a} == {1, 5}
    assert 0.0 in {t.signal for t in tasks_a}


def test_synthetic_dataset_deterministic_and_zero_leakage_across_all_clean_templates() -> None:
    """Generated dataset is reproducible and all 4 clean templates pass all leakage detectors."""
    task = generate_task_grid()[0]
    bundle_1 = generate_synthetic_dataset(task)
    bundle_2 = generate_synthetic_dataset(task)
    assert bundle_1.raw.equals(bundle_2.raw)
    assert bundle_1.folds == bundle_2.folds

    fold = bundle_1.folds[-1]
    assert len(CLEAN_TEMPLATE_NAMES) == 4
    for template_name in CLEAN_TEMPLATE_NAMES:
        pipe = build_clean_pipeline(template_name, horizon=task.horizon, seed=task.seed)
        det = check_pipeline_determinism(pipe, bundle_1.raw, fold.train_indices, fold.test_indices)
        assert det.is_deterministic is True, f"{template_name} failed determinism"

        features = pipe.build_features(bundle_1.raw.clone(), fold.train_indices)
        target_arr = bundle_1.raw.get_column(pipe.spec.target_col).to_numpy()
        preds = pipe.fit_predict(features, target_arr, fold.train_indices, fold.test_indices)
        assert preds.shape == (len(fold.test_indices),)
        assert np.all(np.isfinite(preds))

        assert (
            detect_lookahead(
                pipe,
                bundle_1.raw,
                fold.train_indices,
                fold.test_indices,
                seed=1,
                determinism_result=det,
            ).status
            == LeakStatus.NOT_DETECTED
        )
        assert (
            detect_full_data_preprocessing(
                pipe,
                bundle_1.raw,
                fold.train_indices,
                fold.test_indices,
                seed=1,
                determinism_result=det,
            ).status
            == LeakStatus.NOT_DETECTED
        )
        assert detect_overlapping_label_windows(bundle_1.folds, horizon=task.horizon).status == (
            LeakStatus.NOT_DETECTED
        )
        assert detect_cross_split_duplicates(features, (fold,)).status == LeakStatus.NOT_DETECTED
        assert (
            detect_test_set_selection(bundle_1.final_eval_idx, bundle_1.selection_log).status
            == LeakStatus.NOT_DETECTED
        )
        assert detect_shuffled_cv_dependence(target_arr, bundle_1.folds).status == (
            LeakStatus.NOT_DETECTED
        )
        assert (
            detect_survivorship_universe(
                bundle_1.observed_universe, bundle_1.reference_history
            ).status
            == LeakStatus.NOT_DETECTED
        )
