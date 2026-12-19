"""Tests for artifact-only leakage detectors L3, L4, L5, L6, and L7."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from tribunal.leakage import (
    LeakClass,
    LeakStatus,
    ReferenceConstituentHistory,
    SelectionLog,
    SelectionTrial,
    UndetectableReason,
    UniverseMembership,
    detect_cross_split_duplicates,
    detect_overlapping_label_windows,
    detect_shuffled_cv_dependence,
    detect_survivorship_universe,
    detect_test_set_selection,
    wilson_interval,
)
from tribunal.splits import CombinatorialPurgedCV, SplitFold, SplitMode, WalkForwardSplitter


def test_l3_overlapping_label_windows_walk_forward_and_cpcv() -> None:
    """L3 stays clean on properly purged WF/CPCV folds and detects missing purge/embargo."""
    clean_wf = WalkForwardSplitter(
        mode=SplitMode.EXPANDING,
        initial_train_size=100,
        test_size=40,
        horizon=5,
        purge=5,
        embargo=5,
    ).split(260)
    res_wf = detect_overlapping_label_windows(clean_wf, horizon=5)
    assert res_wf.leak_class == LeakClass.L3
    assert res_wf.status == LeakStatus.NOT_DETECTED
    assert res_wf.deterministic_by_construction is True

    clean_cpcv = CombinatorialPurgedCV(
        n_groups=6,
        n_test_groups=2,
        horizon=5,
        purge=5,
        embargo=5,
    ).split(300)
    res_cpcv = detect_overlapping_label_windows(clean_cpcv.splits, horizon=5)
    assert res_cpcv.status == LeakStatus.NOT_DETECTED

    leaky_folds = [
        SplitFold(
            fold_index=0,
            train_indices=tuple(range(0, 100)),
            test_indices=tuple(range(100, 140)),
        )
    ]
    res_leaky = detect_overlapping_label_windows(leaky_folds, horizon=5)
    assert res_leaky.status == LeakStatus.DETECTED
    assert res_leaky.reason_code == "OVERLAPPING_LABEL_WINDOWS"
    assert res_leaky.deterministic_by_construction is True

    res_empty = detect_overlapping_label_windows([], horizon=5)
    assert res_empty.status == LeakStatus.UNDETECTABLE
    assert res_empty.reason_code == UndetectableReason.INSUFFICIENT_DATA


def test_l4_cross_split_exact_and_near_duplicates() -> None:
    """L4 ignores independent features and flags exact or jittered cross-split copies."""
    rng = np.random.default_rng(123)
    n_rows = 400
    cols = {f"f{k}": rng.normal(0.0, 1.0, size=n_rows) for k in range(6)}
    df = pl.DataFrame(cols)
    folds = [
        SplitFold(
            fold_index=0,
            train_indices=tuple(range(0, 280)),
            test_indices=tuple(range(285, 400)),
        )
    ]
    res_clean = detect_cross_split_duplicates(df, folds, seed=7)
    assert res_clean.leak_class == LeakClass.L4
    assert res_clean.status == LeakStatus.NOT_DETECTED

    # Exact duplicate: copy 3 training rows into test block.
    arr = df.to_numpy().copy()
    arr[290:293] = arr[10:13]
    df_exact = pl.DataFrame({f"f{k}": arr[:, k] for k in range(6)})
    res_exact = detect_cross_split_duplicates(df_exact, folds, seed=7)
    assert res_exact.status == LeakStatus.DETECTED
    assert res_exact.reason_code == "EXACT_CROSS_SPLIT_DUPLICATE"

    # Near duplicate: copy 25 train rows into test with tiny jitter.
    arr_near = df.to_numpy().copy()
    jitter = rng.normal(0.0, 0.005, size=(25, 6))
    arr_near[300:325] = arr_near[20:45] + jitter
    df_near = pl.DataFrame({f"f{k}": arr_near[:, k] for k in range(6)})
    res_near = detect_cross_split_duplicates(df_near, folds, seed=7)
    assert res_near.status == LeakStatus.DETECTED
    assert res_near.reason_code == "NEAR_CROSS_SPLIT_DUPLICATE"


def test_l5_test_set_selection_log_rules() -> None:
    """L5 flags multiple trials evaluated on final test indices and UNDETECTABLE without log."""
    final_eval = tuple(range(200, 300))

    res_missing = detect_test_set_selection(final_eval, None)
    assert res_missing.leak_class == LeakClass.L5
    assert res_missing.status == LeakStatus.UNDETECTABLE
    assert res_missing.reason_code == UndetectableReason.NO_SELECTION_LOG
    assert res_missing.deterministic_by_construction is True

    clean_log = SelectionLog(
        selected_trial_id="final_eval",
        trials=(
            SelectionTrial(trial_id="t0", eval_indices=tuple(range(100, 200)), metric_value=0.2),
            SelectionTrial(trial_id="t1", eval_indices=tuple(range(100, 200)), metric_value=0.4),
            SelectionTrial(trial_id="final_eval", eval_indices=final_eval, metric_value=0.35),
        ),
    )
    res_clean = detect_test_set_selection(final_eval, clean_log)
    assert res_clean.status == LeakStatus.NOT_DETECTED

    leaky_log = SelectionLog(
        selected_trial_id="t1",
        trials=(
            SelectionTrial(trial_id="t0", eval_indices=final_eval, metric_value=0.2),
            SelectionTrial(trial_id="t1", eval_indices=final_eval, metric_value=0.6),
        ),
    )
    res_leaky = detect_test_set_selection(final_eval, leaky_log)
    assert res_leaky.status == LeakStatus.DETECTED
    assert res_leaky.reason_code == "TEST_SET_SELECTION"


def test_l6_shuffled_cv_on_dependent_series() -> None:
    """L6 ignores clean WF/CPCV folds and detects shuffled CV when target is dependent."""
    rng = np.random.default_rng(404)
    n_obs = 400
    ar_y = np.zeros(n_obs, dtype=np.float64)
    eps = rng.normal(0.0, 1.0, size=n_obs)
    for t in range(1, n_obs):
        ar_y[t] = 0.55 * ar_y[t - 1] + eps[t]

    clean_wf = WalkForwardSplitter(
        mode=SplitMode.EXPANDING,
        initial_train_size=150,
        test_size=50,
        horizon=1,
    ).split(n_obs)
    res_clean = detect_shuffled_cv_dependence(ar_y, clean_wf)
    assert res_clean.leak_class == LeakClass.L6
    assert res_clean.status == LeakStatus.NOT_DETECTED

    clean_cpcv = CombinatorialPurgedCV(
        n_groups=6,
        n_test_groups=2,
        horizon=1,
    ).split(n_obs)
    res_cpcv = detect_shuffled_cv_dependence(ar_y, clean_cpcv.splits)
    assert res_cpcv.status == LeakStatus.NOT_DETECTED

    perm = rng.permutation(n_obs)
    shuffled_folds = [
        SplitFold(
            fold_index=k,
            train_indices=tuple(
                sorted(int(i) for i in np.concatenate([perm[: k * 80], perm[(k + 1) * 80 :]]))
            ),
            test_indices=tuple(sorted(int(i) for i in perm[k * 80 : (k + 1) * 80])),
        )
        for k in range(5)
    ]
    res_leaky = detect_shuffled_cv_dependence(ar_y, shuffled_folds)
    assert res_leaky.status == LeakStatus.DETECTED
    assert res_leaky.reason_code == "SHUFFLED_TEMPORAL_FOLD"

    # Independent white-noise target should NOT trigger L6 even if shuffled.
    iid_y = rng.normal(0.0, 1.0, size=n_obs)
    res_iid = detect_shuffled_cv_dependence(iid_y, shuffled_folds)
    assert res_iid.status == LeakStatus.NOT_DETECTED


def test_l7_survivorship_universe_membership() -> None:
    """L7 returns UNDETECTABLE without reference history and detects survivor/look-ahead gaps."""
    observed = [
        UniverseMembership(date="2020-01-02", universe_ids=frozenset({"AAPL", "MSFT"})),
        UniverseMembership(date="2021-01-04", universe_ids=frozenset({"AAPL", "MSFT"})),
    ]
    res_no_ref = detect_survivorship_universe(observed, None)
    assert res_no_ref.leak_class == LeakClass.L7
    assert res_no_ref.status == LeakStatus.UNDETECTABLE
    assert res_no_ref.reason_code == UndetectableReason.NO_REFERENCE_HISTORY
    assert res_no_ref.deterministic_by_construction is True

    clean_ref = ReferenceConstituentHistory(
        as_of_constituents={
            "2020-01-02": ("AAPL", "MSFT"),
            "2021-01-04": ("AAPL", "MSFT"),
        }
    )
    res_clean = detect_survivorship_universe(observed, clean_ref)
    assert res_clean.status == LeakStatus.NOT_DETECTED

    survivorship_ref = ReferenceConstituentHistory(
        as_of_constituents={
            "2020-01-02": ("AAPL", "MSFT", "DELISTED_CO"),
            "2021-01-04": ("AAPL",),
        }
    )
    res_leaky = detect_survivorship_universe(observed, survivorship_ref)
    assert res_leaky.status == LeakStatus.DETECTED
    assert res_leaky.reason_code == "SURVIVORSHIP_BIAS"


def test_artifact_detectors_edge_cases_and_wilson_interval() -> None:
    """Cover tuple folds, invalid inputs, degenerate inputs, squared dependence, and Wilson CIs."""
    with pytest.raises(ValueError, match="horizon"):
        detect_overlapping_label_windows([], horizon=0)
    assert (
        detect_overlapping_label_windows([((), (1, 2))], horizon=1).reason_code
        == UndetectableReason.INSUFFICIENT_DATA
    )
    assert detect_overlapping_label_windows([((0, 1), (4, 5))], horizon=1).status == (
        LeakStatus.NOT_DETECTED
    )

    df_const = pl.DataFrame({"c": [1.0] * 12, "tag": ["a"] * 12})
    with pytest.raises(ValueError, match="feature_cols"):
        detect_cross_split_duplicates(df_const, [((0, 1, 2, 3), (8, 9))], feature_cols=("nope",))
    assert (
        detect_cross_split_duplicates(df_const, [((0, 1, 2, 3), (8, 9))]).reason_code
        == UndetectableReason.INSUFFICIENT_DATA
    )
    assert (
        detect_cross_split_duplicates(
            df_const, [((0, 1, 2, 3), (8, 9))], feature_cols=("tag",)
        ).reason_code
        == UndetectableReason.INSUFFICIENT_DATA
    )

    assert (
        detect_test_set_selection(
            (),
            SelectionLog(selected_trial_id="t0", trials=(SelectionTrial(trial_id="t0"),)),
        ).reason_code
        == UndetectableReason.INSUFFICIENT_DATA
    )

    rng = np.random.default_rng(707)
    n = 300
    garch_y = np.zeros(n, dtype=np.float64)
    vol_sq = 0.01
    for t in range(1, n):
        vol_sq = 0.0002 + 0.25 * (garch_y[t - 1] ** 2) + 0.65 * vol_sq
        garch_y[t] = float(np.sqrt(vol_sq) * rng.normal())
    perm = rng.permutation(n)
    shuf = [
        (tuple(int(i) for i in perm[:200]), tuple(int(i) for i in perm[200:])),
    ]
    res_garch = detect_shuffled_cv_dependence(
        pl.Series("y", garch_y),
        shuf,
        check_squared_dependence=True,
    )
    assert res_garch.status == LeakStatus.DETECTED
    assert (
        detect_shuffled_cv_dependence(np.ones(25), shuf).reason_code
        == UndetectableReason.INSUFFICIENT_DATA
    )

    ref = ReferenceConstituentHistory.from_mappings({"2020-01-02": frozenset({"A", "B"})})
    assert detect_survivorship_universe([], ref).reason_code == UndetectableReason.INSUFFICIENT_DATA
    unmatched = [UniverseMembership(date="1999-01-01", universe_ids=frozenset({"A"}))]
    assert (
        detect_survivorship_universe(unmatched, ref).reason_code
        == UndetectableReason.NO_REFERENCE_HISTORY
    )

    assert wilson_interval(0, 0) == (0.0, 0.0)
    lo, hi = wilson_interval(18, 20)
    assert 0.68 <= lo < 0.90 < hi <= 1.0
