"""Tests for tribunal.splits.cpcv: Combinatorial Purged Cross-Validation."""

from __future__ import annotations

import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tribunal.splits import CombinatorialPurgedCV, CPCVPath, CPCVPlan, CPCVSplit


def test_cpcv_deterministic_splits_and_paths() -> None:
    """CPCV produces exact C(N_g, k) splits, phi paths, and purge/embargo bounds."""
    cv = CombinatorialPurgedCV(n_groups=4, n_test_groups=2, horizon=2, purge=2, embargo=3)
    plan = cv.split(40)

    assert isinstance(plan, CPCVPlan)
    assert len(plan.groups) == 4
    assert len(plan.splits) == math.comb(4, 2) == 6
    assert len(plan.paths) == math.comb(4, 2) * 2 // 4 == 3

    # Split 0 tests groups (0, 1) -> indices [0, 20).
    # Group 0 ends at 10, group 1 ends at 20 -> embargo after group 1 reaches [20, 23).
    # Since h=2 and embargo=3, post-test train starts at 20 + max(2, 3) = 23.
    s0 = plan.splits[0]
    assert isinstance(s0, CPCVSplit)
    assert s0.test_groups == (0, 1)
    assert s0.test_indices == tuple(range(0, 20))
    assert s0.train_indices == tuple(range(23, 40))

    # Split 4 tests groups (1, 3) -> [10, 20) and [30, 40).
    # Group 0 [0, 10) purged before 10 by purge=2 -> [0, 8).
    # Group 2 [20, 30): embargo after group 1 removes [20, 23), purge before group 3 removes
    # [28, 30), keeping [23, 28).
    s4 = plan.splits[4]
    assert s4.test_groups == (1, 3)
    assert s4.train_indices == (0, 1, 2, 3, 4, 5, 6, 7, 23, 24, 25, 26, 27)

    # Every path covers groups 0..3 exactly once.
    for path in plan.paths:
        assert isinstance(path, CPCVPath)
        assert [seg.group_index for seg in path.segments] == [0, 1, 2, 3]
        covered = [idx for seg in path.segments for idx in seg.indices]
        assert covered == list(range(40))


def test_cpcv_validation_errors() -> None:
    """Invalid CPCV parameters raise ValueError."""
    with pytest.raises(ValueError, match="n_groups must be at least 2"):
        CombinatorialPurgedCV(n_groups=1, n_test_groups=1)
    with pytest.raises(ValueError, match="n_test_groups must satisfy"):
        CombinatorialPurgedCV(n_groups=4, n_test_groups=4)
    with pytest.raises(ValueError, match="n_test_groups must satisfy"):
        CombinatorialPurgedCV(n_groups=4, n_test_groups=0)
    with pytest.raises(ValueError, match="horizon must be at least 1"):
        CombinatorialPurgedCV(n_groups=4, n_test_groups=2, horizon=0)
    with pytest.raises(ValueError, match="purge must be at least horizon"):
        CombinatorialPurgedCV(n_groups=4, n_test_groups=2, horizon=3, purge=1)
    with pytest.raises(ValueError, match="embargo must be non-negative"):
        CombinatorialPurgedCV(n_groups=4, n_test_groups=2, horizon=2, embargo=-1)

    cv = CombinatorialPurgedCV(n_groups=5, n_test_groups=2, horizon=1)
    with pytest.raises(ValueError, match="n_samples must be at least n_groups"):
        cv.split(4)


@settings(max_examples=400, deadline=None)
@given(
    n_groups=st.integers(min_value=3, max_value=7),
    data=st.data(),
    horizon=st.integers(min_value=1, max_value=4),
    extra_purge=st.integers(min_value=0, max_value=3),
    embargo=st.integers(min_value=0, max_value=5),
    group_size=st.integers(min_value=8, max_value=20),
)
def test_cpcv_combinatorial_and_leakage_free_properties(
    n_groups: int,
    data: st.DataObject,
    horizon: int,
    extra_purge: int,
    embargo: int,
    group_size: int,
) -> None:
    """Property checks: exact C(N_g, k), group frequency, complete paths, zero overlap."""
    n_test_groups = data.draw(st.integers(min_value=1, max_value=n_groups - 1))
    purge = horizon + extra_purge
    n_samples = n_groups * group_size + data.draw(st.integers(min_value=0, max_value=n_groups - 1))

    cv = CombinatorialPurgedCV(
        n_groups=n_groups,
        n_test_groups=n_test_groups,
        horizon=horizon,
        purge=purge,
        embargo=embargo,
    )
    plan = cv.split(n_samples)

    expected_splits = math.comb(n_groups, n_test_groups)
    expected_phi = math.comb(n_groups - 1, n_test_groups - 1)
    assert len(plan.splits) == expected_splits
    assert len(plan.paths) == expected_phi

    group_counts = [0] * n_groups
    group_bounds = [(g[0], g[-1] + 1) for g in plan.groups]

    for sp in plan.splits:
        assert len(sp.test_groups) == n_test_groups
        for g_idx in sp.test_groups:
            group_counts[g_idx] += 1

        # Verify no train index or label window (i, i+h] overlaps test samples, test labels,
        # pre-test purge, or post-test embargo for any selected test group.
        test_set = set(sp.test_indices)
        for train_idx in sp.train_indices:
            assert train_idx not in test_set
            label_end = train_idx + horizon
            for g_idx in sp.test_groups:
                g_start, g_end = group_bounds[g_idx]
                assert not (g_start - purge <= train_idx < g_start)
                assert not (g_end <= train_idx < g_end + embargo)
                # Label window (train_idx, label_end] cannot touch [g_start, g_end + embargo)
                # and train_idx cannot fall in test label span (g_start, g_end - 1 + horizon].
                if train_idx < g_start:
                    assert label_end < g_start
                else:
                    assert train_idx >= g_end + max(horizon, embargo)

    assert all(count == expected_phi for count in group_counts)

    # Every path covers each group exactly once via valid test splits.
    split_test_groups = {sp.split_index: set(sp.test_groups) for sp in plan.splits}
    for path in plan.paths:
        assert [seg.group_index for seg in path.segments] == list(range(n_groups))
        all_idx = [idx for seg in path.segments for idx in seg.indices]
        assert all_idx == list(range(n_samples))
        for seg in path.segments:
            assert seg.group_index in split_test_groups[seg.split_index]
