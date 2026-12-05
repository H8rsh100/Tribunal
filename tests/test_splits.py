"""Tests for tribunal.splits: expanding and rolling walk-forward with purge and embargo."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tribunal.splits import SplitFold, SplitMode, WalkForwardSplitter


def test_expanding_walk_forward_exact_indices_and_defaults() -> None:
    """Expanding mode uses default purge=horizon and embargo=horizon."""
    splitter = WalkForwardSplitter(
        mode=SplitMode.EXPANDING,
        initial_train_size=10,
        test_size=4,
        step=4,
        horizon=2,
    )
    assert splitter.purge == 2
    assert splitter.embargo == 2

    folds = splitter.split(24)
    assert len(folds) == 3

    # Fold 0: test [10, 14), purge [8, 10) -> train [0, 8), embargo [14, 16)
    assert folds[0].train_indices == (0, 1, 2, 3, 4, 5, 6, 7)
    assert folds[0].test_indices == (10, 11, 12, 13)

    # Fold 1: test [14, 18), purge [12, 14) -> train [0, 12), embargo [18, 20)
    assert folds[1].train_indices == tuple(range(12))
    assert folds[1].test_indices == (14, 15, 16, 17)

    # Fold 2: test [18, 22), purge [16, 18), prior embargoes [14, 16) and [18, 20).
    # For fold 0 embargo [14, 16) with horizon=2, train indices whose (i, i+2] touches [14, 16)
    # are i in {12, 13, 14, 15}, leaving [0, 12).
    assert folds[2].train_indices == tuple(range(12))
    assert folds[2].test_indices == (18, 19, 20, 21)


def test_rolling_walk_forward_window_and_step() -> None:
    """Rolling mode bounds candidate training indices to trailing initial_train_size."""
    splitter = WalkForwardSplitter(
        mode=SplitMode.ROLLING,
        initial_train_size=12,
        test_size=4,
        step=8,
        horizon=2,
        purge=2,
        embargo=2,
    )
    folds = splitter.split(28)
    assert len(folds) == 2

    assert folds[0].train_indices == tuple(range(0, 10))
    assert folds[0].test_indices == (12, 13, 14, 15)

    # Fold 1: test [20, 24), rolling window [8, 20), purged [18, 20), prior embargo [16, 18)
    # with label reach h=2 also excluding {14, 15}.
    assert folds[1].train_indices == (8, 9, 10, 11, 12, 13)
    assert folds[1].test_indices == (20, 21, 22, 23)


def test_splitter_validation_errors() -> None:
    """Invalid splitter configurations raise ValueError."""
    with pytest.raises(ValueError, match="initial_train_size must exceed purge"):
        WalkForwardSplitter(
            mode=SplitMode.EXPANDING,
            initial_train_size=5,
            test_size=3,
            horizon=5,
        )

    with pytest.raises(ValueError, match="purge must be at least horizon"):
        WalkForwardSplitter(
            mode=SplitMode.EXPANDING,
            initial_train_size=10,
            test_size=3,
            horizon=4,
            purge=2,
        )

    with pytest.raises(ValueError, match="embargo must be non-negative"):
        WalkForwardSplitter(
            mode=SplitMode.EXPANDING,
            initial_train_size=10,
            test_size=3,
            horizon=2,
            embargo=-1,
        )

    with pytest.raises(ValueError, match="step must be at least 1"):
        WalkForwardSplitter(
            mode=SplitMode.EXPANDING,
            initial_train_size=10,
            test_size=3,
            step=0,
            horizon=2,
        )

    with pytest.raises(ValueError, match="test_size must be at least 1"):
        WalkForwardSplitter(
            mode=SplitMode.EXPANDING,
            initial_train_size=10,
            test_size=0,
            horizon=2,
        )

    with pytest.raises(ValueError, match="horizon must be at least 1"):
        WalkForwardSplitter(
            mode=SplitMode.EXPANDING,
            initial_train_size=10,
            test_size=3,
            horizon=0,
        )

    splitter = WalkForwardSplitter(
        mode=SplitMode.EXPANDING,
        initial_train_size=10,
        test_size=5,
        horizon=2,
    )
    with pytest.raises(ValueError, match="No folds can be formed"):
        splitter.split(12)


@settings(max_examples=1000, deadline=None)
@given(
    mode=st.sampled_from([SplitMode.EXPANDING, SplitMode.ROLLING]),
    horizon=st.integers(min_value=1, max_value=8),
    extra_purge=st.integers(min_value=0, max_value=6),
    embargo=st.integers(min_value=0, max_value=10),
    train_extra=st.integers(min_value=1, max_value=40),
    test_size=st.integers(min_value=1, max_value=15),
    step=st.integers(min_value=1, max_value=20),
    n_extra=st.integers(min_value=0, max_value=80),
)
def test_walk_forward_purge_embargo_and_order_properties(
    mode: SplitMode,
    horizon: int,
    extra_purge: int,
    embargo: int,
    train_extra: int,
    test_size: int,
    step: int,
    n_extra: int,
) -> None:
    """Property check over 1000+ cases: no label-window leakage or embargo violation."""
    purge = horizon + extra_purge
    initial_train_size = purge + train_extra
    n_samples = initial_train_size + test_size + n_extra

    splitter = WalkForwardSplitter(
        mode=mode,
        initial_train_size=initial_train_size,
        test_size=test_size,
        step=step,
        horizon=horizon,
        purge=purge,
        embargo=embargo,
    )
    folds = splitter.split(n_samples)
    assert len(folds) >= 1

    prior_embargoes: list[range] = []
    prev_test_start = -1
    for fold in folds:
        assert isinstance(fold, SplitFold)
        assert len(fold.train_indices) >= 1
        assert len(fold.test_indices) == test_size

        # Chronological fold ordering and strict increasing indices.
        test_start = fold.test_indices[0]
        test_end = fold.test_indices[-1] + 1
        assert test_start > prev_test_start
        prev_test_start = test_start
        assert fold.test_indices == tuple(range(test_start, test_end))
        assert list(fold.train_indices) == sorted(fold.train_indices)
        assert len(set(fold.train_indices)) == len(fold.train_indices)

        # In expanding and rolling walk-forward, all train indices precede test_start - purge.
        assert max(fold.train_indices) < test_start
        assert max(fold.train_indices) <= test_start - purge - 1

        # Current fold's test feature times [test_start, test_end) and label span
        # (test_start, test_end + horizon] plus current embargo [test_end, test_end + embargo).
        for train_idx in fold.train_indices:
            label_end = train_idx + horizon
            # Train label window (train_idx, label_end] cannot touch test_start or later.
            assert label_end < test_start

            # Neither train_idx nor its label window (train_idx, label_end] intersects any
            # embargo [e_start, e_end) from prior folds or this fold.
            for emb in [*prior_embargoes, range(test_end, min(n_samples, test_end + embargo))]:
                if len(emb) == 0:
                    continue
                emb_start = emb.start
                emb_stop = emb.stop
                # Disjoint integer index and continuous label interval (train_idx, label_end]
                # vs integer embargo points [emb_start, emb_stop - 1].
                assert not (emb_start <= train_idx < emb_stop)
                assert label_end < emb_start or train_idx >= emb_stop

        if embargo > 0:
            prior_embargoes.append(range(test_end, min(n_samples, test_end + embargo)))
