"""Expanding and rolling walk-forward splitters with purging and embargoing."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class SplitMode(StrEnum):
    """Walk-forward training window regime."""

    EXPANDING = "expanding"
    ROLLING = "rolling"


@dataclass(frozen=True, slots=True)
class SplitFold:
    """Single walk-forward fold holding ordered integer observation indices."""

    fold_index: int
    train_indices: tuple[int, ...]
    test_indices: tuple[int, ...]


class WalkForwardSplitter:
    """Walk-forward temporal splitter enforcing label-window purge and post-test embargo.

    A label observed at index ``t`` is realized over ``(t, t + horizon]``. Training
    observations whose label window overlaps a fold's test feature times, test label
    windows, or any prior fold's post-test embargo interval are excluded.
    """

    def __init__(
        self,
        *,
        mode: SplitMode,
        initial_train_size: int,
        test_size: int,
        step: int | None = None,
        horizon: int = 1,
        purge: int | None = None,
        embargo: int | None = None,
    ) -> None:
        if horizon < 1:
            msg = "horizon must be at least 1."
            raise ValueError(msg)
        if test_size < 1:
            msg = "test_size must be at least 1."
            raise ValueError(msg)

        resolved_step = test_size if step is None else step
        if resolved_step < 1:
            msg = "step must be at least 1."
            raise ValueError(msg)

        resolved_purge = horizon if purge is None else purge
        if resolved_purge < horizon:
            msg = "purge must be at least horizon to prevent label-window overlap."
            raise ValueError(msg)

        resolved_embargo = horizon if embargo is None else embargo
        if resolved_embargo < 0:
            msg = "embargo must be non-negative."
            raise ValueError(msg)

        if initial_train_size <= resolved_purge:
            msg = "initial_train_size must exceed purge so the first fold has training rows."
            raise ValueError(msg)

        self.mode = mode
        self.initial_train_size = initial_train_size
        self.test_size = test_size
        self.step = resolved_step
        self.horizon = horizon
        self.purge = resolved_purge
        self.embargo = resolved_embargo

    def split(self, n_samples: int) -> tuple[SplitFold, ...]:
        """Generate chronological ``SplitFold`` tuples for ``n_samples`` observations."""
        if n_samples < self.initial_train_size + self.test_size:
            msg = (
                f"No folds can be formed for n_samples={n_samples} with "
                f"initial_train_size={self.initial_train_size} and test_size={self.test_size}."
            )
            raise ValueError(msg)

        folds: list[SplitFold] = []
        prior_embargoes: list[tuple[int, int]] = []
        test_start = self.initial_train_size

        while test_start + self.test_size <= n_samples:
            test_end = test_start + self.test_size
            train_start = (
                0
                if self.mode == SplitMode.EXPANDING
                else max(0, test_start - self.initial_train_size)
            )
            train_end = test_start - self.purge

            if train_end > train_start:
                train_list: list[int] = []
                for idx in range(train_start, train_end):
                    label_end = idx + self.horizon
                    blocked = False
                    for emb_start, emb_stop in prior_embargoes:
                        if idx < emb_stop and label_end >= emb_start:
                            blocked = True
                            break
                    if not blocked:
                        train_list.append(idx)

                if train_list:
                    folds.append(
                        SplitFold(
                            fold_index=len(folds),
                            train_indices=tuple(train_list),
                            test_indices=tuple(range(test_start, test_end)),
                        )
                    )
                    if self.embargo > 0:
                        emb_stop = min(n_samples, test_end + self.embargo)
                        if emb_stop > test_end:
                            prior_embargoes.append((test_end, emb_stop))

            test_start += self.step

        if not folds:
            msg = "No folds with non-empty training windows could be formed."
            raise ValueError(msg)
        return tuple(folds)
