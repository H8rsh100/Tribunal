"""Combinatorial Purged Cross-Validation (CPCV) with deterministic path assembly."""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class CPCVSplit:
    """Single purged and embargoed CPCV train/test split."""

    split_index: int
    test_groups: tuple[int, ...]
    train_indices: tuple[int, ...]
    test_indices: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class CPCVPathSegment:
    """Single chronological group segment assigned to a backtest path."""

    group_index: int
    split_index: int
    indices: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class CPCVPath:
    """Complete out-of-sample backtest path covering all groups exactly once."""

    path_index: int
    segments: tuple[CPCVPathSegment, ...]


@dataclass(frozen=True, slots=True)
class CPCVPlan:
    """Full CPCV plan including group boundaries, C(N_g, k) splits, and phi paths."""

    n_samples: int
    groups: tuple[tuple[int, ...], ...]
    splits: tuple[CPCVSplit, ...]
    paths: tuple[CPCVPath, ...]


class CombinatorialPurgedCV:
    """Combinatorial Purged Cross-Validation (Bailey, Borwein, Lopez de Prado 2017)."""

    def __init__(
        self,
        *,
        n_groups: int,
        n_test_groups: int,
        horizon: int = 1,
        purge: int | None = None,
        embargo: int | None = None,
    ) -> None:
        if n_groups < 2:
            msg = "n_groups must be at least 2."
            raise ValueError(msg)
        if not (1 <= n_test_groups < n_groups):
            msg = f"n_test_groups must satisfy 1 <= n_test_groups < n_groups ({n_groups})."
            raise ValueError(msg)
        if horizon < 1:
            msg = "horizon must be at least 1."
            raise ValueError(msg)

        resolved_purge = horizon if purge is None else purge
        if resolved_purge < horizon:
            msg = "purge must be at least horizon to prevent label-window overlap."
            raise ValueError(msg)

        resolved_embargo = horizon if embargo is None else embargo
        if resolved_embargo < 0:
            msg = "embargo must be non-negative."
            raise ValueError(msg)

        self.n_groups = n_groups
        self.n_test_groups = n_test_groups
        self.horizon = horizon
        self.purge = resolved_purge
        self.embargo = resolved_embargo

    def split(self, n_samples: int) -> CPCVPlan:
        """Build all C(N_g, k) purged/embargoed splits and phi deterministic OOS paths."""
        if n_samples < self.n_groups:
            msg = f"n_samples must be at least n_groups ({self.n_groups}), got {n_samples}."
            raise ValueError(msg)

        raw_groups = np.array_split(np.arange(n_samples, dtype=np.intp), self.n_groups)
        groups = tuple(tuple(int(i) for i in grp) for grp in raw_groups)
        group_bounds = [(grp[0], grp[-1] + 1) for grp in groups]

        splits: list[CPCVSplit] = []
        group_to_splits: list[list[int]] = [[] for _ in range(self.n_groups)]

        post_gap = max(self.horizon, self.embargo)
        for split_idx, test_groups in enumerate(
            itertools.combinations(range(self.n_groups), self.n_test_groups)
        ):
            blocked = np.zeros(n_samples, dtype=np.bool_)
            test_indices_list: list[int] = []
            for g_idx in test_groups:
                g_start, g_end = group_bounds[g_idx]
                test_indices_list.extend(groups[g_idx])
                purge_start = max(0, g_start - self.purge)
                emb_end = min(n_samples, g_end + post_gap)
                blocked[purge_start:emb_end] = True
                group_to_splits[g_idx].append(split_idx)

            train_indices = tuple(int(i) for i in np.flatnonzero(~blocked))
            splits.append(
                CPCVSplit(
                    split_index=split_idx,
                    test_groups=test_groups,
                    train_indices=train_indices,
                    test_indices=tuple(test_indices_list),
                )
            )

        phi = len(group_to_splits[0])
        paths = tuple(
            CPCVPath(
                path_index=path_idx,
                segments=tuple(
                    CPCVPathSegment(
                        group_index=g_idx,
                        split_index=group_to_splits[g_idx][path_idx],
                        indices=groups[g_idx],
                    )
                    for g_idx in range(self.n_groups)
                ),
            )
            for path_idx in range(phi)
        )

        return CPCVPlan(
            n_samples=n_samples,
            groups=groups,
            splits=tuple(splits),
            paths=paths,
        )
