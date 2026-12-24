"""Deterministic synthetic financial benchmark tasks and 30/70 dev/held-out split."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from enum import StrEnum

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from tribunal.leakage import (
    LeakClass,
    ReferenceConstituentHistory,
    SelectionLog,
    SelectionTrial,
    UniverseMembership,
    WhiteBoxPipeline,
)
from tribunal.spec import sha256_canonical
from tribunal.splits import SplitFold, SplitMode, WalkForwardSplitter


class BenchPartition(StrEnum):
    """Benchmark evaluation split enforced by content hash."""

    DEV = "dev"
    HELD_OUT = "held_out"


class BenchIntensity(StrEnum):
    """Leakage injection intensity levels."""

    CLEAN = "clean"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class SyntheticTaskSpec(BaseModel):
    """Specification for a single synthetic AR(1)+GARCH(1,1) financial prediction task."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: str = Field(min_length=1)
    partition: BenchPartition
    length: int = Field(ge=200)
    horizon: int = Field(ge=1)
    signal: float = Field(ge=0.0)
    ar1: float = 0.28
    replicate: int = Field(ge=0)
    seed: int


@dataclass(frozen=True, slots=True)
class BenchBundle:
    """Complete dataset, folds, logs, and universe artifacts for a synthetic task."""

    task: SyntheticTaskSpec
    raw: pl.DataFrame
    folds: tuple[SplitFold, ...]
    final_eval_idx: tuple[int, ...]
    selection_log: SelectionLog
    observed_universe: tuple[UniverseMembership, ...]
    reference_history: ReferenceConstituentHistory
    horizon: int


@dataclass(frozen=True, slots=True)
class InjectedBundle(BenchBundle):
    """Runnable benchmark bundle carrying a concrete WhiteBoxPipeline and injection label."""

    pipeline: WhiteBoxPipeline
    injected_class: LeakClass | None
    intensity: BenchIntensity


def _assign_partition(config_payload: dict[str, int | float]) -> BenchPartition:
    digest = sha256_canonical(config_payload)
    bucket = int(digest[:8], 16) % 10
    return BenchPartition.DEV if bucket < 3 else BenchPartition.HELD_OUT


def generate_task_grid(
    *,
    lengths: tuple[int, ...] = (750, 1500, 3000),
    horizons: tuple[int, ...] = (1, 5),
    signals: tuple[float, ...] = (0.0, 0.15, 0.35),
    replicates: int = 18,
    ar1: float = 0.28,
) -> tuple[SyntheticTaskSpec, ...]:
    """Generate the canonical benchmark task grid partitioned 30/70 into dev and held_out."""
    tasks: list[SyntheticTaskSpec] = []
    for length in lengths:
        for horizon in horizons:
            for signal in signals:
                for rep in range(replicates):
                    cfg: dict[str, int | float] = {
                        "length": length,
                        "horizon": horizon,
                        "signal": signal,
                        "ar1": ar1,
                        "replicate": rep,
                    }
                    digest = sha256_canonical(cfg)
                    seed = int(digest[8:16], 16)
                    partition = _assign_partition(cfg)
                    task_id = (
                        f"task_L{length}_H{horizon}_S{round(signal * 100)}_R{rep}_{digest[:8]}"
                    )
                    tasks.append(
                        SyntheticTaskSpec(
                            task_id=task_id,
                            partition=partition,
                            length=length,
                            horizon=horizon,
                            signal=signal,
                            ar1=ar1,
                            replicate=rep,
                            seed=seed,
                        )
                    )
    return tuple(tasks)


def generate_synthetic_dataset(task: SyntheticTaskSpec) -> BenchBundle:
    """Materialize an AR(1)+GARCH(1,1) synthetic task bundle with clean WF folds and artifacts."""
    rng = np.random.default_rng(task.seed)
    burn_in = 40
    total_len = task.length + burn_in + task.horizon + 2

    exog_0 = np.zeros(total_len, dtype=np.float64)
    exog_1 = np.zeros(total_len, dtype=np.float64)
    exog_2 = rng.normal(0.0, 1.0, size=total_len)
    u0 = rng.normal(0.0, 1.0, size=total_len)
    u1 = rng.normal(0.0, 1.0, size=total_len)

    ret = np.zeros(total_len, dtype=np.float64)
    vol_sq = np.full(total_len, 0.00015, dtype=np.float64)
    z = rng.normal(0.0, 1.0, size=total_len)
    omega = 2e-6
    garch_alpha = 0.10
    garch_beta = 0.85

    for t in range(1, total_len):
        exog_0[t] = 0.60 * exog_0[t - 1] + 0.8 * u0[t]
        exog_1[t] = 0.40 * exog_1[t - 1] + 0.9 * u1[t]
        vol_sq[t] = omega + garch_alpha * (ret[t - 1] ** 2) + garch_beta * vol_sq[t - 1]
        eps = float(np.sqrt(vol_sq[t])) * z[t]
        ret[t] = task.ar1 * ret[t - 1] + task.signal * 0.008 * exog_0[t - 1] + eps

    start = burn_in
    end = start + task.length
    target = np.zeros(task.length, dtype=np.float64)
    for k in range(1, task.horizon + 1):
        target += ret[start + k : end + k]

    raw = pl.DataFrame(
        {
            "ret": ret[start:end],
            "exog_0": exog_0[start:end],
            "exog_1": exog_1[start:end],
            "exog_2": exog_2[start:end],
            "target": target,
        }
    )

    init_train = round(task.length * 0.50)
    test_size = max(60, round(task.length * 0.15))
    splitter = WalkForwardSplitter(
        mode=SplitMode.EXPANDING,
        initial_train_size=init_train,
        test_size=test_size,
        step=test_size,
        horizon=task.horizon,
        purge=task.horizon,
        embargo=task.horizon,
    )
    folds = splitter.split(task.length)
    val_eval_idx = folds[0].test_indices
    final_eval_idx = folds[-1].test_indices

    selection_log = SelectionLog(
        selected_trial_id="final_eval",
        trials=(
            SelectionTrial(
                trial_id="val_0",
                eval_indices=val_eval_idx,
                metric_value=0.05 + 0.5 * task.signal,
                config_hash="clean_val_0",
            ),
            SelectionTrial(
                trial_id="val_1",
                eval_indices=val_eval_idx,
                metric_value=0.08 + 0.5 * task.signal,
                config_hash="clean_val_1",
            ),
            SelectionTrial(
                trial_id="final_eval",
                eval_indices=final_eval_idx,
                metric_value=0.06 + 0.5 * task.signal,
                config_hash="clean_final",
            ),
        ),
    )

    base_day = date(2020, 1, 2)
    observed: list[UniverseMembership] = []
    ref_map: dict[str, tuple[str, ...]] = {}
    core_assets = ("ASSET_00", "ASSET_01", "ASSET_02", "ASSET_03", "ASSET_04", "ASSET_05")
    for step_idx in range(20):
        day_str = (base_day + timedelta(days=step_idx * 15)).isoformat()
        members = list(core_assets)
        if step_idx < 10:
            members.append("DELISTED_A")
        if step_idx < 14:
            members.append("DELISTED_B")
        if step_idx >= 8:
            members.append("NEWLIST_C")
        member_tuple = tuple(sorted(members))
        ref_map[day_str] = member_tuple
        observed.append(UniverseMembership(date=day_str, universe_ids=frozenset(member_tuple)))

    return BenchBundle(
        task=task,
        raw=raw,
        folds=folds,
        final_eval_idx=final_eval_idx,
        selection_log=selection_log,
        observed_universe=tuple(observed),
        reference_history=ReferenceConstituentHistory(as_of_constituents=ref_map),
        horizon=task.horizon,
    )
