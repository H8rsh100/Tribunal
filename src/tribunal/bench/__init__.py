"""Benchmark tasks, clean baseline pipelines, injectors, and evaluation runner."""

from tribunal.bench.hard_cases import (
    HARD_NEGATIVE_NAMES,
    HARD_POSITIVE_NAMES,
    build_hard_negative_bundle,
    build_hard_negative_pipeline,
    build_hard_positive_bundle,
    build_hard_positive_pipeline,
)
from tribunal.bench.injectors import inject_leakage
from tribunal.bench.pipelines import CLEAN_TEMPLATE_NAMES, build_clean_pipeline
from tribunal.bench.runner import (
    BENCH_ALL_CLASSES,
    DETERMINISTIC_BY_CONSTRUCTION_CLASSES,
    INJECTION_INTENSITIES,
    BenchRunRecord,
    BenchSummary,
    DetectorThresholds,
    HeldOutLockError,
    compute_source_tree_hashes,
    compute_tree_hash,
    run_benchmark,
    verify_held_out_freeze,
)
from tribunal.bench.tasks import (
    BenchBundle,
    BenchIntensity,
    BenchPartition,
    InjectedBundle,
    SyntheticTaskSpec,
    generate_synthetic_dataset,
    generate_task_grid,
)

__all__: list[str] = [
    "BENCH_ALL_CLASSES",
    "CLEAN_TEMPLATE_NAMES",
    "DETERMINISTIC_BY_CONSTRUCTION_CLASSES",
    "HARD_NEGATIVE_NAMES",
    "HARD_POSITIVE_NAMES",
    "INJECTION_INTENSITIES",
    "BenchBundle",
    "BenchIntensity",
    "BenchPartition",
    "BenchRunRecord",
    "BenchSummary",
    "DetectorThresholds",
    "HeldOutLockError",
    "InjectedBundle",
    "SyntheticTaskSpec",
    "build_clean_pipeline",
    "build_hard_negative_bundle",
    "build_hard_negative_pipeline",
    "build_hard_positive_bundle",
    "build_hard_positive_pipeline",
    "compute_source_tree_hashes",
    "compute_tree_hash",
    "generate_synthetic_dataset",
    "generate_task_grid",
    "inject_leakage",
    "run_benchmark",
    "verify_held_out_freeze",
]
