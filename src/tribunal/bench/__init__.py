"""Benchmark tasks, clean baseline pipelines, and leakage injectors."""

from tribunal.bench.injectors import inject_leakage
from tribunal.bench.pipelines import CLEAN_TEMPLATE_NAMES, build_clean_pipeline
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
    "CLEAN_TEMPLATE_NAMES",
    "BenchBundle",
    "BenchIntensity",
    "BenchPartition",
    "InjectedBundle",
    "SyntheticTaskSpec",
    "build_clean_pipeline",
    "generate_synthetic_dataset",
    "generate_task_grid",
    "inject_leakage",
]
