"""CLI runner for Tribunal synthetic leakage benchmark (dev and locked held-out)."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from tribunal.bench import BenchPartition, DetectorThresholds, HeldOutLockError, run_benchmark


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and run synthetic leakage benchmark."""
    parser = argparse.ArgumentParser(
        description="Run Tribunal synthetic leakage benchmark on dev or locked held-out tasks."
    )
    parser.add_argument(
        "--partition",
        choices=("dev", "held_out"),
        default="dev",
        help="Benchmark task partition to evaluate.",
    )
    parser.add_argument(
        "--thresholds",
        type=Path,
        default=Path("bench/thresholds.json"),
        help="Path to canonical DetectorThresholds JSON.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("bench/results"),
        help="Directory where runs.jsonl, summary.json, and bench_table.md are written.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="Number of worker processes for benchmark evaluation.",
    )
    parser.add_argument(
        "--write-thresholds",
        action="store_true",
        help="Write updated dev thresholds with live source-tree hashes (dev partition only).",
    )
    args = parser.parse_args(argv)

    repo_root = Path.cwd()
    partition = BenchPartition(args.partition)
    thresholds = (
        DetectorThresholds.model_validate_json(args.thresholds.read_text(encoding="utf-8"))
        if args.thresholds.is_file()
        else DetectorThresholds()
    )
    if partition == BenchPartition.DEV:
        thresholds = thresholds.with_source_hashes(repo_root)
        if args.write_thresholds:
            args.thresholds.write_text(thresholds.canonical_json() + "\n", encoding="utf-8")

    t0 = time.perf_counter()
    try:
        summary = run_benchmark(
            partition=partition,
            thresholds=thresholds,
            output_dir=args.output_dir,
            repo_root=repo_root,
            thresholds_path=args.thresholds,
            workers=args.workers,
        )
    except HeldOutLockError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    elapsed = time.perf_counter() - t0
    pooled = summary.pooled_non_deterministic_med_high
    overall_fp = summary.overall_clean_any_fpr
    print(
        f"Benchmark partition={summary.partition.value} completed in {elapsed:.2f}s | "
        f"clean={summary.clean_count} injected={summary.injected_count} | "
        f"clean ANY FPR={overall_fp['rate']} | "
        f"pooled med+high recall={pooled['rate']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
