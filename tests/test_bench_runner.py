"""Tests for benchmark runner, metrics, confusion matrix, and held-out freeze lock."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from tribunal.bench import (
    BenchPartition,
    DetectorThresholds,
    HeldOutLockError,
    generate_task_grid,
    run_benchmark,
    verify_held_out_freeze,
)
from tribunal.leakage import LeakClass


def _run_git(repo: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def _init_temp_git_repo(tmp_path: Path, thresholds: DetectorThresholds) -> tuple[Path, Path]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _run_git(repo, "init")
    _run_git(repo, "config", "user.email", "test@example.com")
    _run_git(repo, "config", "user.name", "Test User")
    (repo / "bench").mkdir()
    th_path = repo / "bench" / "thresholds.json"
    th_path.write_text(thresholds.canonical_json() + "\n", encoding="utf-8")
    _run_git(repo, "add", "bench/thresholds.json")
    _run_git(repo, "commit", "-m", "chore: initial dev thresholds")
    return repo, th_path


def test_dev_benchmark_smoke_determinism_and_artifacts(tmp_path: Path) -> None:
    """Dev subset produces deterministic identical outputs across workers=1 and workers=2."""
    dev_tasks = [t for t in generate_task_grid() if t.partition == BenchPartition.DEV][:1]
    thresholds = DetectorThresholds()
    assert thresholds.lookahead_k_samples == 50
    assert thresholds.l2_k_perturbations == 20
    assert "0.35s budget" in thresholds.sampling_policy_comment
    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"

    summary_a = run_benchmark(
        partition=BenchPartition.DEV,
        thresholds=thresholds,
        output_dir=out_a,
        tasks_override=dev_tasks,
        templates_override=("logistic", "lightgbm"),
        clean_reps=1,
        injected_task_limit=1,
        workers=1,
    )
    summary_b = run_benchmark(
        partition=BenchPartition.DEV,
        thresholds=thresholds,
        output_dir=out_b,
        tasks_override=dev_tasks,
        templates_override=("logistic", "lightgbm"),
        clean_reps=1,
        injected_task_limit=1,
        workers=2,
    )

    assert (out_a / "runs.jsonl").read_text(encoding="utf-8") == (out_b / "runs.jsonl").read_text(
        encoding="utf-8"
    )
    assert (out_a / "summary.json").read_text(encoding="utf-8") == (
        out_b / "summary.json"
    ).read_text(encoding="utf-8")
    assert (out_a / "bench_table.md").read_text(encoding="utf-8") == (
        out_b / "bench_table.md"
    ).read_text(encoding="utf-8")

    parsed = json.loads((out_a / "summary.json").read_text(encoding="utf-8"))
    assert parsed["partition"] == "dev"
    assert parsed["clean_count"] == 8
    assert parsed["hard_negative_count"] == 6
    assert parsed["stress_count"] == 5
    assert parsed["injected_count"] == 24
    assert "N1" in parsed["hard_negative_fpr"]["by_case"]
    assert set(parsed["stress_cells"]) == {"P1", "P2", "P3", "P4", "P5"}
    assert parsed["deterministic_by_construction_classes"] == ["L3", "L5", "L7"]
    assert "L1" in summary_a.confusion_matrix
    assert summary_a.confusion_matrix == summary_b.confusion_matrix
    md = (out_a / "bench_table.md").read_text(encoding="utf-8")
    assert "deterministic by construction" in md
    assert "Wilson 95% CI" in md
    for leak_cls in (
        LeakClass.L1,
        LeakClass.L2,
        LeakClass.L3,
        LeakClass.L4,
        LeakClass.L5,
        LeakClass.L6,
        LeakClass.L7,
        LeakClass.L8,
    ):
        assert leak_cls.value in parsed["per_class_intensity"]


def test_held_out_freeze_lock_enforcement(tmp_path: Path) -> None:
    """Held-out runner refuses without tag, with dirty tree, or with modified thresholds."""
    thresholds = DetectorThresholds()
    repo, th_path = _init_temp_git_repo(tmp_path, thresholds)

    # 1. Missing tag -> refused
    with pytest.raises(HeldOutLockError, match="bench-thresholds-frozen"):
        verify_held_out_freeze(repo_root=repo, thresholds_path=th_path)

    # Tag the commit -> succeeds when clean & hash matches
    _run_git(repo, "tag", "-a", "bench-thresholds-frozen", "-m", "Freeze")
    loaded = verify_held_out_freeze(repo_root=repo, thresholds_path=th_path)
    assert loaded == thresholds

    # 2. Modifying thresholds.json on disk -> fails hash match & clean-tree check
    th_path.write_text(
        DetectorThresholds(lookahead_k_samples=4).canonical_json() + "\n",
        encoding="utf-8",
    )
    with pytest.raises(HeldOutLockError):
        verify_held_out_freeze(repo_root=repo, thresholds_path=th_path)

    # Commit modified thresholds (still without moving tag) -> hash mismatch vs frozen tag
    _run_git(repo, "add", "bench/thresholds.json")
    _run_git(repo, "commit", "-m", "chore: tamper after freeze")
    with pytest.raises(HeldOutLockError, match="hash"):
        verify_held_out_freeze(repo_root=repo, thresholds_path=th_path)

    # 3. Calling run_benchmark(HELD_OUT) directly also enforces the lock
    with pytest.raises(HeldOutLockError):
        run_benchmark(
            partition=BenchPartition.HELD_OUT,
            thresholds=thresholds,
            output_dir=tmp_path / "held_out",
            repo_root=repo,
            thresholds_path=th_path,
        )
