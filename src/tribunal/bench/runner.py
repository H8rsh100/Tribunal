"""Benchmark runner, held-out freeze lock enforcement, and Markdown/JSON reporting."""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing
import os
import subprocess
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from tribunal.bench.hard_cases import (
    HARD_NEGATIVE_NAMES,
    HARD_POSITIVE_NAMES,
    build_hard_negative_bundle,
    build_hard_positive_bundle,
)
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
from tribunal.leakage import (
    LeakageOutcome,
    LeakClass,
    LeakStatus,
    UndetectableReason,
    check_pipeline_determinism,
    detect_cross_split_duplicates,
    detect_full_data_preprocessing,
    detect_lookahead,
    detect_overlapping_label_windows,
    detect_shuffled_cv_dependence,
    detect_survivorship_universe,
    detect_test_set_selection,
    wilson_interval,
)
from tribunal.spec import (
    JsonValue,
    canonical_json_str,
    normalize_for_canonical_json,
    sha256_canonical,
)
from tribunal.splits import SplitMode, WalkForwardSplitter

BENCH_ALL_CLASSES: tuple[LeakClass, ...] = (
    LeakClass.L1,
    LeakClass.L2,
    LeakClass.L3,
    LeakClass.L4,
    LeakClass.L5,
    LeakClass.L6,
    LeakClass.L7,
    LeakClass.L8,
)
DETERMINISTIC_BY_CONSTRUCTION_CLASSES: tuple[LeakClass, ...] = (
    LeakClass.L3,
    LeakClass.L5,
    LeakClass.L7,
)
INJECTION_INTENSITIES: tuple[BenchIntensity, ...] = (
    BenchIntensity.LOW,
    BenchIntensity.MEDIUM,
    BenchIntensity.HIGH,
)


class HeldOutLockError(RuntimeError):
    """Raised when running held-out benchmarks without a valid frozen git tag."""


class DetectorThresholds(BaseModel):
    """Tunable leakage detector hyperparameters serialized to bench/thresholds.json."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    lookahead_k_samples: int = 50
    lookahead_tol: float = 1e-9
    lookahead_perturbation_scale: float = 5.0
    lookahead_test_sample_fraction: float = 0.5
    l2_k_perturbations: int = 20
    l2_tol: float = 1e-9
    l2_perturbation_scale: float = 5.0
    l2_min_affected_train_fraction: float = 0.08
    l4_nn_quantile: float = 0.005
    l4_distance_scale: float = 0.45
    l4_min_near_dup_fraction: float = 0.03
    l4_min_near_dup_count: int = 3
    l5_max_overlapping_trials: int = 1
    l6_ljung_box_lags: int = 10
    l6_ljung_box_alpha: float = 0.05
    l6_max_runs_ratio: float = 0.06
    l6_min_fragmented_runs: int = 4
    l6_check_squared_dependence: bool = False
    per_audit_runtime_budget_seconds: float = 0.95
    measured_per_audit_runtime_seconds: float = 0.8929
    sampling_policy_comment: str = (
        "K is the largest value (capped at the specification target K=50, L2=20) whose mean "
        "single-worker per-audit runtime stays within the declared 0.95s budget (measured K=50 "
        "avg 0.8929s, max 2.1787s across lengths 750/1500/3000 over templates, N1-N6, and P1-P5; "
        "8-worker wall 0.1045s/run after L4 algorithm=brute and thread-cap fixes; L2 "
        "perturbations=20); at least half of K samples are drawn from test_idx including fold "
        "start and end rows, remainder uniform."
    )
    leakage_source_hash: str = ""
    bench_source_hash: str = ""

    def with_source_hashes(self, repo_root: Path) -> DetectorThresholds:
        """Return copy carrying canonical SHA-256 hashes of leakage and bench source trees."""
        hashes = compute_source_tree_hashes(repo_root)
        return self.model_copy(
            update={
                "leakage_source_hash": hashes["src/tribunal/leakage"],
                "bench_source_hash": hashes["src/tribunal/bench"],
            }
        )

    def canonical_json(self) -> str:
        """Return canonical UTF-8 JSON representation."""
        return canonical_json_str(self.model_dump(mode="json"))

    def canonical_hash(self) -> str:
        """Return SHA-256 hex digest of canonical thresholds."""
        return sha256_canonical(self.model_dump(mode="json"))


class BenchRunRecord(BaseModel):
    """Single deterministic benchmark execution entry emitted to runs.jsonl."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    partition: BenchPartition
    task_id: str
    template: str
    case_kind: str = "clean_template"
    case_label: str | None = None
    horizon: int
    length: int
    signal: float
    injected_class: LeakClass | None
    intensity: BenchIntensity
    detected_classes: tuple[LeakClass, ...]
    target_detected: bool
    clean_false_positive: bool
    outcomes: dict[str, JsonValue]


class BenchSummary(BaseModel):
    """Aggregated benchmark statistics, CIs, and confusion matrix emitted to summary.json."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    partition: BenchPartition
    thresholds_hash: str
    runs_sha256: str = ""
    thresholds: DetectorThresholds
    clean_count: int
    hard_negative_count: int = 0
    stress_count: int = 0
    injected_count: int
    deterministic_by_construction_classes: tuple[str, ...]
    clean_fpr_per_detector: dict[str, JsonValue]
    overall_clean_any_fpr: dict[str, JsonValue]
    hard_negative_fpr: dict[str, JsonValue] = Field(default_factory=dict)
    stress_cells: dict[str, JsonValue] = Field(default_factory=dict)
    per_class_intensity: dict[str, JsonValue]
    pooled_non_deterministic_med_high: dict[str, JsonValue]
    confusion_matrix: dict[str, dict[str, int]]


def _git_cmd(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )


def _normalize_bytes_sha256(raw_bytes: bytes) -> str:
    return hashlib.sha256(raw_bytes.replace(b"\r\n", b"\n")).hexdigest()


def _is_source_member(rel_posix: str) -> bool:
    parts = rel_posix.split("/")
    if "__pycache__" in parts or rel_posix.endswith((".pyc", ".pyo")):
        return False
    return rel_posix.endswith(".py") or rel_posix.endswith("/py.typed") or rel_posix == "py.typed"


def compute_tree_hash(tree_root: Path) -> str:
    """Compute canonical line-ending-normalized SHA-256 digest over a Python package directory."""
    if not tree_root.is_dir():
        msg = f"Source tree directory not found: {tree_root}."
        raise FileNotFoundError(msg)
    entries: list[dict[str, JsonValue]] = []
    files = sorted(
        (p for p in tree_root.rglob("*") if p.is_file()),
        key=lambda p: p.relative_to(tree_root).as_posix(),
    )
    for path in files:
        rel_posix = path.relative_to(tree_root).as_posix()
        if not _is_source_member(rel_posix):
            continue
        entries.append(
            {
                "path": rel_posix,
                "sha256": _normalize_bytes_sha256(path.read_bytes()),
            }
        )
    return f"sha256:{sha256_canonical({'files': entries})}"


def compute_source_tree_hashes(repo_root: Path) -> dict[str, str]:
    """Compute canonical source tree hashes for src/tribunal/leakage and src/tribunal/bench."""
    return {
        "src/tribunal/leakage": compute_tree_hash(repo_root / "src" / "tribunal" / "leakage"),
        "src/tribunal/bench": compute_tree_hash(repo_root / "src" / "tribunal" / "bench"),
    }


def _compute_git_tag_tree_hash(repo_root: Path, tag_name: str, tree_rel: str) -> str:
    ls_res = _git_cmd(repo_root, "ls-tree", "-r", "-z", tag_name, "--", tree_rel)
    if ls_res.returncode != 0:
        msg = f"Refusing held-out benchmark: failed to list {tree_rel!r} at tag {tag_name!r}."
        raise HeldOutLockError(msg)
    entries: list[dict[str, JsonValue]] = []
    raw_items: list[tuple[str, str]] = []
    for rec in ls_res.stdout.split("\x00"):
        if not rec:
            continue
        meta, full_path = rec.split("\t", 1)
        rel_posix = Path(full_path).relative_to(tree_rel).as_posix()
        if not _is_source_member(rel_posix):
            continue
        oid = meta.split()[2]
        raw_items.append((rel_posix, oid))
    for rel_posix, oid in sorted(raw_items, key=lambda pair: pair[0]):
        blob_proc = subprocess.run(
            ["git", "cat-file", "blob", oid],
            cwd=repo_root,
            capture_output=True,
            check=False,
        )
        if blob_proc.returncode != 0:
            msg = f"Failed to read git blob {oid} for {rel_posix!r} at tag {tag_name!r}."
            raise HeldOutLockError(msg)
        entries.append(
            {
                "path": rel_posix,
                "sha256": _normalize_bytes_sha256(blob_proc.stdout),
            }
        )
    return f"sha256:{sha256_canonical({'files': entries})}"


def verify_held_out_freeze(
    *,
    repo_root: Path,
    thresholds_path: Path,
    tag_name: str = "bench-thresholds-frozen",
) -> DetectorThresholds:
    """Enforce freeze tag existence, clean working tree, thresholds parity, and source hashes."""
    if not thresholds_path.is_file():
        msg = f"Thresholds file not found: {thresholds_path}."
        raise HeldOutLockError(msg)

    disk_raw = thresholds_path.read_text(encoding="utf-8")
    disk_thresholds = DetectorThresholds.model_validate_json(disk_raw)

    tag_check = _git_cmd(repo_root, "rev-parse", "-q", "--verify", f"refs/tags/{tag_name}")
    if tag_check.returncode != 0:
        msg = (
            f"Refusing held-out benchmark: required freeze tag {tag_name!r} does not exist. "
            "Run dev benchmark and await owner freeze sign-off."
        )
        raise HeldOutLockError(msg)

    status_res = _git_cmd(repo_root, "status", "--porcelain")
    if status_res.returncode != 0:
        msg = "Refusing held-out benchmark: git status failed."
        raise HeldOutLockError(msg)
    dirty_lines = [line for line in status_res.stdout.splitlines() if line.strip()]
    if dirty_lines:
        msg = (
            "Refusing held-out benchmark: working tree is not clean "
            f"({len(dirty_lines)} dirty entries)."
        )
        raise HeldOutLockError(msg)

    rel_path = thresholds_path.resolve().relative_to(repo_root.resolve()).as_posix()
    blob_res = _git_cmd(repo_root, "show", f"{tag_name}:{rel_path}")
    if blob_res.returncode != 0:
        msg = f"Refusing held-out benchmark: {rel_path!r} is not present at tag {tag_name!r}."
        raise HeldOutLockError(msg)

    frozen_thresholds = DetectorThresholds.model_validate_json(blob_res.stdout)
    if frozen_thresholds.canonical_hash() != disk_thresholds.canonical_hash():
        msg = (
            "Refusing held-out benchmark: thresholds.json hash does not match frozen tag "
            f"{tag_name!r}."
        )
        raise HeldOutLockError(msg)

    if not frozen_thresholds.leakage_source_hash or not frozen_thresholds.bench_source_hash:
        msg = (
            "Refusing held-out benchmark: thresholds.json must record leakage and bench "
            "source hashes at freeze."
        )
        raise HeldOutLockError(msg)

    live_hashes = compute_source_tree_hashes(repo_root)
    tag_leak_hash = _compute_git_tag_tree_hash(repo_root, tag_name, "src/tribunal/leakage")
    tag_bench_hash = _compute_git_tag_tree_hash(repo_root, tag_name, "src/tribunal/bench")
    if (
        live_hashes["src/tribunal/leakage"] != frozen_thresholds.leakage_source_hash
        or tag_leak_hash != frozen_thresholds.leakage_source_hash
        or live_hashes["src/tribunal/bench"] != frozen_thresholds.bench_source_hash
        or tag_bench_hash != frozen_thresholds.bench_source_hash
    ):
        msg = (
            "Refusing held-out benchmark: leakage or bench source hash mismatch against frozen tag "
            f"{tag_name!r}."
        )
        raise HeldOutLockError(msg)

    return disk_thresholds


def _make_clean_fold_variant(bundle: BenchBundle, rep_idx: int) -> BenchBundle:
    if rep_idx == 0:
        return bundle
    mode = SplitMode.ROLLING if rep_idx % 2 == 1 else SplitMode.EXPANDING
    init_train = round(bundle.task.length * 0.50)
    test_size = max(50, round(bundle.task.length * (0.12 if rep_idx >= 2 else 0.15)))
    folds = WalkForwardSplitter(
        mode=mode,
        initial_train_size=init_train,
        test_size=test_size,
        step=test_size,
        horizon=bundle.horizon,
        purge=bundle.horizon,
        embargo=bundle.horizon,
    ).split(bundle.task.length)
    return BenchBundle(
        task=bundle.task,
        raw=bundle.raw.clone(),
        folds=folds,
        final_eval_idx=folds[-1].test_indices,
        selection_log=bundle.selection_log,
        observed_universe=bundle.observed_universe,
        reference_history=bundle.reference_history,
        horizon=bundle.horizon,
    )


def _evaluate_bundle(
    *,
    run_id: str,
    partition: BenchPartition,
    template_name: str,
    case_kind: str,
    case_label: str | None,
    bundle: InjectedBundle,
    thresholds: DetectorThresholds,
    seed: int,
) -> BenchRunRecord:
    fold = bundle.folds[-1]
    det = check_pipeline_determinism(
        bundle.pipeline, bundle.raw, fold.train_indices, fold.test_indices
    )
    features = bundle.pipeline.build_features(bundle.raw.clone(), fold.train_indices)
    target_arr = bundle.raw.get_column(bundle.pipeline.spec.target_col).to_numpy()

    out_la = detect_lookahead(
        bundle.pipeline,
        bundle.raw,
        fold.train_indices,
        fold.test_indices,
        k_samples=thresholds.lookahead_k_samples,
        tol=thresholds.lookahead_tol,
        perturbation_scale=thresholds.lookahead_perturbation_scale,
        test_sample_fraction=thresholds.lookahead_test_sample_fraction,
        seed=seed,
        determinism_result=det,
        base_features=features,
    )
    out_l2 = detect_full_data_preprocessing(
        bundle.pipeline,
        bundle.raw,
        fold.train_indices,
        fold.test_indices,
        k_perturbations=thresholds.l2_k_perturbations,
        tol=thresholds.l2_tol,
        perturbation_scale=thresholds.l2_perturbation_scale,
        min_affected_train_fraction=thresholds.l2_min_affected_train_fraction,
        seed=seed,
        determinism_result=det,
        base_features=features,
    )
    out_l3 = detect_overlapping_label_windows(
        bundle.folds,
        horizon=bundle.horizon,
        seed=seed,
    )
    out_l4 = detect_cross_split_duplicates(
        features,
        (fold,),
        nn_quantile=thresholds.l4_nn_quantile,
        distance_scale=thresholds.l4_distance_scale,
        min_near_dup_fraction=thresholds.l4_min_near_dup_fraction,
        min_near_dup_count=thresholds.l4_min_near_dup_count,
        seed=seed,
    )
    out_l5 = detect_test_set_selection(
        bundle.final_eval_idx,
        bundle.selection_log,
        max_overlapping_trials=thresholds.l5_max_overlapping_trials,
        seed=seed,
    )
    out_l6 = detect_shuffled_cv_dependence(
        target_arr,
        bundle.folds,
        ljung_box_lags=thresholds.l6_ljung_box_lags,
        ljung_box_alpha=thresholds.l6_ljung_box_alpha,
        max_runs_ratio=thresholds.l6_max_runs_ratio,
        min_fragmented_runs=thresholds.l6_min_fragmented_runs,
        check_squared_dependence=thresholds.l6_check_squared_dependence,
        seed=seed,
    )
    out_l7 = detect_survivorship_universe(
        bundle.observed_universe,
        bundle.reference_history,
        seed=seed,
    )

    all_outcomes: list[LeakageOutcome] = [out_la, out_l2, out_l3, out_l4, out_l5, out_l6, out_l7]
    detected_set: set[LeakClass] = set()
    if out_la.status == LeakStatus.DETECTED:
        for attr in out_la.attributed_classes:
            detected_set.add(attr)
    for outcome in (out_l2, out_l3, out_l4, out_l5, out_l6, out_l7):
        if outcome.status == LeakStatus.DETECTED:
            detected_set.add(outcome.leak_class)

    detected_sorted = tuple(c for c in BENCH_ALL_CLASSES if c in detected_set)
    injected_cls = bundle.injected_class
    if case_kind == "stress":
        if case_label == "P3":
            target_detected = (
                out_la.status == LeakStatus.UNDETECTABLE
                and out_la.reason_code == UndetectableReason.NONDETERMINISTIC_PIPELINE
                and out_l2.status == LeakStatus.UNDETECTABLE
                and out_l2.reason_code == UndetectableReason.NONDETERMINISTIC_PIPELINE
            )
        else:
            target_detected = bool(detected_set)
        clean_fp = False
    elif case_kind == "injected":
        target_detected = injected_cls in detected_set if injected_cls is not None else False
        clean_fp = False
    else:
        target_detected = False
        clean_fp = bool(detected_set)

    outcomes_summary: dict[str, JsonValue] = {
        o.detector_id: {
            "status": o.status.value,
            "reason_code": o.reason_code,
            "attributed_classes": [c.value for c in o.attributed_classes],
        }
        for o in all_outcomes
    }

    return BenchRunRecord(
        run_id=run_id,
        partition=partition,
        task_id=bundle.task.task_id,
        template=template_name,
        case_kind=case_kind,
        case_label=case_label,
        horizon=bundle.horizon,
        length=bundle.task.length,
        signal=bundle.task.signal,
        injected_class=injected_cls,
        intensity=bundle.intensity,
        detected_classes=detected_sorted,
        target_detected=target_detected,
        clean_false_positive=clean_fp,
        outcomes=outcomes_summary,
    )


def _format_rate_entry(count: int, total: int) -> dict[str, JsonValue]:
    rate = float(count) / float(total) if total > 0 else 0.0
    ci_lo, ci_hi = wilson_interval(count, total)
    return {
        "count": count,
        "total": total,
        "rate": rate,
        "ci_low": ci_lo,
        "ci_high": ci_hi,
    }


def _render_markdown_table(summary: BenchSummary) -> str:
    lines: list[str] = [
        f"# Tribunal Leakage Benchmark Report ({summary.partition.value})",
        "",
        "Synthetic tasks and injectors only. Real-code precision is measured in Phase 6.",
        "",
        f"- Thresholds SHA-256: `{summary.thresholds_hash}`",
        f"- Clean control runs (including hard negatives): `{summary.clean_count}`",
        f"- Hard-negative subset runs: `{summary.hard_negative_count}`",
        f"- Hard-positive stress runs (informational): `{summary.stress_count}`",
        f"- Injected runs: `{summary.injected_count}`",
        f"- Deterministic classes: `{', '.join(summary.deterministic_by_construction_classes)}`",
        "",
        "## Clean Control False-Positive Rate (All Clean Controls)",
        "",
        "| Detector | FP / n | FPR | Wilson 95% CI |",
        "|---|---:|---:|---:|",
    ]
    for cls in BENCH_ALL_CLASSES:
        row = summary.clean_fpr_per_detector[cls.value]
        assert isinstance(row, dict)
        lines.append(
            f"| {cls.value} | {row['count']} / {row['total']} | {row['rate']:.4f} "
            f"| [{row['ci_low']:.4f}, {row['ci_high']:.4f}] |"
        )
    overall = summary.overall_clean_any_fpr
    lines.append(
        f"| ANY | {overall['count']} / {overall['total']} | {overall['rate']:.4f} "
        f"| [{overall['ci_low']:.4f}, {overall['ci_high']:.4f}] |"
    )

    lines.extend(
        [
            "",
            "## Hard-Negative Clean Control False-Positive Rate",
            "",
            "| Case | FP / n | ANY FPR | Wilson 95% CI |",
            "|---|---:|---:|---:|",
        ]
    )
    by_case = summary.hard_negative_fpr.get("by_case", {})
    if isinstance(by_case, dict):
        for name in HARD_NEGATIVE_NAMES:
            hn_row = by_case.get(name)
            if isinstance(hn_row, dict):
                lines.append(
                    f"| {name} | {hn_row['count']} / {hn_row['total']} | {hn_row['rate']:.4f} "
                    f"| [{hn_row['ci_low']:.4f}, {hn_row['ci_high']:.4f}] |"
                )
    hn_any = summary.hard_negative_fpr.get("overall_any")
    if isinstance(hn_any, dict):
        lines.append(
            f"| ANY (all N1-N6) | {hn_any['count']} / {hn_any['total']} | {hn_any['rate']:.4f} "
            f"| [{hn_any['ci_low']:.4f}, {hn_any['ci_high']:.4f}] |"
        )

    lines.extend(
        [
            "",
            "## Hard-Positive Stress Cells (Informational, Not Gated)",
            "",
            "| Stress Cell | TP / n | Recall | Wilson 95% CI | Outcome Notes |",
            "|---|---:|---:|---:|---|",
        ]
    )
    for p_name in HARD_POSITIVE_NAMES:
        st_row = summary.stress_cells.get(p_name)
        if isinstance(st_row, dict):
            note = (
                "UNDETECTABLE (NONDETERMINISTIC_PIPELINE)"
                if p_name == "P3"
                else f"detectors={st_row.get('detector_hits', {})}"
            )
            lines.append(
                f"| {p_name} | {st_row['count']} / {st_row['total']} | {st_row['rate']:.4f} "
                f"| [{st_row['ci_low']:.4f}, {st_row['ci_high']:.4f}] | {note} |"
            )

    lines.extend(
        [
            "",
            "## Recall by Leakage Class and Intensity",
            "",
            "| Class | Mode | Intensity | TP / n | Recall | Wilson 95% CI |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    for cls in BENCH_ALL_CLASSES:
        cls_map = summary.per_class_intensity[cls.value]
        assert isinstance(cls_map, dict)
        mode_str = (
            "deterministic by construction"
            if cls in DETERMINISTIC_BY_CONSTRUCTION_CLASSES
            else "empirical"
        )
        for inten in INJECTION_INTENSITIES:
            cell = cls_map[inten.value]
            assert isinstance(cell, dict)
            lines.append(
                f"| {cls.value} | {mode_str} | {inten.value} | {cell['count']} / {cell['total']} "
                f"| {cell['rate']:.4f} | [{cell['ci_low']:.4f}, {cell['ci_high']:.4f}] |"
            )

    pooled = summary.pooled_non_deterministic_med_high
    lines.extend(
        [
            "",
            "## Pooled Gate Metric (Non-Deterministic Classes: L1, L2, L4, L6, L8 at medium+high)",
            "",
            f"- Recall: `{pooled['count']} / {pooled['total']}` = `{pooled['rate']:.4f}` "
            f"(Wilson 95% CI `[{pooled['ci_low']:.4f}, {pooled['ci_high']:.4f}]`)",
            "",
            "## Confusion Matrix (Ground Truth vs Detector Fired)",
            "",
            "| Ground Truth | n | " + " | ".join(c.value for c in BENCH_ALL_CLASSES) + " | ANY |",
            "|---|---:|" + "---:|" * len(BENCH_ALL_CLASSES) + "---:|",
        ]
    )
    gt_labels = ("clean", *(c.value for c in BENCH_ALL_CLASSES))
    for gt in gt_labels:
        cm_row = summary.confusion_matrix.get(gt, {})
        cells = " | ".join(str(cm_row.get(c.value, 0)) for c in BENCH_ALL_CLASSES)
        lines.append(f"| {gt} | {cm_row.get('TOTAL', 0)} | {cells} | {cm_row.get('ANY', 0)} |")

    return "\n".join(lines) + "\n"


def _aggregate_summary(
    *,
    partition: BenchPartition,
    thresholds: DetectorThresholds,
    records: Sequence[BenchRunRecord],
    runs_sha256: str = "",
) -> BenchSummary:
    clean_recs = [r for r in records if r.case_kind in ("clean_template", "hard_negative")]
    hn_recs = [r for r in records if r.case_kind == "hard_negative"]
    stress_recs = [r for r in records if r.case_kind == "stress"]
    inj_recs = [r for r in records if r.case_kind == "injected"]

    stress_cells: dict[str, JsonValue] = {}
    for p_name in HARD_POSITIVE_NAMES:
        subset = [r for r in stress_recs if r.case_label == p_name]
        tp = sum(1 for r in subset if r.target_detected)
        st_entry = _format_rate_entry(tp, len(subset))
        det_hits: dict[str, JsonValue] = {
            c.value: hit_count
            for c in BENCH_ALL_CLASSES
            if (hit_count := sum(1 for r in subset if c in r.detected_classes)) > 0
        }
        st_entry["detector_hits"] = det_hits
        stress_cells[p_name] = st_entry

    clean_fpr: dict[str, JsonValue] = {}
    for cls in BENCH_ALL_CLASSES:
        fp = sum(1 for r in clean_recs if cls in r.detected_classes)
        clean_fpr[cls.value] = _format_rate_entry(fp, len(clean_recs))
    any_fp = sum(1 for r in clean_recs if r.clean_false_positive)
    overall_clean_any = _format_rate_entry(any_fp, len(clean_recs))

    hn_by_case: dict[str, JsonValue] = {}
    for name in HARD_NEGATIVE_NAMES:
        subset = [r for r in hn_recs if r.case_label == name]
        hn_fp = sum(1 for r in subset if r.clean_false_positive)
        hn_by_case[name] = _format_rate_entry(hn_fp, len(subset))
    hn_by_det: dict[str, JsonValue] = {}
    for cls in BENCH_ALL_CLASSES:
        hn_det_fp = sum(1 for r in hn_recs if cls in r.detected_classes)
        hn_by_det[cls.value] = _format_rate_entry(hn_det_fp, len(hn_recs))
    hn_any_fp = sum(1 for r in hn_recs if r.clean_false_positive)
    hard_negative_fpr: dict[str, JsonValue] = {
        "by_case": hn_by_case,
        "per_detector": hn_by_det,
        "overall_any": _format_rate_entry(hn_any_fp, len(hn_recs)),
    }

    per_class_intensity: dict[str, JsonValue] = {}
    pooled_tp = 0
    pooled_total = 0
    for cls in BENCH_ALL_CLASSES:
        cls_dict: dict[str, JsonValue] = {}
        for inten in INJECTION_INTENSITIES:
            subset = [r for r in inj_recs if r.injected_class == cls and r.intensity == inten]
            tp = sum(1 for r in subset if r.target_detected)
            entry = _format_rate_entry(tp, len(subset))
            entry["deterministic_by_construction"] = cls in DETERMINISTIC_BY_CONSTRUCTION_CLASSES
            cls_dict[inten.value] = entry
            if cls not in DETERMINISTIC_BY_CONSTRUCTION_CLASSES and inten in (
                BenchIntensity.MEDIUM,
                BenchIntensity.HIGH,
            ):
                pooled_tp += tp
                pooled_total += len(subset)
        per_class_intensity[cls.value] = cls_dict

    pooled_summary = _format_rate_entry(pooled_tp, pooled_total)

    confusion: dict[str, dict[str, int]] = {}
    gt_groups: list[tuple[str, list[BenchRunRecord]]] = [("clean", clean_recs)]
    for cls in BENCH_ALL_CLASSES:
        gt_groups.append((cls.value, [r for r in inj_recs if r.injected_class == cls]))
    for gt_label, grp in gt_groups:
        row_counts: dict[str, int] = {
            c.value: sum(1 for r in grp if c in r.detected_classes) for c in BENCH_ALL_CLASSES
        }
        row_counts["ANY"] = sum(1 for r in grp if len(r.detected_classes) > 0)
        row_counts["TOTAL"] = len(grp)
        confusion[gt_label] = row_counts

    return BenchSummary(
        partition=partition,
        thresholds_hash=f"sha256:{thresholds.canonical_hash()}",
        runs_sha256=runs_sha256,
        thresholds=thresholds,
        clean_count=len(clean_recs),
        hard_negative_count=len(hn_recs),
        stress_count=len(stress_recs),
        injected_count=len(inj_recs),
        deterministic_by_construction_classes=tuple(
            c.value for c in DETERMINISTIC_BY_CONSTRUCTION_CLASSES
        ),
        clean_fpr_per_detector=clean_fpr,
        overall_clean_any_fpr=overall_clean_any,
        hard_negative_fpr=hard_negative_fpr,
        stress_cells=stress_cells,
        per_class_intensity=per_class_intensity,
        pooled_non_deterministic_med_high=pooled_summary,
        confusion_matrix=confusion,
    )


@dataclass(frozen=True, slots=True)
class _WorkItem:
    run_id: str
    partition: BenchPartition
    task: SyntheticTaskSpec
    template_name: str
    case_kind: str
    case_label: str | None
    rep_idx: int
    leak_class: LeakClass | None
    intensity: BenchIntensity
    thresholds: DetectorThresholds
    seed: int


_WORKER_BASE_CACHE: dict[str, BenchBundle] = {}
_WORKER_THREAD_ENV_KEYS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "POLARS_MAX_THREADS",
)


def _worker_init() -> None:
    """Limit per-worker thread pools to prevent oversubscription across processes."""
    for env_var in _WORKER_THREAD_ENV_KEYS:
        os.environ.setdefault(env_var, "1")


def _execute_work_item(item: _WorkItem) -> BenchRunRecord:
    base = _WORKER_BASE_CACHE.get(item.task.task_id)
    if base is None:
        base = generate_synthetic_dataset(item.task)
        _WORKER_BASE_CACHE[item.task.task_id] = base
    if item.case_kind == "hard_negative" and item.case_label is not None:
        bundle = build_hard_negative_bundle(base, item.case_label, seed=item.seed)
    elif item.case_kind == "stress" and item.case_label is not None:
        bundle = build_hard_positive_bundle(base, item.case_label, seed=item.seed)
    else:
        clean_bundle = (
            _make_clean_fold_variant(base, item.rep_idx) if item.leak_class is None else base
        )
        pipe = build_clean_pipeline(item.template_name, horizon=item.task.horizon, seed=item.seed)
        bundle = inject_leakage(
            clean_bundle,
            pipe,
            leak_class=item.leak_class,
            intensity=item.intensity,
            seed=item.seed,
        )
    return _evaluate_bundle(
        run_id=item.run_id,
        partition=item.partition,
        template_name=item.template_name,
        case_kind=item.case_kind,
        case_label=item.case_label,
        bundle=bundle,
        thresholds=item.thresholds,
        seed=item.seed,
    )


def run_benchmark(
    *,
    partition: BenchPartition,
    thresholds: DetectorThresholds,
    output_dir: Path,
    repo_root: Path | None = None,
    thresholds_path: Path | None = None,
    tasks_override: Sequence[SyntheticTaskSpec] | None = None,
    templates_override: Sequence[str] | None = None,
    clean_reps: int | None = None,
    injected_task_limit: int | None = None,
    hard_negative_task_limit: int | None = None,
    stress_task_limit: int | None = None,
    workers: int = 1,
) -> BenchSummary:
    """Execute synthetic leakage benchmark on dev or locked held_out partition."""
    if workers < 1:
        msg = f"workers must be at least 1, got {workers}."
        raise ValueError(msg)
    if partition == BenchPartition.HELD_OUT:
        resolved_root = repo_root if repo_root is not None else Path.cwd()
        resolved_th = (
            thresholds_path
            if thresholds_path is not None
            else resolved_root / "bench" / "thresholds.json"
        )
        thresholds = verify_held_out_freeze(
            repo_root=resolved_root,
            thresholds_path=resolved_th,
        )

    part_tasks = (
        list(tasks_override)
        if tasks_override is not None
        else [t for t in generate_task_grid() if t.partition == partition]
    )
    if not part_tasks:
        msg = f"No tasks found for partition {partition!r}."
        raise ValueError(msg)

    templates = (
        tuple(templates_override) if templates_override is not None else CLEAN_TEMPLATE_NAMES
    )
    resolved_clean_reps = (
        clean_reps
        if clean_reps is not None
        else (
            max(1, math.ceil(600 / (len(part_tasks) * len(templates))))
            if partition == BenchPartition.HELD_OUT
            else 1
        )
    )
    resolved_inj_limit = injected_task_limit if injected_task_limit is not None else len(part_tasks)
    inj_tasks = part_tasks[: min(resolved_inj_limit, len(part_tasks))]
    resolved_hn_limit = (
        hard_negative_task_limit if hard_negative_task_limit is not None else len(part_tasks)
    )
    hn_tasks = part_tasks[: min(resolved_hn_limit, len(part_tasks))]
    resolved_st_limit = stress_task_limit if stress_task_limit is not None else len(part_tasks)
    st_tasks = part_tasks[: min(resolved_st_limit, len(part_tasks))]

    work_items: list[_WorkItem] = []
    for rep_idx in range(resolved_clean_reps):
        for task in part_tasks:
            for tmpl in templates:
                run_seed = int(task.seed ^ (rep_idx * 1009))
                run_id = f"clean_{task.task_id}_{tmpl}_r{rep_idx}"
                work_items.append(
                    _WorkItem(
                        run_id=run_id,
                        partition=partition,
                        task=task,
                        template_name=tmpl,
                        case_kind="clean_template",
                        case_label=tmpl,
                        rep_idx=rep_idx,
                        leak_class=None,
                        intensity=BenchIntensity.CLEAN,
                        thresholds=thresholds,
                        seed=run_seed,
                    )
                )

    for task in hn_tasks:
        for hn_idx, hn_name in enumerate(HARD_NEGATIVE_NAMES):
            run_seed = int(task.seed ^ ((hn_idx + 1) * 3001))
            run_id = f"hard_neg_{hn_name}_{task.task_id}"
            work_items.append(
                _WorkItem(
                    run_id=run_id,
                    partition=partition,
                    task=task,
                    template_name=hn_name,
                    case_kind="hard_negative",
                    case_label=hn_name,
                    rep_idx=0,
                    leak_class=None,
                    intensity=BenchIntensity.CLEAN,
                    thresholds=thresholds,
                    seed=run_seed,
                )
            )

    for task in st_tasks:
        for st_idx, st_name in enumerate(HARD_POSITIVE_NAMES):
            run_seed = int(task.seed ^ ((st_idx + 1) * 5003))
            run_id = f"stress_{st_name}_{task.task_id}"
            work_items.append(
                _WorkItem(
                    run_id=run_id,
                    partition=partition,
                    task=task,
                    template_name=st_name,
                    case_kind="stress",
                    case_label=st_name,
                    rep_idx=0,
                    leak_class=None,
                    intensity=BenchIntensity.CLEAN,
                    thresholds=thresholds,
                    seed=run_seed,
                )
            )

    for task_idx, task in enumerate(inj_tasks):
        tmpl = templates[task_idx % len(templates)]
        for cls in BENCH_ALL_CLASSES:
            for inten in INJECTION_INTENSITIES:
                run_seed = int(task.seed ^ (len(work_items) + 17))
                run_id = f"inj_{cls.value}_{inten.value}_{task.task_id}_{tmpl}"
                work_items.append(
                    _WorkItem(
                        run_id=run_id,
                        partition=partition,
                        task=task,
                        template_name=tmpl,
                        case_kind="injected",
                        case_label=f"{cls.value}_{inten.value}",
                        rep_idx=0,
                        leak_class=cls,
                        intensity=inten,
                        thresholds=thresholds,
                        seed=run_seed,
                    )
                )

    if workers == 1:
        records = [_execute_work_item(item) for item in work_items]
    else:
        prior_env = {key: os.environ.get(key) for key in _WORKER_THREAD_ENV_KEYS}
        for key in _WORKER_THREAD_ENV_KEYS:
            os.environ.setdefault(key, "1")
        try:
            mp_ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=mp_ctx,
                initializer=_worker_init,
            ) as pool:
                records = list(pool.map(_execute_work_item, work_items, chunksize=8))
        finally:
            for key, old_val in prior_env.items():
                if old_val is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = old_val

    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_lines = [
        canonical_json_str(normalize_for_canonical_json(r.model_dump(mode="json"))) for r in records
    ]
    jsonl_text = "\n".join(jsonl_lines) + "\n"
    runs_path = output_dir / "runs.jsonl"
    runs_path.write_text(jsonl_text, encoding="utf-8")
    runs_sha = f"sha256:{hashlib.sha256(jsonl_text.encode('utf-8')).hexdigest()}"
    parsed_records = [
        BenchRunRecord.model_validate_json(line)
        for line in runs_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    summary = _aggregate_summary(
        partition=partition,
        thresholds=thresholds,
        records=parsed_records,
        runs_sha256=runs_sha,
    )
    summary_payload = normalize_for_canonical_json(summary.model_dump(mode="json"))
    (output_dir / "summary.json").write_text(
        json.dumps(summary_payload, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "bench_table.md").write_text(
        _render_markdown_table(summary),
        encoding="utf-8",
    )
    return summary
