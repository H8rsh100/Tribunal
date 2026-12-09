"""Verdict decision engine implementing VERDICT_RULES.md v2 rules 1-8 and 10."""

from __future__ import annotations

import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from tribunal import __version__
from tribunal.snapshots import SnapshotIntegrityError, SnapshotManifest, verify_snapshot
from tribunal.spec import (
    BaselineName,
    ClaimSpec,
    JsonValue,
    PrimaryMetric,
    canonical_json_bytes,
    canonical_json_str,
    normalize_for_canonical_json,
    sha256_canonical,
)
from tribunal.tests_stat import (
    StatTestResult,
    compute_loss_differential,
    compute_power_for_test_result,
    diebold_mariano_test,
    exact_binomial_test,
    hac_t_test,
    holm_bonferroni,
    mcnemar_exact_test,
)

FloatArray = NDArray[np.float64]


class VerdictStatus(StrEnum):
    """Top-level claim verdict outcomes."""

    PASS = "PASS"
    FAIL = "FAIL"
    INCONCLUSIVE = "INCONCLUSIVE"


class VerdictReasonCode(StrEnum):
    """Machine-readable deciding rule reason codes."""

    SNAPSHOT_MISMATCH = "SNAPSHOT_MISMATCH"
    LEAKAGE_DETECTED = "LEAKAGE_DETECTED"
    UNDERPOWERED = "UNDERPOWERED"
    LEAKAGE_UNDETECTABLE = "LEAKAGE_UNDETECTABLE"
    NO_EFFECT_OVER_BASELINE = "NO_EFFECT_OVER_BASELINE"
    EFFECT_BELOW_MINIMUM = "EFFECT_BELOW_MINIMUM"
    EFFECT_UNRESOLVED = "EFFECT_UNRESOLVED"
    FOLD_INCONSISTENT = "FOLD_INCONSISTENT"
    PASS = "PASS"


class DetectorStatus(StrEnum):
    """Per-detector audit result status."""

    DETECTED = "DETECTED"
    NOT_DETECTED = "NOT_DETECTED"
    UNDETECTABLE = "UNDETECTABLE"


class DetectorOutcome(BaseModel):
    """Structured outcome from a leakage detector (or empty in Phase 1)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    detector_id: str
    status: DetectorStatus
    detail: str = ""


@dataclass(frozen=True, slots=True)
class FoldInput:
    """Model and registered-baseline outputs on a single walk-forward fold."""

    fold_index: int
    target: FloatArray
    model_predictions: FloatArray
    baseline_predictions: Mapping[BaselineName, FloatArray]
    fixed_baseline_accuracy: float | None = None


class BaselineEvaluation(BaseModel):
    """Per-baseline statistical test, CI, power, and fold-consistency summary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    baseline: BaselineName
    test_name: str
    raw_p_value: float
    holm_p_value: float
    effect: float
    ci_low: float
    ci_high: float
    power: float
    mde: float
    variance_estimate: float
    effective_sample_size: float
    fold_effects: tuple[float, ...]
    fold_consistency: float


class VerdictRecord(BaseModel):
    """Immutable, content-hashed output record specified in VERDICT_RULES.md section 5."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    claim_id: str
    snapshot_id: str
    verdict: VerdictStatus
    reason_code: VerdictReasonCode
    deciding_rule: int
    stages_evaluated: tuple[str, ...]
    stage_evidence: dict[str, JsonValue]
    baseline_results: tuple[BaselineEvaluation, ...]
    deflation: None
    detector_outcomes: tuple[DetectorOutcome, ...]
    engine_version: int
    software_version: str
    git_commit: str
    seed: int
    record_hash: str

    def canonical_bytes(self) -> bytes:
        """Return canonical UTF-8 JSON bytes of the complete record."""
        return canonical_json_bytes(self.model_dump(mode="json"))

    def canonical_json(self) -> str:
        """Return canonical UTF-8 JSON string of the complete record."""
        return canonical_json_str(self.model_dump(mode="json"))


def _resolve_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _build_record(
    *,
    claim_id: str,
    snapshot_id: str,
    verdict: VerdictStatus,
    reason_code: VerdictReasonCode,
    deciding_rule: int,
    stages_evaluated: tuple[str, ...],
    stage_evidence: dict[str, JsonValue],
    baseline_results: tuple[BaselineEvaluation, ...],
    detector_outcomes: tuple[DetectorOutcome, ...],
    git_commit: str,
    seed: int,
) -> VerdictRecord:
    body: dict[str, object] = {
        "claim_id": claim_id,
        "snapshot_id": snapshot_id,
        "verdict": verdict.value,
        "reason_code": reason_code.value,
        "deciding_rule": deciding_rule,
        "stages_evaluated": list(stages_evaluated),
        "stage_evidence": stage_evidence,
        "baseline_results": [b.model_dump(mode="json") for b in baseline_results],
        "deflation": None,
        "detector_outcomes": [d.model_dump(mode="json") for d in detector_outcomes],
        "engine_version": 1,
        "software_version": __version__,
        "git_commit": git_commit,
        "seed": seed,
    }
    record_hash = sha256_canonical(body)
    return VerdictRecord(
        claim_id=claim_id,
        snapshot_id=snapshot_id,
        verdict=verdict,
        reason_code=reason_code,
        deciding_rule=deciding_rule,
        stages_evaluated=stages_evaluated,
        stage_evidence=stage_evidence,
        baseline_results=baseline_results,
        deflation=None,
        detector_outcomes=detector_outcomes,
        engine_version=1,
        software_version=__version__,
        git_commit=git_commit,
        seed=seed,
        record_hash=record_hash,
    )


def _evaluate_baseline(
    spec: ClaimSpec,
    baseline: BaselineName,
    ordered_folds: Sequence[FoldInput],
) -> tuple[StatTestResult, tuple[float, ...], float, float | None]:
    fold_effects: list[float] = []
    all_targets: list[FloatArray] = []
    all_model: list[FloatArray] = []
    all_base: list[FloatArray] = []
    fixed_rate: float | None = None

    for fold in ordered_folds:
        if baseline not in fold.baseline_predictions:
            msg = f"Missing predictions for registered baseline {baseline.value!r}."
            raise ValueError(msg)
        y = np.asarray(fold.target, dtype=np.float64)
        m = np.asarray(fold.model_predictions, dtype=np.float64)
        b = np.asarray(fold.baseline_predictions[baseline], dtype=np.float64)
        if y.shape != m.shape or y.shape != b.shape or y.size == 0:
            msg = "Fold target, model, and baseline arrays must be non-empty of equal shape."
            raise ValueError(msg)

        all_targets.append(y)
        all_model.append(m)
        all_base.append(b)

        if spec.primary_metric == PrimaryMetric.ACCURACY:
            if fold.fixed_baseline_accuracy is not None:
                fixed_rate = fold.fixed_baseline_accuracy
                fold_eff = float(np.mean(m == y)) - fold.fixed_baseline_accuracy
            else:
                fold_eff = float(np.mean(m == y) - np.mean(b == y))
        elif spec.primary_metric == PrimaryMetric.MEAN_EXCESS_RETURN_NET:
            fold_eff = float(np.mean(m - b))
        else:
            diff = compute_loss_differential(spec.primary_metric, y, m, b)
            fold_eff = float(np.mean(diff))
        fold_effects.append(fold_eff)

    cat_y = np.concatenate(all_targets)
    cat_m = np.concatenate(all_model)
    cat_b = np.concatenate(all_base)

    if spec.primary_metric == PrimaryMetric.ACCURACY:
        if fixed_rate is not None:
            correct = np.asarray(cat_m == cat_y, dtype=np.bool_)
            res = exact_binomial_test(
                successes=int(np.sum(correct)),
                n=int(correct.size),
                baseline_rate=fixed_rate,
                alpha=spec.alpha,
            )
        else:
            m_ok = np.asarray(cat_m == cat_y, dtype=np.bool_)
            b_ok = np.asarray(cat_b == cat_y, dtype=np.bool_)
            res = mcnemar_exact_test(m_ok, b_ok, alpha=spec.alpha)
    elif spec.primary_metric == PrimaryMetric.MEAN_EXCESS_RETURN_NET:
        res = hac_t_test(cat_m - cat_b, alpha=spec.alpha)
    else:
        diff_all = compute_loss_differential(spec.primary_metric, cat_y, cat_m, cat_b)
        res = diebold_mariano_test(diff_all, horizon=spec.horizon, alpha=spec.alpha)

    consistency = float(sum(1 for eff in fold_effects if eff > 0.0)) / float(len(fold_effects))
    return res, tuple(fold_effects), consistency, fixed_rate


def evaluate_claim(
    spec: ClaimSpec,
    parquet_path: Path | str,
    manifest: SnapshotManifest | Path | str,
    fold_evaluations: Sequence[FoldInput],
    *,
    expected_snapshot_id: str | None = None,
    detector_outcomes: Sequence[DetectorOutcome] = (),
    git_commit: str | None = None,
) -> VerdictRecord:
    """Evaluate a frozen ClaimSpec under VERDICT_RULES.md v2 rules 1-8 and 10."""
    if not fold_evaluations:
        msg = "fold_evaluations must contain at least one fold."
        raise ValueError(msg)

    resolved_commit = _resolve_git_commit() if git_commit is None else git_commit
    detectors_tuple = tuple(detector_outcomes)
    evidence: dict[str, JsonValue] = {
        "spec_validation": {"claim_id": spec.claim_id, "engine_version": 1},
    }

    # Stage 2 / Rule 1: Snapshot integrity.
    try:
        verified_manifest = verify_snapshot(
            parquet_path,
            manifest,
            expected_snapshot_id=expected_snapshot_id,
        )
        snapshot_id = verified_manifest.snapshot_id
        evidence["snapshot_integrity"] = {"verified": True, "snapshot_id": snapshot_id}
    except (SnapshotIntegrityError, FileNotFoundError, ValueError) as exc:
        evidence["snapshot_integrity"] = {"verified": False, "error": str(exc)}
        return _build_record(
            claim_id=spec.claim_id,
            snapshot_id=expected_snapshot_id or "invalid",
            verdict=VerdictStatus.FAIL,
            reason_code=VerdictReasonCode.SNAPSHOT_MISMATCH,
            deciding_rule=1,
            stages_evaluated=("spec_validation", "snapshot_integrity"),
            stage_evidence=evidence,
            baseline_results=(),
            detector_outcomes=detectors_tuple,
            git_commit=resolved_commit,
            seed=spec.seed,
        )

    # Stage 3 / Rule 2: Any detector firing halts immediately.
    detected = [d.detector_id for d in detectors_tuple if d.status == DetectorStatus.DETECTED]
    evidence["leakage_detectors"] = {
        "evaluated_count": len(detectors_tuple),
        "detected": list(detected),
        "note": (
            "No leakage detectors evaluated (engine_version=1)."
            if not detectors_tuple
            else "Detector outcomes supplied by caller."
        ),
    }
    if detected:
        return _build_record(
            claim_id=spec.claim_id,
            snapshot_id=snapshot_id,
            verdict=VerdictStatus.FAIL,
            reason_code=VerdictReasonCode.LEAKAGE_DETECTED,
            deciding_rule=2,
            stages_evaluated=("spec_validation", "snapshot_integrity", "leakage_detectors"),
            stage_evidence=evidence,
            baseline_results=(),
            detector_outcomes=detectors_tuple,
            git_commit=resolved_commit,
            seed=spec.seed,
        )

    # Stage 4-6a computations for all registered baselines.
    ordered_folds = sorted(fold_evaluations, key=lambda f: f.fold_index)
    raw_results: list[
        tuple[BaselineName, StatTestResult, tuple[float, ...], float, float, float]
    ] = []
    for baseline in spec.registered_baselines:
        test_res, fold_effs, consistency, fixed_rate = _evaluate_baseline(
            spec, baseline, ordered_folds
        )
        power_est = compute_power_for_test_result(
            test_res,
            spec.delta,
            target_power=0.80,
            baseline_rate=fixed_rate,
        )
        raw_results.append(
            (baseline, test_res, fold_effs, consistency, power_est.power, power_est.mde)
        )

    holm_pvals = holm_bonferroni([item[1].p_value for item in raw_results])
    baseline_evals = tuple(
        BaselineEvaluation(
            baseline=baseline,
            test_name=test_res.test_name,
            raw_p_value=test_res.p_value,
            holm_p_value=holm_p,
            effect=test_res.effect,
            ci_low=test_res.ci_low,
            ci_high=test_res.ci_high,
            power=power_val,
            mde=mde_val,
            variance_estimate=test_res.variance_estimate,
            effective_sample_size=test_res.effective_sample_size,
            fold_effects=fold_effs,
            fold_consistency=consistency,
        )
        for (baseline, test_res, fold_effs, consistency, power_val, mde_val), holm_p in zip(
            raw_results, holm_pvals, strict=True
        )
    )

    evidence["power_analysis"] = normalize_for_canonical_json(
        {
            b.baseline.value: {
                "power": b.power,
                "mde": b.mde,
                "variance_estimate": b.variance_estimate,
            }
            for b in baseline_evals
        }
    )

    # Rule 3: UNDERPOWERED (power < 0.80).
    if any(b.power < 0.80 for b in baseline_evals):
        return _build_record(
            claim_id=spec.claim_id,
            snapshot_id=snapshot_id,
            verdict=VerdictStatus.INCONCLUSIVE,
            reason_code=VerdictReasonCode.UNDERPOWERED,
            deciding_rule=3,
            stages_evaluated=(
                "spec_validation",
                "snapshot_integrity",
                "leakage_detectors",
                "power_analysis",
            ),
            stage_evidence=evidence,
            baseline_results=baseline_evals,
            detector_outcomes=detectors_tuple,
            git_commit=resolved_commit,
            seed=spec.seed,
        )

    # Rule 4: LEAKAGE_UNDETECTABLE unless risk explicitly accepted.
    accepted = set(spec.accepted_undetectable_risks)
    unaccepted_undetectable = [
        d.detector_id
        for d in detectors_tuple
        if d.status == DetectorStatus.UNDETECTABLE and d.detector_id not in accepted
    ]
    if unaccepted_undetectable:
        evidence["leakage_detectors"] = normalize_for_canonical_json(
            {
                "evaluated_count": len(detectors_tuple),
                "detected": [],
                "unaccepted_undetectable": unaccepted_undetectable,
            }
        )
        return _build_record(
            claim_id=spec.claim_id,
            snapshot_id=snapshot_id,
            verdict=VerdictStatus.INCONCLUSIVE,
            reason_code=VerdictReasonCode.LEAKAGE_UNDETECTABLE,
            deciding_rule=4,
            stages_evaluated=(
                "spec_validation",
                "snapshot_integrity",
                "leakage_detectors",
                "power_analysis",
            ),
            stage_evidence=evidence,
            baseline_results=baseline_evals,
            detector_outcomes=detectors_tuple,
            git_commit=resolved_commit,
            seed=spec.seed,
        )

    stages_full = (
        "spec_validation",
        "snapshot_integrity",
        "leakage_detectors",
        "power_analysis",
        "primary_tests",
        "multiplicity_6a",
    )
    evidence["multiplicity_6a"] = normalize_for_canonical_json(
        {
            b.baseline.value: {"raw_p_value": b.raw_p_value, "holm_p_value": b.holm_p_value}
            for b in baseline_evals
        }
    )

    # Rule 5: NO_EFFECT_OVER_BASELINE.
    if any(b.holm_p_value >= spec.alpha for b in baseline_evals):
        return _build_record(
            claim_id=spec.claim_id,
            snapshot_id=snapshot_id,
            verdict=VerdictStatus.FAIL,
            reason_code=VerdictReasonCode.NO_EFFECT_OVER_BASELINE,
            deciding_rule=5,
            stages_evaluated=stages_full,
            stage_evidence=evidence,
            baseline_results=baseline_evals,
            detector_outcomes=detectors_tuple,
            git_commit=resolved_commit,
            seed=spec.seed,
        )

    # Rule 6: EFFECT_BELOW_MINIMUM (upper CI bound < delta).
    if any(b.ci_high < spec.delta for b in baseline_evals):
        return _build_record(
            claim_id=spec.claim_id,
            snapshot_id=snapshot_id,
            verdict=VerdictStatus.FAIL,
            reason_code=VerdictReasonCode.EFFECT_BELOW_MINIMUM,
            deciding_rule=6,
            stages_evaluated=stages_full,
            stage_evidence=evidence,
            baseline_results=baseline_evals,
            detector_outcomes=detectors_tuple,
            git_commit=resolved_commit,
            seed=spec.seed,
        )

    # Rule 7: EFFECT_UNRESOLVED (effect < delta <= ci_high).
    if any(b.effect < spec.delta for b in baseline_evals):
        return _build_record(
            claim_id=spec.claim_id,
            snapshot_id=snapshot_id,
            verdict=VerdictStatus.INCONCLUSIVE,
            reason_code=VerdictReasonCode.EFFECT_UNRESOLVED,
            deciding_rule=7,
            stages_evaluated=stages_full,
            stage_evidence=evidence,
            baseline_results=baseline_evals,
            detector_outcomes=detectors_tuple,
            git_commit=resolved_commit,
            seed=spec.seed,
        )

    # Rule 8: FOLD_INCONSISTENT.
    if any(b.fold_consistency < spec.min_fold_consistency for b in baseline_evals):
        return _build_record(
            claim_id=spec.claim_id,
            snapshot_id=snapshot_id,
            verdict=VerdictStatus.FAIL,
            reason_code=VerdictReasonCode.FOLD_INCONSISTENT,
            deciding_rule=8,
            stages_evaluated=stages_full,
            stage_evidence=evidence,
            baseline_results=baseline_evals,
            detector_outcomes=detectors_tuple,
            git_commit=resolved_commit,
            seed=spec.seed,
        )

    # Rule 10: PASS (rule 9 global deflation deferred to Phase 2).
    return _build_record(
        claim_id=spec.claim_id,
        snapshot_id=snapshot_id,
        verdict=VerdictStatus.PASS,
        reason_code=VerdictReasonCode.PASS,
        deciding_rule=10,
        stages_evaluated=stages_full,
        stage_evidence=evidence,
        baseline_results=baseline_evals,
        detector_outcomes=detectors_tuple,
        git_commit=resolved_commit,
        seed=spec.seed,
    )


def write_verdict_record(record: VerdictRecord, output_dir: Path | str) -> Path:
    """Persist an immutable content-hashed VerdictRecord JSON without overwriting."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{record.record_hash}.json"
    if target.exists():
        msg = (
            f"Verdict record {target} already exists; records are immutable and never overwritten."
        )
        raise FileExistsError(msg)
    target.write_text(record.canonical_json() + "\n", encoding="utf-8")
    return target
