# Phase 3 Specification (v1)

Scope: leakage detectors L1 to L8 (per LEAK_TAXONOMY.md v2), injectors,
synthetic task generator, benchmark runner with dev and held-out discipline,
verdict engine integration, and the leakage canary demonstration. Nothing from
Phase 4 or later.

## 0. Pre-work (do first)

- DEV record: Contract Amendment 3 is LEAK_TAXONOMY.md v2. Track this file and
  this spec.
- Correction from the owner: in the Phase 2 spec, the second external library
  was named "holdout", which is a different, unrelated package. The intended
  package is likely "holdout-backtest" on PyPI. Evaluate it as a second
  independent implementation of DSR and PBO (check license, version, API,
  maintenance). If it is usable and compatible, add it as a dev-only dependency
  and extend test_cross_checks.py; if not, record why in DEVIATIONS.md. Do not
  block the rest of Phase 3 on this.

## 1. Packages

- leakage: pipeline contract (protocol classes), detectors, UNDETECTABLE reason
  codes, DetectorOutcome records consumed by the verdict engine.
- bench (top-level directory plus a tribunal.bench package if needed): task
  generator, clean pipeline templates, injectors, runner, results writer.

## 2. Pipeline contract implementation

Implement exactly the contract in LEAK_TAXONOMY.md section 1.1 with typed
Protocols and a PipelineSpec dataclass that records availability_lag and the
target and feature-input column names. Provide a determinism checker used by
every white-box detector. Detectors never mutate their inputs.

## 3. Detectors

Implement per LEAK_TAXONOMY.md v2:
- lookahead (L1 and L8, probes A and B), seeded, K sampled times, tolerance
  from the frozen thresholds file.
- full_data_preprocessing (L2).
- overlapping_label_windows (L3), reusing the interval logic of the splitters.
- cross_split_duplicates (L4): exact hash plus nearest-neighbor with scikit-learn
  after standardizing with train statistics.
- test_set_selection (L5): SelectionLog data model and audit.
- shuffled_cv_dependence (L6): Ljung-Box via statsmodels plus fold contiguity.
- survivorship_universe (L7): universe table and reference history data model.

Each detector returns DetectorOutcome with: class id, status (DETECTED,
NOT_DETECTED, UNDETECTABLE), reason code, evidence (counts, example rows or
columns by index only), parameters used, and the seed. Evidence never contains
raw data values beyond index and column names.

## 4. Synthetic tasks and clean pipelines

- Generator: financial-like series with controlled predictability: AR(1) and
  GARCH(1,1) style returns, a set of exogenous input columns, signal strength
  grid including exactly zero, task lengths 750 to 3000 rows, horizons 1 and 5.
- At least four clean pipeline templates: (a) lagged returns plus rolling
  mean and volatility features with logistic regression, (b) technical-style
  indicators with gradient boosting (LightGBM), (c) standardized features with
  PCA then ridge, (d) many lags with ridge. Each template declares its own
  availability_lag and fits every statistic on train_idx only.
- Real-data tasks are not built in Phase 3 (no network, no new data sources).
  The benchmark therefore measures detector behavior on synthetic tasks only.
  Real-world precision is measured later in the audit study (Phase 6). State
  this limitation in the bench README and in the results header.

## 5. Injectors

One injector per class in LEAK_TAXONOMY.md v2, each parameterized by the
intensity levels in section 3 of that file. Injectors wrap a clean pipeline and
return a leaky pipeline (white-box classes) or leaky artifacts (artifact-only
classes). Injectors must be unit-tested to confirm they actually introduce the
leak, by showing a measurable optimistic bias in the evaluation metric on a
zero-signal task for the high-intensity setting (a model with no true signal
scores significantly above the null).

## 6. Benchmark runner

- Deterministic: all randomness derives from a committed seed list.
- Outputs: bench/results/runs.jsonl (one record per run: task id, template,
  class, intensity, detector statuses, seed), bench/results/summary.json, and
  bench/results/bench_table.md with recall and FPR per class and intensity,
  Wilson intervals, n per cell, the cross-firing confusion matrix, the
  deterministic-by-construction labels, and the gate decision per class.
- Two modes: make bench-dev (dev set only, used for tuning and for the
  false-positive rate) and make bench (held-out set, refuses to run unless the
  conditions in LEAK_TAXONOMY.md section 3 hold).
- Runtime budget: make bench should finish within about 60 minutes on a laptop
  CPU. If the target n per cell is not feasible, reduce n and document the exact
  n in the table.

## 7. Verdict engine integration

- A function run_detectors(claim, artifacts) returning the list of
  DetectorOutcome objects in the form the engine already accepts.
- Integration tests: a clean claim passes rules 1 to 4 and reaches the
  statistical rules; a claim with a leaky pipeline returns FAIL
  LEAKAGE_DETECTED; a nondeterministic pipeline returns INCONCLUSIVE
  LEAKAGE_UNDETECTABLE. Engine version stays 2. Schema stays 2. Phase 1 and
  Phase 2 regression hashes must not change.

## 8. Leakage canary demonstration

examples/leakage_canary.py (plus a test): build a zero-signal task, add a leaky
feature, show the naive evaluation reporting a high Sharpe ratio or accuracy,
then run the audit and show FAIL LEAKAGE_DETECTED with the evidence. The script
prints a compact report and writes a JSON record. All numbers come from the run.

## 9. Dependencies

Approved: scikit-learn, lightgbm. Each needs a justification line in its commit
body. No network access.

## 10. Process with a mandatory stop

Work in this order. Tasks 1 to 6 are normal. After task 7 you must STOP.

 1. DEV record and file tracking, then the holdout-backtest evaluation.
 2. leakage: pipeline contract and determinism checker.
 3. leakage: detectors for artifact-only classes (L3, L4, L5, L6, L7) with
    unit tests.
 4. leakage: white-box detectors (lookahead, full-data preprocessing) with unit
    tests, including hand-built leaky and clean pipelines.
 5. bench: task generator, clean templates, injectors with the bias tests.
 6. bench: runner, make bench-dev, results writer.
 7. Run the dev benchmark. Tune detector hyperparameters on the dev set only so
    each detector has dev false-positive rate at most 0.05. Write
    bench/thresholds.json. STOP. Do not freeze, do not tag, do not run the
    held-out set. Report the dev results table, the chosen hyperparameters, and
    anything that looks weak or suspicious, and wait for the owner.

After the owner replies "freeze":
 8. Commit bench/thresholds.json, tag bench-thresholds-frozen, push.
 9. Run make bench (held-out). Commit results. Do not alter thresholds. If a
    detector looks wrong, record it in DEVIATIONS.md and report both outcomes.
10. Verdict engine integration and the canary demonstration.
11. Tag gate-3 only when the quality bars hold and the held-out results are
    committed. The gate-3 tag marks completion of the phase, not a pass of the
    kill criterion. The class pass/fail table is reported as is.

## 11. Quality bars

mypy --strict and ruff clean, CI green, coverage at least 90 percent on
leakage, nightly workflow updated, check_style passes, every number in the
bench README generated by a script.
