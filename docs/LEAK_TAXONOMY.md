# Leak Taxonomy (v2)

Amendment 3 (owner approved): defines the white-box pipeline contract and the
information convention, merges the L1 and L8 detectors into one look-ahead
detector with two probes, fixes per-class intensity definitions, defines
attribution rules, and makes the dev/held-out discipline enforceable. Class
definitions L1 to L8 are unchanged in meaning.

## 1. Scope and audit modes

Tribunal audits an evaluation, not a model. An evaluation consists of a dataset,
a split specification, a feature pipeline, a model, and a reported metric.

Two audit modes exist. Every detector declares which it requires.

- White-box: the pipeline is packaged through the Tribunal Pipeline contract
  below. Detectors may re-execute the pipeline on perturbed inputs.
- Artifact-only: the auditor receives only materialized tables (features,
  labels, split indices, selection logs, universe tables). Detectors may inspect
  but not re-execute.

Detectors that cannot run in the supplied mode, or whose preconditions fail,
return UNDETECTABLE with a reason code, never NOT_DETECTED.

### 1.1 White-box pipeline contract

A pipeline provides:
- build_features(raw, train_idx) -> features: a pure, deterministic function.
  raw is a table with a declared target column and declared feature-input
  columns. The result is row-aligned with raw. train_idx is the set of row
  indices of the training partition; any statistic fitted by the pipeline
  (scalers, imputers, selectors, decompositions) must be fitted from rows in
  train_idx only.
- fit_predict(features, target, train_idx, test_idx) -> predictions.
- availability_lag d (integer, at least 0), declared by the pipeline author and
  recorded in the verdict record: a feature in row t may depend only on raw rows
  with index at most t - d. The forbidden region for row t is every raw row with
  index greater than t - d.

Determinism precondition: two unperturbed executions of build_features on the
same inputs must be identical. If not, every white-box detector returns
UNDETECTABLE (reason NONDETERMINISTIC_PIPELINE).

## 2. Leak classes

### L1 and L8 Look-ahead (one detector, two probes)
- L1 definition (target-derived feature): a feature value at row t depends on
  the target at a later time. L8 definition (window boundary off-by-one): a
  rolling or lagged feature at row t includes data from the first forbidden row
  or later.
- Injectors: L1 adds a feature equal to the target series shifted forward by k
  steps (k at least 1, with optional noise). L8 uses a rolling or lagged window
  that includes the first forbidden row of a feature-input column.
- Detector (look-ahead): sample K row times t (seeded). For each t, build a
  perturbed copy of raw in which all values in the forbidden region of t are
  replaced by independent draws from the empirical distribution of the same
  column (seeded). Rebuild features. A finding is any change at or before row t
  beyond tolerance.
  - Probe A (target probe): perturb only the target column in the forbidden
    region.
  - Probe B (input probe): perturb only the non-target columns in the forbidden
    region.
  - The detector fires if either probe finds a change. The probe that fired is
    recorded as attribution (informational).
- Mode: white-box.
- Limits: sparse leaks are found with probability that grows with K. The report
  states K. Leakage through data the pipeline fetches outside raw is invisible.

### L2 Full-data preprocessing
- Definition: a fitted transform (scaler, imputer, selector, encoder,
  decomposition) uses rows from outside the training partition.
- Injector: fit the transform on all rows instead of train_idx.
- Detector: sample K perturbations in which rows outside train_idx are replaced
  by independent draws from the empirical distribution of each column. Rebuild
  features. A finding is any change in features of rows inside train_idx.
- Mode: white-box.
- Limits: transforms fitted outside the packaged pipeline are invisible.

### L3 Overlapping label windows
- Definition: a train label interval intersects a test interval or its embargo.
- Injector: reduce purge and embargo below the required amount.
- Detector: interval intersection check using the horizon declared in the claim.
- Mode: artifact-only or white-box.
- Limits: depends on the declared horizon being truthful. Deterministic by
  construction, and reported as such.

### L4 Cross-split duplicates
- Definition: identical or near-identical rows appear in both train and test.
- Injector: copy a fraction p of train rows into test, exact and with noise.
- Detector: exact row hashing, plus nearest-neighbor distance across splits
  below a threshold defined as a quantile of within-train nearest-neighbor
  distances (quantile frozen on the dev set).
- Mode: artifact-only.
- Limits: semantic duplicates (same entity, different representation) are not
  detected.

### L5 Test-set model selection
- Definition: hyperparameters, features, or model family were chosen using
  performance on the final evaluation partition.
- Injector: log trials whose evaluation partition overlaps the final partition.
- Detector: audit of a selection log (config hash, evaluation partition row
  indices). Flag any trial whose evaluation indices overlap the final partition.
- Mode: artifact-only (requires a selection log).
- Limits: detects only tuning that was logged. Unlogged tuning is undetectable,
  and the report must state this. Deterministic by construction, and reported as
  such.

### L6 Shuffled CV on dependent data
- Definition: random k-fold is used on a target with significant serial
  dependence.
- Injector: replace temporal splits with shuffled splits on an autocorrelated
  target.
- Detector: Ljung-Box test on the target (declared lag count), combined with a
  check that folds are non-contiguous in time.
- Mode: artifact-only.
- Limits: dependence structures other than serial (grouped, spatial) are out of
  scope for v1.

### L7 Survivorship in the universe
- Definition: the universe is defined using information about which entities
  survived to a later date.
- Injector: remove a fraction of entities that were members at the start date.
- Detector: membership-as-of-date comparison against a reference constituent
  history.
- Mode: artifact-only.
- Limits: requires a reference history. Without it the result is UNDETECTABLE
  (reason NO_REFERENCE_HISTORY) and the report discloses the bias direction.
  Deterministic given a reference, and reported as such.

## 3. Benchmark protocol

- Tasks: a fixed set of synthetic tasks (known signal strength including zero)
  with at least four distinct clean pipeline templates (different feature
  families and model families). Every task is stored with a content hash. Tasks
  are assigned to the dev set or the held-out set by a fixed hash rule
  (30 percent dev, 70 percent held-out) committed before any detector runs.
- Intensity levels (per class, low / medium / high):
  - L1 and L8: fraction of rows whose features leak, 0.02 / 0.10 / 0.50.
  - L2: share of the features whose transform is fit on all rows,
    0.125 / 0.5 / 1.0.
  - L3: shortfall of the required purge plus embargo, 0.25 / 0.5 / 1.0.
  - L4: fraction of test rows duplicated from train, 0.01 / 0.05 / 0.20.
  - L5: fraction of the final partition covered by a leaking trial,
    0.10 / 0.50 / 1.0.
  - L6: AR(1) coefficient of the target, 0.1 / 0.3 / 0.6.
  - L7: fraction of start-date members removed, 0.05 / 0.15 / 0.40.
- Clean controls: every task also runs with no injection, to measure the
  false-positive rate of every detector.
- Threshold discipline: detector hyperparameters (K, tolerance, NN-distance
  quantile, Ljung-Box lags and alpha, perturbation scheme) are tuned on the dev
  set only, so that the dev false-positive rate of each detector is at most 0.05
  on clean controls. They are written to bench/thresholds.json, committed,
  and tagged bench-thresholds-frozen before the held-out run. The held-out runner
  refuses to run unless the tag exists, the file hash matches, and the working
  tree is clean.
- Attribution: recall for class c is the fraction of injected-c runs in which
  detector c fires. False-positive rate for detector c is the fraction of clean
  runs in which it fires. Cross-firing of other detectors on injected runs is
  reported as a confusion matrix and is not counted as a false positive.
- Metrics per class and intensity: recall and false-positive rate, each with a
  Wilson 95 percent interval, with n reported. Target at least 200 injected runs
  per class and intensity cell on the held-out set and at least 600 clean runs
  per detector, reduced only with a documented reason.
- Gate rule (class passes): held-out recall pooled over medium and high
  intensities is at least 0.70 and held-out false-positive rate is at most 0.05.
  Low intensity is reported and not gated. Classes that are deterministic by
  construction (L3, L5, L7) are reported with that label and never presented as
  evidence of detector skill.
- Classes that fail are reported as weak. They are not removed from the report.
- Everything is produced by make bench, deterministic given the seed list.
