# Leak Taxonomy (v1)

## 1. Scope and audit modes

Tribunal audits an evaluation, not a model. An evaluation consists of a dataset,
a split specification, a feature pipeline, a model, and a reported metric.

Two audit modes exist. Every detector declares which it requires.

- White-box: the pipeline is packaged through the Tribunal Pipeline interface
  (feature builder, fit, predict). Detectors may re-execute the pipeline on
  perturbed inputs.
- Artifact-only: the auditor receives only materialized tables (features, labels,
  split indices, trial log). Detectors may inspect but not re-execute.

Detectors that cannot run in the supplied mode return UNDETECTABLE, never PASS.

## 2. Leak classes

For each class: definition, injector (for benchmarking), detector, mode, limits.

### L1 Target-derived feature
- Definition: a feature value at time t is a function of the target at time t' > t.
- Injector: add a feature equal to the target shifted forward by k steps, with
  optional noise at intensity levels.
- Detector: perturbation test. Replace all raw data after t with resampled values,
  rebuild features at t, flag any change beyond numerical tolerance.
- Mode: white-box.
- Limits: cannot detect leakage through external data the pipeline fetches
  nondeterministically.

### L2 Full-data preprocessing
- Definition: a fitted transform (scaler, imputer, selector, encoder) uses rows
  from the test partition.
- Injector: fit the transform on train plus test.
- Detector: perturb test rows only, refit, and flag any change in transformed
  train rows or fitted parameters.
- Mode: white-box.
- Limits: transforms fitted outside the packaged pipeline are invisible.

### L3 Overlapping label windows
- Definition: a train label interval intersects a test interval or its embargo.
- Injector: use horizon h with purge and embargo set to zero.
- Detector: interval intersection check using the horizon declared in the claim.
- Mode: artifact-only or white-box.
- Limits: depends on the declared horizon being truthful.

### L4 Cross-split duplicates
- Definition: identical or near-identical rows appear in both train and test.
- Injector: copy a fraction p of train rows into test, with and without noise.
- Detector: exact row hashing, plus nearest-neighbor distance below a threshold
  calibrated on the development set.
- Mode: artifact-only.
- Limits: semantic duplicates (same entity, different representation) are not
  detected.

### L5 Test-set model selection
- Definition: hyperparameters, features, or model family were chosen using
  performance on the final evaluation partition.
- Injector: tune on the test partition, then report test.
- Detector: audit of the trial log. Flag any trial whose evaluation partition
  overlaps the final partition.
- Mode: artifact-only (requires a trial log).
- Limits: detects only tuning that was logged. Unlogged tuning is undetectable,
  and the report must state this.

### L6 Shuffled CV on dependent data
- Definition: random k-fold is used on a target with significant serial
  dependence.
- Injector: replace temporal splits with shuffled splits.
- Detector: Ljung-Box test on the target, combined with a check that folds are
  non-contiguous in time.
- Mode: artifact-only.
- Limits: dependence structures other than serial (grouped, spatial) need
  separate detectors and are out of scope for v1.

### L7 Survivorship in the universe
- Definition: the universe is defined using information about which entities
  survived to a later date.
- Injector: restrict a historical universe to currently listed entities.
- Detector: membership-as-of-date comparison against a reference constituent
  history.
- Mode: artifact-only.
- Limits: requires a reference history. With free data it is usually absent, in
  which case the result is UNDETECTABLE and the report discloses the bias
  direction.

### L8 Window boundary off-by-one
- Definition: a rolling or lagged feature at time t includes data from time t or
  later.
- Injector: use a rolling window that includes the current observation.
- Detector: sentinel test. Change the raw value at t, rebuild features at t, and
  flag any change.
- Mode: white-box.
- Limits: same as L1.

## 3. Benchmark protocol

- Tasks: a fixed set of synthetic tasks (known signal strength, including zero)
  and real tasks built from public data. Stored with content hashes.
- Intensities: each injector runs at three declared intensities.
- Clean controls: every task also runs with no injection to measure the
  false-positive rate.
- Threshold discipline: detector thresholds are tuned on a development set of
  tasks. Reported results come from a disjoint held-out set. Thresholds are
  frozen and committed before the held-out run.
- Metrics per class and per intensity: recall and false-positive rate, each with
  a Wilson 95 percent confidence interval, over at least 200 runs per cell where
  computationally feasible, with the actual n reported.
- Classes with recall below the declared bar are reported as such. They are not
  removed from the report.
- Everything is produced by `make bench`, deterministic given the seed list.
