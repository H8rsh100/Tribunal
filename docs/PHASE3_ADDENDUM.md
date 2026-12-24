# Phase 3 Addendum: Pre-freeze hardening (Amendment 4, owner approved)

Status: the dev benchmark from the first stop point is accepted as a working
baseline but not as a basis for the freeze. This addendum defines additional
work to be completed on the dev side only, followed by a second mandatory stop.
LEAK_TAXONOMY.md v2 and the gate rule are unchanged. Held-out data stays
untouched.

## 1. Why the first dev result is not enough

- Recall is 1.0 in almost every empirical cell, including intensity 0.02 with
  only 10 sampled times. The detector compares all rows at or before each
  sampled time, so sparse leaks are caught by volume of rows, not by luck of
  sampling. The benchmark has a ceiling effect and cannot show where the
  detectors fail.
- n is 10 per cell. The planned target was 200.
- The clean-control false-positive rate comes from four simple templates written
  by the same author as the detectors. It does not show that legitimate
  pipelines with unusual structure stay quiet.
- An injector was modified during dev tuning after cross-firing was observed.
  That is acceptable before the freeze, but it must be recorded.

## 2. Required work (all on the dev side)

### 2.1 Sample size
- Generate additional synthetic tasks so the total is at least 300, using the
  same hash-based partition rule. Existing task IDs keep their partitions.
- Target: held-out n of at least 200 per class and intensity cell (each held-out
  task contributes at most one run per cell) and at least 600 clean runs per
  detector (several clean templates per task). Report the runtime.
- Do not run or inspect the held-out partition while doing this. Verify the
  partition counts using task metadata only.

### 2.2 Detector sampling
- Set lookahead K to 50 and L2 perturbations to 20 unless the measured runtime
  per audit is prohibitive; if so, state the measured runtime and the value
  chosen and why. Record the choice rule in thresholds.json comments: K is the
  largest value whose per-audit runtime stays within the declared budget.
- Time sampling for the look-ahead probes: at least half of the K sampled times
  are drawn from the test rows (test_idx) including fold start and end rows,
  the rest uniformly. Seeded and recorded.

### 2.3 Hard negatives (clean pipelines, every detector must stay NOT_DETECTED)
Added to the clean-control pool and therefore gated (false-positive rate at most
0.05 per detector over the whole clean pool, and reported separately for the
hard-negative subset):
- N1: expanding-window standardization using rows up to t only.
- N2: long-memory EWMA features (span 250) and cumulative sums of past values.
- N3: a scikit-learn Pipeline with imputer, scaler, and model, with 5 percent
  missing input values, fitted strictly on train_idx.
- N4: features using the target at exactly lag d, including a rolling window
  that ends exactly at the last allowed row.
- N5: rolling-window rank features (rank within a trailing window).
- N6: calendar features derived from the index.
If a detector fires on any hard negative, fix the detector on dev (without using
held-out data) and record the change in DEVIATIONS.md.

### 2.4 Hard positives (stress cells, informational, not gated)
Each stress cell reports recall with a Wilson interval and n. Failures are
disclosed as limitations and are not used to alter the gate rule.
- P1: leak confined to rows in the test partition only.
- P2: rare-conditional leak: the feature uses the future target only when a
  rare event occurs (input above its 98th train percentile, about 2 percent of
  rows).
- P3: stateful pipeline (hidden module-level state that changes outputs between
  calls). Required outcome: UNDETECTABLE with reason NONDETERMINISTIC_PIPELINE.
  A NOT_DETECTED result counts as a failure of this cell.
- P4: needle in a haystack: one leaking feature among 30 otherwise clean features.
- P5: leak through a global percentile-rank transform over the full series.

Documented non-goal (no cell, stated in the README): leakage already present in
the raw data supplied to the pipeline is undetectable by perturbation.

### 2.5 Freeze scope
At freeze, thresholds.json must also contain a content hash of the
src/tribunal/leakage and src/tribunal/bench source trees. The held-out runner
refuses to run unless those hashes still match the tagged commit. The freeze
therefore covers detectors, injectors, templates, hard negatives, and stress
pipelines, not only thresholds.

### 2.6 Records and corrections
- DEV-010: record the L1/L8 injector change made during dev tuning, with the
  before and after cross-firing numbers, and any other injector or template
  edits made after the first dev run.
- Correct the README and any report text that says real-world evaluation is
  deferred to Phase 4. Real-world precision is measured in Phase 6.

## 3. Second mandatory stop

After completing 2.1 to 2.6, rerun the dev benchmark and STOP. Do not freeze.
Report: the dev table with n per cell, the hard-negative false-positive rates,
the stress-cell recalls, the cross-firing matrix, runtimes, the chosen K and its
justification, and everything that looks weak. Wait for the owner's "freeze".
