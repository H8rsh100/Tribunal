# Phase 1 Specification (v1)

Scope: spec, local data snapshots, walk-forward splitters, baselines, primary
tests, power, verdict engine (stages 1 to 6a). Nothing from Phases 2 and later.

## 1. ClaimSpec enums and fields

primary_metric (enum):
- accuracy: binary classification accuracy. Effect = model accuracy minus
  baseline accuracy (proportion points).
- squared_error, absolute_error, qlike: forecast loss. Effect = mean of
  (baseline loss minus model loss). QLIKE form: y/h - log(y/h) - 1, where y is
  the realized variance proxy and h the forecast variance; both must be
  positive, otherwise the spec is invalid.
- mean_excess_return_net: strategy return net of costs minus baseline strategy
  return, per period.

cost_model (enum):
- none
- proportional_bps with parameter bps >= 0 applied to absolute position change.
Costs apply only to mean_excess_return_net. Any other combination is an invalid
spec.

registered baselines (enum, per metric):
- accuracy: majority_class (majority label of the training window),
  persistence (previous realized label).
- squared_error, absolute_error: zero_forecast (for return targets),
  random_walk (last value), historical_mean (expanding mean of the training
  window).
- qlike: garch11 (constant mean, normal innovations, via the arch package,
  fitted on the training window only), historical_mean (expanding mean of
  realized variance).
- mean_excess_return_net: buy_and_hold (long one unit, no turnover after
  entry), flat (zero position).

Other fields: hypothesis (string), universe_rule (string), data_window (start,
end), model_entrypoint (module:function string), horizon (int >= 1, in
observations), alpha (0 < alpha < 0.5), delta (minimum effect of interest, > 0,
in metric units), min_fold_consistency (fraction in (0, 1]), planned_trials
(int >= 1), audit_mode (white_box or artifact_only), seed (int).
No defaults for alpha, delta, or min_fold_consistency: the spec is invalid if
absent. Canonical JSON: sorted keys, UTF-8, floats serialized with repr-stable
formatting, no whitespace. claim_id = sha256 of the canonical bytes.

## 2. Data snapshots (local only, no network)

- Input: a local CSV or Parquet file supplied by the user.
- Output: Parquet with deterministic column order and dtypes, plus a manifest
  JSON (source file name, row count, column schema, sha256 of the Parquet bytes,
  creation tool version). Manifest hash is the snapshot ID.
- Verification function recomputes the hash and raises on mismatch.
- No vendor API loaders in Phase 1 (they need network approval per AGENTS.md
  section 6).

## 3. Splitters

- Expanding and rolling walk-forward with parameters: initial train size, test
  size, step, horizon h, purge, embargo.
- Label at time t is realized over (t, t + h]. A train sample is purged if its
  label window overlaps any test sample's feature time or label window. After
  each test window, an embargo of e observations is removed from subsequent
  training data. Default embargo is h when not specified.
- Required property tests (hypothesis, at least 1000 cases): no train label
  window intersects any test label window or the embargo; folds are in
  chronological order; train indices all precede the test start in expanding
  mode except where purging removes more.
- CPCV is deferred to Phase 2.

## 4. Statistical tests (tests_stat)

- Exact binomial test of accuracy against a fixed baseline rate (one-sided,
  model better).
- McNemar exact test for paired classifier comparison (one-sided).
- Diebold-Mariano on loss differentials with the Harvey, Leybourne, Newbold
  small-sample correction, long-run variance by Newey-West with lag h - 1 and
  Bartlett weights (lag 0 when h = 1), one-sided, Student t reference with
  n - 1 degrees of freedom.
- HAC t-test (Newey-West, Bartlett weights, lag = floor(4 * (n / 100)^(2/9)))
  for mean_excess_return_net, one-sided.
- Holm-Bonferroni across registered baselines (within claim).
- Benjamini-Hochberg as a standalone function with tests (used later by the
  corpus work, not by the Phase 1 verdict).
- Confidence interval for the effect: (1 - alpha) two-sided, from the same
  asymptotic distribution as the corresponding test (exact Clopper-Pearson
  for the binomial case, Agresti-Min for the paired McNemar case).

## 5. Power module

- Analytic power and minimum detectable effect for each test above (normal
  approximation with effective sample size from the long-run variance for DM
  and HAC; exact for binomial).
- A Monte Carlo power function with explicit seed, used to validate the analytic
  numbers in tests (agreement within a documented tolerance), not in verdicts.
- The verdict uses analytic power at delta with the observed variance estimate.
  The record states the variance estimate used.

## 6. Fold-consistency

Per-fold effect is the same effect definition computed on that fold's test
window. Consistency = fraction of folds with effect strictly greater than zero.

## 7. Verdict engine

Implements VERDICT_RULES.md v2 rules 1 to 8 and 10, with rule 9 absent until
Phase 2. Inputs: a ClaimSpec, a snapshot, predictions per fold, baseline
predictions per fold, detector outcomes (an interface that accepts outcomes;
detectors themselves arrive in Phase 3, so in Phase 1 the engine accepts an
empty detector list and records that no detectors were evaluated). Output: the
JSON record in VERDICT_RULES.md section 5 with engine_version 1.

## 8. Dependencies approved for Phase 1

numpy, scipy, statsmodels (tests and HAC reference), arch (GARCH baseline).
Each requires a justification line in its commit body.

## 9. Acceptance tests (all must pass before gate-1)

Correctness against references:
- Exact binomial vs scipy.stats.binomtest.
- McNemar exact vs statsmodels.stats.contingency_tables.mcnemar.
- Newey-West variance vs statsmodels OLS with cov_type HAC on a constant-only
  regression, same lag and Bartlett weights, same small-sample convention,
  documented.
- DM with HLN: a hand-derived worked example stored as a fixture with the
  derivation in a comment, plus a cross-check against R forecast::dm.test
  values stored as fixtures if R is available to the owner; otherwise state the
  limitation in DEVIATIONS.md.
- Holm and BH vs statsmodels.stats.multitest.multipletests.
- Confidence intervals vs statsmodels proportion_confint where applicable.

Calibration and power:
- Null calibration: for each of the four test families, 1000 simulated null
  datasets (serially dependent errors for the HAC and DM families, AR(1) with
  coefficient 0.3 and 0.6), alpha = 0.05. The observed rejection rate must lie
  within the 99 percent binomial interval around alpha, OR the deviation is
  recorded and quantified in DEVIATIONS.md and the test asserts the documented
  bound. Do not loosen a test silently. Mark slow, run in nightly CI.
- Planted signal: inject an effect of known size; empirical detection rate must
  agree with analytic power within the documented Monte Carlo tolerance.

Engine:
- One test per verdict rule (1 to 8 and 10) constructing a case that triggers
  exactly that rule and no earlier rule.
- Determinism: same inputs and seed produce byte-identical output records.
- Claim ID stability: key reordering and whitespace never change claim_id; any
  field change does.

Quality bars: mypy --strict clean, ruff clean, coverage at least 90 percent on
spec, splits, tests_stat, and verdict, CI green, gate-1 tag pushed.
