# Verdict Rules (v3)

Amendment 1 (v2, owner approved): closed the gap case, made underpowered null
results INCONCLUSIVE, and separated within-claim correction from deflation.

Amendment 2 (v3, owner approved): activates stage 6b and rule 9, adds
`family_id` and `deflation_threshold` to the claim specification (schema
version 2), and defines the deflation statistic per metric family. Claims with
schema version 1 remain valid and are evaluated by engine version 1 unchanged.

## 1. Claim specification (frozen before any evaluation data is touched)

Required fields: hypothesis, universe rule, data window, model entrypoint,
primary metric, registered baselines, horizon, cost model, alpha, minimum
effect of interest (delta), minimum fold-consistency fraction, planned number of
trials, audit mode, seed. Schema version 2 adds: family_id (string naming the
research family whose trials are counted together) and deflation_threshold
(float in (0, 1)). The claim ID is the SHA-256 of the canonical JSON form.
Any change to any field produces a new claim ID.

Effect sign convention: positive effect means the model is better than the
baseline. The effect is always reported in the units of the primary metric.

## 2. Verdicts

- PASS
- FAIL
- INCONCLUSIVE

There is no partial pass. UNDETECTABLE is a per-check status, not a verdict.
Every verdict carries a machine-readable reason code.

## 3. Order of evaluation

1. Specification validity and canonical hashing.
2. Data integrity (snapshot hash matches the manifest).
3. Leakage detectors applicable to the audit mode.
4. Power analysis for the declared minimum effect delta.
5. Primary test against each registered baseline.
6. Multiplicity:
   - 6a. Within-claim correction across the registered baselines (Holm).
   - 6b. Deflation against the global trial log of the claim's family.

## 4. Decision rules (first matching rule decides; all evidence gathered so far is recorded)

1. FAIL (SNAPSHOT_MISMATCH): the data snapshot hash does not match the manifest.
2. FAIL (LEAKAGE_DETECTED): any applicable leakage detector fired at its frozen
   threshold.
3. INCONCLUSIVE (UNDERPOWERED): achieved power for delta is below 0.80.
4. INCONCLUSIVE (LEAKAGE_UNDETECTABLE): an applicable leakage detector returned
   UNDETECTABLE and the claim does not declare the associated risk as accepted.
5. FAIL (NO_EFFECT_OVER_BASELINE): for at least one registered baseline, the
   Holm-adjusted p-value is not below alpha. (Reached only when power is at
   least 0.80, so a null result here is informative.)
6. FAIL (EFFECT_BELOW_MINIMUM): the upper bound of the (1 - alpha) two-sided
   confidence interval of the effect is below delta.
7. INCONCLUSIVE (EFFECT_UNRESOLVED): the point estimate of the effect is below
   delta but the upper confidence bound is at or above delta.
8. FAIL (FOLD_INCONSISTENT): the fraction of folds with positive effect is below
   the declared minimum fold-consistency fraction.
9. INCONCLUSIVE (DEFLATION_BELOW_THRESHOLD): the deflation statistic of
   section 4a is below the declared deflation_threshold.
10. PASS: none of the above matched.

### 4a. Deflation statistic (engine version 2)

Trial count N for the claim's family is max(number of distinct logged trials in
the family, planned_trials). Unlogged tuning cannot be detected, and the report
must say so.

- primary_metric mean_excess_return_net: the Deflated Sharpe Ratio of
  Bailey and Lopez de Prado (2014), computed on the per-period net excess
  return series, with the variance of Sharpe ratios across the logged trials
  of the family and trial count N. Statistic = DSR (a probability). Rule 9
  fires when DSR < deflation_threshold.
- All other primary metrics: the Bonferroni-adjusted primary p-value,
  min(1, N * p), is converted to the statistic 1 minus that adjusted p-value.
  Rule 9 fires when that statistic is below deflation_threshold. This is
  conservative by construction and is documented as such.

The record always includes a sensitivity table of the statistic for trial
counts N/2, N, and 2N, so a reader can see how dependent the verdict is on N.

## 5. Output record

JSON containing: claim ID, verdict, reason code, deciding rule number, list of
stages evaluated, per-stage evidence, raw and Holm-adjusted p-values, effect
sizes with intervals, power and minimum detectable effect, fold-level effects,
deflation block (method, N, statistic, threshold, sensitivity table; null for
engine version 1), dependence warning flag (section 7), detector outcomes
(including UNDETECTABLE), engine version, software version, git commit, and
seed. Records are immutable and content-hashed. A re-run produces a new record
and never overwrites.

## 6. Prohibitions

- No post hoc change to alpha, baselines, folds, delta, deflation_threshold, or
  thresholds for an existing claim ID.
- No verdict wording that implies profitability or predictive edge beyond the
  statistical statement made.

## 7. Dependence warning (evidence only, does not change any verdict)

Phase 1 calibration showed that HAC and Diebold-Mariano tests over-reject under
strong serial dependence (observed size up to about 0.105 at nominal 0.05). The
record therefore carries a boolean dependence_warning, set when the absolute
lag-1 autocorrelation of the primary differential or return series exceeds 0.30,
together with the estimated value. The warning never alters the verdict. The
report must state the known size inflation.
