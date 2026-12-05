# Verdict Rules (v2)

Amendment 1 (owner approved): replaces the decision rules of v1 to close three
defects: (a) the undefined outcome when a claim is significant but the effect is
below the declared minimum or inconsistent across folds, (b) an underpowered null
result being classified as FAIL instead of INCONCLUSIVE, and (c) the unclear
boundary between within-claim correction and global trial-log deflation.

## 1. Claim specification (frozen before any evaluation data is touched)

Required fields: hypothesis, universe rule, data window, model entrypoint,
primary metric, registered baselines, horizon, cost model, alpha, minimum
effect of interest (delta), minimum fold-consistency fraction, planned number of
trials, audit mode. The claim ID is the SHA-256 of the canonical JSON form.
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
   - 6b. Deflation against the global trial log (implemented in Phase 2).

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
9. INCONCLUSIVE (DEFLATION_BELOW_THRESHOLD): the deflated statistic against the
   global trial log is below the declared threshold. Evaluated from Phase 2.
10. PASS: none of the above matched.

Implementation status note: until Phase 2 is merged, rule 9 is not evaluated.
The output record states which stages were evaluated, and a Phase 1 PASS is
labelled with engine version 1 and `deflation: null` so it cannot be mistaken
for a deflated PASS.

## 5. Output record

JSON containing: claim ID, verdict, reason code, deciding rule number, list of
stages evaluated, per-stage evidence, raw and Holm-adjusted p-values, effect
sizes with intervals, power and minimum detectable effect, fold-level effects,
trial count used for deflation (null before Phase 2), detector outcomes
(including UNDETECTABLE), engine version, software version, git commit, and
seed. Records are immutable and content-hashed. A re-run produces a new record
and never overwrites.

## 6. Prohibitions

- No post hoc change to alpha, baselines, folds, delta, or thresholds for an
  existing claim ID.
- No verdict wording that implies profitability or predictive edge beyond the
  statistical statement made.
