# Verdict Rules (v1)

## 1. Claim specification (frozen before any evaluation data is touched)

Required fields: hypothesis, universe rule, data window, model entrypoint,
primary metric, registered baselines, horizon, cost model, alpha, minimum
effect of interest, minimum fold-consistency fraction, planned number of
trials, audit mode. The claim ID is the SHA-256 of the canonical JSON form.
Any change to any field produces a new claim ID.

## 2. Verdicts

- PASS
- FAIL
- INCONCLUSIVE

There is no partial pass. UNDETECTABLE is a per-check status, not a verdict.

## 3. Order of evaluation

1. Specification validity and canonical hashing.
2. Data integrity (snapshot hash matches the manifest).
3. Leakage detectors applicable to the audit mode.
4. Power analysis for the declared minimum effect.
5. Primary test against each registered baseline.
6. Multiplicity: correction within the claim, then deflation against the
   global trial log.

Evaluation stops at the first stage that decides the verdict, but all evidence
gathered up to that point is recorded.

## 4. Decision rules

FAIL if any of the following holds:
- a leakage detector fires at its frozen threshold;
- the primary test does not beat a registered baseline after correction at
  the declared alpha;
- the data snapshot hash does not match.

INCONCLUSIVE if none of the FAIL conditions hold and either:
- achieved power for the declared minimum effect is below 0.80; or
- a leakage detector that applies to the claim returned UNDETECTABLE and the
  claim does not declare the associated risk as accepted.

PASS only if all of the following hold:
- no leakage detector fired;
- corrected p-value is below alpha for every registered baseline;
- the estimated effect is at or above the declared minimum effect, with the
  confidence interval reported;
- the effect has the same sign in at least the declared fraction of folds;
- the deflated statistic against the global trial log meets the declared
  threshold;
- power is at least 0.80.

## 5. Output record

JSON containing: claim ID, verdict, deciding stage, per-stage evidence, raw and
corrected p-values, effect sizes with intervals, power and minimum detectable
effect, trial count used for deflation, detector outcomes (including
UNDETECTABLE), software version, git commit, and seed. Records are immutable
and content-hashed. A re-run produces a new record and never overwrites.

## 6. Prohibitions

- No post hoc change to alpha, baselines, folds, or thresholds for an existing
  claim ID.
- No verdict wording that implies profitability or predictive edge beyond the
  statistical statement made.
