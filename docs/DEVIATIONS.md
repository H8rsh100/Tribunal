# Protocol Deviations Log

This file records every approved deviation from frozen contracts, analysis plans,
or detector thresholds after freeze. If a threshold or rule is revised post-freeze,
both the original frozen result and the revised result must be reported.

## Entry template

```markdown
### DEV-NNN: Short descriptive title

- Date: YYYY-MM-DD
- Version / Tag: v0.1.0 (or git tag)
- Affected artifact: path or content hash of frozen specification or plan
- Description: what changed relative to the frozen specification
- Reason: technical justification and evidence observed
- Dual-reporting plan: how both original and revised outputs are computed and reported
- Approved by: owner handle or sign-off record
```

## Recorded deviations

### DEV-001: Contract Amendment 1 (VERDICT_RULES v2 and ROADMAP amendment)

- Date: 2026-12-05
- Version / Tag: gate-0 (pre-Phase 1)
- Affected artifact: docs/VERDICT_RULES.md (v1 to v2) and roadmap scope
- Description:
  1. Replaced VERDICT_RULES.md v1 decision rules with v2 rules 1 through 10, adding explicit reason codes and closing three specification defects: (a) defining rules 6 (FAIL EFFECT_BELOW_MINIMUM), 7 (INCONCLUSIVE EFFECT_UNRESOLVED), and 8 (FAIL FOLD_INCONSISTENT) for statistically significant claims whose effect or fold consistency falls short; (b) moving underpowered null results to rule 3 (INCONCLUSIVE UNDERPOWERED) ahead of rule 5 (FAIL NO_EFFECT_OVER_BASELINE); and (c) separating stage 6a (within-claim Holm correction across registered baselines) from stage 6b (global trial-log deflation and rule 9, deferred until global trial-log implementation).
  2. Added engine_version 1 and `deflation: null` metadata requirements so initial PASS records cannot be mistaken for globally deflated verdicts.
  3. Deferred combinatorial purged cross-validation (CPCV) from the initial splitters milestone to the multiplicity and trial-log milestone.
- Reason: Resolving contract ambiguities identified prior to implementation so every decision outcome is mutually exclusive, ordered, and unambiguous.
- Dual-reporting plan: Not applicable; approved prior to implementing the verdict engine or freezing any analysis plan.
- Approved by: repository owner (Contract Amendment 1)

### DEV-002: R forecast::dm.test fixture unavailability

- Date: 2026-12-09
- Version / Tag: v0.1.0 (pre-gate-1)
- Affected artifact: Diebold-Mariano reference validation in tests/test_tests_stat.py
- Description: No R runtime or R `forecast` package is installed on the host or CI environment. The Diebold-Mariano HLN implementation is validated against hand-derived worked examples (`h=1` and `h=2`) and `statsmodels` OLS constant-only HAC covariance, rather than stored `R forecast::dm.test` outputs.
- Reason: R runtime unavailable on host environment (`Rscript` not present).
- Dual-reporting plan: Re-run and add `R forecast::dm.test` fixture parity once an R environment is available; note that `forecast::dm.test` uses uniform autocovariance truncation for `h > 1` while Tribunal uses Newey-West Bartlett weights (`lag = h - 1`), so exact numerical parity holds at `h = 1`.
- Approved by: recorded per acceptance test rule for missing R runtime
