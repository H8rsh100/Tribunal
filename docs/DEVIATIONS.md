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

### DEV-003: Finite-sample and discrete null-calibration bounds

- Date: 2026-12-09
- Version / Tag: v0.1.0 (pre-gate-1)
- Affected artifact: tests/test_calibration.py (null calibration for n=500, alpha=0.05, M=1000)
- Description: Three calibration regimes at n = 500, alpha = 0.05, 1000 simulated datasets deviate from the continuous 99 percent binomial interval [0.0330, 0.0690] around 0.05:
  1. `mcnemar_exact_test` (discordant rate 0.30, seed 1002): observed 0.0280; documented conservative discrete bound [0.0200, 0.0690]. Because exact one-sided McNemar conditions on discrete discordant counts (mean 150) with strict `p < 0.05`, true expected size is ~0.0365 (< 0.05), never anti-conservative.
  2. `hac_t_test` under AR(1) rho = 0.6 (automatic Bartlett lag 5, seed 1004): observed 0.0880; documented bound [0.0330, 0.0950]. At n = 500 and lag 5, Bartlett weights capture 78.8 percent of true AR(1) long-run variance, causing mild finite-sample over-rejection.
  3. `diebold_mariano_test` at horizon = 3 (Bartlett lag h - 1 = 2) under AR(1): observed 0.0760 at rho = 0.3 (seed 1006; documented bound [0.0330, 0.0900]) and 0.1050 at rho = 0.6 (seed 1007; documented bound [0.0330, 0.1450]). Truncating Newey-West at lag h - 1 = 2 omits geometric AR(1) autocovariance tails beyond lag 2 (capturing 78.6 percent of true LRV at rho = 0.3, asymptotic size 0.0724; and 51.0 percent at rho = 0.6, asymptotic size 0.1200).
  All remaining cells (`exact_binomial` at 0.0460, `hac_t_test` rho = 0.3 at 0.0650, and `diebold_mariano_test` h = 1 rho = 0.0 at 0.0510) fall within [0.0330, 0.0690].
- Reason: Exact discrete test conservativeness (McNemar) and specification-mandated lag truncation under AR(1) serial dependence (HAC and DM-HLN).
- Dual-reporting plan: Calibration tests preserve [0.0330, 0.0690] for well-specified continuous cells and assert the documented bounds above for discrete/truncated cells rather than tuning n or alpha silently.
- Approved by: recorded per acceptance test specification for calibration deviations

### DEV-004: Re-tracking specification documents and git history record

- Date: 2026-12-10
- Version / Tag: gate-1 (pre-Phase 2)
- Affected artifact: AGENTS.md, docs/ROADMAP.md, docs/PHASE1_SPEC.md, docs/PHASE2_SPEC.md, .gitignore
- Description: Documents why internal and specification docs were ignored in .gitignore during Phases 0 and 1, records the exact git history, and restores tracking for AGENTS.md, docs/ROADMAP.md, docs/PHASE1_SPEC.md, and docs/PHASE2_SPEC.md (while keeping the kickoff prompt files docs/KICKOFF_PHASE0.md, docs/KICKOFF_PHASE1.md, and docs/KICKOFF_PHASE2.md ignored in .gitignore):
  1. Why ignored: Following the Phase 0 completion, the owner requested pulling off agent-specific documents and internal notes so only project-related artifacts were pushed. In response, the agent untracked AGENTS.md, docs/KICKOFF_PHASE0.md, and docs/ROADMAP.md and added them (and later docs/KICKOFF_PHASE1.md and docs/PHASE1_SPEC.md) to .gitignore.
  2. Git log verification:
     - `05bcc67` (`docs: add project contracts and Apache-2.0 license`): originally committed AGENTS.md, docs/KICKOFF_PHASE0.md, and docs/ROADMAP.md.
     - `15ef1e9` (`chore: untrack agent instructions and internal roadmap docs`): untracked AGENTS.md, docs/KICKOFF_PHASE0.md, and docs/ROADMAP.md and ignored them in .gitignore.
     - `3cceaf4` (`docs: record Contract Amendment 1 and VERDICT_RULES v2`): added docs/KICKOFF_PHASE1.md and docs/PHASE1_SPEC.md directly to .gitignore without prior commit.
  3. Resolution: Re-tracked AGENTS.md, docs/ROADMAP.md, docs/PHASE1_SPEC.md, and docs/PHASE2_SPEC.md so all project specifications and amendments remain in the repository audit trail.
- Reason: Owner clarification in KICKOFF_PHASE2.md that specification documents and amendments belong in the tracked audit trail.
- Dual-reporting plan: Not applicable; repository tracking policy correction with no numerical impact.
- Approved by: repository owner (Phase 2 kickoff policy resolution)

### DEV-005: Contract Amendment 2 (VERDICT_RULES v3 and PHASE2_SPEC v1)

- Date: 2026-12-10
- Version / Tag: gate-1 (pre-Phase 2)
- Affected artifact: docs/VERDICT_RULES.md (v2 to v3) and docs/PHASE2_SPEC.md (v1)
- Description: Activates stage 6b (global trial-log deflation) and rule 9 (`INCONCLUSIVE DEFLATION_BELOW_THRESHOLD` and `TRIAL_VARIANCE_UNAVAILABLE`), adds `ClaimSpec` schema version 2 fields (`schema_version`, `family_id`, `deflation_threshold`), specifies Deflated Sharpe Ratio (DSR) for `mean_excess_return_net` and Bonferroni-adjusted `1 - min(1, N * p)` deflation for other metric families, adds the N/2, N, 2N sensitivity table, and adds the `dependence_warning` evidence flag (lag-1 autocorrelation > 0.30). Schema version 1 claims remain valid and evaluated by engine version 1 unchanged.
- Reason: Implementing global trial-log multiplicity control and overfitting diagnostics per roadmap gate 2.
- Dual-reporting plan: Schema version 1 claims continue to produce byte-identical engine version 1 outputs (`deflation: null`), while schema version 2 claims emit engine version 2 outputs with full deflation sensitivity tables.
- Approved by: repository owner (Contract Amendment 2)
