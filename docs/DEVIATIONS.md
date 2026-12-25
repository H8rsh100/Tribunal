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

### DEV-006: Bailey and Lopez de Prado (2014) paper worked example unavailability

- Date: 2026-12-14
- Version / Tag: v0.1.0 (pre-gate-2)
- Affected artifact: tests/test_cross_checks.py (PHASE2_SPEC.md section 7.1)
- Description: No local copy of Bailey and Lopez de Prado (2014) is present in the workspace and network lookups are prohibited during implementation. Expected values were not fabricated from memory.
- Reason: Absence of local source text and prohibition on unapproved network lookups or invented benchmark numbers.
- Dual-reporting plan: Section 7 validation relies on 7.2 (Monte Carlo SR0 verification for N in {10, 100} and T in {250, 1000}), 7.3 (cross-check against `overfitlab==0.1.1` and an independent scalar paper-formula transcription), and 7.4 (200-matrix noise and strong-edge PBO behavior).
- Approved by: recorded per PHASE2_SPEC.md section 7.1 and KICKOFF_PHASE2.md

### DEV-007: External cross-check library selection and definitional differences

- Date: 2026-12-14
- Version / Tag: v0.1.0 (pre-gate-2)
- Affected artifact: pyproject.toml, uv.lock, tests/test_cross_checks.py (PHASE2_SPEC.md section 7.3)
- Description:
  1. Evaluated `overfitlab==0.1.1` (MIT License) and `holdout==0.3.0` (Apache-2.0 License), both license-compatible with Apache-2.0. Inspection of `holdout==0.3.0` revealed it is an LLM dissent-panel evaluation tool rather than a financial DSR/PBO implementation; `holdout` was removed from dev dependencies and substituted with an independent scalar/non-vectorized transcription of the 2014 DSR and 2015 CSCV formulas inside `tests/test_cross_checks.py`.
  2. Recorded definitional difference between `tribunal.multiplicity.compute_pbo` and `overfitlab.pbo_cscv`: when `T` is not divisible by `S`, `overfitlab.pbo_cscv` truncates the trailing `T % S` observations, whereas `tribunal` preserves all observations via `np.array_split`. Cross-check parity holds to `1e-12` under matched `T % S == 0`.
  3. Recorded definitional difference for single-column `dsr_from_returns`: `overfitlab.dsr_from_returns` substitutes null variance `1 / (T - 1)` when `M == 1`, whereas `tribunal` sets `SR0 = 0` when `N == 1` and raises `TrialVarianceUnavailableError` when `N >= 2` with fewer than 2 distinct logged trials. Cross-check parity holds under matched `(sr, n_obs, n_trials, var_trials, skew, kurtosis)`.
- Reason: `holdout` does not implement DSR or PBO; matched-definition cross-checking prevents false mismatches from boundary differences.
- Dual-reporting plan: Both matched-setting parity (`<= 1e-12`) and divergent edge behavior (`T % S != 0`) are asserted in `tests/test_cross_checks.py`.
- Approved by: recorded per PHASE2_SPEC.md section 7.3

### DEV-008: Contract Amendment 3 (LEAK_TAXONOMY v2 and PHASE3_SPEC v1)

- Date: 2026-12-19
- Version / Tag: gate-2 (pre-Phase 3)
- Affected artifact: docs/LEAK_TAXONOMY.md (v1 to v2) and docs/PHASE3_SPEC.md (v1)
- Description: Defines the white-box pipeline contract (`build_features(raw, train_idx)`, `fit_predict(...)`, `availability_lag d`, determinism precondition), merges L1 and L8 into one seeded look-ahead detector with Probe A (target) and Probe B (input), fixes per-class low/medium/high intensity levels, labels deterministic-by-construction classes (L3, L5, L7), and enforces the dev/held-out split (30/70 by content hash) with frozen thresholds tagged `bench-thresholds-frozen`.
- Reason: Eliminating ambiguity between L1 and L8 attribution and enforcing leak-free dev vs held-out benchmark tuning.
- Dual-reporting plan: Benchmark reports list deterministic-by-construction classes separately from skill-gated detectors and evaluate pooled medium/high held-out recall against the frozen thresholds without modification.
- Approved by: repository owner (Contract Amendment 3)

### DEV-009: Independent cross-check verification with holdout-backtest

- Date: 2026-12-19
- Version / Tag: v0.1.0 (phase-3)
- Affected artifact: pyproject.toml, uv.lock, tests/test_cross_checks.py (PHASE3_SPEC.md section 1)
- Description:
  1. Evaluated and added `holdout-backtest==0.1.0` (MIT License, Apache-2.0 compatible) as a dev dependency providing the typed `holdout` package in place of the unrelated `holdout==0.3.0` package recorded in DEV-007.
  2. Verified `tribunal.multiplicity` parity to `1e-12` against `holdout.probabilistic_sharpe_ratio`, `holdout.expected_maximum_sharpe`, `holdout.deflated_sharpe_ratio`, `holdout.deflate_trials`, and `holdout.probability_of_backtest_overfitting` on both divisible (`T=160, S=16`) and non-divisible (`T=125, S=8`) return matrices.
  3. Noted two scope/convention notes: (a) `holdout.probability_of_backtest_overfitting` distributes remainder rows `T % S` across the leading blocks via `_block_bounds`, matching `numpy.array_split` in `tribunal.multiplicity.compute_pbo` (whereas `overfitlab.pbo_cscv` truncates trailing remainder rows); (b) `holdout.deflate_trials` computes trial Sharpe variance directly across input matrix columns without config deduplication or `N/2, N, 2N` sensitivity reporting.
- Approved by: repository owner (PHASE3_SPEC.md Task 1)

### DEV-010: Pre-freeze dev-tuning injector adjustment and addendum records

- Date: 2026-12-24
- Version / Tag: v0.1.0 (phase-3 dev, commit ea910e5)
- Affected artifact: src/tribunal/bench/injectors.py (_L1InjectedPipeline, _L8InjectedPipeline)
- Description: After observing the first dev benchmark cross-firing matrix, `_L1InjectedPipeline.build_features` and `_L8InjectedPipeline.build_features` were changed to normalize `target` and `ret` by sample standard deviations computed strictly over `train_idx` rather than the full `raw` series (`train + test`). No detector threshold or intensity level was altered to rescue recall.
- Before cross-firing (n = 30 per class):
  - `L8` row: `L8 = 30`, `L2 = 30` (`L8` unintentionally triggered `L2` on 30/30 runs due to full-series `std(ret)` normalization).
  - `L1` row: `L1 = 30`, `L2 = 0`, `L8 = 0`.
- After cross-firing (commit ea910e5, n = 30 per class):
  - `L8` row: `L8 = 30`, `L2 = 0` (`L8` cross-firing into `L2` dropped from 30/30 to 0/30).
  - `L1` row: `L1 = 30`, `L2 = 0`, `L8 = 0`; clean ANY FPR remained 1/276 (`0.0036`); pooled non-deterministic medium+high recall remained 100/100 (`1.0000`).
- Approved by: recorded per PHASE3_ADDENDUM.md section 2.6 (Contract Amendment 4)

### DEV-011: Detector fixes triggered by Section 2.2 sampling and Section 2.3 hard negatives

- Date: 2026-12-24
- Version / Tag: v0.1.0 (phase-3b hardening, dev set only)
- Affected artifact: src/tribunal/leakage/whitebox.py (detect_lookahead), src/tribunal/leakage/artifact.py (detect_cross_split_duplicates), src/tribunal/bench/runner.py (DetectorThresholds)
- Description:
  1. Look-ahead uniform time sampling fix (`whitebox.py`): When Section 2.2 added uniform sampling across `[0, n_rows)`, `detect_lookahead` initially masked perturbations using `~train_mask`. On expanding `WalkForwardSplitter` folds, prior-fold embargo gaps (`idx <= max(train_idx)` excluded from `train_indices`) lay inside `[0, max(train_idx)]` and entered causal lags and rolling windows of later training rows, shifting train-fitted `StandardScaler` statistics (`17/25` false Probe B hits on `logistic`, `pca_ridge`, and `many_lags_ridge`). Updated `detect_lookahead` so sampled indices `t <= max(train_idx)` perturb only strictly post-training rows `s > max(train_idx)`, preserving full `s > t - d` perturbation for all test and gap indices `t > max(train_idx)`.
  2. Cross-split duplicate scale tightening (`artifact.py`, `runner.py`): Across the full 582-run dev hard-negative sweep (`N1` through `N6` on all 97 dev tasks), `L4` with `distance_scale=0.75` false-fired on `6/97` `L=1500` runs of `N6` (periodic calendar harmonics repeated after `LCM(5, 21, 252) = 1260` across the `L=1500` train/test boundary, leaving zero difference on 6 of 8 coordinates). Tightened `distance_scale` on dev from `0.75` to `0.45`, reducing `N6` false positives on dev from `6/97` (`6.19%`) to `0/97` (`0/582` overall hard-negative FPR across all 8 detectors), with dev `L4` recall measured at `54/97` (`low`), `96/97` (`medium`), and `97/97` (`high`).
- Approved by: recorded per PHASE3_ADDENDUM.md section 2.3 (Contract Amendment 4)

### DEV-012: Per-audit runtime profiling, L4 brute-force NN speedup, and K=50 budget documentation

- Date: 2026-12-25
- Version / Tag: v0.1.0 (phase-3b hardening, dev set only)
- Affected artifact: src/tribunal/leakage/artifact.py (detect_cross_split_duplicates), src/tribunal/bench/runner.py (DetectorThresholds, run_benchmark), bench/thresholds.json
- Description:
  1. Initial `K=50, L2=20` dev sweep timeout: Running all 3,783 hardened dev runs timed out past 11.5 minutes under `NearestNeighbors(algorithm="auto")` (`0.4089s` on 18-dim `(2400, 18)` vs `0.1261s` with `algorithm="brute"`) and unbounded child-process BLAS/Polars threads across workers (`L=3000` single-audit times up to `1.998s`).
  2. Fix applied: Switched `detect_cross_split_duplicates` to exact Euclidean `NearestNeighbors(..., algorithm="brute")` and bounded worker thread pools (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `POLARS_MAX_THREADS` set to `1` during multiprocess runs).
  3. Re-measured single-worker per-audit runtime across a 45-audit stratified dev sample (`L in {750, 1500, 3000}` x 4 clean templates + `N1..N6` + `P1..P5`): `K=50, L2=20` (`mean=0.8929s`, `max=2.1787s`; warm 8-worker throughput `0.1045s/run`), `K=30, L2=12` (`mean=0.6059s`, `max=1.4360s`), `K=25, L2=10` (`mean=0.5327s`, `max=1.2675s`; warm 8-worker `0.0597s/run`), `K=20, L2=10` (`mean=0.4938s`, `max=1.0960s`). Retained `K=50, L2=20` with declared `per_audit_runtime_budget_seconds=0.95` and updated `bench/thresholds.json` metadata rather than lowering `K`.
- Approved by: recorded per PHASE3_ADDENDUM.md section 2.2 (Contract Amendment 4)
