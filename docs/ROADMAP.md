# Roadmap (gates, not dates)

| Phase | Scope | Gate (all must pass) |
|---|---|---|
| 0 | Repo, CI, style check, pre-commit, contract docs | CI green on a clean clone; tag gate-0 |
| 1 | Spec, data snapshots, splitters, baselines, primary tests, power, verdict engine | Null calibration and planted-signal tests pass |
| 2 | Trial log; DSR and PBO implemented or wrapped, cross-checked against the published worked example and two external libraries | Cross-checks agree within stated tolerance |
| 3 | Leakage detectors L1 to L8, injectors, benchmark runner, dev/held-out split | Recall and FPR table from `make bench`. Kill criterion below |
| 4 | Merkle ledger, standalone verifier, adversarial proof tests | Verifier rejects all adversarial cases; RFC 6962 vectors pass |
| 5 | Corpus collection and filtering, sandbox, claim extraction, analysis plan frozen and anchored in the ledger | Attrition table produced; plan hash anchored before any detector run |
| 6 | Audit run, precision validation, disclosure notifications sent | Primary and secondary outcomes produced by scripts; 50+50 manual audit complete |
| 7 | CLI, pip package, GitHub Action, public results explorer (frontend) | Clean machine install and quickstart in 3 commands |
| 8 | Report, demo video, technical post, outreach, naming after disclosure window | `make reproduce` regenerates every number |
| Parallel | Forward test of two frozen models, logged to the ledger | Starts once Phase 4 passes; low effort, runs in background |

## Kill and narrowing criteria (set now, not changeable after results)

- Gate 3: if recall on any white-box class is below 0.70 at the frozen
  false-positive threshold on the held-out set, that class is reported as
  weak and excluded from the audit headline. If fewer than three classes
  pass, stop and revisit framing with the owner.
- Gate 5: if fewer than 100 analyzable items remain, widen sources or
  restrict claims to the static analysis mode and state the limitation.
- Gate 6: if estimated real-world precision of a class is below 0.60, it is
  reported as suspected only.

## Frontend rule

The frontend is built only in Phase 7, from real result files. It visualizes
committed outputs and never fabricates or hardcodes results.
