# Tribunal Leakage Benchmark Suite

This directory stores detector hyperparameter thresholds (`bench/thresholds.json`) and
reproducible benchmark artifacts under `bench/results/`:

- `runs.jsonl`: per-run deterministic detector outcomes (generated locally by
  `make bench-dev` and `make bench`; gitignored once over 500 KB, with its SHA-256
  recorded as `runs_sha256` inside `summary.json`).
- `summary.json`: aggregated directly from `runs.jsonl` (clean false-positive rates,
  hard-negative subset FPR, informational stress-cell recall, per-class and per-intensity
  recall with Wilson 95% confidence intervals, pooled non-deterministic medium/high
  recall, and the 9x8 cross-firing confusion matrix).
- `bench_table.md`: formatted report of the same metrics.

## Scope and Limitations

This benchmark evaluates synthetic AR(1)+GARCH(1,1) tasks, clean white-box
pipeline templates (including hard-negative controls), stress pipelines, and
parametric injectors for classes L1 through L8. It measures detector sensitivity and
specificity on controlled synthetic injections only; real-code precision and recall on
external repositories are measured separately in the Phase 6 empirical audit study.

Documented non-goal: leakage already embedded in the raw data supplied to a pipeline is
undetectable by input perturbation and is out of scope for perturbation-based checks.

Classes `L3`, `L5`, and `L7` are labeled deterministic by construction because their
inputs encode split overlap, selection logs, and constituent history directly from the
task artifacts and are excluded from the pooled gate recall numerator.

## Split and Freeze Policy

Tasks are partitioned deterministically by canonical SHA-256 hash into `dev` (30%) and
`held_out` (70%). Hyperparameters are tuned strictly on `dev` (`make bench-dev`). Running
`make bench` (held-out) requires:

1. An annotated git tag `bench-thresholds-frozen`.
2. A clean git working tree.
3. Exact canonical hash agreement between `bench/thresholds.json` on disk and at tag
   `bench-thresholds-frozen`.
