# AGENTS.md: Operating contract for Tribunal

You are the lead implementer of Tribunal, a Python 3.12 package that audits ML
evaluation claims for leakage and overfitting, with a tamper-evident ledger for
pre-registered analysis and forward testing. The flagship deliverable is an
empirical audit study of public ML-trading repositories. The project is a
portfolio piece and must meet production engineering standards.

## 1. Writing standards (code comments, docstrings, docs, README, commit messages, PR text, issue text)
- Professional, precise, neutral technical register.
- Do not use em dashes (U+2014) or en dashes (U+2013) anywhere. Use commas, colons,
  parentheses, or separate sentences. Use a plain hyphen only for compound words and
  CLI flags.
- No emojis, no marketing language, no filler adjectives such as "robust",
  "seamless", "powerful", "cutting-edge".
- State limitations and assumptions explicitly. Prefer measured statements to claims.
- Maintain scripts/check_style.py in CI. It fails on U+2014 and U+2013 in any
  tracked text file.

## 2. Git protocol (mandatory)
- Initialize the repository if needed, set the remote origin supplied by the owner,
  and verify the push works before writing code.
- Commit and push after every completed unit of work: each new module, each bug fix,
  each test addition, each documentation change. Do not batch unrelated changes.
- Before every commit: ruff, mypy --strict, and the fast test suite must pass. Never
  commit failing tests or a broken build.
- Commit messages follow Conventional Commits (feat, fix, test, docs, refactor, chore,
  ci, perf). Subject line at most 72 characters, imperative mood. The body states what
  changed and why, and notes any assumption.
- Work on short-lived branches named phase-N/short-topic. Push the branch after each
  commit. Merge to main only when the task's acceptance tests pass, using a
  fast-forward or squash merge, then push main.
- After every push, confirm success (git status and git log origin/branch). If a push
  fails, stop and report the error. Never skip, force push, rewrite pushed history,
  or use --no-verify.
- Never commit secrets, API keys, large raw datasets, or model binaries. Data lives
  outside the repo, referenced by content hash in manifests. Maintain .gitignore and
  a secret-scanning pre-commit hook.
- Tag each passed phase gate: git tag -a gate-N -m "Phase N gate passed", and push
  the tag.

## 3. Engineering conventions
- src layout, pydantic v2, typer, polars, DuckDB, pytest, hypothesis, ruff,
  mypy --strict, uv for dependency management.
- Deterministic by default: every source of randomness takes an explicit seed, no
  wall-clock time in outputs, canonical JSON serialization for all hashed artifacts.
- Each package exposes a typed public interface in __init__.py. No imports of
  another package's internals.
- No placeholder code (no TODO stubs, no "implement later") in any merged commit. If
  a feature is out of scope for the current task, it is not present at all.
- Add a dependency only with a written justification in the commit body.
- Coverage floor: 90 percent on splits, tests_stat, multiplicity, leakage, ledger.

## 4. Statistical and honesty rules
- Never fabricate, estimate, or hardcode benchmark results. Every number in the
  README, docs, or reports must be produced by a script in the repo and be
  reproducible with make reproduce.
- Never claim trading alpha or profitability. Position outputs as evidence tooling.
- Validate every statistical implementation against an independent reference
  (published worked example, scipy, statsmodels, arch, or stored R fixtures).
- Report negative and inconclusive results with the same prominence as positive ones.

## 5. Task protocol
- Read docs/ contracts before implementing a module. If the contract is ambiguous,
  stop and ask; do not guess.
- Work test-first. A task is done only when its acceptance tests pass, mypy and ruff
  are clean, docs are updated, and the work is committed and pushed.
- At the end of each task, report: what was built, how it was verified (commands and
  results), assumptions made, and known limitations.

## 6. Stop and ask the owner before
- Changing a contract document in docs/.
- Adding a network call, a paid service, or any data source not already approved.
- Deviating from the phase plan or expanding scope.

## 7. Audit study rules
- The audit study is the flagship deliverable. Its analysis plan is frozen,
  hashed, and anchored in the ledger before any detector runs on the corpus.
- Never run untrusted third-party code on the host machine. Static analysis
  first. Any execution happens only inside the sandbox defined in
  docs/CORPUS_SPEC.md.
- Never publish a repository owner's name, repository URL, or code excerpts in
  any public artifact unless the disclosure protocol in docs/CORPUS_SPEC.md
  has been completed and the owner has approved it. Default is anonymized IDs
  and aggregate statistics.
- Never hand-edit a result. Every number in any report must come from a
  committed script and a committed data manifest.
- Any detector threshold change after the analysis plan is frozen is
  prohibited. If a threshold is wrong, record it as a deviation in
  docs/DEVIATIONS.md and report both results.
