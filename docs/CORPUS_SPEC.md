# Corpus Specification (v1)

## 1. Research question

What fraction of eligible public ML-based trading or forecasting repositories
contain at least one evaluation integrity defect detectable by Tribunal, and
which defect classes are most common?

## 2. Unit of analysis

One repository or notebook that reports a headline performance claim on
financial time series. A claim is a reported metric (for example accuracy,
Sharpe ratio, RMSE) stated in the README, a notebook output cell, or a
results file.

## 3. Sources and collection

- Source A: GitHub repositories found through the GitHub search API using a
  fixed, committed list of queries (for example stock prediction LSTM, stock
  price forecasting, trading strategy machine learning). Record exact queries,
  API version, and collection date.
- Source B: Kaggle notebooks, only where the platform terms and the notebook
  license permit analysis.
- Respect API rate limits and terms of service. No scraping that circumvents
  access controls.
- The raw candidate list is stored as a content-hashed manifest. It is never
  edited after creation.

## 4. Eligibility (applied by script, rules committed before collection)

Include when all hold:
- permissive license (allowlist: MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause,
  ISC, CC0, CC-BY for notebooks), recorded per item;
- Python source or notebook present;
- a headline claim is extractable by the committed extraction rules;
- target is a prediction or forecasting task on financial time series;
- last commit date within the declared window.

Exclude and count by reason: no license, restrictive license, no extractable
claim, non-financial task, archived with no code, duplicate or fork of an
included item (keep the original).

Report the full attrition table (candidates, each exclusion reason, final n).

## 5. Sampling

- If eligible items exceed the analysis budget, draw a stratified random
  sample (strata: source, approximate stars bucket, year) with a committed
  seed. Report the sampling frame and sampling fraction.
- Do not select items based on any detector output.

## 6. Analysis modes

- Mode 1 (artifact-only, static): inspect code and notebooks without
  executing them. Applicable detectors: L3, L4 (where data is bundled),
  L5 (where logs exist), L6, and static approximations of L2 and L8.
- Mode 2 (sandboxed re-execution): only for items that run without network
  access using bundled or pinned public data. Applicable: white-box
  detectors.
- Each detector reports DETECTED, NOT_DETECTED, or UNDETECTABLE per item.
  Denominators for every statistic exclude UNDETECTABLE items and report
  them separately.

## 7. Sandbox requirements

- Container with no network, read-only mounted source, CPU, memory, and wall
  time limits, no host mounts beyond a scratch volume, non-root user.
- Pinned base image, recorded by digest.
- Items that fail to build within the declared budget are recorded as
  NOT_EXECUTABLE and stay in the static analysis.

## 8. Pre-registered analysis plan (frozen before any corpus run)

Primary outcome: proportion of analyzable items with at least one DETECTED
defect, with a Wilson 95 percent interval, and the number of analyzable
items.

Secondary outcomes: per-class detection proportions with intervals; mean
change in the reported metric after the defect is corrected, for items
where correction is mechanically possible; attrition table.

Detector thresholds are the values frozen after the development set run in
the injected benchmark. The plan, thresholds, seeds, and corpus manifest
hash are committed to the ledger and anchored before the first corpus run.

## 9. Precision validation (required)

Benchmark false-positive rates do not transfer automatically to real code.
Draw a random sample of 50 flagged items and 50 unflagged items. A human
reviewer, blind to the detector output where practical, labels each for the
presence of the defect. Report estimated precision and recall of the
detectors on real items with intervals. If estimated precision is below
0.60 for a class, the class is reported as suspected leakage, not confirmed.

## 10. Disclosure protocol

- Default publication: aggregate statistics and anonymized item IDs.
- Before naming any repository or showing code, notify the owner privately
  through the repository's issue tracker or contact method, describing the
  finding and the detector evidence.
- Wait at least 30 days. Name or excerpt only with owner approval. Honor
  removal requests promptly.
- Never publish personal data of any contributor.
- Findings are framed as evaluation defects in a claim, never as accusations
  about the author.

## 11. Threats to validity (must appear in the report)

- Selection: public, permissively licensed repositories are not
  representative of industry practice.
- Detector error: recall is bounded by the benchmark, precision is
  estimated from a small manual audit.
- Claim extraction error: rule-based extraction can misidentify the
  headline metric. Report extraction accuracy on a hand-checked sample.
- Static analysis limits: many defects cannot be seen without execution.
- Survivorship: archived and deleted repositories are absent.
