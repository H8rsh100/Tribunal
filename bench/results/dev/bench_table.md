# Tribunal Leakage Benchmark Report (dev)

Synthetic tasks and injectors only. Real-code precision is tested in the audit study.

- Thresholds SHA-256: `sha256:a9c88d5fe8d1ea637d2fd9dd1e591addf8cd480a87066078c6e7b3cba05d2648`
- Clean control runs: `276`
- Injected runs: `240`
- Deterministic classes: `L3, L5, L7`

## Clean Control False-Positive Rate

| Detector | FP / n | FPR | Wilson 95% CI |
|---|---:|---:|---:|
| L1 | 0 / 276 | 0.0000 | [0.0000, 0.0137] |
| L2 | 0 / 276 | 0.0000 | [0.0000, 0.0137] |
| L3 | 0 / 276 | 0.0000 | [0.0000, 0.0137] |
| L4 | 1 / 276 | 0.0036 | [0.0006, 0.0202] |
| L5 | 0 / 276 | 0.0000 | [0.0000, 0.0137] |
| L6 | 0 / 276 | 0.0000 | [0.0000, 0.0137] |
| L7 | 0 / 276 | 0.0000 | [0.0000, 0.0137] |
| L8 | 0 / 276 | 0.0000 | [0.0000, 0.0137] |
| ANY | 1 / 276 | 0.0036 | [0.0006, 0.0202] |

## Recall by Leakage Class and Intensity

| Class | Mode | Intensity | TP / n | Recall | Wilson 95% CI |
|---|---|---|---:|---:|---:|
| L1 | empirical | low | 10 / 10 | 1.0000 | [0.7225, 1.0000] |
| L1 | empirical | medium | 10 / 10 | 1.0000 | [0.7225, 1.0000] |
| L1 | empirical | high | 10 / 10 | 1.0000 | [0.7225, 1.0000] |
| L2 | empirical | low | 10 / 10 | 1.0000 | [0.7225, 1.0000] |
| L2 | empirical | medium | 10 / 10 | 1.0000 | [0.7225, 1.0000] |
| L2 | empirical | high | 10 / 10 | 1.0000 | [0.7225, 1.0000] |
| L3 | deterministic by construction | low | 10 / 10 | 1.0000 | [0.7225, 1.0000] |
| L3 | deterministic by construction | medium | 10 / 10 | 1.0000 | [0.7225, 1.0000] |
| L3 | deterministic by construction | high | 10 / 10 | 1.0000 | [0.7225, 1.0000] |
| L4 | empirical | low | 8 / 10 | 0.8000 | [0.4902, 0.9433] |
| L4 | empirical | medium | 10 / 10 | 1.0000 | [0.7225, 1.0000] |
| L4 | empirical | high | 10 / 10 | 1.0000 | [0.7225, 1.0000] |
| L5 | deterministic by construction | low | 10 / 10 | 1.0000 | [0.7225, 1.0000] |
| L5 | deterministic by construction | medium | 10 / 10 | 1.0000 | [0.7225, 1.0000] |
| L5 | deterministic by construction | high | 10 / 10 | 1.0000 | [0.7225, 1.0000] |
| L6 | empirical | low | 9 / 10 | 0.9000 | [0.5958, 0.9821] |
| L6 | empirical | medium | 10 / 10 | 1.0000 | [0.7225, 1.0000] |
| L6 | empirical | high | 10 / 10 | 1.0000 | [0.7225, 1.0000] |
| L7 | deterministic by construction | low | 10 / 10 | 1.0000 | [0.7225, 1.0000] |
| L7 | deterministic by construction | medium | 10 / 10 | 1.0000 | [0.7225, 1.0000] |
| L7 | deterministic by construction | high | 10 / 10 | 1.0000 | [0.7225, 1.0000] |
| L8 | empirical | low | 10 / 10 | 1.0000 | [0.7225, 1.0000] |
| L8 | empirical | medium | 10 / 10 | 1.0000 | [0.7225, 1.0000] |
| L8 | empirical | high | 10 / 10 | 1.0000 | [0.7225, 1.0000] |

## Pooled Gate Metric (Non-Deterministic Classes: L1, L2, L4, L6, L8 at medium+high)

- Recall: `100 / 100` = `1.0000` (Wilson 95% CI `[0.9630, 1.0000]`)

## Confusion Matrix (Ground Truth vs Detector Fired)

| Ground Truth | n | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 | ANY |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 276 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 1 |
| L1 | 30 | 30 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 30 |
| L2 | 30 | 0 | 30 | 0 | 0 | 0 | 0 | 0 | 27 | 30 |
| L3 | 30 | 0 | 0 | 30 | 0 | 0 | 0 | 0 | 0 | 30 |
| L4 | 30 | 0 | 0 | 0 | 28 | 0 | 0 | 0 | 0 | 28 |
| L5 | 30 | 0 | 0 | 0 | 0 | 30 | 0 | 0 | 0 | 30 |
| L6 | 30 | 0 | 23 | 30 | 0 | 29 | 29 | 0 | 21 | 30 |
| L7 | 30 | 0 | 0 | 0 | 0 | 0 | 0 | 30 | 0 | 30 |
| L8 | 30 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 30 | 30 |
