# Tribunal Leakage Benchmark Report (dev)

Synthetic tasks and injectors only. Real-code precision is measured in Phase 6.

- Thresholds SHA-256: `sha256:e4923cce66d7c18095160919da76c03d918862f7d7e68b6994ce24927b71ae08`
- Clean control runs (including hard negatives): `970`
- Hard-negative subset runs: `582`
- Hard-positive stress runs (informational): `485`
- Injected runs: `2328`
- Deterministic classes: `L3, L5, L7`

## Clean Control False-Positive Rate (All Clean Controls)

| Detector | FP / n | FPR | Wilson 95% CI |
|---|---:|---:|---:|
| L1 | 0 / 970 | 0.0000 | [0.0000, 0.0039] |
| L2 | 0 / 970 | 0.0000 | [0.0000, 0.0039] |
| L3 | 0 / 970 | 0.0000 | [0.0000, 0.0039] |
| L4 | 0 / 970 | 0.0000 | [0.0000, 0.0039] |
| L5 | 0 / 970 | 0.0000 | [0.0000, 0.0039] |
| L6 | 0 / 970 | 0.0000 | [0.0000, 0.0039] |
| L7 | 0 / 970 | 0.0000 | [0.0000, 0.0039] |
| L8 | 0 / 970 | 0.0000 | [0.0000, 0.0039] |
| ANY | 0 / 970 | 0.0000 | [0.0000, 0.0039] |

## Hard-Negative Clean Control False-Positive Rate

| Case | FP / n | ANY FPR | Wilson 95% CI |
|---|---:|---:|---:|
| N1 | 0 / 97 | 0.0000 | [0.0000, 0.0381] |
| N2 | 0 / 97 | 0.0000 | [0.0000, 0.0381] |
| N3 | 0 / 97 | 0.0000 | [0.0000, 0.0381] |
| N4 | 0 / 97 | 0.0000 | [0.0000, 0.0381] |
| N5 | 0 / 97 | 0.0000 | [0.0000, 0.0381] |
| N6 | 0 / 97 | 0.0000 | [0.0000, 0.0381] |
| ANY (all N1-N6) | 0 / 582 | 0.0000 | [0.0000, 0.0066] |

## Hard-Positive Stress Cells (Informational, Not Gated)

| Stress Cell | TP / n | Recall | Wilson 95% CI | Outcome Notes |
|---|---:|---:|---:|---|
| P1 | 97 / 97 | 1.0000 | [0.9619, 1.0000] | detectors={'L1': 97} |
| P2 | 45 / 97 | 0.4639 | [0.3679, 0.5626] | detectors={'L1': 45} |
| P3 | 97 / 97 | 1.0000 | [0.9619, 1.0000] | UNDETECTABLE (NONDETERMINISTIC_PIPELINE) |
| P4 | 97 / 97 | 1.0000 | [0.9619, 1.0000] | detectors={'L8': 97} |
| P5 | 97 / 97 | 1.0000 | [0.9619, 1.0000] | detectors={'L2': 97, 'L8': 97} |

## Recall by Leakage Class and Intensity

| Class | Mode | Intensity | TP / n | Recall | Wilson 95% CI |
|---|---|---|---:|---:|---:|
| L1 | empirical | low | 97 / 97 | 1.0000 | [0.9619, 1.0000] |
| L1 | empirical | medium | 97 / 97 | 1.0000 | [0.9619, 1.0000] |
| L1 | empirical | high | 97 / 97 | 1.0000 | [0.9619, 1.0000] |
| L2 | empirical | low | 97 / 97 | 1.0000 | [0.9619, 1.0000] |
| L2 | empirical | medium | 97 / 97 | 1.0000 | [0.9619, 1.0000] |
| L2 | empirical | high | 97 / 97 | 1.0000 | [0.9619, 1.0000] |
| L3 | deterministic by construction | low | 97 / 97 | 1.0000 | [0.9619, 1.0000] |
| L3 | deterministic by construction | medium | 97 / 97 | 1.0000 | [0.9619, 1.0000] |
| L3 | deterministic by construction | high | 97 / 97 | 1.0000 | [0.9619, 1.0000] |
| L4 | empirical | low | 50 / 97 | 0.5155 | [0.4173, 0.6124] |
| L4 | empirical | medium | 96 / 97 | 0.9897 | [0.9439, 0.9982] |
| L4 | empirical | high | 97 / 97 | 1.0000 | [0.9619, 1.0000] |
| L5 | deterministic by construction | low | 97 / 97 | 1.0000 | [0.9619, 1.0000] |
| L5 | deterministic by construction | medium | 97 / 97 | 1.0000 | [0.9619, 1.0000] |
| L5 | deterministic by construction | high | 97 / 97 | 1.0000 | [0.9619, 1.0000] |
| L6 | empirical | low | 71 / 97 | 0.7320 | [0.6362, 0.8100] |
| L6 | empirical | medium | 97 / 97 | 1.0000 | [0.9619, 1.0000] |
| L6 | empirical | high | 97 / 97 | 1.0000 | [0.9619, 1.0000] |
| L7 | deterministic by construction | low | 92 / 97 | 0.9485 | [0.8850, 0.9778] |
| L7 | deterministic by construction | medium | 97 / 97 | 1.0000 | [0.9619, 1.0000] |
| L7 | deterministic by construction | high | 97 / 97 | 1.0000 | [0.9619, 1.0000] |
| L8 | empirical | low | 97 / 97 | 1.0000 | [0.9619, 1.0000] |
| L8 | empirical | medium | 97 / 97 | 1.0000 | [0.9619, 1.0000] |
| L8 | empirical | high | 97 / 97 | 1.0000 | [0.9619, 1.0000] |

## Pooled Gate Metric (Non-Deterministic Classes: L1, L2, L4, L6, L8 at medium+high)

- Recall: `969 / 970` = `0.9990` (Wilson 95% CI `[0.9942, 0.9998]`)

## Confusion Matrix (Ground Truth vs Detector Fired)

| Ground Truth | n | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 | ANY |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 970 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| L1 | 291 | 291 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 291 |
| L2 | 291 | 0 | 291 | 0 | 0 | 0 | 0 | 0 | 290 | 291 |
| L3 | 291 | 0 | 0 | 291 | 0 | 0 | 0 | 0 | 0 | 291 |
| L4 | 291 | 0 | 0 | 0 | 243 | 0 | 0 | 0 | 0 | 243 |
| L5 | 291 | 0 | 0 | 0 | 0 | 291 | 0 | 0 | 0 | 291 |
| L6 | 291 | 0 | 234 | 291 | 0 | 282 | 265 | 0 | 0 | 291 |
| L7 | 291 | 0 | 0 | 0 | 0 | 0 | 0 | 286 | 0 | 286 |
| L8 | 291 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 291 | 291 |
