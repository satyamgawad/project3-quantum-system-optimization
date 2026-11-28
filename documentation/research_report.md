# Project 3 research report

Generated from run `2026-11-15T03:31:58.313623+00:00` with master seed `20261115`.

## Summary

This is a simulation-only, exploratory comparison. No hardware was controlled and no device data were used. The weighted objective was specified before this run; a lower value is better only under those configured preferences. The outcome does not imply that every metric improved.

The coordinated search score was **0.1446** (trajectory-bootstrap 95% interval 0.1422–0.1471), compared with **0.1571** for independent optimization. The paired difference (coordinated minus independent) was **-0.0125** (95% interval -0.0141 to -0.0109; 60 trajectory clusters).
The coordinated policy's measured logical block-error rate was **0.556%**, versus **0.170%** for independent optimization. Paired difference: 0.386% (95% interval 0.338% to 0.434%). The coordinated policy used a lower mean repetition distance (3.24 vs. 4.29).
The depth-adjusted circuit-failure estimate was 0.140% for coordinated search and 0.042% for independent optimization; paired difference 0.097% (95% interval 0.086% to 0.108%). This is derived from sampled block error and depth exposure, not a direct circuit-level gate-by-gate simulation.

These outcomes show a trade-off in this model: the coordinated policy minimized the configured composite score, but did not minimize block-error rate or the depth-adjusted circuit-risk estimate. The rule-based policy had the lowest observed block-error rate while incurring more calibration shots. The result is preference-dependent and is not evidence of a general reliability improvement.

## Policy outcomes

| Policy | Weighted score (95% trajectory CI) | Block logical error (95% trajectory CI) | Depth-adjusted circuit failure (95% trajectory CI) | Mean distance | Calibration shots/window | Decoder ms/shot | Decision time (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Static | 0.3237 (0.3201–0.3278) | 0.162% (0.135%–0.191%) | 0.162% (0.135%–0.191%) | 5.00 | 0.0 | 0.00030 | 0.0008 |
| Independent | 0.1571 (0.1538–0.1603) | 0.170% (0.154%–0.186%) | 0.042% (0.039%–0.047%) | 4.29 | 0.3 | 0.00011 | 0.1016 |
| Rule-based | 0.2216 (0.2164–0.2263) | 0.050% (0.042%–0.058%) | 0.013% (0.011%–0.015%) | 5.38 | 54.4 | 0.00011 | 0.0011 |
| Coordinated search | 0.1446 (0.1422–0.1471) | 0.556% (0.502%–0.605%) | 0.140% (0.126%–0.152%) | 3.24 | 0.0 | 0.00009 | 0.0841 |
| Learned surrogate | 0.1494 (0.1468–0.1517) | 0.281% (0.251%–0.314%) | 0.071% (0.063%–0.078%) | 3.83 | 0.0 | 0.00010 | 0.0462 |

## Scenario-level weighted objective

| Scenario | Static | Independent | Rule-based | Coordinated | Learned |
|---|---:|---:|---:|---:|---:|
| Stable | 0.3119 | 0.1511 | 0.2000 | 0.1376 | 0.1445 |
| Gradual | 0.3146 | 0.1525 | 0.2253 | 0.1388 | 0.1459 |
| Sudden | 0.3282 | 0.1579 | 0.2255 | 0.1479 | 0.1511 |
| Random | 0.3140 | 0.1538 | 0.2252 | 0.1396 | 0.1477 |
| Unseen | 0.3496 | 0.1703 | 0.2318 | 0.1592 | 0.1578 |

## Adaptation, robustness, and ablation

After abrupt drift, coordinated search had a mean adaptation lag of 0.0 windows under the defined two-consecutive-low-regret rule; learned surrogate: 0.0; static policy was censored in 100% of trajectories. These are simulator-state regret diagnostics.

The coordinated policy's action changed in 0.0% of held-out windows at zero added perturbation (differences from clean are therefore zero by construction) and 8.3% at noise-estimate perturbation σ=0.01. The no-calibration ablation differed from full coordinated search by 0.0000 objective units; the controller selected no calibration in most states under the current cost weights.

## Protocol and limitations

The study ran on macOS-27.2.1-arm64-arm-64bit-Mach-O with 10 logical CPUs; peak process RSS was 88.2 MiB and wall time was 2.91 s. Ridge fit and validation selection took 0.0420 s for 29 parameters (232 bytes). Decoder timing includes matching construction plus batch decoding, amortized per shot.

The study used 120 synthetic training states, 40 validation states, and 12 independent test trajectories for each of 5 scenarios (8 windows/trajectory; 2048 QEC samples/policy-window). Unseen high noise was held out above the training range. Uncertainty resampled whole trajectories with 2,000 bootstrap replicates.

The learned action-value model is ordinary ridge regression trained and validated on synthetic states. QEC is a single-shot repetition code with independent X noise and perfect syndrome measurements. Calibration is an additive synthetic drift model. Circuit optimization is limited to exact cancellations in a two-qubit gate list. The circuit-risk estimate assumes depth-scaled exposure rather than simulating each circuit gate. The monitor standard error treats adjacent syndrome checks as independent, although they share qubits. Scenario intervals have only 12 independent trajectories each and are exploratory. See [`limitations.md`](limitations.md) and [`methodology.md`](methodology.md) for the full scope.

## Reproduction

```sh
../Project1/.venv/bin/python main.py run
../Project1/.venv/bin/python visualization/plots.py
../Project1/.venv/bin/python dashboard/build_data.py
../Project1/.venv/bin/python -m unittest discover -s tests -v
```
