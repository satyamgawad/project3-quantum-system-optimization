# Phase completion record

The user authorized completing all phases in one pass. This record maps the
Project 3 brief to implementation artifacts.

| Phase | Work completed | Main files |
|---|---|---|
| 1. System boundary and hypotheses | Four falsifiable hypotheses, system boundary, action/outcome contracts, leakage controls, and open risks | `documentation/phase1_scope.md` |
| 2. Inspect and integrate Projects 1 and 2 | Reused Project 1 noise/syndrome/majority/schedule APIs and Project 2 syndrome-only PyMatching/noise estimator through explicit adapters | `error_correction/adapters.py`, `documentation/integration_architecture.md` |
| 3. System-state monitoring | Noise estimate and uncertainty, noisy calibration telemetry, monitor QEC result and latency, circuit and resource telemetry | `system_monitor/monitor.py` |
| 4. Independent optimization modules | Distance selection, discrete calibration, exact circuit cancellation with unitary check | `error_correction/`, `calibration/`, `circuit_optimization/` |
| 5. Optimization controller | Static, separable independent, rule-based, and ridge-surrogate policies | `optimization_controller/policies.py` |
| 6. Coordination engine | Exhaustive joint selection over 18 actions using a normalized, explicit objective | `coordination_engine/` |
| 7. Simulation scenarios | Stable, gradual, sudden, random, and test-only unseen noise with seeded calibration drift | `simulation/`, `experiments/run_study.py` |
| 8. Independent vs. coordinated evaluation | Paired held-out policy outcomes, resource metrics, latency, and trajectory-bootstrap comparisons | `results/policy_comparison_report.json`, `results/policy_windows.csv` |
| 9. Robustness and ablations | Observation-noise perturbations and removal of each optimization capability | `results/generalization_robustness_report.json`, `results/ablation_report.json` |
| 10. Analyze results and limitations | Research report, run metadata, dashboard, visualizations, and explicit scope limitations | `documentation/research_report.md`, `documentation/limitations.md`, `dashboard/` |

The main unanswered research limitation is external validity: this is a small,
synthetic, single-shot repetition-code study. It demonstrates a reproducible
experimental path, not a general quantum-system optimizer.
