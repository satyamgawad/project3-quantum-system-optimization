# Project 3 — AI-Driven Coordinated Quantum-System Optimization

A simulation-based research framework for studying how quantum error correction
(QEC), processor calibration, and circuit optimization interact under changing
noise. It compares static, independently optimized, rule-based, coordinated,
and learned-surrogate policies.

**All ten project phases are implemented.** The standard seeded run and local
offline dashboard are included. Findings are simulation results under the
explicit assumptions in [`documentation/limitations.md`](documentation/limitations.md);
there is no real hardware control or device data.

## Start here

Open [`dashboard/index.html`](dashboard/index.html) in a browser for the
bundled results. To reproduce the standard run from this folder:

```sh
../Project1/.venv/bin/python main.py run
../Project1/.venv/bin/python visualization/plots.py
../Project1/.venv/bin/python dashboard/build_data.py
../Project1/.venv/bin/python -m unittest discover -s tests -v
```

The run defaults to sibling `../Project1` and `../Project2`. If those folders
are elsewhere, pass `--project1-root` and `--project2-root` after `run`.
`python main.py quick` runs a short smoke-scale configuration and replaces the
current results; it is not suitable for statistical inference.

## What is implemented

- **Monitoring:** syndrome-derived X-noise estimate, estimate uncertainty,
  synthetic calibration-drift telemetry, monitor QEC error rate, decoder time,
  circuit depth/gate count, and monitor resource use.
- **QEC:** Project 2 syndrome-only PyMatching decoder, plus paired Project 1
  majority-decoder outcome reference.
- **Calibration:** synthetic additive drift with none/quick/full correction
  actions and explicit shot overhead.
- **Circuit optimization:** two-qubit gate-list IR and adjacent exact
  cancellation. Dense unitary checks verify each enabled transform.
- **Controllers:** static, independent component optimizers, threshold rules,
  exhaustive joint search, and offline ridge-regression action-value model.
- **Coordination and experiments:** five held-out scenarios, train/validation/
  test separation, common random seeds, paired metrics, trajectory-cluster
  bootstrap intervals, sudden-change adaptation, robustness perturbations, and
  component ablations.
- **Dashboard and artifacts:** offline dashboard, CSV outcome traces, JSON
  reports, learned-model metadata, plots, and reproduction notes.

## Research result summary

In the included standard run, coordinated search reduced the configured
weighted objective relative to independent optimization. It also chose smaller
code distances and had a higher measured logical block-error rate. The
rule-based policy had the lowest block-error rate while spending more on
calibration. The conclusion therefore depends on which reliability and
resource outcomes matter; the composite score is not evidence that every metric
improved. Exact estimates and intervals are in the dashboard and
[`results/policy_comparison_report.json`](results/policy_comparison_report.json).

The report uses 60 held-out trajectories across five scenarios, with 12
independent trajectories in each scenario. This is an exploratory pilot, not
strong population-level evidence. Run a new seed and broaden the model before
making general claims.

## Reusable project structure

```text
config/                     experiment configuration
system_monitor/             synthetic telemetry and observations
state_estimation/           syndrome-based X-noise estimator
error_correction/           Project 1 / 2 runtime adapters
calibration/                simulated calibration model
circuit_optimization/       circuit IR and exact optimization
optimization_controller/    five policies and ridge surrogate
coordination_engine/        joint action menu and objective
simulation/                 schedules and held-out runner
evaluation/                 uncertainty, ablations, robustness
experiments/                standard and smoke run entry point
datasets/processed/         observed system-state records
results/                    action trace and machine-readable reports
visualization/figures/      generated charts
dashboard/                  offline results dashboard
tests/                      integration and invariant tests
documentation/              methodology, integration, phases, limitations
```

## Environment and dependencies

The run was executed in Project 1's existing Python 3.14.6 environment on
macOS arm64. Project 3 directly uses NumPy, Matplotlib, and PyMatching.
Pandas, PyTorch, Qiskit, and Qiskit Aer were not installed and are not required
by this deliberately small prototype: the state-action model is ridge
regression, and circuit transformations operate on a tiny verified IR. Stim
is available in Project 1's environment but is not used by this repetition
code experiment. See [`requirements.txt`](requirements.txt) and the environment
metadata in `results/run_metadata.json`.
