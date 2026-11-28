# Phase 1 — System boundaries and research hypotheses

**Status:** Complete. This document defines the initial research boundary and
proposed integration architecture. It contains no new experiment results.

## Research hypotheses

These are falsifiable hypotheses, not conclusions.

- **H1 — Coordination benefit:** Under at least one predeclared dynamic-noise
  scenario, coordinated action selection will improve the joint objective over
  the best independently optimized policy, after charging controller runtime
  and action overhead.
- **H2 — Conditions matter:** Any coordination benefit will depend on scenario
  and objective weights; gains in logical reliability may trade off against
  calibration cost, circuit resources, or computation.
- **H3 — Drift response:** An observation-driven controller will recover from a
  sudden or gradual simulated noise change with less cumulative objective loss
  than a static policy, within a bounded adaptation and calibration budget.
- **H4 — Model complexity threshold:** A transparent rule-based or conventional
  optimizer may match a learned controller on the initial small scenario set;
  a learned policy is justified only if held-out evaluation shows a repeatable
  benefit that exceeds its training and inference cost.

Primary comparison: a coordinated controller vs. the same action modules
optimized independently, plus static and simple rule-based baselines. The
oracle simulator-state policy is diagnostic only and cannot count as an
operational baseline.

## System boundary

The initial framework models one simulated quantum workload, a specified code
and decoder configuration, a changing noise process, a calibration parameter
vector, and a circuit representation. It advances in discrete decision
windows. It does not model device-specific control electronics, real-time
hardware latency, physical calibration data, or actual hardware actuation.

At each window, the simulator owns the hidden state and produces an observation
record. The operational policy can see only the observation record. The
simulator retains ground truth to score outcomes and quantify estimation error.
Every action records its target, parameters, estimated cost, applied change,
seed, and resulting measurements.

## Proposed information flow

```text
Scenario + seed
      |
      v
Simulator state (truth) ---> Observation / telemetry ---> State estimator
      |                                                   |
      |                                                   v
      |                                           Optimization policy
      |                                      /          |           \
      |                                   QEC       calibration    circuit
      |                                      \          |           /
      |                                       Coordination engine
      |                                                   |
      v                                                   v
Outcome evaluator <--- apply actions / execute next simulated window
      |
      +--> reliability, circuit resources, calibration cost, runtime,
           decoder latency, uncertainty, and action history
```

The monitor reports both observed/estimated fields and simulator-only truth,
with provenance tags. Controller APIs must reject truth-only fields as inputs.
The coordination engine proposes joint actions against shared constraints;
independent baselines call each action module without cross-task coordination.

## Proposed module contracts

- `SystemState`: scenario/window identifiers; observable syndrome summaries;
  estimated noise with uncertainty; decoder timing; circuit depth/gate counts;
  calibration estimates; resource budget and provenance for each field.
- `OptimizationAction`: task, parameter changes, preconditions, expected cost,
  and a deterministic identifier. Applying an action returns a new simulated
  configuration and measured outcome.
- `Objective`: explicit weighted or Pareto objective over logical failure,
  circuit depth/gate count, calibration overhead, decoder latency, controller
  runtime, and memory. Constraints and units must be recorded with each run.
- `ExperimentRecord`: source revisions, configuration, master and derived
  seeds, scenario, policy, action trace, outcomes, and uncertainty method.

Exact Python types and adapter details are deferred to Phase 2, after verifying
Projects 1 and 2 interfaces together.

## Reusable foundation inspected

### Project 1

- `noise_models/channels.py`: seeded NumPy samplers for X, Z, measurement, and
depolarizing errors.
- `quantum_codes/repetition.py`: repetition syndromes, majority decoding, and
  seeded logical-error simulation.
- `quantum_codes/surface.py`: Stim rotated Z-memory circuit construction.
- `decoders/repetition.py`: check matrix and PyMatching correction adapter.
- `experiments/noise_schedules.py` and `dynamic_repetition_sweep.py`:
  increasing, decreasing, sudden, random, and held-out unseen schedules.
- `analysis/` and `documentation/`: reproducibility notes, intervals, benchmark
  interpretation, and known model limitations.

Recorded Project 1 results are simulator outputs under distinct assumptions;
repetition-code and surface-code numbers must not be pooled as if they came
from the same noise model.

### Project 2

- `adaptive_decoder/syndrome_decoder.py`: PyMatching adapter that accepts
  syndrome batches, not sampled data-error patterns.
- `adaptive_decoder/controllers.py`: fixed, estimated-rate, and simulator-oracle
  configuration-selection policies.
- `noise_estimation/estimators.py`: syndrome-rate method-of-moments estimator
  and causal EWMA under independent X noise and perfect syndrome assumptions.
- `data_generation/generate_dataset.py`: seeded trajectory-level splits,
  test-only unseen schedule, declared operational inputs, and leakage metadata.
- `evaluation/`: paired policy comparisons, timing, trajectory-cluster bootstrap
  uncertainty, robustness, and ablation analyses.

Project 2 documents that its single-shot repetition-code decoder menu can yield
logically equivalent decisions; adaptive selection may have no useful action
space in that setup. Project 3 must not mistake changing configuration labels
for a real coordination gain.

## Initial experimental boundary and controls

1. Start from one tractable simulator scenario and one workload. Expand only
   after baselines and measurement semantics are clear.
2. Use stable, gradual-drift, and abrupt-change conditions first; hold out
   scenario seeds or ranges at trajectory level.
3. Compare joint optimization with independent, static, and simple rule-based
   policies on paired scenarios and common random numbers where valid.
4. Pre-register objective terms, units, constraints, budgets, selection rules,
   and primary contrasts before the main run.
5. Keep simulator truth out of operational features. Label any oracle policy as
   a non-deployable diagnostic.
6. Include decision computation, calibration actions, and reconfiguration in
   cost accounting. Report reliability and resource metrics separately as well
   as any composite score.
7. Report uncertainty across independent scenario trajectories; do not infer
   population-level gains from many correlated shots within a few trajectories.
8. Record failures, infeasible actions, and conflicting objectives rather than
   silently dropping them.

## Limitations and open design decisions

- Project 1 and Project 2 focus on repetition-code phenomenological noise; they
  do not yet provide a common interface for calibration and circuit compilation.
- Project 1 includes a Stim surface-code path, but its circuit noise semantics
  differ from the repetition experiments.
- A simulator calibration task must define its measurement model, parameter
  drift, shot budget, and cost before comparison is meaningful.
- Circuit equivalence checking will be bounded to selected circuits and
  transformations; a proof for this subset does not establish general
  equivalence.
- The composite objective is not chosen yet. Arbitrary weights could dominate
  outcomes, so Pareto results and sensitivity to weights should accompany it.
- Project 1's Python 3.14 environment did not include Pandas; Qiskit/Aer and
  PyTorch availability is unverified. Hardware resources were inspected, but
  package compatibility was not tested or changed.

## Phase 2 continuation

The integration review and implementation have since been completed under the
user instruction to complete all phases in one pass. See
`documentation/integration_architecture.md` and
`documentation/phase_completion.md`.
