# Experimental methodology

## Decision objective

Each policy chooses a joint action over a finite menu. The normalized score is
minimized:

`0.55 × normalized circuit logical risk + 0.17 × normalized QEC qubits +`
`0.10 × normalized circuit depth + 0.08 × normalized gate count +`
`0.10 × normalized calibration shots`.

Circuit risk is the repetition-code logical block error probability propagated
through the circuit's depth relative to the baseline depth. Risk is normalized
by 0.04 and capped at one. QEC qubits are normalized by distance 7, circuit
resources by the baseline circuit, and calibration by 128 shots. Weights and
scale are explicit in `config/default.json`. They are design choices; a
sensitivity analysis is needed before interpreting a composite score as a
universal utility. Individual outcome metrics are reported beside it.

## Policies

- **Static:** distance 5, no calibration, baseline circuit.
- **Independent:** choose QEC distance, calibration effort, and circuit
  transformation separately using their corresponding objective terms.
- **Rule-based:** fixed noise and drift thresholds select distance and
  calibration; exact circuit cancellation is enabled.
- **Coordinated:** enumerate all 18 joint actions using current observation
  estimates and the common objective.
- **Learned:** ridge regression predicts action value from state and action
  features. It is fit on seeded synthetic training states, regularization is
  selected on a disjoint validation split, and test trajectories are separate.
  It is a small offline surrogate, not an online learner or deep model.

An oracle action is computed from simulator truth only for diagnostic regret;
it is never passed to a policy.

## Scenarios and splitting

The standard run uses 120 training states, 40 validation states, and 12
independent test trajectories per scenario, each with eight windows. Test
scenarios are stable, gradual drift, abrupt drift, random variation, and a
held-out unseen high-noise regime. The unseen condition jumps above the
training noise range and is test-only. Calibration drift also varies by
scenario. All seeds are derived from a recorded master seed.

Comparisons use common random numbers for a given test trajectory, window, and
code distance. All policies receive the same generated observation at each
window. The simulator's latent state is used to generate outcomes and evaluate
oracle regret, not to select actions.

## Outcomes and uncertainty

Each selected configuration is evaluated on 2,048 sampled QEC shots per window.
We report syndrome-decoder logical errors, a paired Project 1 majority-decoder
reference, circuit failure rate estimated from the block rate and depth
exposure, circuit depth and gates, code distance, calibration shots, controller
decision time, and decoder time per shot. Decoder timing includes matcher construction plus batch decoding, amortized over the batch; it is not steady-state hardware latency.

Confidence intervals resample complete test trajectories (2,000 bootstrap
replicates), preserving within-trajectory dependence across windows. There are
only 12 independent trajectories in each scenario, so scenario-level intervals
are exploratory and should not be read as definitive. A second full run with a
new master seed is recommended before strong claims. The monitor standard error
uses a delta-method approximation that treats syndrome check bits as independent;
adjacent checks share data qubits, so this uncertainty can be understated.

## Robustness and ablation

State-estimate noise is perturbed at standard deviations 0, 0.002, 0.005, and
0.01. We report action changes and true expected objective regret. Ablations
remove calibration choices, circuit optimization, QEC distance adaptation, or
the calibration-drift telemetry, and compare the joint optimizer with
independent policies. These use the same held-out observations.

## Circuit optimization

The two-qubit circuit IR includes identity insertions made from adjacent
involutory gate pairs. The optimizer removes only equal adjacent H, X, Z, or
CNOT gates. Dense unitary matrices verify equivalence to numerical tolerance
1e-12. No approximate transformation is included, so the approximation error
bound is zero for the implemented menu. This narrow result does not establish
general circuit equivalence.

## Calibration model

Calibration is a synthetic additive drift term with noisy telemetry. None,
quick, and full actions use 0, 32, and 128 calibration shots and remove 0%, 45%,
and 85% of the simulated drift. This intentionally simplified response model
is a prototype, not a device calibration model. Calibration measurements and
hardware-specific parameter coupling require later validation.
