# Integration architecture

Project 3 uses adapter functions to call the validated predecessor modules; it
does not copy their simulation implementation.

| Responsibility | Source interface | Project 3 use |
|---|---|---|
| X-error samples | Project 1 `noise_models.channels.sample_bit_flip` | Monitor observations and held-out QEC trials |
| Repetition syndrome | Project 1 `quantum_codes.repetition.repetition_syndrome` | Operational system telemetry and decoder input |
| Majority baseline | Project 1 `quantum_codes.repetition.decode_repetition` | Paired decoder reference |
| Noise schedules | Project 1 `experiments.noise_schedules.make_schedule` | Increasing, sudden, random, and held-out unseen noise |
| Syndrome decoder | Project 2 `adaptive_decoder.syndrome_decoder.PyMatchingSyndromeDecoder` | Outcome decoder; receives syndrome batches only |
| Noise estimator | Project 2 `noise_estimation.estimators.syndrome_rate_to_probability` | Observation-only noise characterization |

The `error_correction.adapters.load_foundations()` boundary loads predecessor
modules at run time. Project 1 and Project 2 paths are CLI-configurable and
resolve to sibling `../Project1` and `../Project2` by default. Project 3's own
`experiments` package shares a name with Project 1's package, so the schedule
module is loaded from its explicit source path to avoid Python import
ambiguity.

## Observation and truth boundary

The monitor returns a `SystemObservation` with syndrome-derived noise estimate,
approximate standard error, synthetic noisy calibration telemetry, and circuit
statistics. It does not return the simulator's base error rate or drift.
`Policy.choose()` receives only this observation and the available action space.
Hidden state is consumed by the scenario runner for outcome generation and
scoring, and result columns containing it are marked `scoring_only`.

## Action and outcome boundary

A candidate action selects repetition distance (3, 5, 7), calibration level
(none, quick, full), and circuit choice (baseline, exact cancellation). The
runner applies a simulated residual calibration drift, samples errors, forms
syndromes, and decodes those syndromes using Project 2's interface. The
Project 1 majority decision is evaluated on the same error samples. The exact
circuit transform is checked using dense two-qubit unitary matrices before it
is made available to a policy.

No real device, calibration API, Qiskit backend, or control system is accessed.
