"""Build operational observations from a simulator-owned hidden state."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import time
import numpy as np


@dataclass(frozen=True)
class HiddenState:
    base_noise: float
    calibration_drift: float


@dataclass(frozen=True)
class SystemObservation:
    trajectory_id: str
    scenario: str
    window: int
    noise_estimate: float
    noise_standard_error: float
    calibration_drift_estimate: float
    calibration_drift_standard_error: float
    syndrome_rate: float
    monitor_shots: int
    qec_logical_error_rate: float
    decoder_latency_seconds: float
    resource_utilization: dict
    circuit_depth: int
    gate_count: int
    source: str = "synthetic syndrome and calibration telemetry"

    def to_dict(self) -> dict:
        return asdict(self)


def observe(hidden: HiddenState, *, trajectory_id: str, scenario: str, window: int,
            monitor_shots: int, calibration_sigma: float, seed: int,
            repetition_syndrome, sample_bit_flip, syndrome_rate_to_probability,
            decode_repetition,
            circuit_depth: int, gate_count: int) -> SystemObservation:
    """Estimate current X rate from simulated syndromes, plus noisy calibration telemetry.

    Simulator truth is an argument used only to generate observations; it is not
    placed in the returned operational observation.
    """
    rng = np.random.default_rng(seed)
    actual = float(np.clip(hidden.base_noise + hidden.calibration_drift, 1e-5, 0.45))
    errors = sample_bit_flip((monitor_shots, 3), actual, rng)
    syndromes = repetition_syndrome(errors)
    started=time.perf_counter()
    qec_failures=decode_repetition(errors)
    decoder_latency=time.perf_counter()-started
    from state_estimation.noise import estimate_x_error_rate
    estimate=estimate_x_error_rate(syndromes,syndrome_rate_to_probability)
    q=estimate["syndrome_rate"]; p_hat=estimate["noise_estimate"]
    p_se=estimate["noise_standard_error"]
    b_hat = float(hidden.calibration_drift + rng.normal(0.0, calibration_sigma))
    return SystemObservation(
        trajectory_id=trajectory_id, scenario=scenario, window=window,
        noise_estimate=p_hat, noise_standard_error=p_se,
        calibration_drift_estimate=b_hat,
        calibration_drift_standard_error=float(calibration_sigma),
        syndrome_rate=q, monitor_shots=monitor_shots,
        qec_logical_error_rate=float(np.mean(qec_failures)),
        decoder_latency_seconds=float(decoder_latency),
        resource_utilization={"monitor_distance":3,"monitor_qubits":3,
                              "monitor_memory_bytes":int(errors.nbytes+syndromes.nbytes)},
        circuit_depth=circuit_depth, gate_count=gate_count,
    )
