"""Predeclared normalized multi-objective function."""
from __future__ import annotations
from dataclasses import dataclass
from math import comb


@dataclass(frozen=True)
class Weights:
    reliability: float = 0.55
    qec_qubits: float = 0.17
    circuit_depth: float = 0.10
    gate_count: float = 0.08
    calibration: float = 0.10


def logical_failure_probability(distance: int, p: float) -> float:
    p = min(0.499999, max(0.0, float(p)))
    threshold = distance // 2 + 1
    return sum(comb(distance, k) * p**k * (1-p)**(distance-k)
               for k in range(threshold, distance + 1))


def system_score(*, distance: int, p_effective: float, circuit_depth: int,
                 gate_count: int, calibration_shots: int,
                 base_depth: int, base_gate_count: int,
                 reliability_scale: float = 0.04,
                 weights: Weights = Weights()) -> dict:
    block_failure = logical_failure_probability(distance, p_effective)
    exposure = max(0.0, circuit_depth / max(1, base_depth))
    circuit_failure = 1.0 - (1.0 - block_failure) ** exposure
    normalized_risk = min(1.0, circuit_failure / reliability_scale)
    terms = {
        "reliability": weights.reliability * normalized_risk,
        "qec_qubits": weights.qec_qubits * (distance / 7.0),
        "circuit_depth": weights.circuit_depth * (circuit_depth / max(1, base_depth)),
        "gate_count": weights.gate_count * (gate_count / max(1, base_gate_count)),
        "calibration": weights.calibration * (calibration_shots / 128.0),
    }
    return {
        "score": float(sum(terms.values())), "terms": terms,
        "logical_block_failure_probability": float(block_failure),
        "circuit_failure_probability": float(circuit_failure),
        "normalized_risk": float(normalized_risk),
    }
