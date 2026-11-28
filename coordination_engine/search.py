"""Finite action menu for independent and coordinated decision policies."""
from __future__ import annotations
from dataclasses import dataclass
from calibration.optimizer import LEVELS, corrected_rate_estimate
from circuit_optimization.optimizer import available_options
from coordination_engine.objective import Weights, system_score


@dataclass(frozen=True)
class Action:
    distance: int
    calibration: str
    circuit: str

    def to_dict(self) -> dict:
        return {"distance": self.distance, "calibration": self.calibration, "circuit": self.circuit}


class ActionSpace:
    def __init__(self, distances=(3, 5, 7)):
        self.distances = tuple(distances)
        self.calibrations = LEVELS
        self.circuits = available_options()
        self.circuit_by_name = {o.name: o for o in self.circuits}
        self.actions = tuple(Action(d, c.name, q.name) for d in self.distances
                             for c in self.calibrations for q in self.circuits)
        self.base_depth = max(o.circuit.depth for o in self.circuits)
        self.base_gate_count = max(o.circuit.gate_count for o in self.circuits)

    def predicted(self, observation, action: Action, weights=Weights(), reliability_scale=0.04):
        calibration = next(c for c in self.calibrations if c.name == action.calibration)
        circuit = self.circuit_by_name[action.circuit]
        p = corrected_rate_estimate(observation.noise_estimate,
                                    observation.calibration_drift_estimate,
                                    calibration.correction_fraction)
        return system_score(distance=action.distance, p_effective=p,
                            circuit_depth=circuit.circuit.depth,
                            gate_count=circuit.circuit.gate_count,
                            calibration_shots=calibration.shots,
                            base_depth=self.base_depth,
                            base_gate_count=self.base_gate_count,
                            reliability_scale=reliability_scale, weights=weights)

    def best(self, observation, weights=Weights(), reliability_scale=0.04,
             actions=None) -> Action:
        options = self.actions if actions is None else tuple(actions)
        return min(options, key=lambda a: self.predicted(observation, a, weights,
                                                         reliability_scale)["score"])
