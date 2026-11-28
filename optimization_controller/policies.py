"""Transparent decision policies and a small ridge-regression surrogate."""
from __future__ import annotations
from dataclasses import asdict
import numpy as np
import time
from calibration.optimizer import LEVEL_BY_NAME
from coordination_engine.objective import Weights, system_score
from coordination_engine.search import Action, ActionSpace


class Policy:
    name = "policy"
    def choose(self, observation, space: ActionSpace) -> Action:
        raise NotImplementedError


class StaticPolicy(Policy):
    name = "static"
    def choose(self, observation, space):
        del observation
        return Action(5, "none", "baseline")


class IndependentPolicy(Policy):
    """Optimize each task against its own local criterion, then combine actions."""
    name = "independent"

    def choose(self, observation, space):
        base = space.circuit_by_name["baseline"]
        d_actions = [Action(d, "none", "baseline") for d in space.distances]
        distance = min(d_actions, key=lambda a: (
            space.predicted(observation, a)["terms"]["reliability"] +
            space.predicted(observation, a)["terms"]["qec_qubits"]))
        cal_actions = [Action(5, c.name, "baseline") for c in space.calibrations]
        calibration = min(cal_actions, key=lambda a: (
            space.predicted(observation, a)["terms"]["reliability"] +
            space.predicted(observation, a)["terms"]["calibration"]))
        circuit_actions = [Action(5, "none", c.name) for c in space.circuits]
        circuit = min(circuit_actions, key=lambda a: (
            space.predicted(observation, a)["terms"]["reliability"] +
            space.predicted(observation, a)["terms"]["circuit_depth"] +
            space.predicted(observation, a)["terms"]["gate_count"]))
        del base
        return Action(distance.distance, calibration.calibration, circuit.circuit)


class RuleBasedPolicy(Policy):
    name = "rule_based"

    def choose(self, observation, space):
        p = observation.noise_estimate
        d = 3 if p < 0.018 else 5 if p < 0.045 else 7
        b = abs(observation.calibration_drift_estimate)
        cal = "full" if b >= 0.008 else "quick" if b >= 0.003 else "none"
        return Action(d, cal, "exact_cancel")


class CoordinatedPolicy(Policy):
    name = "coordinated"

    def choose(self, observation, space):
        return space.best(observation)


def action_features(observation, action: Action) -> np.ndarray:
    p = float(observation.noise_estimate)
    b = float(observation.calibration_drift_estimate)
    se = float(observation.noise_standard_error)
    cal = LEVEL_BY_NAME[action.calibration]
    d = action.distance
    circuit_exact = float(action.circuit == "exact_cancel")
    return np.asarray([
        1.0, p, p*p, p*p*p, b, b*b, abs(b), p*b, se,
        float(d == 3), float(d == 5), float(d == 7),
        float(cal.name == "quick"), float(cal.name == "full"),
        cal.correction_fraction, cal.shots/128.0, circuit_exact,
        p*float(d == 3), p*float(d == 5), p*float(d == 7),
        p*p*float(d == 3), p*p*float(d == 5), p*p*float(d == 7),
        b*cal.correction_fraction, abs(b)*cal.correction_fraction,
        p*circuit_exact, cal.correction_fraction*float(d == 3),
        cal.correction_fraction*float(d == 5), cal.correction_fraction*float(d == 7),
    ], dtype=float)


class LearnedSurrogatePolicy(Policy):
    name = "learned"

    def __init__(self, coefficients: np.ndarray):
        self.coefficients = np.asarray(coefficients, dtype=float)

    def predict(self, observation, action):
        return float(action_features(observation, action) @ self.coefficients)

    def choose(self, observation, space):
        return min(space.actions, key=lambda a: self.predict(observation, a))


def synthetic_states(count: int, seed: int, noise_low: float, noise_high: float,
                     noise_sigma: float, bias_sigma: float):
    """Draw independent simulated states for train, validation, or test splits."""
    from types import SimpleNamespace
    rng = np.random.default_rng(seed)
    states = []
    for i in range(count):
        base = float(rng.uniform(noise_low, noise_high))
        bias = float(rng.uniform(-0.012, 0.015))
        p_true = float(np.clip(base + bias, 1e-5, 0.45))
        p_obs = float(np.clip(p_true + rng.normal(0, noise_sigma), 1e-5, 0.45))
        b_obs = float(bias + rng.normal(0, bias_sigma))
        obs = SimpleNamespace(noise_estimate=p_obs,
                              calibration_drift_estimate=b_obs,
                              noise_standard_error=noise_sigma,
                              calibration_drift_standard_error=bias_sigma)
        states.append((f"synthetic-{i:04d}", base, bias, obs))
    return states


def _true_action_score(space, action, base, bias, reliability_scale):
    cal = LEVEL_BY_NAME[action.calibration]
    residual = float(np.clip(base + bias * (1.0-cal.correction_fraction), 1e-5, 0.45))
    circ = space.circuit_by_name[action.circuit].circuit
    return system_score(distance=action.distance, p_effective=residual,
                        circuit_depth=circ.depth, gate_count=circ.gate_count,
                        calibration_shots=cal.shots, base_depth=space.base_depth,
                        base_gate_count=space.base_gate_count,
                        reliability_scale=reliability_scale)["score"]


def fit_learned_policy(space: ActionSpace, *, train_count=120, validation_count=40,
                       seed=20261115, reliability_scale=0.04,
                       noise_low=0.01, noise_high=0.06) -> tuple[LearnedSurrogatePolicy, dict, list[dict]]:
    """Fit action-value ridge model; split by independent generated system state."""
    started=time.perf_counter()
    train = synthetic_states(train_count, seed, noise_low, noise_high, 0.003, 0.003)
    valid = synthetic_states(validation_count, seed+1, noise_low, noise_high, 0.003, 0.003)

    def arrays(states):
        xs, ys = [], []
        for _, base, bias, obs in states:
            for action in space.actions:
                xs.append(action_features(obs, action))
                ys.append(_true_action_score(space, action, base, bias, reliability_scale))
        return np.stack(xs), np.asarray(ys)

    x_train, y_train = arrays(train)
    x_valid, y_valid = arrays(valid)
    candidates = (0.001, 0.01, 0.1, 1.0)
    scores = []
    for alpha in candidates:
        reg = np.eye(x_train.shape[1]) * alpha
        reg[0, 0] = 0.0
        beta = np.linalg.solve(x_train.T @ x_train + reg, x_train.T @ y_train)
        scores.append((float(np.mean((x_valid @ beta-y_valid)**2)), alpha, beta))
    mse, alpha, beta = min(scores, key=lambda item:item[0])
    training_seconds=time.perf_counter()-started
    model = LearnedSurrogatePolicy(beta)
    validation_rows = []
    for name, base, bias, obs in valid:
        chosen = model.choose(obs, space)
        best_oracle = min(space.actions, key=lambda a: _true_action_score(space,a,base,bias,reliability_scale))
        chosen_score = _true_action_score(space,chosen,base,bias,reliability_scale)
        oracle_score = _true_action_score(space,best_oracle,base,bias,reliability_scale)
        validation_rows.append({"state_id":name,"learned_score":chosen_score,"oracle_action_score":oracle_score,
                                "regret":chosen_score-oracle_score,"chosen_action":chosen.to_dict()})
    meta = {
        "model":"ordinary ridge regression on synthetic state-action outcomes",
        "feature_count":int(x_train.shape[1]), "train_states":len(train),
        "validation_states":len(valid), "train_rows":len(y_train),
        "validation_rows":len(y_valid), "selected_alpha":alpha,
        "validation_mse":mse,
        "training_and_validation_fit_seconds":float(training_seconds),
        "model_parameter_count":int(beta.size),
        "model_parameter_bytes":int(beta.nbytes),
        "validation_mean_action_regret":float(np.mean([r['regret'] for r in validation_rows])),
        "feature_inputs":["syndrome-derived noise estimate","noise estimate standard error",
                           "noisy calibration drift telemetry","candidate action encodings"],
        "oracle_fields_excluded_from_features":True,
        "training_noise_range":[noise_low,noise_high],
        "limitations":"synthetic simulator-trained surrogate; not an online learner or hardware controller",
    }
    return model, meta, validation_rows
