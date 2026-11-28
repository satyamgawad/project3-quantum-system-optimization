"""Run policy comparisons on identical held-out scenario trajectories."""
from __future__ import annotations
from dataclasses import replace
import time
import numpy as np
from calibration.optimizer import LEVEL_BY_NAME, simulated_residual_rate
from circuit_optimization.optimizer import available_options
from coordination_engine.objective import Weights, logical_failure_probability
from coordination_engine.search import ActionSpace
from optimization_controller.policies import (StaticPolicy,IndependentPolicy,RuleBasedPolicy,
    CoordinatedPolicy,LearnedSurrogatePolicy)
from system_monitor.monitor import HiddenState, observe


def _observed_objective(action, failures, shots, space, calshots, weights, reliability_scale):
    circ=space.circuit_by_name[action.circuit].circuit
    block_rate=failures/shots
    circuit_rate=1-(1-block_rate)**(circ.depth/max(1,space.base_depth))
    normalized=min(1.0,circuit_rate/reliability_scale)
    terms={
        "reliability":weights.reliability*normalized,
        "qec_qubits":weights.qec_qubits*(action.distance/7),
        "circuit_depth":weights.circuit_depth*(circ.depth/space.base_depth),
        "gate_count":weights.gate_count*(circ.gate_count/space.base_gate_count),
        "calibration":weights.calibration*(calshots/128),
    }
    return float(sum(terms.values())), circuit_rate, terms


def _truth_score(action, hidden, space, weights, reliability_scale):
    cal=LEVEL_BY_NAME[action.calibration]
    p=simulated_residual_rate(hidden.base_noise,hidden.calibration_drift,cal.correction_fraction)
    circ=space.circuit_by_name[action.circuit].circuit
    block=logical_failure_probability(action.distance,p)
    circuit=1-(1-block)**(circ.depth/space.base_depth)
    norm=min(1.0,circuit/reliability_scale)
    return (weights.reliability*norm + weights.qec_qubits*action.distance/7+
            weights.circuit_depth*circ.depth/space.base_depth+
            weights.gate_count*circ.gate_count/space.base_gate_count+
            weights.calibration*cal.shots/128)


def evaluate_trajectories(*, trajectories, foundations, project1_root, train_model,
                          monitor_shots=256, shots_per_window=2048,
                          calibration_sigma=0.003, seed=20261115,
                          weights=Weights(), reliability_scale=0.04):
    space=ActionSpace()
    policies=[StaticPolicy(),IndependentPolicy(),RuleBasedPolicy(),CoordinatedPolicy(),train_model]
    sample_bit_flip=foundations['sample_bit_flip']
    rep_syndrome=foundations['repetition_syndrome']
    majority=foundations['decode_repetition']
    decoder_cls=foundations['PyMatchingSyndromeDecoder']
    syndrome_to_p=foundations['syndrome_rate_to_probability']
    rows=[]; observation_rows=[]; trajectory_meta=[]
    options=available_options()
    for ti,(trajectory_id,scenario,hidden_states) in enumerate(trajectories):
        selected_hist={p.name:[] for p in policies}
        for wi,hidden in enumerate(hidden_states):
            obs=observe(hidden,trajectory_id=trajectory_id,scenario=scenario,window=wi,
                        monitor_shots=monitor_shots,calibration_sigma=calibration_sigma,
                        seed=seed+ti*1009+wi*97,
                        repetition_syndrome=rep_syndrome,sample_bit_flip=sample_bit_flip,
                        syndrome_rate_to_probability=syndrome_to_p,
                        decode_repetition=majority,
                        circuit_depth=space.base_depth,gate_count=space.base_gate_count)
            observation_rows.append({**obs.to_dict(),
                "simulator_true_base_noise_scoring_only":hidden.base_noise,
                "simulator_true_calibration_drift_scoring_only":hidden.calibration_drift})
            oracle_action=min(space.actions,key=lambda a:_truth_score(a,hidden,space,weights,reliability_scale))
            for policy in policies:
                started=time.perf_counter(); action=policy.choose(obs,space); controller_seconds=time.perf_counter()-started
                selected_hist[policy.name].append(action)
                cal=LEVEL_BY_NAME[action.calibration]
                p_actual=simulated_residual_rate(hidden.base_noise,hidden.calibration_drift,cal.correction_fraction)
                p_assumed=float(np.clip(obs.noise_estimate-obs.calibration_drift_estimate*cal.correction_fraction,1e-5,0.499))
                rng=np.random.default_rng(np.random.SeedSequence([seed,ti,wi,action.distance]))
                errors=sample_bit_flip((shots_per_window,action.distance),p_actual,rng).astype(np.uint8)
                syndromes=rep_syndrome(errors)
                decode_started=time.perf_counter()
                decoder=decoder_cls(action.distance,p_assumed,project1_root=project1_root)
                correction=decoder.decode_batch(syndromes)
                matching_logical=((errors^correction).sum(axis=1)%2).astype(np.uint8)
                decoder_seconds=time.perf_counter()-decode_started
                majority_logical=majority(errors).astype(np.uint8)
                fails=int(matching_logical.sum()); majfails=int(majority_logical.sum())
                score,circuit_rate,terms=_observed_objective(action,fails,shots_per_window,space,
                    cal.shots,weights,reliability_scale)
                true_score=_truth_score(action,hidden,space,weights,reliability_scale)
                oracle_score=_truth_score(oracle_action,hidden,space,weights,reliability_scale)
                circuit=space.circuit_by_name[action.circuit]
                rows.append({
                    "trajectory_id":trajectory_id,"scenario":scenario,"window":wi,
                    "transition_window":len(hidden_states)//2 if scenario in ("sudden","unseen") else None,
                    "policy":policy.name,"action":action.to_dict(),"distance":action.distance,
                    "calibration":action.calibration,"calibration_shots":cal.shots,
                    "circuit":action.circuit,"circuit_depth":circuit.circuit.depth,
                    "gate_count":circuit.circuit.gate_count,
                    "circuit_equivalence_verified":circuit.equivalence_verified,
                    "approximation_error_bound":circuit.approximation_error_bound,
                    "shots":shots_per_window,"logical_failures_matching":fails,
                    "logical_failures_majority":majfails,
                    "logical_error_rate":fails/shots_per_window,
                    "majority_logical_error_rate":majfails/shots_per_window,
                    "circuit_failure_rate_estimate":circuit_rate,"objective_score":score,
                    "objective_terms":terms,"oracle_expected_score_scoring_only":oracle_score,
                    "expected_regret_scoring_only":max(0.0,true_score-oracle_score),
                    "simulator_noise_after_calibration_scoring_only":p_actual,
                    "controller_seconds":controller_seconds,
                    "decoder_seconds":decoder_seconds,
                    "decoder_seconds_per_shot":decoder_seconds/shots_per_window,
                    "noise_estimate":obs.noise_estimate,
                    "noise_estimate_se":obs.noise_standard_error,
                    "calibration_drift_estimate":obs.calibration_drift_estimate,
                    "simulator_true_base_noise_scoring_only":hidden.base_noise,
                    "simulator_true_calibration_drift_scoring_only":hidden.calibration_drift,
                    "oracle_action_scoring_only":oracle_action.to_dict(),
                })
        if scenario=="sudden":
            midpoint=len(hidden_states)//2
            for policy in policies:
                seq=selected_hist[policy.name]
                regrets=[_truth_score(a,hidden_states[w],space,weights,reliability_scale)-
                         min(_truth_score(x,hidden_states[w],space,weights,reliability_scale) for x in space.actions)
                         for w,a in enumerate(seq)]
                lag=None
                for w in range(midpoint,len(regrets)-1):
                    if regrets[w] <= .02 and regrets[w+1] <= .02:
                        lag=w-midpoint; break
                trajectory_meta.append({"trajectory_id":trajectory_id,"scenario":scenario,
                    "policy":policy.name,"transition_window":midpoint,
                    "adaptation_lag_windows":lag,
                    "adaptation_censored":lag is None,
                    "post_transition_expected_regret":float(np.mean(regrets[midpoint:]))})
    return rows,observation_rows,trajectory_meta
