"""Held-out state-estimate perturbations and coordination ablations."""
from __future__ import annotations
from dataclasses import replace
import numpy as np
from calibration.optimizer import LEVEL_BY_NAME, simulated_residual_rate
from coordination_engine.search import ActionSpace
from optimization_controller.policies import CoordinatedPolicy, IndependentPolicy
from simulation.runner import _truth_score


def ablation_report(observation_rows, *, weights, reliability_scale):
    space=ActionSpace(); policies={"coordinated":CoordinatedPolicy(),"independent":IndependentPolicy()}
    restrictions={
        "no_calibration_actions":lambda a:a.calibration=="none",
        "no_circuit_optimization":lambda a:a.circuit=="baseline",
        "fixed_distance_5":lambda a:a.distance==5,
    }
    results={}
    for label in ["coordinated","independent",*restrictions,"no_calibration_sensor"]:
        scores=[]; regrets=[]
        for row in observation_rows:
            # Only measurement fields enter the policy. Oracle labels are kept for scoring.
            class Obs: pass
            o=Obs(); o.noise_estimate=row['noise_estimate']; o.noise_standard_error=row['noise_standard_error']
            o.calibration_drift_estimate=(0.0 if label=="no_calibration_sensor" else row['calibration_drift_estimate'])
            o.calibration_drift_standard_error=row['calibration_drift_standard_error']
            hidden=type("H",(),{"base_noise":row['simulator_true_base_noise_scoring_only'],
                                 "calibration_drift":row['simulator_true_calibration_drift_scoring_only']})()
            if label in policies:
                action=policies[label].choose(o,space)
            else:
                allowed=space.actions
                if label in restrictions: allowed=tuple(a for a in allowed if restrictions[label](a))
                action=space.best(o,actions=allowed)
            score=_truth_score(action,hidden,space,weights,reliability_scale)
            oracle=min(_truth_score(a,hidden,space,weights,reliability_scale) for a in space.actions)
            scores.append(score); regrets.append(score-oracle)
        results[label]={"mean_true_expected_objective":float(np.mean(scores)),
                        "mean_oracle_regret":float(np.mean(regrets)),"state_windows":len(scores)}
    base=results['coordinated']['mean_true_expected_objective']
    for label,item in results.items(): item['difference_vs_coordinated']=item['mean_true_expected_objective']-base
    return results


def robustness_report(observation_rows, *, learned_policy, weights, reliability_scale, seed=641):
    space=ActionSpace(); coord=CoordinatedPolicy(); rng=np.random.default_rng(seed)
    levels=(0.0,0.002,0.005,0.01)
    report=[]
    for sigma in levels:
        chosen_changes=[]; regrets=[]; score_error=[]
        for row in observation_rows:
            class Obs: pass
            o=Obs(); o.noise_estimate=float(np.clip(row['noise_estimate']+rng.normal(0,sigma),1e-5,.45))
            o.noise_standard_error=row['noise_standard_error']; o.calibration_drift_estimate=row['calibration_drift_estimate']
            o.calibration_drift_standard_error=row['calibration_drift_standard_error']
            clean=Obs(); clean.noise_estimate=row['noise_estimate']; clean.noise_standard_error=row['noise_standard_error']
            clean.calibration_drift_estimate=row['calibration_drift_estimate']; clean.calibration_drift_standard_error=row['calibration_drift_standard_error']
            hidden=type("H",(),{"base_noise":row['simulator_true_base_noise_scoring_only'],
                                 "calibration_drift":row['simulator_true_calibration_drift_scoring_only']})()
            for name,policy in (("coordinated",coord),("learned",learned_policy)):
                a=policy.choose(o,space); clean_a=policy.choose(clean,space)
                oracle=min(_truth_score(x,hidden,space,weights,reliability_scale) for x in space.actions)
                true=_truth_score(a,hidden,space,weights,reliability_scale)
                chosen_changes.append((name,a!=clean_a)); regrets.append((name,true-oracle))
                predicted=space.predicted(o,a,weights,reliability_scale)['score']
                score_error.append((name,abs(predicted-true)))
        for name in ('coordinated','learned'):
            subset=[x[1] for x in chosen_changes if x[0]==name]
            reg=[x[1] for x in regrets if x[0]==name]
            err=[x[1] for x in score_error if x[0]==name]
            report.append({"policy":name,"observation_noise_sigma":sigma,
                           "action_change_fraction_vs_clean":float(np.mean(subset)),
                           "mean_true_objective_regret":float(np.mean(reg)),
                           "mean_predicted_vs_true_score_absolute_error":float(np.mean(err)),
                           "scored_state_windows":len(subset)})
    return report
