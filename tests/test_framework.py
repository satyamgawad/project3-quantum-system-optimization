from __future__ import annotations
import unittest
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
P1=ROOT.parent/'Project1'; P2=ROOT.parent/'Project2'

class FrameworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from error_correction.adapters import load_foundations
        cls.f=load_foundations(P1,P2)

    def test_exact_circuit_optimization_preserves_unitary_and_reduces_cost(self):
        from circuit_optimization.optimizer import available_options
        baseline,optimized=available_options()
        self.assertTrue(optimized.equivalence_verified)
        self.assertEqual(optimized.approximation_error_bound,0)
        self.assertLess(optimized.circuit.gate_count,baseline.circuit.gate_count)
        self.assertLessEqual(optimized.circuit.depth,baseline.circuit.depth)

    def test_syndrome_only_matching_and_majority_agree_on_tested_model(self):
        rng=np.random.default_rng(912)
        errors=self.f['sample_bit_flip']((512,5),0.035,rng).astype(np.uint8)
        syndromes=self.f['repetition_syndrome'](errors)
        majority,matching=self._decode_pair(errors,syndromes,5,0.035)
        np.testing.assert_array_equal(majority,matching)

    def _decode_pair(self,errors,syndromes,d,p):
        from error_correction.adapters import decode_syndromes
        return decode_syndromes(syndromes,distance=d,assumed_probability=p,
            decoder_class=self.f['PyMatchingSyndromeDecoder'],
            decode_repetition=self.f['decode_repetition'],errors=errors)

    def test_monitor_observation_excludes_hidden_state(self):
        from dataclasses import fields
        from system_monitor.monitor import HiddenState,observe
        obs=observe(HiddenState(.03,.005),trajectory_id='t',scenario='stable',window=0,
            monitor_shots=128,calibration_sigma=.003,seed=4,
            repetition_syndrome=self.f['repetition_syndrome'],sample_bit_flip=self.f['sample_bit_flip'],
            syndrome_rate_to_probability=self.f['syndrome_rate_to_probability'],
            decode_repetition=self.f['decode_repetition'],
            circuit_depth=10,gate_count=10)
        names={x.name for x in fields(obs)}
        self.assertNotIn('base_noise',names);self.assertNotIn('calibration_drift',names)
        self.assertGreaterEqual(obs.noise_estimate,0)
        self.assertLess(obs.noise_estimate,.5)
        self.assertGreaterEqual(obs.qec_logical_error_rate,0)
        self.assertGreater(obs.resource_utilization['monitor_qubits'],0)

    def test_objective_penalizes_higher_noise_at_fixed_action(self):
        from coordination_engine.objective import system_score
        low=system_score(distance=3,p_effective=.01,circuit_depth=8,gate_count=8,
            calibration_shots=0,base_depth=10,base_gate_count=10)['score']
        high=system_score(distance=3,p_effective=.06,circuit_depth=8,gate_count=8,
            calibration_shots=0,base_depth=10,base_gate_count=10)['score']
        self.assertGreaterEqual(high,low)

    def test_policies_accept_observation_without_oracle_fields(self):
        from types import SimpleNamespace
        from coordination_engine.search import ActionSpace
        from optimization_controller.policies import (StaticPolicy,IndependentPolicy,
            RuleBasedPolicy,CoordinatedPolicy,fit_learned_policy)
        obs=SimpleNamespace(noise_estimate=.04,noise_standard_error=.003,
            calibration_drift_estimate=.006,calibration_drift_standard_error=.003)
        space=ActionSpace()
        model,_,_=fit_learned_policy(space,train_count=12,validation_count=6,seed=77)
        for policy in (StaticPolicy(),IndependentPolicy(),RuleBasedPolicy(),CoordinatedPolicy(),model):
            action=policy.choose(obs,space)
            self.assertIn(action.distance,(3,5,7))
            self.assertIn(action.calibration,('none','quick','full'))
            self.assertIn(action.circuit,('baseline','exact_cancel'))

if __name__=='__main__':unittest.main()
