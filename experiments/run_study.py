"""Run the complete, bounded Project 3 simulation study."""
from __future__ import annotations
import argparse,csv,json,platform,os,sys,importlib.metadata,time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_P1=ROOT.parent/'Project1'; DEFAULT_P2=ROOT.parent/'Project2'


def write_csv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not rows: return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for row in rows:
            w.writerow({k:(json.dumps(v,separators=(',',':')) if isinstance(v,(dict,list,tuple)) else v)
                        for k,v in row.items()})


def cluster_metric(rows,key,seed,replicates=2000):
    from collections import defaultdict
    groups=defaultdict(list)
    for r in rows: groups[r['trajectory_id']].append(float(r[key]))
    vals=np.asarray([np.mean(groups[k]) for k in sorted(groups)])
    if not len(vals): return {"clusters":0,"mean":None,"ci95":[None,None]}
    rng=np.random.default_rng(seed); samples=vals[rng.integers(0,len(vals),(replicates,len(vals)))].mean(axis=1)
    return {"clusters":int(len(vals)),"mean":float(vals.mean()),
            "ci95":[float(x) for x in np.quantile(samples,[.025,.975])],"replicates":replicates}


def make_summary(rows,scenarios,policies,seed):
    from evaluation.metrics import paired_cluster_bootstrap_difference
    result={"overall":{},"by_scenario":{},"paired_objective_difference_coordinated_minus_independent":{},
            "paired_circuit_failure_difference_coordinated_minus_independent":{},
            "paired_logical_error_difference_coordinated_minus_independent":{}}
    for pol in policies:
        subset=[r for r in rows if r['policy']==pol]
        f=sum(r['logical_failures_matching'] for r in subset); shots=sum(r['shots'] for r in subset)
        result['overall'][pol]={
            "logical_error_rate":f/shots if shots else None,
            "logical_error_rate_ci95_trajectory_mean":cluster_metric(subset,'logical_error_rate',seed+len(pol)),
            "circuit_failure_rate_estimate":cluster_metric(subset,'circuit_failure_rate_estimate',seed+len(pol)+11),
            "objective_score":cluster_metric(subset,'objective_score',seed+len(pol)+1),
            "expected_regret_scoring_only":cluster_metric(subset,'expected_regret_scoring_only',seed+len(pol)+2),
            "mean_controller_ms":1000*float(np.mean([r['controller_seconds'] for r in subset])),
            "mean_decoder_ms_per_shot":1000*float(np.mean([r['decoder_seconds_per_shot'] for r in subset])),
            "mean_calibration_shots_per_window":float(np.mean([r['calibration_shots'] for r in subset])),
            "mean_distance":float(np.mean([r['distance'] for r in subset])),
            "mean_circuit_depth":float(np.mean([r['circuit_depth'] for r in subset])),
            "mean_gate_count":float(np.mean([r['gate_count'] for r in subset])),
            "majority_matching_failure_disagreements":sum(r['logical_failures_majority'] != r['logical_failures_matching'] for r in subset),
            "sample_count":int(shots),"trajectory_count":len({r['trajectory_id'] for r in subset}),
        }
    for scenario in scenarios:
        result['by_scenario'][scenario]={}
        for pol in policies:
            subset=[r for r in rows if r['policy']==pol and r['scenario']==scenario]
            f=sum(r['logical_failures_matching'] for r in subset); shots=sum(r['shots'] for r in subset)
            result['by_scenario'][scenario][pol]={
                "logical_error_rate":f/shots if shots else None,
                "logical_error_rate_ci95_trajectory_mean":cluster_metric(subset,'logical_error_rate',seed+len(pol)+len(scenario)),
                "circuit_failure_rate_estimate":cluster_metric(subset,'circuit_failure_rate_estimate',seed+len(pol)+len(scenario)+11),
                "objective_score":cluster_metric(subset,'objective_score',seed+len(pol)+len(scenario)+1),
                "expected_regret_scoring_only":cluster_metric(subset,'expected_regret_scoring_only',seed+len(pol)+len(scenario)+2),
                "trajectories":len({r['trajectory_id'] for r in subset}),"shots":int(shots),
            }
    for scenario in scenarios:
        c=[r for r in rows if r['scenario']==scenario and r['policy']=='coordinated']
        i=[r for r in rows if r['scenario']==scenario and r['policy']=='independent']
        result['paired_objective_difference_coordinated_minus_independent'][scenario]=paired_cluster_bootstrap_difference(c,i,'objective_score',seed=seed+97+len(scenario))
        result['paired_circuit_failure_difference_coordinated_minus_independent'][scenario]=paired_cluster_bootstrap_difference(c,i,'circuit_failure_rate_estimate',seed=seed+197+len(scenario))
        result['paired_logical_error_difference_coordinated_minus_independent'][scenario]=paired_cluster_bootstrap_difference(c,i,'logical_error_rate',seed=seed+297+len(scenario))
    c=[r for r in rows if r['policy']=='coordinated']; i=[r for r in rows if r['policy']=='independent']
    result['paired_objective_difference_coordinated_minus_independent']['overall']=paired_cluster_bootstrap_difference(c,i,'objective_score',seed=seed+100)
    result['paired_circuit_failure_difference_coordinated_minus_independent']['overall']=paired_cluster_bootstrap_difference(c,i,'circuit_failure_rate_estimate',seed=seed+200)
    result['paired_logical_error_difference_coordinated_minus_independent']['overall']=paired_cluster_bootstrap_difference(c,i,'logical_error_rate',seed=seed+300)
    return result


def main():
    wall_started=time.perf_counter()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'config/default.json')
    parser.add_argument('--project1-root',type=Path,default=DEFAULT_P1)
    parser.add_argument('--project2-root',type=Path,default=DEFAULT_P2)
    parser.add_argument('--quick',action='store_true',help='small smoke-scale run; not for research inference')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'results')
    args=parser.parse_args(); cfg=json.loads(args.config.read_text())
    if args.quick:
        cfg.update(train_trajectories=24,validation_trajectories=10,test_trajectories_per_scenario=2,
                   windows_per_trajectory=4,shots_per_window=256,monitor_shots=64)
    if not args.project1_root.exists() or not args.project2_root.exists():
        parser.error('Project 1 and Project 2 roots must both exist')
    from error_correction.adapters import load_foundations
    from coordination_engine.objective import Weights
    from optimization_controller.policies import fit_learned_policy
    from simulation.scenarios import make_trajectory
    from simulation.runner import evaluate_trajectories
    from evaluation.robustness import ablation_report,robustness_report
    foundations=load_foundations(args.project1_root,args.project2_root)
    weights=Weights(**cfg['objective_weights'])
    from coordination_engine.search import ActionSpace
    space=ActionSpace(tuple(cfg['distances']))
    learned,learn_meta,validation=fit_learned_policy(space,
        train_count=cfg['train_trajectories'],validation_count=cfg['validation_trajectories'],
        seed=cfg['seed'],reliability_scale=cfg['reliability_scale'],
        noise_low=cfg['scenario_rates'][0],noise_high=cfg['scenario_rates'][1])
    episodes=[]
    scenario_seeds={name:cfg['seed']+10000*(i+1) for i,name in enumerate(cfg['scenarios'])}
    for si,scenario in enumerate(cfg['scenarios']):
        for j in range(cfg['test_trajectories_per_scenario']):
            tid=f"{scenario}-test-{j:03d}"
            states=make_trajectory(scenario,windows=cfg['windows_per_trajectory'],
                seed=scenario_seeds[scenario]+j,make_schedule=foundations['make_schedule'],
                noise_low=cfg['scenario_rates'][0],noise_high=cfg['scenario_rates'][1],
                unseen_rate=cfg['unseen_rate'])
            episodes.append((tid,scenario,states))
    rows,observations,adaptation=evaluate_trajectories(trajectories=episodes,
        foundations=foundations,project1_root=args.project1_root,train_model=learned,
        monitor_shots=cfg['monitor_shots'],shots_per_window=cfg['shots_per_window'],
        calibration_sigma=cfg['calibration_monitor_sigma'],seed=cfg['seed'],weights=weights,
        reliability_scale=cfg['reliability_scale'])
    policies=cfg['policies']; scenarios=cfg['scenarios']
    summary=make_summary(rows,scenarios,policies,cfg['seed'])
    sudden={p:[r for r in adaptation if r['policy']==p] for p in policies}
    adaptation_summary={p:{"trajectory_count":len(sudden[p]),
        "mean_adaptation_lag_windows":float(np.mean([r['adaptation_lag_windows'] for r in sudden[p] if r['adaptation_lag_windows'] is not None])) if any(r['adaptation_lag_windows'] is not None for r in sudden[p]) else None,
        "censored_fraction":float(np.mean([r['adaptation_censored'] for r in sudden[p]])) if sudden[p] else None,
        "mean_post_transition_expected_regret":float(np.mean([r['post_transition_expected_regret'] for r in sudden[p]])) if sudden[p] else None}
        for p in policies}
    robustness=robustness_report(observations,learned_policy=learned,weights=weights,
                                 reliability_scale=cfg['reliability_scale'],seed=cfg['seed']+5)
    ablations=ablation_report(observations,weights=weights,reliability_scale=cfg['reliability_scale'])
    metadata={
        "created_utc":datetime.now(timezone.utc).isoformat(),"project":cfg['project'],
        "seed":cfg['seed'],"config":cfg,"phase":"bounded end-to-end simulation study",
        "training_split":"independent synthetic states; no held-out scenario outcomes used",
        "validation_split":"independent synthetic states; selects ridge regularization only",
        "test_split":"independent trajectory seeds; 12 trajectories per scenario in standard run",
        "operational_inputs":["syndrome-derived noise estimate","its approximate standard error","noisy calibration-drift telemetry","circuit descriptors"],
        "simulator_truth":"retained in result sidecar fields solely for outcome scoring, adaptation/regret analysis, and oracle diagnostic; never passed to policy choose()",
        "project1_root":str(args.project1_root.resolve()),"project2_root":str(args.project2_root.resolve()),
        "integration_modules":["Project1 noise sampler","Project1 repetition syndrome","Project1 repetition decoder","Project1 dynamic noise schedules","Project2 syndrome-only PyMatching decoder","Project2 syndrome-rate estimator"],
        "learned_policy":learn_meta,"validation_action_diagnostics":validation,
        "uncertainty":"trajectory-cluster bootstrap; 2000 resamples; small number of independent trajectories limits precision",
        "system":{"python":platform.python_version(),"platform":platform.platform(),"logical_cpus":os.cpu_count(),
                  "packages":{p:(importlib.metadata.version(p) if _has_package(p) else None) for p in ['numpy','scipy','matplotlib','stim','pymatching','pandas','torch','qiskit','qiskit-aer','scikit-learn']},
                  "memory_total_bytes":_memory_total_bytes(),
                  "memory_peak_rss_bytes":_max_rss_bytes(),
                  "wall_runtime_seconds_before_report_write":float(time.perf_counter()-wall_started)},
        "limitations":[
            "all observations and hardware responses are synthetic; no hardware connection or control",
            "QEC core is single-shot repetition code with phenomenological independent X noise and perfect syndrome measurements",
            "calibration is an additive synthetic drift model and a small discrete correction menu",
            "circuit IR is two-qubit and optimization only removes adjacent involutory gate pairs after matrix equivalence checking",
            "multi-objective weights and reliability scale are preregistered design choices, not universal utility values",
            "the learned policy is an offline ridge surrogate fit on synthetic training states, not an online or deep learning system",
            "timings are single-machine Python measurements and are environment-sensitive",
            "test set has 12 independent trajectories per scenario; uncertainty is exploratory, especially within scenario strata",
            "approximate transformations, Qiskit/Aer execution, and PyTorch models are not included because unneeded for this bounded prototype and unavailable in the validated environment",
        ]}
    report={"metadata":metadata,"summary":summary,"adaptation":adaptation_summary,
            "adaptation_trajectories":adaptation,"robustness":robustness,"ablations":ablations}
    out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'policy_windows.csv',rows)
    write_csv(ROOT/'datasets'/'processed'/'system_observations.csv',observations)
    write_csv(out/'validation_action_diagnostics.csv',validation)
    (out/'policy_comparison_report.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'learned_model.json').write_text(json.dumps({"coefficients":learned.coefficients.tolist(),"metadata":learn_meta},indent=2)+'\n')
    (out/'run_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    (out/'generalization_robustness_report.json').write_text(json.dumps({"by_scenario":summary['by_scenario'],"robustness":robustness,"adaptation":adaptation_summary},indent=2)+'\n')
    (out/'ablation_report.json').write_text(json.dumps(ablations,indent=2)+'\n')
    print(f"Wrote {len(rows)} policy-window outcomes across {len(episodes)} independent test trajectories to {out}")
    print(f"Coordinated objective: {summary['overall']['coordinated']['objective_score']['mean']:.4f}")
    print(f"Independent objective: {summary['overall']['independent']['objective_score']['mean']:.4f}")


def _has_package(name):
    try: importlib.metadata.version(name); return True
    except importlib.metadata.PackageNotFoundError: return False

def _max_rss_bytes():
    try:
        import resource
        value=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return value if platform.system()=='Darwin' else value*1024
    except Exception: return None

def _memory_total_bytes():
    try:
        return int(os.sysconf('SC_PHYS_PAGES')*os.sysconf('SC_PAGE_SIZE'))
    except (ValueError,OSError,AttributeError):
        try:
            import psutil
            return int(psutil.virtual_memory().total)
        except Exception: return None

if __name__=='__main__': main()
