"""Render a concise markdown result report from the current experiment outputs."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    report=json.loads((ROOT/'results'/'policy_comparison_report.json').read_text())
    overall=report['summary']['overall']; paired=report['summary']['paired_objective_difference_coordinated_minus_independent']['overall']
    circuit_pair=report['summary']['paired_circuit_failure_difference_coordinated_minus_independent']['overall']
    logical_pair=report['summary']['paired_logical_error_difference_coordinated_minus_independent']['overall']
    meta=report['metadata']; cfg=meta['config']; labels={'static':'Static','independent':'Independent','rule_based':'Rule-based','coordinated':'Coordinated search','learned':'Learned surrogate'}
    def f(x,n=4):return f'{x:.{n}f}'
    def pct(x):return f'{x*100:.3f}%'
    out=[]
    out += ['# Project 3 research report','',f"Generated from run `{meta['created_utc']}` with master seed `{meta['seed']}`.",'',
        '## Summary','',
        'This is a simulation-only, exploratory comparison. No hardware was controlled and no device data were used. The weighted objective was specified before this run; a lower value is better only under those configured preferences. The outcome does not imply that every metric improved.','',
        f"The coordinated search score was **{f(overall['coordinated']['objective_score']['mean'])}** (trajectory-bootstrap 95% interval {f(overall['coordinated']['objective_score']['ci95'][0])}–{f(overall['coordinated']['objective_score']['ci95'][1])}), compared with **{f(overall['independent']['objective_score']['mean'])}** for independent optimization. The paired difference (coordinated minus independent) was **{f(paired['mean'])}** (95% interval {f(paired['ci95'][0])} to {f(paired['ci95'][1])}; {paired['clusters']} trajectory clusters).",
        f"The coordinated policy's measured logical block-error rate was **{pct(overall['coordinated']['logical_error_rate'])}**, versus **{pct(overall['independent']['logical_error_rate'])}** for independent optimization. Paired difference: {pct(logical_pair['mean'])} (95% interval {pct(logical_pair['ci95'][0])} to {pct(logical_pair['ci95'][1])}). The coordinated policy used a lower mean repetition distance ({f(overall['coordinated']['mean_distance'],2)} vs. {f(overall['independent']['mean_distance'],2)}).",
        f"The depth-adjusted circuit-failure estimate was {pct(overall['coordinated']['circuit_failure_rate_estimate']['mean'])} for coordinated search and {pct(overall['independent']['circuit_failure_rate_estimate']['mean'])} for independent optimization; paired difference {pct(circuit_pair['mean'])} (95% interval {pct(circuit_pair['ci95'][0])} to {pct(circuit_pair['ci95'][1])}). This is derived from sampled block error and depth exposure, not a direct circuit-level gate-by-gate simulation.",'',
        'These outcomes show a trade-off in this model: the coordinated policy minimized the configured composite score, but did not minimize block-error rate or the depth-adjusted circuit-risk estimate. The rule-based policy had the lowest observed block-error rate while incurring more calibration shots. The result is preference-dependent and is not evidence of a general reliability improvement.','',
        '## Policy outcomes','',
        '| Policy | Weighted score (95% trajectory CI) | Block logical error (95% trajectory CI) | Depth-adjusted circuit failure (95% trajectory CI) | Mean distance | Calibration shots/window | Decoder ms/shot | Decision time (ms) |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for p in cfg['policies']:
        x=overall[p];ci=x['objective_score']['ci95']
        le=x['logical_error_rate_ci95_trajectory_mean'];cr=x['circuit_failure_rate_estimate']
        out.append(f"| {labels[p]} | {f(x['objective_score']['mean'])} ({f(ci[0])}–{f(ci[1])}) | {pct(x['logical_error_rate'])} ({pct(le['ci95'][0])}–{pct(le['ci95'][1])}) | {pct(cr['mean'])} ({pct(cr['ci95'][0])}–{pct(cr['ci95'][1])}) | {f(x['mean_distance'],2)} | {f(x['mean_calibration_shots_per_window'],1)} | {f(x['mean_decoder_ms_per_shot'],5)} | {f(x['mean_controller_ms'],4)} |")
    out += ['', '## Scenario-level weighted objective','',
        '| Scenario | Static | Independent | Rule-based | Coordinated | Learned |','|---|---:|---:|---:|---:|---:|']
    for s,pols in report['summary']['by_scenario'].items():
        out.append('| '+s.title()+' | '+' | '.join(f"{f(pols[p]['objective_score']['mean'])}" for p in cfg['policies'])+' |')
    out += ['', '## Adaptation, robustness, and ablation','',
        f"After abrupt drift, coordinated search had a mean adaptation lag of {report['adaptation']['coordinated']['mean_adaptation_lag_windows']} windows under the defined two-consecutive-low-regret rule; learned surrogate: {report['adaptation']['learned']['mean_adaptation_lag_windows']}; static policy was censored in {report['adaptation']['static']['censored_fraction']:.0%} of trajectories. These are simulator-state regret diagnostics.",'',
        f"The coordinated policy's action changed in {report['robustness'][0]['action_change_fraction_vs_clean']:.1%} of held-out windows at zero added perturbation (differences from clean are therefore zero by construction) and {report['robustness'][-1]['action_change_fraction_vs_clean']:.1%} at noise-estimate perturbation σ={report['robustness'][-1]['observation_noise_sigma']}. The no-calibration ablation differed from full coordinated search by {f(report['ablations']['no_calibration_actions']['difference_vs_coordinated'])} objective units; the controller selected no calibration in most states under the current cost weights.",'',
        '## Protocol and limitations','',
        f"The study ran on {meta['system']['platform']} with {meta['system']['logical_cpus']} logical CPUs; peak process RSS was {meta['system']['memory_peak_rss_bytes']/1048576:.1f} MiB and wall time was {meta['system']['wall_runtime_seconds_before_report_write']:.2f} s. Ridge fit and validation selection took {meta['learned_policy']['training_and_validation_fit_seconds']:.4f} s for {meta['learned_policy']['model_parameter_count']} parameters ({meta['learned_policy']['model_parameter_bytes']} bytes). Decoder timing includes matching construction plus batch decoding, amortized per shot.",'',
        f"The study used {cfg['train_trajectories']} synthetic training states, {cfg['validation_trajectories']} validation states, and {cfg['test_trajectories_per_scenario']} independent test trajectories for each of {len(cfg['scenarios'])} scenarios ({cfg['windows_per_trajectory']} windows/trajectory; {cfg['shots_per_window']} QEC samples/policy-window). Unseen high noise was held out above the training range. Uncertainty resampled whole trajectories with 2,000 bootstrap replicates.",'',
        'The learned action-value model is ordinary ridge regression trained and validated on synthetic states. QEC is a single-shot repetition code with independent X noise and perfect syndrome measurements. Calibration is an additive synthetic drift model. Circuit optimization is limited to exact cancellations in a two-qubit gate list. The circuit-risk estimate assumes depth-scaled exposure rather than simulating each circuit gate. The monitor standard error treats adjacent syndrome checks as independent, although they share qubits. Scenario intervals have only 12 independent trajectories each and are exploratory. See [`limitations.md`](limitations.md) and [`methodology.md`](methodology.md) for the full scope.','',
        '## Reproduction','',
        '```sh','../Project1/.venv/bin/python main.py run','../Project1/.venv/bin/python visualization/plots.py','../Project1/.venv/bin/python dashboard/build_data.py','../Project1/.venv/bin/python -m unittest discover -s tests -v','```','']
    (ROOT/'documentation'/'research_report.md').write_text('\n'.join(out),encoding='utf-8')
    print('Updated documentation/research_report.md')
if __name__=='__main__':main()
