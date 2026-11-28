"""Bundle the latest recorded Project 3 reports for the offline dashboard."""
from __future__ import annotations
import csv,json
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def main():
    report=json.loads((ROOT/'results'/'policy_comparison_report.json').read_text())
    windows=list(csv.DictReader((ROOT/'results'/'policy_windows.csv').open(encoding='utf-8')))
    scenarios=list(report['summary']['by_scenario'])
    policies=list(report['summary']['overall'])
    sudden=defaultdict(list); actions=defaultdict(lambda:defaultdict(int))
    for r in windows:
        if r['scenario']=='sudden': sudden[(r['policy'],int(r['window']))].append(r)
        actions[r['policy']][r['distance']]+=1
    series=[]
    for p in policies:
        for w in range(max(int(r['window']) for r in windows)+1):
            rows=sudden.get((p,w),[])
            if rows:
                series.append({'policy':p,'window':w,
                    'logical_error_rate':sum(float(r['logical_error_rate']) for r in rows)/len(rows),
                    'circuit_failure_rate':sum(float(r['circuit_failure_rate_estimate']) for r in rows)/len(rows),
                    'objective_score':sum(float(r['objective_score']) for r in rows)/len(rows)})
    d={
        'title':'Project 3 · Coordinated Quantum-System Optimization',
        'metadata':report['metadata'],'overall':report['summary']['overall'],
        'by_scenario':report['summary']['by_scenario'],
        'paired':report['summary']['paired_objective_difference_coordinated_minus_independent'],
        'adaptation':report['adaptation'],'robustness':report['robustness'],
        'ablations':report['ablations'],'sudden_series':series,
        'action_distance_counts':actions,'scenarios':scenarios,'policies':policies,
        'policy_labels':{'static':'Static','independent':'Independent','rule_based':'Rule-based','coordinated':'Coordinated','learned':'Learned surrogate'},
    }
    out=ROOT/'dashboard'/'data.js'
    out.write_text('window.QSYS_DATA = '+json.dumps(d,separators=(',',':'))+';\n',encoding='utf-8')
    print(f"Bundled results for {len(policies)} policies and {len(windows)} policy-window rows into {out}")

if __name__=='__main__':main()
