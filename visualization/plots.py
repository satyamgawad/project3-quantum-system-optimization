"""Create publication-style exploratory figures from recorded run summaries."""
from __future__ import annotations
import argparse,json,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

COLORS={'static':'#93a49b','independent':'#5b8c73','rule_based':'#d9a54a','coordinated':'#254d3a','learned':'#7199c2'}
LABELS={'static':'Static','independent':'Independent','rule_based':'Rule-based','coordinated':'Coordinated','learned':'Learned surrogate'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    root=Path(__file__).resolve().parents[1]
    parser.add_argument('--report',type=Path,default=root/'results'/'policy_comparison_report.json')
    parser.add_argument('--windows',type=Path,default=root/'results'/'policy_windows.csv')
    parser.add_argument('--output',type=Path,default=root/'visualization'/'figures')
    args=parser.parse_args(); report=json.loads(args.report.read_text()); args.output.mkdir(parents=True,exist_ok=True)
    overall=report['summary']['overall']; policies=list(overall)
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,
                         'axes.labelcolor':'#56645c','xtick.color':'#56645c','ytick.color':'#56645c',
                         'text.color':'#1e2b25','figure.facecolor':'#f4f6f2','axes.facecolor':'#f4f6f2'})
    fig,axs=plt.subplots(1,2,figsize=(12,5),gridspec_kw={'width_ratios':[1.2,1]})
    y=np.arange(len(policies)); vals=[overall[p]['objective_score']['mean'] for p in policies]
    lows=[v-overall[p]['objective_score']['ci95'][0] for p,v in zip(policies,vals)]
    highs=[overall[p]['objective_score']['ci95'][1]-v for p,v in zip(policies,vals)]
    axs[0].barh(y,vals,color=[COLORS[p] for p in policies],height=.58)
    axs[0].errorbar(vals,y,xerr=np.array([lows,highs]),fmt='none',ecolor='#34443a',capsize=3,lw=1)
    axs[0].set_yticks(y,[LABELS[p] for p in policies]);axs[0].invert_yaxis();axs[0].set_xlabel('Weighted objective (lower is better)')
    axs[0].set_title('Joint objective with trajectory-bootstrap 95% intervals',loc='left',fontsize=11,pad=14)
    risk=[overall[p]['circuit_failure_rate_estimate']['mean'] for p in policies]
    axs[1].barh(y,risk,color=[COLORS[p] for p in policies],height=.58)
    axs[1].set_yticks(y,[LABELS[p] for p in policies]);axs[1].invert_yaxis();axs[1].set_xlabel('Estimated circuit failure rate (lower is better)')
    axs[1].xaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=2))
    axs[1].set_title('Reliability view',loc='left',fontsize=11,pad=14)
    fig.suptitle('Project 3 · Held-out policy comparison',x=.05,ha='left',fontsize=16,fontweight='bold')
    fig.tight_layout(rect=[0,0,1,.92]);fig.savefig(args.output/'policy_comparison.png',dpi=180,bbox_inches='tight');plt.close(fig)
    scenarios=report['summary']['by_scenario'];names=list(scenarios)
    fig,ax=plt.subplots(figsize=(11,5));width=.15; offsets=np.linspace(-2,2,len(policies))*width
    for offset,policy in zip(offsets,policies):
        means=[scenarios[s][policy]['objective_score']['mean'] for s in names]
        lows=[m-scenarios[s][policy]['objective_score']['ci95'][0] for s,m in zip(names,means)]
        highs=[scenarios[s][policy]['objective_score']['ci95'][1]-m for s,m in zip(names,means)]
        ax.bar(np.arange(len(names))+offset,means,width=width,yerr=np.array([lows,highs]),
               error_kw={'elinewidth':.7,'capsize':2},color=COLORS[policy],label=LABELS[policy])
    ax.set_xticks(np.arange(len(names)),[n.title() for n in names]);ax.set_ylabel('Mean weighted objective');ax.set_title('Policy objective by held-out scenario',loc='left',fontsize=13,fontweight='bold')
    ax.legend(ncol=3,frameon=False,fontsize=9);fig.tight_layout();fig.savefig(args.output/'scenario_comparison.png',dpi=180,bbox_inches='tight');plt.close(fig)
    rows=list(csv.DictReader(args.windows.open()))
    sudden=[r for r in rows if r['scenario']=='sudden']
    fig,axs=plt.subplots(2,1,figsize=(10,7),sharex=True)
    for p in policies:
        selected=[r for r in sudden if r['policy']==p]
        by={}
        for r in selected:
            by.setdefault(int(r['window']),[]).append(float(r['logical_error_rate']))
        xs=sorted(by);ys=[np.mean(by[x]) for x in xs]
        axs[0].plot(xs,ys,marker='o',ms=3,lw=1.8,label=LABELS[p],color=COLORS[p])
    axs[0].axvline(4,color='#89958c',ls='--',lw=1);axs[0].set_ylabel('Logical block error rate');axs[0].set_title('Sudden-change test trajectories',loc='left',fontsize=13,fontweight='bold');axs[0].legend(ncol=3,frameon=False,fontsize=9)
    obs=list(csv.DictReader((root/'datasets'/'processed'/'system_observations.csv').open()))
    obs=[r for r in obs if r['scenario']=='sudden'];by={}
    for r in obs:by.setdefault(int(r['window']),[]).append(float(r['noise_estimate']))
    xs=sorted(by);axs[1].plot(xs,[np.mean(by[x]) for x in xs],color='#b57d32',marker='o',lw=2)
    axs[1].axvline(4,color='#89958c',ls='--',lw=1);axs[1].set_ylabel('Estimated X-error rate');axs[1].set_xlabel('Acquisition window');axs[1].set_xticks(range(8));fig.tight_layout();fig.savefig(args.output/'sudden_response.png',dpi=180,bbox_inches='tight');plt.close(fig)
    print(f"Wrote figures to {args.output}")

if __name__=='__main__':main()
