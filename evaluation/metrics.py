"""Cluster-bootstrap summaries for trajectory-level repeated measures."""
from __future__ import annotations
from collections import defaultdict
import numpy as np


def cluster_bootstrap_mean(rows, key: str, *, seed=20261115, replicates=2000):
    groups = defaultdict(list)
    for row in rows:
        groups[row["trajectory_id"]].append(float(row[key]))
    names = sorted(groups)
    if not names:
        return {"clusters":0,"mean":None,"ci95":[None,None],"replicates":replicates}
    means = np.asarray([np.mean(groups[name]) for name in names])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0,len(names),size=(replicates,len(names)))
    boot = means[draws].mean(axis=1)
    low, high = np.quantile(boot,[0.025,0.975])
    return {"clusters":len(names),"mean":float(means.mean()),
            "ci95":[float(low),float(high)],"replicates":replicates}


def paired_cluster_bootstrap_difference(rows_a, rows_b, key: str, *, seed=20261116, replicates=2000):
    left=defaultdict(list); right=defaultdict(list)
    for row in rows_a: left[row['trajectory_id']].append(float(row[key]))
    for row in rows_b: right[row['trajectory_id']].append(float(row[key]))
    names=sorted(set(left)&set(right))
    if not names:
        return {"contrast":"A minus B","clusters":0,"mean":None,"ci95":[None,None]}
    diffs=np.asarray([np.mean(left[n])-np.mean(right[n]) for n in names])
    rng=np.random.default_rng(seed); idx=rng.integers(0,len(names),size=(replicates,len(names)))
    boot=diffs[idx].mean(axis=1); low,high=np.quantile(boot,[.025,.975])
    return {"contrast":"A minus B (negative favors A for loss metrics)",
            "clusters":len(names),"mean":float(diffs.mean()),
            "ci95":[float(low),float(high)],"replicates":replicates}
