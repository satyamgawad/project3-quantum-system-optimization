"""Uncertainty-aware wrapper around Project 2's syndrome-rate estimator."""
from __future__ import annotations
import numpy as np


def estimate_x_error_rate(syndromes, syndrome_rate_to_probability):
    values=np.asarray(syndromes)
    if values.ndim!=2 or values.shape[0]==0 or values.shape[1]==0:
        raise ValueError('syndromes must be a nonempty shots-by-checks matrix')
    if not np.all((values==0)|(values==1)):
        raise ValueError('syndromes must contain only binary values')
    q=float(np.mean(values))
    p=float(syndrome_rate_to_probability(q))
    n=values.size
    q_se=float(np.sqrt(max(q*(1-q),1e-12)/n))
    derivative=max(float(np.sqrt(max(1e-8,1-2*min(q,.5)))),.1)
    return {"syndrome_rate":q,"noise_estimate":p,
            "noise_standard_error":q_se/derivative,
            "sampled_check_bits":int(n),
            "assumptions":"independent X errors, perfect syndrome measurements; delta-method uncertainty"}
