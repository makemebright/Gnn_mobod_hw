"""Project a target-only classifier onto senders from the same feature space."""

import numpy as np
from blocks import scale
from models import fit_weights
from network import sparse
from scipy.special import logit


def neighbor_scores(d, x, seed=402):
    own = x[: d.m]
    mu, sd = np.nanmean(own, axis=0), np.nanstd(own, axis=0)
    X = np.nan_to_num((x - mu) / np.maximum(sd, 1e-4)).clip(-3, 3)
    i, j = d.z["i"], d.z["j"]
    A = sparse(i, j, (d.m, len(X)), np.exp(-2 * d.z["pos"]))
    deg = np.asarray(A.sum(1))
    t = d.tasks
    em = np.column_stack([np.ones(d.N), 0.35 * np.eye(4)[t]]).astype("f")
    f = d.split(seed)
    out = np.zeros(d.N)
    for k in range(6):
        tr = np.flatnonzero((f != k) & (f != 0))
        va = np.flatnonzero(f == k)
        prior = logit((np.bincount(t[tr], weights=d.y[tr]) + 1) / (np.bincount(t[tr]) + 2)).astype(
            "f"
        )
        w = fit_weights(X[d.rows[tr]], d.y[tr], em[tr], prior[t[tr]], reg=165)
        zlog = X @ w
        zlog = zlog[:, 0:1] + 0.35 * zlog[:, 1:]
        values = scale(A @ zlog / deg)
        out[va] = values[d.rows[va], t[va]]
    return out
