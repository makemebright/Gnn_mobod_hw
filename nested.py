"""Out-of-fold logits available to a second level without target overlap."""

from itertools import combinations

import numpy as np
from models import fit_weights
from scipy.special import expit, logit


def nested(d, x, seed=402, reg=250):
    f = d.split(seed)
    t = d.tasks
    em = np.column_stack([np.ones(d.N), 0.45 * np.eye(4)[t]]).astype("f")
    # Row k excludes outer fold k. Each training score also excludes its own fold.
    out = np.full((6, d.N), np.nan)
    test = []
    for k, j in list(combinations(range(6), 2)):
        tr = np.flatnonzero((f != k) & (f != j) & (f != 0))
        pos = np.bincount(t[tr], weights=d.y[tr])
        b = np.log((pos + 1) / (np.bincount(t[tr]) - pos + 1))[t].astype("f")
        w = fit_weights(x[tr], d.y[tr], em[tr], b[tr], reg, steps=32)
        s = ((x @ w) * em).sum(1) + b
        out[k, f == j] = s[f == j]
        out[j, f == k] = s[f == k]
        if k == 0:
            out[j, f == j] = s[f == j]
            test.append(expit(s[f == 0]))
    out[0, f == 0] = logit(np.mean(test, axis=0))
    assert np.isfinite(out).all()
    return out
