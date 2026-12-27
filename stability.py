"""Resample groups of connected vertices, preserving ties and repeated tasks."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def compare(frame, group, labels, repeats=3000):
    idx = pd.factorize(group)[0]
    n = idx.max() + 1
    y = frame.y.to_numpy()
    scores = [frame[k].to_numpy() for k in labels]
    ids = [np.unique(s, return_inverse=True)[1].ravel() for s in scores]

    def weighted_auc(ix, w):
        yes = np.bincount(ix, weights=w * y)
        no = np.bincount(ix, weights=w * (1 - y))
        return yes.dot(np.cumsum(no) - 0.5 * no) / (yes.sum() * no.sum())

    rng = np.random.default_rng(85513)
    delta = roc_auc_score(y, scores[1]) - roc_auc_score(y, scores[0])
    draws = np.empty(repeats)
    for k in range(repeats):
        count = np.bincount(rng.integers(0, n, n), minlength=n)[idx]
        draws[k] = weighted_auc(ids[1], count) - weighted_auc(ids[0], count)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return dict(groups=n, delta=delta, lower=lo, upper=hi, repeats=repeats)
