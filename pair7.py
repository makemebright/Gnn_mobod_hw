"""Cross-fitted pair calibration conditional on a common fitted model."""

import numpy as np
from scipy.special import logit, expit
from scipy.optimize import minimize
from sklearn.model_selection import KFold
from correction import groups
from blocks import scale


def pair_features(d, a, lr, tied, base, score, f):
    t = d.tasks
    T = np.eye(4)[t]
    R = 2 * d.tp[:, None] - 1
    s = logit(score)
    z = np.zeros_like(s)
    for k in range(6):
        rows = f == k
        z[rows] = s[rows] - T[rows] @ ((T[rows].T @ s[rows]) / T[rows].sum(0).clip(1))
    z = z.clip(-3, 3)[:, None]
    p = logit(lr["flat"])
    dist = np.column_stack(
        [logit(u) - p for u in (tied, base, lr["rank"], lr["self"], lr["sender"], lr["weak"])]
    )
    for k in range(6):
        dist[f == k] = scale(dist[f == k])
    r = scale(groups(d, a["ridge"]))
    c = scale(groups(d, a["cat"]))
    return np.column_stack(
        [
            T,
            0.7 * R,
            0.6 * T * R,
            0.45 * z * T,
            0.35 * z * R,
            0.3 * z,
            0.22 * r,
            0.15 * c,
            0.23 * dist,
            0.17 * dist * R,
            0.75 * (d.mult > 1),
        ]
    )


def pair_fit(X, s, y, idx, reg=100, width=None):
    # All positive-negative pairs or a window around the initial logit.
    pos = idx[y[idx] == 1]
    neg = idx[y[idx] == 0]
    neg = neg[np.argsort(s[neg])]
    if width:
        low = np.searchsorted(s[neg], s[pos] - width, side="right")
        high = np.searchsorted(s[neg], s[pos] + width, side="left")
        count = high - low
        a = np.repeat(pos, count)
        b = neg[np.repeat(low - np.cumsum(count) + count, count) + np.arange(count.sum())]
    else:
        a = np.repeat(pos, len(neg))
        b = np.tile(neg, len(pos))
    # Limit computational cost for dense groups, preserving class balance in expectation.
    if len(a) > 24000:
        take = np.random.default_rng(692).choice(len(a), 24000, replace=False)
        a, b = a[take], b[take]
    if len(a) == 0:
        return np.zeros(X.shape[1])
    factor = 3 * len(pos) / len(a)

    def fg(w):
        p = s + X @ w
        z = p[b] - p[a]
        err = expit(z) * factor
        grad = np.bincount(b, err, minlength=len(s)) - np.bincount(a, err, minlength=len(s))
        return np.logaddexp(z, 0).sum() * factor + reg * 0.5 * (w @ w), X.T @ grad + reg * w

    return minimize(
        fg, np.zeros(X.shape[1]), method="L-BFGS-B", jac=True, options={"maxiter": 10}
    ).x


def grouped_pair(d, a, lr, tied, base, score, seed=402, reg=90, width=None, repeats=4):
    # OOF of the outer group is fixed. Train each calibrator only on other
    # vertices from the same group. The coefficient mean is applied to test.
    f = d.split(seed)
    X = pair_features(d, a, lr, tied, base, score, f)
    pred = np.zeros(d.N)
    s = logit(score)
    test = f == 0
    for k in range(1, 6):
        group = np.flatnonzero(f == k)
        nodes, loc = np.unique(getattr(d, "calibration_groups", d.rows)[group], return_inverse=True)
        for rep in range(repeats):
            cv = KFold(5, shuffle=True, random_state=880 + 37 * rep + k)
            for _, va in cv.split(nodes):
                flag = np.isin(loc, va)
                tr = group[~flag]
                va = group[flag]
                w = pair_fit(X, s, d.y, tr, reg, width)
                pred[va] += X[va] @ w / repeats
                pred[test] += X[test] @ w / (25 * repeats)
    return pred.clip(-0.5, 0.5)
