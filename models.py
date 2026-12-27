"""Shared and task-specific penalized logistic regression on graph views."""

import numpy as np
from blocks import scale
from scipy.optimize import minimize
from scipy.special import expit, ndtri
from scipy.stats import rankdata


def fit_weights(x, y, T, b, reg, steps=40):
    def fg(w):
        v = w.astype("f").reshape(-1, T.shape[1])
        s = ((x @ v) * T).sum(1) + b
        diff = expit(s) - y
        loss = np.sum(np.logaddexp(0, s) - s * y, dtype=np.float64) + 0.5 * reg * (w @ w)
        grad = (x.T @ (T * diff[:, None])).ravel() + reg * w
        return loss, grad

    sol = minimize(
        fg,
        np.zeros(x.shape[1] * T.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": steps, "ftol": 3e-7},
    )
    return sol.x.astype("f").reshape(-1, T.shape[1])


def ranknormal(x):
    p = rankdata(x, axis=0, nan_policy="omit")
    p = (p - 0.5) / np.maximum(1, np.isfinite(x).sum(0))
    return ndtri(p).astype("f")


def shrink(x, count, k=6):
    return (x - np.nanmean(x, axis=0)) * (count / (count + k))


def design(d, b, view="flat", rank=False, eb=False, extra=None):
    vals = [
        (b["x"], 1),
        (np.abs(b["x"] - np.nanmedian(b["x"], axis=0)), 0.4),
        (np.log1p(b["degree"]), 1),
        (b["degree2"], 0.43),
        (b["rstd"], 0.22),
        (b["ee"], 0.4),
        (b["ve"], 0.25),
        (b["sz"], 0.12),
    ]
    if view != "self":
        vals.append((b[view + "e"], 0.4))
        for tag, w in [("m", 0.35), ("z", 0.25)]:
            count = b["c" + tag] if eb else b["degree"]
            x = b[view + tag]
            vals.append((shrink(x, count), w))
    else:
        vals = vals[:3]
    if extra:
        vals.extend(extra)
    X = np.column_stack([scale(ranknormal(x) if rank else x, keep=False) * w for x, w in vals])
    return np.ascontiguousarray(np.column_stack([X[d.rows], np.ones(d.N, "f") * 3]))


def fit(d, x, seed=402, reg=210, task=0.5, type_weight=0.0, six=0.0, steps=40):
    t = d.tasks
    em = np.column_stack([np.ones(d.N), task * np.eye(4)[t]])
    if type_weight:
        em = np.column_stack([em, (2 * d.tp - 1) * type_weight])
    if six:
        em = np.column_stack([em, (t == 3) * six])
    em = em.astype("f")
    out = np.zeros(d.N)
    folds = d.split(seed)
    for k in range(1, 6):
        tr, va = np.flatnonzero((folds != k) & (folds != 0)), np.flatnonzero(folds == k)
        pos = np.bincount(t[tr], weights=d.y[tr])
        b = np.log((pos + 1) / (np.bincount(t[tr]) - pos + 1))[t].astype("f")
        w = fit_weights(x[tr], d.y[tr], em[tr], b[tr], reg, steps)
        p = expit(((x @ w) * em).sum(1) + b)
        out[va] = p[va]
        out[d.n :] += p[d.n :] / 5
    return np.clip(out, 0.0001, 0.9999)
