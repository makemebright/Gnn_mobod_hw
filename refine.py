"""Cross-fitted logistic residual model, with shrinkage for rare combinations."""

import numpy as np
from blocks import scale
from scipy.optimize import minimize
from scipy.special import expit


def residual_model(d, X, logits, seed=402, reg=2200, task=0.0, typ=0.0, steps=20):
    X = np.ascontiguousarray(X, dtype="f")
    em = np.ones((d.N, 1), "f")
    if task:
        em = np.column_stack([em, task * np.eye(4, dtype="f")[d.tasks]])
    if typ:
        em = np.column_stack([em, typ * (2 * d.tp - 1)]).astype("f")
    out = np.zeros(d.N)
    fold = d.split(seed)
    for k in range(6):
        tr = np.flatnonzero((fold != 0) & (fold != k))
        va = np.flatnonzero(fold == k)
        x = X[tr]
        b = logits[k, tr].astype("f")
        y = d.y[tr]
        e = em[tr]

        def objective(w):
            v = w.astype("f").reshape(-1, e.shape[1])
            s = b + np.sum((x @ v) * e, axis=1)
            loss = (np.logaddexp(s, 0) - s * y).sum(dtype=np.float64) + 0.5 * reg * (w @ w)
            grad = (x.T @ ((expit(s) - y)[:, None] * e)).ravel() + reg * w
            return loss, grad

        sol = minimize(
            objective,
            np.zeros(x.shape[1] * em.shape[1]),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": steps, "ftol": 1.0e-8},
        )
        out[va] = np.sum((X[va] @ sol.x.reshape(-1, em.shape[1])) * em[va], axis=1)
    return out


def matrix(d, pieces):
    return np.column_stack([scale(u, clip=3, keep=False) * w for u, w in pieces])[d.rows]
