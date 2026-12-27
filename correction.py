"""Small residual corrections on top of grouped out-of-fold predictions."""

import numpy as np
from blocks import scale
from context import task_graph
from network import sparse
from scipy.optimize import minimize
from scipy.special import expit


def offsets(d, models, seed=402):
    f = d.split(seed)
    t = d.tasks
    parts = {}
    graphs = task_graph(d)
    for k in range(6):
        tr = np.flatnonzero((f != k) & (f != 0))
        va = np.flatnonzero(f == k)
        base = (np.bincount(t[tr], weights=d.y[tr]) + 1) / (np.bincount(t[tr]) + 2)
        for name, H in graphs.items():
            w = H[va][:, tr].tocoo()
            i, j = w.row, w.col
            same = t[va[i]] == t[tr[j]]
            for a, mask in zip(("", "_match"), (np.ones(len(i), bool), same)):
                mat = sparse(i[mask], j[mask], w.shape, 1 / d.mult[tr[j[mask]]])
                ct = np.asarray(mat.sum(1)).ravel()
                values = np.column_stack([d.y[tr] - base[t[tr]], d.y[tr] - expit(models[k, tr])])
                result = mat @ values / np.sqrt(1 + 0.22 * np.maximum(0, ct[:, None] - 1))
                parts.setdefault(name + a, np.zeros((d.N, 2)))[va] = result
    return parts


def groups(d, x):
    # Center on each combination of feature schema and task.
    z = x.copy()
    for c in range(8):
        ok = (2 * d.tasks + d.tp) == c
        z[ok] -= x[ok].mean(0)
    return z


def context_view(d, a):
    c = scale(groups(d, a["cat"]))
    r = scale(groups(d, a["ridge"]))
    return -0.049 * r[:, 3] - 0.021 * c[:, 1] - 0.015 * c[:, 0] + 0.019 * r[:, 2]


def calibration(d, a, logits, mode="rank", seed=402, reg=250):
    t = d.tasks
    f = d.split(seed)
    out = np.zeros(d.N)
    ctx = scale(groups(d, a["ctx"]), clip=3)
    r = scale(groups(d, a["ridge"]))
    c = scale(groups(d, a["cat"]))
    idt = np.eye(4)[t]
    m = 2 * d.tp[:, None] - 1.0
    for k in range(6):
        tr = np.flatnonzero((f != k) & (f != 0))
        va = np.flatnonzero(f == k)
        s = logits[k].astype(float)
        # Means and priors must be computed without any label from the holdout.
        bias = np.bincount(t[tr], weights=s[tr]) / np.bincount(t[tr])
        dev = np.clip((s - bias[t])[:, None], -3, 3)
        X = np.column_stack(
            [
                idt * 0.7,
                m * 0.55,
                idt * m * 0.48,
                dev * 0.55,
                dev * idt * 0.45,
                dev * m * 0.3,
                ctx * 0.23,
                r * 0.25,
                c * 0.26,
                r * (t == 3)[:, None] * 0.18,
                (d.mult > 1) * 1.5,
            ]
        )
        if mode == "rank":
            rng = np.random.default_rng(763 + k)
            pos = tr[d.y[tr] == 1]
            neg = tr[d.y[tr] == 0]
            i = np.repeat(pos, 64)
            j = rng.choice(neg, len(i))
            h = X[j] - X[i]
            offset = s[j] - s[i]
            factor = len(pos) / len(i) * 3

            def objective(w):
                q = offset + h @ w
                return factor * np.logaddexp(q, 0).sum() + 0.5 * reg * (w @ w), factor * (
                    h.T @ expit(q)
                ) + reg * w
        else:

            def objective(w):
                q = s[tr] + X[tr] @ w
                return (np.logaddexp(q, 0) - d.y[tr] * q).sum() + 0.5 * reg * (w @ w), X[tr].T @ (
                    expit(q) - d.y[tr]
                ) + reg * w

        sol = minimize(objective, np.zeros(X.shape[1]), method="L-BFGS-B", jac=True)
        out[va] = np.clip(X[va] @ sol.x, -0.7, 0.7)
    return out
