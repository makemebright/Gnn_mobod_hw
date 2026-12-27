"""Nonlinear, local calibration using feature neighbors in the training partition."""

import numpy as np
from blocks import scale
from models import shrink
from scipy.special import expit
from sklearn.preprocessing import normalize


def find_matches(d, b):
    # Compare one-hop features only. A different task of the query node cannot be a match.
    x = scale(shrink(b["flatm"], b["degree"]), clip=3)
    return similar(d, x)


def similar(d, vec, chunksize=512, size=160):
    vec = normalize(np.ascontiguousarray(vec, dtype="f"))
    rows = d.rows
    tr = vec[rows[: d.n]]
    result = np.empty((d.m, size), np.int32)
    weights = np.empty((d.m, size), "f")
    for s in range(0, d.m, chunksize):
        sim = vec[s : s + chunksize] @ tr.T
        sim[np.arange(s, s + len(sim))[:, None] == rows[None, : d.n]] = -100
        sel = np.argpartition(sim, -size, axis=1)[:, -size:]
        a = np.take_along_axis(sim, sel, axis=1)
        order = np.argsort(-a, axis=1)
        result[s : s + len(sim)] = np.take_along_axis(sel, order, axis=1)
        weights[s : s + len(sim)] = np.take_along_axis(a, order, axis=1)
    return result, weights


def local_adjustment(d, near, logits, seed=402):
    f = d.split(seed)
    j = near[0][d.rows]
    sim = near[1][d.rows]
    out = np.zeros(d.N)
    for k in range(6):
        va = np.flatnonzero(f == k)
        tr = np.flatnonzero((f != k) & (f != 0))
        v = j[va]
        active = (f[v] != k) & (f[v] != 0)
        # Entire families of predictions for the validation group are excluded.
        err = np.zeros(d.n)
        p = expit(logits[k, tr])
        err[tr] = (d.y[tr] - p) * (0.20 + 0.80 * 0.32 / np.sqrt(0.015 + p * (1 - p)))
        w = np.exp(15 * (sim[va] - sim[va, :1])) * active / d.mult[v]
        same = d.tasks[va, None] == d.tasks[v]

        def message(weights):
            return ((weights * err[v]).sum(1)) / (2 + weights.sum(1))

        out[va] = 2.0 * message(w) + 1.25 * message(w * same)
    return out
