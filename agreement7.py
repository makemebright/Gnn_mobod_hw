"""Compare each neighborhood with its leave-one-out expectation."""

import numpy as np
from network import sparse
from blocks import scale
from scipy.linalg import eigh, solve


def agreement(d, x, a, n=48):
    i, j = d.z["i"], d.z["j"]
    A = sparse(i, j, (d.m, len(x)))
    count = np.asarray(A.sum(1))
    z = np.column_stack([scale(x), scale(a)])
    u = A @ z
    mult = np.asarray(A.sum(0)).ravel()
    cov = (z.T @ (z * mult[:, None])).astype("d")
    cross = (u.T @ u).astype("d") - cov
    cov /= len(i)
    cross /= np.sum(count * (count - 1))
    _, axis = eigh(cross, cov + np.eye(len(cov)) * 0.16)
    msg = z @ axis[:, -n:][:, ::-1].astype("f")
    mu = A @ msg / count
    ss = (A @ (msg**2) - mu**2 * count).clip(0)
    err = np.zeros_like(mu)
    var = np.zeros_like(mu)
    for t in (0, 1):
        ids = np.flatnonzero(d.node_type == t)
        ok = np.isfinite(x[ids[0]]) & (np.arange(x.shape[1]) > 0)
        own = np.column_stack([np.ones(len(ids)), scale(x[ids][:, ok])])
        target = mu[ids]
        penalty = np.eye(own.shape[1]) * 200
        penalty[0, 0] = 0
        h = solve(own.T @ own + penalty, own.T, assume_a="pos")
        diag = np.einsum("ij,ji->i", own, h)
        err[ids] = (target - own @ (h @ target)) / (1 - diag[:, None])
        v0 = ss[ids].sum(0) / (count[ids] - 1).sum()
        var[ids] = (ss[ids] + 5 * v0) / (count[ids] + 4)
    return dict(
        mu=mu,
        err=err,
        dev=np.sqrt(ss / count),
        anomaly=err**2 / (var + 0.20),
        smooth=mu * count / (count + 5),
    )
