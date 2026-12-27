"""Estimate which numeric directions recur across distinct incoming neighbors."""

import numpy as np
from blocks import scale
from network import sparse
from scipy.linalg import eigh, solve


def consensus(d, x, a, n=48):
    i, j = d.z["i"], d.z["j"]
    # Each incoming edge carries information about the sender and its other neighbors.
    z = np.column_stack([scale(x), scale(a)])
    A = sparse(i, j, (d.m, len(z)))
    degree = np.asarray(A.sum(1))
    u = A @ z
    # Sum over ordered pairs of distinct messages in a row of A.
    mult = np.asarray(A.sum(0)).ravel()
    cov = (z.T @ (z * mult[:, None])).astype("d")
    cross = (u.T @ u).astype("d") - cov
    cov /= len(i)
    cross /= np.sum(degree * (degree - 1))
    values, axes = eigh(cross, cov + np.eye(len(cov)) * 0.16)
    print("Consensus eigenvalues", values[-6:], flush=True)
    view = z @ axes[:, -n:][:, ::-1].astype("f")
    mu = A @ view / degree
    sd = np.sqrt(np.maximum(A @ (view * view) / degree - mu**2, 0))
    residual = np.zeros_like(mu)
    for t in (0, 1):
        ids = np.flatnonzero(d.node_type == t)
        ok = np.isfinite(x[ids[0]]) & (np.arange(x.shape[1]) > 0)
        own = scale(x[ids][:, ok])
        target = mu[ids]
        offset = target.mean(0)
        M = own.T @ own + np.eye(own.shape[1]) * 200
        w = solve(M, own.T @ (target - offset), assume_a="pos")
        residual[ids] = target - (own @ w + offset)
    # Standardize the mismatch by the variation among different senders.
    return np.abs(residual / (0.5 + sd)) * (degree / (degree + 5))
