"""Refine two-hop overlaps using the intermediates and the shared source."""

import numpy as np
import pyarrow.parquet as pq
from blocks import scale
from context import relations
from network import clean, matrix, sparse
from scipy.special import expit


def path_features(d, b):
    z = d.z
    u, v, i, j, degree = z["u"], z["v"], z["i"], z["j"], z["degree"]
    size = len(z["order"])
    active = len(degree)
    node_type = matrix(
        pq.ParquetFile(d.data / "df_nodes.parquet"), ["node_feature_1"], "i"
    ).ravel()[z["order"]]
    A = sparse(i, j, (d.m, active))
    ok = u != v
    B = sparse(v[ok], u[ok], (active, size))
    paths = clean(A @ B)
    shared = np.flatnonzero(np.bincount(paths.indices, minlength=size) > 1)
    count = paths[:, shared].tocsr()
    G = count.copy()
    G.data.fill(1)
    # P holds the average log-degree of intermediates for a particular path endpoint.
    M = sparse(i, j, A.shape, np.log1p(degree[j]))
    P = clean(M @ B)[:, shared].multiply(count.power(-1)).tocsr()
    row = d.rows
    H = relations(d)["far1"][row][:, row].tocsr()
    a, c = H.nonzero()

    def pair(U, V):
        W = (U @ V.T).tocsr()
        return np.asarray(W[row[a], row[c]]).ravel()

    depth = pair(P, P)
    kind = pair(G.multiply(node_type[shared]), G)
    X = scale(b["flatm"])
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1.0e-5)
    sim = np.einsum("ij,ij->i", X[row[a]], X[row[c]])
    weight = (
        0.50 * scale(depth)
        - 0.30 * scale(kind)
        - 0.35 * scale(sim)
        - 0.25 * scale(d.tp[c])
        + 0.18 * scale(d.tp[a] == d.tp[c])
    )
    return a, c, weight


def path_adjustment(d, features, logits, seed=402):
    a, c, weight = features
    f = d.split(seed)
    err = np.zeros(len(a))
    w = np.zeros(len(a))
    for k in range(6):
        ok = (f[a] == k) & (f[c] != k) & (f[c] != 0)
        tr = c[ok]
        err[ok] = (d.y[tr] - expit(logits[k, tr])) / d.mult[tr]
        w[ok] = 1 / d.mult[tr]
    cnt = np.bincount(a, weights=w, minlength=d.N)
    return (
        0.055
        * np.bincount(a, weights=err * weight, minlength=d.N)
        / np.sqrt(1 + 0.22 * np.maximum(0, cnt - 1))
    )
