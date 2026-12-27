"""Model rank at the second step of an incoming path, fit an independent CCA."""

import numpy as np
import pyarrow.parquet as pq
from network import matrix, sparse
from blocks import divide, edge_info
from scipy.linalg import eigh


def extra_graph(d, x):
    z = d.z
    u, v, i, j, degree, order = (z[k] for k in ["u", "v", "i", "j", "degree", "order"])
    nodes = pq.ParquetFile(d.data / "df_nodes.parquet")
    names = [k for k in nodes.schema_arrow.names if k.startswith("node_feature_")]
    edge = pq.ParquetFile(d.data / "df_edges.parquet")
    rank = np.unique(matrix(edge, ["edge_feature_7"]).ravel(), return_inverse=True)[1].ravel() + 1
    pos = (rank - 0.5) / degree[v]
    # Sample cross-schema edges across the full graph, including unreachable senders.
    tp = matrix(nodes, names[:1], "i").ravel()[order]
    pairs = np.flatnonzero(tp[u] != tp[v])
    ix = np.random.default_rng(5503).choice(pairs, 380000, replace=False)
    left = np.where(tp[u[ix]] == 0, u[ix], v[ix])
    right = np.where(tp[u[ix]] == 0, v[ix], u[ix])
    print("CCA inter-type", len(pairs), len(ix))
    wh = np.stack([np.isfinite(x[np.flatnonzero(x[:, 0] == tt)[0]]) for tt in (0, 1)])
    wh[:, 0] = False
    store = [np.empty((len(ix), int(sel.sum())), dtype="f") for sel in wh]
    A = sparse(i, j, (d.m, len(degree)))
    W = edge_info(z)[0]
    Q = sparse(i, j, A.shape, W["sender"])
    H = sparse(i, j, A.shape, W["weak"])
    other = (u >= d.m) & (u != v)
    B = sparse(v[other], u[other], (len(degree), len(order)))
    early = sparse(v[other], u[other], B.shape, np.exp(-2 * pos[other]))
    late = sparse(v[other], u[other], B.shape, np.exp(2 * pos[other].clip(0, 2)))
    out = {}
    for s in range(0, len(names), 12):
        raw = matrix(nodes, names[s : s + 12])[order]
        for k, r in enumerate((left, right)):
            start = wh[k, :s].sum()
            ok = wh[k, s : s + 12]
            store[k][:, start : start + ok.sum()] = raw[r][:, ok]
        obs = np.isfinite(raw).astype("f")
        raw[obs == 0] = 0

        def agg(M):
            return divide(M @ raw, M @ obs)

        def pool(M, y):
            return divide(M @ np.nan_to_num(y), M @ np.isfinite(y).astype("f"))

        base = agg(B)
        early_mean = agg(early)
        late_mean = agg(late)
        for key, data in [
            ("early", pool(A, early_mean - base)),
            ("late", pool(A, late_mean - base)),
            ("message", pool(Q, early_mean - base)),
            ("two_weak", pool(H, late_mean - base)),
            ("spread", pool(A, np.sqrt((divide(B @ (raw * raw), B @ obs) - base**2).clip(0)))),
        ]:
            out.setdefault(key, []).append(data)
        if s % 48 == 0:
            print("Second rank features", s, flush=True)
    out = {k: np.column_stack(v) for k, v in out.items()}
    coords = paired_cca(x, wh, store)
    mu = A @ coords / np.asarray(A.sum(1))
    out["fullcca"] = np.column_stack(
        [
            coords[: d.m],
            mu,
            np.abs(coords[: d.m] - mu),
            mu * coords[: d.m],
            np.sqrt((A @ (coords * coords) / np.asarray(A.sum(1)) - mu**2).clip(0)),
        ]
    )
    return out


def paired_cca(x, wh, store):
    def white(X, ids, sel):
        mu = X.mean(0, dtype="d")
        sd = X.std(0, dtype="d").clip(1.0e-6)
        X -= mu
        X /= sd
        X.clip(-4, 4, out=X)
        assert np.isfinite(X).all()
        eig, U = eigh((X.T @ X).astype("d") / len(X))
        w = U / np.sqrt(eig + 0.25)
        return w, ((x[ids][:, sel] - mu) / sd).clip(-4, 4).astype("f")

    null = x[:, 0] == 0
    a, x0 = white(store[0], null, wh[0])
    b, x1 = white(store[1], ~null, wh[1])
    U, S, V = np.linalg.svd(
        a.T @ ((store[0].T @ store[1]) / len(store[0])) @ b, full_matrices=False
    )
    coords = np.empty((len(x), 48), dtype="f")
    coords[null] = x0 @ (a @ U[:, :48]).astype("f")
    coords[~null] = x1 @ (b @ V.T[:, :48]).astype("f")
    print("Full CCA", S[:4])
    return coords
