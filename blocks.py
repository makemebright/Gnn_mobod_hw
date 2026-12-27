import numpy as np
import pyarrow.parquet as pq
from network import matrix, sparse


def divide(num, den):
    return np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)


def scale(a, clip=4, keep=True):
    a = a.astype("f", copy=False)
    mu = np.nanmean(a, axis=0, dtype=np.float64).astype("f")
    sd = np.nanstd(a, axis=0, dtype=np.float64).astype("f")
    x = np.nan_to_num((a - mu) / np.maximum(sd, 1e-5)).clip(-clip, clip)
    return np.ascontiguousarray(x if keep else x[:, sd > 1e-5])


def load_raw(d):
    z = d.z
    u, v, order = z["u"], z["v"], z["order"]
    l = len(z["degree"])
    other = (u >= d.m) & (u != v)
    B = sparse(v[other], u[other], (l, len(order)))
    nodes = pq.ParquetFile(d.data / "df_nodes.parquet")
    names = [k for k in nodes.schema_arrow.names if k.startswith("node_feature_")]
    x = np.empty((l, len(names)), np.float32)
    a = np.empty_like(x)
    for k in range(0, len(names), 12):
        b = matrix(nodes, names[k : k + 12])[order]
        x[:, k : k + 12] = b[:l]
        ok = np.isfinite(b).astype("f")
        b[ok == 0] = 0
        a[:, k : k + 12] = divide(B @ b, B @ ok)
    # Aggregate attributes on all incoming edges at the neighbour.
    C = sparse(v, np.arange(len(v)), (l, len(v)))
    edge = pq.ParquetFile(d.data / "df_edges.parquet")
    names = [k for k in edge.schema_arrow.names if k.startswith("edge_feature_")]
    e2 = (
        np.hstack([C @ matrix(edge, names[k : k + 8]) for k in range(0, len(names), 8)])
        / z["degree"][:, None]
    )
    return x, a, e2


def edge_info(z):
    i, j, degree, e, b, t, r = (
        z["i"],
        z["j"],
        z["degree"],
        z["edge"],
        z["back"],
        z["pos"],
        z["reverse"],
    )
    valid = np.isfinite(r)
    rr = np.where(valid, r, 1.15)
    tri = z["tri"]
    # Combine the position in the reverse list, reciprocity and reverse attributes.
    priority = 1.5 * (0.5 - rr) + 0.55 * valid + 0.55 * np.clip(b[:, 3], -2, 2)
    raw = np.column_stack(
        [
            t,
            rr,
            valid,
            np.log1p(degree[j]),
            degree[j] == 15,
            (degree[j] == 15) & (~valid),
            priority,
            t - rr,
            t * rr,
            e[:, 3] - e[:, 2],
            e[:, 3] - b[:, 3],
            tri,
            tri > 0,
            np.log1p(tri),
            e[:, 2:6],
            b[:, 2:6],
            e[:, 2:6] * b[:, 2:6],
        ]
    )
    weights = dict(
        flat=np.ones(len(i), "f"),
        weak=np.exp(2.5 * (t - 0.5)),
        strong=np.exp(-2.5 * (t - 0.5)),
        sender=np.exp(priority.clip(-3, 3)),
        reverse=np.exp(2 * (rr - 0.5)),
        diff=np.exp((0.9 * (e[:, 3] - e[:, 2])).clip(-3, 3)),
        mutual=1 + 3.0 * valid,
    )
    return weights, raw.astype("f")


def build(d, raw=None, views=("flat", "weak", "sender")):
    if raw is None:
        raw = load_raw(d)
    x, a, e2 = raw
    z = d.z
    i, j = z["i"], z["j"]
    l, m = len(x), d.m
    w, raw_e = edge_info(z)
    A = sparse(i, j, (m, l))
    I = sparse(i, np.arange(len(i)), (m, len(i)))
    E = z["edge"]
    own = x[:m]
    degree = np.asarray(A.sum(1))
    blocks = dict(x=own, degree=degree, edge=I @ E / degree, degree2=I @ raw_e / degree)
    blocks["rstd"] = np.sqrt(np.maximum(0, I @ (raw_e**2) / degree - blocks["degree2"] ** 2))
    blocks["ee"] = A @ e2 / degree
    blocks["ve"] = A @ (e2**2) / degree - blocks["ee"] ** 2
    for name, h in w.items():
        if name not in views:
            continue
        M = sparse(i, j, (m, l), h)
        for tag, b in [("m", x), ("z", a)]:
            parts = []
            for k in range(0, b.shape[1], 32):
                u = b[:, k : k + 32]
                obs = np.isfinite(u).astype("f")
                den = M @ obs
                u = np.nan_to_num(u)
                mean = divide(M @ u, den)
                parts.append(mean)
                if name == "flat":
                    if k == 0:
                        std = []
                        cnt = []
                    std.append(np.sqrt(np.maximum(0, divide(M @ (u * u), den) - mean**2)))
                    cnt.append(den)
            blocks[name + tag] = np.hstack(parts)
            if name == "flat":
                blocks["s" + tag] = np.hstack(std)
                blocks["c" + tag] = np.hstack(cnt)
        blocks[name + "e"] = sparse(i, np.arange(len(i)), I.shape, h) @ E / np.asarray(M.sum(1))
        print("Built", name, flush=True)
    return blocks
