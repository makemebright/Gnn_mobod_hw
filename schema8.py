"""Two-step endpoint features shared by both node schemas."""

import numpy as np
from blocks import matrix, divide, edge_info
from network import sparse
import pyarrow.parquet as pq


def by_schema(d, x):
    z = d.z
    u, v, i, j, degree, order = (z[k] for k in ["u", "v", "i", "j", "degree", "order"])
    nodes = pq.ParquetFile(d.data / "df_nodes.parquet")
    names = [k for k in nodes.schema_arrow.names if k.startswith("node_feature_")]
    tp = matrix(nodes, names[:1], "i").ravel()[order]
    shared = np.flatnonzero(
        np.isfinite(x[tp[: len(x)] == 1][0]) & np.isfinite(x[tp[: len(x)] == 0][0])
    )
    cols = [names[k] for k in shared]
    A = sparse(i, j, (d.m, len(degree)))
    Q = sparse(i, j, A.shape, edge_info(z)[0]["sender"])
    other = (u >= d.m) & (u != v)
    B = sparse(v[other], u[other], (len(degree), len(order)))

    def pool(M, y):
        return divide(M @ np.nan_to_num(y), M @ np.isfinite(y).astype("f"))

    out = {}
    for s in range(0, len(cols), 12):
        raw = matrix(nodes, cols[s : s + 12])[order]
        assert np.isfinite(raw).all()
        mu = raw[: len(degree)].mean(axis=0)
        sd = raw[: len(degree)].std(axis=0).clip(1.0e-5)
        raw -= mu
        raw /= sd
        raw.clip(-4, 4, out=raw)
        direction = 2 * tp[:, None].astype("f") - 1
        signed = divide(B @ (direction * raw), np.asarray(B.sum(1)))
        out.setdefault("typed", []).append(pool(A, signed))
        out.setdefault("typedq", []).append(pool(Q, signed))
    return {k: np.column_stack(v) for k, v in out.items()}
