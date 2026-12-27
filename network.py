"""Directed graph, reverse positions and shared predecessors for MIPT GNN 2026."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy.sparse as sp
from scipy.stats import spearmanr


def matrix(file, names, dtype=np.float32):
    t = file.read(columns=names)
    return np.column_stack(
        [
            t.column(k).to_numpy(zero_copy_only=False).astype(dtype, copy=False)
            for k in range(len(names))
        ]
    )


def sparse(i, j, shape, w=None):
    if w is None:
        w = np.ones(len(i), np.float32)
    return sp.csr_matrix((w.astype(np.float32), (i, j)), shape=shape)


def clean(a):
    a = a.tocsr()
    a.setdiag(0)
    a.eliminate_zeros()
    a.sort_indices()
    return a


def graph(data, centers):
    nodes = pq.ParquetFile(data / "df_nodes.parquet")
    edges = pq.ParquetFile(data / "df_edges.parquet")
    ids = pd.Index(matrix(nodes, ["index"], np.int64).ravel())
    u, v = matrix(edges, ["index1", "index2"], np.int64).T
    # Compact indices: all targets first, then other vertices with an incoming edge.
    perm = np.r_[centers, np.setdiff1d(np.unique(v), centers)]
    l, m, n = len(perm), len(centers), len(ids)
    perm = np.r_[perm, np.setdiff1d(ids, perm)]
    lookup = pd.Index(perm)
    order = ids.get_indexer(perm)
    assert min(order) >= 0 and len(perm) == n
    u, v = lookup.get_indexer(u).astype("i"), lookup.get_indexer(v).astype("i")
    assert min(u.min(), v.min()) >= 0
    degree = np.bincount(v, minlength=l).astype("f")
    mask = (v < m) & (u != v)
    i, j = v[mask], u[mask]
    assert j.max() < l
    A = sparse(i, j, (m, l))
    assert A.nnz == len(i)
    print("Targets, active, edges, loops", m, l, len(i), np.sum(u == v), flush=True)
    # Construct one graph per family of paths. Exclude immediate returns.
    direct = clean(A[:, :m])
    first = clean(A @ A.T)
    B = sparse(v[u != v], u[u != v], (l, n))
    two = clean(A @ B)
    two.data.fill(1)
    mixed = clean(two[:, :l] @ A.T)
    far = clean(two @ two.T)
    pair = dict(
        direct=direct + direct.T,
        first=first,
        second=clean(two[:, :m] + two[:, :m].T),
        mixed=mixed + mixed.T,
        far=far,
    )
    print("Pairs", [(k, w.nnz // 2, int(w.max())) for k, w in pair.items()], flush=True)
    # Position is the ordinal of the anonymised value. Remove loops after decoding.
    rank = np.unique(matrix(edges, ["edge_feature_7"]).ravel(), return_inverse=True)[1].ravel() + 1
    assert (rank[v < m] <= degree[v[v < m]]).all()
    assert len(np.unique(v[v < m].astype("int64") * 100 + rank[v < m])) == (v < m).sum()
    key = v.astype("int64") * n + u
    rev = j.astype("int64") * n + i
    back = pd.Index(key).get_indexer(rev)
    valid = back >= 0
    pos = (rank[mask] - 0.5) / degree[i]
    reverse = np.where(valid, (rank[back] - 0.5) / degree[j], np.nan)
    names = [k for k in edges.schema_arrow.names if k.startswith("edge_feature_")]
    edge, rev_edge = [], []
    for k in range(0, len(names), 8):
        z = matrix(edges, names[k : k + 8])
        edge.append(z[mask])
        rev_edge.append(np.where(valid[:, None], z[back], 0))
    edge, rev_edge = np.hstack(edge), np.hstack(rev_edge)
    print(
        "Reciprocal",
        valid.sum(),
        "Spearman",
        spearmanr(edge[valid, 2], rank[back[valid]]).statistic,
        flush=True,
    )
    print(
        "Incoming rank vs fields",
        np.round([spearmanr(edge[:, k], pos).statistic for k in [2, 3, 4, 5]], 3),
    )
    print(
        "Reverse position vs fields",
        np.round([spearmanr(edge[valid, k], reverse[valid]).statistic for k in [2, 3, 4, 5]], 3),
    )
    print(
        "Reverse field vs position",
        np.round(
            [spearmanr(rev_edge[valid, k], reverse[valid]).statistic for k in [2, 3, 4, 5]], 3
        ),
    )
    # Count directed triangles per incident edge.
    inter = A @ B[:, :l].T
    tri = np.column_stack([np.asarray(h[i, j]).ravel() for h in (inter, two[:, :l], A @ B[:, :l])])
    print("Triangle means", tri.mean(0), flush=True)
    return pair, dict(
        i=i,
        j=j,
        degree=degree,
        edge=edge,
        back=rev_edge,
        pos=pos.astype("f"),
        reverse=reverse.astype("f"),
        tri=tri,
        order=order,
        centers=centers,
        u=u,
        v=v,
    )


def prep(data, out):
    data, out = Path(data), Path(out)
    out.mkdir(exist_ok=True, parents=True)
    tr, te = [pd.read_csv(data / (name + ".csv")) for name in ["train", "test"]]
    centers = np.union1d(tr["index"], te["index"])
    pairs, g = graph(data, centers)
    for k, w in pairs.items():
        sp.save_npz(out / (k + ".npz"), w)
    np.savez(out / "graph.npz", **g)


if __name__ == "__main__":
    import sys

    prep(*sys.argv[1:])
