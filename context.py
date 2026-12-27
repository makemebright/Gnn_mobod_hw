from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy.sparse as sp
from network import matrix
from sklearn.metrics import log_loss
from sklearn.metrics import roc_auc_score as auc
from sklearn.model_selection import StratifiedKFold, train_test_split


class Dataset:
    def __init__(self, data, cache):
        self.data, self.cache = Path(data), Path(cache)
        self.train, self.test = [
            pd.read_csv(self.data / (name + ".csv")) for name in ["train", "test"]
        ]
        self.z = np.load(self.cache / "graph.npz")
        self.centers = self.z["centers"]
        self.m = len(self.centers)
        self.n = len(self.train)
        self.N = self.n + len(self.test)
        assert not set(self.train["index"]) & set(self.test["index"])
        both = pd.concat([self.train, self.test])
        self.rows = pd.Index(self.centers).get_indexer(both["index"])
        assert self.rows.min() == 0 and len(set(self.rows)) == self.m
        self.tasks = pd.Categorical(
            both.label_type, categories=["label_3", "label_4", "label_5", "label_6"]
        ).codes.astype(int)
        self.y = self.train.y.to_numpy("f")
        self.groups = self.train.assign(row=self.rows[: self.n]).groupby("row").y.max()
        self.node_type = matrix(
            pq.ParquetFile(self.data / "df_nodes.parquet"), ["node_feature_1"], "i"
        ).ravel()[self.z["order"][: self.m]]
        self.tp = self.node_type[self.rows]
        self.mult = np.bincount(self.rows)[self.rows]

    def split(self, seed=402):
        g = self.groups
        if seed == 402:
            other, first = train_test_split(
                g.index.to_numpy(), test_size=0.2, random_state=402, stratify=g.values
            )
            hold = [first] + [
                other[v]
                for _, v in StratifiedKFold(4, shuffle=True, random_state=402).split(
                    other, g.loc[other]
                )
            ]
        else:
            hold = [
                g.index.values[v]
                for _, v in StratifiedKFold(5, shuffle=True, random_state=seed).split(g.index, g)
            ]
        ids = np.zeros(self.m, int)
        for k, va in enumerate(hold, 1):
            ids[va] = k
        return ids[self.rows]

    def prev(self, path):
        path = Path(path)
        v = pd.read_csv(path / "hybrid_oof.csv")
        s = pd.read_csv(path / "submission_v3_plus.csv")
        assert v[["index", "label_type", "y"]].equals(self.train[["index", "label_type", "y"]])
        assert np.array_equal(self.split()[: self.n], v.fold)
        return np.r_[v.hybrid, s.set_index("task_id").loc[self.test.task_id, "score"]]

    def mean(self, p):
        return np.bincount(self.rows, weights=p)[self.rows] / self.mult


def score(d, name, p, ref=None, seed=402):
    z = p[: d.n]
    f = d.split(seed)[: d.n]
    a = auc(d.y, z)
    diffs = []
    if ref is not None:
        for ok in [f == k for k in range(1, 6)] + [d.tp[: d.n] == k for k in [0, 1]]:
            diffs.append(round((auc(d.y[ok], z[ok]) - auc(d.y[ok], ref[: d.n][ok])) * 1000, 2))
    print("%-19s %.6f %.6f" % (name, a, log_loss(d.y, z)), np.array(diffs), flush=True)
    return a


def relations(d):
    # Disjoint path types. Prefer strong and short paths.
    used = sp.csr_matrix((d.m, d.m), dtype=np.float32)
    result = {}
    for name in ["direct", "first", "second", "mixed", "far"]:
        x = sp.load_npz(d.cache / (name + ".npz")).tocsr()
        x = x - x.multiply(used)
        x.eliminate_zeros()
        for level, ok in enumerate([x.data == 1, x.data >= 2]):
            z = x.copy()
            z.data = ok.astype("f")
            z.eliminate_zeros()
            result[name + str(level + 1)] = z
        x.data.fill(1)
        used += x
    return result


def task_graph(d):
    pairs = relations(d)
    row = d.rows
    groups = {
        "close": pairs["first2"] + pairs["direct2"],
        "short": pairs["first1"] + pairs["direct1"] + pairs["second2"] + pairs["second1"],
        "mixed": pairs["mixed1"] + pairs["mixed2"],
        "multiple": pairs["far2"],
        "far": pairs["far1"],
    }
    return {k: z[row][:, row].tocsr() for k, z in groups.items()}
