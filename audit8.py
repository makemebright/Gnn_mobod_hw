"""Invert held-out labels while keeping the fitted backbone and split fixed."""

from copy import copy
import numpy as np
import pandas as pd
from update8 import changes


def check_changes(d, seed, q, inputs, ref):
    split = d.split(seed)
    rows = []
    for k in range(1, 6):
        hold = np.flatnonzero(split == k)
        alt = copy(d)
        alt.split = lambda seed=seed: split.copy()
        alt.y = d.y.copy()
        alt.y[hold] = 1 - alt.y[hold]
        assert not np.intersect1d(d.rows[hold], d.rows[(split > 0) & (split != k)]).size
        result = changes(alt, seed, q, inputs)
        for key, array in ref.items():
            error = np.max(np.abs(result[key][hold] - array[hold]))
            assert error < 1.0e-10
            rows.append((seed, k, len(hold), key, error))
    return pd.DataFrame(rows, columns=["seed", "fold", "n_valid", "block", "max_change"])


def size_study(frame, repeats=3000):
    """Fixed OOF forecasts, random vertex subsets resembling the two test sizes."""

    idx = pd.factorize(frame["index"])[0]
    groups = np.arange(idx.max() + 1)
    sizes = np.bincount(idx)
    y = frame.y.to_numpy()
    rank = [np.unique(frame[k].to_numpy(), return_inverse=True)[1].ravel() for k in ("v7", "v8")]
    rng = np.random.default_rng(7633)

    def sub_auc(r, w):
        yes = np.bincount(r, weights=y * w)
        no = np.bincount(r, weights=(1 - y) * w)
        return yes.dot(np.cumsum(no) - 0.5 * no) / (yes.sum() * no.sum())

    rows = []
    for target in [1255, 3763]:
        values = []
        for _ in range(repeats):
            perm = rng.permutation(groups)
            count = 1 + np.searchsorted(np.cumsum(sizes[perm]), target)
            mask = np.zeros(len(groups))
            mask[perm[:count]] = 1
            w = mask[idx]
            values.append(sub_auc(rank[1], w) - sub_auc(rank[0], w))
        lo, median, hi = np.quantile(values, [0.025, 0.50, 0.975])
        rows.append((target, repeats, lo, median, hi, np.mean(np.array(values) > 0)))
    return pd.DataFrame(
        rows, columns=["minimum_rows", "repeats", "p025", "median", "p975", "win_fraction"]
    )


def slices(d, pred7, pred8):
    from sklearn.metrics import roc_auc_score

    n = d.n
    tp = d.tp
    degree = d.z["degree"][d.rows]
    multi = d.mult > 1
    rows = []

    def add(name, mask):
        train = mask[:n]
        test = mask[n:]
        if len(np.unique(d.y[train])) < 2:
            return
        a, b = [roc_auc_score(d.y[train], vec[:n][train]) for vec in (pred7, pred8)]
        score_change = np.median(np.abs(pred7[n:][test] - pred8[n:][test]))
        rows.append(
            (name, train.sum(), test.sum(), int(d.y[train].sum()), a, b, b - a, score_change)
        )

    for k in (0, 1):
        for low, high in [(1, 3), (4, 10), (11, 24), (25, 25)]:
            add(f"type_{k}_deg_{low}_{high}", (tp == k) & (degree >= low) & (degree <= high))
    add("type_1_degree_le_10", (tp == 1) & (degree <= 10))
    for k in (0, 1):
        add(f"repeated_{k}", multi == k)
    for k in range(4):
        add("label_" + str(k + 3), d.tasks == k)
    return pd.DataFrame(
        rows,
        columns=[
            "slice",
            "training_rows",
            "test_rows",
            "positives",
            "v7",
            "v8",
            "change",
            "median_abs_test_change",
        ],
    )
