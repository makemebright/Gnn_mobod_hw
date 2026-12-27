"""Negative control. Shuffle the mapping from neighbors to importance within each receiver."""

import numpy as np
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score as auc
from network import sparse
from blocks import scale, divide, edge_info
from edges7 import order_features
from refine import residual_model


def experiment(d, b, raw, q, baseline, seed=402, draws=19):
    i, j = d.z["i"], d.z["j"]
    w = edge_info(d.z)[0]
    o = order_features(d)
    ww = (w["sender"], o["triangle"], w["weak"])
    order = np.argsort(i, kind="stable")
    ref = auc(d.y, baseline[: d.n])
    rng = np.random.default_rng(97091)
    res = []
    obs = np.isfinite(raw).astype("f")
    x = np.nan_to_num(raw)
    for k in range(draws + 1):
        p = np.arange(len(i))
        if k:
            p[order] = np.lexsort((rng.random(len(i)), i))
        assert np.array_equal(i[p], i)
        h = []
        for weight in ww:
            M = sparse(i, j, (d.m, len(x)), weight[p])
            delta = divide(M @ x, M @ obs) - b["flatz"]
            v = residual_model(
                d, scale(delta, clip=3, keep=False)[d.rows], q, seed, reg=3000, steps=10
            )
            h.append(v)
        r = (1 - d.tp) * (0.62 * h[0] + 0.17 * h[2]) + d.tp * (0.24 * h[0] + 0.53 * h[1])
        pred = d.mean(expit(logit(baseline) + r))
        val = auc(d.y, pred[: d.n]) - ref
        print("Rank control", k, round(val, 7), flush=True)
        res.append(val)
    return res
