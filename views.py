"""Cross-type projections and reconstruction fitted with no outcome labels."""

import numpy as np
import torch
from blocks import scale
from models import shrink
from network import sparse
from scipy.linalg import eigh
from torch import nn


def recover(d, x, seed=217):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    typ = x[:, 0].astype(int)
    ok = np.stack([np.isfinite(x[typ == t][0]) for t in (0, 1)])
    shared = ok.all(0)
    shared[0] = False
    z = scale(x)
    X = torch.from_numpy(z[:, shared].copy())
    out = []
    for t in (0, 1):
        unique = ok[t] & ~ok[1 - t]
        idx = torch.from_numpy(np.flatnonzero((typ == t) & (np.arange(len(x)) >= d.m)))
        y = torch.from_numpy(z[:, unique].copy())
        net = nn.Sequential(
            nn.Linear(X.shape[1], 160),
            nn.BatchNorm1d(160),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Linear(160, 96),
            nn.SiLU(),
            nn.Linear(96, y.shape[1]),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for ep in range(7):
            if ep == 5:
                opt.param_groups[0]["lr"] = 0.001
            for ids in idx[torch.randperm(len(idx))].split(1024):
                loss = (net(X[ids]) - y[ids]).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            pred = torch.cat([net(xx) for xx in X.split(8192)]).numpy()
        pred[typ == t] = z[typ == t][:, unique]
        out.append(pred)
        print("Reconstruction", t, len(idx), int(unique.sum()), flush=True)
    return np.column_stack(out)


def cca(d, x, i, j, n=48):
    typ = x[:, 0].astype(int)
    a = np.where(typ[i] == 0, i, j)
    b = np.where(typ[i] == 0, j, i)
    sel = (typ[a] == 0) & (typ[b] == 1)
    a, b = a[sel], b[sel]
    z = scale(x)

    def whiten(t, rows):
        ok = (np.isfinite(x[rows[0]])) & (np.arange(x.shape[1]) != 0)
        data = z[:, ok].copy()
        data -= data[rows].mean(0, dtype=np.float64)
        xx = data[rows].astype("d")
        l, v = eigh(xx.T @ xx / len(xx))
        w = v / np.sqrt(l + 0.25)
        return w, data, xx

    w0, x0, u = whiten(0, a)
    w1, x1, v = whiten(1, b)
    l, s, r = np.linalg.svd(w0.T @ (u.T @ v / len(a)) @ w1, full_matrices=False)
    y = np.empty((len(x), n), "f")
    y[typ == 0] = x0[typ == 0] @ (w0 @ l[:, :n]).astype("f")
    y[typ == 1] = x1[typ == 1] @ (w1 @ r.T[:, :n]).astype("f")
    print("CCA", len(a), s[:4], flush=True)
    return y


def representation(d, x):
    i, j = d.z["i"], d.z["j"]
    A = sparse(i, j, (d.m, len(x)))
    count = np.asarray(A.sum(1))
    rec = recover(d, x)
    v = cca(d, x, i, j)
    neigh = A @ v / count
    dev = np.sqrt(np.maximum(A @ (v * v) / count - neigh**2, 0))
    return dict(
        recovered=rec[: d.m],
        neigh=A @ rec / count,
        cca=v[: d.m],
        cca_mean=neigh,
        cca_sd=dev,
        cca_diff=np.abs(v[: d.m] - neigh),
        cca_prod=v[: d.m] * neigh,
    )


def custom(b, v, mode):
    if mode == "recovered":
        return [(v["recovered"], 0.55), (shrink(v["neigh"], b["degree"]), 0.24)]
    if mode == "cca":
        return [
            (v[k], w)
            for k, w in zip(
                ["cca", "cca_mean", "cca_sd", "cca_diff", "cca_prod"], [0.7, 0.45, 0.28, 0.35, 0.24]
            )
        ]
    raise KeyError(mode)
