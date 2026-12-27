"""Small TabM-style ensemble, with sign embeddings and nested logit offsets."""

import numpy as np
import pandas as pd
from blocks import scale
from models import shrink
from sklearn.metrics import roc_auc_score
from scipy.special import logit, expit
import torch
from torch import nn
import torch.nn.functional as F


class Ensemble(nn.Module):
    def __init__(self, width, k=5, h=64):
        super().__init__()
        self.first = nn.Linear(width, h, bias=False)
        self.r = nn.Parameter(torch.randint(2, (k, width)).float() * 2.0 - 1.0)
        self.s = nn.Parameter(torch.ones(k, h))
        self.bias = nn.Parameter(torch.zeros(k, h))
        self.bn = nn.BatchNorm1d(h * k)
        self.last = nn.Parameter(torch.empty(k, h, 5).normal_(std=0.024))
        self.skip = nn.Parameter(torch.zeros(k, 5))

    def forward(self, x, t):
        x = F.dropout(x[:, None] * self.r, 0.3, self.training)
        z = self.first(x) * self.s + self.bias
        z = self.bn(z.flatten(1)).reshape_as(z)
        z = F.dropout(F.silu(z), 0.52, self.training)
        return ((torch.einsum("nkh,khl->nkl", z, self.last) + self.skip) * t[:, None]).sum(2)


def fit(d, x, q, seed):
    f = d.split(seed)
    x = torch.from_numpy(np.ascontiguousarray(x, dtype="f"))
    t = torch.from_numpy(np.column_stack([np.ones(d.N), 0.55 * np.eye(4)[d.tasks]]).astype("f"))
    y = torch.from_numpy(d.y)
    out = np.zeros((4, d.N))
    for k in range(1, 6):
        tr = np.flatnonzero((f != k) & (f != 0))
        va = np.flatnonzero((f == k) | (f == 0))
        offset = torch.from_numpy(q[k, :].astype("f"))
        torch.manual_seed(941 + k)
        net = Ensemble(x.shape[1])
        opt = torch.optim.AdamW(net.parameters(), lr=0.0027, weight_decay=0.08)
        for ep in range(1, 9):
            net.train()
            for ix in torch.from_numpy(tr)[torch.randperm(len(tr))].split(512):
                val = net(x[ix], t[ix]) + offset[ix, None]
                loss = F.binary_cross_entropy_with_logits(val, y[ix, None].expand_as(val))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if ep % 2 == 0:
                net.eval()
                with torch.no_grad():
                    out[ep // 2 - 1, va] += net(x[va], t[va]).mean(1).numpy()
    out[:, d.n :] /= 5
    return out


def sets(d, b, ag, long, xs):
    ids = d.rows
    full = long["fullcca"]

    def mk(items):
        return np.hstack([w * scale(x, clip=3, keep=False) for x, w in items])[ids]

    yield (
        "context",
        mk(
            [
                (ag["err"], 1),
                (ag["anomaly"], 1),
                (ag["dev"], 1),
                (ag["smooth"], 0.7),
                (full, 0.9),
                (b["degree"], 1.2),
                (b["edge"], 0.65),
            ]
        ),
    )
    yield (
        "contrast",
        np.hstack(
            [
                xs[k]
                for k in ["first", "skew", "tail", "out_only", "mutual", "excess", "typedq", "best"]
            ]
        ),
    )
    yield (
        "raw",
        mk(
            [
                (b["x"], 0.60),
                (shrink(b["flatm"], b["degree"]), 1),
                (b["flatm"] - b["flatz"], 1),
                (shrink(b["flatz"], b["degree"]), 0.8),
                (b["sm"], 0.6),
                (b["ee"], 0.8),
                (b["degree"], 1.3),
            ]
        ),
    )


def study_table(d, refs, results):
    rows = []
    for name, pair in results.items():
        for i in range(4):
            scores = [d.mean(expit(logit(p) + 0.5 * r[i]))[: d.n] for p, r in zip(refs, pair)]
            for label, ref, pred in zip(
                ["A", "B", "AB"], [*refs, np.mean(refs, axis=0)], [*scores, np.mean(scores, axis=0)]
            ):
                base = roc_auc_score(d.y, ref[: d.n])
                z = roc_auc_score(d.y, pred)
                rows.append([name, (i + 1) * 2, label, base, z, z - base])
    return pd.DataFrame(
        rows, columns=["inputs", "epochs", "split", "v8", "v8_with_network", "delta"]
    )


def study(d, b, ag, long, xs, logits, refs):
    results = {}
    for name, x in sets(d, b, ag, long, xs):
        print("Additional network", name, flush=True)
        results[name] = np.stack([fit(d, x, logits[k], k) for k in [402, 1218]])
    return study_table(d, refs, results)
