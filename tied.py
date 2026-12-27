"""One set of hidden units across zero, one and two hops, with typed edge priorities."""

import numpy as np
import torch
from blocks import scale
from models import ranknormal, shrink
from torch import nn


class Tied(nn.Module):
    def __init__(self, width, extra):
        super().__init__()
        self.proj = nn.Sequential(nn.Dropout(0.35), nn.Linear(width, 96, bias=False))
        self.aux = nn.Sequential(nn.Dropout(0.35), nn.Linear(extra, 64, bias=False))
        self.head = nn.Sequential(
            nn.BatchNorm1d(96 * 3 + 64), nn.SiLU(), nn.Dropout(0.58), nn.Linear(96 * 3 + 64, 5)
        )

    def forward(self, x, z):
        return self.head(torch.cat([self.proj(x).flatten(1), self.aux(z)], 1))


def channels(d, b, v, view="flat", rank=False):
    def norm(x):
        return scale(ranknormal(x) if rank else x)

    core = [norm(b["x"])]
    for h in ["m", "z"]:
        x = b["flat" + h]
        if view == "typed":
            x = np.where(d.node_type[:, None] == 0, b["weak" + h], b["sender" + h])
        core.append(norm(shrink(x, b["c" + h])))
    items = [
        (np.abs(b["x"] - np.nanmedian(b["x"], axis=0)), 0.35),
        (b["degree"], 0.8),
        (b["edge"], 0.65),
        (b["degree2"], 0.55),
        (b["rstd"], 0.22),
        (b["ee"], 0.45),
        (b["ve"], 0.2),
        (b["sz"], 0.15),
        (v["recovered"], 0.3),
        (v["cca_sd"], 0.22),
        (v["cca_diff"], 0.18),
        (v["cca_prod"], 0.18),
    ]
    aux = np.column_stack([norm(x) * w for x, w in items])
    return torch.from_numpy(np.stack(core, 1)[d.rows]), torch.from_numpy(aux[d.rows])


def tied_cv(d, inputs, seed=402, runs=5):
    torch.set_num_threads(1)
    x, z = inputs
    f = d.split(seed)
    t = d.tasks
    et = torch.tensor(np.column_stack([np.ones(d.N), 0.55 * np.eye(4)[t]]), dtype=torch.float32)
    y = torch.from_numpy(d.y)
    out = np.zeros((d.N, 4))
    for k in range(1, 6):
        tr = np.flatnonzero((f != k) & (f != 0))
        va = np.flatnonzero((f == k) | (f == 0))
        pos = np.bincount(t[tr], weights=d.y[tr])
        b = torch.from_numpy(np.log((pos + 1) / (np.bincount(t[tr]) - pos + 1))[t].astype("f"))
        for run in range(runs):
            torch.manual_seed(1973 + 11 * k + run)
            net = Tied(x.shape[-1], z.shape[-1])
            opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.05)

            def logits(ids):
                return b[ids] + (et[ids] * net(x[ids], z[ids])).sum(1)

            for ep in range(1, 9):
                net.train()
                for ids in torch.from_numpy(tr)[torch.randperm(len(tr))].split(512):
                    loss = nn.functional.binary_cross_entropy_with_logits(logits(ids), y[ids])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                if ep % 2 == 0:
                    net.eval()
                    with torch.no_grad():
                        out[va, ep // 2 - 1] += logits(va).sigmoid().numpy() / runs
    out[d.n :] /= 5
    return out
