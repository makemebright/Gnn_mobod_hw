"""Recovered v10 Transfer components for the v8 pipeline.

Attention probabilities and sparse residuals come from two separate models.
This module does not train those models. Arrays follow Dataset order (train, test).
"""

import numpy as np
import torch
from scipy.special import expit, logit
from torch import nn
from torch.nn import functional as F

from blocks import scale
from fusion7 import predictions
from network import sparse
from refine import residual_model
from solution import finalize_model, save_csv


def _encoder(dim):
    return nn.Sequential(
        nn.Dropout(0.18), nn.Linear(dim, 128), nn.BatchNorm1d(128),
        nn.SiLU(), nn.Dropout(0.25), nn.Linear(128, 48, bias=False),
    )


def _embeddings(d, raw, seed=87319):
    """Learn paired centre/source representations using only graph edges."""
    x, a, _ = raw
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    i, j = d.z["i"], d.z["j"]
    tr = np.flatnonzero(j >= d.m)
    center = torch.from_numpy(scale(x[:d.m], clip=3))
    src = torch.from_numpy(np.column_stack([scale(x, clip=3), 0.65 * scale(a, clip=3)]))
    m0, m1 = _encoder(center.shape[1]), _encoder(src.shape[1])
    opt = torch.optim.AdamW(
        list(m0.parameters()) + list(m1.parameters()), lr=0.003, weight_decay=0.025
    )
    for _ in range(5):
        for ix in torch.randperm(len(tr)).chunk((len(tr) + 511) // 512):
            idx = tr[ix.numpy()]
            v = F.normalize(m0(center[i[idx]]))
            u = F.normalize(m1(src[j[idx]]))
            sim = 7.5 * v @ u.T
            lab = torch.arange(len(idx))
            loss = 0.5 * (F.cross_entropy(sim, lab) + F.cross_entropy(sim.T, lab))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    m1.eval()
    with torch.no_grad():
        return torch.cat([F.normalize(m1(w)) for w in src.split(4096)]).numpy()


def agreement_block(d, raw):
    """Compute once from blocks.load_raw(d), before the A/B loop."""
    x, a, _ = raw
    u = _embeddings(d, raw)
    i, j = d.z["i"], d.z["j"]
    adj = sparse(i, j, (d.m, len(x)))
    count = np.asarray(adj.sum(1))
    deg = count[:, 0]
    mean = (adj @ u) / count.clip(1)
    # Compare each incoming source with the others at the same centre.
    coherence = (u[j] * (mean[i] * count[i] - u[j])).sum(1) / (deg[i] - 1).clip(1)
    v = coherence * 7.5
    f = v - (np.bincount(i, weights=v, minlength=d.m) / deg.clip(1))[i]
    weights = f / np.sqrt(2 + np.bincount(i, weights=f**2)[i])
    mat = sparse(i, j, (d.m, len(x)), weights)
    return np.column_stack([mat @ scale(x), mat @ scale(a)])


def agree_score(d, block, q, seed):
    z = scale(block, clip=3, keep=False)[d.rows]
    return residual_model(d, z, q, seed, reg=max(1750, z.shape[1] * 9), typ=0.45, steps=12)


def clean_reference(d, seed, q, a, lr, tied, base, innovations, signals, parts,
                    addon, boost, simple, delta8):
    """Rerun v7 without the v6 local term, then omit the v8 kernel term."""
    reduced = dict(parts, local=np.zeros(d.N))
    scores = predictions(d, q, a, lr, tied, base, innovations, signals, reduced, seed)
    finalize_model(d, scores, addon, base, boost, simple)
    delta = sum(1.10 * delta8[k] for k in ("order8", "asym8", "typed8"))
    return d.mean(expit(logit(scores["v7"]) + delta))


def transfer(d, v8, clean, lr, attention, base, sparse_delta, agree):
    """Transfer the change in log odds from the reduced model to full v8."""
    def odds(p):
        p = np.asarray(p)
        if p.shape != (d.N,) or not np.all((0 < p) & (p < 1)):
            raise ValueError("Expected one probability strictly inside (0, 1) per row")
        return logit(p)

    def diff(key):
        return odds(lr[key]) - odds(lr["flat"])

    sparse_delta, agree = np.asarray(sparse_delta), np.asarray(agree)
    for z in (sparse_delta, agree):
        if np.shape(z) != (d.N,) or not np.isfinite(z).all():
            raise ValueError("Expected one finite logit correction per row")
    raw = np.column_stack([
        0.16 * (odds(attention) - odds(base)),
        0.8 * ((1 - d.tp) * 0.25 * diff("rec")
               + d.tp * (0.10 * diff("triangle") + 0.06 * diff("self"))),
        0.20 * sparse_delta,
        0.35 * agree,
    ])
    anchor = odds(clean)
    offset = d.mean(expit(anchor + raw.sum(axis=1)))
    return expit(odds(v8) + odds(offset) - anchor)


def export_transfer(d, pred_a, pred_b, out):
    """Average two aligned probability vectors and export test rows in sample order."""
    pred_a, pred_b = np.asarray(pred_a), np.asarray(pred_b)
    if pred_a.shape != (d.N,) or pred_b.shape != (d.N,):
        raise ValueError("Both splits must cover all rows")
    return save_csv(d, 0.5 * (pred_a + pred_b), out, "v10_transfer")
