"""Centered branch summaries, extremes and asymmetry in the sender distribution."""

import numpy as np
from blocks import scale
from network import sparse


def branch_views(d, raw):
    x, _, e2 = raw
    i, j = d.z["i"], d.z["j"]
    e, back = d.z["edge"], d.z["back"]
    rev = d.z["reverse"]
    seen = np.isfinite(rev)
    r = np.where(seen, rev, 1.3)
    t = d.z["pos"]
    m = d.m
    count = np.bincount(i, minlength=m)
    assert count.min() > 0

    def center(v):
        return v - np.bincount(i, v, minlength=m)[i] / count[i]

    def norm(v):
        v = center(v.astype(float))
        return v / np.sqrt(2 + np.bincount(i, v * v, minlength=m)[i])

    # Isolate variation in a sender's position unexplained by its rank at the receiver.
    def orthogonal(u, v):
        x1 = center(u)
        x2 = center(v)
        return x1 - x2 * (np.bincount(i, x1 * x2) / (0.1 + np.bincount(i, x2 * x2)))[i]

    xx = scale(x)
    out = {}
    for name, val in [
        ("first", t < 0.12),
        ("out_only", orthogonal(r, t)),
        ("excess", e[:, 3] - back[:, 3]),
    ]:
        out[name] = sparse(i, j, (m, len(x)), norm(val)) @ xx
    w = norm(seen)
    out["mutual"] = np.column_stack(
        [sparse(i, j, (m, len(x)), w) @ e2, sparse(i, np.arange(len(i)), (m, len(i)), w) @ e]
    )
    idx = np.argsort(i, kind="stable")
    first = np.r_[0, np.cumsum(count[:-1])]
    A = sparse(i, np.arange(len(i)), (m, len(i)))
    n = count[:, None].astype("f")
    value = xx[j]
    avg = A @ value / n
    dev = np.sqrt((A @ (value * value) / n - avg * avg).clip(0))
    out["skew"] = A @ ((value - avg[i]) ** 3) / n / (dev + 0.8) ** 3
    out["tail"] = (
        np.maximum.reduceat(value[idx], first, axis=0)
        + np.minimum.reduceat(value[idx], first, axis=0)
        - 2 * avg
    )
    out["best"] = np.minimum.reduceat(np.abs(value - xx[i])[idx], first, axis=0)
    return out
