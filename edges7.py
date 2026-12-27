"""Directed neighbor summaries for the two node schemas. No target labels."""

import numpy as np
from blocks import scale, divide
from network import sparse
from sklearn.isotonic import IsotonicRegression


def order_features(d):
    z = d.z
    i, j = z["i"], z["j"]
    deg = z["degree"][j]
    pos = z["pos"]
    rev = z["reverse"]
    e = z["edge"]
    back = z["back"]
    obs = np.isfinite(rev)
    number = rev[obs] * deg[obs] + 0.5
    # The observed value and the imputed reverse rank remain distinguishable.
    iso = IsotonicRegression(increasing=False, out_of_bounds="clip").fit(e[obs, 2], number)
    guess = iso.predict(e[:, 2])
    est = np.where(obs, rev, (guess - 0.5) / deg)
    lost = (~obs) & (deg == 15)
    tri = z["tri"]
    raw = np.column_stack(
        [
            obs,
            lost,
            est,
            est - pos,
            est * pos,
            np.abs(est - pos),
            guess,
            guess * (~obs),
            lost * est,
            obs * est,
            back[:, 3],
            back[:, 3] - e[:, 3],
            e[:, 2:6],
            e[:, 2:6] * est[:, None],
            tri,
            np.log1p(tri),
            tri > 0,
            tri * pos[:, None],
            tri * est[:, None],
            np.log1p(deg),
        ]
    )
    R = sparse(i, np.arange(len(i)), (d.m, len(i)))
    count = np.asarray(R.sum(1))
    mean = R @ raw / count
    dev = np.sqrt(np.maximum(0, R @ (raw**2) / count - mean**2))
    w = np.exp((1.5 * (0.5 - est) + 0.55 * obs + 0.55 * np.clip(back[:, 3], -2, 2)).clip(-3, 3))
    return dict(
        order=np.column_stack([mean, dev]),
        estimated=w.astype("f"),
        triangle=np.exp(0.48 * scale(np.log1p(tri[:, 0] + tri[:, 2]), clip=2)),
    )


def weighted(d, raw, name, w):
    i, j = d.z["i"], d.z["j"]
    M = sparse(i, j, (d.m, len(raw[0])), w)
    result = {}
    for tag, a in zip("mz", raw[:2]):
        result[name + tag] = divide(M @ np.nan_to_num(a), M @ np.isfinite(a).astype("f"))
    result[name + "e"] = (
        sparse(i, np.arange(len(i)), (d.m, len(i)), w) @ d.z["edge"] / np.asarray(M.sum(1))
    )
    return result


def bayes(d, b):
    # Within each schema and feature estimate Var(noise) / Var(signal).
    out = []
    for tag, w in [("m", 0.35), ("z", 0.25)]:
        corrected = np.zeros_like(b["flat" + tag])
        for tt in [0, 1]:
            g = d.node_type == tt
            m = b["flat" + tag][g].astype(float)
            s = b["s" + tag][g].astype(float)
            n = b["c" + tag][g].astype(float)
            noise = np.nansum(s * s * n, 0) / np.maximum(1, (n - 1).clip(0).sum(0))
            signal = np.nanvar(m, 0) - noise * np.nanmean(1 / np.where(n > 0, n, np.nan), 0)
            tau = (noise / np.maximum(signal, 1.0e-6)).clip(0.25, 60)
            corrected[g] = np.nan_to_num((m - np.nanmean(m, 0)) * n / (n + tau))
        out.append((corrected, w))
    return out
