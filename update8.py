"""Schema-specific graph features and kernel smoothing of cross-fitted residuals."""

import numpy as np
from scipy.special import expit, logit
from scipy.linalg import eigh
from sklearn.preprocessing import normalize
from matching import similar, local_adjustment
from blocks import scale
from models import shrink
from refine import residual_model


def make_inputs(d, b, ag, long, views):
    # This stage uses observed covariates only. Similarities never include the query node.
    X = {k: scale(v[d.rows], clip=3, keep=False) for k, v in views.items()}
    m = scale(shrink(b["flatm"], b["degree"]), clip=3)
    val, vec = eigh(m.T @ m / len(m))
    white = (m @ vec) / np.sqrt(val.clip(0) + 0.7)
    pair = scale(b["flatm"] - b["flatz"])
    active = np.hstack([normalize(m), normalize(pair) * 0.8])
    near = {}
    for key, u in [
        ("err", scale(ag["err"])),
        ("anomaly", scale(ag["anomaly"])),
        ("fullcca", scale(long["fullcca"])),
        ("white", white),
        ("pair", pair),
        ("active", active),
        ("dev", scale(ag["dev"])),
    ]:
        near[key] = similar(d, u)
        assert not np.any(d.rows[near[key][0]] == np.arange(d.m)[:, None])
        print("Kernel", key, flush=True)
    return X, near


def changes(d, seed, q, inputs):
    features, near = inputs
    x = {
        k: residual_model(d, v, q, seed, reg=max(1200, 12 * v.shape[1]), steps=12)
        for k, v in features.items()
    }
    h = {k: local_adjustment(d, val, q, seed) for k, val in near.items()}
    a = d.tp
    z = 1 - a
    order = 0.60 * x["first"] + 0.30 * z * (x["out_only"] + x["mutual"]) + 0.30 * a * x["excess"]
    skew = a * (0.42 * x["skew"] + 0.18 * x["tail"] + 0.58 * x["best"])
    typed = z * (0.37 * x["typed"] + 0.30 * x["typedq"])
    kernel = z * (0.32 * h["err"] + 0.40 * h["anomaly"]) + a * (
        0.62 * h["fullcca"]
        + 0.27 * h["white"]
        + 0.34 * h["pair"]
        + 0.18 * h["active"]
        + 0.16 * h["dev"]
    )
    return dict(order8=order, asym8=skew, typed8=typed, kernel8=kernel)


def extend(d, seed, q, scores, inputs):
    parts = changes(d, seed, q, inputs)
    delta = 0.0
    for name, part in parts.items():
        delta = delta + 1.10 * part
        scores[name] = d.mean(expit(logit(scores["v7"]) + delta))
    scores["v8_strict"] = d.mean(expit(logit(scores["strict"]) + delta))
    scores["v8"] = scores.pop("kernel8")
    return parts
