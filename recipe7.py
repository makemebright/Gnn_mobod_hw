"""Reconstruct the progression in the user-supplied study with our fitted base."""

import numpy as np
from scipy.special import logit, expit
from refine import residual_model, matrix
from pipeline import adjustments


def innovation(d, ag, logits, seed):
    result = {}
    for name, value in [
        ("expected", np.abs(ag["err"])),
        ("anomaly", ag["anomaly"]),
        ("agreement", ag["smooth"]),
    ]:
        b = matrix(d, [(value, 1)])
        result[name] = residual_model(d, b, logits, seed, reg=1400, typ=0.5)
    b = matrix(d, [(np.abs(ag["mu"]), 1)])
    sign = 2.0 * (d.tasks == 3) - 1.0
    result["interaction"] = residual_model(d, b * sign[:, None], logits, seed, reg=2200, typ=0.5)
    return result


def recipe(d, logits, a, lr, tied, base, innov, seed):
    t = d.tp
    p = adjustments(d, logits, a, lr["rank"], lr["rec"], seed)
    flat = logit(lr["flat"])

    def diff(key):
        return logit(lr[key]) - flat

    # Core, task graph, assignment and repeat smoothing as in our v5.
    blend = 0.62 * logit(base) + 0.18 * logits[0] + 0.20 * logit(tied)
    anchor = blend + p["near"] + p["far"] + p["repeated"]
    context = p["task"]
    rank = (1 - t) * diff("weak") + t * diff("sender")
    other = (1 - t) * 0.25 * diff("rec") + t * (0.10 * diff("triangle") + 0.06 * diff("self"))
    v13 = anchor + context + 0.44 * (1 - t) * (logit(lr["rank"]) - logits[0])
    v19 = v13 + 0.25 * rank + other
    v20 = v13 + 0.25 * 1.6 * rank + 1.25 * other + 0.70 * context + 0.10 * diff("six")
    v31 = v20 + 0.15 * t * diff("cca") + p["pair"]
    v35 = v31 + 0.43 * (1 - t) * diff("eb")
    v39 = v35 + 0.30 * innov["agreement"]
    v40 = v39 + 0.3 * (1 - t) * innov["expected"] + 0.20 * t * innov["interaction"]
    v41 = v40 + 0.28 * (1 - t) * innov["anomaly"] + 0.20 * t * (diff("estimated") - diff("sender"))
    vals = dict(
        v5_rank=anchor + context + p["pair"] + p["typed"],
        md13=v13,
        md19=v19,
        md20=v20,
        md31=v31,
        md35=v35,
        md39=v39,
        md40=v40,
        md41=v41,
    )
    return {k: d.mean(expit(v)) for k, v in vals.items()}
