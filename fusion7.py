"""Assignment-aware graph ensemble with contrastive second-hop corrections."""

from scipy.special import logit, expit
from blocks import scale
from refine import residual_model
from recipe7 import recipe
from pair7 import grouped_pair


def contrast(d, b, long, logits, seed):
    feats = {
        "senderz": b["senderz"] - b["flatz"],
        "weakz": b["weakz"] - b["flatz"],
        "estimatedz": b["estimatedz"] - b["flatz"],
        "trianglez": b["trianglez"] - b["flatz"],
        "basez": b["flatz"],
        "senderm": b["senderm"] - b["flatm"],
    }
    feats.update({name: long[name] for name in ["message", "fullcca"]})
    return {
        k: residual_model(d, scale(x, clip=3, keep=False)[d.rows], logits, seed, reg=3000, steps=10)
        for k, x in feats.items()
    }


def directed_parts(d, lr, signals, innov):
    s = signals
    tp = d.tp
    other = 1 - tp
    eb = logit(lr["eb"]) - logit(lr["flat"])
    return dict(
        positions=other
        * (0.32 * s["estimatedz"] + 0.30 * s["senderz"] + 0.17 * s["weakz"] + 0.12 * s["senderm"])
        + tp * (0.24 * s["senderz"] + 0.53 * s["trianglez"]),
        second=other * (0.34 * s["message"] + 0.32 * s["basez"]),
        common=tp * 0.65 * s["fullcca"],
        smoothing=other * 0.60 * eb,
        agreement=(0.48 * other + 0.18 * tp) * innov["agreement"]
        + other * (0.17 * innov["expected"] + 0.14 * innov["anomaly"]),
    )


def predictions(d, logits, a, lr, tied, base, innov, signals, parts, seed, repeats=4):
    scores = recipe(d, logits, a, lr, tied, base, innov, seed)
    t = d.tp
    s = logit(scores["md41"]) + 0.45 * t * signals["fullcca"]
    md = grouped_pair(d, a, lr, tied, base, expit(s), seed, reg=250, width=0.38, repeats=repeats)
    scores["md41_pair"] = d.mean(expit(s + md))
    v6 = logit(scores["v5_rank"]) + sum(
        parts[k] for k in ("local", "consensus", "shared", "teacher")
    )
    scores["v6"] = d.mean(expit(v6))
    changes = directed_parts(d, lr, signals, innov)
    z = logit(scores["v6"])
    for k, v in changes.items():
        z = z + v
        scores[k] = d.mean(expit(z))
    cal = grouped_pair(
        d, a, lr, tied, base, d.mean(expit(z)), seed, reg=250, width=0.38, repeats=repeats
    )
    scores["v7"] = d.mean(expit(z + 0.84 * cal))
    return scores
