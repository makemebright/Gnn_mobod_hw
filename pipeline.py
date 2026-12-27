"""Independent reference models. No submission side effects."""

import numpy as np
from correction import calibration, context_view, offsets
from scipy.special import logit


def adjustments(d, logits, a, rank, recovered, seed=402):
    parts = offsets(d, logits, seed)
    # First residual uses the observed task prevalence. The second uses a nested forecast.
    h = {name: values @ np.array([0.30, 0.70]) for name, values in parts.items()}
    near = 2.40 * h["close_match"] + 0.20 * h["close"]
    far = 0.13 * h["far"] + 0.16 * h["far_match"] - (0.10 + 0.18 * d.tp) * h["multiple"]
    repeated = -0.26 * (d.mult > 1)
    task = 0.55 * context_view(d, a)
    pair = 0.65 * calibration(d, a, logits, mode="rank", seed=seed)
    typed = (1 - d.tp) * (0.44 * (logit(rank) - logits[0]) + 0.25 * (logit(recovered) - logits[0]))
    return dict(near=near, far=far, repeated=repeated, task=task, pair=pair, typed=typed)
