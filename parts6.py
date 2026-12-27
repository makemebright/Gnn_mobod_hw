"""Corrections in version 6."""

from matching import local_adjustment
from pathways import path_adjustment
from refine import matrix, residual_model


def v6_parts(d, logits, near, paths, mismatch, teacher, seed=402):
    local = local_adjustment(d, near, logits, seed)
    x = matrix(d, [(mismatch, 1)])
    contrast = residual_model(d, x, logits, seed, reg=1400, typ=0.5)
    route = path_adjustment(d, paths, logits, seed)
    return dict(
        local=local,
        consensus=0.53 * (1 - d.tp) * contrast,
        shared=route,
        teacher=0.035 * d.tp * teacher,
    )
