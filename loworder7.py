"""Small additive trees with task-specific intercepts and shallow interactions."""

import numpy as np
from catboost import CatBoostClassifier, Pool
from scipy.special import expit, logit
from blocks import scale
from models import shrink
from refine import residual_model


def trees(d, b, ag, seed):
    blocks = [
        b["x"],
        b["sm"],
        b["degree"],
        b["edge"],
        b["degree2"],
        b["ee"],
        b["ve"],
        shrink(b["flatm"], b["cm"]),
        shrink(b["flatz"], b["cz"]),
        ag["mu"],
        ag["err"],
    ]
    X = np.column_stack([scale(z, keep=False) for z in blocks])[d.rows]
    X = np.column_stack([X, np.eye(4, dtype="f")[d.tasks]])
    f = d.split(seed)
    pred = np.zeros((d.N, 2))
    t = d.tasks
    for k in range(1, 6):
        tr = np.flatnonzero((f != k) & (f != 0))
        va = np.flatnonzero((f == k) | (f == 0))
        b0 = logit((np.bincount(t[tr], weights=d.y[tr]) + 1) / (np.bincount(t[tr]) + 2))[t]
        pool = Pool(X[tr], d.y[tr], baseline=b0[tr])
        for r, (depth, trees) in enumerate([(1, 490), (3, 290)]):
            clf = CatBoostClassifier(
                iterations=trees,
                depth=depth,
                border_count=32,
                learning_rate=0.075,
                rsm=0.15,
                random_strength=1.5,
                l2_leaf_reg=6,
                leaf_estimation_iterations=1,
                thread_count=1,
                loss_function="Logloss",
                allow_writing_files=False,
                verbose=False,
                random_seed=7321 + 13 * k + r,
            )
            clf.fit(pool)
            z = clf.predict(X[va], prediction_type="RawFormulaVal", thread_count=1) + b0[va]
            pred[va, r] += expit(z)
        print("Shallow trees", seed, k, flush=True)
    pred[d.n :] /= 5
    return pred


def interactions(d, b, long, logits, seed):
    # Shared component for the first two tasks, sign-reversed for the last two.
    pair = 2.0 * (d.tasks <= 1) - 1

    def interaction(x):
        return residual_model(d, scale(x)[d.rows] * pair[:, None], logits, seed, reg=3500, steps=9)

    def nonlinear(x):
        return residual_model(
            d, scale(x, clip=3, keep=False)[d.rows], logits, seed, reg=3500, steps=9
        )

    s = scale(b["sm"])
    c = scale(long["fullcca"])
    rare = (1 - d.tp) * (
        0.24 * interaction(b["flatz"])
        + 0.22 * interaction(b["weakz"] - b["flatz"])
        + 0.22 * interaction(b["senderz"] - b["flatz"])
    ) + 0.22 * d.tp * interaction(b["flatm"])
    nonlinear_term = d.tp * (
        0.34 * nonlinear(s / np.linalg.norm(s, axis=1, keepdims=True).clip(0.01))
        + 0.28 * nonlinear(abs(c))
        + 0.14 * nonlinear(np.sign(c))
    )
    return rare + nonlinear_term
