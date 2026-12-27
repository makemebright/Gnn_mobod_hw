"""Integrity checks for the within-fold pair calibrator and exported predictions."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from pair7 import pair_features, pair_fit


def isolation(d, a, lr, tied, base, score, seed):
    # The base is fixed. For each of 100 fits invert all labels on the rows
    # to be calibrated and verify that the estimated coefficient is invariant.
    f = d.split(seed)
    X = pair_features(d, a, lr, tied, base, score, f)
    s = logit(score)
    trials = []
    for k in range(1, 6):
        group = np.flatnonzero(f == k)
        node = getattr(d, "calibration_groups", d.rows)[group]
        nodes, loc = np.unique(node, return_inverse=True)
        for rep in range(4):
            cv = KFold(5, shuffle=True, random_state=880 + 37 * rep + k)
            for _, va in cv.split(nodes):
                flag = np.isin(loc, va)
                tr = group[~flag]
                va = group[flag]
                assert not np.intersect1d(d.rows[va], d.rows[tr]).size
                alt = d.y.copy()
                alt[va] = 1 - alt[va]
                w = pair_fit(X, s, d.y, tr, 250, 0.38)
                flipped = pair_fit(X, s, alt, tr, 250, 0.38)
                delta = abs(X[va] @ (flipped - w)).max()
                trials.append([k, rep, len(tr), len(va), delta])
    result = pd.DataFrame(
        trials, columns=["outer_fold", "repeat", "fit_rows", "valid_rows", "max_change"]
    )
    assert len(result) == 100 and result.max_change.max() == 0
    return result


def verify(data, out):
    data = Path(data)
    out = Path(out)
    tr = pd.read_csv(data / "train.csv")
    te = pd.read_csv(data / "test.csv")
    sample = pd.read_csv(data / "sample_submission.csv")
    assert set(tr["index"]).isdisjoint(te["index"])
    frames = {}
    for name in ["A", "B", "AB"]:
        oof = pd.read_csv(out / f"oof_private_{name}.csv")
        assert oof[tr.columns].equals(tr)
        if name != "AB":
            assert oof.groupby("index").fold.nunique().max() == 1
        metrics = pd.read_csv(out / f"metrics_{name}.csv", index_col=0)
        for key in metrics.columns:
            assert abs(roc_auc_score(tr.y, oof[key]) - metrics.loc["overall", key]) < 1e-10
        frames[name] = oof
    for key in metrics.columns:
        avg = (frames["A"][key] + frames["B"][key]) / 2
        np.testing.assert_allclose(avg, frames["AB"][key], atol=1.0e-12, rtol=0.0)
    for tag in ["v7", "v8"]:
        sub = pd.read_csv(out / f"submission_{tag}.csv")
        assert list(sub) == ["task_id", "score"] and len(sub) == 5018
        assert sub.task_id.is_unique and sample.task_id.equals(sub.task_id)
        assert sub.score.between(0, 1).all()
        assert te.merge(sub, on="task_id").groupby("index").score.nunique().max() == 1
        print(tag, sub.score.agg(["min", "max", "mean"]).to_dict())
    print("Check passed")


def pair_breakdown(frame, out):
    """Changes in the shared ROC AUC, decomposed by task of positive and negative rows."""
    y = frame.y.values
    t = frame.label_type.values
    total = (y == 1).sum() * (y == 0).sum()
    rows = []
    for a in sorted(set(t)):
        for b in sorted(set(t)):
            pos = (t == a) & (y == 1)
            neg = (t == b) & (y == 0)

            def hits(key):
                z = frame[key].values
                v = np.sort(z[neg])
                return (
                    0.5
                    * (
                        np.searchsorted(v, z[pos], side="left")
                        + np.searchsorted(v, z[pos], side="right")
                    ).sum()
                )

            delta = hits("v8") - hits("v7")
            rows.append([a, b, pos.sum() * neg.sum(), delta, delta / total])
    table = pd.DataFrame(
        rows, columns=["positive_task", "negative_task", "comparisons", "wins_delta", "auc_delta"]
    )
    assert (
        abs(table.auc_delta.sum() - (roc_auc_score(y, frame.v8) - roc_auc_score(y, frame.v7)))
        < 1.0e-12
    )
    table.to_csv(Path(out) / "pair_breakdown.csv", index=False)
    return table
