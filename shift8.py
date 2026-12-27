"""Can the input features distinguish the two files without IDs or answers?"""

import numpy as np
import pandas as pd
from blocks import scale
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from catboost import CatBoostClassifier


def shift_check(d, b, views):
    # This classifier never contributes to the submitted prediction.
    split = (np.arange(d.N) >= d.n).astype(int)
    z = [
        scale(b[name], keep=False)
        for name in ["x", "flatm", "flatz", "sm", "degree", "degree2", "edge", "ee"]
    ]
    z.extend(scale(views[name], keep=False) for name in ["first", "skew", "typedq"])
    x = np.column_stack(
        [np.column_stack(z)[d.rows], np.eye(4, dtype="f")[d.tasks], d.mult, d.tp]
    ).astype("f")
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=1369)
    pred = np.full(len(x), np.nan)
    results = []
    for k, (tr, va) in enumerate(folds.split(x, split, d.rows), 1):
        assert np.intersect1d(d.rows[tr], d.rows[va]).size == 0
        model = CatBoostClassifier(
            iterations=100,
            depth=4,
            learning_rate=0.07,
            random_seed=k,
            allow_writing_files=False,
            border_count=32,
            thread_count=1,
            rsm=0.10,
            l2_leaf_reg=6,
            verbose=False,
        )
        model.fit(x[tr], split[tr])
        pred[va] = model.predict_proba(x[va])[:, 1]
        results.append((str(k), len(va), roc_auc_score(split[va], pred[va])))
    results.append(("all", len(x), roc_auc_score(split, pred)))
    return pd.DataFrame(results, columns=["fold", "n_rows", "file_auc"])
