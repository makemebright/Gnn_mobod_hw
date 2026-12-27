"""Predict task assignment using only observed types and features, without y."""

import numpy as np
from catboost import CatBoostClassifier
from context import task_graph
from models import design
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold


def task_context(d, b):
    t = d.tasks
    T = np.eye(4, dtype="f")[t]
    x = design(d, b, eb=True)
    # Row counts at connected vertices, split by their task type.
    graphs = task_graph(d)
    extras = {}
    for name, H in graphs.items():
        cnt = H @ T
        total = cnt.sum(1, keepdims=True)
        extras[name] = np.column_stack(
            [
                np.log1p(total),
                (cnt - total * T.mean(0)) / np.sqrt(1 + total),
                (cnt * T).sum(1) / np.sqrt(1 + total[:, 0]),
            ]
        )
    a = np.column_stack(list(extras.values()))
    res = dict(ctx=a)
    g = GroupKFold(5, shuffle=True, random_state=384)
    ridge = np.zeros_like(T)
    cat = np.zeros((len(T), 3), "f")
    for k, (tr, va) in enumerate(g.split(t, groups=d.rows)):
        clf = Ridge(1900).fit(x[tr], T[tr])
        ridge[va] = clf.predict(x[va])
        # Label 6 versus others, then within the two broad groups.
        for j, (lo, hi) in enumerate([(0, 3), (2, 3), (0, 1)]):
            idx = tr[(t[tr] >= lo) & (t[tr] <= hi)]
            clf = CatBoostClassifier(
                iterations=100,
                depth=4,
                learning_rate=0.09,
                l2_leaf_reg=4,
                random_seed=94 + k,
                thread_count=1,
                allow_writing_files=False,
                rsm=0.15,
                border_count=32,
                verbose=False,
            )
            clf.fit(x[idx], (t[idx] == hi).astype(int))
            cat[va, j] = clf.predict(x[va], prediction_type="RawFormulaVal")
        print("Task proxies", k + 1, flush=True)
    return dict(**res, ridge=ridge, cat=cat)
