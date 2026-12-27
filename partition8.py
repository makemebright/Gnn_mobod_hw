"""Fresh grouped split, no y in the assignment to folds."""

import numpy as np
from copy import copy
from sklearn.model_selection import StratifiedGroupKFold


def extra_partition(d, seed=71123):
    groups = d.rows[: d.n]
    assignment = np.zeros(d.N, int)
    strata = (d.tasks * 2 + d.tp)[: d.n]
    for k, (tr, va) in enumerate(
        StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(
            groups, strata, groups
        ),
        1,
    ):
        assert not np.intersect1d(groups[tr], groups[va]).size
        assignment[va] = k
    assert np.all(assignment[: d.n] > 0)
    g = copy(d)
    g.split = lambda seed=seed: assignment.copy()
    return g
