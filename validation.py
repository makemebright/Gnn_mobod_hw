"""Split by strong graph components, stratified by task and schema, independent of y."""

from copy import copy

import numpy as np
from context import relations
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold


def components(d):
    pairs = relations(d)
    graph = sum(
        pairs[k] for k in ["direct1", "direct2", "first1", "first2", "second1", "second2", "mixed2"]
    )
    num, cc = connected_components(graph, directed=False)
    print("Components", num, "max size", np.bincount(cc).max())
    return cc


def community_dataset(d, seed=637):
    groups = components(d)[d.rows[: d.n]]
    strata = (d.tasks * 2 + d.tp)[: d.n]
    f = np.zeros(d.N, int)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for k, (tr, va) in enumerate(cv.split(groups, strata, groups), 1):
        assert not set(groups[tr]).intersection(groups[va])
        f[va] = k
    assert (f[: d.n] > 0).all()
    result = copy(d)
    result.calibration_groups = np.r_[groups, np.full(d.N - d.n, -1)]
    result.split = lambda seed=seed: f.copy()
    return result
