"""Re-fit the same hybrid base on split B. All repeat rows stay together."""

from pathlib import Path
import numpy as np
import hybrid
from hybrid import ge, v2
from contextlib import contextmanager


@contextmanager
def alternate_folds(d, seed):
    fold = d.split(seed)[: d.n]

    def by_row(train):
        assert np.array_equal(train["index"], d.train["index"])
        for k in range(1, 6):
            yield np.flatnonzero(fold != k), np.flatnonzero(fold == k)

    def by_node(train):
        for tr, va in by_row(train):
            a, c = np.unique(train.row.values[tr]), np.unique(train.row.values[va])
            assert not np.intersect1d(a, c).size
            yield a, c

    old = ge.folds, v2.node_splits
    ge.folds, v2.node_splits = by_node, by_row
    try:
        yield
    finally:
        ge.folds, v2.node_splits = old


def base_model(d, out, seed, graph=None, features=None):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    tr, te, sample, centers, labels = ge.load_data(d.data)
    with alternate_folds(d, seed):
        if graph is None:
            graph = ge.build_graph(d.data, centers)
        parts = {}
        for name in ge.MODELS:
            comp = ge.do_component(name, graph, tr, te, labels, "cpu")
            parts[name] = comp
        sub, oof = ge.save_result(out, tr, te, sample, parts, False)
        spectral = {k: graph[k] for k in ["eigen", "projection", "variation", "neighbor", "second"]}
        del graph
        if features is None:
            features = v2.graph_features(d.data, centers)
        oof2, p2 = v2.cross_validate(tr, te, centers, features, threads=1)
        lr = hybrid.spectral_lr(tr, te, features, spectral)
        sign = hybrid.sign_predictions(tr, te, features)
        p3 = sub.set_index("task_id").loc[te.task_id, "score"].to_numpy()
        return hybrid.combine(
            out, tr, te, sample, (oof2.score.to_numpy(), p2), (oof.score.to_numpy(), p3), lr, sign
        )
