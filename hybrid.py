"""Дополнительная многозадачная линейная модель на двух видах графовых признаков."""

from pathlib import Path

import graph_ensemble as ge
import mipt_gnn_v2 as v2
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def transform(x, keep=False):
    """Трансдуктивное преобразование по доступным признакам всех целевых вершин."""
    x = x - np.nanmean(x, axis=0, dtype=np.float64).astype("f")
    sd = np.nanstd(x, axis=0, dtype=np.float64).astype("f")
    if not keep:
        ok = sd > 1.0e-4
        x, sd = x[:, ok], sd[ok]
    return np.ascontiguousarray(np.nan_to_num(x / np.maximum(sd, 1.0e-4)).clip(-4, 4), dtype="f")


def hybrid_design(features, spectral):
    compact = v2.smaller_blocks(features)
    degree = np.round(np.expm1(features["structure"][:, 0]))

    def shrink(block):
        return (block - np.nanmean(block, axis=0)) * (degree / (degree + 6))[:, None]

    own = compact["self"]
    # Здесь два разных способа обращения с отсутствующими атрибутами соседей.
    local = shrink(np.ascontiguousarray(compact["in"]))
    distant = shrink(compact["two_hops"])
    e = np.abs(spectral["eigen"])
    proj = transform(spectral["projection"], keep=True) * np.tile(np.sqrt(e / e.max()), 3)
    blocks = [
        (own, 1.0),
        (local, 0.19),
        (distant, 0.12),
        (compact["edge_in"], 0.4),
        (compact["structure"], 0.5),
        (features["extra_neighbor_degree"], 0.4),
        (features["extra_edge2_mean"], 0.4),
        (features["extra_edge2_var"], 0.25),
        (features["extra_hop2_std"], 0.12),
        (abs(own - np.nanmedian(own, axis=0)), 0.4),
        (shrink(spectral["neighbor"]), 0.27),
        (shrink(spectral["second"]), 0.24),
        (spectral["variation"], 0.26),
    ]
    return np.column_stack([transform(a) * w for a, w in blocks] + [proj * 0.55])


def spectral_lr(train, test, features, spectral):
    design = hybrid_design(features, spectral)
    rows = np.r_[train.row, test.row]
    tasks = np.r_[train.task, test.task].astype(int)
    target = train.y.to_numpy(dtype=np.float32)
    n = len(train)
    x = np.column_stack([design[rows], np.full(len(rows), 3.0, "f")])
    embedding = np.column_stack([np.ones(len(rows)), 0.5 * np.eye(4)[tasks]]).astype("f")
    result = np.zeros(len(rows))
    for tr, va in ge.folds(train):
        fit = np.flatnonzero(train.row.isin(tr))
        val = np.flatnonzero(train.row.isin(va))
        prior = v2.task_bias(tasks[fit], target[fit])[tasks]
        X, T, y, b = x[fit], embedding[fit], target[fit], prior[fit]

        def objective(w):
            z = ((X @ w.astype("f").reshape(-1, 5)) * T).sum(1) + b
            loss = np.sum(np.logaddexp(0, z) - z * y, dtype=np.float64) + 0.5 * 225 * (w @ w)
            gradient = (X.T @ (T * (expit(z) - y)[:, None])).ravel() + 225 * w
            return loss, gradient

        sol = minimize(
            objective,
            np.zeros(5 * x.shape[1]),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 40, "ftol": 3e-7},
        )
        assert np.isfinite(sol.fun)
        coeff = sol.x.astype("f").reshape(-1, 5)
        p = expit(((x @ coeff) * embedding).sum(1) + prior)
        result[val] = p[val]
        result[n:] += p[n:] / 5
    # Все задачи одной вершины всегда относятся к одной и той же выборке.
    merged = v2.smooth_by_node(result, rows)
    return merged[:n], merged[n:]


def sign_predictions(train, test, f):
    """Четыре инициализации нелинейной модели из эксперимента A версии v2."""
    n = len(train)
    rows = np.r_[train.row, test.row].astype(np.int32)
    tasks = np.r_[train.task, test.task].astype(int)
    y = train.y.to_numpy(np.float32)
    blocks = v2.enhanced_blocks(f)
    weights = dict(
        v2.FILTERS[0],
        extra_edge2_var=0.15,
        extra_edge2_mean=0.4,
        extra_hop2_std=0.09,
        extra_neighbor_degree=0.4,
        abs_self=0.35,
    )
    predictions = np.zeros((len(rows), 4))
    for k, (tr, va) in enumerate(v2.node_splits(train), 1):
        bias = v2.task_bias(tasks[tr], y[tr])
        norm = v2.normalize_blocks(blocks, rows, tr)
        x = np.hstack([norm[name] * w for name, w in weights.items()])
        for i in range(4):
            seed = 97 + 47 * i + 3 * k
            p = v2.fit_gnn(
                x, tasks, y, tr, bias, seed, 0.3 + 0.12 * (i % 2), 0.50 + 0.25 * (i // 2), False
            )
            predictions[va, i] = p[va]
            predictions[n:, i] += p[n:] / 5
    merged = v2.smooth_by_node(predictions.mean(1), rows)
    return merged[:n], merged[n:]


def combine(output, train, test, sample, v2_pair, v3_pair, lr_pair, sign_pair):
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    names = ["v2", "v3", "spectral_lr", "sign", "hybrid"]
    frames = []
    for i, data in enumerate([train, test]):
        frame = data[["index", "label_type", "y"] if i == 0 else ["task_id"]].copy()
        frame["v2"], frame["v3"] = v2_pair[i], v3_pair[i]
        frame["spectral_lr"], frame["sign"] = lr_pair[i], sign_pair[i]
        gnn = v2.smooth_by_node(np.asarray(v3_pair[i]), data["row"])
        frame["hybrid"] = (
            0.30 * frame.v2 + 0.30 * frame.spectral_lr + 0.20 * frame.sign + 0.20 * gnn
        )
        assert np.isfinite(frame[names]).all().all() and frame[names].min().min() >= 0
        assert frame[names].max().max() <= 1
        frames.append(frame)
    oof, predictions = frames
    for fold, (_, va) in enumerate(ge.folds(train), 1):
        oof.loc[train.row.isin(va), "fold"] = fold
    oof["fold"] = oof.fold.astype(int)
    assert oof.groupby("index").fold.nunique().max() == 1
    table = ge.metrics(oof, names)
    table["delta_v2"] = table.hybrid - table.v2
    table["delta_v3"] = table.hybrid - table.v3
    table.to_csv(output / "comparison.csv", index_label="subset")
    oof.to_csv(output / "hybrid_oof.csv", index=False)
    predictions.to_csv(output / "hybrid_components.csv", index=False)
    sub = ge.submit_frame(test, sample, predictions.hybrid.to_numpy())
    sub.to_csv(output / "submission_v3_plus.csv", index=False)
    print(table.round(6).to_string())
    return sub, oof


def run_hybrid(folder, output="result_v3", device="cpu"):
    train, test, sample, centers, labels = ge.load_data(folder)
    g = ge.build_graph(folder, centers)
    parts = {name: ge.do_component(name, g, train, test, labels, device) for name in ge.MODELS}
    sub3, oof3 = ge.save_result(output, train, test, sample, parts, False)
    p3 = sub3.set_index("task_id").loc[test.task_id, "score"].to_numpy()
    spectral = {key: g[key] for key in ["eigen", "projection", "variation", "neighbor", "second"]}
    del g
    f = v2.graph_features(Path(folder), centers)
    oof2, p2 = v2.cross_validate(train, test, centers, f)
    assert oof2.fold.equals(oof3.fold)
    lr = spectral_lr(train, test, f, spectral)
    sign = sign_predictions(train, test, f)
    return combine(
        output,
        train,
        test,
        sample,
        (oof2.score.to_numpy(), p2),
        (oof3.score.to_numpy(), p3),
        lr,
        sign,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    parser.add_argument("--output", default="result_v3")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()
    run_hybrid(args.data, args.output, args.device)
