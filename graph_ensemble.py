"""MIPT GNN 2026. Четыре компонента и проверка по вершинам."""

# %% setup
import os

for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy.sparse as sp
from scipy.linalg import eigh
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

TASKS = ["label_3", "label_4", "label_5", "label_6"]
MODELS = ["smooth", "variation", "gated", "boost"]
WEIGHTS = np.array([2, 2, 1, 1]) / 6
BASE = ["own", "neighbor", "edge", "second"]


def load_data(folder):
    folder = Path(folder)
    train = pd.read_csv(folder / "train.csv")
    test = pd.read_csv(folder / "test.csv")
    sample = pd.read_csv(folder / "sample_submission.csv")
    assert set(train["index"]).isdisjoint(test["index"])
    assert train.y.isin([0, 1]).all()
    assert test.task_id.is_unique and sample.task_id.is_unique
    assert set(test.task_id) == set(sample.task_id)
    centers = np.union1d(train["index"], test["index"])
    labels = np.full((len(centers), 4), np.nan, np.float32)
    for data in (train, test):
        assert not data.duplicated(["index", "label_type"]).any()
        assert data.label_type.isin(TASKS).all()
        data["row"] = np.searchsorted(centers, data["index"])
        data["task"] = pd.Categorical(data.label_type, categories=TASKS).codes
    labels[train.row, train.task] = train.y
    return train, test, sample, centers, labels


def folds(train):
    y = train.groupby("row").y.max()
    other, first = train_test_split(
        y.index.to_numpy(), test_size=0.2, random_state=402, stratify=y.values
    )
    split = StratifiedKFold(4, shuffle=True, random_state=402)
    holdouts = [first] + [other[va] for _, va in split.split(other, y.loc[other])]
    assert np.array_equal(np.sort(np.concatenate(holdouts)), y.index.to_numpy())
    for va in holdouts:
        yield np.setdiff1d(y.index, va), np.sort(va)


def standard(x, idx=None, clip=3):
    train = x if idx is None else x[idx]
    mu = train.mean(0, dtype=np.float64).astype("f")
    sd = train.std(0, dtype=np.float64).astype("f")
    return ((x - mu) / np.maximum(sd, 1e-5)).clip(-clip, clip).astype("f")


# %% graph
def read_block(file, names, dtype=np.float32):
    table = file.read(columns=names)
    out = np.empty((table.num_rows, len(names)), dtype)
    for k in range(len(names)):
        out[:, k] = table.column(k).to_numpy(zero_copy_only=False)
    return out


def normalize(a):
    a = a.tocsr()
    d = np.asarray(a.sum(1)).ravel()
    a.data /= np.repeat(np.maximum(d, 1e-12), np.diff(a.indptr))
    return a


def build_graph(folder, centers):
    nodes = pq.ParquetFile(Path(folder) / "df_nodes.parquet")
    edges = pq.ParquetFile(Path(folder) / "df_edges.parquet")
    ids = pd.Index(read_block(nodes, ["index"], np.int64)[:, 0])

    def pos(index, values):
        idx = index.get_indexer(values)
        assert np.all(idx >= 0)
        return idx.astype(np.int32)

    roots = pos(ids, centers)
    source, dest = read_block(edges, ["index1", "index2"], np.int64).T
    u, v = pos(ids, source), pos(ids, dest)
    n, m = len(ids), len(roots)
    del source, dest, ids
    din = np.bincount(v, minlength=n)
    dout = np.bincount(u, minlength=n)
    background = np.setdiff1d(np.flatnonzero(din), roots)
    active = np.r_[roots, background].astype(np.int32)
    loc = np.full(n, -1, np.int32)
    loc[active] = np.arange(len(active))
    rid = loc[v]
    take = np.flatnonzero(rid < m)
    ix = np.argsort(rid[take], kind="stable")
    take = take[ix]
    row = rid[take]
    col = loc[u[take]]
    assert col.min() >= 0
    print(
        f"Граф · {n:,} вершин, {len(u):,} рёбер, {m:,} целей, {len(background):,} фоновых",
        flush=True,
    )
    A = normalize(sp.csr_matrix((np.ones(len(u), "f"), (rid, u)), shape=(len(active), n)))
    P = normalize(sp.csr_matrix((np.ones(len(row), "f"), (row, col)), shape=(m, len(active))))
    Q = (P @ A).tocsr()
    # Нулевой вес только у путей с возвратом в ту же самую вершину.
    Q.data[Q.indices == np.repeat(roots, np.diff(Q.indptr))] = 0
    Q.eliminate_zeros()
    Q = normalize(Q)
    assert np.allclose(np.asarray(Q.sum(1)).ravel(), (np.diff(Q.indptr) > 0), atol=1e-5)
    print("Два шага ·", Q.nnz, "пар, пустых строк", (np.diff(Q.indptr) == 0).sum(), flush=True)
    cols = [c for c in nodes.schema_arrow.names if c.startswith("node_feature_")]
    x, means, second = [], [], []
    for k in range(0, len(cols), 12):
        b = read_block(nodes, cols[k : k + 12])
        mu = np.nanmean(b, 0, dtype=np.float64).astype("f")
        sd = np.nanstd(b, 0, dtype=np.float64).astype("f")
        b -= mu
        b /= np.maximum(sd, 1e-6)
        np.nan_to_num(b, copy=False)
        x.append(b[active])
        means.append(A @ b)
        second.append(Q @ b)
        del b
    del A, Q
    x = np.hstack(x)
    means = np.hstack(means)
    second = np.hstack(second)
    degree = np.log1p(np.stack([din[active], dout[active]], 1)).astype("f")
    own = np.hstack([x[:m], degree[:m]])
    neighbor = np.hstack([means[:m], P @ degree])
    edge_names = [c for c in edges.schema_arrow.names if c.startswith("edge_feature_")]
    edge_attr = np.hstack(
        [read_block(edges, edge_names[k : k + 8])[take] for k in range(0, len(edge_names), 8)]
    )
    np.nan_to_num(edge_attr, copy=False)
    agg = normalize(
        sp.csr_matrix((np.ones(len(row), "f"), (row, np.arange(len(row)))), shape=(m, len(row)))
    )
    edge = agg @ edge_attr
    print("Базовые блоки", [a.shape for a in (own, neighbor, edge, second)], flush=True)
    # Спектральная задача только на фоновых вершинах. Меток здесь нет.
    a = x[m:] - x[m:].mean(0, dtype=np.float64).astype("f")
    b = means[m:] - means[m:].mean(0, dtype=np.float64).astype("f")
    cov = a.T @ a / len(a)
    cross = a.T @ b / len(a)
    ev, vec = eigh((cross + cross.T) * 0.5, cov + 0.25 * np.eye(x.shape[1]))
    order = np.argsort(-np.abs(ev))[:48]
    ev, vec = ev[order], vec[:, order].astype("f")
    # Фиксируем знаки собственных векторов для повторных прогонов.
    vec *= np.sign(vec[np.argmax(abs(vec), axis=0), np.arange(len(ev))])
    own_p, neighbor_p, second_p = x[:m] @ vec, means[:m] @ vec, second @ vec
    spread = np.sqrt(np.maximum(0, P @ ((x @ vec[:, :24]) ** 2) - neighbor_p[:, :24] ** 2))
    dev = np.abs(own_p[:, :24] - neighbor_p[:, :24])
    print("Собственные значения", ev[:8].round(4), ev[-1].round(4), flush=True)
    return dict(
        own=own,
        neighbor=neighbor,
        second=second,
        edge=edge,
        projection=np.hstack([own_p, neighbor_p, second_p]),
        variation=np.hstack([spread, dev]),
        eigen=ev.astype("f"),
        x=x,
        row=row,
        col=col,
        attrs=edge_attr,
        centers=centers,
    )


# %% neural
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(1)


def mlp_input(f, tr, name):
    weights = {"smooth": (1.0, 0.50, 0.60, 0.40, 1.55), "variation": (0.75, 0.28, 0.45, 0.25, 2.0)}[
        name
    ]
    blocks = [standard(f[key], tr) * w for key, w in zip(BASE, weights)]
    projection = standard(f["projection"], tr) * weights[-1]
    if name == "variation":
        magnitudes = np.abs(f["eigen"])
        projection *= np.tile(np.sqrt(magnitudes / magnitudes.max()), 3)
        blocks.append(0.72 * standard(f["variation"], tr))
    return np.hstack(blocks + [projection])


def make_mlp(width):
    return nn.Sequential(
        nn.Dropout(0.23),
        nn.Linear(width, 192, bias=False),
        nn.BatchNorm1d(192),
        nn.SiLU(),
        nn.Dropout(0.45),
        nn.Linear(192, 64, bias=False),
        nn.BatchNorm1d(64),
        nn.SiLU(),
        nn.Dropout(0.35),
        nn.Linear(64, 5),
    )


def base_logits(y, tr):
    rate = np.nanmean(y[tr], axis=0).clip(1.0e-5, 1 - 1.0e-5)
    return np.log(rate / (1 - rate)).astype("f")


def neural(f, labels, tr, predict, name, device, seeds=None):
    gated = name == "gated"
    seeds = seeds or (5 if gated else 10)
    if gated:
        graph = PackedEdges(f, tr, device)
    else:
        x = torch.as_tensor(mlp_input(f, tr, name), device=device)
    y = torch.as_tensor(labels, device=device)
    valid = torch.isfinite(y)
    truth = torch.nan_to_num(y)
    bias = torch.as_tensor(base_logits(labels, tr), device=device)
    ids = torch.as_tensor(tr, device=device, dtype=torch.long)
    to_predict = torch.as_tensor(predict, device=device, dtype=torch.long)
    first, last = (3, 6) if gated else (2, 4)
    predictions = []
    for seed in range(seeds):
        torch.manual_seed(2741 + 100 * MODELS.index(name) + seed)
        model = (Gated(graph) if gated else make_mlp(x.shape[1])).to(device)
        opt = torch.optim.AdamW(
            model.parameters(), lr=0.003 if gated else 0.0035, weight_decay=0.035
        )

        def logits(idx):
            z = model(idx) if gated else model(torch.index_select(x, 0, idx))
            return bias + z[:, :1] + 0.5 * z[:, 1:]

        for epoch in range(1, last + 1):
            model.train()
            perm = ids[torch.randperm(len(ids), device=device)]
            for idx in perm.split(512):
                opt.zero_grad(set_to_none=True)
                losses = F.binary_cross_entropy_with_logits(
                    logits(idx), truth[idx], reduction="none"
                )
                mask = valid[idx]
                loss = (losses * mask).sum() / mask.sum()
                loss.backward()
                opt.step()
            if epoch >= first:
                model.eval()
                with torch.no_grad():
                    p = torch.cat([logits(idx) for idx in to_predict.split(1024)]).sigmoid()
                    predictions.append(p.cpu().numpy())
    return np.mean(predictions, axis=0, dtype=np.float64)


# %% evaluate
def do_component(name, f, train, test, labels, device="cpu", full=False, seeds=None):
    start = time.monotonic()
    test_ids = np.unique(test.row)
    splits = [(np.unique(train.row), np.array([], dtype=int))] if full else list(folds(train))
    oof = np.full(len(train), np.nan)
    test_pred = np.zeros(len(test))
    for k, (tr, va) in enumerate(splits, 1):
        ids = np.r_[va, test_ids]
        assert not np.intersect1d(tr, ids).size
        p = (
            boost(f, labels, tr, ids, seeds)
            if name == "boost"
            else neural(f, labels, tr, ids, name, device, seeds)
        )
        assert np.isfinite(p).all() and p.shape == (len(ids), 4)
        scores = np.full_like(labels, np.nan, dtype=np.float64)
        scores[ids] = p
        test_pred += scores[test.row, test.task] / len(splits)
        msg = "полная выборка"
        if len(va):
            idx = train.row.isin(va).to_numpy()
            oof[idx] = scores[train.row[idx], train.task[idx]]
            msg = f"фолд {k} · {roc_auc_score(train.y[idx], oof[idx]):.6f}"
        print(f"{name} · {msg} · {time.monotonic() - start:.1f} с", flush=True)
    if not full:
        print(f"{name} · OOF {roc_auc_score(train.y, oof):.6f}", flush=True)
    return oof, test_pred


# %% gated
class PackedEdges:
    """Соседи каждой вершины занимают непрерывный диапазон в списке рёбер."""

    def __init__(self, f, tr, device):
        def tensor(a):
            return torch.as_tensor(np.ascontiguousarray(a), device=device)

        m = len(f["own"])
        self.x = tensor(f["x"].clip(-4, 4))
        aux = np.hstack(
            [standard(f[k], tr) for k in ["neighbor", "edge", "second"]]
            + [standard(f["own"][:, [0, -2, -1]], tr)]
        )
        self.aux = tensor(aux)
        self.e = tensor(standard(f["attrs"], np.isin(f["row"], tr)))
        counts = np.bincount(f["row"], minlength=m)
        assert np.all(np.diff(f["row"]) >= 0)
        self.counts = tensor(counts)
        self.starts = tensor(counts.cumsum() - counts)
        self.pos = torch.arange(int(counts.max()), device=device)
        self.col = tensor(f["col"].astype("int64"))

    def gather(self, idx):
        mask = self.pos[None, :] < self.counts[idx, None]
        batch, offsets = mask.nonzero(as_tuple=True)
        edges = self.starts[idx][batch] + offsets
        return batch, self.col[edges], torch.index_select(self.e, 0, edges)


class Gated(nn.Module):
    def __init__(self, graph):
        super().__init__()
        self.graph = graph
        self.encoder = nn.Sequential(nn.Linear(graph.x.shape[1], 96), nn.SiLU())
        self.gate = nn.Sequential(nn.Linear(44, 16), nn.SiLU(), nn.Linear(16, 1), nn.Sigmoid())
        self.aux = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(graph.aux.shape[1], 64, bias=False),
            nn.BatchNorm1d(64),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.BatchNorm1d(256),
            nn.Dropout(0.38),
            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Dropout(0.4),
            nn.Linear(64, 5),
        )

    def forward(self, idx):
        g = self.graph
        batch, src, attr = g.gather(idx)
        target = self.encoder(torch.index_select(g.x, 0, idx))
        messages = self.encoder(torch.index_select(g.x, 0, src))
        weights = self.gate(attr)
        pooled = torch.zeros_like(target).index_add_(0, batch, weights * messages)
        mass = weights.new_zeros((len(idx), 1)).index_add_(0, batch, weights)
        auxiliary = self.aux(torch.index_select(g.aux, 0, idx))
        return self.head(torch.cat([target, pooled / mass.clamp_min(1.0e-6), auxiliary], dim=1))


# %% boost
def boost(f, labels, tr, ids, seeds=None):
    from catboost import CatBoostClassifier, Pool

    features = np.hstack([f[key] for key in BASE])
    offset = base_logits(labels, tr)
    one_hot = np.eye(4, dtype="f")

    def design(nodes, tasks):
        return np.hstack([features[nodes], one_hot[tasks]])

    rows, tasks = np.where(np.isfinite(labels[tr]))
    idx = tr[rows]
    pool = Pool(design(idx, tasks), labels[idx, tasks], baseline=offset[tasks])
    x_pred = design(np.repeat(ids, 4), np.tile(np.arange(4), len(ids)))
    predictions = []
    for seed in range(seeds or 3):
        model = CatBoostClassifier(
            iterations=160,
            depth=4,
            learning_rate=0.065,
            grow_policy="SymmetricTree",
            leaf_estimation_method="Newton",
            leaf_estimation_iterations=1,
            l2_leaf_reg=4,
            feature_border_type="Median",
            border_count=32,
            loss_function="Logloss",
            bootstrap_type="Bernoulli",
            subsample=0.85,
            rsm=0.35,
            random_strength=0.75,
            random_seed=670 + seed,
            thread_count=1,
            verbose=False,
            allow_writing_files=False,
        )
        model.fit(pool)
        raw = model.predict(x_pred, prediction_type="RawFormulaVal", thread_count=1)
        predictions.append(expit(raw.reshape(-1, 4) + offset))
    return np.mean(predictions, axis=0)


# %% outputs
def submit_frame(test, sample, p):
    scores = pd.Series(p, index=test.task_id)
    sub = sample[["task_id"]].copy()
    sub["score"] = sub.task_id.map(scores)
    assert list(sub) == ["task_id", "score"] and sub.task_id.equals(sample.task_id)
    assert np.isfinite(sub.score).all() and sub.score.between(0, 1).all()
    return sub


def metrics(oof, names):
    def auc(frame):
        return {key: roc_auc_score(frame.y, frame[key]) for key in names}

    rows = {"OOF": auc(oof)}
    rows.update({f"fold_{k}": auc(g) for k, g in oof.groupby("fold")})
    rows.update({name: auc(g) for name, g in oof.groupby("label_type")})
    return pd.DataFrame.from_dict(rows, orient="index")


def save_result(output, train, test, sample, parts, full):
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    tag = "full" if full else "cv"
    pred = np.column_stack([parts[name][1] for name in MODELS])
    assert np.isfinite(pred).all() and np.all((0 <= pred) & (pred <= 1))
    frame = test[["task_id"]].copy()
    frame[MODELS] = pred
    frame["score"] = pred @ WEIGHTS
    frame.to_csv(output / f"components_{tag}.csv", index=False)
    sub = submit_frame(test, sample, frame.score.to_numpy())
    sub.to_csv(output / f"submission_v3_{tag}.csv", index=False)
    print(tag, "· строк", len(sub), "· средний прогноз", round(sub.score.mean(), 6))
    if full:
        return sub, None
    oof = train[["index", "label_type", "y"]].copy()
    fold = np.zeros(len(train), dtype=int)
    for k, (_, va) in enumerate(folds(train), 1):
        fold[train.row.isin(va)] = k
    oof["fold"] = fold
    assert (fold > 0).all() and oof.groupby("index").fold.nunique().max() == 1
    oof[MODELS] = np.column_stack([parts[name][0] for name in MODELS])
    oof["score"] = oof[MODELS].to_numpy() @ WEIGHTS
    table = metrics(oof, MODELS + ["score"])
    oof.to_csv(output / "oof.csv", index=False)
    table.to_csv(output / "metrics.csv", index_label="subset")
    print(table.round(6).to_string())
    return sub, oof


def run(folder, output="result_v3", mode="both", device="cpu", smoke=False):
    train, test, sample, centers, labels = load_data(folder)
    f = build_graph(folder, centers)
    assert [f[k].shape[1] for k in BASE + ["projection", "variation"]] == [
        247,
        247,
        44,
        245,
        144,
        48,
    ]
    results = {}
    for full in [False, True] if mode == "both" else [mode == "full"]:
        parts = {
            name: do_component(name, f, train, test, labels, device, full, 1 if smoke else None)
            for name in MODELS
        }
        results["full" if full else "cv"] = save_result(output, train, test, sample, parts, full)
    return results


# %% cli
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    parser.add_argument("--output", default="result_v3")
    parser.add_argument("--mode", choices=["cv", "full", "both"], default="both")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--smoke", action="store_true", help="Одна инициализация на компонент")
    args = parser.parse_args()
    run(args.data, args.output, args.mode, args.device, args.smoke)
