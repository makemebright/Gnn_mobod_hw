"""MIPT GNN 2026 · Воспроизводимое сравнение моделей v1 и v2."""

# %% imports
import os

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import shutil
import zipfile
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy.sparse as sp
import torch
from catboost import CatBoostClassifier, Pool
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn

BLOCK = 12
TASKS = ["label_3", "label_4", "label_5", "label_6"]
FILES = ["df_nodes.parquet", "df_edges.parquet", "train.csv", "test.csv", "sample_submission.csv"]
KEY = ["index", "label_type"]


# %% input
def data_directory(path=None):
    """Ищем распакованные файлы или извлекаем только пять файлов из архива."""
    if path is None:
        candidates = [
            Path("."),
            Path("data"),
            Path("mipt-gnn-2026"),
            Path("/content"),
            Path("/content/data"),
        ]
        kaggle = Path("/kaggle/input")
        if kaggle.is_dir():
            candidates.extend(f.parent for f in kaggle.rglob(FILES[0]))
        for folder in candidates:
            if all((folder / f).is_file() for f in FILES):
                return folder
        path = next(
            (p / "mipt-gnn-2026.zip" for p in candidates if (p / "mipt-gnn-2026.zip").is_file()),
            None,
        )
        if path is None:
            raise FileNotFoundError(
                "Подключите mipt-gnn-2026 через Add Input "
                "или задайте путь к папке с данными или ZIP."
            )
    path = Path(path).expanduser()
    if path.is_file() and zipfile.is_zipfile(path):
        dest = Path.cwd() / "data_mipt_extracted"
        dest.mkdir(exist_ok=True)
        with zipfile.ZipFile(path) as archive:
            for name in FILES:
                items = [f for f in archive.infolist() if Path(f.filename).name == name]
                if len(items) != 1:
                    raise ValueError(f"В архиве ожидается ровно один файл {name}")
                with archive.open(items[0]) as src, (dest / name).open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=2**20)
        return dest
    missing = [f for f in FILES if not (path / f).is_file()]
    if missing:
        raise FileNotFoundError(f"В {path} не найдены {missing}")
    return path


def read_labels(source):
    def csv(name):
        if isinstance(source, Path):
            return source / (name + ".csv")
        return StringIO(str(source[name]))

    train = pd.read_csv(csv("train"), usecols=KEY + ["y"])
    test = pd.read_csv(csv("test"), dtype={"task_id": str})
    sample = pd.read_csv(csv("sample_submission"), dtype={"task_id": str})
    for frame in (train, test):
        if frame[KEY].isna().any().any() or frame.duplicated(KEY).any():
            raise ValueError("Нужны уникальные пары (index, label_type) без пропусков")
        if not frame.label_type.isin(TASKS).all():
            raise ValueError("Неизвестный label_type")
    if not train.y.isin([0, 1]).all() or train["index"].isin(test["index"]).any():
        raise ValueError("Проверьте бинарность y и пересечение train с test")
    for frame in (sample, test):
        if frame.task_id.isna().any() or not frame.task_id.is_unique:
            raise ValueError("Неверные task_id")
    if set(sample.task_id) != set(test.task_id):
        raise ValueError("Наборы task_id в test и sample_submission различаются")
    print(train.groupby("label_type").y.agg(["count", "sum", "mean"]).round(4))
    return train, test, sample


# %% helpers
def matrix(file, columns, dtype=np.float32):
    table = file.read(columns=columns)
    result = np.empty((table.num_rows, len(columns)), dtype=dtype)
    for j in range(len(columns)):
        result[:, j] = table.column(j).to_numpy(zero_copy_only=False)
    if dtype == np.float32:
        result[~np.isfinite(result)] = np.nan
    return result


def feature_blocks(file, prefix, width):
    names = [name for name in file.schema_arrow.names if name.startswith(prefix)]
    if not names:
        raise ValueError(f"Нет столбцов {prefix}*")
    for start in range(0, len(names), width):
        yield matrix(file, names[start : start + width])


def positions(ids, values):
    pos = ids.get_indexer(values)
    if (pos < 0).any():
        raise ValueError("Вершина отсутствует в df_nodes.parquet")
    return pos.astype(np.int32)


def divide(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan), where=b > 0)


def moments(adj, x, mask):
    """Среднее и стандартное отклонение по известным значениям каждого признака."""
    count = adj @ mask
    mean = divide(adj @ x, count)
    var = divide(adj @ (x * x), count) - mean**2
    return mean, np.sqrt(np.maximum(var, 0))


def edge_summary(values, groups, n):
    # -1 обозначает ребро, у которого нужный конец не входит в набор целей.
    by_vertex = pd.DataFrame(values).groupby(groups, sort=False)
    result = by_vertex.agg(["mean", "std", "min", "max", "sum"])
    return result.reindex(range(n)).to_numpy(dtype=np.float32)


# %% graph
def graph_features(folder, centers):
    nodes = pq.ParquetFile(folder / "df_nodes.parquet")
    edges = pq.ParquetFile(folder / "df_edges.parquet")
    ids = pd.Index(matrix(nodes, ["index"], np.int64)[:, 0])
    rows = positions(ids, centers)
    src, dst = matrix(edges, ["index1", "index2"], np.int64).T
    src, dst = positions(ids, src), positions(ids, dst)
    n, m = len(ids), len(rows)
    del ids
    print(f"Граф: {n:,} вершин, {len(src):,} рёбер, {m:,} целевых вершин", flush=True)

    # A[v, u] — число рёбер u → v. Индексы в матрице соответствуют строкам Parquet.
    adj = sp.csr_matrix((np.ones(len(src), np.float32), (dst, src)), shape=(n, n))
    incoming = adj[rows]
    outgoing = adj.T.tocsr()[rows]
    root_id = np.full(n, -1, dtype=np.int32)
    root_id[rows] = np.arange(m)
    groups = {"in": root_id[dst], "out": root_id[src]}
    # В дополнение к v1 берём статистики рёбер, входящих в ближайших соседей.
    neighbors = np.unique(incoming.indices)
    one = incoming[:, neighbors].tocsr()
    outer = adj[neighbors].copy()
    # На втором шаге для оценки разброса исключаем целевые вершины,
    # в том числе возврат по обратному ребру к самой цели.
    outer.data[root_id[outer.indices] >= 0] = 0
    outer.eliminate_zeros()
    local = np.full(n, -1, np.int32)
    local[neighbors] = np.arange(len(neighbors))
    idx = np.flatnonzero(local[dst] >= 0)
    to_neighbor = sp.csr_matrix(
        (np.ones(len(idx), np.float32), (local[dst[idx]], idx)), shape=(len(neighbors), len(dst))
    )
    d2 = np.asarray(to_neighbor.sum(1)).ravel()
    count = np.asarray(one.sum(1))
    degree_stats = np.column_stack(
        [d2, np.log(np.maximum(1, d2)), d2 == 15, d2 == 1, d2 < 5]
    ).astype(np.float32)
    extra = {
        "neighbor_degree": [divide(one @ degree_stats, count)],
        "edge2_mean": [],
        "edge2_var": [],
        "hop2_std": [],
    }
    del src, dst, root_id, local, neighbors, idx, degree_stats
    directions = {k: a for k, a in [("in", incoming), ("out", outgoing)] if a.nnz}

    # Две цели связаны через общего соседа. Используем только их признаки, без y.
    inc = incoming + outgoing
    inc.data.fill(1)
    degree = np.bincount(inc.indices, minlength=n)
    shared = inc[:, degree > 1].tocsr()
    num_shared = np.diff(shared.indptr).astype(np.float32)[:, None]
    d_in = np.asarray(adj.sum(axis=1)).ravel()
    d_out = np.asarray(adj.sum(axis=0)).ravel()
    topology = np.column_stack(
        [np.log1p(d_in), np.log1p(d_out), (d_in + d_out) == 1, np.log1p(degree)]
    ).astype(np.float32)
    parts = {"structure": [topology[rows], np.log1p(num_shared)]}
    for key, a in directions.items():
        degree_local = np.asarray(a.sum(axis=1))
        parts["structure"].extend(
            [np.log1p(np.diff(a.indptr))[:, None], divide(a @ topology, degree_local)]
        )
    del topology, degree, inc, d_in, d_out
    # Если у всех входящих соседей нет входящих рёбер, второй шаг пуст.
    has_two_hops = incoming.nnz and np.any(np.diff(adj.indptr)[incoming.indices])
    for values in feature_blocks(nodes, "node_feature_", BLOCK):
        root = values[rows]
        parts.setdefault("self", []).append(root)
        mask = np.isfinite(values).astype(np.float32)
        values[mask == 0] = 0
        for key, a in directions.items():
            mean, std = moments(a, values, mask)
            parts.setdefault("neighbors_" + key, []).extend([mean, std])
        if has_two_hops:
            # Среднее по соседям от их средних. Пустые окрестности пропускаем.
            step = divide(adj @ values, adj @ mask)
            valid = np.isfinite(step).astype(np.float32)
            step[valid == 0] = 0
            parts.setdefault("two_hops", []).append(divide(incoming @ step, incoming @ valid))
            del step, valid
            mu = divide(outer @ values, outer @ mask)
            valid = np.isfinite(mu).astype(np.float32)
            mu[valid == 0] = 0
            extra["hop2_std"].append(moments(one, mu, valid)[1])
            del mu, valid
        if shared.nnz:
            # B Bᵀ без диагонали. Не строим потенциально плотную матрицу m × m.
            def via_shared(matrix, x):
                return matrix @ (matrix.T @ x) - num_shared * x

            parts.setdefault("shared", []).append(
                divide(via_shared(shared, values[rows]), via_shared(shared, mask[rows]))
            )
        del values, mask
    del adj, incoming, outgoing, shared, outer
    for values in feature_blocks(edges, "edge_feature_", BLOCK):
        for key in directions:
            parts.setdefault("edges_" + key, []).append(edge_summary(values, groups[key], m))
        avg = divide(to_neighbor @ values, d2[:, None])
        avg[~np.isfinite(avg)] = 0
        mean = divide(one @ avg, count)
        extra["edge2_mean"].append(mean)
        extra["edge2_var"].append(divide(one @ (avg**2), count) - mean**2)
    if not has_two_hops:
        raise ValueError("Для v2 ожидается граф с входящими путями длины два")
    parts.update({"extra_" + name: arrays for name, arrays in extra.items()})
    result = {k: np.ascontiguousarray(np.hstack(v), dtype=np.float32) for k, v in parts.items()}
    print("Признаки по блокам:", {k: v.shape[1] for k, v in result.items()}, flush=True)
    return result


# %% prepare
def prepare(data=None, cache=None):
    if data and Path(data).suffix == ".npz":
        with np.load(data, allow_pickle=False) as z:
            train, test, sample = read_labels(z)
            centers = z["centers"]
            features = {key[2:]: z[key] for key in z.files if key.startswith("x_")}
        if not np.array_equal(centers, np.union1d(train["index"], test["index"])):
            raise ValueError("Набор вершин в кэше не совпадает с CSV")
    else:
        folder = data_directory(data)
        train, test, sample = read_labels(folder)
        centers = np.union1d(train["index"], test["index"])
        features = graph_features(folder, centers)
        if cache:
            np.savez_compressed(
                cache,
                centers=centers,
                train=train.to_csv(index=False),
                test=test.to_csv(index=False),
                sample_submission=sample.to_csv(index=False),
                **{"x_" + k: v for k, v in features.items()},
            )
            print(f"Кэш: {cache} ({Path(cache).stat().st_size / 2**20:.1f} МиБ)")
    if "extra_hop2_std" not in features:
        raise ValueError("Нужен кэш версии v2 или исходные данные соревнования")
    return train, test, sample, centers, features


# %% validation
def node_splits(train):
    # Первая проверка воспроизводит индексы из Colab. Ещё четыре покрывают остаток.
    by_node = train.groupby("index", sort=True).y.max()
    other, first = train_test_split(
        by_node.index.to_numpy(), test_size=0.2, random_state=402, stratify=by_node.values
    )
    split = StratifiedKFold(n_splits=4, shuffle=True, random_state=402)
    holdouts = [first] + [other[val] for _, val in split.split(other, by_node.loc[other])]
    for holdout in holdouts:
        is_valid = train["index"].isin(holdout).to_numpy()
        yield np.flatnonzero(~is_valid), np.flatnonzero(is_valid)


def task_bias(task, y):
    """Сглаженный логарифм шансов каждой задачи, оценённый только по train фолда."""
    n = np.bincount(task, minlength=len(TASKS))
    hits = np.bincount(task, weights=y, minlength=len(TASKS))
    return np.log((hits + 1) / (n - hits + 1)).astype(np.float32)


# %% filters
def smaller_blocks(features):
    # В каждом блоке столбцов соседей сначала записаны средние, затем отклонения.
    d = features["self"].shape[1]
    cols = np.concatenate([np.arange(2 * i, 2 * i + min(BLOCK, d - i)) for i in range(0, d, BLOCK)])
    small = {"self": features["self"], "structure": features["structure"]}
    if "two_hops" in features:
        small["two_hops"] = features["two_hops"]
    for key in ["in", "out"]:
        if "neighbors_" + key in features:
            small[key] = features["neighbors_" + key][:, cols]
            # Порядок статистик ребра — mean, std, min, max, sum.
            small["edge_" + key] = features["edges_" + key][:, ::5]
    return small


def normalize_blocks(blocks, rows, train_idx):
    result = {}
    fit = np.unique(rows[train_idx])
    for name, a in blocks.items():
        a = a[:, np.isfinite(a[fit]).any(axis=0)]
        if a.shape[1] == 0:
            continue
        scaler = StandardScaler().fit(a[fit])
        z = scaler.transform(a)[:, scaler.var_ > 1e-8]
        z = np.nan_to_num(z, nan=0.0).clip(-4, 4)
        result[name] = np.ascontiguousarray(z[rows], dtype=np.float32)
    return result


# В первом наборе акцент на входящих рёбрах, во втором учитывается и обратное направление.
FILTERS = [
    {"self": 1.0, "in": 0.35, "two_hops": 0.25, "edge_in": 0.40, "structure": 0.5},
    {
        "self": 1.0,
        "in": 0.30,
        "two_hops": 0.20,
        "edge_in": 0.50,
        "structure": 0.4,
        "edge_out": 0.25,
        "out": 0.12,
    },
]


# %% linear
def fit_sgc(x, tasks, y, tr, bias, penalty, scale):
    """Графовая линейная модель с общими весами и поправкой каждой задачи."""
    x = np.column_stack([x, np.full(len(x), 3.0, np.float32)])
    design = x[tr]
    truth = y[tr]
    kind = np.eye(len(TASKS), dtype=np.float32)[tasks[tr]]
    offset = bias[tasks[tr]]
    outputs = 1 + len(TASKS)

    def loss_and_grad(w):
        scores = design @ w.astype(np.float32).reshape(-1, outputs)
        s = scores[:, 0] + scale * (scores[:, 1:] * kind).sum(1) + offset
        residual = expit(s) - truth
        grad = np.hstack([residual[:, None], scale * kind * residual[:, None]])
        loss = np.logaddexp(0, s).sum(dtype=np.float64) - s @ truth + 0.5 * penalty * (w @ w)
        return loss, (design.T @ grad).ravel() + penalty * w

    result = minimize(
        loss_and_grad,
        np.zeros(x.shape[1] * outputs),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 45, "ftol": 5e-7},
    )
    if not np.isfinite(result.fun):
        raise ArithmeticError("Ошибка оптимизации линейной модели")
    scores = x @ result.x.astype(np.float32).reshape(-1, outputs)
    return expit(scores[:, 0] + scale * scores[np.arange(len(x)), tasks + 1] + bias[tasks])


# %% sign
def fit_gnn(x, tasks, y, tr, bias, seed, dropout, scale, quick):
    """Нелинейный классификатор на заранее вычисленных графовых свёртках."""
    torch.manual_seed(seed)
    xx = torch.from_numpy(x)
    ty = torch.tensor(tasks, dtype=torch.long)
    offset = torch.from_numpy(bias[tasks])
    target = torch.from_numpy(y)
    net = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(x.shape[1], 80, bias=False),
        nn.BatchNorm1d(80),
        nn.ReLU(),
        nn.Dropout(0.55),
        nn.Linear(80, 1 + len(TASKS)),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.05)

    def logits(idx):
        z = net(xx[idx])
        return offset[idx] + z[:, 0] + scale * z[torch.arange(len(idx)), 1 + ty[idx]]

    predictions = []
    for epoch in range(1, (2 if quick else 8) + 1):
        net.train()
        order = torch.as_tensor(tr)[torch.randperm(len(tr))]
        for idx in order.split(512):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(logits(idx), target[idx])
            loss.backward()
            opt.step()
        if epoch % 2 == 0:
            net.eval()
            with torch.no_grad():
                predictions.append(logits(torch.arange(len(x))).sigmoid().numpy())
    return np.mean(predictions, axis=0)


# %% catboost
def fit_boost(x, tasks, y, tr, predict, bias, iterations, seed, threads):
    pool = Pool(x[tr], y[tr], baseline=bias[tasks[tr]])
    model = CatBoostClassifier(
        loss_function="Logloss",
        iterations=iterations,
        learning_rate=0.045,
        depth=5,
        l2_leaf_reg=4,
        rsm=0.20,
        border_count=64,
        random_strength=1.2,
        random_seed=seed,
        thread_count=threads,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(pool)
    # При прогнозе на матрице CatBoost возвращает сумму деревьев без baseline.
    raw = model.predict(x[predict], prediction_type="RawFormulaVal", thread_count=threads)
    return expit(raw + bias[tasks[predict]])


# %% cv
MODELS = ["sgc", "gnn", "catboost"]
WEIGHTS = np.array([0.55, 0.25, 0.20])


def baseline_cv(train, test, centers, features, quick=False, threads=2):
    torch.set_num_threads(1)
    full = pd.concat([train[KEY], test[KEY]], ignore_index=True)
    rows = positions(pd.Index(centers), full["index"])
    tasks = pd.Categorical(full.label_type, categories=TASKS).codes.astype(np.int64)
    y = train.y.to_numpy(dtype=np.float32)
    x_tree = np.hstack(
        [
            np.hstack([v for k, v in features.items() if not k.startswith("extra_")])[rows],
            np.eye(len(TASKS), dtype=np.float32)[tasks],
        ]
    )
    small = smaller_blocks(features)
    test_rows = np.arange(len(train), len(full))
    oof = np.full((len(train), len(MODELS)), np.nan)
    test_preds = []
    fold_id = np.zeros(len(train), dtype=int)
    for k, (tr, va) in enumerate(node_splits(train), 1):
        predict = np.r_[va, test_rows]
        bias = task_bias(tasks[tr], y[tr])
        blocks = normalize_blocks(small, rows, tr)
        linear, neural = [], []
        for j, weights in enumerate(FILTERS[:1] if quick else FILTERS):
            x = np.hstack([blocks[name] * w for name, w in weights.items() if name in blocks])
            linear.append(fit_sgc(x, tasks, y, tr, bias, [180, 240][j], [0.50, 0.45][j]))
            neural.append(
                fit_gnn(x, tasks, y, tr, bias, 53 + k, [0.25, 0.35][j], [0.7, 0.8][j], quick)
            )
        boost = fit_boost(
            x_tree, tasks, y, tr, predict, bias, 30 if quick else 600, 402 + k, threads
        )
        scores = np.column_stack(
            [np.mean(linear, axis=0)[predict], np.mean(neural, axis=0)[predict], boost]
        )
        fold_id[va], oof[va] = k, scores[: len(va)]
        test_preds.append(scores[len(va) :])
        print(
            f"Фолд {k} · {train.iloc[va]['index'].nunique()} вершин · "
            f"ROC AUC v1 {roc_auc_score(y[va], oof[va] @ WEIGHTS):.5f}",
            flush=True,
        )
    if np.isnan(oof).any() or (fold_id == 0).any():
        raise ValueError("Неполное покрытие OOF")
    result = train[KEY + ["y"]].copy()
    result["fold"] = fold_id
    result[MODELS] = oof
    result["score"] = oof @ WEIGHTS
    return result, np.mean(test_preds, axis=0) @ WEIGHTS


# %% improved
def enhanced_blocks(features):
    """Формируем дополнительные признаки без чтения целевых меток."""
    compact = smaller_blocks(features)
    data = {k: np.ascontiguousarray(compact[k]) for k in FILTERS[0]}
    degree = np.round(np.expm1(data["structure"][:, 0]))
    reliability = (degree / (degree + 6))[:, None]
    for key in ("in", "two_hops"):
        x = data[key]
        data[key] = (x - np.nanmean(x, axis=0)) * reliability
    for key in ("self", "in", "two_hops"):
        x = data[key]
        data["abs_" + key] = np.abs(x - np.nanmedian(x, axis=0))
    data.update({k: x for k, x in features.items() if k.startswith("extra_")})
    return data


def fit_enhanced(design, targets, embed, prior, penalty):
    """Общий логит и поправка задачи с L2-регуляризацией."""
    outputs = embed.shape[1]

    def objective(w):
        p = w.astype(np.float32).reshape(-1, outputs)
        s = ((design @ p) * embed).sum(1) + prior
        diff = expit(s) - targets
        loss = (np.logaddexp(0, s) - s * targets).sum(dtype=np.float64)
        grad = (design.T @ (diff[:, None] * embed)).ravel() + penalty * w
        return loss + penalty * (w @ w) * 0.5, grad

    fit = minimize(
        objective,
        np.zeros(design.shape[1] * outputs),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 40, "ftol": 5e-7},
    )
    if not np.isfinite(fit.fun):
        raise ArithmeticError("Ошибка оптимизации модели v2")
    return fit.x.astype(np.float32).reshape(-1, outputs)


def smooth_by_node(p, ids):
    """Объединяем только прогнозы разных задач одной вершины."""
    mean = pd.Series(p).groupby(np.asarray(ids)).transform("mean").to_numpy()
    return 0.25 * p + 0.75 * mean


def refine(train, test, centers, features, base, test_v1):
    if not base[KEY].equals(train[KEY]) or base.groupby("index").fold.nunique().max() != 1:
        raise ValueError("Проверьте строки и разбиение v1 по вершинам")
    blocks = enhanced_blocks(features)
    weights = dict(
        FILTERS[0],
        extra_edge2_var=0.25,
        extra_edge2_mean=0.4,
        extra_hop2_std=0.12,
        extra_neighbor_degree=0.4,
    )
    configs = [
        (dict(weights, abs_self=0.4), 210),
        (dict(weights, abs_self=0.35, abs_in=0.1, abs_two_hops=0.08), 200),
    ]
    full = pd.concat([train[KEY], test[KEY]], ignore_index=True)
    rows = positions(pd.Index(centers), full["index"])
    tasks = pd.Categorical(full.label_type, categories=TASKS).codes.astype(np.int64)
    embed = np.column_stack([np.ones(len(rows)), 0.5 * np.eye(len(TASKS))[tasks]]).astype(
        np.float32
    )
    y = train.y.to_numpy(dtype=np.float32)
    n = len(y)
    result = np.zeros((len(full), len(configs)))
    for k, (tr, va) in enumerate(node_splits(train), 1):
        assert (base.iloc[va].fold == k).all()
        prior = task_bias(tasks[tr], y[tr])[tasks]
        norm = normalize_blocks(blocks, rows, tr)
        for j, (scales, penalty) in enumerate(configs):
            x = np.hstack([norm[name] * w for name, w in scales.items()])
            x = np.column_stack([x, np.full(len(rows), 3.0, np.float32)])
            coeff = fit_enhanced(x[tr], y[tr], embed[tr], prior[tr], penalty)
            proba = expit(((x @ coeff) * embed).sum(1) + prior)
            result[va, j] = proba[va]
            result[n:, j] += proba[n:] / 5
    v1 = np.r_[base.score.to_numpy(), test_v1]
    raw = 0.35 * v1 + 0.65 * result.mean(axis=1)
    final = smooth_by_node(raw, rows)
    oof = base.rename(columns={"score": "v1"}).copy()
    oof[["linear_a", "linear_b"]] = result[:n]
    oof["raw"] = raw[:n]
    oof["score"] = final[:n]
    return oof, final[n:]


def cross_validate(train, test, centers, features, quick=False, threads=2):
    base, test_v1 = baseline_cv(train, test, centers, features, quick, threads)
    return refine(train, test, centers, features, base, test_v1)


def report(oof):
    def auc(frame):
        return {
            key: roc_auc_score(frame.y, frame[key])
            for key in ["v1", "linear_a", "linear_b", "raw", "score"]
        }

    stats = {"OOF": auc(oof)}
    stats.update({f"fold_{k}": auc(g) for k, g in oof.groupby("fold")})
    stats.update({name: auc(g) for name, g in oof.groupby("label_type") if g.y.nunique() == 2})
    table = pd.DataFrame.from_dict(stats, orient="index")
    table["delta"] = table.score - table.v1
    return table


# %% export
def submission_frame(test, sample, predictions):
    scores = pd.Series(predictions, index=test.task_id)
    submit = sample[["task_id"]].copy()
    submit["score"] = submit.task_id.map(scores)
    if not (np.isfinite(submit.score).all() and submit.score.between(0, 1).all()):
        raise ValueError("Ожидается конечная вероятность для каждого task_id")
    return submit


def export_results(output, oof, test, sample, predictions):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    metrics = report(oof)
    submit = submission_frame(test, sample, predictions)
    print(metrics.round(5))
    oof.to_csv(output / "oof.csv", index=False)
    metrics.to_csv(output / "metrics.csv", index_label="subset")
    submit.to_csv(output / "submission_v2.csv", index=False)
    print(f"Сохранено {len(submit)} прогнозов в {(output / 'submission_v2.csv').resolve()}")
    return submit


# %% cli
def run(data=None, output="result_v2", quick=False, threads=2, cache=None):
    train, test, sample, centers, features = prepare(data, cache)
    oof, predictions = cross_validate(train, test, centers, features, quick, threads)
    return export_results(output, oof, test, sample, predictions)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="MIPT GNN 2026")
    parser.add_argument("--data", help="Каталог с данными, mipt-gnn-2026.zip или кэш .npz")
    parser.add_argument("--cache", help="Куда записать признаки и метки, например graph.npz")
    parser.add_argument("--output", default="result_v2", help="Каталог результатов")
    parser.add_argument("--quick", action="store_true", help="Короткий тест всех 5 фолдов")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    run(args.data, args.output, args.quick, args.threads, args.cache)
