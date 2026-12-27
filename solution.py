"""MIPT GNN 2026. Repeated grouped validation, graph ensemble and CSV export."""

import argparse
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score as auc, log_loss
from threadpoolctl import threadpool_limits

from audit8 import check_changes, size_study, slices
from shift8 import shift_check
from branch8 import branch_views
from schema8 import by_schema
from update8 import make_inputs, extend
from partition8 import extra_partition
from context import Dataset
from network import prep
from blocks import load_raw, build
from views import representation, custom
from consensus import consensus
from matching import find_matches
from assignment import task_context
from nested import nested
from models import design, fit
from tied import channels, tied_cv
from teacher import neighbor_scores
from pathways import path_features
from parts6 import v6_parts
from validation import community_dataset, components
from stability import compare

from repeat7 import base_model
from edges7 import bayes, weighted, order_features
from long7 import extra_graph
from agreement7 import agreement
from recipe7 import innovation
from fusion7 import contrast, predictions
from loworder7 import interactions, trees
from control7 import experiment
from checks7 import isolation, verify, pair_breakdown


def read_base(d, path, seed):
    path = Path(path)

    def read(train, test, name):
        oof = pd.read_csv(path / train)
        pred = pd.read_csv(path / test)
        key = ["index", "label_type", "y"]
        assert d.train[key].equals(oof[key])
        assert np.array_equal(oof.fold, d.split(seed)[: d.n])
        assert pred.task_id.is_unique and set(d.test.task_id) == set(pred.task_id)
        return np.r_[oof[name], pred.set_index("task_id").loc[d.test.task_id, name]]

    return read("hybrid_oof.csv", "hybrid_components.csv", "hybrid"), read(
        "oof.csv", "components_cv.csv", "boost"
    )


def linear_family(d, b, v, order, seed):
    extra = [
        (b["degree2"], 0.43),
        (b["rstd"], 0.22),
        (b["ee"], 0.4),
        (b["ve"], 0.25),
        (b["sz"], 0.12),
        (b["flate"], 0.40),
    ] + bayes(d, b)
    options = {
        "flat": {},
        "weak": {"view": "weak"},
        "sender": {"view": "sender"},
        "self": {"view": "self"},
        "six": {},
        "rank": {"rank": True},
        "rec": {"extra": custom(b, v, "recovered")},
        "cca": {"extra": custom(b, v, "cca")},
        "triangle": {"view": "triangle"},
        "estimated": {"view": "estimated", "extra": [(order, 0.33)]},
        "eb": {"view": "self", "extra": extra},
    }
    lr = {}
    for name, args in options.items():
        lr[name] = fit(d, design(d, b, **args), seed, six=0.8 * (name == "six"))
        print("Logistic", seed, name, flush=True)
    return lr


def measures(d, scores, name, out, seed=None):
    rows = {"overall": np.ones(d.n, dtype=bool)}
    for k in range(4):
        rows["label_" + str(k + 3)] = d.tasks[: d.n] == k
    for k in range(2):
        rows["type_" + str(k)] = d.tp[: d.n] == k
    frame = d.train.copy()
    if seed is not None:
        frame["fold"] = d.split(seed)[: d.n]
        assert frame.groupby("index").fold.nunique().max() == 1
        for k in range(1, 6):
            rows["fold_" + str(k)] = frame.fold.values == k
    results = {}
    for key, p in scores.items():
        assert p.shape == (d.N,) and np.all(np.isfinite(p)) and 0 < p.min() <= p.max() < 1
        frame[key] = p[: d.n]
        results[key] = {k: auc(d.y[ok], p[: d.n][ok]) for k, ok in rows.items()}
        results[key]["log_loss"] = log_loss(d.y, p[: d.n])
    tab = pd.DataFrame(results)
    tab.to_csv(out / ("metrics_" + name + ".csv"), index_label="subset")
    frame.to_csv(out / ("oof_private_" + name + ".csv"), index=False)
    print(name, tab.loc[["overall", "log_loss"]].T.round(6).to_string(), flush=True)
    return frame


def save_csv(d, pred, out, key):
    sample = pd.read_csv(d.data / "sample_submission.csv")
    assert set(sample.task_id) == set(d.test.task_id)
    sub = sample[["task_id"]].copy()
    sub["score"] = sub.task_id.map(pd.Series(pred[d.n :], index=d.test.task_id))
    file = out / ("submission_" + key + ".csv")
    sub.to_csv(file, index=False)
    check = pd.read_csv(file)
    assert list(check) == ["task_id", "score"] and check.task_id.equals(sample.task_id)
    assert check.task_id.is_unique and len(check) == len(d.test) == 5018
    assert check.score.between(0, 1).all()
    assert d.test.merge(check, on="task_id").groupby("index").score.nunique().max() == 1
    print(file.name, "OK", len(check), flush=True)
    return check


def finish(d, A, B, out):
    assert set(A) == set(B)
    ab = {key: (A[key] + B[key]) / 2 for key in A}
    frame = measures(d, ab, "AB", out)
    pair_breakdown(frame, out)
    slices(d, ab["v7"], ab["v8"]).to_csv(out / "slices.csv", index=False)
    size_study(frame).to_csv(out / "size_study.csv", index=False)
    cc = components(d)[d.rows[: d.n]]
    tests = []
    for base, new in [("v5_rank", "v8"), ("v6", "v8"), ("strict", "v8_strict"), ("v7", "v8")]:
        tests.append(dict(reference=base, candidate=new, **compare(frame, cc, [base, new])))
    pd.DataFrame(tests).to_csv(out / "bootstrap.csv", index=False)
    save_csv(d, ab["v7"], out, "v7")
    return save_csv(d, ab["v8"], out, "v8"), frame


def finalize_model(d, scores, addon, base, boost, simple):
    # The community run has a smaller backbone, so uses only shallow trees.
    stump = d.mean(simple[:, 0])
    shift = 0.04 * (logit(stump) - logit(base))
    if boost is not None:
        shift += 0.12 * (logit(d.mean(boost)) - logit(base))
    else:
        shift += 0.12 * (logit(d.mean(simple[:, 1])) - logit(base))
    raw = logit(scores["agreement"])
    cal = logit(scores.pop("v7")) - raw
    scores["interactions"] = d.mean(expit(raw + addon))
    scores["strict"] = d.mean(expit(raw + addon + shift))
    scores["v7"] = d.mean(expit(raw + addon + shift + 0.80 * cal))


def run(
    data="data", output="result_v8", base_a=None, base_b=None, validate=True, study_network=False
):
    torch.set_num_threads(1)
    data = Path(data).resolve()
    out = Path(output).resolve()
    out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix="mipt8_") as cache, threadpool_limits(limits=1):
        prep(data, cache)
        d = Dataset(data, cache)
        bases = {}
        for seed, src in [(402, base_a), (1218, base_b)]:
            if src is None:
                src = out / f"base_{seed}"
                base_model(d, src, seed)
            bases[seed] = read_base(d, src, seed)
        raw = load_raw(d)
        x = raw[0]
        b = build(d, raw, views=("flat", "weak", "sender"))
        order = order_features(d)
        for key in ["estimated", "triangle"]:
            b.update(weighted(d, raw, key, order[key]))
        mismatch = consensus(d, x, raw[1])
        ag = agreement(d, x, raw[1])
        control_source = raw[1] if validate else None
        views8 = branch_views(d, raw)
        del raw
        v = representation(d, x)
        long = extra_graph(d, x)
        views8.update(by_schema(d, x))
        if validate:
            shift_check(d, b, views8).to_csv(out / "file_shift.csv", index=False)
        inputs8 = make_inputs(d, b, ag, long, views8)
        del views8
        a = task_context(d, b)
        near = find_matches(d, b)
        paths = path_features(d, b)
        tied_data = channels(d, b, v, rank=True)
        runs = [(402, "A", d), (1218, "B", d)]
        if validate:
            runs.append((637, "community", community_dataset(d)))
            runs.append((71123, "extra", extra_partition(d)))
        all_scores = {}
        study_logits = {}
        for seed, name, g in runs:
            q = nested(g, design(g, b), seed)
            if study_network and seed in (402, 1218):
                study_logits[seed] = q
            lr = linear_family(g, b, v, order["order"], seed)
            tied = tied_cv(g, tied_data, seed)[:, :3].mean(1)
            base, boost = bases.get(seed, (expit(q[0]), None))
            teacher = neighbor_scores(g, x, seed)
            parts = v6_parts(g, q, near, paths, mismatch, teacher, seed)
            innovations = innovation(g, ag, q, seed)
            signals = contrast(g, b, long, q, seed)
            scores = predictions(g, q, a, lr, tied, base, innovations, signals, parts, seed)
            addon = interactions(g, b, long, q, seed)
            simple = trees(g, b, ag, seed)
            finalize_model(g, scores, addon, base, boost, simple)
            delta8 = extend(g, seed, q, scores, inputs8)
            if validate and seed in (402, 1218):
                audit = check_changes(g, seed, q, inputs8, delta8)
                audit.to_csv(out / f"check_{name}.csv", index=False)
            measures(g, scores, name, out, seed)
            all_scores[name] = scores
            if validate and seed == 402:
                test = isolation(d, a, lr, tied, base, scores["agreement"], seed)
                test.to_csv(out / "calibration_check.csv", index=False)
                res = experiment(d, b, control_source, q, scores["v6"])
                pd.DataFrame({"trial": np.arange(len(res)), "delta": res}).to_csv(
                    out / "control.csv", index=False
                )
                del control_source
        result = finish(d, all_scores["A"], all_scores["B"], out)
        verify(data, out)
        if study_network:
            from study8 import study

            refs = [all_scores[name]["v8"] for name in ("A", "B")]
            study(d, b, ag, long, inputs8[0], study_logits, refs).to_csv(
                out / "study.csv", index=False
            )
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    parser.add_argument("--output", default="result_v8")
    parser.add_argument("--base-a")
    parser.add_argument("--base-b")
    parser.add_argument("--skip-audit", action="store_true")
    parser.add_argument("--study-network", action="store_true")
    args = parser.parse_args()
    run(args.data, args.output, args.base_a, args.base_b, not args.skip_audit, args.study_network)
