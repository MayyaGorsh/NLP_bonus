import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from threadpoolctl import threadpool_limits

from detector import fit_models, matrices, scores
from evaluate import core, evaluate


def threshold(y, score):
    p, r, cuts = precision_recall_curve(y, score)
    f = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(cuts[np.argmax(f)])


def cached(stem, name, ids):
    files = sorted(Path("research").glob(f"{stem}_{name}_*.npz"), key=lambda p: int(p.stem.split("_")[-1]))
    arrays, keys = [], []
    for path in files:
        with np.load(path) as data:
            arrays.append(data["values"])
            keys.extend(data["ids"])
    if list(ids) != keys:
        raise ValueError(f"Проверьте расчёт {stem} {name}")
    return np.concatenate(arrays)


def save_public(public, name, frames):
    pred = pd.concat(frames, ignore_index=True)
    pred.to_csv(f"results/public_{name}.csv", index=False)
    report = evaluate(public, pred, n_boot=1000 if name == "ensemble" else 0, seed=42)
    Path(f"results/metrics_{name}.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=["features", "encoder", "judge"])
    parser.add_argument("--logo-only", action="store_true")
    args = parser.parse_args()
    for folder in ["research", "weights", "results"]:
        Path(folder).mkdir(exist_ok=True)
    public = pd.read_parquet("data/public.parquet").merge(pd.read_csv("data/folds.csv", dtype={"id": str}), on="id", validate="one_to_one")
    pairs = pd.read_parquet("data/corpus.parquet")
    df = pd.concat([public, pairs], ignore_index=True)
    n = len(public)
    y = df.label.to_numpy()
    external = df.split.eq("train").to_numpy()
    weight = np.where(np.arange(len(df)) < n, 1.0, 0.35)
    folds = df.fold.fillna(-1).to_numpy()
    methods = ["chars", "style", "nb", "ensemble"] if args.method == "features" else [args.method]
    out = {m: [] for m in methods}
    thresholds = {m: [] for m in methods}
    if args.method == "features":
        style, counts, raw = matrices(df.text)
    elif args.method == "encoder":
        emb = np.concatenate([cached("public", "encoder", public.id), cached("corpus", "encoder", pairs.id)])
    else:
        judge = cached("public", "judge", public.id)

    logo = []
    splits = [(str(i), (folds >= 0) & (folds != i) & (folds != (i + 1) % 5), folds == (i + 1) % 5, folds == i) for i in range(5)]
    if args.logo_only:
        splits = []
    for gen in sorted(public.loc[public.label == 1, "generator"].unique()):
        test = ((folds == 0) & df.label.eq(0).to_numpy()) | ((folds >= 0) & df.generator.eq(gen).to_numpy())
        held_groups = df.loc[test, "group_id"]
        available = ~df.group_id.isin(held_groups).to_numpy()
        val = (folds == 1) & available
        train = (folds >= 2) & available
        splits.append((gen, train, val, test))
    with threadpool_limits(2):
        for label, train, val, test in splits:
            tr = np.flatnonzero(train | external)
            vi, ti = np.flatnonzero(val), np.flatnonzero(test)
            if args.method == "features":
                model = fit_models(style[tr], counts[tr], raw[tr], y[tr], weight[tr])
                v, t = scores(model, style[vi], counts[vi], raw[vi]), scores(model, style[ti], counts[ti], raw[ti])
            elif args.method == "encoder":
                model = LogisticRegression(C=8, solver="liblinear", max_iter=500, random_state=42).fit(emb[tr], y[tr], sample_weight=weight[tr])
                v, t = [{"encoder": model.predict_proba(emb[idx])[:, 1]} for idx in (vi, ti)]
            else:
                t = {"judge": judge[ti]}
            for m in methods:
                cut = 0.0 if m == "judge" else threshold(y[vi], v[m])
                pred = (t[m] >= cut).astype(int)
                if label.isdigit():
                    thresholds[m].append(cut)
                    out[m].append(pd.DataFrame(dict(id=df.id.iloc[ti], score=t[m], pred=pred)))
                else:
                    logo.append(dict(method=m, generator=label, n=len(ti), n_llm=int(y[ti].sum()), **core(y[ti], t[m], pred)))
            if label.isdigit() and args.method != "judge":
                joblib.dump(model, f"research/{args.method}_fold{label}.joblib", compress=3)
            print(args.method, label, flush=True)
        pd.DataFrame(logo).to_csv(f"results/logo_{args.method}.csv", index=False)
        if args.logo_only:
            raise SystemExit(0)
        for m in methods:
            save_public(public, m, out[m])
        Path(f"results/thresholds_{args.method}.json").write_text(json.dumps(thresholds, indent=2), encoding="utf8")
        if args.method == "features":
            tr = np.flatnonzero((folds >= 0) | external)
            final = fit_models(style[tr], counts[tr], raw[tr], y[tr], weight[tr])
            joblib.dump((final, float(np.median(thresholds["ensemble"]))), "weights/detector.joblib", compress=3)
