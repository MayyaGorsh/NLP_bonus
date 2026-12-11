import argparse
import copy
import hashlib
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from detector import features, matrices, scores
from encode_extra import dataset
from evaluate import core, evaluate
from hybrid import RussianEncoder, candidate
from train import threshold


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    joblib.dump(obj, tmp, compress=1)
    tmp.replace(path)


def old_scores(model, texts):
    values = []
    for pos in range(0, len(texts), 32):
        values.extend(scores(model, *matrices(texts.iloc[pos:pos + 32]))["ensemble"])
    return np.array(values)


def shards(text):
    words = re.findall(r"\w+", text.lower())
    return {hash(" ".join(words[i:i+15])) for i in range(0, len(words)-14, 2)}


def fit_head(x, y, tr, val, weights, epochs, path, signature, stop_after=0):
    if path.exists():
        state = joblib.load(path)
        if state["signature"] != signature:
            raise ValueError("Данные чекпойнта отличаются")
    else:
        normal = StandardScaler().fit(x[tr], sample_weight=weights[tr])
        head = MLPClassifier(hidden_layer_sizes=(256, 64), learning_rate_init=0.0004,
                             batch_size=64, alpha=0.4, random_state=42, shuffle=False)
        state = dict(normal=normal, head=head, epoch=0, best_ap=-1, signature=signature)
    normal, head = state["normal"], state["head"]
    for epoch in range(state["epoch"] + 1, epochs + 1):
        rng = np.random.default_rng(42 + epoch)
        selected = tr[rng.random(len(tr)) < weights[tr]]
        rng.shuffle(selected)
        head.partial_fit(normal.transform(x[selected]), y[selected], classes=np.array([0, 1]))
        ap = average_precision_score(y[val], head.predict_proba(normal.transform(x[val]))[:, 1]) if len(val) else epoch
        if ap > state["best_ap"]:
            state.update(best=copy.deepcopy(head), best_ap=float(ap), best_epoch=epoch)
        state["epoch"] = epoch
        save(state, path)
        if stop_after and epoch == stop_after:
            break
    return normal, state["best"], state["best_epoch"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", type=int, choices=[1, 2])
    args = parser.parse_args()
    folder = Path("research/hybrid")
    folder.mkdir(exist_ok=True, parents=True)
    public = pd.read_parquet("data/public.parquet").merge(pd.read_csv("data/folds.csv", dtype={"id": str}), on="id", validate="one_to_one")
    df = dataset()
    files = sorted(Path("research/xlmr_cache").glob("*.npz"))
    if args.smoke:
        files = files[:2]
    items = []
    keys = []
    for file in files:
        with np.load(file) as data:
            items.append(data["vectors"])
            keys.extend(data["ids"])
    x = np.concatenate(items)
    del items
    if args.smoke:
        df = df.iloc[:len(x)]
    assert list(df.id) == keys
    y = df.label.to_numpy()
    with threadpool_limits(2):
        if args.smoke:
            sample = np.arange(len(df))
            fit_head(x, y, sample, sample, np.ones(len(df)), args.smoke, folder / "smoke.joblib", "smoke")
            print("epoch", joblib.load(folder / "smoke.joblib")["epoch"], flush=True)
            raise SystemExit
        ru = RussianEncoder("research/rubert")
        x = np.column_stack((x, np.array([ru.score(s) for s in df.text], dtype=np.float32)))
        del ru
        style = np.array([features(s) for s in df.text], dtype="float32")
        folds = np.full(len(df), -1)
        folds[:len(public)] = public.fold
        assert list(public.id) == list(df.id[:len(public)])
        eligible = df.split.eq("train").to_numpy()
        protected = set()
        for text in df.loc[(df.dataset != "extra") | ~eligible, "text"]:
            protected.update(shards(text))
        bad = set()
        for row in df[df.dataset.eq("extra") & eligible].itertuples():
            if len(shards(row.text) & protected) >= 2:
                bad.add(row.group_id)
        eligible &= ~(df.dataset.eq("extra") & df.group_id.isin(bad)).to_numpy()
        del protected
        weight = np.select([folds >= 0, df.dataset.eq("corpus")], [1., .4], default=.35)
        stamp = hashlib.sha256(x.tobytes() + eligible.tobytes() + folds.tobytes() + y.tobytes()).hexdigest()
        frames, cuts, mixing, epochs = [], [], [], []
        baseline = pd.read_csv("results/public_ensemble.csv", dtype={"id": str}).set_index("id")
        for fold in [0, 1, 2, 3, 4, 5]:
            final = fold == 5
            vfold = (fold + 1) % 5
            v = np.flatnonzero(folds == vfold) if not final else np.array([], dtype=int)
            tr = np.flatnonzero(eligible | ((folds >= 0) & ((folds != fold) & (folds != vfold) | final)))
            normal, head, epoch = fit_head(x, y, tr, v, weight, int(np.median(epochs)) if final else 10,
                                          folder / f"head_{fold}.joblib", stamp)
            tree = HistGradientBoostingClassifier(max_iter=180, max_leaf_nodes=15, l2_regularization=2,
                                                  random_state=42, early_stopping=False)
            tree.fit(np.column_stack((style[tr], x[tr, -2:])), y[tr], sample_weight=weight[tr])
            models = normal, head, tree
            if final:
                blend, cut = float(np.median(mixing)), float(np.median(cuts))
                save((models, blend, cut), Path("weights/hybrid.joblib"))
                break
            old = joblib.load(f"research/features_fold{fold}.joblib")
            bv = old_scores(old, df.text.iloc[v])
            nv = candidate(models, x[v], style[v])
            blend = max([.2, .4, .6, .8], key=lambda a: average_precision_score(y[v], a*nv + (1-a)*bv))
            cut = threshold(y[v], blend*nv + (1-blend)*bv)
            t = np.flatnonzero(folds == fold)
            base = baseline.loc[df.id.iloc[t], "score"].to_numpy()
            score = blend*candidate(models, x[t], style[t]) + (1-blend)*base
            frames.append(pd.DataFrame(dict(id=df.id.iloc[t], score=score, pred=(score >= cut).astype(int))))
            epochs.append(epoch)
            mixing.append(blend)
            cuts.append(cut)
            print("fold", fold, "ap", average_precision_score(y[t], score), flush=True)
        predictions = pd.concat(frames)
        predictions.to_csv("results/public_hybrid.csv", index=False)
        report = evaluate(public, predictions, n_boot=1000, seed=42)
        Path("results/metrics_hybrid.json").write_text(json.dumps(report, indent=2))
        old, _ = joblib.load("weights/detector.joblib")
        held = np.flatnonzero(df.dataset.eq("extra") & df.split.eq("test"))
        p = blend*candidate(models, x[held], style[held]) + (1-blend)*old_scores(old, df.text.iloc[held])
        ext = df.iloc[held][["id", "source", "label"]].assign(score=p, pred=(p >= cut).astype(int))
        ext.to_csv("results/hybrid_external.csv", index=False)
        summary = dict(epochs=epochs, blends=mixing, thresholds=cuts, final_blend=blend, final_cut=cut,
                       extra_train=int((df.dataset.eq("extra") & eligible).sum()), excluded_groups=len(bad),
                       peak_mb=round(getattr(psutil.Process().memory_info(), "peak_wset", psutil.Process().memory_info().rss)/2**20))
        Path("results/hybrid_run.json").write_text(json.dumps(summary, indent=2))
        print(summary, flush=True)
