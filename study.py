import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import beta
from threadpoolctl import threadpool_limits

from detector import matrices, scores
from evaluate import core


def plain(text):
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"(?m)^\s*(?:#{1,6}|[-*]|\d+[.)])\s+", "", text)
    return " ".join(re.sub(r"[*_|\x60]", "", text).split())


def interval(k, n):
    tail = 0.05 / 6
    lo = beta.ppf(tail, k, n - k + 1) if k else 0
    hi = beta.ppf(1 - tail, k + 1, n - k) if k < n else 1
    return lo, hi


if __name__ == "__main__":
    df = pd.read_parquet("data/public.parquet").merge(pd.read_csv("data/folds.csv", dtype={"id": str}), on="id")
    df = df.merge(pd.read_csv("results/public_ensemble.csv", dtype={"id": str}), on="id")
    pairs = pd.read_parquet("data/corpus.parquet")
    edits = pd.read_parquet("data/edits.parquet").merge(df[["id", "fold"]], on="id")
    cuts = json.loads(Path("results/thresholds_features.json").read_text())["ensemble"]
    normalized = df.copy()
    with threadpool_limits(2):
        for fold in range(5):
            model = joblib.load(f"research/features_fold{fold}.joblib")
            idx = df.fold == fold
            s = scores(model, *matrices(df.loc[idx, "text"].map(plain)))["ensemble"]
            normalized.loc[idx, "score"] = s
            normalized.loc[idx, "pred"] = (s >= cuts[fold]).astype(int)
            mask = edits.fold == fold
            if mask.any():
                for col in ["original", "changed"]:
                    s = scores(model, *matrices(edits.loc[mask, col]))["ensemble"]
                    edits.loc[mask, col + "_score"] = s
                    edits.loc[mask, col + "_pred"] = (s >= cuts[fold]).astype(int)
        edits.to_csv("results/edits.csv", index=False)
        normalized[["id", "fold", "label", "lang", "score", "pred"]].to_csv("results/plain.csv", index=False)
        final, cut = joblib.load("weights/detector.joblib")
        held = pairs[pairs.split.isin(["domain_test", "test"])].copy()
        held["score"] = scores(final, *matrices(held.text))["ensemble"]
        held["pred"] = (held.score >= cut).astype(int)
        held[["id", "lang", "domain", "label", "score", "pred"]].to_csv("results/external.csv", index=False)


    rows = []
    df["format"] = df.text.str.contains(r"(?m)^\s*(?:#{1,6} |[*-] |\d+[.)] )|\*\*|\|")
    df["length_bin"] = pd.cut(df.length, [0, 500, 1000, 2000, 4000, 8000, np.inf], right=False)
    chunks = []
    for _, part in df.groupby(["lang", "length_bin", "format"], observed=True):
        counts = part.label.value_counts()
        if len(counts) == 2:
            chunks.extend([part[part.label == label].sample(counts.min(), random_state=42) for label in (0, 1)])
    tests = {"plain": normalized, "matched": pd.concat(chunks), "short": df[df.length < 1000],
             "code_markers": df[df.text.str.contains(r"(?m)^\s*(?:\x60{3}|def \w+\(|#include |import \w+;|function \w+\()")]}
    for domain, part in held.groupby("domain"):
        tests[domain] = part
    for name, part in tests.items():
        if part.label.nunique() == 2:
            rows.append(dict(slice=name, n=len(part), n_llm=int(part.label.sum()), **core(part.label.to_numpy(), part.score.to_numpy(), part.pred.to_numpy())))
    pd.DataFrame(rows).to_csv("results/robustness.csv", index=False)
    summary = []
    for name, part in [("public", df), ("corpus", pairs)]:
        part = part.assign(markdown=part.text.str.contains(r"(?m)^\s*(?:#{1,6} |[*-] |\d+[.)] )|\*\*|\|"),
                           ending=part.text.str.endswith("\n"))
        for (lang, label), p in part.groupby(["lang", "label"]):
            summary.append(dict(source=name, lang=lang, label=label, n=len(p), median_length=p.length.median(),
                                markdown=p.markdown.mean(), final_newline=p.ending.mean()))
    pd.DataFrame(summary).to_csv("results/confounds.csv", index=False)
    mistakes = df[df.pred != df.label].sort_values("score")
    pd.concat([mistakes[mistakes.label == 1].head(8), mistakes[mistakes.label == 0].tail(8)]).to_csv("results/errors.csv", columns=["id", "generator", "lang", "label", "score", "text"], index=False)
