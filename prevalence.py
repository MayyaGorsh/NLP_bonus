import hashlib
from pathlib import Path
from urllib.parse import urlsplit

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from detector import fit_models, matrices, scores
from study import plain, interval


def cluster_draws(part, group, rng):
    counts = part.groupby(group).pred.agg(["sum", "count"]).to_numpy()
    draws = rng.integers(len(counts), size=(1000, len(counts)))
    summed = counts[draws].sum(axis=1)
    return summed[:, 0] / summed[:, 1]


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    cc = pd.read_parquet("data/crawl.parquet")
    public = pd.read_parquet("data/public.parquet").merge(pd.read_csv("data/folds.csv", dtype={"id": str}), on="id")
    pairs = pd.read_parquet("data/corpus.parquet")
    public_hosts = public.url.map(lambda u: (urlsplit(u).hostname or "").lower().removeprefix("www."))
    cc = cc[~cc.domain.isin(public_hosts)].copy()
    old = cc[cc.year <= 2018].copy()
    # делим старые страницы по сайтам
    bucket = old.domain.map(lambda s: int(hashlib.sha256(s.encode()).hexdigest()[:8], 16) % 10)
    train_old = old[bucket < 3]
    val_old = old[bucket == 3].copy()
    calib_old = old[bucket.isin([4, 5])].copy()
    sample = cc[~cc.domain.isin(old.loc[bucket < 6, "domain"])].copy()
    positives = public[(public.fold == 0) & (public.label == 1)].copy()
    train = pd.concat([public[public.fold >= 2], pairs[pairs.split == "train"], train_old.assign(label=0)], ignore_index=True)
    with threadpool_limits(2):
        model = fit_models(*matrices(train.text.map(plain)), train.label.to_numpy(), np.ones(len(train)))
        joblib.dump(model, "research/crawl_detector.joblib", compress=3)
        for part in [val_old, calib_old, positives, sample]:
            values = []
            for start in range(0, len(part), 96):
                values.extend(scores(model, *matrices(part.text.iloc[start:start + 96].map(plain)))["ensemble"])
            part["score"] = values
    cuts = val_old.groupby("lang").score.quantile(0.95)
    for part in [calib_old, positives, sample]:
        part["pred"] = part.score >= part.lang.map(cuts)
    sample.drop(columns="text").to_parquet("results/crawl_predictions.parquet", index=False)
    top = set(sample.domain.value_counts().head(15).index)
    rows, audit = [], []
    for lang in ["en", "ru"]:
        human, llm = calib_old[calib_old.lang == lang], positives[positives.lang == lang]
        f, t = human.pred.mean(), llm.pred.mean()
        fl, fh = interval(human.pred.sum(), len(human))
        tl, th = interval(llm.pred.sum(), len(llm))
        fs, ts = cluster_draws(human, "domain", rng), cluster_draws(llm, "group_id", rng)
        audit.append(dict(lang=lang, threshold=cuts[lang], n_human=len(human), n_llm=len(llm), fpr=f, tpr=t,
                          historical_train=(train_old.lang == lang).sum(), historical_validation=(val_old.lang == lang).sum()))
        lang_df = sample[sample.lang == lang]
        by_domain = pd.concat([lang_df.assign(domain="all"), lang_df[lang_df.domain.isin(top)]])
        for (year, domain), part in by_domain.groupby(["year", "domain"]):
            q = part.pred.mean()
            ql, qh = interval(part.pred.sum(), len(part))
            point = np.clip((q - f) / (t - f), 0, 1) if t > f else np.nan
            if tl <= fh:
                lo, hi = 0., 1.
            else:
                lo = np.clip((ql - fh) / (th - fh), 0, 1)
                hi = np.clip((qh - fl) / (tl - fl), 0, 1)
                qs = cluster_draws(part, "segment", rng)
                valid = ts > fs
                boots = np.clip((qs[valid] - fs[valid]) / (ts[valid] - fs[valid]), 0, 1)
                blo, bhi = np.quantile(boots, [0.025, 0.975])
                lo, hi = min(lo, blo), max(hi, bhi)
            rows.append([year, lang, domain, len(part), q, point, lo, hi])
    pd.DataFrame(audit).to_csv("results/cc_calibration.csv", index=False)
    pd.DataFrame(rows, columns=["year", "lang", "domain", "n_docs", "raw_share", "corrected_share", "ci_low", "ci_high"]).sort_values(["year", "lang", "domain"]).to_csv("cc_share.csv", index=False)
