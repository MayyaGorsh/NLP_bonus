import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from train import save_public, threshold

if __name__ == "__main__":
    public = pd.read_parquet("data/public.parquet").merge(pd.read_csv("data/folds.csv", dtype={"id": str}), on="id")
    pairs = pd.read_parquet("data/corpus.parquet")
    df = pd.concat([public, pairs[pairs.split == "train"]], ignore_index=True)
    texts = df.text.str.strip().str[:10000]
    out = []
    with threadpool_limits(2):
        for fold in range(5):
            train = ~df.fold.isin([fold, (fold + 1) % 5])
            val = df.fold == (fold + 1) % 5
            test = df.fold == fold
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=300000, sublinear_tf=True, min_df=3)
            x = vec.fit_transform(texts[train])
            model = LogisticRegression(C=4, max_iter=2000, class_weight="balanced")
            model.fit(x, df.loc[train, "label"], sample_weight=np.where(df.loc[train, "fold"].isna(), 0.35, 1.0))
            cut = threshold(df.loc[val, "label"], model.decision_function(vec.transform(texts[val])))
            values = model.decision_function(vec.transform(texts[test]))
            out.append(pd.DataFrame(dict(id=df.loc[test, "id"], score=values, pred=(values >= cut).astype(int))))
            print(fold, flush=True)
    save_public(public, "baseline", out)
