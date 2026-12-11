from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.model_selection import StratifiedGroupKFold


if __name__ == "__main__":
    public = pd.read_parquet("data/public.parquet")
    pairs = pd.read_parquet("data/corpus.parquet")
    n = len(public)
    texts = pd.concat([public.text, pairs.text], ignore_index=True)
    shingles = HashingVectorizer(ngram_range=(3, 3), n_features=2**20, alternate_sign=False, binary=True, dtype=np.float32)
    x = shingles.transform(texts.str[:12000])
    sim = (x @ x.T).tocsr()
    sim.data[sim.data < 0.86] = 0
    sim.eliminate_zeros()
    graph = sim.tolil()
    hosts = public.url.map(lambda u: (urlsplit(u).hostname or u).lower().removeprefix("www."))
    groups = pd.concat([hosts, pairs.group_id], ignore_index=True)
    # собираем версии одной страницы в общую группу
    for indices in groups.groupby(groups).indices.values():
        for i in indices[1:]:
            graph[indices[0], i] = 1
    _, groups = connected_components(graph.tocsr(), directed=False)
    public["group_id"] = groups[:n]
    public["fold"] = -1
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (_, test) in enumerate(splitter.split(public, public.generator, public.group_id)):
        public.loc[test, "fold"] = fold
    public[["id", "group_id", "fold"]].to_csv("data/folds.csv", index=False)
    pairs["cluster"] = groups[n:]
    for cluster, rows in pairs.groupby("cluster"):
        split = rows.iloc[0].split
        if cluster in set(public.group_id):
            split = "overlap"
        elif (rows.domain == "reddit").any():
            split = "domain_test"
        pairs.loc[rows.index, "split"] = split
    pairs.to_parquet("data/corpus.parquet", index=False)
