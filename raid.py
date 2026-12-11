from io import BytesIO

import joblib
import pandas as pd
import requests
from threadpoolctl import threadpool_limits

from detector import matrices, scores


def collect():
    repo = "https://huggingface.co/datasets/gregH/raid_paraphrase_test/resolve/aa74b9959ef609a3760dee997e91c6523ab17fd0/test.parquet"
    response = requests.get(repo, timeout=90)
    response.raise_for_status()
    df = pd.read_parquet(BytesIO(response.content), columns=["id", "adv_source_id", "model", "domain", "generation"])
    df = df.sort_values("id").groupby(["model", "domain"]).head(24)
    source = []
    for split in ["train", "extra"]:
        url = f"https://dataset.raid-bench.xyz/{split}_none.csv"
        with requests.get(url, stream=True, timeout=90) as response:
            response.raise_for_status()
            response.raw.decode_content = True
            for batch in pd.read_csv(response.raw, usecols=["id", "generation"], chunksize=5000):
                source.append(batch[batch.id.isin(df.adv_source_id)])
    original = pd.concat(source).rename(columns={"id": "adv_source_id", "generation": "original"})
    paired = df.merge(original, on="adv_source_id", validate="many_to_one")
    if len(paired) == 0:
        raise ValueError("Исходные тексты не найдены")
    paired.to_parquet("data/raid_pairs.parquet", index=False)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    if args.collect:
        collect()
    else:
        df = pd.read_parquet("data/raid_pairs.parquet")
        model, cut = joblib.load("weights/detector.joblib")
        with threadpool_limits(2):
            for col in ["original", "generation"]:
                df[col + "_score"] = scores(model, *matrices(df[col]))["ensemble"]
                df[col + "_pred"] = (df[col + "_score"] >= cut).astype(int)
        df.drop(columns=["original", "generation"]).to_csv("results/raid.csv", index=False)
