import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

from xlmr import Encoder


def dataset():
    frames = []
    for name in ["public", "corpus", "extra"]:
        df = pd.read_parquet(f"data/{name}.parquet")
        df["dataset"] = name
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--blocks", type=int)
    args = parser.parse_args()
    folder = Path("research/xlmr_cache")
    folder.mkdir(exist_ok=True, parents=True)
    df = dataset()
    enc = Encoder("research/xlmr")
    done = 0
    for start in range(0, len(df), 48):
        part = df.iloc[start:start + 48]
        signature = hashlib.sha256(pd.util.hash_pandas_object(part[["id", "text"]], index=False).values.tobytes()).hexdigest()
        dest = folder / f"{start:05}.npz"
        if dest.exists():
            with np.load(dest) as saved:
                if str(saved["signature"]) == signature and saved["vectors"].shape == (len(part), 769):
                    continue
        while psutil.virtual_memory().available < 420 * 2**20:
            print("ожидание свободной памяти", flush=True)
            time.sleep(20)
        values = np.stack([enc.encode(s) for s in part.text])
        if not np.isfinite(values).all():
            raise ValueError("Неконечные значения")
        temp = dest.with_suffix(".tmp")
        with temp.open("wb") as f:
            np.savez_compressed(f, vectors=values, ids=part.id.to_numpy(dtype=str), signature=signature)
        temp.replace(dest)
        print(start + len(part), "/", len(df), "rss_mb", round(psutil.Process().memory_info().rss / 2**20),
              "available_mb", round(psutil.virtual_memory().available / 2**20), flush=True)
        done += 1
        if args.blocks and done == args.blocks:
            break
