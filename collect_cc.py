from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random
import time
from urllib.parse import urlsplit

import pandas as pd
import requests

sources = {
    "en": ("HuggingFaceFW/fineweb", "sample-10BT", "train"),
    "ru": ("HuggingFaceFW/fineweb-2", "rus_Cyrl", "train"),
}


def collect(batch):
    lang, offset, config = batch
    folder = Path("research/cc_batches")
    folder.mkdir(parents=True, exist_ok=True)
    key = lang if config == sources[lang][1] else config
    file = folder / f"{key}_{offset}.parquet"
    if file.exists():
        return pd.read_parquet(file)
    dataset, _, split = sources[lang]
    params = dict(dataset=dataset, config=config, split=split, offset=offset, length=50)
    for attempt in range(7):
        try:
            response = requests.get("https://datasets-server.huggingface.co/rows", params=params, timeout=40)
            response.raise_for_status()
            rows = []
            for item in response.json()["rows"]:
                row = item["row"]
                if "text" in item.get("truncated_cells", []) or not row["text"]:
                    continue
                domain = urlsplit(row["url"]).hostname
                if domain:
                    rows.append(dict(id=row["id"], text=row["text"], url=row["url"], domain=domain.removeprefix("www."),
                                     year=int(row["date"][:4]), lang=lang, segment=f"{key}_{offset}",
                                     crawl=row["dump"], row_idx=item["row_idx"]))
            result = pd.DataFrame(rows)
            result.to_parquet(file, index=False)
            return result
        except requests.RequestException:
            if attempt == 6:
                raise
            time.sleep(max(15 * (attempt + 1), int(response.headers.get("Retry-After", "0")) if "response" in locals() else 0))


if __name__ == "__main__":
    rng = random.Random(42)
    batches = [(lang, 50 * i, sources[lang][1]) for lang in sources for i in rng.sample(range(100000), 80)]
    for config in ["CC-MAIN-2023-50", "CC-MAIN-2024-10"]:
        batches.extend(("en", 50 * i, config) for i in rng.sample(range(10000), 12))
    with ThreadPoolExecutor(2) as pool:
        frame = pd.concat(pool.map(collect, batches), ignore_index=True)
    frame.drop_duplicates(["lang", "year", "url"]).drop_duplicates(["lang", "year", "text"]).to_parquet("data/crawl.parquet", index=False)
