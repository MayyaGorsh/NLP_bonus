from pathlib import Path
import hashlib
import re
import random

import pandas as pd
import requests


def fetch(url, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        tmp = path.with_suffix(".part")
        with requests.get(url, stream=True, timeout=90) as response:
            response.raise_for_status()
            with tmp.open("wb") as file:
                for chunk in response.iter_content(2**19):
                    file.write(chunk)
        tmp.replace(path)
    return path


def key(text):
    return hashlib.sha256(" ".join(re.findall(r"\w+", text.lower())).encode()).hexdigest()[:24]


if __name__ == "__main__":
    import json
    lastde = "https://raw.githubusercontent.com/TrustMedia-zju/Lastde_Detector/ead6939e0e9382f9ce5aa1b33b936ee6c4e0605d/datasets/human_llm_data_for_experiment/"
    cache = Path("research/extra_sources")
    data = []
    kinds = ["llama3_8b", "gemma_7b", "gptj_6b", "falcon_7b", "bloom_7b", "gpt4o", "claude3haiku"]
    for domain in ["xsum", "squad", "writing"]:
        for model in kinds:
            if (domain, model) in [("writing", "llama3_8b"), ("squad", "gpt4o"), ("squad", "claude3haiku")]:
                continue
            name = domain + "_" + model + ".raw_data.json"
            source = json.loads(fetch(lastde + name, cache / name).read_text(encoding="utf8"))
            for h, m in zip(source["original"], source["sampled"]):
                a, b = h.split(), m.split()
                common = 0
                for x, y in zip(a, b):
                    if x != y or common == 35:
                        break
                    common += 1
                if common < 6:
                    continue
                group = key(" ".join(a[:6]))
                prompt = " ".join(a[:common])
                a, b = " ".join(a[common:]), " ".join(b[common:])
                if min(len(a), len(b)) >= 120 and key(a) != key(b):
                    data.append((group, a, b, model, "en", "continuation", "Lastde/" + domain, prompt))
    rng = random.Random(42)
    rng.shuffle(data)
    # берём одну пару на начало текста
    unique = {}
    for pair in data:
        unique.setdefault(pair[0], pair)
    data = list(unique.values())
    url = "https://huggingface.co/datasets/mteb/summeval/resolve/bfc121155064afa2d81b5505682ffc0d96f4334c/data/test-00000-of-00001-35901af5f6649399.parquet"
    for r in pd.read_parquet(fetch(url, cache / "summ.parquet")).itertuples():
        def clean(s):
            return re.sub(r"\s+([.,!?;:])", r"\1", " ".join(s.lower().split())).strip()
        good = [i for i in range(len(r.machine_summaries)) if r.relevance[i] >= 4 and r.coherence[i] >= 4
                and clean(r.machine_summaries[i]) not in clean(r.text)]
        rng.shuffle(good)
        for i, h in zip(good[:3], list(r.human_summaries)[1:]):
            data.append((key(r.text), clean(h), clean(r.machine_summaries[i]), f"system_{i}", "en", "summary", "SummEval", r.id))
    rows = []
    for group, h, m, model, lang, task, source, prompt in data:
        for label, s in enumerate([h, m]):
            rows.append(dict(group_id=group, text=s, generator=model if label else "human", label=label, lang=lang,
                             task=task, source=source, source_ref=prompt))
    url = "https://huggingface.co/datasets/RussianNLP/coat/resolve/a2698e9e441144d39bedbc1d5812bb6351102d06/authorship/train-00000-of-00001.parquet"
    import pyarrow.parquet as pq
    sampled = []
    for batch in pq.ParquetFile(fetch(url, cache / "coat.parquet")).iter_batches(batch_size=2048):
        part = batch.to_pandas()
        part = part[part.label.str.lower().isin(["human", "h", "rut5-base", "m-bart"]) & part.text.str.len().between(150, 3000)].copy()
        part["rank"] = part.id.map(lambda i: key(str(i)))
        sampled.append(part.sort_values("rank").head(120))
    pool = pd.concat(sampled).sort_values("rank").drop_duplicates("text")
    for model, part in pool.groupby("label"):
        human = model.lower() in ["h", "human"]
        for r in part.head(1000 if human else 500).itertuples():
            rows.append(dict(group_id=key(r.text), text=r.text.strip(), generator="human" if human else model,
                             label=int(not human), lang="ru", task="human" if human else "summary",
                             source="CoAT", source_ref=str(r.id)))
    df = pd.DataFrame(rows)
    df["id"] = df.text.map(key)
    old = set()
    for path in ["public", "corpus", "raid_pairs"]:
        frame = pd.read_parquet("data/" + path + ".parquet")
        for col in ["text", "original", "generation"]:
            if col in frame:
                old.update(frame[col].map(key))
    df = df[~df.id.isin(old) & df.text.str.len().ge(80)]
    df = df[~df.id.isin(df.groupby("id").label.nunique().loc[lambda s: s > 1].index)].drop_duplicates("id")
    paired = df[df.source != "CoAT"].groupby("group_id").label.nunique()
    df = df[(df.source == "CoAT") | df.group_id.isin(paired[paired == 2].index)].copy()
    df["split"] = df.group_id.map(lambda g: "test" if int(g[:8], 16) % 5 == 0 else "train")
    df.to_parquet("data/extra.parquet", index=False)
    print(df.groupby(["source", "label", "split"]).size().to_string())
