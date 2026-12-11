import hashlib
import json
import re
from pathlib import Path

import pandas as pd
import requests

revision = "628bf0fcb2e8c6b7ffa71fd1af6be413aced8f7d"
files = {
    "russian_chatGPT": "переписывание",
    "russian_davinci": "переписывание",
    "arxiv_bloomz": "аннотация по заголовку",
    "arxiv_dolly": "аннотация по заголовку",
    "reddit_chatGPT": "ответ на вопрос",
    "reddit_cohere": "ответ на вопрос",
    "wikihow_chatGPT": "инструкция по плану",
    "wikipedia_davinci": "статья по заголовку",
}


def fingerprint(text):
    return hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest()[:24]


if __name__ == "__main__":
    rows = []
    used_groups = set()
    used_texts = set()
    for name, task in files.items():
        url = f"https://raw.githubusercontent.com/mbzuai-nlp/M4/{revision}/data/{name}.jsonl"
        count = 0
        with requests.get(url, stream=True, timeout=90) as response:
            response.raise_for_status()
            for number, line in enumerate(response.iter_lines()):
                entry = json.loads(line)
                human = entry.get("abstract") or entry.get("human_text")
                machine = entry.get("machine_abstract") or entry.get("machine_text")
                if not all(isinstance(s, str) and len(s.strip()) >= 80 for s in (human, machine)):
                    continue
                lang = "ru" if name.startswith("russian") else "en"
                if lang == "ru" and any(re.search("[іїєґў]", s, re.I) or len(re.findall("[а-яё]", s, re.I)) < 0.4 * len(s) for s in (human, machine)):
                    continue
                source = name.split("_")[0]
                topic = entry.get("question_id") or entry.get("source_id") or entry.get("source_ID")
                group = fingerprint(human)
                topic_id = source + str(topic) if topic is not None else group
                keys = [fingerprint(s) for s in (human, machine)]
                if topic_id in used_groups or len(set(keys)) < 2 or used_texts.intersection(keys):
                    continue
                used_groups.add(topic_id)
                used_texts.update(keys)
                for label, (s, key) in enumerate(zip((human, machine), keys)):
                    rows.append(dict(id=key, text=s.strip(), label=label, length=len(s.strip()), lang=lang,
                                     generator=entry["model"] if label else "human", group_id=group, domain=source,
                                     prompt=entry["prompt"] if label else "", task=task, file=name, source_row=number))
                count += 1
                if count == 128:
                    break
        print(name, count, flush=True)
    df = pd.DataFrame(rows)
    bucket = df.group_id.map(lambda x: int(x[:8], 16) % 10)
    df["split"] = bucket.map(lambda x: "train" if x < 7 else ("val" if x == 7 else "test"))
    Path("data").mkdir(exist_ok=True)
    df.to_parquet("data/pairs.parquet", index=False)
