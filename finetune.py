import csv
import json
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from sklearn.preprocessing import normalize
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from detector import matrices


def token_ids(text, tokenizer, limit):
    text = text.strip()
    if len(text) > 8000:
        text = text[:5200] + " " + text[-2800:]
    ids = tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"]
    size = limit - 2
    if len(ids) > size:
        head = 2 * size // 3
        ids = ids[:head] + ids[-(size - head):]
    return [tokenizer.bos_token_id] + ids + [tokenizer.eos_token_id]


def classic_scores(params, texts):
    style, counts, raw = matrices(texts)
    logits = np.full(len(texts), params["baseline"].item())
    rows = np.arange(len(texts))
    nodes = params["nodes"]
    for start in params["offsets"]:
        pos = np.full(len(texts), start, dtype=int)
        while True:
            pending = rows[nodes["is_leaf"][pos] == 0]
            if not len(pending):
                break
            node = nodes[pos[pending]]
            left = style[pending, node["feature_idx"]] <= node["num_threshold"]
            pos[pending] = start + np.where(left, node["left"], node["right"])
        logits += nodes["value"][pos]
    counts.data = 1 + np.log(counts.data)
    counts = normalize(counts.multiply(params["idf"]))
    raw = normalize(raw.multiply(params["ratio"]))
    a = expit(logits)
    b = expit(counts @ params["lr"] + params["lr_bias"])
    c = expit(raw @ params["nb"] + params["nb_bias"])
    return .2 * a + .3 * b + .5 * c


def predict_finetune(source, output):
    folder = Path(__file__).resolve().parent / "weights/finetune"
    settings = json.loads((folder / "settings.json").read_text())
    alpha, cut = settings["blend"], settings["cut"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(6, torch.get_num_threads()))
    model = AutoModelForSequenceClassification.from_pretrained(folder / "model", local_files_only=True).to(device).eval()
    if device == "cpu":
        model.float()
    tokenizer = AutoTokenizer.from_pretrained(folder / "model", local_files_only=True)
    with np.load(folder / "classic.npz", allow_pickle=False) as archive:
        params = dict(archive)
    with open(source, encoding="utf-8-sig") as src, open(output, "w", newline="", encoding="utf-8") as out, torch.inference_mode():
        writer = csv.writer(out)
        writer.writerow(["id", "score", "pred"])
        while lines := list(islice(src, 8)):
            rows = [json.loads(line) for line in lines if line.strip()]
            if not rows:
                continue
            texts = [row["text"] for row in rows]
            ids = [token_ids(text, tokenizer, settings["max_tokens"]) for text in texts]
            batch = tokenizer.pad({"input_ids": ids}, padding=True, pad_to_multiple_of=8, return_attention_mask=True, return_tensors="pt")
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                logits = model(**batch.to(device)).logits
            score = alpha * logits.float().softmax(-1)[:, 1].cpu().numpy().astype(float)
            if alpha < 1:
                score += (1 - alpha) * classic_scores(params, texts)
            writer.writerows((row["id"], float(s), int(s >= cut)) for row, s in zip(rows, score))
