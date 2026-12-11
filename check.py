import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import psutil


def predict(source, dest):
    start = time.perf_counter()
    process = subprocess.Popen([sys.executable, "predict.py", "--model", "classic", "--input", str(source), "--output", str(dest)])
    status = psutil.Process(process.pid)
    peak = 0
    while process.poll() is None:
        try:
            peak = max(peak, status.memory_info().rss)
        except psutil.NoSuchProcess:
            break
        time.sleep(0.1)
    if process.wait():
        raise RuntimeError("Ошибка разметки")
    return round(time.perf_counter() - start, 2), round(peak / 1024**2)


if __name__ == "__main__":
    df = pd.read_parquet("data/public.parquet")
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        df[["id", "text"]].to_json(folder / "public.jsonl", orient="records", lines=True, force_ascii=False)
        seconds, memory = predict(folder / "public.jsonl", folder / "public.csv")
        public = pd.read_csv(folder / "public.csv", dtype={"id": str})
        assert list(public.id) == list(df.id) and np.isfinite(public.score).all()
        subprocess.run([sys.executable, "evaluate.py", "--labels", "data/public.parquet", "--predictions", str(folder / "public.csv"),
                        "--out", "results/final_training_check.json"], check=True)
        sample = pd.read_json("data/sample_input.jsonl", lines=True, dtype={"id": str})
        predict("data/sample_input.jsonl", "results/sample_predictions.csv")
        p = pd.read_csv("results/sample_predictions.csv", dtype={"id": str})
        assert list(p.columns) == ["id", "score", "pred"] and list(p.id) == list(sample.id)
        assert np.isfinite(p.score).all() and p.pred.isin([0, 1]).all()
        batch = df.sample(3000, random_state=42)[["id", "text"]]
        batch.to_json(folder / "batch.jsonl", orient="records", lines=True, force_ascii=False)
        batch_s, batch_ram = predict(folder / "batch.jsonl", folder / "one.csv")
        repeated = pd.read_csv(folder / "one.csv", dtype={"id": str})
        first = public.set_index("id").loc[batch.id]
        assert list(repeated.id) == list(batch.id) and np.array_equal(repeated.pred, first.pred)
        delta = float(np.max(np.abs(repeated.score.to_numpy() - first.score.to_numpy())))
        assert delta <= 0.001
        edge = pd.DataFrame({"id": ["001", "0e4", "ж", "long"], "text": ["", " ", "猫", "абв x " * 108333]})
        edge.to_json(folder / "edge.jsonl", orient="records", lines=True, force_ascii=False)
        predict(folder / "edge.jsonl", folder / "edge.csv")
        p = pd.read_csv(folder / "edge.csv", dtype={"id": str})
        assert list(p.id) == list(edge.id) and np.isfinite(p.score).all()
        result = dict(sample=len(sample), public=len(df), public_seconds=seconds, public_ram_mib=memory, batch=len(batch),
                      batch_seconds=batch_s, batch_ram_mib=batch_ram, max_score_difference=delta, changed_pred=0,
                      edge_length=len(edge.iloc[-1].text), weights_sha256=hashlib.sha256(Path("weights/detector.joblib").read_bytes()).hexdigest())
        Path("results/check.json").write_text(json.dumps(result, indent=2), encoding="utf8")
