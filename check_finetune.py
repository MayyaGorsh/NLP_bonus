import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import psutil


if __name__ == "__main__":
    df = pd.read_parquet("data/public.parquet", columns=["id", "text"]).sample(3000, random_state=42)
    with TemporaryDirectory() as tmp:
        source = Path(tmp) / "input.jsonl"
        df.to_json(source, orient="records", lines=True, force_ascii=False)
        dest = Path(tmp) / "predictions.csv"
        start = time.perf_counter()
        proc = subprocess.Popen([sys.executable, "predict.py", "--input", str(source), "--output", str(dest)])
        status = psutil.Process(proc.pid)
        peak = 0
        while proc.poll() is None:
            try:
                peak = max(peak, status.memory_info().rss)
            except psutil.NoSuchProcess:
                break
            time.sleep(.2)
        if proc.wait():
            raise RuntimeError("Разметка прервалась")
        elapsed = time.perf_counter() - start
        out = pd.read_csv(dest, dtype={"id": str})
        assert list(out.columns) == ["id", "score", "pred"] and out.id.tolist() == df.id.tolist()
        assert out.score.between(0, 1).all() and out.pred.isin([0, 1]).all()
        out.to_csv("results/finetune_3000.csv", index=False)
        result = dict(n=len(out), seed=42, seconds=round(elapsed, 2), peak_mib=round(peak / 2**20),
                      within_limit=elapsed <= 1800, processor=platform.processor(), python=platform.python_version())
        Path("results/finetune_benchmark.json").write_text(json.dumps(result, indent=2))
        print(result)
