import argparse
import csv
import json
from itertools import islice
from pathlib import Path

import joblib
from threadpoolctl import threadpool_limits

from detector import matrices, scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", choices=["classic", "hybrid", "finetune"], default="finetune")
    args = parser.parse_args()
    if args.model == "finetune":
        from finetune import predict_finetune
        predict_finetune(args.input, args.output)
        raise SystemExit(0)
    folder = Path(__file__).resolve().parent
    model, threshold = joblib.load(folder / "weights/detector.joblib")
    selection = folder / "weights/selection.json"
    method = args.model or (json.loads(selection.read_text())["default"] if selection.exists() else "classic")
    if method == "hybrid":
        from xlmr import Encoder
        from hybrid import RussianEncoder, candidate
        import numpy as np
        encoder = Encoder(folder / "research/xlmr")
        russian = RussianEncoder(folder / "research/rubert")
        models, blend, threshold = joblib.load(folder / "weights/hybrid.joblib")
    with open(args.input, encoding="utf-8-sig") as source, open(args.output, "w", encoding="utf-8", newline="") as out, threadpool_limits(2):
        writer = csv.writer(out)
        writer.writerow(["id", "score", "pred"])
        while lines := list(islice(source, 64)):
            rows = [json.loads(line) for line in lines if line.strip()]
            if rows:
                texts = [r["text"] for r in rows]
                style, counts, raw = matrices(texts)
                values = scores(model, style, counts, raw)["ensemble"]
                if method == "hybrid":
                    x = np.stack([np.append(encoder.encode(s), np.float32(russian.score(s))) for s in texts])
                    values = blend * candidate(models, x, style) + (1 - blend) * values
                writer.writerows((r["id"], float(s), int(s >= threshold)) for r, s in zip(rows, values))
