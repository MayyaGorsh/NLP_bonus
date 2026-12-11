from pathlib import Path
import tempfile
import subprocess
import sys
import zipfile

import pandas as pd

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    target = root.parent / "detector-v2.zip"
    backbones = [Path(p) for p in ["research/xlmr/encoder.onnx", "research/xlmr/tokenizer.json",
                                   "research/rubert/model.onnx", "research/rubert/tokenizer.json"]]
    files = [p for p in root.iterdir() if p.suffix in [".py", ".md", ".txt", ".csv"]]
    files.extend(p for folder in ["weights", "data", "results"] for p in (root / folder).iterdir()
                 if p.is_file() and p.name != "pairs.parquet" and p.name != "hybrid_status.json" and p.suffix not in [".tmp", ".part"])
    files.extend((root / "research").glob("features_fold*.joblib"))
    tmp = target.with_suffix(".part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as bundle:
        for path in files + [root / name for name in backbones]:
            bundle.write(path, "detector/" + path.relative_to(root).as_posix())
    with zipfile.ZipFile(tmp) as bundle, tempfile.TemporaryDirectory() as test:
        if bundle.testzip() is not None:
            raise ValueError("Повреждённый архив")
        bundle.extractall(test)
        folder = Path(test) / "detector"
        subprocess.run([sys.executable, "predict.py", "--model", "hybrid", "--input", "data/sample_input.jsonl",
                        "--output", "sample.csv"], cwd=folder, check=True)
        pd.testing.assert_frame_equal(pd.read_csv(folder / "sample.csv"), pd.read_csv(folder / "results/sample_hybrid.csv"))
    tmp.replace(target)
    print(target.name, target.stat().st_size, flush=True)
