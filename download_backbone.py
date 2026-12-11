from collect_extra import fetch
from pathlib import Path
import hashlib

if __name__ == "__main__":
    base = "https://huggingface.co/mujian2026/multilingual-ai-text-detector/resolve/60be618d23e169de6fe04b8e6135be7d8976abb7/q8/"
    for name in ["tokenizer.json", "onnx/model_quantized.onnx", "config.json"]:
        dest = fetch(base + name, Path("research/xlmr") / Path(name).name)
        if name.endswith(".onnx"):
            h = hashlib.sha256()
            with dest.open("rb") as f:
                for block in iter(lambda: f.read(2**20), b""):
                    h.update(block)
            assert h.hexdigest() == "b560481b705a7f2fc6fe81bab8586a9bd9683f97e35cc2252d8b5b625280c7c8"
        print(dest, dest.stat().st_size, flush=True)

    russian = "https://huggingface.co/toiletsandpaper/russian-ai-text-detector-bert/resolve/91405c0c017a547eeccfa40bb2f70e129b7333fa/"
    for name in ["model.onnx", "tokenizer.json", "inference.json", "config.json"]:
        fetch(russian + name, Path("research/rubert") / name)
