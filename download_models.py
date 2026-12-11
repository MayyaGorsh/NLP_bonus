from pathlib import Path
import requests

models = {
    "encoder": ("Xenova/paraphrase-multilingual-MiniLM-L12-v2", "2c4055b12046f11709e9df2c122e59ffbdc2f900"),
    "judge": ("onnx-community/SmolLM2-135M-Instruct-ONNX-MHA", "5b6682c7c9df18f004bfb7e635cba3f3d98537d8"),
}

if __name__ == "__main__":
    for name, (repo, version) in models.items():
        folder = Path("research") / name
        folder.mkdir(exist_ok=True, parents=True)
        for file in ["config.json", "tokenizer.json", "tokenizer_config.json", "onnx/model_quantized.onnx"]:
            path = folder / Path(file).name
            if path.exists():
                continue
            url = f"https://huggingface.co/{repo}/resolve/{version}/{file}"
            with requests.get(url, stream=True, timeout=90) as response:
                response.raise_for_status()
                with path.with_suffix(".part").open("wb") as target:
                    for chunk in response.iter_content(1024 * 1024):
                        target.write(chunk)
            path.with_suffix(".part").replace(path)
            print(path, path.stat().st_size, flush=True)
