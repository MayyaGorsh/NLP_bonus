import argparse
from pathlib import Path

import numpy as np
import onnxruntime as rt
import pandas as pd
from tokenizers import Tokenizer


class NeuralModel:
    def __init__(self, name):
        folder = Path("research") / name
        self.name = name
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        settings = rt.SessionOptions()
        settings.intra_op_num_threads = 3
        settings.inter_op_num_threads = 1
        self.session = rt.InferenceSession(str(folder / "model_quantized.onnx"), settings, providers=["CPUExecutionProvider"])
        if name == "judge":
            self.prefix = self.tokenizer.encode("<|im_start|>system\nDecide who wrote the document. Answer A for AI or H for human.<|im_end|>\n<|im_start|>user\nDocument:\n", add_special_tokens=False).ids
            self.suffix = self.tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False).ids
            self.choices = [self.tokenizer.encode(x, add_special_tokens=False).ids[0] for x in ["A", "H"]]
        else:
            self.tokenizer.enable_truncation(max_length=128)

    def run(self, texts):
        rows = []
        for text in texts:
            if self.name == "encoder":
                rows.append(self.tokenizer.encode(text[:4000]).ids)
            else:
                ids = self.tokenizer.encode(text[:1500], add_special_tokens=False).ids[:80]
                rows.append(self.prefix + ids + self.suffix)
        width = max(map(len, rows))
        tokens = np.full((len(rows), width), 2 if self.name == "judge" else 1, dtype=np.int64)
        mask = np.zeros_like(tokens)
        for i, row in enumerate(rows):
            tokens[i, :len(row)] = row
            mask[i, :len(row)] = 1
        inputs = {"input_ids": tokens, "attention_mask": mask}
        if self.name == "encoder":
            inputs["token_type_ids"] = np.zeros_like(tokens)
            states = self.session.run(["last_hidden_state"], inputs)[0]
            means = (states * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1)[:, None]
            return (means / np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-8)).astype("float32")
        inputs["position_ids"] = np.maximum(0, mask.cumsum(axis=1) - 1)
        for item in self.session.get_inputs():
            if item.name.startswith("past_key_values"):
                inputs[item.name] = np.empty((len(rows), 3, 0, 64), dtype="float32")
        logits = self.session.run(["logits"], inputs)[0]
        last = logits[np.arange(len(rows)), mask.sum(axis=1) - 1]
        return last[:, self.choices[0]] - last[:, self.choices[1]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["judge", "encoder"])
    parser.add_argument("data")
    args = parser.parse_args()
    df = pd.read_parquet(args.data)
    model = NeuralModel(args.name)
    prefix = Path("research") / (Path(args.data).stem + "_" + args.name)
    for start in range(0, len(df), 128):
        destination = Path(f"{prefix}_{start}.npz")
        batch = df.iloc[start:start + 128]
        if destination.exists():
            with np.load(destination) as old:
                if np.array_equal(old["ids"], batch.id.to_numpy(dtype=str)):
                    continue
        scores = [model.run(batch.text.iloc[i:i + 4]) for i in range(0, len(batch), 4)]
        np.savez_compressed(destination, ids=batch.id.to_numpy(dtype=str), values=np.concatenate(scores))
        print(start + len(batch), len(df), flush=True)
