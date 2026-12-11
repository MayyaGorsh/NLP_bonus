from pathlib import Path
import re

import numpy as np
import onnxruntime as rt
from tokenizers import Tokenizer


class RussianEncoder:
    def __init__(self, folder):
        folder = Path(folder)
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=192)
        self.tokenizer.no_padding()
        options = rt.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.model = rt.InferenceSession(str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"])

    def score(self, text):
        s = text.strip()[:5000]
        if len(re.findall(r"[а-яё]", s[:600], flags=re.I)) < 8:
            return 0.
        tokens = np.array([self.tokenizer.encode(s).ids], dtype=np.int64)
        out = self.model.run(["logits"], {"input_ids": tokens, "attention_mask": np.ones_like(tokens)})[0]
        return float(out[0, 1] - out[0, 0])


def candidate(models, vectors, style):
    normal, head, tree = models
    prob = head.predict_proba(normal.transform(vectors))[:, 1]
    tree_input = np.column_stack((style, vectors[:, -2:]))
    return .55 * prob + .45 * tree.predict_proba(tree_input)[:, 1]
