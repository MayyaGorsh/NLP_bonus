from pathlib import Path

import numpy as np
import onnxruntime as rt
from tokenizers import Tokenizer


class Encoder:
    def __init__(self, folder):
        folder = Path(folder)
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        options = rt.SessionOptions()
        options.intra_op_num_threads = 3
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.graph_optimization_level = rt.GraphOptimizationLevel.ORT_ENABLE_BASIC
        options.add_session_config_entry("session.disable_prepacking", "1")
        self.model = rt.InferenceSession(str(folder / "encoder.onnx"), options, providers=["CPUExecutionProvider"])

    def encode(self, text):
        text = text.strip()
        if len(text) > 4000:
            text = text[:2600] + " " + text[-1400:]
        tokens = self.tokenizer.encode(text, add_special_tokens=False).ids
        if len(tokens) > 126:
            tokens = tokens[:84] + tokens[-42:]
        ids = np.array([[0, *tokens, 2]], dtype=np.int64)
        logits, vector = self.model.run(["logits", "/classifier/Gather_output_0"], {"input_ids": ids, "attention_mask": np.ones_like(ids)})
        return np.append(vector[0], logits[0, 1] - logits[0, 0]).astype("float32")
