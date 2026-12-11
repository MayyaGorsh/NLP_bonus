from difflib import SequenceMatcher

import numpy as np
import pandas as pd

from collect_m4 import fingerprint
from neural import NeuralModel


def generate(model, prompt):
    message = "<|im_start|>system\nYou are a helpful writing assistant.<|im_end|>\n<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n"
    ids = model.tokenizer.encode(message, add_special_tokens=False).ids
    cache = {item.name: np.empty((1, 3, 0, 64), np.float32) for item in model.session.get_inputs() if item.name.startswith("past_key_values")}
    result = []
    pos = 0
    for _ in range(110):
        end = pos + len(ids)
        inputs = dict(input_ids=np.array([ids], np.int64), attention_mask=np.ones((1, end), np.int64),
                      position_ids=np.arange(pos, end, dtype=np.int64)[None, :], **cache)
        logits, *presents = model.session.run(None, inputs)
        token = int(logits[0, -1].argmax())
        if token in (0, 2):
            break
        result.append(token)
        cache = dict(zip(cache, presents))
        ids, pos = [token], end
    return model.tokenizer.decode(result).strip()


if __name__ == "__main__":
    model = NeuralModel("judge")
    pairs = pd.read_parquet("data/pairs.parquet")
    subset = pairs[(pairs.domain == "wikipedia") & pairs.label.eq(0)]
    subset = subset[subset.text.str.contains(r"(?i)\b(?:football|village|composer|sport|painter|film|musician|singer|museum|artist|dancer|pianist|stadium|basketball)\b")]
    extra = []
    for i, row in enumerate(subset.head(32).to_dict("records")):
        words = row["text"].split()
        if i % 2:
            prompt = "Continue this article in English in the same style. Give only the continuation.\n" + " ".join(words[:26])
            task = "продолжение"
        else:
            prompt = "Summarize this article in English in three sentences. Return only the summary.\n" + " ".join(words[:100])
            task = "пересказ"
        output = generate(model, prompt)
        if len(output) >= 40 and fingerprint(output) not in set(pairs.id) and not any(r["id"] == fingerprint(output) for r in extra):
            extra.append(dict(row, text=output, length=len(output), label=1, generator="SmolLM2-135M-Instruct",
                              id=fingerprint(output), prompt=prompt, task=task))
    pd.concat([pairs, pd.DataFrame(extra)], ignore_index=True).to_parquet("data/corpus.parquet", index=False)

    public = pd.read_parquet("data/public.parquet")
    chosen = ["4d4d40b5a600cb4b", "fbe6766301d1e5ca", "bd7d597ae8c4eb43", "965a1e926361de85",
              "3740f115189a790d", "956c1c8c84fd0872", "732717cdfca9d0f8", "370f2744de53fd18"]
    attacks = []
    for row in public.set_index("id").loc[chosen].itertuples():
        original = " ".join(row.text.split()[:90])
        instruction = "Rephrase the passage with different wording. Keep the facts. Output only the new passage." if row.label else "Copyedit spelling and grammar only. Keep the wording and facts. Return only the corrected passage."
        prompt = instruction + "\n" + original
        changed = generate(model, prompt)
        attacks.append(dict(id=row.Index, label=row.label, prompt=prompt, original=original, changed=changed,
                            similarity=SequenceMatcher(None, original, changed).ratio()))
    pd.DataFrame(attacks).to_parquet("data/edits.parquet", index=False)
