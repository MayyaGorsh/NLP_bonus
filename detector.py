import re
from collections import Counter

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize


def features(text):
    text = text.strip()
    size = len(text)
    if size > 9000:
        text = text[:6000] + "\n" + text[-3000:]
    words = re.findall(r"[^\W\d_]+", text.lower())
    lines = [s for s in text.splitlines() if s.strip()]
    sentences = re.split(r"(?<=[.!?…。！？])\s+", text)
    freq = Counter(words)
    n = max(1, len(text))
    k = max(1, len(words))
    result = [np.log1p(size), len(lines) / n, len(sentences) / n, k / n, len(freq) / k,
              sum(len(w) == 1 for w in words) / k, sum(len(w) > 10 for w in words) / k,
              sum(v == 1 for v in freq.values()) / k, max(freq.values(), default=0) / k,
              len(set(zip(words, words[1:]))) / k, sum(c.isdigit() for c in text) / n,
              sum(c.isupper() for c in text) / n, sum(c.isalpha() for c in text) / n]
    for values in ([len(x) for x in lines], [len(x) for x in sentences], [len(x) for x in words]):
        a = np.array(values or [0])
        result.extend([a.mean(), a.std(), *np.percentile(a, [10, 50, 90]), a.max()])
    for char in "\n\t#*|_~<>[]{}()/\\:;,'\"!?.…“”«»—–-•@%=+":
        result.append(text.count(char) / n)
    for pattern in [r"\n\n", r"\n{3,}", r" {2,}", r"  \n", r" {2,}\S", r"\n  +\S", r"\*\*", r"\x60{3}",
                    r"(?m)^\s*#{1,6}\s", r"(?m)^\s*[-*•]\s", r"(?m)^\s*\d+[.)]\s", r"https?://",
                    r"\d{4}", r"[.!?]\s+[A-ZА-Я]", r"\b[A-ZА-Я]{2,}\b", r"[a-zа-я][A-ZА-Я]"]:
        result.append(len(re.findall(pattern, text)) / n)
    result.extend([text.startswith("#"), text.startswith("**"), text.startswith("|"), text.endswith((".", "!", "?")),
                   text.endswith(("*", "_", "#", "|")), len(set(x.lower().strip() for x in lines)) / max(1, len(lines))])
    return result


def matrices(texts):
    texts = [s.strip() for s in texts]
    style = np.array([features(s) for s in texts], dtype=np.float32)
    chars = HashingVectorizer(analyzer="char_wb", ngram_range=(2, 4), n_features=131072,
                              alternate_sign=False, norm=None, dtype=np.float32)
    counts = chars.transform([s[:3500] for s in texts])
    raw = HashingVectorizer(analyzer="char", ngram_range=(3, 5), n_features=262144, alternate_sign=False,
                            binary=True, norm=None, dtype=np.float32)
    # сохраняем пробелы внутри страницы
    marked = [s[:4500].replace(" ", "␣").replace("\n", "↵").replace("\t", "⇥") for s in texts]
    return style, counts, raw.transform(marked)


def fit_models(style, counts, raw, labels, weight):
    tree = HistGradientBoostingClassifier(max_iter=220, learning_rate=0.07, max_leaf_nodes=15,
                                          l2_regularization=1.5, early_stopping=False, random_state=42)
    tree.fit(style, labels, sample_weight=weight)
    tfidf = TfidfTransformer(sublinear_tf=True)
    lr = LogisticRegression(C=8, solver="liblinear", max_iter=500, random_state=42)
    lr.fit(tfidf.fit_transform(counts), labels, sample_weight=weight)
    class_rates = []
    for label in [0, 1]:
        mask = labels == label
        freq = np.asarray(raw[mask].T @ weight[mask]).ravel()
        class_rates.append((freq + 1) / (weight[mask].sum() + 1))
    ratio = np.log(class_rates[1] / class_rates[0]).astype(np.float32)
    nb = LogisticRegression(C=16, solver="liblinear", max_iter=500, random_state=42)
    nb.fit(normalize(raw.multiply(ratio)), labels, sample_weight=weight)
    return tree, tfidf, lr, ratio, nb


def scores(model, style, counts, raw):
    tree, tfidf, lr, ratio, nb = model
    a = tree.predict_proba(style)[:, 1]
    b = lr.predict_proba(tfidf.transform(counts))[:, 1]
    c = nb.predict_proba(normalize(raw.multiply(ratio)))[:, 1]
    return {"style": a, "chars": b, "nb": c, "ensemble": 0.2 * a + 0.3 * b + 0.5 * c}
