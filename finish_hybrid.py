import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import psutil

from evaluate import core


def run(source, dest):
    start = time.perf_counter()
    task = subprocess.Popen([sys.executable, "predict.py", "--model", "hybrid", "--input", str(source), "--output", str(dest)])
    status = psutil.Process(task.pid)
    ram = 0
    while task.poll() is None:
        try:
            ram = max(ram, status.memory_info().rss)
        except psutil.NoSuchProcess:
            break
        time.sleep(0.25)
    if task.wait():
        raise RuntimeError("Разметка прервалась")
    return round(time.perf_counter() - start, 2), round(ram / 2**20)


if __name__ == "__main__":
    public = pd.read_parquet("data/public.parquet")
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        run("data/sample_input.jsonl", "results/sample_hybrid.csv")
        sample = pd.read_json("data/sample_input.jsonl", lines=True, dtype={"id": str})
        pred = pd.read_csv("results/sample_hybrid.csv", dtype={"id": str})
        assert list(pred.id) == list(sample.id) and list(pred.columns) == ["id", "score", "pred"]
        batch = public.sample(3000, random_state=42)[["id", "text"]]
        batch.to_json(folder / "rows.jsonl", orient="records", lines=True, force_ascii=False)
        seconds, ram = run(folder / "rows.jsonl", folder / "result.csv")
        a = pd.read_csv(folder / "result.csv", dtype={"id": str})
        assert list(a.id) == list(batch.id) and np.isfinite(a.score).all() and a.pred.isin([0, 1]).all()
        edge = pd.DataFrame(dict(id=["001", "long", "blank"], text=["猫", "абв x " * 108333, ""]))
        repeated = pd.concat([edge, batch.iloc[::-1].iloc[:80]])
        repeated.to_json(folder / "repeat.jsonl", orient="records", lines=True, force_ascii=False)
        run(folder / "repeat.jsonl", folder / "repeat.csv")
        b = pd.read_csv(folder / "repeat.csv", dtype={"id": str})
        assert list(b.id) == list(repeated.id) and np.isfinite(b.score).all()
        c = b.iloc[len(edge):].merge(a, on="id", validate="one_to_one")
        delta = float(np.max(np.abs(c.score_x - c.score_y)))
        assert (c.pred_x == c.pred_y).all() and delta <= 0.001
    base = json.loads(Path("results/metrics_ensemble.json").read_text())
    new = json.loads(Path("results/metrics_hybrid.json").read_text())
    chosen = "hybrid" if seconds < 1800 and new["pr_auc"] > base["pr_auc"] and new["f1"] >= base["f1"] - 0.005 else "classic"
    summary = dict(default=chosen, seconds_3000=seconds, peak_mib=ram, max_diff=delta, repeats=len(c),
                   head_sha256=hashlib.sha256(Path("weights/hybrid.joblib").read_bytes()).hexdigest())
    Path("results/check_hybrid.json").write_text(json.dumps(summary, indent=2))
    select = Path("weights/selection.json")
    select.with_suffix(".tmp").write_text(json.dumps({"default": chosen}))
    select.with_suffix(".tmp").replace(select)
    ext = pd.read_csv("results/hybrid_external.csv")
    audit = json.loads(Path("results/hybrid_run.json").read_text())
    report = ["# Детектор после расширения корпуса", "",
              "Для нового варианта использованы два квантованных трансформера. XLM-R даёт вектор из 768 чисел и скор. Для русских текстов добавлен скор ruBERT. Веса обоих трансформеров фиксированы. На размеченных данных обучены сеть со слоями на 256 и 64 нейрона и бустинг по статистикам текста и скорам. Их прогноз объединяется с прогнозом прежней модели.", "",
              f"Из дополнительного корпуса в обучение вошли {audit['extra_train']} строк. Сравнение ниже проведено на прежних пяти разбиениях по сайтам. Доля нейросетевой ветки и порог выбирались на валидационной части каждого разбиения. Для финальной модели доля составила {audit['final_blend']:.2f}, порог {audit['final_cut']:.4f}.", "",
              "| Модель | PR-AUC | ROC-AUC | TPR при FPR 1% | F1 |", "|---|---:|---:|---:|---:|"]
    for name, result in [("Прежний ансамбль", base), ("С трансформерами", new)]:
        report.append("| " + name + " | " + " | ".join(f"{result[k]:.4f}" for k in ["pr_auc","roc_auc","tpr_at_fpr_1pct","f1"]) + " |")
    report.extend(["", "## Дополнительные отложенные данные", "", "| Источник | Документов | PR-AUC | F1 |", "|---|---:|---:|---:|"])
    for name, group in ext.groupby("source"):
        if group.label.nunique() == 2:
            metrics = core(group.label.to_numpy(), group.score.to_numpy(), group.pred.to_numpy())
            report.append(f"| {name} | {len(group)} | {metrics['pr_auc']:.3f} | {metrics['f1']:.3f} |")
    report.extend(["", f"На CPU новый вариант разметил 3 000 документов за {seconds} с. Пиковое потребление процесса при замере составило {ram} МиБ. На повторных 80 документах метки совпали, максимальная разница скоров {delta:.6f}. Для стандартной команды выбран вариант {chosen}.", "",
                   "Срезы Common Crawl и эксперименты с исключением генератора в основном отчёте относятся к исходным моделям. Итоговый балл определяет закрытая выборка."])
    Path("HYBRID.md").write_text("\n".join(report) + "\n", encoding="utf8")
    print(summary, flush=True)
