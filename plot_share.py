from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

df = pd.read_csv("cc_share.csv")
fig, axes = plt.subplots(2, 1, figsize=(7.8, 5.3), sharex=True, constrained_layout=True)
for ax, lang, name in zip(axes, ["en", "ru"], ["Английский", "Русский"]):
    data = df[(df.domain == "all") & (df.lang == lang)].sort_values("year")
    year = data.year.to_numpy()
    ax.fill_between(year, data.ci_low.to_numpy(), data.ci_high.to_numpy(), color="#c5dfed", label="Интервал 95%")
    ax.plot(year, data.corrected_share, color="#145b7a", marker="o", markersize=4, label="С поправкой")
    ax.plot(year, data.raw_share, color="#9d4c30", marker=".", linestyle="--", label="Срабатывания")
    ax.axvline(2022.9, color="#716d69", linewidth=1, linestyle=":")
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylim(0, min(1.02, max(df.loc[df.domain == "all", "ci_high"].max(), 0.2) + 0.03))
    ax.set_title(name, loc="left")
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(loc="upper left", ncol=3, fontsize=8)
axes[1].set_xticks(np.arange(df.year.min(), df.year.max() + 1))
axes[1].set_xlabel("Год обхода страницы")
fig.savefig(Path("results/cc_share.png"), dpi=160)
