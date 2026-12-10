"""Plot energy errors on the exact same DFood-TJ images for every model."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
labels = {
    "direct9b_zero": "Qwen 9B direct, zero-shot",
    "direct9b": "Qwen 9B direct, LoRA",
    "grams9b": "Qwen 9B grams + lookup, LoRA",
    "direct3b": "Qwen 3B direct, LoRA",
    "foodlmm": "FoodLMM-Chat, fixed template",
    "grams9b_zero": "Qwen 9B grams + lookup, zero-shot",
    "itemkcal9b": "Qwen 9B kcal per food, LoRA",
    "resnet50": "Course ResNet-50",
}
with (ROOT / "by_food_count.csv").open() as handle:
    records = {(r["stratum"], r["model"]): r for r in csv.DictReader(handle) if r["target"] == "calories"}

fig, ax = plt.subplots(figsize=(8.6, 4.35), layout="constrained")
ys = np.arange(len(labels))
for style, name, caption, offset in (
    ("#206688", "one_common", "Single labeled food", -0.18),
    ("#B04E2C", "multiple_common", "Multiple labeled foods", 0.18),
):
    rows = [records[name, model] for model in labels]
    scores = [float(r["mae"]) for r in rows]
    bars = ax.barh(ys + offset, scores, height=0.32, color=style, label=f"{caption} (n={rows[0]['valid_n']})")
    ax.bar_label(bars, fmt="%.0f", padding=3, fontsize=8, color=style)
ax.set_yticks(ys, labels.values(), fontsize=9)
ax.invert_yaxis()
ax.set(xlim=(0, 280), xlabel="Calorie mean absolute error (kcal)")
ax.set_title("DFood-TJ cross-dataset test", loc="left", fontweight="bold")
ax.set_axisbelow(True)
ax.grid(axis="x", color="#e0e4e6", linewidth=0.7)
ax.spines[["left", "right", "top"]].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.legend(loc="lower center", bbox_to_anchor=(0.48, -0.30), ncol=2, frameon=False, fontsize=9)
fig.savefig(ROOT / "calorie_mae_by_food_count.png", dpi=190)
