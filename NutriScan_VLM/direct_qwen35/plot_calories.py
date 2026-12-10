"""Compare the two Qwen3.5-9B adapters on the same meals and calorie scale."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


MODELS = (
    ("direct_9b_lora", "从照片直接预测", "#256396"),
    ("ingredient_9b_lora", "逐项估重后查表", "#207568"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    folder = parser.parse_args().results
    by_model = {model: {} for model, _, _ in MODELS}
    with (folder / "scored_predictions.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            if row["model"] in by_model and row["pred_calories_kcal"]:
                by_model[row["model"]][row["dish_id"]] = (
                    float(row["true_calories_kcal"]), float(row["pred_calories_kcal"])
                )
    meals = sorted(set.intersection(*(set(rows) for rows in by_model.values())))
    bounds = [n for rows in by_model.values() for meal in meals for n in rows[meal]]
    lo = min(0, math.floor(min(bounds) / 100) * 100)
    hi = math.ceil(max(bounds) / 100) * 100

    plt.rcParams["font.family"] = ["DejaVu Sans", "Droid Sans Fallback"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.8), sharex=True, sharey=True)
    fig.subplots_adjust(top=0.82, bottom=0.20, left=0.086, right=0.98, wspace=0.13)
    for ax, (model, label, color) in zip(axes, MODELS):
        true, pred = zip(*(by_model[model][meal] for meal in meals))
        mae = sum(abs(a - b) for a, b in zip(pred, true)) / len(meals)
        ax.plot([lo, hi], [lo, hi], color="#58636A", lw=1, ls="--")
        ax.scatter(true, pred, color=color, s=12, alpha=0.43, edgecolors="none")
        ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal", xlabel="真实热量 (kcal)")
        ax.set_title(f"{label}   ·   MAE {mae:.1f} kcal", fontsize=11)
        ax.grid(color="#DBE2E4", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=3, labelsize=9)
    axes[0].set_ylabel("预测热量 (kcal)")
    fig.suptitle("Qwen3.5-9B 微调后，每餐热量预测与真值", fontsize=16, y=0.96)
    fig.text(0.086, 0.051, f"每个点代表一餐，两图使用相同的 {len(meals)} 餐。虚线表示预测等于真值，线下为低估。", fontsize=9)
    fig.savefig(folder / "calorie_predictions.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
