"""Render a report-ready five-target comparison from an evaluated run."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = ("released_resnet50", "zero_shot", "lora")
NAMES = ("ResNet-50", "Zero-shot", "LoRA")
COLORS = ("#627083", "#B76825", "#23786B")
TARGETS = (
    ("calories_kcal", "Energy", "kcal"),
    ("mass_g", "Mass", "g"),
    ("protein_g", "Protein", "g"),
    ("carb_g", "Carbohydrate", "g"),
    ("fat_g", "Fat", "g"),
)


def main():
    results = Path(__file__).resolve().parents[1] / "results"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=results)
    args = parser.parse_args()
    summary = json.loads((args.results / "comparison.json").read_text())
    metrics = summary["scoreable_by_model"]
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.9))
    fig.subplots_adjust(left=0.05, right=0.994, bottom=0.26, top=0.77, wspace=0.38)
    for ax, (field, name, unit) in zip(axes, TARGETS):
        values = [metrics[model]["targets"][field]["mae"] for model in MODELS]
        limit = max([v for v in values if v is not None] + [1]) * 1.22
        ax.set_ylim(0, limit)
        ax.set_axisbelow(True)
        ax.yaxis.grid(color="#E4E7E9")
        for i, value in enumerate(values):
            if value is None:
                ax.text(i, limit * 0.025, "N/A", ha="center", color="#444444")
            else:
                ax.bar(i, value, width=0.66, color=COLORS[i])
                ax.text(
                    i, value + 0.023 * limit, f"{value:.1f}", ha="center", fontsize=10
                )
        ax.set_title(
            f"{name} ({unit})", loc="left", fontsize=12, fontweight="semibold", pad=10
        )
        ax.set_xticks(range(3), NAMES, size=8.5)
        ax.tick_params(axis="both", length=0, colors="#343C42")
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#899097")
    fig.suptitle(
        "Meal-level mean absolute error",
        x=0.05,
        ha="left",
        fontsize=17,
        fontweight="bold",
        y=0.965,
    )
    counts = "   ".join(
        f"{name} {metrics[m]['scoreable']}/{summary['test_dishes']}"
        for m, name in zip(MODELS, NAMES)
    )
    fig.text(0.05, 0.10, f"Scoreable meals:   {counts}", fontsize=10)
    fig.text(
        0.05,
        0.052,
        "Reference author's random split. Each panel uses its own scale; lower values indicate smaller errors.",
        fontsize=9,
        color="#48545C",
    )
    fig.savefig(args.results / "mae_comparison.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
