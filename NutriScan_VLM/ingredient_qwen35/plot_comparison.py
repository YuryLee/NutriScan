"""Plot the baseline and the two Qwen sizes on their shared scoreable meals."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


RESULTS = Path(__file__).resolve().parent / "results"
MODELS = [
    ("released_resnet50", "ResNet-50  作者权重", "#415260"),
    ("ingredient_3b_zero_shot", "3B  零样本", "#92ACBF"),
    ("ingredient_9b_zero_shot", "9B  零样本", "#3A759E"),
    ("ingredient_3b_lora", "3B  LoRA", "#83ADA1"),
    ("ingredient_9b_lora", "9B  LoRA", "#24765F"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    results = parser.parse_args().results
    data = json.loads((results / "experiment_metrics.json").read_text())
    scores = data["common_sample_scores"]
    plt.rcParams["font.family"] = ["DejaVu Sans", "Droid Sans Fallback"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True)
    fig.subplots_adjust(left=0.205, right=0.98, bottom=0.16, top=0.79, wspace=0.14)
    for ax, (field, title) in zip(
        axes, [("calories_kcal", "热量 MAE (kcal)"), ("mass_g", "整餐重量 MAE (g)")]
    ):
        values = [scores[key]["mae"][field] for key, _, _ in MODELS]
        ax.barh(
            range(len(MODELS)),
            values,
            color=[entry[2] for entry in MODELS],
            height=0.62,
        )
        for i, value in enumerate(values):
            ax.text(
                value + max(values) * 0.018, i, f"{value:.1f}", va="center", fontsize=9
            )
        ax.set_xlim(0, max(values) * 1.19)
        ax.set_title(title, loc="left", fontsize=12)
        ax.set_yticks(range(len(MODELS)), [label for _, label, _ in MODELS])
        ax.tick_params(length=0, labelsize=9)
        ax.grid(axis="x", color="#E6EBED")
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].invert_yaxis()
    fig.suptitle(
        "逐食材识别与估重后的整餐误差", x=0.018, ha="left", y=0.97, fontsize=16
    )
    fig.text(
        0.018,
        0.025,
        f"作者测试集，共同可评 {data['common_n']}/{data['test_dishes']} 份餐图。3B 为 Qwen2.5-VL-3B，9B 为 Qwen3.5-9B。误差越低越好。",
        fontsize=9,
    )
    fig.savefig(results / "energy_mass_comparison.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
