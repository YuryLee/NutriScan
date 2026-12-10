"""Plot five methods on the subset of meals with complete results from all five."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


RESULTS = Path(__file__).resolve().parent / "results"
METHODS = (
    ("released_resnet50", "ResNet-50 · 作者权重", "#566575"),
    ("zero_shot", "Qwen 直接预测 · 零样本", "#7797AD"),
    ("lora", "Qwen 直接预测 · LoRA", "#32678E"),
    ("ingredient_zero_shot", "逐食材查表 · 零样本", "#83AD9A"),
    ("ingredient_lora", "逐食材查表 · LoRA", "#29795C"),
)


def main():
    data = json.loads((RESULTS / "experiment_metrics.json").read_text())
    metrics = data["common_sample_scores"]
    plt.rcParams["font.family"] = ["DejaVu Sans", "Droid Sans Fallback"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.45), sharey=True)
    fig.subplots_adjust(left=0.205, right=0.985, bottom=0.18, top=0.78, wspace=0.14)
    for ax, (field, title) in zip(
        axes, (("calories_kcal", "热量误差 (kcal)"), ("mass_g", "整盘重量误差 (g)"))
    ):
        values = [metrics[name]["mae"][field] for name, _, _ in METHODS]
        for j, ((_, _, color), value) in enumerate(zip(METHODS, values)):
            ax.barh(j, value, height=0.63, color=color)
            ax.text(
                value + max(values) * 0.025, j, f"{value:.1f}", va="center", fontsize=9
            )
        ax.set_xlim(0, max(values) * 1.20)
        ax.set_title(title, loc="left", fontsize=12)
        ax.set_yticks(range(len(METHODS)), [name for _, name, _ in METHODS], fontsize=9)
        ax.tick_params(length=0, labelsize=9)
        ax.grid(axis="x", color="#E7EBEF")
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].invert_yaxis()
    fig.suptitle("餐食估算的平均绝对误差", x=0.012, ha="left", fontsize=16, y=0.965)
    fig.text(
        0.012,
        0.025,
        f"作者随机测试集。共同可评 {data['common_n']}/{data['test_dishes']} 份，数值越低越好。",
        fontsize=9,
    )
    fig.savefig(RESULTS / "energy_mass_comparison.png", dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
