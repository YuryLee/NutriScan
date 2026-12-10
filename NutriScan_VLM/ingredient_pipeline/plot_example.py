"""Show an actual held-out meal close to the median absolute calorie error."""

import json
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from PIL import Image

from evaluate_ingredients import BASELINE, ground_truth, read_catalog


ROOT = Path(__file__).resolve().parent


def main():
    truth, annotations = ground_truth()
    catalog = read_catalog()
    path = ROOT / "results/lookup_dishes_lora.jsonl"
    with path.open() as file:
        records = [r for line in file if (r := json.loads(line))["totals"] is not None]

    def calorie_error(r):
        return abs(r["totals"]["calories_kcal"] - truth[r["dish_id"]]["calories_kcal"])

    typical = median(map(calorie_error, records))
    succinct = [r for r in records if 2 <= len(r["items"]) <= 5]
    record = min(
        succinct, key=lambda r: (abs(calorie_error(r) - typical), r["dish_id"])
    )
    dish = record["dish_id"]
    observed = annotations[dish]
    hit_ids = {item["ingredient_id"] for item in record["items"]}
    missed = [
        catalog[i]["ingr"]
        for i in sorted(observed.keys() - hit_ids, key=observed.get, reverse=True)
    ]
    evidence = {
        "dish_id": dish,
        "median_absolute_kcal_error": typical,
        "dish_absolute_kcal_error": calorie_error(record),
        "true_totals": truth[dish],
        "estimated_totals": record["totals"],
        "items": record["items"],
        "annotated_grams": {catalog[i]["ingr"]: g for i, g in observed.items()},
        "unreported_ingredient_names": missed,
    }
    (ROOT / "results/meal_example.json").write_text(
        json.dumps(evidence, indent=2) + "\n"
    )

    chinese = FontProperties(
        fname="/usr/share/fonts/truetype/arphic-gbsn00lp/gbsn00lp.ttf"
    )
    fig = plt.figure(figsize=(12.4, 5.4), facecolor="white")
    fig.text(
        0.045, 0.91, "一份测试餐的食材、份量与热量", fontproperties=chinese, size=21
    )
    fig.text(
        0.046,
        0.85,
        f"{dish}   /   Qwen2.5-VL + ingredient LoRA",
        color="#52606b",
        size=10,
    )
    left = fig.add_axes([0.045, 0.20, 0.37, 0.59])
    left.axis("off")
    photo_path = (
        BASELINE
        / "data/nutrition5k_dataset/imagery/realsense_overhead"
        / dish
        / "rgb.png"
    )
    with Image.open(photo_path) as image:
        left.imshow(image.convert("RGB"))
    right = fig.add_axes([0.448, 0.20, 0.525, 0.59])
    right.axis("off")
    x = [0, 0.49, 0.66, 0.83, 0.99]
    headers = ["识别食材", "估计 g", "标注 g", "kcal/g", "估计 kcal"]
    for n, title in enumerate(headers):
        right.text(
            x[n],
            0.94,
            title,
            fontproperties=chinese,
            size=11,
            ha="left" if n == 0 else "right",
            transform=right.transAxes,
            color="#556169",
        )
    right.plot([0, 1], [0.89, 0.89], color="#abc2bd", transform=right.transAxes, lw=1)
    for n, item in enumerate(record["items"]):
        actual = observed.get(item["ingredient_id"])
        density = item["density"]["calories_kcal"]
        values = [
            item["food"],
            f"{item['grams']:.1f}",
            f"{actual:.1f}" if actual is not None else "—",
            f"{density:.2f}",
            f"{item['grams'] * density:.1f}",
        ]
        for j, value in enumerate(values):
            right.text(
                x[j],
                0.80 - 0.12 * n,
                value,
                ha="left" if j == 0 else "right",
                size=11,
                transform=right.transAxes,
            )
    true = truth[dish]["calories_kcal"]
    pred = record["totals"]["calories_kcal"]
    fig.text(
        0.448,
        0.21,
        f"整餐估计 {pred:.1f} kcal     标注 {true:.1f} kcal",
        fontproperties=chinese,
        size=15,
        color="#16604f",
    )
    fig.text(
        0.045,
        0.105,
        f"选例规则：在模型列出 2 至 5 项的餐食中，选取热量绝对误差最接近全体中位数（{typical:.1f} kcal）的一份。",
        fontproperties=chinese,
        size=10,
        color="#52606b",
    )
    fig.text(
        0.045,
        0.055,
        f"标注克数按食材 ID 对齐。未匹配显示为横线。本餐另有 {len(missed)} 种标注食材未被列出。",
        fontproperties=chinese,
        size=10,
        color="#52606b",
    )
    fig.savefig(ROOT / "results/meal_example.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
