"""Compare item-level predictions on the meal used in the earlier project example."""

import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from score import parse_items

HERE = Path(__file__).resolve().parent
VLM = HERE.parent
DATA = VLM.parent / "NutriScan_baseline/data/nutrition5k_dataset"
RESULTS = HERE / "results"


def read_dish(path, dish):
    with path.open() as handle:
        return next(record for record in map(json.loads, handle) if record["dish_id"] == dish)


def main():
    previous = json.loads((VLM / "ingredient_pipeline/results/meal_example.json").read_text())
    dish = previous["dish_id"]
    true = Counter()
    for path in sorted((DATA / "metadata").glob("dish_metadata_cafe*.csv")):
        with path.open(encoding="latin1", newline="") as handle:
            for row in csv.reader(handle):
                if row[0] == dish:
                    for i in range(6, len(row), 7):
                        true[row[i + 1].strip().casefold()] += float(row[i + 3])

    gram_record = read_dish(VLM / "ingredient_qwen35/results/lookup_dishes_lora.jsonl", dish)
    from_grams = Counter()
    for item in gram_record["items"]:
        from_grams[item["food"].strip().casefold()] += item["contribution"]["calories_kcal"]

    raw = read_dish(RESULTS / "item_kcal_lora_raw.jsonl", dish)
    direct = Counter()
    prediction = parse_items(raw["response"])
    if prediction.items is None:
        raise ValueError(f"No valid kcal breakdown for the earlier example {dish}")
    for item in prediction.items:
        direct[item["food"].strip().casefold()] += item["calories_kcal"]
    groups = [true, from_grams, direct]
    names = sorted(set().union(*groups), key=lambda name: (-true[name], name))
    source = dict(dish_id=dish, annotated=dict(true), from_grams=dict(from_grams), item_kcal=dict(direct))
    (RESULTS / "meal_example.json").write_text(json.dumps(source, indent=2) + "\n")

    plt.rcParams["font.family"] = ["DejaVu Sans", "Droid Sans Fallback"]
    fig, (photo, table) = plt.subplots(
        1, 2, figsize=(10.4, 4.0 + 0.18 * max(0, len(names) - 4)),
        gridspec_kw={"width_ratios": [1, 1.7]},
    )
    fig.subplots_adjust(left=0.025, right=0.98, top=0.82, bottom=0.15, wspace=0.07)
    with Image.open(DATA / "imagery/realsense_overhead" / dish / "rgb.png") as image:
        photo.imshow(image.convert("RGB"))
    for ax in (photo, table):
        ax.axis("off")
    cells = [[name, *(f"{g[name]:.1f}" if name in g else "—" for g in groups)] for name in names]
    cells.append(["整餐合计", *(f"{sum(g.values()):.1f}" for g in groups)])
    grid = table.table(
        cellText=cells, colLabels=["食材", "标注", "估克数查表", "直接估食材热量"],
        colWidths=[0.33, 0.15, 0.23, 0.29], cellLoc="center", bbox=[0, 0.03, 1, 0.93],
    )
    grid.auto_set_font_size(False)
    grid.set_fontsize(10)
    for (row, col), cell in grid.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#DEE9ED" if row == 0 else "#E8F1EC" if row == len(cells) else "#F5F7F7")
        if col == 0:
            cell.get_text().set_ha("left")
    fig.suptitle("同一张餐图，两种 Qwen3.5-9B LoRA 给每项食材分配了多少热量？", y=0.94, fontsize=15)
    fig.text(0.035, 0.06, f"{dish}   ·   单位为 kcal，横线表示未列出。", fontsize=10, color="#324951")
    fig.savefig(RESULTS / "meal_example.png", dpi=175, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
