"""Write per-food kcal targets from Nutrition5k's annotated training-dish rows."""

from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

from kcal_prompt import PROMPT

HERE = Path(__file__).resolve().parent
BASELINE = HERE.parents[1] / "NutriScan_baseline"
METADATA = BASELINE / "data/nutrition5k_dataset/metadata"
TRAIN = BASELINE / "manifests/author_train_candidate.csv"


def main():
    with TRAIN.open(newline="") as file:
        meals = {row["dish_id"]: float(row["calories"]) for row in csv.DictReader(file)}
    if len(meals) != 2595:
        raise ValueError("Unexpected training split")
    with (METADATA / "ingredients_metadata.csv").open(
        encoding="latin-1", newline=""
    ) as file:
        foods = {int(row["id"]): row for row in csv.DictReader(file)}

    answers = {}
    stats = Counter()
    max_density_error = max_total_error = max_rounded_error = 0.0
    for path in sorted(METADATA.glob("dish_metadata_cafe*.csv")):
        with path.open(encoding="latin-1", newline="") as file:
            for row in csv.reader(file):
                dish = row[0]
                if dish not in meals:
                    continue
                if dish in answers or (len(row) - 6) % 7:
                    raise ValueError(f"Duplicate or malformed training row for {dish}")
                calories = defaultdict(float)
                for col in range(6, len(row), 7):
                    record = foods[int(row[col].removeprefix("ingr_"))]
                    name = record["ingr"].strip()
                    # Read the annotated contribution directly. Mass and public density
                    # are used only for the independent column/unit cross-check.
                    kcal = float(row[col + 3])
                    mass = float(row[col + 2])
                    if (
                        not math.isfinite(kcal)
                        or kcal < 0
                        or not math.isfinite(mass)
                        or mass <= 0
                    ):
                        raise ValueError(f"Invalid ingredient record in {dish}")
                    max_density_error = max(
                        max_density_error, abs(kcal - mass * float(record["cal/g"]))
                    )
                    stats["source_items"] += 1
                    stats["source_zero_kcal_items"] += kcal == 0
                    stats["merged_same_name_rows"] += name in calories
                    calories[name] += kcal
                true_total = meals[dish]
                max_total_error = max(
                    max_total_error,
                    abs(float(row[1]) - true_total),
                    abs(math.fsum(calories.values()) - true_total),
                )
                # Positive-mass items with zero kcal (e.g. water) remain named.
                items = [
                    {"food": name, "calories_kcal": round(value, 1)}
                    for name, value in sorted(
                        calories.items(), key=lambda pair: (-pair[1], pair[0])
                    )
                ]
                rounded_total = math.fsum(item["calories_kcal"] for item in items)
                max_rounded_error = max(
                    max_rounded_error, abs(rounded_total - true_total)
                )
                stats["target_items"] += len(items)
                stats["target_zero_kcal_items"] += sum(
                    x["calories_kcal"] == 0 for x in items
                )
                answers[dish] = {"items": items}
    if (
        set(answers) != meals.keys()
        or max_density_error > 0.001
        or max_total_error > 0.001
    ):
        raise ValueError(
            f"Training annotation checks failed: {max_density_error}, {max_total_error}"
        )

    out = HERE / "training_data.json"
    out.write_text(
        json.dumps({"prompt": PROMPT, "answers": answers}, ensure_ascii=False)
    )
    provenance = {
        "dishes": len(meals),
        **stats,
        "source": "Annotated ingredient kcal, offset +3 in each 7-column ingredient record",
        "max_abs_kcal_minus_grams_times_public_density": max_density_error,
        "max_abs_unrounded_sum_or_source_total_minus_manifest": max_total_error,
        "max_abs_rounded_target_sum_minus_manifest": max_rounded_error,
        "manifest_sha256": hashlib.sha256(TRAIN.read_bytes()).hexdigest(),
        "training_data_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    }
    results = HERE / "results"
    results.mkdir(exist_ok=True)
    (results / "training_labels.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
