"""Apply the fixed ingredient lookup to predictions on the extra overhead photos."""

import argparse
import csv
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ingredient_pipeline"))
from lookup import IngredientLookup, write_outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE)
    results = parser.parse_args().results
    details = results / "lookup_dishes.jsonl"
    write_outputs(IngredientLookup(), results / "raw.jsonl", details, HERE / "image_ids.csv")
    fields = {
        "calories": "calories_kcal",
        "mass": "mass_g",
        "fat": "fat_g",
        "carb": "carb_g",
        "protein": "protein_g",
    }
    with details.open() as handle, (results / "predictions.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=["dish_id", *fields, "status"])
        writer.writeheader()
        for meal in map(json.loads, handle):
            totals = meal["totals"] or {}
            row = {target: totals.get(source) for target, source in fields.items()}
            writer.writerow({"dish_id": meal["dish_id"], **row, "status": meal["status"]})


if __name__ == "__main__":
    main()
