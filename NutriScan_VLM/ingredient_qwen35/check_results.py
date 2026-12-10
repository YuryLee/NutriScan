"""Cross-check published comparison numbers against the per-dish export."""

import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
STAGED = ROOT.parent / "ingredient_pipeline"
RESULTS = ROOT / "results"
FIELDS = ("calories_kcal", "mass_g", "protein_g", "carb_g", "fat_g")


def main():
    metrics = json.loads((RESULTS / "experiment_metrics.json").read_text())
    with (RESULTS / "experiment_predictions.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    with (
        ROOT.parents[1] / "NutriScan_baseline/manifests/author_test_candidate.csv"
    ).open(newline="") as handle:
        ids = [r["dish_id"] for r in csv.DictReader(handle)]
    models = tuple(metrics["common_sample_scores"])
    indexed = {(r["dish_id"], r["model"]): r for r in rows}
    assert len(rows) == len(indexed) == len(models) * len(ids)
    common = [
        dish
        for dish in ids
        if all(
            indexed[dish, model]["pred_" + k] != "" for model in models for k in FIELDS
        )
    ]
    assert common == metrics["common_ids"]

    def error(dish, model, field):
        record = indexed[dish, model]
        return abs(float(record["pred_" + field]) - float(record["true_" + field]))

    for model in models:
        for field in FIELDS:
            mae = math.fsum(error(dish, model, field) for dish in common) / len(common)
            assert math.isclose(
                mae, metrics["common_sample_scores"][model]["mae"][field], abs_tol=1e-9
            )

    results = {"n": len(common), "cases_with_lower_absolute_calorie_error_for_9b": {}}
    for phase in ("zero_shot", "lora"):
        a, b = (f"ingredient_{size}_{phase}" for size in ("3b", "9b"))
        diffs = [
            error(dish, b, FIELDS[0]) - error(dish, a, FIELDS[0]) for dish in common
        ]
        results["cases_with_lower_absolute_calorie_error_for_9b"][phase] = {
            "lower": sum(v < -1e-9 for v in diffs),
            "higher": sum(v > 1e-9 for v in diffs),
            "tied": sum(abs(v) <= 1e-9 for v in diffs),
        }

    # The earlier 3B write-up selected this example before the 9B experiment.
    example = json.loads((STAGED / "results/meal_example.json").read_text())
    dish = example["dish_id"]
    results["previous_example"] = {
        "dish_id": dish,
        "true_totals": example["true_totals"],
        "annotated_grams": example["annotated_grams"],
        "predictions": {},
    }
    for size, directory in (("3b", STAGED / "results"), ("9b", RESULTS)):
        for phase, suffix in (("zero_shot", ""), ("lora", "_lora")):
            with (directory / f"lookup_dishes{suffix}.jsonl").open() as handle:
                case = next(r for r in map(json.loads, handle) if r["dish_id"] == dish)
            results["previous_example"]["predictions"][f"{size}_{phase}"] = {
                "totals": case["totals"],
                "items": [
                    {k: i[k] for k in ("food", "grams", "contribution")}
                    for i in case["items"]
                ],
            }
    (RESULTS / "paired_checks.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
