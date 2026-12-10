"""Compare end-to-end predictions and diagnose ingredient identification and portion estimates."""

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
VLM = ROOT.parent
BASELINE = VLM.parent / "NutriScan_baseline"
METADATA = BASELINE / "data/nutrition5k_dataset/metadata"
TEST = BASELINE / "manifests/author_test_candidate.csv"
FIELDS = ("calories_kcal", "mass_g", "protein_g", "carb_g", "fat_g")
SOURCE = dict(zip(FIELDS, ("calories", "mass", "protein", "carb", "fat")))
PER_GRAM = dict(zip(FIELDS, ("cal/g", None, "protein(g)", "carb(g)", "fat(g)")))


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def index_by_dish(records):
    indexed = {}
    for row in records:
        dish = row["dish_id"]
        if dish in indexed:
            raise ValueError(f"Duplicate dish {dish}")
        indexed[dish] = row
    return indexed


def ground_truth():
    with TEST.open(newline="") as handle:
        manifest = index_by_dish(csv.DictReader(handle))
    truth = {
        dish: {key: float(row[value]) for key, value in SOURCE.items()}
        for dish, row in manifest.items()
    }
    ingredients = {}
    for path in sorted(METADATA.glob("dish_metadata_cafe*.csv")):
        with path.open(encoding="latin1", newline="") as handle:
            for row in csv.reader(handle):
                dish = row[0]
                if dish not in truth:
                    continue
                if dish in ingredients or (len(row) - 6) % 7:
                    raise ValueError(
                        f"Malformed or duplicate ingredient annotation: {dish}"
                    )
                amounts = defaultdict(float)
                for offset in range(6, len(row), 7):
                    ingredient = int(row[offset].split("_")[-1])
                    grams = float(row[offset + 2])
                    if not math.isfinite(grams) or grams <= 0:
                        raise ValueError(
                            f"Nonpositive or nonfinite ingredient grams: {dish}"
                        )
                    amounts[ingredient] += grams
                ingredients[dish] = dict(amounts)
    if set(ingredients) != set(truth):
        raise ValueError("Missing ingredient annotations for test dishes")
    return truth, ingredients


def read_catalog():
    with (METADATA / "ingredients_metadata.csv").open(
        encoding="latin1", newline=""
    ) as handle:
        return {int(row["id"]): row for row in csv.DictReader(handle)}


def density_oracle(ingredients, catalog):
    """Use published per-gram coefficients and annotated identities and grams for diagnosis only."""
    estimates = {}
    for dish, amounts in ingredients.items():
        fields = {}
        for field, density in PER_GRAM.items():
            fields[field] = math.fsum(
                grams * (1.0 if density is None else float(catalog[i][density]))
                for i, grams in amounts.items()
            )
        estimates[dish] = fields
    return estimates


def previous_predictions(truth):
    models = defaultdict(dict)
    with (VLM / "results/scored_predictions.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            model, dish = row["model"], row["dish_id"]
            if dish in models[model] or dish not in truth:
                raise ValueError(f"Duplicate or unknown {model} {dish}")
            if any(
                float(row["true_" + field]) != truth[dish][field] for field in FIELDS
            ):
                raise ValueError(
                    f"Ground truth differs for previous model: {model} {dish}"
                )
            models[model][dish] = {
                field: float(row["pred_" + field]) for field in FIELDS
            }
    if len(models) != 3 or any(set(pred) != set(truth) for pred in models.values()):
        raise ValueError("Expected all three earlier methods on all test images")
    return dict(models)


def score(truth, predictions, subset):
    dishes = [dish for dish in subset if predictions.get(dish) is not None]
    result = {"n": len(dishes), "mae": {}, "bias": {}}
    for field in FIELDS:
        diff = [predictions[dish][field] - truth[dish][field] for dish in dishes]
        if not all(map(math.isfinite, diff)):
            raise ValueError(f"Nonfinite values for {field}")
        result["mae"][field] = ratio(math.fsum(map(abs, diff)), len(diff))
        result["bias"][field] = ratio(math.fsum(diff), len(diff))
    return result


def diagnose(rows, truth, labels, oracle, catalog):
    valid = [dish for dish, row in rows.items() if row["totals"] is not None]
    counts = Counter()
    grams = Counter()
    missing_kcal = Counter()
    missing_count = Counter()
    correct_total_mass = {}
    correct_recipe_mix = {}
    for dish in valid:
        row = rows[dish]
        actual = labels[dish]
        predicted = defaultdict(float)
        unknown_names = set()
        for item in row["items"]:
            amount = float(item["grams"])
            counts["listed_items"] += 1
            if amount == 0:
                counts["zero_gram_items_excluded_from_recognition"] += 1
                continue
            grams["predicted_g"] += amount
            if item["ingredient_id"] is None:
                unknown_names.add(" ".join(item["food"].casefold().split()))
                grams["unmatched_predicted_g"] += amount
                counts["unmatched_items"] += 1
            else:
                predicted[int(item["ingredient_id"])] += amount
        hits = predicted.keys() & actual.keys()
        for ingredient in actual.keys() - hits:
            missing_kcal[ingredient] += actual[ingredient] * float(
                catalog[ingredient]["cal/g"]
            )
            missing_count[ingredient] += 1
        counts["predicted_ingredients"] += len(predicted) + len(unknown_names)
        counts["true_ingredients"] += len(actual)
        counts["exact_id_true_positives"] += len(hits)
        counts["largest_true_ingredient_hit"] += any(
            actual[i] == max(actual.values()) for i in hits
        )
        counts["true_ingredients_at_least_10g"] += sum(g >= 10 for g in actual.values())
        counts["hits_at_least_10g"] += sum(actual[i] >= 10 for i in hits)
        grams["true_g"] += sum(actual.values())
        grams["identified_true_g"] += sum(actual[i] for i in hits)
        grams["portion_absolute_error_for_hits_g"] += sum(
            abs(predicted[i] - actual[i]) for i in hits
        )
        grams["portion_signed_error_for_hits_g"] += sum(
            predicted[i] - actual[i] for i in hits
        )
        total = row["totals"]
        pred_mass = total["mass_g"]
        if pred_mass > 0:
            factor = truth[dish]["mass_g"] / pred_mass
            correct_total_mass[dish] = {
                field: value * factor for field, value in total.items()
            }
        recipe_factor = pred_mass / oracle[dish]["mass_g"]
        correct_recipe_mix[dish] = {
            field: value * recipe_factor for field, value in oracle[dish].items()
        }
    hits = counts["exact_id_true_positives"]
    pred_count = counts["predicted_ingredients"]
    truth_count = counts["true_ingredients"]
    return {
        "all_output_status_counts": dict(
            Counter(row["status"] for row in rows.values())
        ),
        "num_dishes_diagnosed": len(valid),
        "counts": dict(counts),
        "grams": dict(grams),
        "strict_id_micro_precision": ratio(hits, pred_count),
        "strict_id_micro_recall": ratio(hits, truth_count),
        "strict_id_micro_f1": ratio(2 * hits, pred_count + truth_count),
        "strict_id_recall_truth_at_least_10g": ratio(
            counts["hits_at_least_10g"], counts["true_ingredients_at_least_10g"]
        ),
        "largest_true_ingredient_hit_rate": ratio(
            counts["largest_true_ingredient_hit"], len(valid)
        ),
        "fraction_true_ingredient_mass_with_matched_id": ratio(
            grams["identified_true_g"], grams["true_g"]
        ),
        "strict_id_matched_pairs_portion_mae_g": ratio(
            grams["portion_absolute_error_for_hits_g"], hits
        ),
        "strict_id_matched_pairs_portion_bias_g": ratio(
            grams["portion_signed_error_for_hits_g"], hits
        ),
        "unmatched_fraction_of_predicted_mass": ratio(
            grams["unmatched_predicted_g"], grams["predicted_g"]
        ),
        "top_missed_exact_ids_by_annotated_calories": [
            {
                "ingredient_id": ingredient,
                "ingredient_name": catalog[ingredient]["ingr"],
                "dishes_missed": missing_count[ingredient],
                "total_annotated_kcal_on_missed_dishes": kcal,
            }
            for ingredient, kcal in missing_kcal.most_common(10)
        ],
        "oracle_true_total_mass_keep_predicted_composition": score(
            truth, correct_total_mass, valid
        ),
        "oracle_true_composition_keep_predicted_total_mass": score(
            truth, correct_recipe_mix, valid
        ),
    }


def evaluate(lookups, output):
    truth, labels = ground_truth()
    catalog = read_catalog()
    oracle = density_oracle(labels, catalog)
    unnamed_ids = {
        i
        for i, row in catalog.items()
        if row["ingr"].strip().casefold() == "deprecated"
    }
    unnamed = {
        dish: [g for i, g in items.items() if i in unnamed_ids]
        for dish, items in labels.items()
    }
    predictions = previous_predictions(truth)
    staged = {}
    diagnostics = {}
    for name, path in lookups.items():
        with path.open() as handle:
            records = index_by_dish(json.loads(line) for line in handle)
        if records.keys() != truth.keys():
            raise ValueError(f"Lookup IDs differ from test manifest: {name}")
        predictions[name] = {dish: row["totals"] for dish, row in records.items()}
        diagnostics[name] = diagnose(records, truth, labels, oracle, catalog)
        staged[name] = records
    common = [
        dish
        for dish in truth
        if all(pred[dish] is not None for pred in predictions.values())
    ]
    result = {
        "test_dishes": len(truth),
        "test_annotated_ingredients": sum(map(len, labels.values())),
        "unique_annotated_ingredient_ids": len(
            set().union(*(d.keys() for d in labels.values()))
        ),
        "annotations_named_deprecated": {
            "dishes": sum(bool(grams) for grams in unnamed.values()),
            "instances": sum(map(len, unnamed.values())),
            "grams": sum(map(sum, unnamed.values())),
        },
        "scoreable_by_method": {
            model: score(truth, pred, truth) for model, pred in predictions.items()
        },
        "common_n": len(common),
        "common_sample_scores": {
            model: score(truth, pred, common) for model, pred in predictions.items()
        },
        "oracle_true_ingredients_true_grams_public_density": score(
            truth, oracle, truth
        ),
        "diagnostics": diagnostics,
        "interpretation": [
            "Score MAE and bias in original units. A dish with an invalid model response has no predictions.",
            "On usable dishes, compare distinct positive-gram ingredient IDs per dish after aggregating repeated predictions. Unmatched positive-gram names count toward false positives. Recipe annotations include hidden oils and seasonings.",
            "Portion MAE conditions on exactly matched IDs, across matched dish-ingredient pairs. The largest-ingredient hit allows ties.",
            "The two counterfactuals use held-out ground truth only after inference. They diagnose composition and total mass separately; the error differences are not additive.",
            "Truth plus lookup uses known catalog IDs and exact annotated grams and covers every test ingredient.",
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "experiment_metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    with (output / "experiment_predictions.csv").open("w", newline="") as handle:
        fields = [
            "dish_id",
            "model",
            "status",
            *("true_" + f for f in FIELDS),
            *("pred_" + f for f in FIELDS),
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for dish, label in truth.items():
            for model, pred in predictions.items():
                status = (
                    staged[model][dish]["status"] if model in staged else "scoreable"
                )
                writer.writerow(
                    {
                        "dish_id": dish,
                        "model": model,
                        "status": status,
                        **{"true_" + k: v for k, v in label.items()},
                        **{"pred_" + k: v for k, v in (pred[dish] or {}).items()},
                    }
                )
    print(
        json.dumps(
            {model: v["mae"] for model, v in result["scoreable_by_method"].items()},
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--zero-shot", type=Path, default=ROOT / "results/lookup_dishes.jsonl"
    )
    parser.add_argument(
        "--lora", type=Path, default=ROOT / "results/lookup_dishes_lora.jsonl"
    )
    parser.add_argument("--zero-shot-only", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    inputs = {"ingredient_zero_shot": args.zero_shot}
    if not args.zero_shot_only:
        inputs["ingredient_lora"] = args.lora
    evaluate(inputs, args.output)
