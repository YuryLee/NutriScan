"""Use the identical ingredient lookup and score paired model results on the author split."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys


PROJECT = Path(__file__).resolve().parent
STAGED = PROJECT.parent / "ingredient_pipeline"
sys.path.insert(0, str(STAGED))
from evaluate_ingredients import (
    TEST,
    diagnose,
    density_oracle,
    evaluate,
    ground_truth,
    read_catalog,
    score,
)
from lookup import IngredientLookup, write_outputs


def load_dishes(path):
    with path.open() as stream:
        return {row["dish_id"]: row for row in map(json.loads, stream)}


def matched_portions(rows, labels, common_ids):
    estimates = {}
    for dish in common_ids:
        portions = defaultdict(float)
        for item in rows[dish]["items"]:
            key = item["ingredient_id"]
            if key in labels[dish] and item["grams"] > 0:
                portions[key] += item["grams"]
        estimates.update({(dish, key): grams for key, grams in portions.items()})
    return estimates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zero-shot-only", action="store_true")
    parser.add_argument("--results", type=Path, default=PROJECT / "results")
    args = parser.parse_args()
    output = args.results / "zero_shot_only" if args.zero_shot_only else args.results
    output.mkdir(parents=True, exist_ok=True)
    phases = {"zero_shot": ("zeroshot", "lookup_dishes.jsonl")}
    if not args.zero_shot_only:
        phases["lora"] = ("lora", "lookup_dishes_lora.jsonl")

    engine = IngredientLookup()
    paths, coverage, generation = {}, {}, {}
    for phase, (raw_suffix, lookup_name) in phases.items():
        raw = args.results / f"ingredients_{raw_suffix}_raw.jsonl"
        new_lookup = output / lookup_name
        write_outputs(engine, raw, new_lookup, TEST)
        pair, configs = {}, {}
        for model, path in [
            ("3b", STAGED / "results" / lookup_name),
            ("9b", new_lookup),
        ]:
            name = f"ingredient_{model}_{phase}"
            paths[name] = path
            coverage[name] = json.loads(path.with_suffix(".coverage.json").read_text())
            pair[model] = coverage[name]["sha256"]
            model_raw = raw if model == "9b" else STAGED / "results" / raw.name
            configs[model] = json.loads(
                model_raw.with_suffix(".config.json").read_text()
            )
            raw_rows = load_dishes(model_raw)
            generation[name] = {
                "truncated_dishes": [
                    d for d, r in raw_rows.items() if not r["ended_with_eos"]
                ],
                "max_response_tokens": max(
                    r["response_tokens"] for r in raw_rows.values()
                ),
            }
        for key in (
            "prompt",
            "image_size",
            "test_count",
            "manifest_sha256",
            "precision",
            "max_new_tokens",
            "do_sample",
            "num_beams",
        ):
            if configs["3b"][key] != configs["9b"][key]:
                raise ValueError(
                    f"Different generation setting for the two model sizes: {key}"
                )
        for key in (
            "lookup_code",
            "aliases",
            "public_table",
            "fallback_train_manifest",
        ):
            if pair["3b"][key] != pair["9b"][key]:
                raise ValueError(f"Different {key} for the two model sizes")

    evaluate(paths, output)
    result_path = output / "experiment_metrics.json"
    metrics = json.loads(result_path.read_text())
    truth, labels = ground_truth()
    catalog = read_catalog()
    oracle = density_oracle(labels, catalog)
    records = {name: load_dishes(path) for name, path in paths.items()}
    common = [
        dish
        for dish in truth
        if all(r[dish]["totals"] is not None for r in records.values())
    ]
    if len(common) != metrics["common_n"]:
        raise ValueError(
            "The common sample set differs from the previous scoring protocol"
        )
    metrics["lookup_coverage"] = coverage
    metrics["generation"] = generation
    metrics["common_ids"] = common
    metrics["common_ingredient_diagnostics"] = {}
    metrics["calorie_over_400_or_equal"] = {}
    high_energy = [dish for dish in common if truth[dish]["calories_kcal"] >= 400]
    for name, rows in records.items():
        shared_rows = {dish: rows[dish] for dish in common}
        metrics["common_ingredient_diagnostics"][name] = diagnose(
            shared_rows, truth, labels, oracle, catalog
        )
        totals = {dish: row["totals"] for dish, row in rows.items()}
        metrics["calorie_over_400_or_equal"][name] = score(truth, totals, high_energy)

    metrics["portion_mae_on_identical_recognized_dish_ingredients"] = {}
    for phase in phases:
        names = [f"ingredient_{model}_{phase}" for model in ("3b", "9b")]
        portions = [matched_portions(records[name], labels, common) for name in names]
        shared = portions[0].keys() & portions[1].keys()
        stats = {"matched_pairs": len(shared)}
        for name, p in zip(names, portions):
            stats[name] = (
                (
                    math.fsum(abs(p[d, i] - labels[d][i]) for d, i in shared)
                    / len(shared)
                )
                if shared
                else None
            )
        metrics["portion_mae_on_identical_recognized_dish_ingredients"][phase] = stats
    result_path.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
