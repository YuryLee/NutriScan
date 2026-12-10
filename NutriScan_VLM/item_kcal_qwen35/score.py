"""Evaluate summed item kcal, whole-meal kcal and gram-based lookup on identical photos."""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import sys

from kcal_prompt import PROMPT

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT))
from scripts.evaluate import FENCE, read_baseline, read_truth, read_vlm, unique_keys  # noqa: E402
from direct_qwen35.score import TEST, INGREDIENT_9B, BASELINE, load_records  # noqa: E402
from ingredient_pipeline.evaluate_ingredients import METADATA, ratio  # noqa: E402
from ingredient_pipeline.lookup import IngredientLookup  # noqa: E402

ENERGY = "calories_kcal"


@dataclass
class Prediction:
    status: str
    kcal: float | None
    items: list | None = None


def parse_items(response):
    """Keep model calories as emitted, allowing one optional Markdown fence."""
    if not isinstance(response, str):
        return Prediction("non_text", None)
    text = response.strip()
    fence = FENCE.fullmatch(text)
    try:
        obj = json.loads(fence[1] if fence else text, object_pairs_hook=unique_keys)
        if (
            not isinstance(obj, dict)
            or obj.keys() != {"items"}
            or not isinstance(obj["items"], list)
        ):
            return Prediction("wrong_fields", None)
        items = obj["items"]
        for item in items:
            if not isinstance(item, dict) or item.keys() != {"food", ENERGY}:
                return Prediction("wrong_item_fields", None)
            if not isinstance(item["food"], str) or not item["food"].strip():
                return Prediction("invalid_food_name", None)
            kcal = item[ENERGY]
            if type(kcal) not in (int, float) or not math.isfinite(kcal) or kcal < 0:
                return Prediction("invalid_kcal", None)
        total = math.fsum(item[ENERGY] for item in items)
    except (ValueError, OverflowError, RecursionError):
        return Prediction("invalid_json_or_number", None)
    return Prediction("code_fence" if fence else "strict_json", total, items)


def previous_models(truth):
    direct = read_vlm(PROJECT / "direct_qwen35/results/direct_lora_raw.jsonl", truth)
    released = read_baseline(BASELINE / "reference/author_split_predictions.csv", truth)
    models = {}
    for name, records in [("released_resnet50", released), ("direct_9b_lora", direct)]:
        models[name] = {
            dish: Prediction(status, values[ENERGY] if values else None)
            for dish, (status, values) in records.items()
        }
    for phase, filename in [
        ("zero_shot", "lookup_dishes.jsonl"),
        ("lora", "lookup_dishes_lora.jsonl"),
    ]:
        rows = load_records(INGREDIENT_9B / filename, truth)
        models["gram_9b_" + phase] = {
            dish: Prediction(
                r["status"], r["totals"][ENERGY] if r["totals"] else None, r["items"]
            )
            for dish, r in rows.items()
        }
    return models


def read_item_run(path, truth, phase):
    raw = load_records(path, truth)
    if list(raw) != list(truth):
        raise ValueError("Dish order differs from test manifest")
    config = json.loads(path.with_suffix(".config.json").read_text())
    old = json.loads((INGREDIENT_9B / "ingredients_lora_raw.config.json").read_text())
    if (
        config["prompt"] != PROMPT
        or config["manifest_sha256"] != hashlib.sha256(TEST.read_bytes()).hexdigest()
    ):
        raise ValueError("Generation prompt or test manifest changed")
    for k in (
        "manifest_sha256",
        "vision_tokens",
        "image_grid_thw",
        "prepare_image_source_sha256",
        "config_sha256",
        "weight_index_sha256",
        "precision",
        "attention",
        "enable_thinking",
        "do_sample",
        "num_beams",
        "max_new_tokens",
        "test_count",
    ):
        if config[k] != old[k]:
            raise ValueError(f"Generation setup differs from gram experiment for {k}")
    if (
        bool(config["adapter_sha256"]) != (phase == "lora")
        or config["adapter_sha256"] == old["adapter_sha256"]
    ):
        raise ValueError("Incorrect adapter for the requested new condition")
    predictions = {dish: parse_items(row["response"]) for dish, row in raw.items()}
    audit = {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "adapter_sha256": config["adapter_sha256"],
        "status_counts": dict(Counter(r.status for r in predictions.values())),
        "truncated_ids": [dish for dish, r in raw.items() if not r["ended_with_eos"]],
        "invalid_ids": [dish for dish, p in predictions.items() if p.kcal is None],
        "max_response_tokens": max(r["response_tokens"] for r in raw.values()),
        "empty_dishes": sum(p.items == [] for p in predictions.values()),
        "item_count": sum(len(p.items or []) for p in predictions.values()),
    }
    return predictions, audit, config


def totals_metrics(truth, predictions, ids):
    errors = [
        predictions[d].kcal - truth[d][ENERGY]
        for d in ids
        if predictions[d].kcal is not None
    ]
    return {
        "n": len(errors),
        "mae_kcal": ratio(math.fsum(abs(x) for x in errors), len(errors)),
        "bias_kcal": ratio(math.fsum(errors), len(errors)),
        "median_absolute_error_kcal": median(map(abs, errors)) if errors else None,
    }


def subset_metrics(truth, models, ids):
    return {k: totals_metrics(truth, p, ids) for k, p in models.items()}


def paired(truth, item, other):
    differences = []
    for dish, row in truth.items():
        x, y = item[dish].kcal, other[dish].kcal
        if x is not None and y is not None:
            differences.append(abs(x - row[ENERGY]) - abs(y - row[ENERGY]))
    return {
        "n": len(differences),
        "item_lower": sum(x < -1e-9 for x in differences),
        "other_lower": sum(x > 1e-9 for x in differences),
        "tied": sum(abs(x) <= 1e-9 for x in differences),
        "mae_item_minus_other_kcal": ratio(math.fsum(differences), len(differences)),
    }


def annotated_ingredient_kcal(truth):
    labels = {}
    for path in sorted(METADATA.glob("dish_metadata_cafe*.csv")):
        with path.open(encoding="latin-1", newline="") as file:
            for row in csv.reader(file):
                dish = row[0]
                if dish not in truth:
                    continue
                if dish in labels or (len(row) - 6) % 7:
                    raise ValueError(f"Malformed or duplicate recipe {dish}")
                by_id = Counter()
                for offset in range(6, len(row), 7):
                    grams, value = map(float, row[offset + 2 : offset + 4])
                    if (
                        not math.isfinite(value)
                        or value < 0
                        or not math.isfinite(grams)
                        or grams <= 0
                    ):
                        raise ValueError(f"Invalid ingredient annotation for {dish}")
                    by_id[int(row[offset].removeprefix("ingr_"))] += value
                if abs(math.fsum(by_id.values()) - truth[dish][ENERGY]) >= 0.001:
                    raise ValueError(
                        f"Item calories disagree with dish annotation {dish}"
                    )
                labels[dish] = by_id
    if labels.keys() != truth.keys():
        raise ValueError("Recipe labels do not cover all test dishes")
    return labels


def ingredient_estimates(items, lookup, gram_method):
    by_id = Counter()
    unknown = set()
    unknown_kcal = 0.0
    for item in items:
        if gram_method:
            if item["grams"] <= 0:
                continue
            idx, kcal = item["ingredient_id"], item["contribution"][ENERGY]
        else:
            idx, _, _ = lookup.match(item["food"])
            kcal = item[ENERGY]
        if idx is None:
            unknown.add(" ".join(item["food"].casefold().split()))
            unknown_kcal += kcal
        else:
            by_id[idx] += kcal
    return by_id, len(by_id) + len(unknown), unknown_kcal


def ingredient_metrics(labels, lookup, item, gram, ids):
    ids = [d for d in ids if item[d].kcal is not None and gram[d].kcal is not None]
    counts = {"item": Counter(), "gram": Counter()}
    abs_err = {"item": [], "gram": []}
    attribution = {"item": [], "gram": []}
    for d in ids:
        both_hits = set(labels[d])
        estimates = {}
        for name, pred in [("item", item), ("gram", gram)]:
            p, n, unknown_kcal = ingredient_estimates(
                pred[d].items, lookup, name == "gram"
            )
            estimates[name] = p
            hits = p.keys() & labels[d].keys()
            counts[name].update(true=len(labels[d]), predicted=n, hits=len(hits))
            both_hits.intersection_update(hits)
            # Unmapped predicted foods have no matching annotated ID, hence all their
            # nonnegative calories contribute to the union's absolute discrepancy.
            union = p.keys() | labels[d].keys()
            attribution[name].append(
                math.fsum(abs(p[idx] - labels[d][idx]) for idx in union) + unknown_kcal
            )
        for idx in both_hits:
            for name, p in estimates.items():
                abs_err[name].append(abs(p[idx] - labels[d][idx]))
    return {
        "dishes": len(ids),
        "recognized_by_both_pairs": len(abs_err["item"]),
        "by_method": {
            name: {
                **count,
                "precision": ratio(count["hits"], count["predicted"]),
                "recall": ratio(count["hits"], count["true"]),
                "same_hits_item_kcal_mae": ratio(
                    math.fsum(abs_err[name]), len(abs_err[name])
                ),
                "mean_per_meal_sum_abs_item_kcal_error_over_union": ratio(
                    math.fsum(attribution[name]), len(attribution[name])
                ),
            }
            for name, count in counts.items()
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--zero-shot-only", action="store_true")
    args = p.parse_args()
    out = args.results / "zero_shot_only" if args.zero_shot_only else args.results
    truth = read_truth(TEST)
    models = previous_models(truth)
    reports, configs = {}, []
    phases = ["zero_shot"] if args.zero_shot_only else ["zero_shot", "lora"]
    for phase in phases:
        key = "item_9b_" + phase
        path = args.results / ("item_kcal_" + phase.replace("_", "") + "_raw.jsonl")
        models[key], reports[key], config = read_item_run(path, truth, phase)
        configs.append(
            {k: v for k, v in config.items() if k not in ("adapter", "adapter_sha256")}
        )
    if any(metadata != configs[0] for metadata in configs):
        raise ValueError("Zero-shot and LoRA inference configurations differ")
    common = [d for d in truth if all(p[d].kcal is not None for p in models.values())]
    high = [d for d in common if truth[d][ENERGY] >= 400]
    metrics = {
        "test_dishes": len(truth),
        "definition": "Per-meal kcal MAE and prediction-minus-truth bias. Sum all emitted item kcal including unmatched food names. No repairs, mass estimates, density lookup, or substitutions enter the new predictions.",
        "each_scoreable": subset_metrics(truth, models, truth),
        "common_ids": common,
        "common": subset_metrics(truth, models, common),
        "high_common_ge400": subset_metrics(truth, models, high),
        "generation": reports,
    }
    if "lora" in phases:
        lora = {
            k: pred
            for k, pred in models.items()
            if k.endswith("lora") or k == "released_resnet50"
        }
        lora_ids = [
            d for d in truth if all(p[d].kcal is not None for p in lora.values())
        ]
        metrics["lora_common"] = subset_metrics(truth, lora, lora_ids)
        metrics["high_lora_common_ge400"] = subset_metrics(
            truth, lora, [d for d in lora_ids if truth[d][ENERGY] >= 400]
        )
    metrics["paired"] = {
        "item_9b_" + phase: {
            key: paired(truth, models["item_9b_" + phase], rows)
            for key, rows in models.items()
            if key != "item_9b_" + phase
        }
        for phase in phases
    }
    # Only now use the ingredient catalog to evaluate names, and true item kcal to score them.
    labels = annotated_ingredient_kcal(truth)
    lookup = IngredientLookup()
    metrics["ingredient_diagnostics_definition"] = (
        "Use the shared name matcher for diagnostics only. Compute recognition on distinct annotated "
        "dish/ingredient IDs with positive measured mass, including calorie-free foods. All named "
        "kcal predictions count, including zero. Repeated mapped IDs within a dish are summed. "
        "Compare individual kcal on the identical true dish/ID pairs recognized by both methods. "
        "For each dish, the union metric sums the absolute kcal discrepancy per ID across "
        "the union of predicted and true IDs, including calories assigned to unknown names; "
        "the reported value averages those sums across dishes."
    )
    metrics["paired_ingredient_scores"] = {
        phase: ingredient_metrics(
            labels,
            lookup,
            models["item_9b_" + phase],
            models["gram_9b_" + phase],
            truth,
        )
        for phase in phases
    }
    out.mkdir(parents=True, exist_ok=True)
    with (out / "scored_predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["dish_id", "model", "status", "true_calories_kcal", "pred_calories_kcal"]
        )
        for dish, fields in truth.items():
            for key, model in models.items():
                pred = model[dish]
                writer.writerow([dish, key, pred.status, fields[ENERGY], pred.kcal])
    (out / "comparison.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(metrics["each_scoreable"], indent=2))


if __name__ == "__main__":
    main()
