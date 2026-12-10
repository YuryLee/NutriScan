"""Score three methods on the reconstructed reference test split, preserving raw VLM outputs."""

import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
BASELINE = PROJECT.parent / "NutriScan_baseline"
FIELDS = ("calories_kcal", "mass_g", "protein_g", "carb_g", "fat_g")
TARGETS = ("calories", "mass", "protein", "carb", "fat")
FENCE = re.compile(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", re.DOTALL | re.IGNORECASE)


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def parse_response(raw):
    text = raw.strip()
    wrapper = FENCE.fullmatch(text)
    if wrapper:
        text = wrapper.group(1).strip()
    try:
        obj = json.loads(text, object_pairs_hook=unique_keys)
    except ValueError:
        return "invalid_json", None
    if not isinstance(obj, dict) or obj.keys() != set(FIELDS):
        return "wrong_fields", None
    try:
        if not all(
            type(obj[key]) in (float, int) and math.isfinite(obj[key]) for key in FIELDS
        ):
            return "invalid_number", None
    except OverflowError:
        return "invalid_number", None
    return ("code_fence" if wrapper else "strict_json"), {
        key: float(obj[key]) for key in FIELDS
    }


def indexed(rows):
    indexed_rows = {}
    for row in rows:
        dish = row["dish_id"]
        if not dish or dish in indexed_rows:
            raise ValueError(f"Dish ID missing or duplicated: {dish}")
        indexed_rows[dish] = row
    return indexed_rows


def check_ids(pred, truth, name):
    if pred.keys() != truth.keys():
        missing = sorted(truth.keys() - pred.keys())
        extra = sorted(pred.keys() - truth.keys())
        raise ValueError(
            f"{name}: missing {len(missing)} IDs {missing[:3]}, extra {len(extra)} IDs {extra[:3]}"
        )


def read_truth(path):
    with path.open(newline="") as handle:
        source = indexed(csv.DictReader(handle))
    truth = {
        dish: {field: float(row[target]) for field, target in zip(FIELDS, TARGETS)}
        for dish, row in source.items()
    }
    if len(truth) != 649 or not all(
        math.isfinite(v) for fields in truth.values() for v in fields.values()
    ):
        raise ValueError("Expected all 649 test dishes with finite ground-truth values")
    return truth


def read_baseline(path, truth):
    with path.open(newline="") as handle:
        records = indexed(csv.DictReader(handle))
    check_ids(records, truth, "ResNet-50")
    predictions = {}
    for dish, record in records.items():
        values = {}
        for field, target in zip(FIELDS, TARGETS):
            if float(record[f"true_{target}"]) != truth[dish][field]:
                raise ValueError(
                    f"Baseline truth differs from test manifest: {dish}, {target}"
                )
            values[field] = float(record[f"pred_{target}"])
            if not math.isfinite(values[field]):
                raise ValueError(f"Nonfinite baseline output: {dish}, {target}")
        predictions[dish] = ("numeric_head", values)
    return predictions


def read_vlm(path, truth):
    with path.open() as handle:
        records = indexed(json.loads(line) for line in handle)
    check_ids(records, truth, path.name)
    return {dish: parse_response(row["response"]) for dish, row in records.items()}


def summarize(truth, predictions, subset):
    statuses = Counter(predictions[dish][0] for dish in subset)
    valid = [dish for dish in subset if predictions[dish][1] is not None]
    numeric_head = "numeric_head" in statuses
    errors = {}
    for field in FIELDS:
        differences = [
            predictions[dish][1][field] - truth[dish][field] for dish in valid
        ]
        errors[field] = {
            "mae": math.fsum(abs(v) for v in differences) / len(valid)
            if valid
            else None,
            "bias": math.fsum(differences) / len(valid) if valid else None,
            "negative_predictions": sum(
                predictions[dish][1][field] < 0 for dish in valid
            ),
        }
    negative = sum(any(v < 0 for v in predictions[dish][1].values()) for dish in valid)
    return {
        "attempted": len(subset),
        "scoreable": len(valid),
        "unscoreable": len(subset) - len(valid),
        "strict_format_invalid": None
        if numeric_head
        else len(subset) - statuses["strict_json"],
        "strict_format_invalid_rate": None
        if numeric_head or not subset
        else 1 - statuses["strict_json"] / len(subset),
        "unscoreable_rate": 1 - len(valid) / len(subset) if subset else None,
        "dishes_with_negative": negative,
        "format_counts": dict(sorted(statuses.items())),
        "targets": errors,
    }


def run(args):
    truth = read_truth(args.manifest)
    models = {"released_resnet50": read_baseline(args.baseline, truth)}
    for name, path in (("zero_shot", args.zero_shot), ("lora", args.lora)):
        models[name] = read_vlm(path, truth)
    common = [
        dish
        for dish in truth
        if all(pred[dish][1] is not None for pred in models.values())
    ]
    metrics = {
        "test_dishes": len(truth),
        "definition": "MAE in original units over dishes with five finite numeric predictions. "
        "For VLM output, accept a JSON object with exactly the five fields, optionally wrapped in a single Markdown code fence. "
        "The strict format failure rate counts fenced answers as failures. Preserve negative predictions for MAE.",
        "scoreable_by_model": {
            name: summarize(truth, pred, truth) for name, pred in models.items()
        },
        "common_scoreable_dishes": len(common),
        "common_scoreable_by_model": {
            name: summarize(truth, pred, common) for name, pred in models.items()
        },
    }
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    )
    headers = [
        "dish_id",
        "model",
        "parse_status",
        *(f"true_{f}" for f in FIELDS),
        *(f"pred_{f}" for f in FIELDS),
    ]
    with (out / "scored_predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        for dish, label in truth.items():
            for name, records in models.items():
                status, values = records[dish]
                writer.writerow(
                    {
                        "dish_id": dish,
                        "model": name,
                        "parse_status": status,
                        **{f"true_{f}": label[f] for f in FIELDS},
                        **{f"pred_{f}": v for f, v in (values or {}).items()},
                    }
                )
    print(json.dumps(metrics["scoreable_by_model"], indent=2, allow_nan=False))


def main():
    result_dir = PROJECT / "results"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=BASELINE / "manifests/author_test_candidate.csv",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=BASELINE / "reference/author_split_predictions.csv",
    )
    parser.add_argument(
        "--zero-shot", type=Path, default=result_dir / "zero_shot_predictions.jsonl"
    )
    parser.add_argument(
        "--lora", type=Path, default=result_dir / "lora_predictions.jsonl"
    )
    parser.add_argument("--output-dir", type=Path, default=result_dir)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
