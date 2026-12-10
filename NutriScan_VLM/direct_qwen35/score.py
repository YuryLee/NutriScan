"""Compare direct-total 9B LoRA with four saved predictions on the author test split."""

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT))

from scripts.evaluate import (  # noqa: E402
    BASELINE,
    FIELDS,
    check_ids,
    indexed,
    parse_response,
    read_baseline,
    read_truth,
    read_vlm,
    summarize,
)

TEST = BASELINE / "manifests/author_test_candidate.csv"
DIRECT_3B = PROJECT / "results/lora_predictions.jsonl"
INGREDIENT_9B = PROJECT / "ingredient_qwen35/results"
DIRECT = "direct_9b_lora"
STAGED = "ingredient_9b_lora"


def load_records(path, truth):
    with path.open() as handle:
        rows = indexed(json.loads(line) for line in handle)
    check_ids(rows, truth, path.name)
    return rows


def read_totals(path, truth):
    result = {}
    for dish, row in load_records(path, truth).items():
        values = row["totals"]
        if values is not None and (
            set(values) != set(FIELDS)
            or not all(math.isfinite(v) for v in values.values())
        ):
            raise ValueError(f"Invalid saved nutrient totals for {dish} in {path}")
        result[dish] = row["status"], values
    return result


def check_inference(raw_path, truth, raw):
    config = json.loads(raw_path.with_suffix(".config.json").read_text())
    old_direct = json.loads(DIRECT_3B.with_suffix(".config.json").read_text())
    old_staged = json.loads(
        (INGREDIENT_9B / "ingredients_lora_raw.config.json").read_text()
    )
    manifest_hash = hashlib.sha256(TEST.read_bytes()).hexdigest()
    if list(raw) != list(truth):
        raise ValueError("9B prediction order differs from the test manifest")
    expected = {
        "prompt": old_direct["prompt"],
        "manifest_sha256": manifest_hash,
        "test_count": len(truth),
        **old_direct["generation"],
        **{
            k: old_staged[k]
            for k in (
                "config_sha256",
                "weight_index_sha256",
                "enable_thinking",
                "image_size",
                "processed_height_width",
                "vision_tokens",
                "prepare_image_source_sha256",
                "attention",
                "precision",
            )
        },
    }
    for key, value in expected.items():
        if config[key] != value:
            raise ValueError(f"9B direct inference settings differ for {key}")
    if (
        not config["adapter_sha256"]
        or config["adapter_sha256"] == old_staged["adapter_sha256"]
    ):
        raise ValueError("Expected a distinct direct-total LoRA adapter")
    return {
        "manifest_sha256": manifest_hash,
        "raw_predictions_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        "direct_9b_adapter_sha256": config["adapter_sha256"],
        "natural_eos": sum(row["ended_with_eos"] for row in raw.values()),
        "max_response_tokens": max(row["response_tokens"] for row in raw.values()),
        "not_ended_with_eos": [
            dish for dish, row in raw.items() if not row["ended_with_eos"]
        ],
    }


def paired_calorie_errors(truth, direct, comparator, ids):
    differences = []
    for dish in ids:
        a, b = direct[dish][1], comparator[dish][1]
        if a is not None and b is not None:
            actual = truth[dish]["calories_kcal"]
            diff = abs(a["calories_kcal"] - actual) - abs(b["calories_kcal"] - actual)
            differences.append(diff)
    return {
        "pairs": len(differences),
        "direct_9b_lower_error": sum(v < -1e-9 for v in differences),
        "direct_9b_higher_error": sum(v > 1e-9 for v in differences),
        "ties": sum(abs(v) <= 1e-9 for v in differences),
        "mae_direct_9b_minus_comparator_kcal": (
            math.fsum(differences) / len(differences) if differences else None
        ),
    }


def write_predictions(path, truth, models):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "dish_id",
                "model",
                "parse_status",
                *("true_" + f for f in FIELDS),
                *("pred_" + f for f in FIELDS),
            ]
        )
        for dish, label in truth.items():
            for model, predictions in models.items():
                status, values = predictions[dish]
                writer.writerow(
                    [
                        dish,
                        model,
                        status,
                        *(label[f] for f in FIELDS),
                        *((values or {}).get(f) for f in FIELDS),
                    ]
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw", type=Path, default=ROOT / "results/direct_lora_raw.jsonl"
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    truth = read_truth(TEST)
    raw = load_records(args.raw, truth)
    provenance = check_inference(args.raw, truth, raw)
    models = {
        "released_resnet50": read_baseline(
            BASELINE / "reference/author_split_predictions.csv", truth
        ),
        "direct_3b_lora": read_vlm(DIRECT_3B, truth),
        "ingredient_3b_lora": read_totals(
            PROJECT / "ingredient_pipeline/results/lookup_dishes_lora.jsonl", truth
        ),
        STAGED: read_totals(INGREDIENT_9B / "lookup_dishes_lora.jsonl", truth),
        DIRECT: {dish: parse_response(row["response"]) for dish, row in raw.items()},
    }
    common = [
        dish for dish in truth if all(m[dish][1] is not None for m in models.values())
    ]
    high_cal = [dish for dish in common if truth[dish]["calories_kcal"] >= 400]
    results = {
        "test_dishes": len(truth),
        "common_scoreable_dishes": len(common),
        "definition": "MAE is mean absolute error in the original units per dish. Bias is prediction minus ground truth. Negative predictions are preserved. Direct VLM parsing follows the original 3B experiment.",
        "inference_checks": provenance,
        "scoreable_by_model": {
            k: summarize(truth, v, truth) for k, v in models.items()
        },
        "common_scoreable_by_model": {
            k: summarize(truth, v, common) for k, v in models.items()
        },
        "high_calorie_common": {
            "true_calories_at_least": 400,
            "dishes": len(high_cal),
            "by_model": {k: summarize(truth, v, high_cal) for k, v in models.items()},
        },
        "paired_calorie_errors": {
            k: paired_calorie_errors(truth, models[DIRECT], v, truth)
            for k, v in models.items()
            if k != DIRECT
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_predictions(args.output_dir / "scored_predictions.csv", truth, models)
    (args.output_dir / "comparison.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    print(
        f"Scored {len(common)} common dishes from {len(truth)} test photos. Results in {args.output_dir}"
    )


if __name__ == "__main__":
    main()
