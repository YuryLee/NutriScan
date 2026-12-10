"""Run the existing Nutrition5k item-level models on the DFood-TJ RGB images."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parents[1]
PROJECT = HERE.parent
sys.path[:0] = [str(PROJECT), str(PROJECT / "item_kcal_qwen35")]

from ingredient_pipeline.lookup import IngredientLookup, write_outputs
from item_kcal_qwen35.score import parse_items

FIELDS = {"calories": "calories_kcal", "mass": "mass_g", "fat": "fat_g", "carb": "carb_g", "protein": "protein_g"}


def run(method, manifest):
    directory = HERE / method
    raw = directory / "raw.jsonl"
    kcal = method == "itemkcal9b"
    source = PROJECT / ("item_kcal_qwen35" if kcal else "ingredient_qwen35")
    with manifest.open(newline="") as handle:
        ids = [row["dish_id"] for row in csv.DictReader(handle)]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Missing or duplicate DFood-TJ image identifiers")
    # The model receives only opaque identifiers, image pixels and the fixed prompt.
    input_ids = directory / "inference_ids.csv"
    with input_ids.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dish_id"])
        writer.writerows([dish] for dish in ids)
    args = [sys.executable, str(source / "predict.py"), "--manifest", str(input_ids),
            "--image-root", str(HERE / "images"), "--output", str(raw),
            "--replicas", "1", "--batch-size", "24"]
    if method != "grams9b_zero":
        adapter = source / "adapters" / ("item_kcal_lora" if kcal else "ingredients_lora")
        args.extend(["--adapter", str(adapter)])
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    env["PYTHONPATH"] = os.pathsep.join([str(PROJECT / "ingredient_qwen35/runtime"), str(PROJECT)])
    subprocess.run(args, env=env, check=True)

    config = json.loads(raw.with_suffix(".config.json").read_text())
    reference = json.loads((PROJECT / "external_holdout" / method / "raw.config.json").read_text())
    differences = {key for key in config.keys() | reference.keys() if config.get(key) != reference.get(key)}
    allowed = {"test_count", "manifest_sha256", "replicas", "device_types"}
    if differences - allowed or config["manifest_sha256"] != hashlib.sha256(input_ids.read_bytes()).hexdigest():
        raise ValueError(f"Inference protocol differs from previous runs: {differences}")
    with raw.open() as handle:
        outputs = [json.loads(line) for line in handle]
    if [r["dish_id"] for r in outputs] != ids or config["test_count"] != len(ids):
        raise ValueError("Incomplete or mismatched image predictions")
    if kcal:
        rows = []
        for record in outputs:
            prediction = parse_items(record["response"])
            rows.append({"dish_id": record["dish_id"], "calories": prediction.kcal, "status": prediction.status})
    else:
        lookup = directory / "lookup_dishes.jsonl"
        write_outputs(IngredientLookup(), raw, lookup, input_ids)
        with lookup.open() as handle:
            rows = []
            for entry in map(json.loads, handle):
                values = entry["totals"] or {}
                rows.append({"dish_id": entry["dish_id"], "status": entry["status"],
                             **{k: values.get(v) for k, v in FIELDS.items()}})
    temporary = directory / "predictions.tmp"
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["dish_id", *FIELDS, "status"])
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(directory / "predictions.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["grams9b", "grams9b_zero", "itemkcal9b"])
    parser.add_argument("--manifest", type=Path, default=HERE / "manifest.csv")
    options = parser.parse_args()
    run(options.method, options.manifest)
